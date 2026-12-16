"""Behavioral checks for instruction ranking and the cross-dataset search endpoints."""

from collections.abc import Sequence
import json
import threading
import urllib.parse
import urllib.request

import numpy as np
import pytest

from apps.dataset_exploration_webapp.index import annotation_lanes
from apps.dataset_exploration_webapp.index import connect
from apps.dataset_exploration_webapp.index import store_episode
from apps.dataset_exploration_webapp.prompt_search import PromptSearch
from apps.dataset_exploration_webapp.server import Server

VOCABULARY = ("pick", "up", "the", "cube", "block", "pour", "water", "left", "right", "arm", "with")


def bag_of_words_encoder(texts: Sequence[str]) -> np.ndarray:
    """A deterministic stand-in for the sentence model: unit-norm vocabulary counts."""
    counts = np.array(
        [[text.lower().split().count(word) for word in VOCABULARY] for text in texts],
        dtype=np.float32,
    )
    return counts / np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1e-6)


def make_search(prompts: Sequence[str]) -> PromptSearch:
    return PromptSearch(prompts, bag_of_words_encoder(prompts), bag_of_words_encoder)


def test_nearest_ranks_the_exact_wording_first_and_unrelated_prompts_last():
    search = make_search(["pour water", "pick up the block", "pick up the cube"])
    matches = search.nearest("pick up the cube", 3)
    assert [match["prompt"] for match in matches] == ["pick up the cube", "pick up the block", "pour water"]
    assert matches[0]["semantic"] == pytest.approx(1.0)
    assert matches[0]["lexical"] == pytest.approx(1.0)
    assert matches[2]["lexical"] == 0.0


def test_word_overlap_breaks_ties_the_embedding_cannot_see():
    prompts = ["pick up the cube with the left gripper", "pick up the cube with the right gripper"]
    # Identical embeddings: only the shared word "right" can separate the two prompts.
    search = PromptSearch(
        prompts, np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (2, 1)), lambda texts: np.array([[1.0, 0.0]])
    )
    assert search.nearest("right gripper", 1)[0]["prompt"] == prompts[1]


def test_nearest_honours_the_requested_count_and_handles_wordless_text():
    search = make_search(["", "pick up the cube", "pour water"])
    assert len(search.nearest("pick", 2)) == 2
    assert all(np.isfinite(match["score"]) for match in search.nearest("???", 3))


def test_embeddings_must_match_prompts():
    with pytest.raises(ValueError, match="one embedding row per prompt"):
        PromptSearch(["a", "b"], np.zeros((1, 4), dtype=np.float32), bag_of_words_encoder)


def store_single_prompt_episode(connection, dataset: str, episode: int, prompt: str, frames: int) -> None:
    lanes = annotation_lanes(
        np.full((frames, 1), prompt, dtype=object), np.ones((frames, 1)), np.ones(frames, dtype=bool), frozenset()
    )
    store_episode(
        connection,
        dataset,
        "source",
        {
            "episode": episode,
            "frames": frames,
            "fps": 10,
            "eligible": frames,
            "lanes": lanes,
            "tasks": [],
            "videos": [],
        },
    )


def build_index(path) -> None:
    with connect(path) as connection:
        connection.execute("INSERT INTO metadata VALUES ('visibility','training-eligible-only')")
        store_single_prompt_episode(connection, "robocoin", 0, "pick up the cube", 3)
        store_single_prompt_episode(connection, "robocoin", 1, "pick up the cube", 2)
        store_single_prompt_episode(connection, "abc", 0, "pick up the cube", 4)
        store_single_prompt_episode(connection, "abc", 1, "pour water", 5)


def fetch(server: Server, path: str, **params: str):
    with urllib.request.urlopen(
        f"http://127.0.0.1:{server.server_port}{path}?{urllib.parse.urlencode(params)}"
    ) as response:
        return json.load(response)


def test_http_search_reports_counts_per_dataset_and_lists_prompt_episodes(tmp_path):
    path = tmp_path / "index.sqlite"
    build_index(path)
    server = Server(
        ("127.0.0.1", 0), path, tmp_path / "videos", prompt_search=make_search(["pick up the cube", "pour water"])
    )
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        matches = fetch(server, "/api/search", q="pick the cube", count="1")
        assert [match["prompt"] for match in matches] == ["pick up the cube"]
        assert matches[0]["datasets"] == [
            {"dataset": "abc", "eligible": 4, "segments": 1, "episodes": 1},
            {"dataset": "robocoin", "eligible": 5, "segments": 2, "episodes": 2},
        ]
        listing = fetch(server, "/api/prompt_episodes", dataset="robocoin", prompt="pick up the cube")
        assert listing["total"] == 2
        assert [(item["episode"], item["start"], item["prompt_frames"]) for item in listing["episodes"]] == [
            (0, 0, 3),
            (1, 0, 2),
        ]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_server_rejects_embeddings_built_from_another_index(tmp_path):
    path = tmp_path / "index.sqlite"
    build_index(path)
    with pytest.raises(ValueError, match="different index"):
        Server(("127.0.0.1", 0), path, tmp_path / "videos", prompt_search=make_search(["pick up the cube"]))


def test_a_rewrite_finds_its_source_prompt_once():
    prompts = ["pour water", "pick up the cube"]
    texts = [*prompts, "pick the cube up", "lift the cube"]
    search = PromptSearch(prompts, bag_of_words_encoder(texts), bag_of_words_encoder, texts, [0, 1, 1, 1])
    matches = search.nearest("lift the cube", 2)
    assert [match["prompt"] for match in matches] == ["pick up the cube", "pour water"]
    assert matches[0]["matched_text"] == "lift the cube"


def test_every_prompt_needs_a_searched_text():
    with pytest.raises(ValueError, match="every prompt needs a text"):
        PromptSearch(["a", "b"], np.zeros((1, 4), dtype=np.float32), bag_of_words_encoder, ["a"], [0])
