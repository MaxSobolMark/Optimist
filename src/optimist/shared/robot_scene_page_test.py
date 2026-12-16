import base64
import dataclasses
import gzip
import json
import re

import numpy as np
import pytest

import optimist.shared.robot_scene_page as robot_scene_page
import optimist_core.array_typing as at


@dataclasses.dataclass(frozen=True)
class _Mesh:
    vertices: at.Float[np.ndarray, "v 3"]
    faces: at.Int[np.ndarray, "f 3"]
    rgb: at.Float[np.ndarray, " 3"]


_TRIANGLE = _Mesh(np.eye(3), np.array([[0, 1, 2]]), np.array([0.5, 0.5, 0.5]))


def _clip(num_steps: int = 4, *, label: str = "episode 0") -> robot_scene_page.SceneClip:
    transforms = np.zeros((num_steps, 2, 3, 4))
    transforms[:, :, :, :3] = np.eye(3)
    transforms[:, :, 0, 3] = np.linspace(0.0, 0.3, num_steps)[:, None]
    return robot_scene_page.SceneClip(
        label=label,
        step_times=np.arange(num_steps) / 10,
        actors=[
            robot_scene_page.SceneActor("recorded", "arm", transforms),
            robot_scene_page.SceneActor("sample 1", "arm", transforms + 0.01, opacity=0.4, color="#0173B2", group="1"),
        ],
        frames=[np.zeros((8, 8, 3), np.uint8)] * 2,
        frame_times=np.array([0.0, 0.2]),
        points=[robot_scene_page.PointTrack("grasp points", np.zeros((num_steps, 2, 3)), color="#111")],
        caption="fold the towel",
        table=[{"arm": "left", "motion (cm)": 3.2}],
    )


def _embedded_json(html: str, name: str):
    match = re.search(rf"const {name} = (.*);\n", html)
    assert match is not None
    return json.loads(match.group(1))


def test_page_embeds_meshes_clips_and_scene():
    html = robot_scene_page.build_page([_clip()], {"arm": [_TRIANGLE, _TRIANGLE]}, title="Recorded poses")
    for placeholder in ("__TITLE__", "__LEGEND__", "__MESHES__", "__CLIPS__", "__SCENE__", "__PLOTLY__"):
        assert placeholder not in html
    clips = _embedded_json(html, "clips")
    assert [actor["group"] for actor in clips[0]["actors"]] == [None, "1"]
    transforms = np.frombuffer(gzip.decompress(base64.b64decode(clips[0]["actors"][0]["transforms"])), np.float32)
    np.testing.assert_allclose(transforms.reshape(clips[0]["actors"][0]["shape"])[3, 0, 0, 3], 0.3, rtol=1e-6)
    meshes = _embedded_json(html, "meshSpecs")
    faces = np.frombuffer(gzip.decompress(base64.b64decode(meshes["arm"][0]["faces"])), np.uint32)
    assert faces.tolist() == [0, 1, 2]
    scene = _embedded_json(html, "scene")
    assert scene["bounds"][0][1] == pytest.approx(0.3 + 0.01 + 0.15, abs=1e-6)


def test_page_rejects_transforms_for_a_different_mesh_count():
    with pytest.raises(ValueError, match="meshes"):
        robot_scene_page.build_page([_clip()], {"arm": [_TRIANGLE]})


def test_clip_rejects_mismatched_step_counts():
    clip = _clip()
    with pytest.raises(ValueError, match="steps"):
        dataclasses.replace(clip, step_times=np.arange(3) / 10)


def test_clip_rejects_frames_without_times():
    with pytest.raises(ValueError, match="frames"):
        dataclasses.replace(_clip(), frame_times=None)


def test_clip_video_is_embedded_with_its_start_time():
    clip = dataclasses.replace(_clip(), frames=(), frame_times=None, video=b"mp4 bytes", video_start_time=1.5)
    clips = _embedded_json(robot_scene_page.build_page([clip], {"arm": [_TRIANGLE, _TRIANGLE]}), "clips")
    assert base64.b64decode(clips[0]["video"].split(",", 1)[1]) == b"mp4 bytes"
    assert clips[0]["video_start_time"] == 1.5


def test_clip_rejects_frames_and_video_together():
    with pytest.raises(ValueError, match="not both"):
        dataclasses.replace(_clip(), video=b"mp4 bytes")
