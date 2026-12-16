"""Human-in-the-loop serving wrapper for joint video+action (MoT) models.

`InteractiveMotPolicy` separates candidate generation from selection so an operator can look
at several generated futures and their sampled action chunks before choosing one for the robot:

* `interactive_mode="generate"`: generate `num_candidates` futures for the observation, sample
  an action chunk from each, and return the candidates under a `session_id` (generated unless
  supplied by the caller). Futures are decoded unless `decode_futures=False`, and scored (`values`, None when
  unscored) unless `compute_values=False`, which spares a client that picks by other means the scoring pass. Nothing
  is selected yet, unless the request sets `choose_best=True`: the server then also commits its best candidate (the
  highest value, or the only one) as "choose" would, and the reply carries its `chosen_index`, `actions` and `value`,
  saving best of N a second round trip.
* `interactive_mode="choose"`: name a `session_id` and a `candidate_index`; the reply is that
  candidate's already-sampled chunk, in exactly the `actions`/`state`/`policy_timing` form
  `MotPolicy.infer` returns, so the robot client's downstream path is unchanged.
* `interactive_mode="futures"`: decode a retained session on demand and return its frames.
* `interactive_mode="generate_batch"`: generate `num_candidates` futures, chunks and (for a model with a
  value head) values for each of several observations (`observations`, a list of the non-control fields
  of a "generate" request) in one round, for automatic evaluation of many environments at once. Nothing
  is dumped or kept for "choose", and futures are decoded only with `decode_futures=True` (replied as
  `futures`, or `futures_jpeg` with `frame_encoding="jpeg"`, one entry per requested observation). With
  `batch_observations` set (advertised in `metadata`), every round runs exactly that many observations:
  shorter requests are padded with copies of their last observation, whose candidates are dropped, so the
  compiled shapes never change.

A client may send an observation's image entries JPEG-encoded (`encode_jpeg_images`) to save bandwidth; the server
decodes them (`decode_jpeg_images`) before anything reads the observation.

Decoded futures and the conditioning frames are the bulk of a reply (eight 16-frame candidates at the
YAM serving composite size, 448x544, are ~94 MB of raw pixels), so a request may set
`frame_encoding="jpeg"` to receive them JPEG-encoded (`futures_jpeg`, `observation_frames_jpeg`;
typically over 10x smaller) instead of as arrays. `decode_frames_jpeg`
and `decode_candidate_futures_jpeg` are the client-side inverses. A client that only displays the
futures may also set `futures_downscale` to an integer factor: the returned futures are then
area-averaged by that factor in each spatial dimension (the session keeps full resolution).

A request without `interactive_mode` is served by the wrapped policy as before, so one server can
answer both the interactive client and the ordinary one. Regeneration is simply another
"generate" request; the earlier session stays retrievable until `max_sessions` newer ones exist.

A `generate` request whose video follows a per-latent motion plan may carry, under `expert_prompt`,
the prompt arrays the action and value experts read instead (`text_embeddings` and
`text_embeddings_mask`, plus `latent_text_masks` and `latent_text_slots` for a model with per-latent
prompts; typically the task alone for every latent, as experts trained with one prompt per clip read
it). The experts then sample from the
generated futures through an observation prepared with those prompts, so their backbone features are
the task's rather than the plan's. A server that builds each latent's prompt from a `prompt_schedule`
refuses `expert_prompt` before generating anything: its experts read the request's own `prompt`, and the
prompt arrays could only be a client's packing, which such a server does not read.

Sampling actions up front lets the value head score each (future, chunk) pair before the
operator decides: a policy with a value head samples and scores in one program
(`MotPolicy.sample_candidate_actions_and_values`); `compute_candidate_values` overrides that
with an external scorer. Choosing reuses the sampled chunk without another model call.

Dumps (when `dump_dir` is set) mirror `mot_dump.DumpingMotPolicy`'s files for the chosen
candidate -- `request_<index>.npz` + `manifest.jsonl` -- plus one `candidates_<index>.npz` per
"generate" call (every candidate's latents, optional decoded pixels, chunk and value) indexed by
`candidates_manifest.jsonl`.
"""

from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import io
import json
import logging
import pathlib
import threading
import time
from typing import Any, override
import uuid

import jax.numpy as jnp
import numpy as np
from PIL import Image

from optimist.policies import mot_dump as _mot_dump
from optimist.policies import mot_policy as _mot_policy
from optimist_client import base_policy as _base_policy
from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.array_typing as at

logger = logging.getLogger(__name__)

MODE_KEY = "interactive_mode"
GENERATE = "generate"
CHOOSE = "choose"
# Decode a session's futures to pixels after the fact. A `generate` request with
# `decode_futures=False` skips the decode so its reply (chunks and values) returns sooner; the
# client asks for the frames with this mode once the arm is already moving.
FUTURES = "futures"
GENERATE_BATCH = "generate_batch"
FRAME_ENCODING_KEY = "frame_encoding"
JPEG = "jpeg"
FUTURES_DOWNSCALE_KEY = "futures_downscale"
COMPUTE_VALUES_KEY = "compute_values"
CHOOSE_BEST_KEY = "choose_best"
CHOOSES_BEST_METADATA_KEY = "chooses_best_in_generate"
# The reply key of each candidate's latent-prompt echo (`mot_policy.latent_prompt_echo`), present when the requests
# packed per-latent prompts.
LATENT_PROMPT_ECHOES_KEY = "latent_prompt_echoes"
# A `generate` reply carries the composites the model conditioned on for the picker page; a client
# that shows no frames sends `return_observation_frames=False` to keep them off the wire.
_CONTROL_KEYS = (
    MODE_KEY,
    "num_candidates",
    "session_id",
    "candidate_index",
    "decode_futures",
    COMPUTE_VALUES_KEY,
    CHOOSE_BEST_KEY,
    "return_observation_frames",
    FRAME_ENCODING_KEY,
    FUTURES_DOWNSCALE_KEY,
)
EXPERT_PROMPT_KEY = _mot_policy.EXPERT_PROMPT_KEY
_EXPERT_PROMPT_REQUIRED = frozenset({"text_embeddings", "text_embeddings_mask"})
_EXPERT_PROMPT_ALLOWED = _EXPERT_PROMPT_REQUIRED | {"latent_text_masks", "latent_text_slots"}
_CANDIDATES_MANIFEST_FILENAME = "candidates_manifest.jsonl"
# Above the quality display clients re-encode at (the YAM picker page defaults to 80), so their
# re-encode, not this one, is the visible loss.
_JPEG_QUALITY = 85
_JPEG_WORKERS = 16


def _request_mode(request: dict) -> str | None:
    """Reject unknown modes before forwarding the request to a mirror group."""
    mode = request.get(MODE_KEY)
    if mode is not None and (not isinstance(mode, str) or mode not in (GENERATE, CHOOSE, FUTURES, GENERATE_BATCH)):
        raise ValueError(
            f"Unknown {MODE_KEY}={mode!r}; expected {GENERATE!r}, {CHOOSE!r}, {FUTURES!r} or {GENERATE_BATCH!r}."
        )
    return mode


def runs_on_devices(request: dict) -> bool:
    """Whether serving `request` runs device programs; "choose" only returns a chunk sampled earlier."""
    return _request_mode(request) != CHOOSE


def noninteractive_runs_on_devices(request: dict) -> bool:
    """Without the interactive wrapper, even an observation marked "choose" would run the model."""
    if request.get(MODE_KEY) is not None:
        raise ValueError(f"{MODE_KEY} requires --interactive-candidates on this server.")
    _check_observation(request)
    return True


def validate_candidates(
    actions: np.ndarray,
    values: np.ndarray | None,
    *,
    candidate_shape: tuple[int, ...],
    model_actions: np.ndarray | None = None,
) -> None:
    """Check each requested candidate before retaining the round, recording a session or ranking actions."""
    if actions.shape[:-2] != candidate_shape:
        raise ValueError(f"Expected one action chunk per candidate {candidate_shape}, got actions {actions.shape}.")
    if not np.isfinite(actions).all():
        raise ValueError("Received non-finite candidate actions.")
    if model_actions is not None and not np.isfinite(model_actions).all():
        raise ValueError("Received non-finite model-space candidate actions.")
    if values is not None:
        if values.shape != candidate_shape:
            raise ValueError(f"Expected one value per candidate {candidate_shape}, got values {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError("Received non-finite candidate values.")


def encode_frames_jpeg(
    frames: at.UInt8[np.ndarray, "frames height width 3"], quality: int = _JPEG_QUALITY
) -> list[bytes]:
    """JPEG-encode a stack of RGB frames on up to `_JPEG_WORKERS` threads (Pillow's encoder releases the GIL)."""
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected frames of shape [frames, height, width, 3], got {frames.shape}.")

    def encode(frame: at.UInt8[np.ndarray, "height width 3"]) -> bytes:
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(_JPEG_WORKERS, max(1, len(frames)))) as pool:
        return list(pool.map(encode, frames))


def decode_frames_jpeg(encoded: Sequence[bytes]) -> at.UInt8[np.ndarray, "frames height width 3"]:
    """Decode frames produced by `encode_frames_jpeg` (a lossy round trip) into one RGB stack."""
    if len(encoded) == 0:
        raise ValueError("Expected at least one encoded frame.")

    def decode(data: bytes) -> at.UInt8[np.ndarray, "height width 3"]:
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(_JPEG_WORKERS, len(encoded))) as pool:
        return np.stack(list(pool.map(decode, encoded)))


def encode_candidate_futures_jpeg(
    futures: at.UInt8[np.ndarray, "candidates frames height width 3"],
) -> list[list[bytes]]:
    """JPEG-encode every candidate's frames: one list of JPEG byte strings per candidate, in frame order."""
    futures = np.asarray(futures, dtype=np.uint8)
    if futures.ndim != 5 or futures.shape[-1] != 3:
        raise ValueError(f"Expected futures of shape [candidates, frames, height, width, 3], got {futures.shape}.")
    num_candidates, num_frames = futures.shape[:2]
    flat = encode_frames_jpeg(futures.reshape((num_candidates * num_frames, *futures.shape[2:])))
    return [flat[index * num_frames : (index + 1) * num_frames] for index in range(num_candidates)]


def decode_candidate_futures_jpeg(
    encoded: Sequence[Sequence[bytes]],
) -> at.UInt8[np.ndarray, "candidates frames height width 3"]:
    """Inverse of `encode_candidate_futures_jpeg`; every candidate must have the same frame count."""
    if len(encoded) == 0:
        raise ValueError("Expected at least one candidate.")
    frame_counts = {len(frames) for frames in encoded}
    if len(frame_counts) != 1:
        raise ValueError(f"Candidates carry different frame counts: {sorted(frame_counts)}.")
    num_frames = frame_counts.pop()
    flat = decode_frames_jpeg([data for frames in encoded for data in frames])
    return flat.reshape((len(encoded), num_frames, *flat.shape[1:]))


# An observation's image entry sent JPEG-encoded to save bandwidth: `<key>` + this suffix holds the encoded bytes (one
# frame) or a list of them (a stack of frames), and the server decodes it back into `<key>` before anything reads it.
JPEG_IMAGE_SUFFIX = ":jpeg"


def _check_observation(observation: dict) -> None:
    """Check the wire structure before dispatch without decoding or transforming the observation twice."""
    if not any(key not in _CONTROL_KEYS and key != EXPERT_PROMPT_KEY for key in observation):
        raise ValueError("Expected observation data alongside the request controls.")
    for key, value in observation.items():
        if not isinstance(key, str):
            raise ValueError("Expected string observation keys.")
        if key.endswith(JPEG_IMAGE_SUFFIX):
            image_key = key.removesuffix(JPEG_IMAGE_SUFFIX)
            if image_key in observation or image_key in _CONTROL_KEYS or image_key == EXPERT_PROMPT_KEY:
                raise ValueError(f"Invalid or duplicate JPEG observation key {key!r}.")
            frames = [value] if isinstance(value, bytes) else value
            if (
                not isinstance(frames, (list, tuple))
                or not frames
                or not all(isinstance(frame, bytes) and frame for frame in frames)
            ):
                raise ValueError(f"Expected JPEG bytes for observation key {key!r}.")


def decode_jpeg_images(observation: dict) -> dict:
    """`observation` with every `<key>:jpeg` entry replaced by its decoded `<key>` (one frame, or a stack of frames)."""
    decoded = {}
    for key, value in observation.items():
        if not key.endswith(JPEG_IMAGE_SUFFIX):
            decoded[key] = value
            continue
        image_key = key.removesuffix(JPEG_IMAGE_SUFFIX)
        if image_key in observation:
            raise ValueError(f"Observation carries both {image_key!r} and its JPEG form {key!r}.")
        decoded[image_key] = (
            decode_frames_jpeg([value])[0] if isinstance(value, bytes) else decode_frames_jpeg(list(value))
        )
    return decoded


def encode_jpeg_images(observation: dict, keys: Sequence[str], quality: int) -> dict:
    """`observation` with each of `keys` (one RGB frame `[h, w, 3]` or a stack `[t, h, w, 3]`) JPEG-encoded under
    `<key>:jpeg`, the form `decode_jpeg_images` reads."""
    encoded = dict(observation)
    for key in keys:
        frames = np.asarray(encoded.pop(key), dtype=np.uint8)
        if frames.ndim == 3:
            encoded[key + JPEG_IMAGE_SUFFIX] = encode_frames_jpeg(frames[None], quality=quality)[0]
        else:
            encoded[key + JPEG_IMAGE_SUFFIX] = encode_frames_jpeg(frames, quality=quality)
    return encoded


def _wants_jpeg_frames(obs: dict) -> bool:
    encoding = obs.get(FRAME_ENCODING_KEY)
    if encoding is not None and (not isinstance(encoding, str) or encoding != JPEG):
        raise ValueError(f"Unknown {FRAME_ENCODING_KEY}={encoding!r}; expected {JPEG!r} or no encoding.")
    return encoding == JPEG


def _futures_downscale(obs: dict) -> int:
    factor = obs.get(FUTURES_DOWNSCALE_KEY, 1)
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise ValueError(f"{FUTURES_DOWNSCALE_KEY} must be a positive integer, got {factor!r}.")
    return factor


def downscale_frames(
    frames: at.UInt8[np.ndarray, "*b height width 3"], factor: int
) -> at.UInt8[np.ndarray, "*b scaled_height scaled_width 3"]:
    """Area-average `frames` by an integer `factor` in both spatial dimensions; factor 1 returns `frames` itself."""
    if factor == 1:
        return frames
    *leading, height, width, channels = frames.shape
    if height % factor or width % factor:
        raise ValueError(f"Frames of {height}x{width} do not divide by the downscale factor {factor}.")
    blocks = frames.reshape((*leading, height // factor, factor, width // factor, factor, channels))
    averaged = blocks.mean(axis=(len(leading) + 1, len(leading) + 3))
    return np.round(averaged).astype(np.uint8)


def _add_frames_to_reply(
    reply: dict[str, Any],
    *,
    observation_frames: at.UInt8[np.ndarray, "frames height width 3"] | None,
    futures: at.UInt8[np.ndarray, "candidates future_frames future_height future_width 3"] | None,
    jpeg: bool,
    futures_downscale: int,
) -> None:
    """Attach the given frames to `reply`, as arrays or, with `jpeg`, JPEG-encoded.

    Keys are `observation_frames`/`futures`, or `observation_frames_jpeg`/`futures_jpeg` with `jpeg`, which
    also records `policy_timing["frame_encode_ms"]`. `futures` are first downscaled by `futures_downscale`
    (see `downscale_frames`).
    """
    encode_start = time.monotonic()
    if futures is not None:
        futures = downscale_frames(np.asarray(futures, dtype=np.uint8), futures_downscale)
    if not jpeg:
        if observation_frames is not None:
            reply["observation_frames"] = observation_frames
        if futures is not None:
            reply["futures"] = futures
        return
    if observation_frames is not None:
        reply["observation_frames_jpeg"] = encode_frames_jpeg(observation_frames)
    if futures is not None:
        reply["futures_jpeg"] = encode_candidate_futures_jpeg(futures)
    reply["policy_timing"]["frame_encode_ms"] = (time.monotonic() - encode_start) * 1000


# An external scorer gets the request's observation (without the protocol's control keys and `expert_prompt`), so a
# separately loaded value model can run its own input transforms on it.
ComputeCandidateValuesFn = Callable[
    [
        dict[str, Any],
        at.Float[np.ndarray, "candidates action_horizon model_action_dim"],
        at.Float[np.ndarray, "candidates latent_channels latent_frames latent_height latent_width"],
    ],
    at.Float[np.ndarray, " candidates"],
]


def _add_latent_prompt_echo(reply: dict[str, Any], prepared: _mot_policy.PreparedObservation) -> None:
    """Attach what the prompts of `prepared`'s request came to, when the server built them (see `latent_prompt_echo`).

    A request whose client packed its own prompts has no echo, and its reply stays as it was.
    """
    echo = _mot_policy.latent_prompt_echo(prepared.inputs)
    if echo is not None:
        reply[_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY] = echo


_NOW_PREFIX = "Now: "
_NEXT_SEPARATOR = " Next: "


def now_step_prompt(prompt: str) -> str:
    """The "Now: <step>." part of a now/next prompt ("Now: <step>. Next: <next step>." or "Now: <step>.").

    Surrounding whitespace is ignored; any other prompt raises ValueError.
    """
    now_prompt = prompt.strip().split(_NEXT_SEPARATOR, maxsplit=1)[0]
    step = now_prompt.removeprefix(_NOW_PREFIX)
    if not now_prompt.startswith(_NOW_PREFIX) or not step.endswith(".") or not step.rstrip(".").strip():
        raise ValueError(f"Expected a now/next prompt 'Now: <step>. Next: <next step>.', got {prompt!r}.")
    return now_prompt


@dataclasses.dataclass(frozen=True)
class ValuePolicyCandidateScorer:
    """Scores each candidate's generated future with a separately loaded value-only `MotPolicy`.

    The value policy runs its own input transforms (its normalization statistics, prompt encoder and composite) on
    the request, with the request's prompt cut to its "Now: <step>." (`now_step_prompt`, the only form the IQL value
    experts trained on) and without its prompt schedule, so that every latent reads that one prompt. It scores the
    action model's futures as they are; the value expert reads its own observation, not the action experts' prepared
    one.
    """

    value_policy: _mot_policy.MotPolicy
    # Request keys only the action model reads (an expert history the value experts did not train with), which the
    # value policy's input transforms would refuse.
    action_only_request_keys: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.value_policy.can_sample_actions or not self.value_policy.can_compute_value:
            raise ValueError("ValuePolicyCandidateScorer needs a value-only policy: a value head and no action expert.")
        if not self.value_policy.policy_uses_generated_future:
            raise ValueError("ValuePolicyCandidateScorer scores generated futures, which the value model must read.")

    def __call__(
        self,
        observation: dict[str, Any],
        model_candidate_actions: at.Float[np.ndarray, "candidates action_horizon model_action_dim"],
        future_video_latents: at.Float[
            np.ndarray, "candidates latent_channels latent_frames latent_height latent_width"
        ],
    ) -> at.Float[np.ndarray, " candidates"]:
        dropped_keys = self.action_only_request_keys | {_text_embedding_lookup.PROMPT_SCHEDULE_KEY}
        value_observation = {key: value for key, value in observation.items() if key not in dropped_keys}
        value_observation["prompt"] = now_step_prompt(str(observation["prompt"]))
        prepared = self.value_policy.prepare_observation(value_observation)
        return self.value_policy.candidate_values(
            prepared, np.asarray(model_candidate_actions, dtype=np.float32), future_video_latents
        )


@dataclasses.dataclass(frozen=True)
class CandidateSession:
    """Everything one "generate" call produced, kept so a later "choose" can commit one candidate."""

    session_id: str
    session_index: int
    prompt: str
    wall_time_recv: float
    prepared: _mot_policy.PreparedObservation
    future_video_latents: at.Float[np.ndarray, "candidates latent_channels latent_frames latent_height latent_width"]
    futures: at.UInt8[np.ndarray, "candidates frames height width 3"] | None  # None until decoded
    candidate_outputs: tuple[
        dict[
            str,
            at.Float[np.ndarray, "action_horizon native_action_dim"] | at.Float[np.ndarray, " state_dim"],
        ],
        ...,
    ]  # Action-transformed outputs.
    model_candidate_actions: at.Float[np.ndarray, "candidates action_horizon model_action_dim"]
    values: at.Float[np.ndarray, " candidates"] | None
    policy_timing: dict[str, float]

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_outputs)


class InteractiveMotPolicy(_base_policy.BasePolicy):
    """See the module docstring."""

    def __init__(
        self,
        inner: _mot_policy.MotPolicy,
        *,
        num_candidates: int = 3,
        dump_dir: str | pathlib.Path | None = None,
        max_sessions: int = 8,
        compute_candidate_values: ComputeCandidateValuesFn | None = None,
        batch_observations: int | None = None,
    ) -> None:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}.")
        if batch_observations is not None and batch_observations < 1:
            raise ValueError(f"batch_observations must be >= 1 when given, got {batch_observations}.")
        if not inner.can_generate_future:
            raise ValueError(
                "InteractiveMotPolicy needs a policy that can generate futures: build it under "
                "expert_video_conditioning='dataset_t0' or with enable_diagnostic_future_generation=True "
                "(and a config with model.backbone.vae_include_decoder=True so they can be decoded for display)."
            )
        self._inner = inner
        self._num_candidates = num_candidates
        self._max_sessions = max_sessions
        self._compute_candidate_values = compute_candidate_values
        self._batch_observations = batch_observations
        self._sessions: dict[str, CandidateSession] = {}
        self._next_session_index = 0
        self._lock = threading.Lock()

        self._dump_dir = None if dump_dir is None else pathlib.Path(dump_dir)
        self._next_request_index = 0
        if self._dump_dir is not None:
            self._dump_dir.mkdir(parents=True, exist_ok=True)
            self._next_request_index = _mot_dump.next_request_index_from_dump_dir(self._dump_dir)
            existing = [int(path.stem.removeprefix("candidates_")) for path in self._dump_dir.glob("candidates_*.npz")]
            self._next_session_index = max(existing, default=-1) + 1
            logger.info(
                "Interactive MoT dumps to %s (next request_index=%d, next candidates index=%d).",
                self._dump_dir,
                self._next_request_index,
                self._next_session_index,
            )

    def preflight(self, obs: dict) -> None:
        """Reject bad controls and expired sessions before a leader forwards a device request.

        This only checks host-side request fields. Model input transforms and inference still run on all hosts.
        """
        mode = _request_mode(obs)
        if mode in (GENERATE, GENERATE_BATCH):
            self._generation_controls(obs)
            for observation in obs["observations"] if mode == GENERATE_BATCH else [obs]:
                _check_observation(observation)
        elif mode == FUTURES:
            self._futures_controls(obs)
        elif mode is None:
            _check_observation(obs)
            self._inner.check_prompt_path(obs)

    def _generation_controls(self, obs: dict) -> tuple[int, bool, int]:
        """Validate a generation request and return its candidate count, JPEG flag and downscale factor."""
        count = obs.get("num_candidates", self._num_candidates)
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f"num_candidates must be a positive integer, got {count!r}.")
        for key in ("decode_futures", "return_observation_frames", COMPUTE_VALUES_KEY, CHOOSE_BEST_KEY):
            if key in obs and not isinstance(obs[key], (bool, np.bool_)):
                raise ValueError(f"{key} must be a boolean, got {obs[key]!r}.")
        if obs[MODE_KEY] == GENERATE_BATCH:
            self._check_batch(obs)
        else:
            session_id = obs.get("session_id")
            if session_id is not None and (not isinstance(session_id, str) or not session_id):
                raise ValueError(f"session_id must be a non-empty string when given, got {session_id!r}.")
            if (
                obs.get(CHOOSE_BEST_KEY)
                and count > 1
                and (
                    not obs.get(COMPUTE_VALUES_KEY, True)
                    or (self._compute_candidate_values is None and not self._inner.can_compute_value)
                )
            ):
                raise ValueError(
                    f"{CHOOSE_BEST_KEY}=True picks the highest-valued of {count} candidates, so it needs "
                    f"{COMPUTE_VALUES_KEY}=True and a value model on this server."
                )
            self._inner.check_prompt_path(obs)
            expert_prompt = obs.get(EXPERT_PROMPT_KEY)
            if expert_prompt is not None and (
                not isinstance(expert_prompt, dict)
                or not _EXPERT_PROMPT_REQUIRED <= expert_prompt.keys() <= _EXPERT_PROMPT_ALLOWED
            ):
                raise ValueError(
                    f"{EXPERT_PROMPT_KEY!r} must hold {sorted(_EXPERT_PROMPT_REQUIRED)} and, for a model with per-latent "
                    f"prompts, {sorted(_EXPERT_PROMPT_ALLOWED - _EXPERT_PROMPT_REQUIRED)}."
                )
        return int(count), _wants_jpeg_frames(obs), _futures_downscale(obs)

    def _check_batch(self, obs: dict) -> None:
        if self._compute_candidate_values is not None:
            raise ValueError("generate_batch scores with the model's own value head, not an external scorer.")
        if not obs.get(COMPUTE_VALUES_KEY, True):
            raise ValueError(f"generate_batch always scores its candidates; it takes no {COMPUTE_VALUES_KEY}=False.")
        if obs.get(CHOOSE_BEST_KEY):
            raise ValueError(f"generate_batch commits nothing; it takes no {CHOOSE_BEST_KEY}.")
        if obs.get("session_id") is not None:
            raise ValueError("generate_batch creates no session and takes no session_id.")
        observations = obs.get("observations")
        if not isinstance(observations, (list, tuple)) or not observations:
            raise ValueError("generate_batch needs at least one observation.")
        if self._batch_observations is not None and len(observations) > self._batch_observations:
            raise ValueError(
                f"generate_batch got {len(observations)} observations; this server runs rounds of "
                f"{self._batch_observations}."
            )
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError("generate_batch needs a dictionary for each observation.")
            if EXPERT_PROMPT_KEY in observation:
                raise ValueError(f"generate_batch does not take {EXPERT_PROMPT_KEY!r}; send single generate requests.")
            self._inner.check_prompt_path(observation)

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        mode = _request_mode(obs)
        if mode is None:
            return self._inner.infer(obs)
        if mode == GENERATE:
            return self._generate(obs)
        if mode == CHOOSE:
            return self._choose(obs)
        if mode == FUTURES:
            return self._futures(obs)
        return self._generate_batch(obs)

    def _generate_batch(self, obs: dict) -> dict:
        """Candidates for every observation of the request; see the module docstring.

        Replies with `candidate_actions` `[observations, candidates, action_horizon, native_action_dim]`
        (action-transformed), `values` `[observations, candidates]` (None for a served model without a value head)
        and `policy_timing` (`infer_ms`, `prepare_ms`, `video_generation_ms`, `action_generation_ms`); no session or
        state. Futures are decoded only when requested with `decode_futures=True`. Needs
        `expert_video_conditioning="dataset_t0"`; the values come from the model's own value head and serving cache.
        """
        num_candidates, jpeg, futures_downscale = self._generation_controls(obs)
        observations = [decode_jpeg_images(observation) for observation in obs["observations"]]
        num_requested = len(observations)
        decode_futures = bool(obs.get("decode_futures", False))
        if self._batch_observations is not None:
            observations += [observations[-1]] * (self._batch_observations - num_requested)

        start_time = time.monotonic()
        prepared = self._inner.prepare_observations(observations)
        prepare_time = time.monotonic() - start_time
        stage_start = time.monotonic()
        latents = self._inner.generate_candidate_futures_for_all(prepared, num_candidates)
        video_time = time.monotonic() - stage_start
        stage_start = time.monotonic()
        if self._inner.can_compute_value:
            outputs, model_actions, values = self._inner.sample_candidate_actions_and_values_for_all(prepared, latents)
            values = values[:num_requested]
        else:
            outputs, model_actions = self._inner.sample_candidate_actions_for_all(prepared, latents)
            values = None
        action_time = time.monotonic() - stage_start
        candidate_actions = np.stack(
            [np.stack([candidate["actions"] for candidate in candidates]) for candidates in outputs[:num_requested]]
        )
        validate_candidates(
            candidate_actions,
            values,
            candidate_shape=(num_requested, num_candidates),
            model_actions=model_actions[:num_requested],
        )
        reply = {
            "candidate_actions": candidate_actions,
            "values": values,
            "policy_timing": {
                "infer_ms": (time.monotonic() - start_time) * 1000,
                "prepare_ms": prepare_time * 1000,
                "video_generation_ms": video_time * 1000,
                "action_generation_ms": action_time * 1000,
            },
        }
        video_members = prepared.members[:num_requested]
        if decode_futures:
            stage_start = time.monotonic()
            futures = self._inner.decode_futures_for_members(video_members, latents[:num_requested])
            reply["policy_timing"]["video_decode_ms"] = (time.monotonic() - stage_start) * 1000
            encode_start = time.monotonic()
            frames = [downscale_frames(np.asarray(member), futures_downscale) for member in futures]
            if jpeg:
                reply["futures_jpeg"] = [encode_candidate_futures_jpeg(member) for member in frames]
                reply["policy_timing"]["frame_encode_ms"] = (time.monotonic() - encode_start) * 1000
            else:
                reply["futures"] = np.stack(frames)
        echoes = [_mot_policy.latent_prompt_echo(member.inputs) for member in video_members]
        if any(echo is not None for echo in echoes):
            reply[LATENT_PROMPT_ECHOES_KEY] = echoes
        return reply

    def _generate(self, obs: dict) -> dict:
        wall_time_recv = time.time()
        obs = decode_jpeg_images(obs)
        num_candidates, jpeg, futures_downscale = self._generation_controls(obs)
        prompt = str(obs.get("prompt", ""))
        decode_futures = bool(obs.get("decode_futures", True))
        compute_values = bool(obs.get(COMPUTE_VALUES_KEY, True))
        scores_externally = compute_values and self._compute_candidate_values is not None
        scores_with_own_value_head = compute_values and not scores_externally and self._inner.can_compute_value
        choose_best = bool(obs.get(CHOOSE_BEST_KEY, False))
        return_observation_frames = bool(obs.get("return_observation_frames", True))
        start_time = time.monotonic()
        observation = {
            key: value for key, value in obs.items() if key not in _CONTROL_KEYS and key != EXPERT_PROMPT_KEY
        }
        expert_prompt = obs.get(EXPERT_PROMPT_KEY)
        prepare_timing: dict[str, float] = {}
        prepared = self._inner.prepare_observation(observation, timing=prepare_timing)
        prepare_time = time.monotonic() - start_time

        stage_start = time.monotonic()
        latents = self._inner.generate_candidate_futures(
            prepared, num_candidates, diagnostic=not self._inner.policy_uses_generated_future
        )
        video_time = time.monotonic() - stage_start

        expert_prepared = prepared
        expert_prepare_time = None
        if expert_prompt is not None:
            stage_start = time.monotonic()
            # Only the generation read the plan's backbone K/V; the decode below needs just the observation latents.
            prepared = prepared.without_backbone_cache()
            # The experts' observation has the same frames, so it reuses their VAE encode.
            observation_latents = None if prepared.serving_cache is None else prepared.serving_cache.observation_latents
            expert_prepared = self._inner.prepare_observation(
                {**observation, **expert_prompt}, experts_only=True, observation_latents=observation_latents
            )
            expert_prepare_time = time.monotonic() - stage_start

        stage_start = time.monotonic()
        values = None
        if scores_with_own_value_head:
            outputs_per_candidate, model_candidate_actions, values = self._inner.sample_candidate_actions_and_values(
                expert_prepared, latents
            )
        else:
            outputs_per_candidate, model_candidate_actions = self._inner.sample_candidate_actions(
                expert_prepared, latents
            )
        action_time = time.monotonic() - stage_start

        futures = None
        decode_time = None
        if decode_futures:
            stage_start = time.monotonic()
            futures = self._inner.decode_candidate_futures(prepared, latents)
            decode_time = time.monotonic() - stage_start

        future_video_latents = np.asarray(latents, dtype=np.float32)
        candidate_outputs = [
            {key: np.asarray(value, dtype=np.float32) for key, value in outputs.items()}
            for outputs in outputs_per_candidate
        ]
        value_time = None
        if scores_externally:
            stage_start = time.monotonic()
            values = np.asarray(
                self._compute_candidate_values(observation, model_candidate_actions, future_video_latents),
                dtype=np.float32,
            )
            value_time = time.monotonic() - stage_start
        candidate_actions = np.stack([outputs["actions"] for outputs in candidate_outputs])
        validate_candidates(
            candidate_actions, values, candidate_shape=(num_candidates,), model_actions=model_candidate_actions
        )

        policy_timing = {
            "infer_ms": (time.monotonic() - start_time) * 1000,
            "prepare_ms": prepare_time * 1000,
            **prepare_timing,
            "video_generation_ms": video_time * 1000,
            "action_generation_ms": action_time * 1000,
        }
        if expert_prepare_time is not None:
            policy_timing["expert_prepare_ms"] = expert_prepare_time * 1000
        if decode_time is not None:
            policy_timing["video_decode_ms"] = decode_time * 1000
        if value_time is not None:
            policy_timing["value_ms"] = value_time * 1000

        # A caller may name the session (a leader host mirroring requests to a follower does, so
        # both hosts file the same session under the same id); otherwise one is minted here.
        session_id = obs.get("session_id") or uuid.uuid4().hex
        with self._lock:
            session_index = self._next_session_index
            self._next_session_index += 1
        session = CandidateSession(
            session_id=session_id,
            session_index=session_index,
            prompt=prompt,
            wall_time_recv=wall_time_recv,
            prepared=prepared.without_backbone_cache(),
            future_video_latents=future_video_latents,
            futures=futures,
            candidate_outputs=tuple(candidate_outputs),
            model_candidate_actions=model_candidate_actions,
            values=values,
            policy_timing=policy_timing,
        )
        self._remember(session)
        # Dumped now, decoded or not, so a chunk the client rejects is still on record with its
        # latents; a later decode re-dumps the same session with the pixels.
        self._dump_candidates(session)

        reply: dict[str, Any] = {
            "session_id": session.session_id,
            "session_index": session_index,
            "candidate_actions": candidate_actions,
            "values": values,
            "policy_timing": dict(policy_timing),
        }
        _add_frames_to_reply(
            reply,
            observation_frames=prepared.observation_frames_uint8 if return_observation_frames else None,
            futures=session.futures,
            jpeg=jpeg,
            futures_downscale=futures_downscale,
        )
        if "state" in candidate_outputs[0]:
            reply["state"] = np.array(candidate_outputs[0]["state"], copy=True)
        _add_latent_prompt_echo(reply, prepared)
        if choose_best:
            chosen_index = 0 if values is None else int(np.argmax(values))
            reply["chosen_index"] = chosen_index
            reply["actions"] = np.array(candidate_outputs[chosen_index]["actions"], copy=True)
            if values is not None:
                reply["value"] = float(values[chosen_index])
            self._dump_choice(session, chosen_index, wall_time_recv)
        return reply

    def _get_session(self, obs: dict) -> CandidateSession:
        session_id = obs.get("session_id")
        if not isinstance(session_id, str):
            raise ValueError(f"{obs[MODE_KEY]!r} needs a session_id string, got {session_id!r}.")
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown or expired session_id {session_id!r}; the client must generate again.")
        return session

    def _futures_controls(self, obs: dict) -> tuple[CandidateSession, bool, int]:
        return self._get_session(obs), _wants_jpeg_frames(obs), _futures_downscale(obs)

    def _futures(self, obs: dict) -> dict:
        """Decode (once) and return the pixel futures of a session generated with `decode_futures=False`."""
        session, jpeg, futures_downscale = self._futures_controls(obs)
        if session.futures is None:
            stage_start = time.monotonic()
            futures = self._inner.decode_candidate_futures(session.prepared, jnp.asarray(session.future_video_latents))
            decode_ms = (time.monotonic() - stage_start) * 1000
            decoded = dataclasses.replace(
                session, futures=futures, policy_timing={**session.policy_timing, "video_decode_ms": decode_ms}
            )
            with self._lock:
                # Decoding runs outside the lock. The id may have expired or been reused meanwhile.
                if self._sessions.get(session.session_id) is session:
                    self._sessions[session.session_id] = decoded
            session = decoded
            self._dump_candidates(session, append_manifest=False)
        reply: dict[str, Any] = {"session_id": session.session_id, "policy_timing": dict(session.policy_timing)}
        _add_frames_to_reply(
            reply, observation_frames=None, futures=session.futures, jpeg=jpeg, futures_downscale=futures_downscale
        )
        _add_latent_prompt_echo(reply, session.prepared)
        return reply

    def _choose(self, obs: dict) -> dict:
        wall_time_recv = time.time()
        session = self._get_session(obs)
        candidate_index = int(obs["candidate_index"])
        if not 0 <= candidate_index < session.num_candidates:
            raise IndexError(f"candidate_index {candidate_index} out of range for {session.num_candidates} candidates.")

        outputs = session.candidate_outputs[candidate_index]
        reply: dict[str, Any] = {
            "actions": np.array(outputs["actions"], copy=True),
            "policy_timing": dict(session.policy_timing),
            "session_id": session.session_id,
            "candidate_index": candidate_index,
        }
        if "state" in outputs:
            reply["state"] = np.array(outputs["state"], copy=True)
        if session.values is not None:
            reply["value"] = float(session.values[candidate_index])
        _add_latent_prompt_echo(reply, session.prepared)
        self._dump_choice(session, candidate_index, wall_time_recv)
        return reply

    def _remember(self, session: CandidateSession) -> None:
        with self._lock:
            # A caller can reuse an id. Reinsert it as newest so evicting the old entry cannot remove its replacement.
            self._sessions.pop(session.session_id, None)
            self._sessions[session.session_id] = session
            if len(self._sessions) > self._max_sessions:
                self._sessions.pop(next(iter(self._sessions)))

    def _dump_candidates(self, session: CandidateSession, *, append_manifest: bool = True) -> None:
        if self._dump_dir is None:
            return
        try:
            state = session.candidate_outputs[0].get("state")
            payload = {
                "session_id": np.array(session.session_id),
                "session_index": np.int64(session.session_index),
                "future_video_latents": session.future_video_latents,
                "futures": (
                    np.zeros((session.num_candidates, 0, 0, 0, 3), dtype=np.uint8)
                    if session.futures is None
                    else session.futures
                ),
                "candidate_actions": np.stack([outputs["actions"] for outputs in session.candidate_outputs]),
                "model_candidate_actions": session.model_candidate_actions,
                "values": (
                    np.full((session.num_candidates,), np.nan, dtype=np.float32)
                    if session.values is None
                    else session.values
                ),
                "observation_video": session.prepared.observation_video,
                "state": np.full((16,), np.nan, dtype=np.float32) if state is None else np.asarray(state, np.float32),
                "prompt": np.array(session.prompt),
                "wall_time_recv": np.float64(session.wall_time_recv),
                "policy_timing": json.dumps(session.policy_timing),
            }
            if session.prepared.observation_history_video is not None:
                payload["observation_history_video"] = session.prepared.observation_history_video
            path = self._dump_dir / f"candidates_{session.session_index:05d}.npz"
            with path.open("wb") as f:
                np.savez(f, **payload)
            if not append_manifest:
                return
            with (self._dump_dir / _CANDIDATES_MANIFEST_FILENAME).open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "session_index": session.session_index,
                            "session_id": session.session_id,
                            "wall_time_recv": session.wall_time_recv,
                            "prompt": session.prompt,
                            "num_candidates": session.num_candidates,
                            "file": path.name,
                        }
                    )
                    + "\n"
                )
        except Exception:
            logger.exception("Failed to dump candidates for session %s.", session.session_id)

    def _dump_choice(self, session: CandidateSession, candidate_index: int, wall_time_recv: float) -> None:
        if self._dump_dir is None:
            return
        try:
            with self._lock:
                request_index = self._next_request_index
                self._next_request_index += 1
            outputs = session.candidate_outputs[candidate_index]
            record = _mot_dump.DumpRecord(
                request_index=request_index,
                future_video_latents=session.future_video_latents[candidate_index],
                observation_video=session.prepared.observation_video,
                observation_history_video=session.prepared.observation_history_video,
                state=outputs.get("state"),
                actions=outputs["actions"],
                prompt=session.prompt,
                wall_time_recv=wall_time_recv,
                policy_timing=dict(session.policy_timing),
            )
            _mot_dump.write_dump_record(
                self._dump_dir,
                record,
                extra_manifest_fields={
                    "session_id": session.session_id,
                    "session_index": session.session_index,
                    "candidate_index": candidate_index,
                    "candidates_file": f"candidates_{session.session_index:05d}.npz",
                },
            )
        except Exception:
            logger.exception("Failed to dump the chosen candidate for session %s.", session.session_id)

    @override
    def reset(self) -> None:
        self._inner.reset()

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **self._inner.metadata,
            "interactive_num_candidates": self._num_candidates,
            CHOOSES_BEST_METADATA_KEY: True,
            "batch_observations": self._batch_observations,
        }
