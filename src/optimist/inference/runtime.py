"""Load the native policy and optional scorer in the caller's process."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    from optimist.policies import interactive_mot_policy as _interactive
    from optimist.policies import mot_policy as _mot_policy


@dataclasses.dataclass(frozen=True)
class OptimistRuntime:
    """One sequential stream of native YAM requests. Reset at each episode boundary."""

    _policy: _mot_policy.MotPolicy
    _scorer: _interactive.ValuePolicyCandidateScorer | None = None

    @classmethod
    def from_pretrained(
        cls,
        source: str,
        *,
        revision: str | None = None,
        num_candidates: int = 1,
        seed: int = 0,
        cache_dir: str | Path | None = None,
        ltx_snapshot: str | Path | None = None,
        local_files_only: bool = False,
        token: str | bool | None = None,
        force_download: bool = False,
    ) -> Self:
        """Verify a trusted package directory or Hub repository and restore its native checkpoints.

        Use the first visible GPU for actions and, for four candidates, the second for the Optimist scorer.
        For a Hub source, pass a trusted commit in `revision` to reproduce a specific release. A directory
        already identifies its weights. `cache_dir` stores the shared verified LTX conversion; `ltx_snapshot`
        supplies local upstream files for a cold conversion. Hub options apply to required downloads only.
        """
        if isinstance(num_candidates, bool) or not isinstance(num_candidates, int) or num_candidates not in (1, 4):
            raise ValueError("num_candidates must be 1 or 4.")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer.")
        if local_files_only and force_download:
            raise ValueError("local_files_only and force_download cannot both be true.")

        from scripts.release import launch as _launch
        from scripts.release import model_package as _package

        hub_options = {"local_files_only": local_files_only, "token": token, "force_download": force_download}
        package = _launch.resolve_package(source, revision, **hub_options)
        model = _package.verify_package(package).model
        if model == "Optimist-Base" and num_candidates != 1:
            raise ValueError("Optimist-Base has no value scorer. Use num_candidates=1.")

        import jax

        from optimist.policies import interactive_mot_policy as _interactive
        from optimist.policies import policy as _policy
        from optimist.policies import policy_config as _policy_config
        from optimist.training import config as _config
        from optimist.training.config.configs import serving as _serving
        from scripts.release import ltx_assets as _assets

        devices = [device for device in jax.local_devices() if device.platform == "gpu"]
        required = 1 if num_candidates == 1 else 2
        if len(devices) < required:
            raise RuntimeError(
                f"Optimist with {num_candidates} candidate(s) needs {required} GPU(s), found {len(devices)}."
            )
        cache = Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / ".cache/optimist"
        snapshot = Path(ltx_snapshot).expanduser() if ltx_snapshot is not None else None
        assets = _assets.prepare_ltx(cache, snapshot, **hub_options)
        layout = _launch.package_layout(model, package, assets, best_of_n=num_candidates == 4)

        def config(name: str) -> _config.TrainConfig:
            return _config.get_config(
                name, transform_before_validation=lambda cfg: _serving.replace_path_prefixes(cfg, layout.replacements)
            )

        name, directory = layout.policy
        # Keep the decoder available for optional recordings; action-only calls never run it.
        policy = _policy_config.create_trained_policy(
            _config.override(config(name), name=name, **{"model.backbone.vae_include_decoder": True}),
            directory,
            mesh=_policy.make_mesh_on_devices(devices[:1]),
            enable_diagnostic_future_generation=True,
            rng=jax.random.key(seed),
        )
        if layout.value is None:
            return cls(policy)

        name, directory = layout.value
        value = _policy_config.create_trained_policy(
            config(name), directory, mesh=_policy.make_mesh_on_devices(devices[1:2])
        )
        scorer = _interactive.ValuePolicyCandidateScorer(
            value, action_only_request_keys=_policy_config.action_only_request_keys(policy.metadata, value.metadata)
        )
        return cls(policy, scorer)

    @property
    def metadata(self) -> Mapping[str, Any]:
        """The native policy's geometry, state, history and prompt contracts."""
        return self._policy.metadata

    def reset(self) -> None:
        """Rewind the action and video sampling streams to the construction seed."""
        self._policy.reset()

    def predict(self, request: dict[str, Any], *, record_video: bool = False) -> dict[str, Any]:
        """Predict one 90-step absolute bimanual chunk from a composited observation and measured history.

        Returns `actions` [90,20], the zero-based `candidate_index` and `scores` (None for one candidate).
        With `record_video`, `future` is the selected uint8 RGB composite sequence [frames,height,width,3].
        """
        import jax.numpy as jnp

        from optimist.policies import interactive_mot_policy as _interactive

        count = 1 if self._scorer is None else 4
        prepared = self._policy.prepare_observation(request)
        latents = self._policy.generate_candidate_futures(
            prepared, count, diagnostic=not self._policy.policy_uses_generated_future
        )
        outputs, model_actions = self._policy.sample_candidate_actions(prepared, latents)
        actions = np.stack([output["actions"] for output in outputs]).astype(np.float32, copy=False)
        if actions.shape != (count, 90, 20):
            raise ValueError(f"Expected {count} absolute [90, 20] action chunks, got {actions.shape}.")
        scores = None
        if self._scorer is not None:
            scores = np.asarray(self._scorer(request, model_actions, np.asarray(latents, np.float32)), np.float32)
        _interactive.validate_candidates(actions, scores, candidate_shape=(count,), model_actions=model_actions)
        index = 0 if scores is None else int(np.argmax(scores))
        result = {"actions": actions[index].copy(), "candidate_index": index, "scores": scores}
        if record_video:
            selected = jnp.asarray(latents[index : index + 1], dtype=jnp.float32)
            result["future"] = self._policy.decode_candidate_futures(prepared.without_backbone_cache(), selected)[0]
        return result
