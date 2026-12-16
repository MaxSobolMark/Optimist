# Normalization and history statistics

A policy can load weights of the right shape and still produce incorrect actions if its normalization,
timing or coordinate frame differs from training. For inference, use the statistics in the
[serving checkpoint](remote_inference.md#select-a-model). For a new training run, compute the statistics over
the data and action representation that its recipe reads.

## Ordinary statistics

The [statistics builder](../scripts/compute_norm_stats.py) reads the state and action tables from LeRobot.
It forms full action windows within an episode, skips episodes shorter than the horizon and pads dimensions
to the model's input widths. It does not decode the videos. The output includes means, standard deviations
and the 1st and 99th percentiles. Chunk deltas are aggregated separately at each horizon position.

Run from the repository root in the [project environment](../README.md#installation).
For all five recipes, see [which configuration to use](release/training.md#normalization-before-planning).
For video training and distillation, the builder leaves Human-1M and OpenNeoData UMI out of pose statistics because
their arm poses are missing. Both sources remain in the video training mix.

To follow the action example below, list the registered statistics recipe for `optimist_base_action`.

```bash
python -c 'from optimist.training import config; print(*(c.name for c in config._CONFIGS if c.name.endswith("_compute_norm_stats")), sep="\n")'
```

Configure each source in [the Optimist-Base action recipe](../src/optimist/training/config/configs/ltx.py)
before building statistics for a new training mix. The Optimist action recipe shares these statistics.
Use a fresh output directory.

```bash
TRAIN=optimist_base_action
STATS_ROOT=$(mktemp -d) &&
  python -m scripts.compute_norm_stats --config-name "${TRAIN}_compute_norm_stats" --output-dir "${STATS_ROOT:?}" &&
  python -c 'import sys; from optimist_core import normalize; print(sorted(normalize.load(sys.argv[1])))' "$STATS_ROOT/joint"
```

The output file here is `$STATS_ROOT/joint/norm_stats.json`. Set the **training** recipe's
`data.assets.assets_dir` to `$STATS_ROOT`. The loader adds the asset ID. With no `--output-dir`,
the builder uses the statistics recipe's `assets_base_dir/name`, which can differ from the directory read by
the training recipe. Copy the result to durable shared storage before starting distributed training.

- The builder switches discoverable sources to the `all` split and removes the static-clip filter.
  Check which episodes your factory exposes. A statistics recipe can also limit episodes per source.
- `--discover-root` applies only to a factory with a top-level `discover_root`. In a joint recipe, configure
  the individual source factories instead.
- `--max-frames` stops after a buffered batch reaches the limit. Use a separate directory for a pilot.
- Inspect the scale-floor report for constant or nearly constant dimensions. Verify the shapes of `state`,
  `actions` and `actions_chunk_delta`, plus the independent video-conditioning fields if the recipe uses them.

The action recipes use wrist-frame deltas for motion and absolute commands for the grippers.
Ordinary quantile normalization skips the two gripper action dimensions and all 16 state dimensions.
The history encoder has its own scaling file.

## Expert state history

Some flow experts read a [history of relative poses](expert_history.md). Their additional
`expert_proprio_stats.json` depends on the ordinary state normalization and the rolling-fragment catalog.
Check `model.expert_history.state` on the trainer.

For a new run based on the Optimist-Base action recipe, first adapt its training and statistics sources, compute
ordinary statistics using the corresponding `_compute_norm_stats` recipe, and build the matching training
catalog. Configure a **new** `model.expert_history.state.scaling_path`. Set `CATALOG` to the generated
`catalog-<id>.json` file. Run the history pass with the training recipe name.

```bash
TRAIN=optimist_base_action
python -m scripts.compute_expert_proprio_stats --config-name "$TRAIN" --catalog-path "${CATALOG:?}" --num-workers 0
```

The writer pools eligible starts, excludes padded history rows and records the catalog and normalization
provenance. It refuses an existing output file. Zero workers reads in the current process, which avoids a
dataset copy per worker. The training checks in [config_validation.py](../src/optimist/training/config_validation.py)
verify the expected provenance. Keep the matching catalog and ordinary statistics alongside the frozen
history file when reusing it for `optimist_action`.

## Widened action ranges

[`widen_norm_stats.py`](../scripts/widen_norm_stats.py) applies recorded factors to the quantile half-ranges of
a single key. It keeps the centers and any dimensions named by `--keep-dims`. For a custom action range, supply the factors
explicitly. Preserve the input directory and write
the result to a separate location.
