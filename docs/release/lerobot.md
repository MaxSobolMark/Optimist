# Direct inference in LeRobot

This optional integration needs the LeRobot checkout with `lerobot.policies.optimist`. A stock LeRobot
installation without that policy cannot run the example. The Optimist inference package contains the
native JAX runtime. The LeRobot policy accepts and returns PyTorch tensors in the same Python process.
Use the [training instructions](training.md) in a separate environment for training or fine-tuning.

## Run the offline example

Use Linux x86-64, Python 3.12, uv, an NVIDIA GPU with a driver that supports CUDA 13.2 and the
[system dependencies](../../README.md#installation). Start in the LeRobot checkout that includes
this policy. The `optimist` extra installs [optimist-robotics](https://pypi.org/project/optimist-robotics/)
with CUDA support. You do not need a separate Optimist checkout.

Accept the [model and LTX access terms](../remote_inference.md#prepare-and-serve-a-package) first.
If needed, run `hf auth login` after installation and before starting the replay.

```bash
uv venv --python 3.12 .venv-optimist
source .venv-optimist/bin/activate
uv pip install ".[optimist]"
export MODEL=CMU-AIRe/Optimist
CUDA_VISIBLE_DEVICES=0 python -m examples.optimist.replay "$MODEL"
```

Set `MODEL` to `CMU-AIRe/Optimist-Base` or a trusted local [Optimist package](optimist.md) to
use a different checkpoint. To build the runtime from a local Optimist checkout, replace the
install command with `uv pip install . "/path/to/Optimist/scripts/release/inference[cuda]"`.

The LeRobot factory reads `config.json` from the package root to identify the policy. Both models
ship the same selector, `{"type": "optimist"}`. The manifest selects the actual model. Older local
packages without this file still work through `OptimistPolicy.from_pretrained` and the replay example.

The example generates synthetic inputs, predicts one chunk and prints the shape of the first 12 proposed
actions. Nothing moves. The first load verifies the package and prepares the pinned LTX assets automatically.
Follow the [asset access instructions](../remote_inference.md#prepare-and-serve-a-package) if needed.
Leave JAX's CPU backend available for conversion. To run offline, supply a local package and a complete
`--ltx-snapshot PATH` or a previously prepared `--cache-dir PATH`, and add `--local-files-only`.

For a hosted package, set `MODEL` to a trusted Hub repository ID. The default revision can change
between loads. To pin the weights, optionally supply a full commit SHA with `--revision COMMIT_SHA`
or `revision=...` in Python. Omit the revision when loading a local package.

Both Optimist and Optimist-Base predict one action chunk per plan on one visible GPU.
To save predictions alongside the observed frames, use a new trial directory.

```bash
export TRIALS="$PWD/trials"
mkdir -p "$TRIALS"
CUDA_VISIBLE_DEVICES=0 python -m examples.optimist.replay "$MODEL" \
  --steps 90 --record "$TRIALS/synthetic-01"
```

To compare against a recording, use a different output directory and add `--episode segment.npz`.
See `docs/source/optimist.mdx` in the LeRobot checkout for the array layout, clock and calibration
requirements. Keep trial folders private. They include camera images, prompts and robot state.

## Predict a chunk directly

The native runtime also accepts synchronized NumPy or PyTorch observations. From the same LeRobot
checkout, reuse the example's synthetic inputs to make one prediction without starting a server.

```python
import os

from examples.optimist.replay import synthetic_ticks
from optimist.inference import OptimistRuntime
from optimist.inference.observation import ObservationHistory

model = OptimistRuntime.from_pretrained(os.environ["MODEL"])
history = ObservationHistory(model.metadata)
for tick in synthetic_ticks(46):
    history.append(tick)
prediction = model.predict(history.request())
print(prediction["actions"].shape)  # (90, 20)
```

For your own data, pass one measured tick at a time. Each tick needs a `timestamp` of shape `[1]`
in seconds, a float32 `observation.state` of shape `[1, 16]`, and three RGB images of shape
`[1, 3, H, W]` under `observation.images.top`, `observation.images.left_wrist` and
`observation.images.right_wrist`. Use uint8 pixels or float32 values in [0, 1]. Supply `task` and
optional `next_task` as one-element lists of plain instructions. Convert joints to calibrated
grasp poses before calling the native API. It expects the current left and right poses in the
left base frame, each with xyz in metres, an xyzw unit quaternion and opening from 0 to 1.

Wait for `history.ready` before predicting. At 30 Hz, 46 observations span the required 1.5 seconds.
Use increasing float64 timestamps. For a relative float32 clock, subtract the start time before
casting. Both interfaces reject float32 timestamps with magnitude at least 32,768 seconds because
the rounding can distort the spacing between frames. A gap over 0.2 seconds clears the history and raises an error. The LeRobot
policy can supply its own `max_gap_s`. Call `history.reset()` and `model.reset()` between episodes.
The output contains proposed actions. The caller decides when to request a new chunk.

## Inspect the chosen future

From the [Optimist console environment](../../apps/planner_harness/README.md), open the parent directory
of the recorded trials. Use its absolute path when switching shells.

```bash
python -m apps.planner_harness.console.server --watch-only \
  --rig apps/planner_harness/rigs/example.json --runs-dir "$TRIALS"
```

Choose the trial and open **Debug**. The observed side contains the original input frames. For synthetic
replay those frames were generated independently of the policy. For recorded replay they show what
happened when the episode was captured. Neither measures the effect of sending the new predictions to
the robot.

## Reproducibility

Reset at episode boundaries. A seed resets sampling. Independent GPU compilation has also changed
predicted actions in synthetic evaluations. For repeated comparisons on the same hardware and
software, keep a private JAX cache writable only by you. Set these variables before loading the model.

```bash
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/optimist/jax"
install -d -m 700 "$JAX_COMPILATION_CACHE_DIR"
export JAX_ENABLE_COMPILATION_CACHE=1
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=xla_gpu_per_fusion_autotune_cache_dir
```

The cache contains executable code. Never point it at a directory writable by other users.
Record the model revision, runtime versions and calibration digest with the observations.
The same cache cannot ensure identical predictions after a driver, model, device or software change.
