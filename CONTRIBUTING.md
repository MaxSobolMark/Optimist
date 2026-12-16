# Contributing to Optimist

For a bug report, include the source revision or archive checksum, backend, device count, recipe, failing command
and a small reproducer. Remove credentials, private paths and sensitive robot recordings. Identify the first incorrect
batch, training step or request if possible.

## Development environment

Follow [Installation](README.md#installation). Keep dependencies consistent with `uv.lock` and use the
matching MaxDiffusion and Qwix sources under `third_party/`. The examples use the activated project environment.

```bash
uv lock --check
ruff check src packages scripts apps
ruff format --check src packages scripts apps
```

Limit automatic formatting to files you changed. The historical files under [data_pipeline](data_pipeline/README.md)
document the original processing runs. Keep reusable conversion, validation and statistics logic in `scripts/`.

## Tests

Use the [editable development environment](README.md#installation) with the appropriate backend.
If you installed with `--no-editable` for the packaging check, repeat the same `uv sync` command without
that flag before running pytest. Collecting the installed and checkout copies of package tests together
causes import mismatches. Start with a focused behavioral test.
For example, a change to the serving CLI should exercise the actual flag parser.

```bash
JAX_PLATFORMS=cpu python -m pytest -q scripts/serve_policy_test.py
```

Run broader checks when a change affects shared behavior. The project suite includes the applications
and the workspace packages. Adjust worker count for available memory.

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q --strict-markers -m "not manual" src packages scripts apps
```

The [pull request workflow](.github/workflows/test.yml) runs several memory-intensive files separately
and checks joint masking, loss and cached inference. On a sufficiently large worker, run the full joint suite against the
backbone and the pinned MaxDiffusion fork.

```bash
JAX_PLATFORMS=cpu python -m pytest -q \
  src/optimist/video_prediction/joint/model_test.py \
  src/optimist/video_prediction/backbones/ltx_test.py \
  third_party/maxdiffusion/src/maxdiffusion/tests/joint_mot_test.py \
  third_party/maxdiffusion/src/maxdiffusion/tests/ltx2_joint_test.py
```

Select manual tests individually after checking their data and hardware requirements.
The [offline planner trial](docs/release/verification.md#try-the-planner-offline) uses a fake rig and policy.
GPU kernel tests need a GPU-enabled environment.

## Review checklist

- Describe the behavior being changed and the reason. Include the failing case or a regression test.
- For data changes, check episode boundaries, frame timing, padding, camera order and normalization.
  For model changes, compare deterministic outputs, gradients and checkpoint restoration on the same inputs.
- For serving changes, test request metadata, state isolation across episodes, and handling of invalid requests.
- Keep configuration names, checkpoint paths and public request fields stable unless the change explicitly
  updates them. Document any new assets and the commands that consume them.
- Report checks run, skipped checks and remaining limitations. Keep recordings and large artifacts out of Git.

Optimist builds on [Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi).
See [LICENSE](LICENSE) and preserve attribution in derived code.
