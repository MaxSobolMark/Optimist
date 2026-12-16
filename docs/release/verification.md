# Release verification

Use these checks for changes to training, data handling, packaging or serving. Run them in a Linux checkout
with matching MaxDiffusion and Qwix sources in the [development environment](../../README.md#installation).
For comparisons, use the same physical host, CPU allocation, runtime versions, seeds and inputs.
Record the source revisions or archive checksums and any local modifications. Keep reports outside the checkout.

## CPU environment

Run these commands from the repository root after [installation](../../README.md#installation).
The `tpu` extra selects CPU PyTorch wheels. A separate robot computer can use this environment
with its robot SDK.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --extra tpu --extra maxdiffusion --extra webapp
source .venv/bin/activate
```

## Offline checks

The two smoke tests below run without credentials, robot hardware or model downloads.
They do not verify the released weights, the Inkling checker or robot calibration.

### Try the planner offline

Run a scripted episode with the fake robot and policy server.

```bash
JAX_PLATFORMS=cpu python -m pytest -q -m manual apps/planner_harness/e2e_test.py
```

Expect one passing test. See the [planner harness](../../apps/planner_harness/README.md) for an interactive trial.

### Check a model offline

Check training, checkpoint restore and inference with a small synthetic action model.
This requires Linux `taskset` from `util-linux`.

```bash
reports=$(mktemp -d)
python -m scripts.release.matrix --workers 1 --config optimist_action --output "$reports/matrix.json"
```

Expect one verified recipe.

### Full offline suite

1. Follow [Contributing](../../CONTRIBUTING.md#tests) for the non-manual suite and joint model tests.
   Run the [planner trial](#try-the-planner-offline) separately. Check skipped tests individually.
2. Reinstall with `uv sync --locked --no-editable --extra tpu --extra maxdiffusion --extra webapp` in a
   disposable environment. Follow the [installed package check](../../.github/workflows/test.yml) from an
   unrelated directory. It checks all four imports, YAM forward kinematics, the vocabulary and a data transform.
3. [Inventory recipe assets](assets.md) and compare paths, roles and consumers to the previous report. Review any
   changes to configuration values and model or data contracts separately.
4. Run the numerical checks below from the checkout in the activated environment. Use a new output directory
   for each revision. A failed comparison may still write its report, so require a zero exit code too.

```bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
reports=$(mktemp -d)
python -m scripts.release.restart --output "$reports/restart.json"
python -m scripts.release.restart --plot-rng --output "$reports/plots.json"
python -m scripts.release.matrix --workers 4 --output "$reports/matrix.json"
```

For a single training recipe, add `--config NAME` to the matrix command. Reduce worker count on smaller hosts.
To compare revisions, repeat each command with a fresh output path and `--baseline` pointing to the corresponding
previous report. Check for an unchanged recipe set when running the complete matrix.

| Check | What must match |
| --- | --- |
| Restart | Five real trainer updates in a single process versus three followed by two in a fresh process. Compare each input batch, random key, validation output, training metric, optimizer state, model parameter and exponential moving average. |
| Plot draws | Repeat with a callback that consumes a random draw on scheduled plots. Also restart after one and two updates to check final-only plots and validation on the first resumed update. |
| Recipe matrix | For each training recipe, verify parameters changed on partially masked prompts, save after two updates, restore and compare the third update to uninterrupted training. Check that serving restores the expected weights, then fingerprint an inference result. |

The restart baseline comparison pins the **uninterrupted** path. Each candidate must also reproduce its own
uninterrupted path after restart. The matrix compares its complete report when given a baseline.
Investigate the first mismatching value before changing a reference. A different CPU can change floating-point
results on the first update. Reproduce on the same host before attributing a mismatch to a code change.

These checks use small models, synthetic inputs and initial weights, a single CPU device and local Orbax storage.
They bypass observation encoding and external services. The teacher and trunk use synthetic weights.
The action and value checks use supplied future latents. Only a baseline comparison tests whether inference
outputs changed across revisions. A matrix pass does not exercise the full trainer loop for
every recipe. The restart check uses one EMA video recipe. The baseline comparison feeds fixed batches directly.
With `--plot-rng`, the real local queue publishes the same five batches in bundles of two, two and one.
The check restarts after one, two and three updates, covering both partial bundles and a bundle boundary.
Both restart checks verify that generation metrics reach the logging call once per scheduled sample,
including between regular training logs. The fixture substitutes precomputed observations for pixels and
mocks the VAE and the generation input check. It does not test pixel decoding or the W&B service.

### Optional trainer diagnostics

The released trainers read latent queues. Leave `val_action_gen_interval`, `val_video_gen_interval` and
`num_train_loss_eval_batches` at zero. The generation samplers need observation pixels and the training-loss
evaluation loader reads raw video. The registry includes no separate held-out producer. A custom trainer
with `heldout_loss_queue` needs a producer for that queue. Students under PDD distillation use a different
objective and do not support these diagnostics.

### Validation videos

`--validate-only` reads saved updates in ascending order. A one-update run may save trained weights
at label zero. Legacy initialization markers at zero lack training metadata and are excluded.
Each checkpoint gets a key derived from its label and the configured seed. Selecting fewer checkpoints
preserves the others' random draws for fixed inputs. A custom held-out queue runs only during training.

The queue trainers omit the VAE and encode prompt tokens in a separate producer. Plots read raw episodes.
Video plots require a full video output head, `--model.include-vae`, `--model.backbone.vae-include-decoder`
and the matching frozen weights at `model.backbone.vae_params_path`. Value-only plots need the encoder.
For joint data, configure precomputed text features in place of the online text encoder.

For a full-depth video model, prepare a separate validation configuration with compatible checkpoint
shapes and a held-out split. The `optimist_base_video` recipe uses a resolved dataset manifest. That manifest
pins the factory settings. The [validation embedding helper](../../src/optimist/training/config/data_config_utils.py)
requires independent discovery with `data.resolved_datasets_path=None`. Every source must provide a
`text_embeddings_dir` field. Keep the training manifest intact and verify that the validation episodes
are disjoint from the training population.

Use a host with enough memory for the model, its VAE and the validation samples. Clear any CPU-only JAX
settings before running on an accelerator. Prepare the following inputs.

- A seed directory containing the saved numeric steps. Choose step labels present in those directories.
- A precomputed store covering the held-out Now/Next prompts. Use the matching LTX text encoder and projection.
  `prompts.json` maps each string key to its prompt. Each key needs `<key>.npy` with the token features
  and `<key>.mask.npy` with one validity flag per token.
- A device mesh that fits the host. The number of FSDP devices must divide the available device count.

For a qualitative comparison, use [compare_video_validation.py](../../scripts/compare_video_validation.py)
with both checkpoint specifications. Set `VALIDATION_CONFIG` to your registered validation configuration,
`STEP_A` and `STEP_B` to the numeric steps, `CHECKPOINT_DIR` to their shared seed directory, `PROMPT_STORE`
to the prompt directory and `FSDP_DEVICES` to the number of devices per shard group. The script logs to
Weights & Biases by default. Review the logging destination before running.

```bash
python -m scripts.compare_video_validation \
  --model-a.config-name "${VALIDATION_CONFIG:?}" --model-a.checkpoint-dir "${CHECKPOINT_DIR:?}" --model-a.step "${STEP_A:?}" \
  --model-b.config-name "$VALIDATION_CONFIG" --model-b.checkpoint-dir "$CHECKPOINT_DIR" --model-b.step "${STEP_B:?}" \
  --include-vae --text-embeddings-dir "${PROMPT_STORE:?}" --fsdp-devices "${FSDP_DEVICES:?}" --num-trajectories 1
```

The panels display `A step N` and `B step M` by default. W&B retains the full configuration names and checkpoint
paths in the run metadata. Use `--model-a.label` and `--model-b.label` to supply short, single-line labels.
The script checks that both labels fit before restoring either checkpoint. The two recipes must share the data
factory, normalization assets and model input layout. Both models see the same validation samples and one
matched random key per sample.

For video validation with a reference action dataset, use `--video-validation-action-reference-config-name`
with `--validate-only`. Comparing plots to the training split with `--num-val-train-trajectories` also
requires `--validate-only`, enabled plots, a positive `--num-val-trajectories` and a single dataset factory
with `discover_split`. Joint datasets do not support train-seen plots.

## Real dataset checks

For the original Molmo YAM data, [verify the terminal frames](assets.md#molmo-yam-terminal-frames)
before loading the dataset. To check shared-video offsets separately, set `OPTIMIST_V3_TEST_ROOT`
to a local v3 LeRobot tree where the first two episodes share a video for the first camera.
Episode 1 must start at a nonzero offset and contain at least 11 frames. Run from the repository root.

```bash
data=packages/optimist-data/src/optimist_data
python -m pytest -q -rs -m manual "$data/lerobot_dataset_gcs_utils_test.py::test_v3_decode_and_row_offset_match_direct_read"
```

Expect one pass. The test compares frame 10 of episode 1 with a direct TorchCodec decode and checks the
timestamp against the corresponding Parquet row. An unset variable skips the test.

## Restart behavior

The trainer labels each checkpoint with the zero-based index of the last update. It stores the next JAX random
key as Orbax step metadata, including draws for scheduled diagnostics and plots. A plot requested only because
a run ended has no effect on a later continuation. Checkpoint zero with a saved key represents one completed
update. A legacy initialization marker at zero starts fresh. For older positive steps without a key, the trainer
logs a warning and starts the random stream from the configured seed. The trainer requires a readable Orbax
step record (`_CHECKPOINT_METADATA`) even when that record predates key tracking. An absent or unreadable step
record or a malformed key stops restoration.
If the requested update count has already been reached, the trainer exits before opening the queue.

For latent training with checkpointing enabled, start each run with an isolated queue and a single trainer.
The producer writes an immutable payload before publishing its ticket. Each host records tickets in consumption
order before removing them from the pending queue. The checkpoint stores all host positions and a checksum.
On `--resume`, use the latest checkpoint and the same queue, host count, local batch size and encoding.
If the run stopped before its first save, follow the
[initial recovery instructions](training.md#resume-and-verify) and check the first replayed batch on each host.
The trainer replays outstanding claims before taking new tickets. Check batch hashes before comparing outputs.
Legacy checkpoints without positions require a fresh queue and cannot reproduce the original input order.
Do not mix old loose bundles and new tickets in a training queue.

Now/next video and action training use one prompt per clip. Point both producers and trainers at
fresh training queues when switching from five-slot training. A queue with a different
prompt layout fails the encoding check. Use model weights for a warm start if the old queue is
incompatible. A warm start does not restore the optimizer or the previous sample position.
Flora IQL keeps its single-slot encoding. Action serving keeps the five-slot request layout.

Budget for waiting bundles, partial bundles and up to two checkpoint intervals of consumed payloads.
For example, at 2.26 GiB per global batch and 2,500 updates between saves, two intervals take about 11 TiB.
Cleanup runs when the trainer finishes a pending save or reopens its queue after a crash. If a completed run
exits before opening the queue, interrupted cleanup waits until the run is extended or the root is retired.
Keep the entire root until no further restarts are needed. A producer crash before publishing a ticket can
leave an unreferenced payload. Producer sampler recovery is independent and can publish duplicate examples.
With checkpointing disabled, consumption still retires bundles without a replay guarantee.

## Before distribution or production use

- Recreate the environment from a fresh checkout or extracted archive. Confirm that the intended audience
  can obtain both forks, LeRobot and the locked packages. In the activated environment, verify that
  `python -m scripts.serve_policy --help` lists the options in the [serving guide](../remote_inference.md#start-the-server).
- Check archive contents, licenses, attribution and access rights. Exclude credentials, local machine
  settings, model weights and recordings from the source archive.
- Verify the [dataset and model prerequisites](assets.md) against actual files. Compare sample identities,
  timestamps, camera order, padding, actions, labels, normalization and encoded latents on representative data.
- On the target accelerator topology, run an isolated producer and trainer with scratch queues and checkpoints.
  Check all hosts, device placement, finite updates, validation outputs, sampler recovery and restart under
  interruption. Compare to the same inputs on the reference implementation.
- Restore a representative full checkpoint, verify any expert merge and exercise the serving protocol with
  recorded observations. Check action units, timing, prompt changes, stale responses and episode boundaries.
  Treat live deployment and hardware qualification as separate steps.
