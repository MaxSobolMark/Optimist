# Train or fine-tune Optimist

For a first distributed run, follow the [Molmo YAM example](molmo.md). It prepares one dataset and
trains fresh experts on the released Optimist video model. The full recipes below use multiple sources.

Choose a starting point below, prepare the data and run a short training and restore check. Start with
the [offline model check](verification.md#check-a-model-offline) if you only want to exercise the code.
The real recipes require separate data, model assets and distributed workers.

| Goal | Recipe | Video source | What changes |
| --- | --- | --- | --- |
| Train or adapt the teacher | `optimist_base_video` | Converted LTX-2.5 or [Optimist-Base](optimist-base.md) | Video model including gripper conditioning. Text connector stays frozen. |
| Distill a teacher | `optimist_distill` | Teacher EMA or Optimist-Base | Student backbone and PDD heads. Teacher stays frozen. |
| Train or adapt the Base action policy | `optimist_base_action` | Teacher EMA or Optimist-Base | Action expert only |
| Train or adapt the distilled action policy | `optimist_action` | Distilled student or [Optimist](optimist.md) | Action expert only |
| Train or adapt the candidate scorer | `optimist_value` | Distilled student or Optimist | IQL experts and value heads, with target updates |

When starting from upstream weights, **train the teacher first**. For Optimist, distill the teacher,
then train the action expert and scorer. These two stages can run independently with the same frozen
student and separate queues. For Optimist-Base, train the action expert directly on the frozen teacher.
A trained package lets you enter at a later stage. Record the actual source step, manifest digest,
conventions and statistics for every run.

## Choose the starting weights

Use Bash from the source root after [installation](../../README.md#installation). Define these recipe
names wherever you run the commands. For TPU workers using Cloud Storage, match the
[launcher environment](../../src/optimist/tpu/code_sync.py) used for the checkpoint recovery check.
Include `--extra rlds` for the TensorFlow filesystem backend, even for LeRobot data.

Recipes and their producer, serving and statistics variants use descriptive names. When adapting
existing scripts, update the recipe argument and check any paths derived from it. Existing storage
objects are never renamed automatically. Use fresh plans and queues when changing inputs.

```bash
uv sync --locked --extra tpu --extra maxdiffusion --extra rlds
source .venv/bin/activate
```

The [training launcher](../../scripts/release/train.py) takes
weight options **before** the recipe and ordinary trainer overrides **after** it.

```bash
export VIDEO=optimist_base_video
export STUDENT=optimist_distill
export BASE_ACTION=optimist_base_action
export ACTION=optimist_action
export VALUE_TRAIN=optimist_value
python -m scripts.release.train --help
python -m scripts.train_value_function "$ACTION" --help
python -m scripts.produce_latent_bundles --help
```

Choose **one** block below per run. It sets `TRAIN` and the Bash array `START` for the
[worker commands](#run-two-updates). Set the variables used in that block to real paths first.
Bash arrays are local to one shell. Repeat the selection on each trainer host.

- `BASE` and `OPTIMIST` are trusted local [package directories](assets.md#inference-packages)
  containing `manifest.json`. Make the same files available on every trainer host. The launcher
  verifies the full package on each host, including the scorer for Optimist. It accepts no Hub ID here.
  Stage locally when practical. On a shared file system 64 readers hashing the same 72.2 GB package
  can request over 4.6 TB before loading the training tensors.
- `TEACHER_STEP` and `STUDENT_STEP` are your own **numeric Orbax step directories** containing `params/`.
  For example, 20,000 teacher updates give step `19999` with the teacher EMA and 250
  distillation updates give step `249` with the distilled student. Do not append `/params` to `--video-step`.
- These choices initialize a new optimizer and schedule. For an interrupted run, follow
  [resume and verify](#resume-and-verify) instead of starting a fine-tune.

### Fine-tune an expert

For both action policies, the package supplies initial weights. Before running the trainer, prepare
[training statistics](#finish-action-normalization) for your catalog. The serving copy of the history
statistics omits provenance that training verifies. Compare the scales with the original package
before interpreting differences in the predicted motion.

Start from the trained Optimist action expert and its frozen video model.

```bash
TRAIN="$ACTION"
START=(--package "${OPTIMIST:?}")
```

For the IQL scorer, use `TRAIN="$VALUE_TRAIN"` with the same package. This loads the value experts
and targets from `value/19999/` and video features from `policy/99999/`. For Optimist-Base, use
`TRAIN="$BASE_ACTION"` and `START=(--package "${BASE:?}")`.

To pair trained experts with your own compatible frozen video model, include both sources.
For example, use `START=(--package "${OPTIMIST:?}" --video-step "${STUDENT_STEP:?}")` for the
Optimist action expert or scorer. Use a teacher step with Optimist-Base.
Check feature compatibility on recorded examples before a longer run. Matching parameter shapes alone cannot establish equivalent behavior.

### Train a new expert

Train a new Optimist action expert on your own frozen student.

```bash
TRAIN="$ACTION"
START=(--fresh-experts --video-step "${STUDENT_STEP:?}")
```

For the scorer, set `TRAIN="$VALUE_TRAIN"`. For the Optimist-Base action expert, use
`TRAIN="$BASE_ACTION"` and
`START=(--fresh-experts --video-step "${TEACHER_STEP:?}")`. To take just the frozen video weights
from a package, replace `--video-step` and its argument with `--package "${OPTIMIST:?}"` for the
Optimist action expert or scorer. Use `--package "${BASE:?}"` for the Optimist-Base action expert.
With `--fresh-experts`, choose exactly one video source.

### Train the video model

To train the teacher, start from a full conversion of the upstream
[LTX-2.5 Diffusers snapshot](https://huggingface.co/Lightricks/LTX-2.5-Diffusers/tree/a97165959b05f5eb52a9f40f19c55957e334abe9).
Obtain access first. Set `LTX_SNAPSHOT` to the local snapshot root and `CONVERTED` to a new output path
on storage with space for both the source and converted weights. The conversion needs
`transformer_full/`, `connectors/` and `vae/` with their configurations, indexes and weight files.
The producer also needs `text_encoder/` and `tokenizer/`. Verify the snapshot revision before converting.
The full converter records the revision you pass and checks model shapes. Using `--vae-only` or the
inference cache alone leaves out the initial transformer.

```bash
JAX_PLATFORMS=cpu python -m scripts.convert_ltx25_backbone \
  --checkpoint-dir "${LTX_SNAPSHOT:?}" --revision a97165959b05f5eb52a9f40f19c55957e334abe9 \
  --output-dir "${CONVERTED:?}"
```

Check for `params/`, `vae_params/`, `text_projection.npz` and `metadata.json`. Only `--ltx-params`
takes the converted `params/` directory directly. This starts without any trained Optimist weights.
The gripper encoder starts at its initial values.

```bash
TRAIN="$VIDEO"
START=(--ltx-params "${CONVERTED:?}/params")
```

Alternatively, fine-tune the trained Optimist-Base video backbone including its gripper encoder.
This ignores the action expert in the Base package.

```bash
TRAIN="$VIDEO"
START=(--package "${BASE:?}")
```

### Distill a teacher

Use the teacher EMA for both student initialization and the frozen teacher. Configure
`model.pdd.negative_text_embeddings_path` to the matching negative prompt `.npy` file with its
sibling `.mask.npy` available to every trainer. The full LTX conversion does not generate these files.
Use `uncond_ltx_negative.npy` and `uncond_ltx_negative.mask.npy` from a verified Optimist-Base
package with the same LTX revision, or obtain the matching pair separately. The upstream snapshot
alone is insufficient for distillation.

```bash
TRAIN="$STUDENT"
START=(--video-step "${TEACHER_STEP:?}")
```

Alternatively, use `TRAIN="$STUDENT"` and `START=(--package "${BASE:?}")`. The launcher takes
the teacher and both negative prompt files from that package. Keep all three immutable through
the last update and every restart.

## Prepare the inputs

The launcher changes how the trainer obtains weights. It leaves the recipe's data, batch size,
learning rate, schedule, freeze rules and storage settings in effect. Review them before fine-tuning.
Set `REPORT_DIR` to an existing private directory and use a new report filename each time.
Choose the producer for your selected trainer.

```bash
case "${TRAIN:?}" in
  "$ACTION"|"$BASE_ACTION") PRODUCER="${TRAIN}_producer" ;;
  "$VIDEO"|"$STUDENT"|"$VALUE_TRAIN") PRODUCER="$TRAIN" ;;
  *) echo "Unknown training recipe" >&2 && exit 1 ;;
esac
python -m scripts.release.assets --output "${REPORT_DIR:?}/assets.json"
```

Inspect the [inventory](assets.md#inventory-a-checkout) for **both** selected recipes. Adapt the
[registered paths](../../src/optimist/training/config/configs/ltx.py) on every worker, including
producer paths and any statistics recipe. Replace example locations before access. Use writable caches
and isolated output paths under your control. Keep the source snapshots and initial weights read-only.

| Field | Required input |
| --- | --- |
| `model.backbone.backbone_kwargs_path` and `model.backbone.vae_params_path` | Converted `metadata.json` and `vae_params/` |
| `data.online_text_encoder.encoder_path` | Directory containing `text_encoder/` and `tokenizer/` |
| `data.online_text_encoder.projection_path` | Matching `text_projection.npz` |
| `data.assets.assets_dir` | Statistics root containing `joint/norm_stats.json` for the selected representation |
| `latent_queue.root` | New shared queue for this producer and trainer only |
| `checkpoint_base_dir` and worker caches | Writable paths separate from packages, inputs and other runs |

For TPU training keep `checkpoint_base_dir` on `gs://`, even when overriding the trial directory.
All workers must see the same queue. Use shared POSIX storage or a dedicated `gs://bucket/prefix`
with soft delete disabled. Check the bucket policy before using it. Queue churn can otherwise retain
large volumes of deleted data.

For package-based starts, [prepare the shared LTX assets](../remote_inference.md#prepare-and-serve-a-package)
on a staging host if needed. The resulting revision directory contains `ltx25_backbone/` with the VAE
and metadata, `ltx25_text_encoder/` and `text_projection.npz`. Keep linked encoder files accessible
to all workers. The producer builds batches independently of `START`. It reads the registered recipes
and has its own sampler checkpoints. Never pass trainer weight flags to the producer.

### Data and labels

Every starting point, including a model package, needs a [training mix](../../data_pipeline/README.md#build-a-new-training-mix).
For each [selected source](assets.md#source-coverage), supply converted episodes, the configured
[prompt variants](../../data_pipeline/labelling/prompt_variants/README.md), timing and exclusion files.
Check episode IDs, timestamps, camera order, poses, actions and prompts on representative clips.
If your mix includes MolmoAct2 YAM, [install and verify the terminal table](assets.md#molmo-yam-terminal-frames)
before building caches or sampling plans. For RoboCOIN, [prepare the loader caches](assets.md#robocoin-loader-cache).

| Recipes | Additional inputs for the registered mix |
| --- | --- |
| Teacher and student | The same Now/Next tables and reviewed mistake windows. Give each run its own queue. |
| Both action experts | Frozen Now/Next tables, recorded poses and [arm geometry](../../data_pipeline/arm_geometry/README.md). Supply the configured per-episode calibration and quality tables separately. No mistake windows. |
| IQL scorer | Terminal labels and timing for RL transitions. Pair `data.flora_step_tables_dir` (`steps/`) with `data.flora_step_goals_dir` (`goals/`) for every included source. The loader computes step returns and the producer encodes successor observations. No Argus or mistake windows. |

**Now/Next tables.** Use the [label builders](../../data_pipeline/README.md#labels-for-training)
or supply aligned tables. Set `data.flora_step_tables_dir` for the configured Flora sources and
`data.argus_step_tables_dir` for ABC, AgiBot Beta, AgiBot World, MolmoAct2 YAM and RoboMIND 2.0.
These five also need `step_arms`. [Generating Argus labels](../../data_pipeline/labelling/argus/README.md)
may require access from the maintainers. To rebuild from compatible outputs, keep dense Parquet
steps, episode maps and raw responses for arm attribution.

**Video sampling.** The archive omits the [reviewed windows](../../data_pipeline/labelling/mistake_mining/README.md).
Check each [window file](../../packages/optimist-data/src/optimist_data/rolling_fragments/mix.py)
against episode positions, lengths and inclusive clip-start ranges. The recipe adds four copies of
selected starts. To train without these files, set `rolling_fragment_upsampling=None` on the teacher
recipe before deriving the student recipe and rebuild the plan. This changes the sampling distribution.

[Verify Flora annotations](../../data_pipeline/README.md#verify-prepared-flora-annotations) against the
converted episodes. For the scorer, [build goals](../../data_pipeline/labelling/flora_relabels/README.md)
from reviewed alternatives and audit decisions. The corrected tables exclude 13 FineART alternatives
that produced the original instruction. Use a new catalog and queue after changing labels.

### Normalization before planning

The producer needs ordinary statistics even for video and scorer training. For fresh discovery set
`data.resolved_datasets_path=None` on the training, statistics and producer recipes. A training
manifest pins a different source selection. Configure the source roots and label tables first.
The [statistics builder](../../scripts/compute_norm_stats.py) selects the `all` split on discoverable
sources, including held-out episodes, and removes the static-clip filter. To keep held-out data
separate, point discovery at a training-only copy.

Choose the statistics configuration for the selected trainer in the same Bash session.

```bash
case "${TRAIN:?}" in
  "$VIDEO"|"$STUDENT"|"$VALUE_TRAIN") STATS_CONFIG="$TRAIN" ;;
  "$BASE_ACTION"|"$ACTION") STATS_CONFIG="${BASE_ACTION}_compute_norm_stats" ;;
  *) echo "Unknown training recipe" >&2 && exit 1 ;;
esac
```

If the mix contains RoboCOIN, [build both loader caches](assets.md#robocoin-loader-cache).
Use a fresh shared directory `STATS_ROOT` for each row below. Compute once per row when the
recipes share the same sources and representation.

| Recipes | Chunk deltas | Sources and scaling |
| --- | --- | --- |
| Teacher and student | `[30, 20]` | Base-frame motion, z-scores. The statistics pass excludes Human-1M and OpenNeoData UMI because they lack usable arm poses. Both remain in video training. |
| IQL scorer | `[90, 20]` | Base-frame motion, z-scores over the scorer's own sources. |
| Both action experts | `[90, 20]` | Wrist-frame motion, quantiles. Configure `optimist_base_action_compute_norm_stats` for the action mixture. |

```bash
python -m scripts.compute_norm_stats --config-name "${STATS_CONFIG:?}" --output-dir "${STATS_ROOT:?}"
```

Check `$STATS_ROOT/joint/norm_stats.json` for finite `state` (16), `actions` (20) and
`actions_chunk_delta` statistics with the shape above. Set `data.assets.assets_dir` to
`$STATS_ROOT` on the producer and trainer. Keep this raw file separate from the checkpoint copy,
where the loader has already remapped the action keys.

For the two action recipes only, set `model.expert_history.state.scaling_path` to a new
`$STATS_ROOT/expert_proprio_stats.json` and [finish action normalization](#finish-action-normalization)
after building the catalog. See the [normalization guide](../norm_stats.md) for sampling details.

## Build a sampling plan

This example uses 64 producer hosts with four TPU chips each and eight samples per chip, so each
plan host reads 32 samples per producer step. The trainer runs separately with 64 hosts and 32-way
FSDP. These are example layouts. Adapt the plan, worker counts, caches and queue configuration to
your deployment. See [TPU launch guidance](#launch-on-a-tpu) before provisioning.

**Check batch size on both sides.** The action recipes use global batch 1,024 and IQL uses 512.
Video and distillation default to 2,048. On 256 v5e chips with 32-way FSDP and the
[TPU launcher defaults](../../scripts/run_on_tpu.py), both recipes completed two updates at
2,048 with finite losses. We repeated eight real clips across the two batches and checked that
trainable weights and optimizer state changed while frozen weights stayed fixed. This short check
excluded checkpoint writes, evaluation and a full training mixture.

**Budget memory on your own hardware.** A separate compile with abstract inputs at 2,048 gave
the estimates below. Each chip had 15.75 GiB available. Neither column measures peak memory during training.

| Recipe | Sum of JAX buffer estimates | TPU driver lower bound |
| --- | ---: | ---: |
| Teacher training | 14.66 GiB | 13.23 GiB |
| Distillation | 16.46 GiB | 15.11 GiB |

The JAX sum adds arguments, outputs and temporary buffers and subtracts aliases. It exceeded our
90% screening threshold for both recipes and even exceeded chip capacity for distillation.
The gap between JAX and driver estimates for temporary buffers matched the fragmentation the
driver already includes. This may account for some of the overestimate. We relaxed the 90%
cutoff for the two-update checks only. Distillation has little headroom even using the lower bound.

**For more headroom, start at 1,024.** Both recipes also completed short runs at this size.
Set `batch_size=1024` in the video recipe shared by producer and trainer and verify the derived
student settings. A trainer-only override leaves the producer using the original batch.
The [ordinary memory probe](../../scripts/probe_peak_hbm.py) excludes PDD.

On the same 256-chip v5e layout, the Optimist action update at batch 1,024 compiled at an estimated
11.89 GiB per chip (75.5%). The IQL update at batch 512 compiled at 11.09 GiB (70.4%).
These estimates use abstract batches and exclude startup and input processing. Check memory
on your own layout before training.

A separate short Optimist action run used the producer and trainer in sequence on those 64 hosts, with
a subset of MolmoAct2 YAM and four updates per queue bundle. It ran two updates, restored the
checkpoint in a new process and completed the third update from the same bundles. The check
covered the saved random key, optimizer counters and the next row on every host. It does not
establish full-mixture throughput or long-run convergence.

Set `latent_queue.num_consumer_hosts` to the trainer host count. The global batch and microbatch
must divide evenly across trainer devices. Each producer host step must be a multiple of the trainer
host batch and divide the number of samples in one queue bundle. For multiple producer pods, assign
distinct producer IDs and sampler paths, and set `--plan-host-offset` so their ranges cover the plan once.

For fresh discovery set `data.resolved_datasets_path=None` in the selected producer recipe. Choose a
new shared `PLAN_ROOT`. Run once, using the same sources, filters and eligibility prefix throughout.

```bash
export OPTIMIST_SHARD_ELIGIBILITY_PREFIX="${PLAN_ROOT:?}/eligibility"
python -m scripts.compute_shard_eligibility --config-name "${PRODUCER:?}" &&
  python -m scripts.build_rolling_fragment_catalog --config-name "$PRODUCER" \
    --output-dir "$PLAN_ROOT/train" --num-hosts 64 --host-step-samples 32 --rediscover-datasets
```

Check the number of synchronized steps **before launching**. In this example one producer step
across the plan provides 64 × 32 samples. The plan must cover at least `batch_size × num_train_steps`
usable samples across all consumers, with enough bundles reaching each trainer host. A producer
can finish its epoch successfully while the trainer still waits for more data. For a smaller mix,
shorten the training run or explicitly allow repeated sampling with `rolling_fragment_repeat_epochs=True`
and `rolling_fragment_require_full_epoch=False` on the producer. Monitor all consumer queues.

Set `data.resolved_datasets_path` in the
producer and trainer to the emitted manifest. Under `$PLAN_ROOT/train` set `rolling_fragment_catalog_path`
to `catalog-<id>.json`, `rolling_fragment_epoch_plan_path` to `epoch-0-<plan-id>.json` and
`rolling_fragment_host_runtime_directory` to `host-runtime-<plan-id>`. Rebuild older catalogs, plans
and host bundles together for version 7.

### Finish action normalization

For **both action experts**, run the [own-motion history pass](../norm_stats.md#expert-state-history)
with `optimist_base_action`. Only this recipe has a matching statistics recipe. Set `CATALOG` to the new
action catalog. Configure both experts with the same ordered sources, resolved manifest, action statistics
root and history output path `$STATS_ROOT/expert_proprio_stats.json`. Keep the files at these paths.

```bash
python -m scripts.compute_expert_proprio_stats --config-name "${BASE_ACTION:?}" \
  --catalog-path "${CATALOG:?}" --num-workers 0 &&
  python - "${STATS_ROOT:?}/expert_proprio_stats.json" <<'PYTHON'
import hashlib
import sys

from etils import epath

print(hashlib.sha256(epath.Path(sys.argv[1]).read_bytes()).hexdigest())
PYTHON
```

Save the digest with the run for later merging. The trainer checks the recorded catalog ID and ordinary
normalization path. The serving copy of
`expert_proprio_stats.json` has redacted provenance and cannot be used directly as a training file.
For new data, recompute both ordinary and history statistics. If you have the original frozen training
statistics, retain their original catalog and normalization provenance.

**Changing scaling changes the meaning of learned actions.** When preserving learned behavior, compare
the numerical quantiles and scales for action deltas and history features against
`policy/99999/assets/joint/norm_stats.json` and `policy/99999/assets/expert_proprio_stats.json` in
the package. Compare raw `actions_chunk_delta` with the corresponding remapped `actions` values.
Resolve differences before treating the new policy as equivalent. Compare predicted motion
on identical observations as well.

## Run two updates

Set `SAMPLER_ROOT` to a new shared location for producer positions and `TRIAL_DIR` to a **new**
shared path for trainer checkpoints. Set these on their respective workers. Keep them separate from
the fresh queue, packages and any existing run. On each producer host run the following command with the selected `PRODUCER`.

```bash
python -m scripts.produce_latent_bundles "${PRODUCER:?}" --tpu-run \
  --producer-id train --checkpoint-dir "${SAMPLER_ROOT:?}/train" --plan-hosts 64 --samples-per-chip 8
```

Monitor producer logs and queue progress for all trainer hosts. On every trainer host use the same
`TRAIN` and `START` selection, with identical inputs and configuration.

```bash
python -m scripts.release.train "${START[@]}" "${TRAIN:?}" --tpu-run --no-wandb-enabled \
  --checkpoint-dir-override "${TRIAL_DIR:?}" --num-train-steps 2
```

Use only one trainer per queue. Check finite training losses and a committed `$TRIAL_DIR/1` with
`_CHECKPOINT_METADATA` and saved parameters. Steps are zero-based. A short run exercises the input pipeline, updates and saving.
The registered recipes disable periodic validation. Evaluate held-out performance separately.

## Resume and verify

**If training stopped before the first checkpoint**, first confirm every trainer process has stopped.
Check that the original checkpoint directory exists and is empty except for an optional
`wandb_id.txt`. Each trainer host must have an uncommitted journal in the original isolated latent
queue. Use the same training command on every host, adding `--recover-initial` after the recipe name.
For the two-update trial above, run

```bash
python -m scripts.release.train "${START[@]}" "${TRAIN:?}" --tpu-run --no-wandb-enabled \
  --checkpoint-dir-override "${TRIAL_DIR:?}" --num-train-steps 2 --recover-initial
```

This initializes the model and optimizer again and replays each host's claimed data from its first row.
Any updates made before the crash must run again. Keep the original seed, weight sources, data, queue,
batch size and host layout. The queue identifies the input encoding and topology, but cannot verify which
seed or weights you originally chose. Remove `--recover-initial` once a checkpoint exists. If the directory
contains a partial write or a journal is missing, preserve the evidence and investigate before retrying.
Do not clear a checkpoint directory or journal to force recovery.

**Check the saved step before passing `--resume`.** The release launcher requires a resumable
checkpoint and rejects `--overwrite`. It warns that the saved run takes precedence over the supplied
initial weights. Calling `scripts.train_value_function` directly without a resumable checkpoint can
start a fresh run even with `--resume`. Keep the same immutable source arguments.
In particular, distillation reloads the frozen teacher independently of the saved student. Use exactly
the same teacher, negative embeddings and mask on every restart.

Keep the same queue, trainer host count, batch size, input encoding and checkpoint directory.
With the producer still running, resume to **three total updates** on all trainer hosts.

```bash
python -m scripts.release.train "${START[@]}" "${TRAIN:?}" --tpu-run --no-wandb-enabled --resume \
  --checkpoint-dir-override "${TRIAL_DIR:?}" --num-train-steps 3
```

Verify the trainer log shows restoration from step `1`, one further update and a committed step `2`.
Stop the trial producers and check for outstanding writes. Producer `--resume` uses its own sampler
positions and can repeat samples since the last common save. Old checkpoints with no saved random key
or queue position cannot guarantee exact replay. See [restart behavior](verification.md#restart-behavior).

For a full run use new queue, sampler and trainer directories. Keep an explicit checkpoint directory
and omit `--num-train-steps` to use the recipe schedule. Budget for waiting bundles and up to two
checkpoint intervals of consumed data. Verify checkpoints, loss trends and held-out examples throughout.

## Assemble a trained action policy

Combine the action expert with the same full video weights it trained against. The expert checkpoint
alone lacks the complete generator. This example assumes the Optimist action expert trained with
the frozen video from `OPTIMIST`. For Optimist-Base, replace `optimist_action_serve_gpu` with
`optimist_base_action_serve_gpu` and substitute `BASE` for `OPTIMIST` in the command.

- Set `EXPERT_STEP` to the numeric step of the new action run and `STATS` to its original training
  `expert_proprio_stats.json`. Keep `joint/norm_stats.json` beside it at the recorded location.
  Set `STATS_SHA256` to the digest saved when you froze the statistics.
- Set `ASSETS` to the absolute [manual serving root](../remote_inference.md#set-paths) with the
  matching VAE, metadata, projection, encoder and negative prompt. Set `STEP_DIR` to a **new**
  absolute numeric output path outside the package, for example a fresh run directory ending in
  the trained step number. Keep the specific step replacement before the general assets replacement.

```bash
SERVE=optimist_action_serve_gpu
JAX_PLATFORMS=cpu python -m scripts.merge_experts_serve_checkpoint \
  --package "${OPTIMIST:?}" --experts-checkpoint "${EXPERT_STEP:?}" \
  --serve-config "$SERVE" --output-dir "${STEP_DIR:?}" \
  --expert-proprio-stats "${STATS:?}" --expert-proprio-stats-sha256 "${STATS_SHA256:?}" \
  --path-replacements "checkpoints/ltx_serve/checkpoints/$SERVE/42/99999=$STEP_DIR" \
    "checkpoints/ltx_serve=${ASSETS:?}"
```

If you used your own `--video-step`, replace the merger's `--package` argument with
`--video-params "${STUDENT_STEP:?}/params"` for Optimist or `--video-params "${TEACHER_STEP:?}/params"`
for Optimist-Base. The [merger](../../scripts/merge_experts_serve_checkpoint.py) checks shared weights and
statistics before writing the serving step. Keep the training artifacts separate.

Start with [one candidate](../remote_inference.md#start-the-server) using `--policy.dir "$STEP_DIR"`
and the same two replacements in order under `--policy.path-replacements`. Probe with `--candidates 1`.
Keep the IQL scorer separate. Before ranking futures, verify it uses the matching student and its
own trained statistics, then [check the client](../remote_inference.md#check-the-client-and-request-format).

## Launch on a TPU

The TPU launcher uses local deployment settings. See [the profile example](../../src/optimist/tpu/local_profiles_example.py)
and [launcher](../../scripts/run_on_tpu.py). To use the launcher, copy the example to
`src/optimist/tpu/local_profiles.py`. Set your own user, project, zone, buckets, runtime, storage and
supervisor settings. Check Google Cloud authentication, TPU quota and the local `gcloud`, SSH and `rsync`
tools before provisioning. The launcher can create billable resources. It requests spot capacity when
`is_spot` is true and reserved capacity otherwise.

**Isolate each launch.** Pass a new absolute `--working-dir` under your NFS user directory or remote home.
The default directory can contain an older checkout. Sync overwrites changed files
and leaves deleted files behind. Two launches sharing a directory can change each other's imports.
For concurrent runs use separate pods as well. `--fresh-pod` requests a new pod and can incur additional charges.
Keep the source checkout unchanged while retries are enabled because a retry can sync it again.

**Check where the launcher runs.** Handoff requires the same NFS export and mount path. It starts a
systemd service on the supervisor and returns while the job is still pending or running. The service reads
its own `LIBTPU_INIT_ARGS` and Slack settings. Your shell's values do not travel with the command.
Configure Slack credentials on the supervisor if needed. To use the current environment, run with
`--supervise-from-here` on a machine that stays online.

**Inspect before reusing a pod.** With the example profile, this reads the job manifest without provisioning.
The CLI requires a command for comparison. It does not execute `true` during inspection.

```bash
python -m scripts.run_on_tpu --user ada --tpu-type v6e-8 --tpu-name v6e-ada-spot-8-0 \
  --command true --inspect-only
```

Use `--adopt` with the recorded working directory and command to resume monitoring. For a deliberate
`--restart-existing`, the launcher must verify the matching session has stopped. A supervisor can sync
**before** that check. Use `--no-sync-code` to reuse a prepared checkout, or stop the old job separately
with [the stop command](../../scripts/kill_tpu_run.py) and launch from a fresh directory.
Each worker checks for competing training processes under the SSH account before starting. Inspect
leftover PIDs in the worker logs before retrying. The launcher reports them without terminating them.

The launcher does not forward local W&B credentials or overwrite workers’ `~/.netrc` files.
For online W&B logging, configure W&B on each worker under the training account before launching.
Keep credentials outside the synced checkout and command line. Pass `--no-wandb-enabled` to the
trainer to run without W&B credentials.
