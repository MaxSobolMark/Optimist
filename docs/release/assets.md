# Release assets

An Optimist recipe specifies where to find its inputs. Obtain the weights, statistics and dataset exports separately.
Start with the [data preparation guide](../../data_pipeline/README.md) for conversion steps and known gaps.

| Recipe group | Recipes | Prerequisites |
| --- | ---: | --- |
| Training | 5 | Matching backbone, prompt encoder, statistics, labels and sampling plan. Some runs also need frozen experts or a PDD teacher. |
| Serving | 6 | Serving checkpoint, pose and token conventions, normalization, VAE and prompt encoder. The three GPU recipes expect all files staged locally. |
| Producer | 2 | Converted data, aligned labels, host plan, encoding weights and a queue shared with the matching trainer. |
| Statistics | 1 | Converted samples, matching state and action definitions, eligibility filters and any required history catalog. |

For an existing checkpoint, retain the original normalization and representation conventions. For a new mix, rebuild
eligibility, the sampling plan and statistics after changing sources. A metadata change such as correcting
ABC task instructions invalidates the earlier source fingerprint even when the videos are unchanged.
Rebuild the catalog, epoch plans and producer bundles before training. Use fresh queue roots for new text layouts.

The version 7 catalog schema removes latent-store
fields. Rebuild version 6 catalogs, epoch plans and host bundles together as described in
[Prepare a deployment](../../README.md#prepare-a-deployment). Check the ordered transition starts on each
host before comparing old and new runs. The historical recipes use some earlier runs' artifacts.
Rebuilding from released sources changes the eligible samples and their order.

## Recipe families

**Optimist-Base** pairs the video teacher with its action expert. **Optimist** pairs the distilled
student with a different action expert and adds a scorer. Both use the [shared LTX files](#inference-packages).
A registered recipe does not imply a published checkpoint.
The registry contains 14 recipes. A producer supplies encoded batches for training. The statistics
recipe computes ordinary normalization for the action data.

| Training recipe | Purpose | Separate producer | Statistics recipe | YAM serving recipes |
| --- | --- | --- | --- | --- |
| `optimist_base_video` | Base video teacher | No | No | None |
| `optimist_base_action` | Optimist-Base action expert | Yes | Yes | TPU and GPU at step 99,999 |
| `optimist_distill` | Distill the teacher into the Optimist video model | No | No | None |
| `optimist_action` | Optimist action expert | Yes | No | TPU and GPU at step 99,999 |
| `optimist_value` | Optimist IQL candidate scorer | No | No | TPU and GPU at step 19,999 |

Every trainer needs an input pipeline. Only the two action recipes have separately registered producers.
They share the action data, ordinary normalization and frozen own-motion statistics. The scorer
requires its own checkpoint and normalization assets.

## Inference packages

For a trusted Hub repository or local package, use [the GPU launcher](../remote_inference.md#prepare-and-serve-a-package).
Follow the [download instructions](../../README.md#run-a-trained-policy) to get the weights from Hugging Face.

| Input | Approximate size on disk | Contents |
| --- | ---: | --- |
| Optimist parameter trees | 72.2 GB | Merged action expert and distilled student, plus the separate scorer |
| Optimist-Base parameter tree | 58.33 GB | Merged base action expert and EMA video teacher |
| Shared LTX-2.5 downloads | 30.4 GB | Pinned VAE and configuration files, text encoder, tokenizer and first connector shard |

Budget additional space for the generated VAE parameters and text projection, package metadata, negative
prompt files, temporary files and the Python environment. The estimates describe storage. GPU memory use
depends on the hardware, model and request. Optimist downloads the scorer even when serving a single plan.
Both families can reuse one prepared LTX directory and the underlying Hub cache or local snapshot.

Both Hub packages include the [LeRobot configuration](lerobot.md), `config.json`, alongside
`manifest.json`, `policy/99999/`, `uncond_ltx_negative.npy` and
`uncond_ltx_negative.mask.npy`. Optimist also has `value/19999/`. Each step carries its own `params/`
and `assets/`. The launcher checks file membership and SHA-256 digests against the manifest.
Use a trusted revision because a modified manifest could describe modified weights.

### Maintainers only — build local packages

Use [model_package.py](../../scripts/release/model_package.py) only with finalized **serving** steps.
Keep inputs, staging directories, logs and verification results on private storage outside the checkout.
Check the source revision, normalization and model identities before packing. Both policy directories
must end in `99999`. The scorer directory must end in `19999`. Each needs a committed Orbax checkpoint,
the complete OCDBT parameter tree and `assets/joint/norm_stats.json`. Every step, including the scorer, must have
`assets/pose_convention.json` declaring `robot_models` and `assets/token_position_convention.json`
declaring `pose_times_in_state_cell`. Both action policies also need `assets/expert_proprio_stats.json`.
If a record is missing, stop and verify the training source. Never infer a convention from tensor shapes
or copy a marker from another model. Keep any supporting attestation private.
Supply regular files. The builder rejects linked source files.

Set the variables below to private absolute paths in the activated project environment.
`OPTIMIST_POLICY` contains the merged student and Optimist action expert. `BASE_POLICY` contains
the merged EMA teacher and base action expert. `OPTIMIST_VALUE` contains the matching scorer. `NEGATIVE` names
the shared negative prompt `.npy` file with its sibling `.mask.npy`. Choose a private `PACKAGE_ROOT`
with space for both copies. Each output directory must be new.

```bash
umask 077
python -m scripts.release.model_package --model Optimist \
  --policy "${OPTIMIST_POLICY:?}" --value "${OPTIMIST_VALUE:?}" --negative "${NEGATIVE:?}" \
  --output "${PACKAGE_ROOT:?}/Optimist"
python -m scripts.release.model_package --model Optimist-Base \
  --policy "${BASE_POLICY:?}" --negative "${NEGATIVE:?}" \
  --output "${PACKAGE_ROOT:?}/Optimist-Base"
```

The builder stages selected inference files, removes training provenance from checkpoint and statistics
metadata, and verifies the copied bytes against the new manifest. It does not publish anything.
Keep original statistics for training. The packaged history metadata redacts the source catalog and
normalization path. Review the full output inventory and metadata for private paths, source identifiers
and distribution rights. Keep raw checkpoints, optimizer state, prompt source data, credentials, third-party
model files and private verification reports outside the packages.

Verify each output privately with [`--prepare-only`](../remote_inference.md#prepare-and-serve-a-package).
Then restore and probe both policies on the target hardware and compare recorded inputs, actions and
Optimist candidate scores against the trusted originals. A successful hash check alone cannot establish
model identity, numerical parity, hardware capacity or permission to redistribute the files.

## Replace storage placeholders

Replace the `YOUR-` placeholders in the recipes with your own storage locations and project ID.
See the [data layout](../../data_pipeline/README.md#where-the-data-goes) for paths under your storage root.

1. Choose the recipe. Generate the inventory below and check each input, output, cache and queue it uses.
   The main paths are defined in [ltx.py](../../src/optimist/training/config/configs/ltx.py). Set those
   constants or the corresponding configuration overrides to your own locations before launching.
   Check the defaults on standalone conversion scripts separately. Use new output prefixes.
2. Follow the [source guide](../../data_pipeline/README.md) to obtain and prepare the upstream data.
   For MolmoAct2 YAM, [verify the terminal table](#molmo-yam-terminal-frames). Access conditions vary.
   Follow [label preparation](../../data_pipeline/README.md#labels-for-training) for the annotations,
   timing corrections and tables. The small planner vocabulary cannot recreate the dense labels.
3. For the video backbone, obtain the [pinned LTX-2.5 snapshot](https://huggingface.co/Lightricks/LTX-2.5-Diffusers/tree/a97165959b05f5eb52a9f40f19c55957e334abe9) and run the
   [conversion script](../../scripts/convert_ltx25_backbone.py) with that snapshot's revision and new local
   directories. Obtain the prompt encoder and trained Optimist checkpoints separately. The backbone alone
   cannot serve a trained policy. See [serving](../remote_inference.md) for checkpoint assembly.
4. Prepare statistics, eligibility, version 7 catalogs and queues for your own data and topology using the
   [deployment guide](../../README.md#prepare-a-deployment). Do not point writes at a shared input path.

Local directories under `/work`, `/nfs/project` and `/mnt/YOUR-SERVING-ROOT`
are examples. References inside the compressed planner vocabulary describe provenance only. The planner
reads its bundled examples locally. No bucket is needed for that operation.

## Inventory a checkout

From the repository root in the Optimist environment with MaxDiffusion installed, write the report to a new file
outside the checkout. Keep it private because it contains deployment paths.

```sh
python -m scripts.release.assets --output "$HOME/optimist-assets.json"
```

To inspect a saved configuration snapshot offline, add `--snapshot PATH`. The JSON snapshot maps each recipe name to
dotted field names and their Python `repr` strings. The report groups paths by consumer, field and category. It also
expands the expected step tables, negative-prompt masks, normalization files and merged checkpoint layout. The `combined_paths_sha256` value
identifies the sorted set of path strings. Changes in file contents or which recipe uses a path require separate
checks. Before training or serving, verify access, file hashes, revisions and applicable distribution terms.

The inventory includes outputs, queues and caches as well as model and data inputs. It does not enumerate
individual checkpoint shards, files discovered at runtime or objects under dataset roots.

## Historical inputs to replace

For a new run, [choose the starting weights](training.md#choose-the-starting-weights).
You can train `optimist_base_video` from the full upstream LTX conversion. For `optimist_base_action`
or `optimist_distill`, use your own EMA teacher or the teacher in Optimist-Base.
Distillation also requires the paired negative embeddings and mask. For `optimist_action` or
`optimist_value`, use your own distilled student or the one in Optimist. For the action and value
[serving checkpoints](../remote_inference.md#obtain-the-other-assets), also obtain the matching statistics.

Build new catalogs, epoch plans and host runtime bundles for the release. Preserve the original catalog
identifier when verifying frozen history statistics. Regenerate statistics when changing the population.

## RoboCOIN loader cache

For mixes containing RoboCOIN, set its `discover_root` and any joint exclusions first.
The loader requires [precomputed files](../../scripts/precompute_robocoin_loader_cache.py).
Use the [training variables](training.md#choose-the-starting-weights) and set `SHARED_CACHE_ROOT`
to a writable filesystem directory mounted at the same path on each worker. The TPU launcher uses
`robocoin_precompute/` under its configured `shared_cache_root`. For a single builder host, run

```bash
export OPTIMIST_PRECOMPUTE_CACHE_DIR="${SHARED_CACHE_ROOT:?}/robocoin_precompute"
cache_args=(--cache-dir "$OPTIMIST_PRECOMPUTE_CACHE_DIR" --num-tpu-workers 1 --worker-id 0)
python -m scripts.precompute_robocoin_loader_cache "${cache_args[@]}" --config-name "${TRAIN:?}"
```

Training uses the configured split. For ordinary statistics, **also** build the `all` split.
Set `STATS_CONFIG` using [the recipe selection](training.md#normalization-before-planning) in the
same Bash session. This applies to video, scorer and action training.

```bash
python -m scripts.precompute_robocoin_loader_cache "${cache_args[@]}" \
  --config-name "${STATS_CONFIG:?}" --discover-split all
```

Both commands verify their outputs. Append `--verify-only` to recheck them. Export the same cache
path on every reader. Keys depend on the dataset root and selected episode positions, so rerun the
builder for each mixture. Use a fresh directory if the underlying data changes in place.

## Molmo YAM terminal frames

All five training recipes use this table when they include MolmoAct2 YAM. The [Molmo
example](molmo.md) installs `episode_terminal_frames.parquet` from
[CMU-AIRe/Optimist-Molmo-YAM](https://huggingface.co/datasets/CMU-AIRe/Optimist-Molmo-YAM) for the
[pinned dataset](../../data_pipeline/molmo_yam/README.md). The table is 148,228 bytes.
Use the original Parquet file because its pandas index identifies each episode.

Set `MOLMO_ROOT` to the local LeRobot directory you will use as `discover_root`, and `TERMINALS`
to the supplied file. From the repository root in the training environment, run the following
before building caches, eligibility files or sampling plans. The copy leaves an existing file intact.

```bash
(
  set -eu
  sha=ab432b124ecd9539564d71c4e0fc21148fab0e26e2417d0aef671d272d18018e
  printf '%s  %s\n' "$sha" "${TERMINALS:?}" | sha256sum --check -
  target="${MOLMO_ROOT:?}/meta/episode_terminal_frames.parquet"
  if [ ! -e "$target" ]; then cp -n -- "$TERMINALS" "$target"; fi
  python -m scripts.release.verify_molmo_yam "$MOLMO_ROOT"
)
```

If the file is already installed, run just the final Python command. The [read-only check](../../scripts/release/verify_molmo_yam.py)
requires the exact digest and compares episode IDs, lengths, row ranges and terminal bounds against
`meta/info.json` and `meta/episodes/chunk-*/file-*.parquet`. Expect **32,246 episodes**, **76,046,658 frames**
and **55 excluded episodes**. It does not inspect video content or assess the quality of the labels.

For a custom or reindexed dataset, derive and validate your own terminal labels. This check only
accepts the historical file. If you lack labels, omit Molmo YAM from your mix. After changing
terminal labels or the mixture, rebuild eligibility and plans with fresh caches and queue paths.

## Robot geometry for offline data loading

Converting joint readings to gripper poses can load additional model files even when all Parquet files are local.
The path inventory covers recipe fields. These models are selected in
[`robot_models.py`](../../packages/optimist-core/src/optimist_core/robot_models.py).

| Data | Model inputs |
| --- | --- |
| FineART | The WidowX AI follower description and meshes from MuJoCo Menagerie at `TROSSEN_WXAI_MENAGERIE_COMMIT`. |
| RoboMIND 2.0 Franka | The Panda description and meshes from MuJoCo Menagerie at `MENAGERIE_COMMIT`. |
| RealSource | The RS-02 description and four pad meshes from the gated [RealSource World](https://huggingface.co/datasets/RealmanRobot/RealSource-World) repository at `REALSOURCE_REVISION`, plus the base and seven link meshes from RealManRobot/rm_models at `RM_MODELS_COMMIT`. |

Use a writable cache under `OPTIMIST_DATA_HOME` (default `~/.cache/optimist`). Before going offline, run the
following with access to the upstream repositories and a Hugging Face account approved for RealSource if needed.
Keep only the model names required for your data.

```python
from optimist_core import robot_models

for name in ("trossen_wxai", "robomind_franka", "realsource_rm75_left", "realsource_rm75_right"):
    robot_models.ArmModel(robot_models.ARM_SPECS[name])
```

The RealSource download uses the `huggingface` directory inside the Optimist cache. Setting `HF_HOME` alone
does not redirect it. Prepare these models at their final location because generated URDFs refer to local
mesh paths. Keep gated files out of distributable archives.

## Source coverage

Use the [recipe definitions](../../src/optimist/training/config/configs/ltx.py) to choose sources for a
[new mix](../../data_pipeline/README.md#build-a-new-training-mix). **Video** covers `optimist_base_video`
and `optimist_distill`, **action** covers `optimist_base_action` and `optimist_action`, and **value** means
`optimist_value`. The default lists contain 15, 10 and 9 sources respectively.

The ratings cover episode preparation from an upstream copy, including source-specific loader inputs.

- **Full** means the release has the conversion path or the loader can read the selected upstream files directly.
- **Partial** means a tool covers some steps but you still need a separate table, selection or processing step.
- **Historical** means the guide describes the preparation and the loader accepts the result, but the release
  omits the tools that build the required corrections. Supply a prepared copy or implement those steps.

These are code and input requirements. They do not establish access or a successful full rebuild. Even for
**Full** sources, obtain the upstream data and [robot files](#robot-geometry-for-offline-data-loading),
then prepare the [recipe's labels](training.md#data-and-labels), statistics, eligibility and plans.
The [per-camera encoder](../../scripts/encode_composite_videos.py) in `--mode per_camera` writes videos only.
Keep the corresponding `meta/` and `data/` trees alongside them.

| Source | Recipes | Preparing new episodes | Matching the historical copy |
| --- | --- | --- | --- |
| [ABC-130k](../../data_pipeline/abc_130k/README.md) | All | **Partial.** [Convert MCAP](../../scripts/convert_abc_to_lerobot_tpu_stream.py), [check IDs and instructions](../../scripts/release/verify_abc.py) and [compute timing](../../scripts/compute_abc_episode_timing.py). Supply gripper types, wrist-sync exclusions and, for action, the fitted rig table. | Preserve the original index and missing IDs. A later listing lost 217 entries and gained 2,219. Recheck wrist alignment before reusing labels. |
| [AgiBot World Beta](../../data_pipeline/agibot_beta/README.md) | All | **Partial.** The [task converter](../../scripts/agibot_beta_tpu_pipeline.py) needs a separate LeRobot and `any4lerobot` environment. Stage proprioception and re-encode cameras. Action needs the timing-noise exclusion table. | The source was unpinned. Recover the task order and skipped episodes. The current converter stops on decode failures. |
| [AgiBot World 2026](../../data_pipeline/agibot_world_2026/README.md) | All | **Full** for video with the [tarball transfer](../../scripts/transfer_agibot_to_gcs.py) for ImitationLearning and RichInteraction. **Partial** for action and value. Also stage PhysicalReasoning and the selected ReinforcementLearning trajectories. The original subset copy scripts are absent. | Check archive digests against the guide's revision. The transfer uses the default branch. The historical copy also changed depth and composite videos. |
| [DROID single arm](../../data_pipeline/droid_single/README.md) | Video | **Historical.** Join Cosmos3 successes with raw control times, calibrations and trimming ranges. Supply the head-camera selection, row times and flags, keep ranges and exclusions. | Match all three source releases and camera choices. The nominal 15 Hz timestamps differ from measured control times. |
| [FineART](../../data_pipeline/fineart/README.md) | All | **Full.** The [converter](../../scripts/convert_fineart_to_lerobot.py) measures camera timing, plans, converts and finalizes the selected views, including instruction rewrites. | Use the pinned source. Compare drift exclusions, trailing-frame cuts and loader filters for duplicate and glitch episodes. |
| [HiFi-UMI-2K](../../data_pipeline/hifi_umi/README.md) | Video, action | **Full.** Copy `data/`, `meta/` and the `head_main`, `left_hand_down` and `right_hand_down` videos directly. | Check sizes and LFS digests against the pinned revision. The historical copy scripts are unnecessary for this layout. |
| [Human-1M](../../data_pipeline/human_1m/README.md) | Video | **Partial.** Select workbench batches with timed steps, keep the left head and both wrist views and copy `meta/chunk_000/tasks.parquet` to `meta/tasks.parquet` per shard. The [step builder](../../scripts/build_human_1m_step_table.py) reads existing timed annotations. | The bucket is unversioned. A sampled shard changed from 25,748 to 25,799 steps. Reconcile subtask indices before reusing annotations. |
| [Hy-Embodied](../../data_pipeline/hy_embodied/README.md) | Video, action | **Partial.** The [Lance converter](../../scripts/convert_hy_embodied_to_lerobot.py) requires `--translations` covering every Chinese label. Supply that JSON separately. | Matching the prompts requires the original English wording for all 993 labels. |
| [MolmoAct2 YAM](../../data_pipeline/molmo_yam/README.md) | All | **Full for the pinned source.** The [Molmo example](molmo.md) downloads a prefix, reads the original AV1 streams and installs [verified terminal frames](#molmo-yam-terminal-frames) and Flora labels. The original terminal generator is unavailable for new recordings. | Preserve all episode IDs and lengths, including the 55 excluded rows. Match the terminal digest, historical true-aspect camera re-encode and original labels. The example omits Argus. |
| [OpenNeoData single arm](../../data_pipeline/openneodata_single/README.md) | Video | **Historical.** Both UR5e and Flexiv need corrected pointers, motion flags, gripper-command selections, task rewrites and episode exclusions. | Keep the original metadata and match the per-robot fixes and exclusions to that revision. |
| [OpenNeoData UMI](../../data_pipeline/openneodata_umi/README.md) | Video | **Historical.** Repair the episode pointers, retain `meta/episodes_release/` and supply `meta/frozen_camera_episodes.json` for the wrist videos. | The historical copy corrected 516 pointers and filtered 3,353 episodes. Check identities before applying those filters. |
| [RealSource](../../data_pipeline/realsource/README.md) | All | **Full** for video and value with the [converter](../../scripts/convert_realsource_to_lerobot.py), including `measure-head-motion`. **Partial** for action, which requires a per-episode recording-unit table. | Match camera serials to the audited recording units and exclude the unit with unresolved arm calibration for action. |
| [RoboCOIN](../../data_pipeline/robocoin/README.md) | All | **Full** for video and value with the selected LeRobot repositories, per-camera encoding and [loader caches](#robocoin-loader-cache). **Partial** for action, which also needs an AgileX joint-exclusion table. | Repository revisions were unpinned. Check repository membership, wrist swaps, camera delays and frozen episodes against the loader's filters. |
| [RoboMIND 2.0](../../data_pipeline/robomind2/README.md) | Video, value | **Partial.** Supply the source manifest to the [HDF5 converter](../../scripts/convert_robomind2_to_lerobot.py). Audit camera timing, duplicates and joint glitches. | Reconstruct the exclusion list from the old manifests. Mobile base backfill is needed only for older staged episodes missing those columns. |
| [WorldEngine](../../data_pipeline/worldengine/README.md) | All | **Full** for video and value with the [converter](../../scripts/convert_worldengine_to_lerobot.py). Select the 69 non-ARX tasks explicitly. **Partial** for action, which also needs the per-episode geometry table. | The converter defaults to 90 tasks, changing episode numbering. A 21-episode pilot matched frame tables but found pixel differences in two of three tasks. |

For exact reproduction, the original source mappings, [arm audits](../../data_pipeline/arm_geometry/README.md),
label revisions, reviewed windows and [sampling plans](../../data_pipeline/plans/README.md) would all have to
match. Some historical sources are omitted. Even a successful conversion of every listed source yields a
different mixture. Record your revisions and selection rules before building new tables and plans.
