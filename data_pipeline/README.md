# Preparing data for Optimist

Start with the [Molmo YAM example](../docs/release/molmo.md) for a pinned subset, verified labels and fresh training plans.
See the [dataset index](../docs/release/assets.md#source-coverage) for each source, the subset used
for training and the revision where known.

## Download a dataset

For gated datasets, request access on the dataset page and run
`uvx --from huggingface_hub hf auth login` with the same account.

This downloads only `meta/info.json` from the [MolmoAct2 YAM](molmo_yam/README.md) release.

```bash
uvx --from huggingface_hub hf download allenai/MolmoAct2-BimanualYAM-Dataset meta/info.json \
    --repo-type dataset --revision e9f21ae15074330839f2ac25ed4b49d76dfa1f9c
```

Omit `meta/info.json` for the full dataset (2.35 TB). Add `--dry-run` to check the size first.
The [terminal-frame table](../docs/release/assets.md#molmo-yam-terminal-frames) is separate.

## Where the data goes

**Source** links to the original release. **Result** gives the path relative to your storage root,
which can be a local directory (e.g. `/data`) or a Google Cloud Storage bucket (e.g. `gs://YOUR-BUCKET`).
For example, [RealSource](realsource/README.md) and [OpenNeoData](openneodata_single/README.md) share
the following layout under that root.

```text
lerobot/
  realsource/
    RealSource_<task>/{data,meta,videos}/
    _conversion/
    manifest.jsonl
  openneodata_single/
    ur/
    flexiv/
```

## Labels for training

The training loader consumes prepared annotations. It does not run captioning models. For policy inference,
use the checkpoint and the [serving inputs](../docs/remote_inference.md). A planner that selects from step
examples also needs its vocabulary.

| Training input | What to supply and what to run |
| --- | --- |
| ABC episode instructions | Keep the full source index, including entries missing from the conversion. Run `python -m scripts.release.verify_abc "$ABC_ROOT"` before building cached datasets. See [ABC checks](abc_130k/README.md). |
| Flora steps | Use [prepared step tables](labelling/flora/README.md#use-prepared-tables) for matching episodes. For new videos, start with [NVIDIA Flora](https://github.com/NVlabs/Flora) and convert aligned, stitched annotations with [the Flora builder](../scripts/build_flora_step_tables.py). |
| Argus steps and arms | Generate or supply [Argus annotations](labelling/argus/README.md) and matching episode metadata. Run [the Argus builder](../scripts/build_argus_step_tables.py) and [arm attribution](argus_step_tables/arm_pass/build_step_arms.py) with the original raw answers. Use the emitted episode maps for ABC and AgiBot Beta. [RoboMIND2](../scripts/build_robomind2_argus_step_table.py) has its own builder. Check `step_arms` coverage and verify episode clocks before training. A length-based join alone cannot reproduce corrections based on measured timestamps. |
| IQL goals | Use goal tables paired with the exact Flora step tables. To rebuild them, provide reviewed relabels and their audit decisions to [the goal builder](../scripts/build_flora_goal_tables.py). Check target coverage per dataset. |

Obtain the source data, labels or raw responses, prompt variants, reviewed mistake windows, calibration and
timing sidecars, and checkpoints separately as required by the selected recipe. Check rights and provenance
for each input. The dataset notes describe the training copies. Where the
original preparation tools are unavailable, use the documented formats and filters to prepare your own
inputs. Replace [storage placeholders](../docs/release/assets.md#replace-storage-placeholders) before
running a conversion. Check the destination and expected storage costs before writing.

## Verify prepared Flora annotations

Keep the annotation package's `SHA256SUMS`, `steps/` and `goals/` together. Set `ANNOTATIONS` to that
local directory. Set `FINEART_ROOT` to the converted FineART repository containing `meta/`, on disk
or in GCS. From the source checkout, run the [annotation verifier](../scripts/release/verify_annotations.py).

```sh
python -m scripts.release.verify_annotations "$ANNOTATIONS" fineart FineART "$FINEART_ROOT" --require-goals
```

Replace `fineart` with the table name and `FineART` with the exact repository ID used by the training
loader. Repeat for each repository you plan to use. Keep `--require-goals` for IQL. Otherwise omit it
for datasets without a goal table. A goal file listed in the manifest is always checked.

The verifier checks selected file hashes and the pairing of the [step tables](labelling/flora/README.md#use-prepared-tables)
with their [IQL goals](labelling/flora_relabels/README.md). It rejects alternatives that render the same
prompt as the original step. The release removes 13 such FineART alternatives. Every affected step retains
other goals and its original relabelling probability.

For the selected repository, every labelled episode must match its converted index, frame count, declared
frame rate and task caption before the first ` | `. Extra converted episodes are counted as unlabelled.
Some repositories omit captions or repository IDs from their metadata. Check the source revision and ID
mapping independently. Inspect video at step boundaries and check recorded timestamps for irregular clocks.
Matching metadata cannot prove camera synchronisation. For ABC, also run the [source index check](abc_130k/README.md).

The package excludes [Argus annotations](labelling/argus/README.md). The mixed video and action recipes
also require arm-labelled Argus steps for ABC, AgiBot Beta, AgiBot World and Molmo YAM. The video
recipes additionally use RoboMIND2. The action recipes exclude it.
Check the [clock corrections](argus_step_tables/README.md) before using regenerated tables.

## Build a new training mix

1. **Choose a recipe and its sources.** Inspect the [LTX recipes](../src/optimist/training/config/configs/ltx.py).
   Follow each dataset's README for the upstream release, any access requirements, the conversion steps and known
   gaps. Obtain the required revisions under their own terms. Configure storage paths you control, including the
   converted datasets, auxiliary inputs, caches and outputs. Changing the catalog output directory alone leaves the
   input paths unchanged.
2. **Preserve episode and frame identity.** Match the original ordering, camera clocks and exclusions before
   applying labels. For example, the [ABC-130k listing](abc_130k/README.md) has changed since conversion. A fresh
   listing can attach an existing label to the wrong episode. Validate the stored episode index against the source
   IDs first. Check [arm geometry](arm_geometry/README.md) and any per-episode filters used by the selected recipe.
3. **Prepare captions, goals and statistics.** The table below identifies the inputs to each builder. For new
   training runs, compute normalization statistics for the chosen action and state representation. For an existing
   checkpoint, use the statistics associated with that checkpoint.
4. **Build eligibility files and a fresh sampling plan.** Follow the [deployment steps](../README.md#prepare-a-deployment)
   to compute transition starts for the same sources and filters. Set `OPTIMIST_SHARD_ELIGIBILITY_PREFIX` before
   building the catalog. Run the command below from the repository root in the activated Optimist environment.
   Set `CONFIG` to the registered name, `OUTPUT` to a fresh location, `HOSTS`
   to the number of hosts consuming the plan and `SAMPLES` to the number of samples each host takes per step.
   For a latent queue, these are the producer hosts and their local batch size.

   ```sh
   python -m scripts.build_rolling_fragment_catalog \
     --config-name "$CONFIG" --output-dir "$OUTPUT" --rediscover-datasets \
     --num-hosts "$HOSTS" --host-step-samples "$SAMPLES"
   ```

   Record the emitted catalog and plan IDs, source counts and epoch steps. Point the recipe's
   `data.resolved_datasets_path`, `rolling_fragment_catalog_path`, `rolling_fragment_epoch_plan_path` and
   `rolling_fragment_host_runtime_directory` at the matching outputs. Rebuild after changing the sources or filters.
   The [historical teacher and scorer plans](plans/README.md) depended on earlier runs and omitted datasets.
   A new public mix will have different sample counts and ordering.

## Input dependencies

| Recipe input | Where to start | Required material |
| --- | --- | --- |
| Argus steps | [Argus](labelling/argus/README.md) and [clock fixes](argus_step_tables/README.md) | Original per-episode answers and matching episode metadata |
| Flora captions | [Flora](labelling/flora/README.md) and [step builder](../scripts/build_flora_step_tables.py) | Stitched labels for the selected sources |
| Relabelled IQL goals | [Flora goals](labelling/flora_relabels/README.md) and [goal builder](../scripts/build_flora_goal_tables.py) | Step tables and the corresponding relabel export and audit selections |
| Prompt variants and oversampling | [Variants](labelling/prompt_variants/README.md) and [mistake windows](labelling/mistake_mining/README.md) | Text rewrites and episode windows filtered to the selected sources |
| Normalization and state history | [Normalization](../scripts/compute_norm_stats.py) and [proprioception](../scripts/compute_expert_proprio_stats.py) | Converted datasets, configured action mappings and any plan required by the recipe |
