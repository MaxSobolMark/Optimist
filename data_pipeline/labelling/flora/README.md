> Historical procedure. This archive omits the original lab jobs and their private inputs.

# Flora step labels

Flora divides a video into timed steps and gives each step an instruction. The training loader
matches these instructions to the episode and frame being sampled.

## Use prepared tables

[Optimist-Molmo-YAM](https://huggingface.co/datasets/CMU-AIRe/Optimist-Molmo-YAM) provides Flora
steps, relabelled goals and terminal frames **for Molmo YAM only**. Follow the
[Molmo YAM guide](../../../docs/release/molmo.md) to obtain and verify these files.
You also need the corresponding videos and episode metadata. The source archive excludes the
annotation tables. For other datasets, supply matching tables or build them from your own labels.

1. [Verify the tables](../../README.md#verify-prepared-flora-annotations) against the converted
   episodes. Match repository IDs, episode indices, frame counts and camera timing. Spot-check
   captions at step boundaries. Two episodes can have the same length and different instructions.
2. Set `data.flora_step_tables_dir` to the directory containing one `<dataset>.npz` per selected dataset,
   for example `molmo_yam.npz`. Use the same tables when building the input plan and running the producer.
   Check the loader logs for unlabelled episodes.
3. For the IQL scorer, set `data.flora_step_goals_dir` to a separate directory with matching filenames.
   The loader checks each goal table against the step table's dataset name, step count and digest.
   [Relabelled goals](../flora_relabels/README.md) require a separate generation and review process.

The full multi-dataset video and action recipes also use [Argus steps](../argus/README.md)
for selected datasets, including Molmo YAM. The separate Molmo YAM example uses Flora alone
for both experts, which changes the training mixture.

## Build tables from new labels

Follow [NVIDIA Flora](https://github.com/NVlabs/Flora) for segmentation and captioning. The
[step table builder](../../../scripts/build_flora_step_tables.py) accepts two layouts.

- `--merged-labels-dir` reads one `<dataset>.jsonl.gz` per dataset. Each episode records its clock,
  duration, identifiers and chunk boundaries with timed captions. Preserve episode timing when
  stitching chunks. Set `--config-name` to a training recipe that resolves the same repositories
  and `--datasets` to the table names you have. The builder uses the training metadata to match
  episode IDs and convert times to frames.
- `--labels-dir` reads per-episode JSON for FineART, RealSource, WorldEngine and AgiBot World 2026.

Use `--output-dir` for the resulting tables. Rebuild the corresponding goals if step boundaries
or texts change.

## How the original labels were made

The first run on November 3–4, 2026 covered 114,815 episodes across FineART, RealSource,
WorldEngine and AgiBot World 2026. The November 12–17 relabelling run covered about 23,000 hours
across the full mix. The second run used the following procedure.

1. Workers read source videos from the original public releases and matched them to the training
   episode indices. They skipped excluded episodes, re-encoded Hy-Embodied and converted variable-rate
   ABC videos to constant frame rate. For ABC episodes recorded off 30 Hz, the workers used the top
   camera's clock so labels could be matched to recorded frame timestamps.
2. Workers split long episodes into 120-second chunks with 20 seconds of overlap. Both prompts
   included the episode instruction, with rewritten titles for FineART and RealSource. Robot data
   used Flora's YAM profile. Human-1M and HiFi-UMI-2K used the Human profile.
3. Flora-TempSeg, a Qwen3.5-9B model with its LoRA merged into bfloat16 weights, segmented
   16-second windows at 4 fps. Flora-Captioner (Qwen3.5-27B) wrote one imperative instruction per
   step. Workers labelled chunks independently, then stitched the results into episode annotations
   and exported one compressed JSONL file per dataset.
4. The team checked overlap, motion and sample videos. Segment boundaries moved on about 60% of
   episodes between two vLLM runs, while captions repeated about 92% of the time. TPU-labelled chunks
   agreed with B300 output 69–85% of the time. Regeneration can change the labels.

The run used B300, H100 and MI350X GPUs, plus v5e and v6e TPUs for Molmo YAM, RoboCOIN and part of ABC.
Seven H100s, one for segmentation and six for captioning, processed about 30 hours of video per hour.
An eight-GPU MI350X node processed 25–30 hours per hour. Captioning limited throughput.

The exact training configuration for the second table build was not recorded. It used the wider
mix from November 16, 2026. The release omits the job manifests, launchers and full label exports.
Some historical TPU launchers copied credentials to remote hosts. Review credential handling before
reusing any archived tooling. The private TRI LBM and DiverseUMI-1K inputs and annotations are excluded.
