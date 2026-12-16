# How Optimist fits together

## From a recorded episode to an action

| Stage | What crosses the boundary | Where to look |
| --- | --- | --- |
| Read episodes | Timestamped camera views, robot state, actions, prompts and masks | [Dataset factories](../../packages/optimist-data/src/optimist_data/data_configs/) and [joint data config](../../packages/optimist-data/src/optimist_data/data_configs/joint.py) |
| Select clips | Eligible start frames, dataset weights and per-host sample order | [Sampling plans](../../data_pipeline/README.md#build-a-new-training-mix) |
| Encode batches | VAE latents, text features and the aligned non-pixel fields | [Producer](../../scripts/produce_latent_bundles.py) and [durable queue](../../packages/optimist-data/src/optimist_data/latent_queue.py) |
| Optimize | Model state, optimizer state, next random key and consumer cursor | [Trainer](../../scripts/train_value_function.py) and [checkpoints](../../src/optimist/training/checkpoints.py) |
| Serve | Observation history, candidate videos, action chunks and optional value scores | [Serving setup](../remote_inference.md) and [interactive policy](../../src/optimist/policies/interactive_mot_policy.py) |
| Evaluate | Executed plan IDs, chosen candidate, plan times and recorded frames | [Planner playback](../../apps/planner_harness/README.md#compare-a-prediction-with-execution) |

Start in [the LTX recipe registry](../../src/optimist/training/config/configs/ltx.py).
`_make_ltx_configs` assembles named configurations. The video model predicts four latent frames from three
history latents. On the three-second layout, the decoder returns 32 future images. Now/Next training uses
one text slot per clip. The action expert predicts a chunk of robot commands. The IQL value expert can
score alternatives for the same observation. A server without a value expert can still run a single candidate.

[The joint model](../../src/optimist/video_prediction/joint/) connects the video backbone and the experts.
Change training objectives in `losses.py` or `distillation.py`. Sampling lives in `video_sampling.py` and
`action_sampling.py`. The [MaxDiffusion implementation](../../third_party/maxdiffusion/src/maxdiffusion/models/joint/)
owns the shared attention computation and inference cache. Check saved parameter paths and compare cached
with uncached outputs when changing either side.

## Fine-tune the video model

The registry includes `optimist_base_video` for teacher training and `optimist_distill` for distillation.
For a new fine-tuning run, start from the teacher model definition and register a separate configuration.

1. Choose a compatible checkpoint. To initialize from the original teacher, select its step-19,999 EMA
   parameters with `JointCheckpointWarmStartWeightLoader`. Check parameter paths, shapes, the frame layout
   and prompt convention before allocating devices. A warm start initializes a new optimizer and input stream.
2. Set the training mix and validation split. Verify that the current and next instructions match the
   first and last frames of each sampled step. Rebuild eligibility, catalogs and plans for the new mix.
3. Follow the [worker setup](../../README.md#prepare-a-deployment) with a fresh queue and checkpoint root.
   Check for finite losses, a committed checkpoint and a [successful restart](verification.md#restart-behavior).
   Resume continues the optimizer and queue from an existing run.
4. Before distilling a student, pin the trained teacher step explicitly. Keep prompts, input clips and
   evaluation noise fixed when comparing checkpoints.

## Add a dataset

First determine whether an existing factory already describes the camera names, clock, action space and
terminal semantics. If so, reuse it with the new discovery root, split and asset ID. For a different layout,
follow the [RealSource factory](../../packages/optimist-data/src/optimist_data/data_configs/realsource.py) and
[episode reader](../../packages/optimist-data/src/optimist_data/realsource_lerobot_dataset.py).

1. Preserve source episode IDs and capture times through conversion. Verify all camera streams against
   robot state. Check missing views, terminal padding, the start of history and the first action after each
   observation. Use the [reader tests](../../packages/optimist-data/src/optimist_data/realsource_lerobot_dataset_test.py)
   as examples.
2. Declare the state and action representations, crop layout, labels and split policy in the factory.
   Wrap it in a `JointLeRobotSubSpec` as in `_shared_datasets`. Add it only to the recipes that can consume those
   fields. Keep the dataset weights in the same order as the source specifications.
3. Recompute [normalization](../norm_stats.md) and [eligibility and sampling plans](../../data_pipeline/README.md#build-a-new-training-mix)
   for the new population. Check that train and held-out episodes are disjoint. Verify the first producer batch,
   a training update and a restored update before scaling up.
