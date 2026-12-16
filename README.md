# Optimist

[Project page](https://maxsobolmark.com/optimist) · [Optimist](https://huggingface.co/CMU-AIRe/Optimist) · [Optimist-Base](https://huggingface.co/CMU-AIRe/Optimist-Base) · [Quick start](#quick-start) · [Robot setup](#connect-your-robot) · [Training](#train-and-validate)

Optimist is a **world-action-value model for zero-shot bimanual manipulation**. At inference time,
it predicts a future video from recent observations and a language instruction. An action expert
infers the corresponding end-effector trajectories from the predicted video and recent robot motion.

![Optimist uses recent camera views and a language instruction to imagine a future video. The action expert predicts gripper motion and the value expert can score the outcome.](docs/release/architecture.png)

We trained Optimist on approximately 30,000 hours of robot demonstrations, egocentric human video
and UMI data. All robots share the same end-effector action space.

- **Video model.** The 14B-parameter LTX-2.5 backbone takes overhead and wrist camera images,
  gripper openings and the language instruction as inputs. It encodes the observation history
  once and reuses it across denoising steps.
- **Action expert.** The expert attends to every video backbone layer and uses 1.5 seconds of
  proprioceptive history. It predicts three seconds of gripper poses and openings at 30 Hz.
  Each future pose is relative to that gripper’s current pose.
- **Value experts.** We train two experts with implicit Q-learning. The V expert estimates the value
  of the current state. The Q expert scores a predicted future given the observation history and goal.

## Zero-shot results

We evaluated Optimist without fine-tuning on five held-out setups spanning YAM, UR7e and xArm.
A vision-language planner generated subtask instructions from the camera views. We report success
rates and, where applicable, average task progress.

![Task success and average progress for Optimist and Dream-1 on five held-out robot setups.](docs/release/results.png)

The training data contained no xArm demonstrations. On the bimanual xArm setup, Optimist achieved
70% success on T-shirt folding and 45% on packing. Dream-1 achieved 0% on both tasks.

## Quick start

### Installation

Use Linux, Python 3.12, Git, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/),
FFmpeg and the OpenGL runtime (`libgl1` on Ubuntu).

```bash
git clone https://github.com/MaxSobolMark/Optimist.git
cd Optimist
```

The launcher installs the GPU environment. For a separate robot computer, install the
[CPU environment](docs/release/verification.md#cpu-environment) and your robot SDK there.

### Run a trained policy

The default deployment runs Optimist and [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on one GPU. We tested a 96 GB NVIDIA RTX PRO 6000. Use Linux x86-64, a CUDA 13.2-compatible
driver and uv 0.13.12 or newer.
Allow about 123 GB for model files, plus space for installation and conversion.

Accept the terms for [Optimist](https://huggingface.co/CMU-AIRe/Optimist) and
[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) on Hugging Face.
If needed, sign in once with `uvx --from huggingface_hub hf auth login`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh
```

The launcher verifies the weights, prepares the video autoencoder and starts two local services.

| Service | Address | Role |
| --- | --- | --- |
| Optimist | `127.0.0.1:8000` | Predicts end-effector trajectories |
| Inkling 2 Mini | `127.0.0.1:8856` | Checks whether the current subtask is complete |

Leave the terminal running. For standalone inference, add `--policy-only`.
See the [serving guide](docs/remote_inference.md) for Optimist-Base, remote GPUs and memory requirements.

## Connect your robot

1. Implement the [robot adapter](apps/planner_harness/INTEGRATING.md) using your robot SDK.
   Provide synchronized RGB frames from one overhead and two wrist cameras, gripper openings
   and either joint angles or gripper poses.
2. Copy the [YAM](apps/planner_harness/rigs/yam_example.json) or
   [xArm](apps/planner_harness/rigs/xarm_example.json) configuration to `my_rig.json`.
   Set the adapter, camera IDs, relative arm placement and grasp point for each gripper.
   For local inference, leave `client.ssh` empty and set the policy address to `127.0.0.1:8000`.
3. Sign in to Claude Code on the operator computer or [select another planner](apps/planner_harness/README.md#add-a-model-or-a-provider).
   The default planner, Claude Opus 5.5, receives camera images and generates subtask instructions.
   Inkling checks progress locally. Run the [stationary checks](apps/planner_harness/INTEGRATING.md#3-the-preflight-checks)
   before enabling motion.

With the policy server running, start the evaluation console from the repository root.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m apps.planner_harness.console.server --rig my_rig.json
```

Open [the console](http://127.0.0.1:7920/) and verify the camera views in **Setup**.
The supervised arm test moves both arms and grippers. Clear the workspace and keep the emergency
stop within reach. Enter the task, select **Start session**, then **Start episode**.

## Train and validate

The [training guide](docs/release/training.md) covers video training, distillation and expert training.
To fine-tune the [video model](docs/release/training.md#train-the-video-model), start from Optimist-Base.
To [fine-tune an expert](docs/release/training.md#fine-tune-an-expert), use its matching video backbone.

### Prepare training data

The [Molmo YAM example](docs/release/molmo.md) trains an action or value expert on a public subset
using the frozen Optimist video model and Flora annotations.

Follow the [data pipeline](data_pipeline/README.md) to convert episodes, align camera streams with
robot state and prepare labels. The [asset inventory](docs/release/assets.md#source-coverage)
lists access requirements and unavailable components of the original training mixture.

### Prepare a deployment

Set the [storage paths](docs/release/assets.md#replace-storage-placeholders) and
[build a sampling plan](docs/release/training.md#build-a-sampling-plan).
The producer encodes clips and writes batches to a queue shared with the trainer.
Verify [two updates and a checkpoint restore](docs/release/training.md#run-two-updates) before a full run.

### Launch on a TPU

[Configure the launcher](src/optimist/tpu/local_profiles_example.py) with your project, region and
worker layout. Provisioning creates billable resources. Use a fresh working directory for each run.

## Documentation

[Architecture](docs/release/architecture.md) · [Policy client](packages/optimist-client/) · [Evaluation harness](apps/planner_harness/README.md) · [LeRobot integration](docs/release/lerobot.md) · [Verification](docs/release/verification.md) · [Contributing](CONTRIBUTING.md) · [Licenses and notices](docs/release/notices.md)
