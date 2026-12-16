---
license: other
license_name: ltx-2.x-community-license-agreement
license_link: https://github.com/Lightricks/LTX-2/blob/b01610b54a9bdb30dba93335257f8226cfacc791/LICENSE-2_x
extra_gated_heading: Accept the LTX-2.x terms to download this model
extra_gated_prompt: >-
  The LTX-2.x Community License Agreement applies to these modified weights.
  An entity with at least USD 10 million in annual revenue, aggregated under Section 1.6,
  must obtain its own paid license from Lightricks before use unless the use qualifies
  solely under Section 2.2. Accept only if you can make all three statements for
  yourself and any organization you represent.
extra_gated_fields:
  I accept the linked LTX agreement including Section 4, Attachment A and the acceptable use policy: checkbox
  I am below the revenue threshold, qualify for the stated exception or have the required paid license: checkbox
  I will follow the use and redistribution restrictions and preserve required transparency features: checkbox
extra_gated_button_content: Agree and access
base_model: Lightricks/LTX-2.5-Diffusers
tags:
  - robotics
  - video-prediction
---

# Optimist

[Project](https://maxsobolmark.com/optimist) · [Code](https://github.com/MaxSobolMark/Optimist) · [Model collection](https://huggingface.co/collections/CMU-AIRe/optimist-6b222372c50f775bbb585a2d) · [Training](https://github.com/MaxSobolMark/Optimist/blob/main/docs/release/training.md) · [Robot setup](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/README.md#hook-up-your-robot)

Optimist is a robot policy for two-arm manipulation. It imagines the next three seconds as video, then uses that prediction to plan how both grippers should move.

Give it a language instruction, three camera views and recent gripper motion. Its action expert returns 90 targets per arm. An optional value expert can score the imagined outcome.

## Which model should I use?

| Model | Video model | Action expert | Value expert |
| --- | --- | --- | --- |
| **[Optimist](https://huggingface.co/CMU-AIRe/Optimist)** · Start here for inference | Distilled | Yes | Yes |
| [Optimist-Base](https://huggingface.co/CMU-AIRe/Optimist-Base) · Start here for video fine-tuning | Original teacher | Yes | No |

## Try it on your robot

You'll need two arms with grippers, an overhead camera and a camera on each wrist.
The [planner harness](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/README.md) turns your task into short instructions for the policy.

### 1. Start the policy server

Use Linux, Python 3.12, uv and one NVIDIA GPU. We tested on a 96 GB RTX PRO 6000.
Check the [system dependencies](https://github.com/MaxSobolMark/Optimist#installation) before starting.
Allow **72.2 GB** for Optimist and **30.4 GB** for [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), plus space for the environment and converted files.
Use the same Hugging Face account to accept the terms on this page and on the LTX-2.5 page.
If you haven't signed in on this machine, run `uvx --from huggingface_hub hf auth login` once.

```bash
git clone https://github.com/MaxSobolMark/Optimist.git
cd Optimist
CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh
```

The launcher installs dependencies, verifies the weights and prepares the video autoencoder automatically. This example downloads the value expert but leaves it unloaded.
The first launch and first prediction can take several minutes.

### 2. Connect your robot

Follow the [adapter guide](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/INTEGRATING.md) to connect your cameras and controller.
Save your rig settings as `my_rig.json` in the repository root.
Start from the [YAM](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/rigs/yam_example.json) or [xArm](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/rigs/xarm_example.json) example.
Supply synchronized RGB views and either joint angles or gripper poses, including each gripper's opening.
Use your measured arm spacing and tool offsets.

For a local setup, point the rig's default server at `127.0.0.1:8000` and use one candidate without value scoring.
For a separate robot computer, configure SSH forwarding as in the xArm example.
Configure the [planner and checker](https://github.com/MaxSobolMark/Optimist/blob/main/apps/planner_harness/README.md#add-a-model-or-a-provider). They receive camera images, so choose a provider you trust.

### 3. Run a trial

From a second terminal in the same `Optimist` directory, start the console with your rig file.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m apps.planner_harness.console.server --rig my_rig.json
```

Open [the console](http://127.0.0.1:7920/) and complete **Setup**. Check the camera views and crops.
Clear the workspace and keep the emergency stop within reach before the arm test, which moves both arms and grippers.
Enter a task, choose **Start session**, then **Start episode**.

Already using LeRobot? See the [direct inference guide](https://github.com/MaxSobolMark/Optimist/blob/main/docs/release/lerobot.md) for checkouts that include the Optimist policy.

## How it works

![Optimist predicts an AI-generated future from camera history, then uses video features to predict actions and estimate value.](./figure.png)

The video model takes 1.5 seconds of camera history and a two-part instruction, such as “Now grasp the shirt. Next lift it.”
The action expert reads the predicted video features and recent robot state to generate end-effector targets at 30 Hz.

We distilled the Optimist-Base video model into a four-step generator. With that generator frozen, we trained an action expert to predict motion and a value expert to score outcomes using implicit Q-learning. The training data combines robot demonstrations, handheld gripper recordings and first-person human video.
See [architecture](https://github.com/MaxSobolMark/Optimist/blob/main/docs/release/architecture.md) and [training and fine-tuning](https://github.com/MaxSobolMark/Optimist/blob/main/docs/release/training.md).

## Limitations

Predictions can vary across launches and diverge from actual motion. A predicted trajectory can exceed the robot’s workspace.
Do not use it for activities that could cause injury, death or severe physical or environmental damage.

## License and citation

**Modified LTX-2.5 weights.** Optimist incorporates the video transformer and frozen text connector from
[Lightricks](https://huggingface.co/Lightricks/LTX-2.5-Diffusers). The [LTX-2.x Community License Agreement](https://github.com/Lightricks/LTX-2/blob/b01610b54a9bdb30dba93335257f8226cfacc791/LICENSE-2_x),
including Section 4 and Attachment A, and the [acceptable use policy](https://static.lightricks.com/legal/ltx-acceptable-use-policy.pdf)
apply. See the accompanying `LICENSE`, `NOTICE` and `LTX-AUP.pdf` for attribution and redistribution terms.
Identify generated media as AI-generated and preserve transparency features.

```bibtex
@misc{optimist_model,
  title = {{Optimist}},
  howpublished = {Hugging Face model repository},
  url = {https://huggingface.co/CMU-AIRe/Optimist}
}
```
