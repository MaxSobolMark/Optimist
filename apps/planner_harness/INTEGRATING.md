# Integrating a robot (for the integrator's coding agent)

Use this guide to connect a new bimanual robot. The operator finishes **Setup** in the console before
starting a trial. Ask for the robot SDK, camera IDs, measured arm positions and tool offsets. Keep credentials
out of the rig file.

1. Start the [policy server](../../README.md#run-a-trained-policy) if needed. On a single Linux GPU machine,
   run `CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh` from the repository root and leave it running.
2. Implement the adapter below using the robot SDK. Install its dependencies in the rig client's environment.
   Initializing the adapter and reading observations must leave the robot stationary.
3. [Write the rig file](README.md#2-write-a-rig-file) using [YAM](rigs/yam_example.json) or
   [xArm](rigs/xarm_example.json) as a starting point. Replace the example adapter, paths and geometry.
   For a single machine, leave `client.ssh` empty and use `127.0.0.1:8000` with one plan and no scoring.
4. Confirm the operator's [planner and checker](README.md#add-a-model-or-a-provider).
   By default, the planner uses Claude Code and sends camera images to Claude.
   The launcher runs the Inkling 2 Mini checker locally. For a separate GPU host,
   [forward both ports](../../docs/remote_inference.md#remote-serving-over-ssh) before the trial.
5. Run [preflight](#3-the-preflight-checks) on the rig computer without motion. Fix any failures.
   Ask the operator before any motion. The console includes a supervised arm test.
6. Give the operator the console command with the actual rig path and walk them through Setup.

## 1. The robot adapter

A module with a factory, `make_robot(**robot_args) -> Robot`, where `Robot` is the protocol in `rig_client/robot.py`
(its module docstring is the reference). `FakeRobot` in the same file is a working template. The rig file's client
command loads it with `--robot my_pkg.my_rig:make_robot` and passes settings with `--robot-arg name=value`.

| Part | Contract |
|---|---|
| `name` | A short robot name for the logs. |
| `state_space` | `"bimanual_eef"` for a robot that takes and reports gripper poses, `"joints"` for one that takes joint targets (the client then solves them from the rig file's `arms`). |
| `observe()` | Return the latest `Observation` immediately with `time_s`, `images_rgb` and `state`. Supply `top`, `left_wrist` and `right_wrist` as native uint8 RGB frames of shape `[h, w, 3]`. Setup can call `observe` on another thread during `command`. |
| `state` | `"bimanual_eef"`, 16 floats: per arm, left then right, tool-center position (3, metres), orientation quaternion (x, y, z, w, unit norm), gripper opening (0 closed, 1 open). `"joints"`: per arm, left then right, its joint angles in its URDF's chain order, then its gripper opening. |
| Frame | Origin at the left arm's base, x forward, y to the robot's left, z up. The left arm sits on +y of the right arm. Gripper axes are the unified space's: x along the approach, z out of the jaw plane. The tool center is between the closed fingertips. |
| `time_s` | Seconds on one steady clock (`time.monotonic()`), increasing. |
| `command(target)` | Track one target in the same layout as the state until the next control tick. Return `None` immediately or block for at most one control period if the driver sets the pace. The client interpolates the action chunk. Raise `RobotFaultError` on a hardware fault. |
| `hold()`, `home()`, `close()` | Hold the current pose; move slowly to the start pose with grippers open; release the hardware. |

The rig file's `arms` gives the arms' kinematics and the rig's geometry in the same frame: the arm's URDF and its
chain from `base_link` to `tip_link`, the tool on the tip link (`grasp_point_in_tip`, `approach_in_tip`, `jaw_in_tip`)
and where each base sits (`left_base`, `right_base`). A `"joints"` robot needs them; a `"bimanual_eef"` robot may give
them for ASPIRE's reach check, and should then also offer `joint_state()` so the client can check them against the
poses it reports. Measure the bases and tool; the policy conditions on them. Optional adapter extras for ASPIRE
(`target_problem`, `joint_state`, `frame_description`, `limits_description`) are in `robot.py`.

### Keep images and state in sync

The policy reads 16 past frames over 1.5 s and the arm states at matching times, all looked up by `time_s`, so every
`Observation` must show one moment:

- Stamp each camera frame with its capture time (the driver's hardware timestamp converted to the monotonic clock if
  it has one, otherwise the time the frame arrived minus the camera's known latency).
- Read the arm state at, or interpolate it to, the frames' time, and set `time_s` to that time. Don't pair a fresh
  state with a frame that is 100 ms old.
- When the three cameras run unsynchronised, return the newest frame of each and use the oldest of their times; a
  spread above ~50 ms between them is worth fixing in the capture code.
- One way to check: wave a hand in front of a wrist camera while moving that arm, log `time_s`, the frame and the
  state, and confirm the motion shows in both at the same time.

## 2. What the client needs from the policy server

The client reads the server's metadata on connect and refuses a server that lacks what it needs:

- `prompt_style`: must be the Now/Next FLORA v2 style (`prompt_style.NOW_NEXT_FLORA_V2.published`).
- `state_inputs`: must list `"bimanual_eef"` for a `bimanual_eef` robot.
- `expert_history_contract`: which past states to send.
- The camera crop geometry (`video_observation.camera_crop_geometry_from_server_metadata`).

`rig_client/fake_policy.py` implements the server side and is what the tests run against.

## 3. The preflight checks

Run on the computer the rig client runs on (the rig file's `client.ssh` host, if it has one):

```bash
python -m apps.planner_harness.preflight --rig RIG.json                    # never moves the robot
python -m apps.planner_harness.preflight --rig RIG.json --allow-motion     # then holds, and runs the arm test
python -m apps.planner_harness.preflight --rig RIG.json --json             # one JSON object
```

`--server NAME` picks a server other than the rig's default. Each line says what the check measured and, on a
failure, the usual fix; the command exits non-zero while any check fails. Only use `--allow-motion` after the person
has said the arms are clear to move: the arm test moves each arm about 3 cm round a circle and closes and opens each
gripper.

| Check | Fails when | Usual fix |
|---|---|---|
| `server` | The server is unreachable or its metadata lacks something above. | Start it or fix the address in the rig file. |
| `observe` | `observe()` raised or returned a malformed `Observation`. | Three uint8 RGB cameras under the three role names, plus the state. |
| `image_content` | A camera's picture is blank, black or white. | Read the right device; don't return a buffer before the first frame. |
| `letterbox` | A picture has black bars. | Return the camera's own frame; the client resizes and crops. |
| `frames_update` | A camera returns the same picture every call. | Return the newest frame, not a cached one. |
| `observe_rate` | `observe()` is too slow for the history the policy reads. | Capture on background threads; don't wait for a new frame. |
| `clock` | `time_s` is not seconds on a steady, increasing clock. | Use `time.monotonic()`. |
| `state_shape` | The state has nonfinite values or the wrong width for the selected state space. | See the state layout above. |
| `units` | Positions look like millimetres. | Metres. |
| `quaternions` | An orientation is not a unit quaternion in x, y, z, w order. | Normalise; reorder from w, x, y, z. |
| `grippers` | An opening is outside 0..1. | Scale 0 closed, 1 open. |
| `arm_order` | The left gripper's y is not greater than the right's. | Swap the arm blocks, or fix the y axis. |
| `state_at_rest` | The state moves while the arms are still. | A noisy or stale state reading. |
| `policy_reply` | The server refused the request. | Its message says why. |
| `chunk_anchored` | The policy's first action is far from the arms. | The state is in another frame or layout than the policy reads. |
| `chunk_speed` | The policy asked for a fast jump. | With the state checks passing, usually confused views: leave it to Setup's crops. |
| `values` | A best-of-N server returned no values. | Use a server with a value expert, or set `candidates` to 1. |
| `hold` (motion) | Commanding the arms' own pose moved them. | Check that `command()` uses the same frame and layout as the state. |
| `arm_tracking` (motion) | The arms did not follow the arm test's path. | Check the timing of `command()`, the target layout and gains, and which arm moved. |

The console's Setup page runs the same checks (through the client's `setup` mode) and won't run the arm test while
any check fails, so get them all passing here first.

## 4. Hand off to the person

For a local rig saved as `my_rig.json`, run this in a second terminal at the repository root.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m apps.planner_harness.console.server --rig my_rig.json
```

Open [the console](http://127.0.0.1:7920/) and complete **Setup** with the operator. Clear the workspace
and have the emergency stop within reach before the arm test.

- **Cameras**: which picture is the top camera and which are the wrists, swapping labels if the adapter's are wrong.
- **Colours**: that the pictures' colours look right (RGB, not BGR).
- **Crops**: drawing the window of each camera the policy sees, at the policy's shape.
- **Arm test**: watching each arm draw its circle and work its gripper, and answering what they saw. Each "no" names
  the likely cause in the adapter, so if they report one, fix it and run the preflight again.

Their answers are saved in `<rig>.setup.json` beside the rig file, with the camera roles and crops the client then
uses. Changing the rig's robot or client command, or a camera's frame size, asks them to confirm again.

After **Finish setup**, enter a task and choose **Start session** and then **Start episode**.

To test the whole path without a robot, `README.md`'s "Try it offline" runs the console against `FakeRobot`, and
`FakeRobot(fault=...)` (see `robot.FAULTS`) reproduces each adapter mistake a check catches.
