# Planner harness

The planner converts the task and three camera views into subtask instructions for Optimist.
In a **PolicyUntil** loop, the planner specifies a camera view and a yes/no question. The checker
uses that view to decide whether to continue the subtask or return control to the planner.

The YAM and xArm examples use one plan per request. Low, Medium and High change the effort of the
Claude Opus 5.5 planner. Sign in to Claude Code on the operator computer. The planner sends camera
images to the selected provider. The default checker, Inkling 2 Mini, runs locally on the policy GPU.

Start both services with the [one-GPU launcher](../../README.md#run-a-trained-policy).
The rig client connects to Optimist on port 8000. The operator computer connects to Inkling
on port 8856. For a separate GPU host, [forward both ports](../../docs/remote_inference.md#remote-serving-over-ssh).
For Optimist-Base or `--policy-only`, [select a separate checker](#add-a-model-or-a-provider).
For example, choose `claude-sonnet` in the console or pass `--checker claude-sonnet` to the launcher.
This sends checker images to Claude. Saved console settings and custom rigs may override the defaults.

Implement the [robot adapter](INTEGRATING.md) before starting a live trial.

The planner side runs on the operator's computer. The rig client runs on the robot computer, which can be the same
machine; otherwise the launcher starts the client over ssh and forwards what it needs.

```
 operator computer                                       robot computer (or the same one)
 ┌──────────────────────────────────────────┐   ssh -R   ┌───────────────────────────────────┐
 │ console (web page)  or  launcher (menu)  │ ─────────▶ │ rig client                        │
 │   └ launcher: one trial                  │  socket    │   Robot adapter: cameras, arms    │
 │       └ broker: planner, checker         │ ◀────────▶ │   plan execution, futures archive │──▶ policy server
 │         (models.json providers)          │            │   episodes/, chunks.jsonl         │   (websocket)
 └──────────────────────────────────────────┘            └───────────────────────────────────┘
```

## Try it offline (no robot, no model, no GPU)

Use two terminals at the repository root with the [project environment](../../README.md#installation) active.
In the first, start the fake policy server and leave it running.

```bash
JAX_PLATFORMS=cpu python -m apps.planner_harness.rig_client.fake_policy --port 8130
```

In the second terminal, run a scripted trial.

```bash
JAX_PLATFORMS=cpu python -m apps.planner_harness.launcher live --rig apps/planner_harness/rigs/example.json \
  --task "Fold the towel in half." --planner scripted --checker scripted --server fake --candidates 2
```

Press Enter to start. The planner runs a PolicyUntil loop until the checker answers yes, then one Policy
chunk. Type `s` for success and `q` at the next episode prompt. The [automated trial](../../docs/release/verification.md#try-the-planner-offline)
uses its own fake server on a free port and checks the outcome and candidate selection.

### Try the console

With the fake server still running, start the console in the second terminal.

```bash
JAX_PLATFORMS=cpu python -m apps.planner_harness.console.server --rig apps/planner_harness/rigs/example.json --port 7920
```

1. Open http://127.0.0.1:7920/. In **Setup**, wait for the setup client or click **Start the setup client**
   if needed. Confirm each step for the fake robot, run the arm test and click **Finish setup**.
2. In the session form choose **Planner + policy**. Open **Advanced settings** and set both **Planner** and
   **Checker** to `scripted`, **Policy server** to **fake policy (offline test)** and **Best of** to 2.
   Check these fields before starting. The console can restore earlier settings or select an effort preset
   that uses a Claude login and a separate policy server.
3. Enter “Fold the towel in half.” Click **Start session**, then **Start episode**. Label the episode
   **Success**. Open **Debug** to compare the first episode, then close it and click **End session**.

Press Ctrl+C in each terminal to stop the console and fake server.

### Compare a prediction with execution

After the first episode, enter an outcome (including unlabelled). Leave the session open or return to a
recorded trial. For a read-only console, start this command from the installed project root. Replace the
example rig with the one used for the recording. Add `--runs-dir PATH` for a nondefault planner log directory.

```bash
python -m apps.planner_harness.console.server --watch-only --rig apps/planner_harness/rigs/example.json
```

1. Open http://127.0.0.1:7920/ and select the trial. Click **Debug** beside the live views.
2. Pick an episode and a plan. **Imagined (AI-generated)** shows the chosen prediction. **Executed** shows its
   recorded cameras with the policy crops. Use the camera menu to enlarge the same view on both sides.
3. Press **Play** or drag the slider. Use the arrow buttons or ← and → to step one predicted frame at a time.
   Playback stops at the end of the executed part. Choose the next **Replan** to see its new forecast.
   Check whether a discrepancy starts before or after the change of plan.

Keep the AI-generated label with predictions when sharing clips or screenshots. The console adds
labels on screen. The underlying frames do not include the console labels.

The LTX model predicts 32 frames over three seconds. The first prediction is 93.75 ms into the plan.
The console matches each prediction to the nearest fresh recorded frame within half that interval, using
the same episode, active plan and chosen candidate. It skips actions already passed at asynchronous takeover
and excludes the unused tail. The displayed offset is the sampled control tick time minus the prediction time.
The camera observes before the command is sent. This comparison cannot measure exact camera or actuator latency.
Video compression, resizing and any mid-trial changes to camera settings can also affect the comparison.

**Missing footage.** Click **Reload** if the encoder or future fetch is still finishing. A missing side stays
blank. Keep the run directory, its referenced rig recording, the MP4 and the candidate archives together.
Remote recordings use the configured SSH host and require OpenCV and NumPy in its `python3`.
Debug uses the planner rig client's three-camera LTX recordings. Dream-1 and ASPIRE recordings lack the
required prediction or plan data. The fake server repeats the input image to exercise playback.
Debug reads saved files only. Keep the console on a private interface because viewers can see the frames.

## ASPIRE with Optimist

In the console, choose **ASPIRE · Optimist in a code kernel**, then the model and its effort. Claude Code, Codex and
Antigravity use the signed-in CLI accounts; an OpenAI-compatible model of the catalog runs through the session's chat agent, one structured tool choice per turn. Each episode starts an episode-local
MCP server with these tools:

- `observe` reads the named cameras and the robot state they show.
- `segment_object` runs SAM3 on a named camera and returns numbered masks and pixel boxes.
- `supervised_action` and `move_to_pose` request one gripper translation, opening or absolute pose; each is checked
  (a preflight) before it runs.
- `python` runs the agent's code in a sandboxed kernel where `rig` reaches Optimist (`rig.imagine`) and the arms
  (`rig.execute`), and `search_flora` searches the FLORA index of task demonstrations.

Each supervised step waits for the operator's approval unless **Auto-accept supervised steps** is selected; Optimist
chunks always run. Turning Optimist off keeps the code kernel and tools without it, as a baseline. **Stop trial**
cancels pending steps and finalizes the recording; use the rig's E-stop for an immediate hardware stop. **Home the
arms** returns both arms to the home pose between episodes. The console saves each session under `runs/<run>/` with
its settings, prompt, console and provider transcripts, and each tool call's arguments, results and images; the rig's
rollout holds the camera video, measured states and commands, and each episode's review video.

ASPIRE runs from two Python environments under `~/robot_agent_harnesses` (`config.ASPIRE_HOME`): `aspire-env`, and
`aspire-sam3-env` with CUDA-enabled PyTorch and Transformers' Sam3Model for `segment_object`.

## Hook up your robot

Onboarding is two steps. Your coding agent does everything code and numbers can settle: point it at
[INTEGRATING.md](INTEGRATING.md), which covers the adapter, the rig file and the preflight checks it runs until they
pass. Then you start the console, whose **Setup** page asks you what only a person can see (which camera is which,
the crops, and a short arm test) before it lets you run trials. The sections below are the same material in brief.

### 1. Write a Robot adapter

`rig_client/robot.py` defines the interface and has `FakeRobot` as a template:

```python
import numpy as np

from apps.planner_harness.rig_client.robot import Observation


class MyRig:
    name = "UR5e pair"               # how the logs name the robot
    state_space = "bimanual_eef"     # or "joints" for a robot taking joint targets

    def observe(self) -> Observation: ...            # top, left_wrist, right_wrist RGB (any size) + state
    def command(self, target: np.ndarray) -> None: ...  # one target in the state layout
    def hold(self) -> None: ...
    def home(self) -> None: ...
    def close(self) -> None: ...

def make_robot(**robot_args) -> MyRig: ...
```

The client interpolates the plan and calls `command` once per tick. Make `observe` thread-safe so it can
read the latest frames and state during a command. Use the same layout for state and target.

- **`"bimanual_eef"`**: state and targets are **16 numbers**. Per arm, left then right: the tool-center position (3,
  metres), the orientation as a quaternion (x, y, z, w), and the gripper opening (0 closed, 1 open). Poses are in the
  rig frame (x forward, z up), with the unified gripper axes, so your rig's arm spacing and tool center are in the
  poses themselves. The client sends them to the server as they are, and the policy's actions come back as targets in
  the same layout. Expressing your robot's poses in this frame is the adapter's job.
- **`"joints"`**: state and targets are joint vectors: per arm, left then right, its joint angles in its URDF's chain
  order, then its gripper opening (0 closed, 1 open). The client computes the gripper poses by forward kinematics, and
  joint targets by inverse kinematics, from the rig file's `arms` (below). The YAM pair is one.

`robot.py`'s docstring gives the exact conventions.

Before you start a trial, check the adapter against a server:

```bash
python -m apps.planner_harness.rig_client.client check --robot my_pkg.my_rig:make_robot --server-address HOST:PORT
```

`check` sends one request with your robot's state and prints the request shapes, candidate count and any
returned values. It does not move the robot. A `"joints"` robot gives its arms with `--arms arms.json` (a file holding
a rig file's `arms`; the launcher passes the rig file's).

The preflight checks go further: they test the cameras, the clock, the state's units, layout and arm order, the
policy's reply and, with `--allow-motion`, that the arms hold and follow a short test path. Each failure names its
usual fix ([INTEGRATING.md](INTEGRATING.md) lists them all).

```bash
python -m apps.planner_harness.preflight --rig RIG.json [--allow-motion] [--json]
```

### 2. Write a rig file

Start with [the YAM example](rigs/yam_example.json) or [the xArm example](rigs/xarm_example.json). Copy it to
`rigs/local/`, replace all placeholders, and check your server address, arm geometry and camera setup.
[The offline demo](rigs/example.json) also illustrates optional settings. Keys starting with `_` are comments.

| Key | What it is |
|---|---|
| `name`, `robot` | The rig's name, and how the planner names the robot ("UR5e pair"). |
| `description` | What the planner is told your client supplies. Say so if the robot is not one the policy trained on. |
| `client.command` | How to start the client. `{python}` is the launcher's Python and `{repo}` the repository root. Point `--robot` at your adapter and give its settings with `--robot-arg name=value`. |
| `client.ssh` | `user@robot-pc` to run the client there; leave it empty to run it here. With ssh, write the remote Python's full path in `command`. |
| `client.rollouts` | Where the client writes episodes, on the robot computer. |
| `client.status_command` | Optional. A command on the robot computer that prints its processes as JSON (`{"cameras": {"up": true}, ...}`); the console shows each one up or down. |
| `servers` | Each entry has a `name` and an `address` (HOST:PORT as the client reaches it). Use `label` for the display name, `forward` to forward a local port to the robot computer, and `end_to_end` for a task-only policy such as Dream-1 that runs as its own method. See [optional candidate scoring](#3-optional-candidate-scoring) for `values` and `candidates`. |
| `arms` | The arms' kinematics and mounts: `urdf` (absolute, or relative to the repository root), the chain from `base_link` to `tip_link`, the tool on the tip link (`grasp_point_in_tip`, the point between the closed fingertips in metres, and the gripper's `approach_in_tip` and `jaw_in_tip` axes) and each base's `position` (and optional `rpy`) in the rig frame (`left_base`, `right_base`). Required for a `"joints"` robot: the client turns its joints into gripper poses, and the served actions back into joints, through them. Optional for a `"bimanual_eef"` robot, where they give ASPIRE its reach check (checked against the poses the robot reports). `name` (e.g. `"yam"`) lets a server whose experts output that arm's joints (`"yam_joints"`) drive it directly. The server never sees them. `rigs/yam_example.json` and `rigs/xarm_example.json` are worked examples. |
| `default_server`, `presets`, `until_max_chunks` | The server a trial starts on, suggested tasks, and PolicyUntil's chunk cap. |
| `planner`, `checker` | The model names this rig starts with (from `models.json`). |
| `levels`, `levels_label` | One-click choices for planner, effort, checker and server. The YAM and xArm examples use the heading **Planner effort** and keep the checker and policy fixed. A level can specify a separate `group` heading and a `note` to replace its summary. PolicyUntil and ShowChecks are on and the failure check is off unless a level overrides them. |
| `camera_descriptions` | Optional. What the checker is told about each camera's pictures, by view (`top`, `left_wrist`, `right_wrist`, `both_wrists`, or `all` for the three together); each one given replaces its default in `config.DEFAULT_CAMERA_DESCRIPTIONS`. Describe your cameras when they differ from an overhead camera with the left arm on the picture's left. The three views themselves are fixed: the policy trained on top, left-wrist and right-wrist cameras. |
| `camera_crops`, `camera_roles` | Usually left out: the console's Setup page sets them in `<rig>.setup.json` beside the rig file, which overrides the rig file. `camera_crops` gives each camera's window as fractions of its frame, `[left, top, width, height]`, at the policy's tile shape; `camera_roles` maps each role to the adapter camera that fills it, when the adapter's labels are wrong. |
| `effort_grid` | Optional grid of planner effort (rows) and policy settings (columns), as in `rigs/example.json`. For each name in `tiers`, supply the corresponding `planner_efforts` entry and `policy` entry (server and candidate count). Use `recommended` to highlight pairs of planner and policy tiers. |
| `calibration_board` | Optional. A printable calibration board (a PDF, absolute or relative to the repository root) for a rig whose 3D camera ASPIRE locates objects with; the ASPIRE form links it. |

Keep rig files that hold your lab's hosts, paths and accounts in `rigs/local/`, which git ignores. Models only your
computers reach (your own servers) go in `models.local.json` beside `models.json`, also ignored: its `models` and
`defaults` are added to the catalog's.

### 3. Optional candidate scoring

Leave `values` and `candidates` out for a single plan. The console hides **Best of** for these servers.
Switching to one resets the count to one, including during a live trial.

For a server that can score plans, set `"values": true` in its rig entry. This enables **Best of** in
**Advanced settings**. Set `"candidates": 4`, for example, to request four plans by default and run the
highest-scoring one. The client accepts 1–16 candidates. The flag describes a capability your server must
already have. The offline demo uses fake scores to exercise this path.

## The request

Each request is the YAM servers' request: a 192 × 768 composite of the three cropped views (`observation/composite_rgb`),
16 history composites over 1.5 s, the Now/Next prompt, and the state with the state history the server's
`expert_history_contract` asks for. What the state holds depends on the robot:

| Robot | `observation/state` and its history |
|---|---|
| Taking joint targets (`joints`) | The gripper poses of its joints, by forward kinematics of the rig file's `arms`. |
| Reporting gripper poses (`bimanual_eef`) | The robot's own 16D gripper poses, unchanged. |

Either way the state is 16D gripper poses: left tool-center position, quaternion (x, y, z, w) and opening, then the
same for the right arm, every position in the rig frame. The experts read the arms through UMI proprio
features (each arm's own motion, and the other arm's pose in its frame), so the poses carry the rig's true arm spacing
and tool center rather than another robot's, and the server holds no calibration of its own. A server lists
`"bimanual_eef"` in its metadata's `state_inputs`; the client refuses to start a trial against one that does not.
A pose policy returns absolute 20D actions. A joint rig converts them to joint targets using inverse kinematics.
A `yam_joints` policy requires a matching YAM joint rig and the current measured joints alongside the poses.
It returns 14D joint targets directly. The client checks joint limits and step sizes in both joint paths.
See `rig_client/state_bridge.py` for the conversions and `rig_client/fake_policy.py` for the simulated pose server.

## Dream-1 as a baseline

Dream Labs' Dream-1 runs behind `rig_client/dream_bridge.py`, a websocket server in its own environment with Dream's
SDK (`pip install dreamlabs`, credentials in `~/.dreamlabs/credentials`) and this repository's optimist client:

```bash
PYTHONPATH=packages/optimist-client/src:. python -m apps.planner_harness.rig_client.dream_bridge --port 8122
```

List it in the rig file's `servers` like any server (add `"forward": true` when it runs on the operator's computer); a
`"end_to_end": true` makes it a method of its own on the console's start form, beside the planner and ASPIRE, with
only a task to fill in.
Dream reads the task prompt alone, so the planner and checker are not asked. The client runs it the way Dream's own
station does (`rig_client/dream.py`):

- **Natively** on a robot taking joint targets whose rig file's `arms.name` is an arm Dream was trained on (`yam`):
  the request carries the measured joints and the joints last commanded, and Dream's joint head answers the arms'
  joint rows, which go to the arms as they are (Dream's client documentation runs `dream-1-beta` on a YAM this way;
  its station defaults to the EEF head, which behaved clearly worse on our YAMs).
- **On any other arm**: the request carries each gripper's pose in Dream's YAM world (`--dream-shift-m` moves the
  rig's frame there) and the answered poses come back through the state bridge, by inverse kinematics of the rig's
  `arms` on a joint robot.
- **Asynchronously** (`rig_client/pacing.py`): the next request goes out while the arms still run the current chunk,
  timed so its reply lands as they finish 30 of its rows, and the new chunk takes over the old one's tail past the
  rows run since its observation. Past a 900 ms median round trip it is stop-and-go instead, every row run. Any
  server can ask for this through its metadata's `async_execution`.

What the station does that this does not: its learned motor tracker (System 0), its per-tick gripper-step,
grip-force and end-effector speed caps and start ramp, and face blurring in its frames.

## Add a model or a provider

Every model is an entry in `models.json` (or your own catalog, passed with `--models`):

```json
"my-vlm": {"kind": "openai_compatible", "model": "qwen3-vl-32b", "label": "Qwen3-VL on the lab box",
           "base_urls": ["http://gpu-box:8000"], "api_key_env": "MY_VLM_KEY", "max_images": 4}
```

- **A new endpoint of a known kind** needs only a new entry. The built-in kinds are `claude_cli`, `codex_cli`,
  `agy_cli`, `openai_compatible`, `anthropic_api` and `scripted`. Their fields are documented on their classes in
  `planner/providers.py`. Every entry can also set `label`, `efforts` and `max_images`.
- **A new kind of provider** is a `Provider` subclass. Implement `ask(prompt, schema, images, *, effort, role,
  artifacts)` to return a JSON object matching `schema`; override `chat` if the model takes a multi-turn transcript
  natively. Either register it with `@providers.register("my_kind")` in a module listed in the catalog's
  `provider_modules`, or point an entry at a factory with `{"kind": "python", "factory": "my_pkg.vlm:make", ...}`.
- `defaults` in the catalog sets the planner and checker a rig starts with, unless the rig sets its own.

Every model turn saves its prompt, images, raw reply and timing in the trial's request directory, so a misbehaving
model is easy to inspect.

## The console

```bash
python -m apps.planner_harness.console.server --rig RIG.json [--models models.json] [--port 7920]
```

- **Setup** opens by itself the first time a rig runs, and until it is complete the console refuses to start a
  trial. It runs the preflight checks through the rig client (failures list their fix, for your agent), then asks
  you to confirm which picture is which camera, that the colours look right, and the crop of each camera (drag and
  resize a rectangle on the live picture, beside a preview of what the policy sees). Last, the **arm test**: the left
  arm draws a small flat circle, clockwise seen from above, and closes and opens its gripper; then the right arm
  draws a vertical circle, clockwise seen from behind the robot, and does the same. You answer what you saw; a "no"
  says what is likely wrong. The answers live in `<rig>.setup.json`; a change to the rig's robot or client command,
  or a camera's frame size, asks for them again. **Finish setup** returns to the console at any point (trials stay
  locked until every step is confirmed); **Finish setup** in the session panel reopens it.
- **Start a session** takes the task, the models, the PolicyUntil switches, the step style, the policy server and best
  of N. The client stays up across episodes. Between episodes, **Set task** changes the task, **Home** homes the arms
  and **Start episode** runs one. During an episode, **Pause** pauses or resumes and **End episode** stops it, then
  the page asks for the outcome.
- **Live settings** change the planner, checker and policy server from the next request, with no restart.
  Servers with scoring also let you change the number of candidates.
- **Imagined futures** are optional. The client fetches them in the background while a chunk runs. If a fetch
  on the same server is still pending when the next request is ready, the client waits up to two additional
  seconds while continuing control ticks and listening for operator commands. It then plans from fresh frames
  or pauses the episode if the fetch is still pending. Resume once the fetch finishes or end the episode.
  A failed fetch leaves the candidate actions and any scores available without video. Use `--no-fetch-futures`
  on the rig client to avoid this wait.
- The trial view shows each request: what the planner or checker saw (each camera cropped to the policy's view,
  at the camera's own resolution, one picture per camera; a check shows only the camera its checker saw), the
  reasoning, the command, the until and failure
  checks, and the imagined futures of the chunk that ran. Click a request to pin it; ← and → step through.
  **Copy link** links to a request. **Full exchange** shows each model call of a request exactly as it was sent
  (every message, the pictures at full size, the settings and schema) and answered (reasoning, reply, raw response,
  CLI logs), from the files the provider saved, old runs included.
- **Session console** shows the launcher's and client's output.

Anyone who can reach the page may watch. Only a browser on the console's computer may start or drive sessions,
because they move the robot. To drive from another computer, either tunnel (`ssh -L 7920:127.0.0.1:7920 host`) or
give the console a password:

```bash
mkdir -p ~/.config/planner_harness
python -m apps.planner_harness.console.server --hash-control-password > ~/.config/planner_harness/password
python -m apps.planner_harness.console.server --rig RIG.json --host 0.0.0.0 \
    --control-password-file ~/.config/planner_harness/password
```

`--watch-only` serves the trial view without the session panel, for trials started from a terminal.

## Training-step search (optional)

The planner words commands best when it can search the step captions the policy trained on. Build the index once
from the FLORA v2 step-table shards, then pass its directory to the launcher or the console:

```bash
python -m apps.planner_harness.build_step_index SHARD_DIR ~/.local/share/planner_harness/indexes
```

Without an index the search tools are simply not offered. An `argus.sqlite` in the same directory enables Argus
play-by-play steps (`steps` argus or both).

## Files

| Path | What it holds |
|---|---|
| `launcher.py` | Trials: the menu, `live` and `reset`; starts the broker and the client. |
| `broker.py` | The planner side of a trial, on a Unix socket: decisions, checks and settings. |
| `config.py`, `rigs/` | Rig files. `example.json` is the template (a fake robot); `yam_example.json` and `xarm_example.json` are worked examples for a YAM pair and an xArm 7 pair; `rigs/local/` (ignored by git) holds your own. |
| `models.json`, `planner/providers.py` | The model catalog (with `models.local.json`'s additions, ignored by git) and the provider kinds. |
| `planner/` | The planner's tools and guide (`agent.py`, `guide.py`, `FLORA.md`), settings, step search and trial logs. |
| `rig_client/` | The generic rig client (`client.py`), the Robot interface (`robot.py`), the state in requests (`state_bridge.py`), the policy protocol and pickers (`policy.py`), asynchronous execution (`pacing.py`), the planner link (`link.py`), the fake policy server and the Dream-1 baseline (`dream.py`, `dream_bridge.py`). |
| `preflight/` | The setup checks (`checks.py`), the arm test (`arm_test.py`), the client's `setup` mode the console drives (`setup_mode.py`), the Setup record (`record.py`) and the command-line checks (`__main__.py`). |
| `INTEGRATING.md` | The onboarding guide for an integrator's coding agent. |
| `console/` | The web console: `server.py` (HTTP API), `sources.py` (trial reader and session driver) and `index.html`. |

Trials write the planner's files to `~/.local/share/planner_harness/runs/<time>-<id>/` (set `PLANNER_HARNESS_HOME`
to move it): `run.json` holds the settings, `events.jsonl` every event, and `request-NNNN/` each request's pictures and
model turns. The client writes `<rollouts>/<harness>/<run id>/episodes/episode_NNN/` (chunks, planner log, outcome)
and the candidates' imagined futures.

## Tests

```bash
JAX_PLATFORMS=cpu python -m pytest -q -m "not manual" apps/planner_harness
JAX_PLATFORMS=cpu python -m pytest -q -m manual apps/planner_harness/e2e_test.py
```
