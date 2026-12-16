# Serve an Optimist policy

The model host runs JAX and serves a WebSocket. The client can run in a separate Python environment.
For an offline example with a fake server and scripted planner, use the [planner harness](../apps/planner_harness/README.md).

## Select a model

All six serving recipes use the YAM interface. Each action model and the scorer have GPU and TPU presets.

| Package | Policy | Default GPU example |
| --- | --- | --- |
| **Optimist** | Distilled video model with its action expert | One plan and the Inkling 2 Mini checker on the same GPU |
| **Optimist-Base** | Original video model with its action expert | One candidate on one visible GPU, no scorer |

These are device assignments. Confirm that the chosen hardware has enough memory for your model and batch.
The CPU checks do not establish GPU memory requirements or throughput.

## Prepare and serve a package

Use a Linux NVIDIA host with [the project prerequisites](../README.md#installation), uv and both forks
in the source tree. Run from the source root. [serve.sh](../scripts/release/serve.sh) runs uv with
`--locked --extra gpu --extra maxdiffusion --extra webapp`. It sets up or updates the project environment
before launching. The first environment setup needs network access.

Open [Optimist](https://huggingface.co/CMU-AIRe/Optimist) or
[Optimist-Base](https://huggingface.co/CMU-AIRe/Optimist-Base) and accept the access terms if eligible.
Access is automatic and applies to that model only. Use the same account to obtain separate access
to [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) for the shared inputs.

To relocate Hub downloads, set `HF_HOME` **before** signing in, for example
`export HF_HOME="$HOME/.cache/optimist-hub"`. Choose private storage because this directory can also
hold credentials. If either repository requires authentication, sign in once with an account that has
read access.

```bash
uvx --from huggingface_hub hf auth login
```

Both models generate one plan per request by default. Omit the model name to serve Optimist.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh
```

### Run the policy and checker on one GPU

The command above launches both services. Use a Linux x86-64 machine, uv 0.13.12 or newer
and an NVIDIA driver that supports CUDA 13.2. Set `CUDA_VISIBLE_DEVICES` to a single idle GPU.
Both processes inherit the same device selection. Without an explicit selection the launcher uses GPU 0.

On a 96 GB RTX PRO 6000, we measured a peak of **89.2 GiB** for both services together.
The test used one plan per request, synthetic camera images and the released Optimist weights.
It included concurrent checker requests and decoding the predicted videos. We sampled GPU memory
every 250 ms. Leave the GPU free of other workloads. A smaller GPU may require `--policy-only`.
The test host had NVIDIA driver 610.43.02, CUDA toolkit 13.3 and a C++ compiler for kernel builds.
Allow several minutes for the first launch and the first prediction.

The launcher downloads [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6)
and installs vLLM in a separate uv environment. It starts the checker on `127.0.0.1:8856` and
checks the model ID before launching Optimist on `127.0.0.1:8000`. The checker has a 4,096-token
context and a 6 GiB key/value cache. The launcher sets the JAX memory fraction to 0.65 for Optimist.
See [the launcher](../scripts/release/inkling.py) for the pinned versions and settings.

Wait for both services before starting the [planner harness](../apps/planner_harness/README.md).
Stop them together with Ctrl+C. Keep both ports private. The checker receives camera frames and
uses a loopback endpoint without authentication.

### Run a policy without the local checker

For Optimist alone, run `bash scripts/release/serve.sh --policy-only`.
Optimist-Base and best-of-N also start only the policy service. If you use the harness with any
of these modes, select another checker or provide your own endpoint.

To use Optimist-Base, specify its repository.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh CMU-AIRe/Optimist-Base
```

### Local packages and scoring

For a local package, supply the directory containing `manifest.json` and `policy/99999/`.
The same defaults apply. The launcher still fetches missing LTX assets unless you supply a local snapshot.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh /absolute/path/to/package
```

For optional best-of-N scoring, expose two GPUs and select Optimist. The second GPU runs the value expert.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/release/serve.sh --best-of-n
```

### Launcher options

For Hub packages, the launcher resolves the manifest to a commit and fetches the listed files at that commit.
It verifies SHA-256 digests for both local and Hub packages. It prepares the VAE, text projection and
encoder on CPU, then starts a fresh CUDA process on `127.0.0.1:8000`. Preparation alone does not
check GPU restore or inference.
[Probe the server](#check-the-client-and-request-format) from another terminal.

| Option | Effect |
| --- | --- |
| `--revision REV` | Select the model package's Hub commit, tag or branch. Use a trusted commit to repeat a run. Omit for a local directory. The upstream LTX revision stays pinned. |
| `--cache-dir PATH` | Store prepared LTX files and the Inkling snapshot under this directory. Defaults to `~/.cache/optimist`. Set `HF_HOME` separately for Hub downloads. |
| `--ltx-snapshot PATH` | Read upstream LTX inputs from a local snapshot when building the cache. |
| `--prepare-only` | Verify the package and prepare LTX files, then exit without starting the server. |
| `--policy-only` | Skip the local Inkling checker. Use this for a direct policy client. |
| `--best-of-n` | Rank four plans with the Optimist value expert. The default still downloads and verifies the complete package. Optimist-Base has no scorer. |
| `--port PORT` | Change the loopback port from 8000. Update the client and any tunnel to match. |

For example, pin a model commit and prepare files before reserving a GPU. Set `MODEL_REVISION` and
`LTX_CACHE` first. Repeat without `--prepare-only` on the serving host with the same paths.

```bash
bash scripts/release/serve.sh CMU-AIRe/Optimist --revision "${MODEL_REVISION:?}" \
  --cache-dir "${LTX_CACHE:?}" --prepare-only
```

For local inputs, preserve the upstream layout at revision `a97165959b05f5eb52a9f40f19c55957e334abe9`.
The snapshot needs [the four VAE inputs](#prepare-the-vae), the first connector shard
(`connectors/diffusion_pytorch_model-00001-of-00002.safetensors`), `tokenizer/tokenizer.json`,
`text_encoder/config.json`, `text_encoder/model.safetensors.index.json` and all five encoder shards.
[The preparation code](../scripts/release/ltx_assets.py) lists the expected hashes.

```bash
bash scripts/release/serve.sh /absolute/path/to/package \
  --ltx-snapshot /absolute/path/to/LTX-2.5-Diffusers --cache-dir /absolute/path/to/ltx-cache --port 8100
```

The prepared cache links to the original encoder and tokenizer files. Keep the snapshot or Hub cache
in place. Both models reuse the same revision-specific directory. If files are damaged or the links
are broken, restore the sources and use a fresh `--cache-dir`.

## Manual setup

Use this path for separately staged files. If the launcher is already serving a package, continue to
[the client check](#check-the-client-and-request-format). The commands below assume the repository root
and the [project prerequisites](../README.md#installation).

```bash
export GIT_LFS_SKIP_SMUDGE=1
uv sync --locked --extra gpu --extra maxdiffusion --extra webapp
source .venv/bin/activate
python -c 'import jax; print(jax.devices("gpu"))'
```

### Set paths

For the manual Optimist example, set these paths in the server terminal.

```bash
export ASSETS="$PWD/checkpoints/ltx_serve"
export SERVE=optimist_action_serve_gpu
export VALUE=optimist_value_serve_gpu
export STEP_DIR="$ASSETS/checkpoints/$SERVE/42/99999"
export VALUE_DIR="$ASSETS/checkpoints/$VALUE/42/19999"
```

For manual Optimist-Base serving, use these paths instead, then follow the single-candidate command
under [Start the server](#start-the-server). Use the merged Base policy in the step directory.

```bash
export ASSETS="$PWD/checkpoints/ltx_serve"
export SERVE=optimist_base_action_serve_gpu
export STEP_DIR="$ASSETS/checkpoints/$SERVE/42/99999"
```

### Prepare the VAE

Both model families use the same video autoencoder. Obtain access to
[LTX-2.5 on Hugging Face](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) with your account.
After [installation](../README.md#installation), sign in once with `hf auth login` if needed.
Run this once from the repository root on CPU.

```bash
JAX_PLATFORMS=cpu python -m scripts.convert_ltx25_backbone --vae-only
```

The converter checks SHA-256 for three JSON files and one video VAE file (about 1.45 GB in total).
It downloads no transformer weights. It writes `metadata.json` and `vae_params/` under
`checkpoints/ltx_serve/ltx25_backbone/`. Reuse the result for both experts. The source archive and
Optimist checkpoints omit the VAE. For custom paths add `--output-dir "$ASSETS/ltx25_backbone"`.
The destination must be new. On a failed conversion, inspect the error and choose a fresh destination.
For access errors check the account's model access and sign-in. For a digest mismatch obtain a fresh
copy at the pinned revision.

For offline conversion, add `--checkpoint-dir /path/to/snapshot`. The following files must come from
revision `a97165959b05f5eb52a9f40f19c55957e334abe9`.

- `transformer_full/config.json`
- `connectors/config.json`
- `vae/config.json`
- `vae/diffusion_pytorch_model.safetensors`

The [full converter](../scripts/convert_ltx25_backbone.py) without `--vae-only` also converts the
transformer and text connector for training. It requires a full local snapshot, `--revision` and
`--output-dir`.

### Obtain the other assets

Download the text encoder and tokenizer separately from the same upstream revision.

```bash
hf download Lightricks/LTX-2.5-Diffusers --revision a97165959b05f5eb52a9f40f19c55957e334abe9 \
  --include "text_encoder/*" "tokenizer/*" --local-dir "$ASSETS/ltx25_text_encoder"
```

For manual setup, supply the matching text projection and obtain the remaining model files from the
checkpoint provider. The [launcher](#prepare-and-serve-a-package) builds the projection from upstream
LTX weights automatically. Keep the following layout when managing files manually.

| Location | Contents |
| --- | --- |
| `$ASSETS/` | `text_projection.npz`, `uncond_ltx_negative.npy` and `uncond_ltx_negative.mask.npy` |
| `$STEP_DIR/` | Merged Optimist policy with PDD heads or merged Optimist-Base policy with the EMA teacher, plus matching assets |
| `$VALUE_DIR/` | Finalized IQL scorer step and its own assets for Optimist ranking only |

Each step contains `params/` and `assets/`. Preserve the original statistics and convention markers.
The action expert needs its own-motion history statistics. See [normalization](norm_stats.md).
An expert-only training checkpoint needs assembly before serving. For the policy,
[merge the action expert](../scripts/merge_experts_serve_checkpoint.py) with the full-depth distilled
student at step 249 for Optimist or the EMA teacher at step 19,999 for Optimist-Base.
A finalized serving checkpoint already contains the required weights.

## Start the server

For manual Optimist serving, use two visible GPUs. The last one runs the scorer.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m scripts.serve_policy \
  --host 127.0.0.1 --port 8000 --interactive-candidates 4 --inference-tensor-devices 1 \
  --policy.config "$SERVE" --policy.dir "$STEP_DIR" \
  --policy.value-config "$VALUE" --policy.value-dir "$VALUE_DIR" --policy.value-devices 1 \
  --policy.path-replacements "checkpoints/ltx_serve=$ASSETS"
```

For a **single candidate** without ranking, use the policy alone.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.serve_policy \
  --host 127.0.0.1 --port 8000 --interactive-candidates 1 --inference-tensor-devices 1 \
  --policy.config "$SERVE" --policy.dir "$STEP_DIR" \
  --policy.path-replacements "checkpoints/ltx_serve=$ASSETS"
```

`--policy.dir` must name the numeric step directory. The path replacements rewrite matching prefixes inside
the registered configuration before validation. To move the whole bundle, set `ASSETS` to its new root and
recompute `STEP_DIR` and `VALUE_DIR`. Multiple replacements go after the same flag as separate `OLD=NEW` arguments.

The manual server defaults to binding all interfaces. The examples and package launcher bind to loopback.
Use **Remote serving over SSH** below to connect from another host.

## Check the client and request format

From a second terminal on the same machine, activate the environment and inspect the server metadata.
For a server started with `--best-of-n`, add `--candidates 1 4` to the probe. If you changed the port,
replace `8000` in both commands.

```bash
python -c 'from optimist_client.websocket_client_policy import WebsocketClientPolicy; print(WebsocketClientPolicy(host="127.0.0.1", port=8000).get_server_metadata())'
python -m scripts.probe_policy_server --address 127.0.0.1:8000 --repeats 3
```

The probe uses synthetic camera frames, a fixed YAM pose, history and a Now/Next prompt. It reports action
shape and timing. The first request can include compilation. The probe does not connect to a robot.
Use recorded observations and expected actions to check numerical behavior.

The metadata specifies the state inputs, action outputs and history. Optimist reads bimanual gripper poses and
returns gripper-pose commands. Expect an action shape of `(90, 20)` for the selected candidate.
Use the [rig client's request builder](../apps/planner_harness/rig_client/client.py) and
[expert history reference](expert_history.md) when preparing requests. Native Dream-1 uses its own bridge.

- **Interactive requests.** `generate` returns candidates and a session ID. `choose` commits an index in that
  session. The rig client also supports server-side selection. Route a session to the same server throughout.
  The server retains up to `--max-sessions` candidate sets.
- **Ranking.** Start with one candidate. More than one requires a value scorer for the rig client's automatic
  choice. A separate scorer takes both `--policy.value-config` and `--policy.value-dir`. By default it takes the
  last visible device, leaving the others for the policy. Check device placement before enabling it.
- **Timeouts.** A client with `request_timeout_s` closes its connection on a timeout. Construct a new client
  before the next request. Discard stale responses when an episode ends.
- **Diagnostics.** `--dump-dir` records request artifacts, including observation data and generated actions.
  Use a private directory and check available storage.

## Remote serving over SSH

If the console and rig client share a computer, set `MODEL_HOST` to the GPU host and forward both
services. Keep this terminal open. Use `127.0.0.1:18000` as the rig's policy address and leave
the checker at `127.0.0.1:8856`. If the operator and rig computers differ, forward port 8856
on the operator computer and the policy port on the rig computer.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 -L 127.0.0.1:8856:127.0.0.1:8856 "${MODEL_HOST:?}"
```

Omit the port 8856 forwarding option for a policy-only server. For a client-only installation on Python 3.10 or newer, run
`python -m pip install ./packages/optimist-client` from a checkout in a separate environment.
The YAM probe and planner require the full project environment.

For multiple servers, `python -m optimist_client.remote --config fleet.json tunnel` opens tunnels to existing
servers. For example, save this configuration on the client and replace the SSH address and remote workdir.
The command is used only when the remote manager launches the server. It assumes the default layout above.

```json
{
  "hosts": {
    "gpu": {"address": "user@gpu.example.org"}
  },
  "servers": {
    "yam": {
      "host": "gpu",
      "workdir": "/srv/optimist",
      "command": "SERVE=optimist_action_serve_gpu && VALUE=optimist_value_serve_gpu && CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m scripts.serve_policy --host 127.0.0.1 --port 8000 --interactive-candidates 4 --policy.config $SERVE --policy.dir checkpoints/ltx_serve/checkpoints/$SERVE/42/99999 --policy.value-config $VALUE --policy.value-dir checkpoints/ltx_serve/checkpoints/$VALUE/42/19999 --policy.value-devices 1",
      "remote_port": 8000,
      "local_port": 18000,
      "health_check": "healthz",
      "health_timeout_s": 600.0
    }
  }
}
```

Use `up` in place of `tunnel` to start the configured commands and forward their ports. Use `status` to check
liveness and `logs yam` to see startup errors. Ending a tunnel leaves the remote process running. For a server
you started with the manager, use `down` to stop it.

## Multi-host inference

Use mirroring only on isolated hosts that trust each other. The mirror port carries internal requests and
acknowledgements over plain TCP. Both ends use [Python pickle](https://docs.python.org/3/library/pickle.html)
without authenticating the peer. A malicious message can execute code on the receiving host.

Keep the coordinator and mirror ports private to the serving group. Bind followers to their private interfaces
and restrict access to the leader at the network boundary before starting them. A private address alone does
not exclude other tenants. The client SSH tunnel protects only its WebSocket connection. If you cannot isolate
the hosts, leave mirroring disabled (the default). Restart the whole group after a follower failure.

Before forwarding a device request, the leader checks the observation envelope, interactive controls and session
availability for futures. A rejected request may close the client connection. Generate a new session if the previous
one expired. Only interactive servers accept `choose`, which runs on the leader alone. A busy server declines a
competing device request before computing it.

Model-specific input validation runs after dispatch. Malformed camera frames and state history can still cause
failures there. A send error or a leader inference failure after dispatch stops the leader immediately. Once
its own inference finishes, the leader reads whichever followers are ready. It requires a complete success
from every follower and stops on the first reported failure, broken link or invalid acknowledgement.

**Use an external watchdog for request progress.** A blocked send or a leader stuck in a collective can prevent
the leader from checking replies. If the remaining followers stay silent or stop partway through a reply,
there is no built-in deadline. A successful health check alone does not establish request progress. Set a
deadline that allows for compilation and inference on your deployment. If a request stalls beyond it or the
leader exits, stop and restart **all hosts** together. A transport error alone cannot tell a client whether a
request already ran.

Every host loads the same checkpoint from the same paths and runs the JAX program in lockstep.
Use `--mirror-role`, `--mirror-address`
or `--mirror-follower-addresses`, and the distributed coordinator, process count and IDs described by
`python -m scripts.serve_policy --help`. For sharding within a host, inspect `--inference-tensor-devices`
and `--inference-fsdp-devices` against the model's mesh configuration. The examples above use one device per model.
