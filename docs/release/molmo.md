# Train an expert on Molmo YAM

Use a public subset to train a **new action expert** or **new value expert** on the frozen video
backbone from [Optimist](https://huggingface.co/CMU-AIRe/Optimist). The example builds its own
statistics, sampling plan and queue. It runs two updates, saves a checkpoint and resumes for one more.
The full [training guide](training.md) covers longer runs and fine-tuning existing experts.

This example keeps the original episode IDs, the training split and the original three AV1 camera
streams. Both experts use Flora steps. The value expert also uses alternative goals. These choices
replace the multi-dataset mixture, Argus labels and private prompt rewrites used in the original runs.
No edits to the full recipes or their storage placeholders are needed.

## 1. Prepare shared storage

Use the Google Cloud CLI and a 64-host v5e TPU pod with four chips per host. Only the distributed phases need the whole pod.
The download can run on a CPU machine. Give every worker the same absolute shared filesystem path,
a writable local temporary directory, and access to a fresh Cloud Storage prefix in the pod's region.
Use a bucket with soft delete disabled for this short-lived queue. Keep the prefix private and separate
from other jobs. Check storage costs before starting.

Follow the [installation prerequisites](../../README.md#installation). Run from the repository root.
Install the same environment on all hosts. Set these paths in every shell, replacing the examples.

```bash
uv sync --locked --extra tpu --extra maxdiffusion --extra rlds
source .venv/bin/activate
export OPTIMIST_MOLMO_ROOT=/nfs/shared/optimist-molmo
export OPTIMIST_MOLMO_RUN=gs://YOUR-BUCKET/optimist-molmo
```

Use a fresh directory without symlinks in the path. Allow room for the raw subset (31.75 GB),
policy (26.53 GB), LTX downloads and conversion, plans and temporary files. Queue bundles and
trainer checkpoints go under `OPTIMIST_MOLMO_RUN`.

## 2. Download and check the inputs once

Accept the terms on the [Optimist model page](https://huggingface.co/CMU-AIRe/Optimist) and review
the [LTX terms](optimist.md). If needed, run `uvx --from huggingface_hub hf auth login` on the
download host. Workers only need access to the prepared files.

```bash
python -m scripts.release.molmo_inputs --root "$OPTIMIST_MOLMO_ROOT"
```

Use `--data-only` for an anonymous data check or `--models-only` to prepare just the policy and LTX.
The default downloads complete shards covering episode IDs 0 through 511 from
[MolmoAct2 YAM](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset/tree/e9f21ae15074330839f2ac25ed4b49d76dfa1f9c).
It checks frame ranges, probes video decoding and installs the
[Flora steps, goals and terminal frames](https://huggingface.co/datasets/CMU-AIRe/Optimist-Molmo-YAM/tree/acb1d5a05051aab3a27577d49bb012e341071736).
The full metadata stays in place so filtering a prefix cannot change the train and holdout split.
The policy download omits the separately packaged scorer. Keep the LTX cache alongside its links.

For a different prefix, use `--episodes N` and set `OPTIMIST_MOLMO_EPISODES=N` on every host
before planning or training. Use a fresh workspace and run prefix. Small subsets may have too
few eligible samples for all 64 hosts. The example below assumes the default 512 episodes.

### Stage the verified inputs once

The sampling plan pins the Cloud Storage generation of each data file. A local data folder alone
cannot supply these IDs. From the download host, copy the prepared dataset and the policy to the
**empty, private** destinations from step 1. Keep the label directory, LTX files and cache on
the shared filesystem. All workers must see them at the same paths.

```bash
gcloud storage rsync "$OPTIMIST_MOLMO_ROOT/molmo_yam" "$OPTIMIST_MOLMO_RUN/molmo_yam" --recursive --no-clobber
gcloud storage rsync "$OPTIMIST_MOLMO_ROOT/model" "$OPTIMIST_MOLMO_RUN/assets" --recursive --no-clobber
```

Check that both copies succeeded and stop all writes to the staged model. Orbax requires a completion
marker on Cloud Storage. From a CPU host in the bucket's region, run the following command once before
training. It needs permission to list and read the staged objects and create the marker. The host does
not need a local copy of the dataset or weights.

```bash
python -m scripts.release.molmo_inputs --finalize-model "${OPTIMIST_MOLMO_RUN:?}/assets"
```

The command checks `assets/manifest.json` against the pinned SHA-256 digest, reads and hashes every object
under `policy/99999/params/` at its listed generation, and checks that the inventory has stayed unchanged.
It creates `policy/99999/params/commit_success.txt` only after verification. A rerun rechecks all parameter
bytes even if the marker exists. Check the reported file and byte counts. If verification fails, stop and
inspect the staging prefix. Never create the marker by hand or overwrite a conflicting marker.

Keep the staged inputs unchanged during verification, planning and training. Use a new run prefix
if any input changes. To use a different shared LTX directory, set `OPTIMIST_MOLMO_LTX` on all hosts
to the directory containing `ltx25_backbone/`, `ltx25_text_encoder/` and `text_projection.npz`.

## 3. Build the plan on one host

Use one host in the pod's region. Choose `action` or `value` and use the same choice on every host.

```bash
export EXPERT=action
python -m scripts.release.molmo_train "$EXPERT" plan
```

This computes normalization statistics, determines eligible clip starts and writes the catalog,
epoch plan and 64 host assignments under `$OPTIMIST_MOLMO_ROOT/$EXPERT`. Action training also needs
history statistics, computed from the new catalog. A plan with existing outputs cannot be overwritten.

## 4. Produce, train and resume

Run **each command on all 64 hosts** from the same checkout using your pod's distributed launcher.
Wait for every host to exit successfully before starting the next command. Set `EXPERT` and both
storage variables on each host first. Use one trainer per queue.

```bash
python -m scripts.release.molmo_train "$EXPERT" produce
python -m scripts.release.molmo_train "$EXPERT" train
python -m scripts.release.molmo_train "$EXPERT" resume
```

The example uses `--one-to-one` so each producer writes three four-step bundles to the trainer host
with the same index. This gives every host data even when uploads finish out of order. Use a fresh
queue and let all 64 producers finish before training. Other runs still send bundles to the host
with the fewest waiting tickets by default.

Check for two finite losses and a completed checkpoint under
`$OPTIMIST_MOLMO_RUN/$EXPERT/checkpoint` before resuming. The resumed trainer should restore the
checkpoint and consume the next batch for a third update. Keep the queue, sampler and
checkpoint together until that succeeds. The example leaves files in place for inspection.

Repeat steps 3 and 4 with `EXPERT=value` to exercise the scorer. It has its own statistics, queue
and checkpoint. When finished, keep any checkpoints and plans you need and remove the disposable
run data. Unset `OPTIMIST_MOLMO_ROOT` before using the normal recipe registry.
