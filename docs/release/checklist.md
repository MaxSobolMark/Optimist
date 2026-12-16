# Release plan and preflight checklist

Start with the [quick start](../../README.md#quick-start). The source release supports an offline planner trial
and synthetic model checks. Verify learned inference and real training separately when you have their inputs.
For each check, record the command, environment, result and evidence. Mark skipped checks and missing inputs.

## Freeze the candidate

- [ ] Record the source revision, pinned MaxDiffusion and Qwix revisions, and the archive SHA-256.
  Keep a manifest of file paths, modes and hashes. Compare two exports of the same revisions using
  `sha256sum "$ARCHIVE_A" "$ARCHIVE_B"` with both archive paths set. Investigate any difference.
- [ ] Review licenses, attribution and redistribution rights, including the robot description and planner
  vocabulary. Check the final contents for credentials, private paths, recordings, local profiles, broken
  links and unresolved Git LFS pointers. Keep reports outside the source tree.
- [ ] Extract the archive into a new directory on Linux. Follow [Installation](../../README.md#installation)
  with a fresh environment and no deployment credentials. Verify the locked dependencies resolve, including
  the pinned LeRobot revision. Record `python --version`, `uv --version` and `sha256sum uv.lock`.

- [ ] Build the inference wheel from the unpacked public source before changing any storage placeholders.
  Use an empty output directory outside the checkout. Check both artifacts and record their digests.

```bash
dist=$(mktemp -d) &&
  uv build --wheel scripts/release/inference --out-dir "$dist" &&
  python -m scripts.release.verify_distribution "$ARCHIVE_A" "$dist"/*.whl &&
  sha256sum "$ARCHIVE_A" "$dist"/*.whl
```

The storage check inspects first-party storage references, including compressed vocabulary provenance.
Review test fixtures and bundled forks separately. Check for secrets and private identifiers independently.
Distribute the wheel itself. Local installs may add metadata containing absolute paths.

## Offline checks

- [ ] With converted local data, launch the [alignment viewer](alignment.md). Check camera order,
  motion traces and action horizons without supplying training statistics.

- [ ] Record one episode using the [scripted trial](../../apps/planner_harness/README.md#try-it-offline-no-robot-no-model-no-gpu).
  The automated test uses temporary storage.
  Open the [read-only console](../../apps/planner_harness/README.md#compare-a-prediction-with-execution).
  Verify the selected candidate, paired playback, stepping, camera selection
  and the stop at each replan. Check that a missing frame cannot display a previous prediction.

Run from the project root with the environment active. Use a new report directory for each attempt.

```bash
reports=$(mktemp -d) &&
  JAX_PLATFORMS=cpu python -m pytest -q -m manual apps/planner_harness/e2e_test.py &&
  JAX_PLATFORMS=cpu python -m scripts.release.assets --output "$reports/assets.json" &&
  python -m scripts.release.restart --output "$reports/restart.json"
```

- [ ] Expect one passing planner trial, 14 registered recipes in the inventory, and
  `Restart reproduced the uninterrupted trajectory exactly.` Require zero exit status for each command.
  The planner uses loopback sockets. An empty inventory usually means the MaxDiffusion extra or a bundled
  fork is missing. Repeat the full locked sync. Use a new output path if a report already exists.
- [ ] Run the [single CPU model check](verification.md#check-a-model-offline). It needs Linux `taskset`.
  Expect one verified recipe. For release qualification, run the [full verification](verification.md#offline-checks),
  including the package checks, test suite, plot restart and all five training recipes. Compare against a
  reference on the same host when available. Investigate the first mismatch before changing a baseline.

## Learned inference

Treat each model package as a separate artifact. Read the cards for [Optimist](optimist.md) and
[Optimist-Base](optimist-base.md) and confirm that the recipe numbers, conventions and measurements
apply to the package under review. Use the [package instructions](assets.md#inference-packages) for
storage estimates, required inputs and local builds.

- [ ] Confirm each manifest digest against an independent trusted record. Record its SHA-256, the
  source revision, package revision, file count and byte count. Check that the source and package
  OCDBT data blobs match. Review metadata redactions, normalization, the negative prompt and both
  convention records separately. Keep the evidence for the restored scorer conventions with the private
  verification records. Stop on missing or conflicting evidence.
- [ ] Use the [GPU launcher](../remote_inference.md#prepare-and-serve-a-package) with both forks present.
  Set `BASE` and `OPTIMIST` to the absolute package directories. Prepare in a clean environment with
  a private `HF_HOME` and access to the pinned LTX-2.5 inputs. Retain the upstream files for the linked
  encoder. Expect `Verified` for each model and a zero exit status.

```bash
bash scripts/release/serve.sh "${BASE:?}" --prepare-only &&
  bash scripts/release/serve.sh "${OPTIMIST:?}" --prepare-only
```

- [ ] Restore each configuration below in turn. Wait for the loopback server, probe from another terminal
  in the same GPU environment, then stop the server before trying the next row. Time startup separately
  from the first request at each candidate count and subsequent requests. With cached weights, it took
  about 7 minutes for Base and 18 minutes for scored Optimist to become ready. First requests also took
  minutes. Record the hardware and memory limits for this run.

| Start from the source root | Probe candidate counts |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh "${BASE:?}"` | `1` |
| `CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh "${OPTIMIST:?}"` | `1` |
| `CUDA_VISIBLE_DEVICES=0,1 bash scripts/release/serve.sh "${OPTIMIST:?}" --best-of-n` | `1 4` |

Run the first probe for either single-candidate server. Run the second for scored Optimist.
The client can wait indefinitely for a server. The examples bound each run to one hour on Linux.
If it times out, inspect server logs for progress or failure before retrying.

```bash
timeout 1h python -u -m scripts.probe_policy_server --address 127.0.0.1:8000 --candidates 1 --repeats 3
```

```bash
timeout 1h python -u -m scripts.probe_policy_server --address 127.0.0.1:8000 --candidates 1 4 --repeats 3
```

- [ ] Expect `bimanual_eef` inputs and three timed requests per count with `(90, 20)` actions.
  The probe uses synthetic observations. Separately capture every trajectory and score on authorized
  recordings. Require finite values, correct shapes, the highest Q index when scoring, exact agreement
  between committed and selected actions, and decodable futures for every candidate.
- [ ] Repeat with the original weights and the package, matching observations, request order, sampler
  settings and hardware. Measure position, rotation, opening, pixels and ranking changes against the
  variability of repeated reference launches. Also score identical candidate tensors to isolate the
  scorer. Include close rankings. Define task tolerances before interpreting drift. Synthetic probes
  showed different trajectories across runs and cannot establish numerical parity or robot safety.
- [ ] Before announcing a hosted package, verify a cold download from a trusted immutable revision
  using `--revision` and empty caches. Check authentication where required, compare the manifest
  with the approved digest and repeat preparation, restore and probes. A cached snapshot alone cannot
  establish that others can fetch it. Keep provider placeholders until endpoints are confirmed.

## Real data and training

- [ ] Pick one of the [training mixtures](assets.md#recipe-families). Check the
  [source requirements](assets.md#source-coverage) for every selected dataset. Verify episode IDs,
  camera order, timestamps, actions and prompt alignment on representative clips. Rebuild
  [normalization](../norm_stats.md), eligibility and version 7 sampling plans for a changed population.
- [ ] For the original Molmo YAM dataset, [verify the terminal frames](assets.md#molmo-yam-terminal-frames)
  against the full episode metadata before filtering. Expect 32,246 episodes and 55 exclusions.
  Use the [shared-video check](verification.md#real-dataset-checks) to verify decoding and row offsets.
- [ ] When using the separate Flora annotation package, run `sha256sum -c SHA256SUMS` in its root.
  Match the `steps/` files to the correct source episodes and pair `goals/` with the same step digests for
  the scorer. Verify that no negative renders the original instruction. The exclusion of 13 FineART alternatives
  changes the historical inputs. Check clips at step boundaries and review alternative goal quality.
  Obtain Argus inputs separately where required. These tables contain neither source videos nor model weights.
- [ ] For distributed training, review the [device and storage requirements](../../README.md#prepare-a-deployment)
  before allocating resources. Start a producer and its matching trainer with an isolated queue. Verify
  that the first two updates have finite training loss and that a checkpoint commits.
  For the [restart check](verification.md#restart-behavior), keep the same queue and increase the requested
  update count so training continues. Check producer logs and stop trial workers afterward.

## Release decision

- [ ] Verify that each model package includes its notice, license and acceptable use policy.
  Check these files separately from the weights listed in the manifest.
- [ ] Check redistribution rights for source files, weights and annotations, including captions,
  vocabulary excerpts, source identifiers and metadata.
- [ ] Match the final archive digest to the tested candidate. List verified platforms, known failures,
  omitted assets and checks still outstanding.
