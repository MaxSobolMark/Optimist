# Compare robot motion across datasets

Use the alignment viewer to check which arm, direction and gripper movement a recorded action represents.
It runs locally on CPU with converted datasets. You can start without a robot, model weights, cloud
credentials or training statistics.

## Start with one dataset

Follow the [Linux installation](../../README.md#installation) from the source checkout. Include the
`webapp`, `maxdiffusion` and `tpu` extras for CPU use. Install FFmpeg and its shared libraries.
Run these commands from the repository root.

```bash
source .venv/bin/activate
export JAX_PLATFORMS=cpu GRADIO_ANALYTICS_ENABLED=False
python -m apps.dataset_alignment_webapp.app --help
```

For a first check, use the same converted [Molmo YAM](../../data_pipeline/molmo_yam/README.md) dataset
on both sides. Point `YAM` to the LeRobot v3 directory containing `meta/info.json`, episode metadata,
`data/` Parquet files and tiled MP4s under `videos/composite_448x544/chunk-*/`. This viewer expects the
top camera above the two wrist cameras. Three separate camera files alone do not satisfy this example.

```bash
export YAM=/path/to/converted/yam
python -m apps.dataset_alignment_webapp.app \
  --dataset-a yam --dataset-b yam --yam-root "$YAM" \
  --max-match-episodes 4 --share-port 7860
```

Wait for the scan to finish, then open http://127.0.0.1:7860. The server listens on loopback by default.
The 3D view loads Plotly from a CDN in the browser. Camera clips and scan results use a fresh private
cache per launch. If you set `--clip-cache-dir`, use a dedicated directory and change it when the input
data or corrections change. Keep unrelated or sensitive files out of directories served by the app.
Stop the server with Ctrl+C.

## Check the alignment

1. Load a pair with visible movement. Confirm that the two wrist videos follow the expected arms.
   With one dataset on both sides, a clip can match itself. This checks the viewer and video layout.
2. Inspect the state traces alongside the 3D trail. Switch to actions and vary the horizon to compare
   targets at different offsets from the current pose. These are base-frame measurements before
   training normalization. The action view does not show the wrist-relative inputs to the action expert.
3. Use single-axis isolation to check a direction or a gripper change against the footage. Inspect the
   motion yourself. Similarity alone cannot establish synchronization or calibration.
4. For a cross-dataset comparison, restart with a different side and provide its matching root. For
   example, replace `--dataset-a yam` with `--dataset-a abc --abc-root /path/to/converted/abc` for
   ABC-130k in the tiled LeRobot v2.1 layout. Keep the YAM arguments for side B.

The matcher compares mean-centered positions in metres and gripper openings on a 0–1 scale. A large
gripper change can outweigh a small reach. The motion filter uses the average peak-to-peak displacement
across six position coordinates. Its default is 0.01 metres.

If there are no moving matches, increase `--max-match-episodes` or lower `--min-motion`. If traces
appear without video, check the composite path, camera layout and FFmpeg installation.

## RoboCOIN

To compare a RoboCOIN dataset on either side, set `OPTIMIST_PRECOMPUTE_CACHE_DIR` to a trusted
[loader cache](assets.md#robocoin-loader-cache) prepared for the same local root, split and episode
selection. The viewer defaults to `--split all`. If you limit episodes with `--max-episodes-per-spec`,
the cache must cover that exact selection. The viewer's clip cache is separate.
