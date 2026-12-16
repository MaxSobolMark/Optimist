# Per-camera re-encodes

Training decodes each camera's video at a fixed size: the top camera 384 pixels high and each wrist camera 226. The
source videos are large, often AV1, and slow to decode, so ABC-130k, MolmoAct2 YAM, RoboCOIN and AgiBot Beta were
re-encoded per camera with x264 (CRF 22, preset medium, a keyframe every 30 frames).

Use [`scripts/encode_composite_videos.py`](../../scripts/encode_composite_videos.py) with a GCS dataset
root and a fresh destination. Set up Google Application Default Credentials and install FFmpeg
with `libx264` and `ffprobe`. For [ABC-130k](../abc_130k/README.md), set `SOURCE_BUCKET` and
`DEST_BUCKET` to bucket names without `gs://`. The camera order is top, left wrist, right wrist.

```bash
python scripts/encode_composite_videos.py --mode per_camera --crf 22 \
    --dataset-root "gs://${SOURCE_BUCKET:?}/lerobot" --dataset abc_130k --camera-override top,left,right \
    --bucket "${DEST_BUCKET:?}" --gcs-prefix lerobot/per_camera_true_aspect
```

The encoder writes only `videos/` and records its settings in `videos/per_camera_video_encoding.json`.
Copy `meta/` and `data/` beside the videos under `lerobot/per_camera_true_aspect/abc_130k/`.
Check that each video has the same frame count and timestamps as its source.

## Aspect ratios

The first pass used a fixed shape (top 384x512, wrists 226x302). This squeezes cameras that record 16:9.
The current encoder uses each camera's display aspect ratio and square pixels. ABC-130k, MolmoAct2 YAM
and 24 RoboCOIN repositories were encoded again this way. The 52 RoboCOIN repositories with 4:3 cameras
and AgiBot Beta kept their first encodes. The [70 AgileX repositories](../robocoin/README.md) were added later.
