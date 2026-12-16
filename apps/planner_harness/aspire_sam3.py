"""Segment one camera image with SAM3 on the console computer (ASPIRE's segment_object). The
worker releases its GPU allocation on exit.

Usage: aspire_sam3.py QUERY CACHE_DIR < image. The pinned weights load from CACHE_DIR, downloaded there once (the model
is gated: the first download needs a Hugging Face login), so later runs need no network or login."""

import base64
import io
import json
import pathlib
import sys

import numpy as np
from PIL import Image
import torch
from transformers import Sam3Model
from transformers import Sam3Processor

_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"


def main() -> None:
    query = sys.argv[1].strip()
    if not query:
        raise ValueError("Enter the name of the object to segment.")
    cache = pathlib.Path(sys.argv[2])
    image = Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    options = {"cache_dir": cache, "revision": _REVISION}
    processor = Sam3Processor.from_pretrained("facebook/sam3", **options)
    model = Sam3Model.from_pretrained("facebook/sam3", **options).to("cuda").eval()
    inputs = processor(images=image, text=query, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs, threshold=0.5, mask_threshold=0.5, target_sizes=[(image.height, image.width)]
    )[0]
    detections = []
    for box, score, mask in zip(result["boxes"], result["scores"], result["masks"], strict=True):
        binary = mask.detach().cpu().numpy().astype(bool)
        if binary.shape != (image.height, image.width) or not binary.any():
            raise ValueError("SAM3 returned a mask with no pixels or the wrong dimensions.")
        png = io.BytesIO()
        Image.fromarray(binary).save(png, format="PNG")
        detections.append(
            {
                "box_xyxy_px": box.detach().float().cpu().tolist(),
                "confidence": float(score),
                "mask_png": base64.b64encode(png.getvalue()).decode("ascii"),
                "area_px": int(np.count_nonzero(binary)),
            }
        )
    print(json.dumps(detections, allow_nan=False))


if __name__ == "__main__":
    main()
