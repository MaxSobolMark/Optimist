"""Opt-in JPEG or H.264 encoding for observation images sent over the websocket protocol.

Encoding is off unless a caller asks for it (`WebsocketClientPolicy(jpeg_quality=...)` or `(h264_crf=...)`). With no
tag present, `decode_images` is the identity, so a client or server that does not opt in sends and receives exactly
the bytes it would without this module. When enabled, every `uint8` HWC 3-channel array in a nested observation dict
is replaced by a tagged single-key dict and every `uint8` stack of such frames (THWC) by another:

- JPEG: `{"__jpeg__": <bytes>}` and `{"__jpeg_frames__": [<bytes>, ...]}`, one JPEG per frame;
- H.264: `{"__h264__": <bytes>}` (a one-frame clip) and `{"__h264_frames__": <bytes>}`, the whole stack as one clip
  whose frames are coded against each other, in full colour (4:4:4).

`decode_images` replaces each tag by the decoded array; the encoders and it walk the same tree shape, so they stay
easy to keep in sync. A server says which tags its decoder reads in its metadata (`DECODES_FRAME_STACKS_METADATA_KEY`
for JPEG frame stacks, `DECODES_H264_METADATA_KEY` for H.264); one without the key would hand the policy the tag.
H.264 needs PyAV (`av`) on both sides; it is imported only when used.

Both are lossy, so a decoded image differs from the original. Policies are trained on raw frames, so enable either
only after checking action deltas on the task you plan to run it on (see `docs/remote_inference.md`).
"""

import fractions
import io
from typing import Any

import numpy as np
from PIL import Image

_JPEG_TAG_KEY = "__jpeg__"
_JPEG_FRAMES_TAG_KEY = "__jpeg_frames__"
_H264_TAG_KEY = "__h264__"
_H264_FRAMES_TAG_KEY = "__h264_frames__"
DECODES_FRAME_STACKS_METADATA_KEY = "decodes_jpeg_frame_stacks"
DECODES_H264_METADATA_KEY = "decodes_h264_frame_stacks"
# x264's fastest preset: at a given CRF it spends more bits than the slower presets, for a higher fidelity and half the
# encode time (measured on a YAM request's 17 composites of 192x768: CRF 12 gave 780 KB at 44.1 dB PSNR, encoding in
# 14 ms and decoding in 14 ms; JPEG at quality 95 gave 763 KB at 40.8 dB).
H264_PRESET = "ultrafast"


def _is_rgb_uint8(value: Any, ndim: int) -> bool:
    return isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == ndim and value.shape[-1] == 3


def _encode(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _decode(encoded: Any, tag: str) -> np.ndarray:
    try:
        return np.array(Image.open(io.BytesIO(encoded)).convert("RGB"))
    except Exception as error:
        raise ValueError(f"Malformed {tag!r} tag: value is not decodable JPEG bytes.") from error


def _encode_h264(frames: np.ndarray, crf: int) -> bytes:
    """`uint8` THWC RGB frames as one H.264 clip in full colour (4:4:4) at constant rate factor `crf`."""
    import av

    context = av.CodecContext.create("libx264", "w")
    context.height, context.width = frames.shape[1:3]
    context.pix_fmt = "yuv444p"
    context.time_base = fractions.Fraction(1, 10)
    context.options = {"crf": str(crf), "preset": H264_PRESET}
    packets = []
    for index, frame in enumerate(frames):
        video_frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24").reformat(format="yuv444p")
        video_frame.pts = index
        packets += context.encode(video_frame)
    packets += context.encode(None)
    return b"".join(bytes(packet) for packet in packets)


def _decode_h264(encoded: Any, tag: str) -> np.ndarray:
    import av

    try:
        context = av.CodecContext.create("h264", "r")
        frames = []
        for packet in [*context.parse(bytes(encoded)), *context.parse(None)]:
            frames += [frame.to_ndarray(format="rgb24") for frame in context.decode(packet)]
        frames += [frame.to_ndarray(format="rgb24") for frame in context.decode(None)]
    except Exception as error:
        raise ValueError(f"Malformed {tag!r} tag: value is not decodable H.264 bytes.") from error
    if not frames:
        raise ValueError(f"Malformed {tag!r} tag: the clip holds no frames.")
    return np.stack(frames)


def encode_h264_images(tree: Any, crf: int = 12) -> Any:
    """Replaces every `uint8` HWC 3-channel array in `tree` with `{"__h264__": <bytes>}` (a one-frame clip) and every
    `uint8` THWC 3-channel stack with `{"__h264_frames__": <bytes>}` (one clip), at constant rate factor `crf`.

    Returns:
        A new tree of the same shape; non-image leaves, empty frame stacks and non-dict containers pass
        through unchanged.
    """
    if isinstance(tree, dict):
        return {key: encode_h264_images(value, crf=crf) for key, value in tree.items()}
    if _is_rgb_uint8(tree, ndim=3):
        return {_H264_TAG_KEY: _encode_h264(tree[None], crf)}
    if _is_rgb_uint8(tree, ndim=4) and len(tree):
        return {_H264_FRAMES_TAG_KEY: _encode_h264(tree, crf)}
    return tree


def encode_jpeg_images(tree: Any, quality: int = 90) -> Any:
    """Replaces every `uint8` HWC 3-channel array in `tree` with `{"__jpeg__": <bytes>}` and every `uint8` THWC
    3-channel stack with `{"__jpeg_frames__": [<bytes>, ...]}`.

    Args:
        tree: A nested `dict` (values may be dicts, image arrays, or other leaves).
        quality: PIL JPEG quality (0-95).

    Returns:
        A new tree of the same shape; non-image leaves, empty frame stacks and non-dict containers pass
        through unchanged.
    """
    if isinstance(tree, dict):
        return {key: encode_jpeg_images(value, quality=quality) for key, value in tree.items()}
    if _is_rgb_uint8(tree, ndim=3):
        return {_JPEG_TAG_KEY: _encode(tree, quality)}
    if _is_rgb_uint8(tree, ndim=4) and len(tree):
        return {_JPEG_FRAMES_TAG_KEY: [_encode(frame, quality) for frame in tree]}
    return tree


def decode_images(tree: Any) -> Any:
    """Undoes the tagging of `encode_jpeg_images` and `encode_h264_images`: replaces every `{"__jpeg__": <bytes>}` or
    `{"__h264__": <bytes>}` leaf with the decoded `uint8` HWC array and every `{"__jpeg_frames__": [...]}` or
    `{"__h264_frames__": <bytes>}` leaf with the decoded THWC stack; each carries its codec's loss.

    A disabled (never-encoded) tree has no such tag anywhere, so this is the identity on it.

    Raises:
        ValueError: if a single-key tag dict is present but its value is not decodable image bytes (that shape
            cannot legitimately occur any other way in this protocol).
    """
    if isinstance(tree, dict):
        if tuple(tree.keys()) == (_JPEG_TAG_KEY,):
            return _decode(tree[_JPEG_TAG_KEY], _JPEG_TAG_KEY)
        if tuple(tree.keys()) == (_JPEG_FRAMES_TAG_KEY,):
            frames = tree[_JPEG_FRAMES_TAG_KEY]
            if not isinstance(frames, (list, tuple)) or not frames:
                raise ValueError(f"Malformed {_JPEG_FRAMES_TAG_KEY!r} tag: expected a non-empty list of JPEG bytes.")
            return np.stack([_decode(frame, _JPEG_FRAMES_TAG_KEY) for frame in frames])
        if tuple(tree.keys()) == (_H264_TAG_KEY,):
            frames = _decode_h264(tree[_H264_TAG_KEY], _H264_TAG_KEY)
            if len(frames) != 1:
                raise ValueError(f"Malformed {_H264_TAG_KEY!r} tag: expected a one-frame clip, got {len(frames)}.")
            return frames[0]
        if tuple(tree.keys()) == (_H264_FRAMES_TAG_KEY,):
            return _decode_h264(tree[_H264_FRAMES_TAG_KEY], _H264_FRAMES_TAG_KEY)
        return {key: decode_images(value) for key, value in tree.items()}
    return tree
