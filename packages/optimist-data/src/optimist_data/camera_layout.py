"""Resolve the 3-camera (top, bottom-left, bottom-right) triple for composite views.

LeRobot datasets expose their camera streams as `observation.images.<name>` video
features in `meta/info.json`. Both the training-time loader and the offline composite
encoder need to pick the same three cameras — top, bottom-left, bottom-right — to build
the composite layout. This module is the single source of that selection logic; it is
pure-Python (no torch/JAX/tensorflow) so import-light tools can use it freely.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


# Preferred exact triple (RoboCOIN naming). Tried before the keyword heuristic.
DEFAULT_CAMERA_ORDER: tuple[str, str, str] = (
    "cam_high_rgb",
    "cam_left_wrist_rgb",
    "cam_right_wrist_rgb",
)


# Substring patterns for the keyword heuristic. Inclusive coverage across RoboCOIN-style
# naming (`cam_high_rgb`, `cam_left_wrist_rgb`) and AgiBot-style naming (`head_color`,
# `hand_left_color`); also tolerates `top`/`overhead`/`endpoint`/`ee`/`arm` variants seen
# in other LeRobot datasets.
_TOP_KEYWORDS: tuple[str, ...] = ("high", "front", "head", "top", "overhead")
_HAND_KEYWORDS: tuple[str, ...] = ("wrist", "hand", "endpoint", "ee", "arm")


def resolve_camera_layout_from_features(
    features: dict[str, Any],
    camera_override: tuple[str, str, str] | None = None,
) -> tuple[str, str, str] | None:
    """Pick the (top, bottom-left, bottom-right) camera triple from a dataset's
    `info.json` features dict. Returns None if no triple matches.

    `camera_override` short-circuits the heuristic: if provided, the three names
    are used as-is iff all three exist among the dataset's video features.
    Useful for datasets whose camera naming doesn't match either the exact triple
    or the keyword heuristic below.

    Resolution order:
      1. `camera_override` (validated against available cameras)
      2. The exact `DEFAULT_CAMERA_ORDER` triple
      3. Heuristic: top from `_TOP_KEYWORDS`, then left/right requiring a side
         keyword AND a hand-class keyword (so `left_finger` doesn't satisfy the
         left-wrist slot).

    Fisheye and depth streams are filtered out: fisheye is heavily distorted, and
    depth is single-channel (some datasets store it with dtype=video) — neither can
    fill an RGB composite tile.
    """
    available: list[str] = []
    for key, feature_spec in features.items():
        if isinstance(feature_spec, dict) and feature_spec.get("dtype") == "video":
            key_segments = key.split(".")
            cam_name = ".".join(key_segments[2:]) if len(key_segments) >= 3 else key
            cam_lower = cam_name.lower()
            if "fisheye" not in cam_lower and "depth" not in cam_lower:
                available.append(cam_name)

    if camera_override is not None:
        if all(cam in available for cam in camera_override):
            return camera_override
        logger.warning(
            "camera_override=%s requested but not all three cameras are present in features %s",
            camera_override,
            available,
        )
        return None

    if all(cam in available for cam in DEFAULT_CAMERA_ORDER):
        return DEFAULT_CAMERA_ORDER

    def matches_any_keyword(cam: str, keywords: tuple[str, ...]) -> bool:
        return any(kw in cam for kw in keywords)

    top = left = right = None
    for cam in available:
        cam_lower = cam.lower()
        if top is None and matches_any_keyword(cam_lower, _TOP_KEYWORDS):
            top = cam
            continue
        if left is None and "left" in cam_lower and matches_any_keyword(cam_lower, _HAND_KEYWORDS):
            left = cam
            continue
        if right is None and "right" in cam_lower and matches_any_keyword(cam_lower, _HAND_KEYWORDS):
            right = cam
    if top and left and right:
        return (top, left, right)
    logger.warning(
        "camera resolver found no valid triple. available=%s — pass --camera-override <top>,<bl>,<br> to bypass",
        available,
    )
    return None
