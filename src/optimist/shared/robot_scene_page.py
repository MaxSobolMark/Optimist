"""Self-contained HTML pages that animate robot meshes in 3D next to the camera frames of the same moments.

The page knows nothing about robots: it receives meshes (sent once per mesh set) and, per clip, the scene-frame
transform of every mesh at every step. `optimist_core.robot_models.ArmModel` produces both. Each clip can hold
several robots ("actors"), for example a solid ground-truth robot and translucent predicted ones; actors that share a
`group` are drawn together and the page shows one group at a time, chosen with buttons, beside the actors without a
group. Point tracks (grasp points) are drawn as dots. The page labels the scene frame's axes in metres, +x forward,
+y left and +z up.

A slider and a play button step through the clip. Playback follows a clock, the video's when there is one, and draws
whichever step that clock has reached, so a slow draw skips steps rather than slowing the motion. Each clip's cameras
are either an encoded video or still frames, of which the one shown is the last at or before the step's time.

The page inlines plotly.js and the data, so it works as an `rt embed` or as a local file.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import dataclasses
import gzip
import importlib.resources
import io
import json
import pathlib
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

import optimist_core.array_typing as at

_TEMPLATE_PATH = pathlib.Path(__file__).with_name("robot_scene_page.html")


@runtime_checkable
class MeshLike(Protocol):
    """A mesh in its own frame: vertices (m), triangles as vertex indices, and an RGB color in [0, 1]."""

    vertices: at.Float[np.ndarray, "v 3"]
    faces: at.Int[np.ndarray, "f 3"]
    rgb: at.Float[np.ndarray, " 3"]


@dataclasses.dataclass(frozen=True)
class SceneActor:
    """One robot body drawn through a clip.

    `geom_transforms` (rotation | translation, in the scene frame) places each mesh of `mesh_set`, in the set's order,
    at each of the clip's steps. `color` paints the whole body (CSS color); None keeps the meshes' own colors. `group`
    puts the actor in a group the page shows one at a time; None always shows it.
    """

    label: str
    mesh_set: str
    geom_transforms: at.Float[np.ndarray, "t g 3 4"]
    opacity: float = 1.0
    color: str | None = None
    group: str | None = None


@dataclasses.dataclass(frozen=True)
class PointTrack:
    """Points (m, scene frame) drawn as dots at each of the clip's steps; `size` is the dots' diameter in pixels and
    `group` is as for `SceneActor`."""

    label: str
    positions: at.Float[np.ndarray, "t p 3"]
    color: str
    size: float = 4.0
    group: str | None = None


@dataclasses.dataclass(frozen=True)
class SceneClip:
    """One selectable clip: steps at `step_times` seconds, and its cameras as still frames or as one video.

    `frames` are shown at `frame_times` seconds. `video` is an encoded video (MP4 bytes, H.264 for every browser)
    whose time 0 is `video_start_time` seconds on the steps' clock. `caption` is shown verbatim above the clip (an
    instruction, say). `table` rows are shown as a small table with the dict keys as columns.
    """

    label: str
    step_times: at.Float[np.ndarray, " t"]
    actors: Sequence[SceneActor]
    frames: Sequence[at.UInt8[np.ndarray, "h w 3"]] = ()
    frame_times: at.Float[np.ndarray, " f"] | None = None
    points: Sequence[PointTrack] = ()
    caption: str = ""
    table: Sequence[Mapping[str, str | float | int]] = ()
    video: bytes | None = None
    video_start_time: float = 0.0

    def __post_init__(self):
        num_steps = len(self.step_times)
        for actor in self.actors:
            if actor.geom_transforms.ndim != 4 or actor.geom_transforms.shape[0] != num_steps:
                raise ValueError(
                    f"{self.label}/{actor.label}: transforms {actor.geom_transforms.shape}, {num_steps} steps"
                )
        for track in self.points:
            if track.positions.ndim != 3 or track.positions.shape[0] != num_steps:
                raise ValueError(f"{self.label}/{track.label}: positions {track.positions.shape}, {num_steps} steps")
        if len(self.frames) != (0 if self.frame_times is None else len(self.frame_times)):
            raise ValueError(f"{self.label}: {len(self.frames)} frames for frame_times {self.frame_times}")
        if self.video is not None and len(self.frames):
            raise ValueError(f"{self.label}: give the cameras as frames or as a video, not both")


def _packed(array: at.Num[np.ndarray, ...], dtype: type[np.number]) -> str:
    """`array` as `dtype` bytes, gzip-compressed and base64-encoded, as the page's `inflate` reads them."""
    return base64.b64encode(gzip.compress(np.ascontiguousarray(array, dtype=dtype).tobytes())).decode()


def _jpeg(frame: at.UInt8[np.ndarray, "h w 3"]) -> str:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _scene_bounds(clips: Sequence[SceneClip], margin_m: float) -> list[list[float]]:
    """Axis ranges covering every actor's mesh origins and every point, plus a margin."""
    positions = []
    for clip in clips:
        for actor in clip.actors:
            num_steps, num_meshes = actor.geom_transforms.shape[:2]
            positions.append(actor.geom_transforms[:, :, :, 3].reshape(num_steps * num_meshes, 3))
        for track in clip.points:
            num_steps, num_points = track.positions.shape[:2]
            positions.append(track.positions.reshape(num_steps * num_points, 3))
    points = np.concatenate(positions)
    low, high = points.min(axis=0) - margin_m, points.max(axis=0) + margin_m
    return [[float(low[axis]), float(high[axis])] for axis in range(3)]


def _clip_data(clip: SceneClip) -> dict:
    return {
        "label": clip.label,
        "caption": clip.caption,
        "table": [dict(row) for row in clip.table],
        "step_times": [round(float(time), 4) for time in clip.step_times],
        "frames": [_jpeg(frame) for frame in clip.frames],
        "frame_times": [] if clip.frame_times is None else [round(float(time), 4) for time in clip.frame_times],
        "video": None if clip.video is None else "data:video/mp4;base64," + base64.b64encode(clip.video).decode(),
        "video_start_time": clip.video_start_time,
        "actors": [
            {
                "label": actor.label,
                "mesh_set": actor.mesh_set,
                "opacity": actor.opacity,
                "color": actor.color,
                "group": actor.group,
                "shape": list(actor.geom_transforms.shape),
                "transforms": _packed(actor.geom_transforms, np.float32),
            }
            for actor in clip.actors
        ],
        "points": [
            {
                "label": track.label,
                "color": track.color,
                "size": track.size,
                "group": track.group,
                "positions": np.round(track.positions, 4).tolist(),
            }
            for track in clip.points
        ],
    }


def build_page(
    clips: Sequence[SceneClip],
    mesh_sets: Mapping[str, Sequence[MeshLike]],
    *,
    title: str = "",
    legend: str = "",
    floor_height: float | None = 0.0,
    margin_m: float = 0.15,
) -> str:
    """The page's HTML. `mesh_sets` maps each actor's `mesh_set` to its meshes, in `geom_transforms` order.

    `title` and `legend` are inserted as HTML. `floor_height` (m) draws a floor plane at that height, or none when
    None. The scene's axes span every actor's mesh origins and every point, plus `margin_m` (m) on each side.
    """
    if not clips:
        raise ValueError("no clips")
    for clip in clips:
        for actor in clip.actors:
            num_meshes = len(mesh_sets[actor.mesh_set])
            if actor.geom_transforms.shape[1:] != (num_meshes, 3, 4):
                raise ValueError(
                    f"{clip.label}/{actor.label}: transforms {actor.geom_transforms.shape} for {num_meshes} meshes"
                )
    meshes = {
        name: [
            {
                "vertices": _packed(mesh.vertices, np.float32),
                "faces": _packed(mesh.faces, np.uint32),
                "color": [round(255 * float(channel)) for channel in mesh.rgb],
            }
            for mesh in set_meshes
        ]
        for name, set_meshes in mesh_sets.items()
    }
    clip_data = [_clip_data(clip) for clip in clips]
    scene = {"bounds": _scene_bounds(clips, margin_m), "floor_height": floor_height}
    plotly_js = (importlib.resources.files("plotly") / "package_data" / "plotly.min.js").read_text()
    replacements = {
        "__PLOTLY__": plotly_js,
        "__TITLE__": title,
        "__LEGEND__": legend,
        "__MESHES__": json.dumps(meshes),
        "__CLIPS__": json.dumps(clip_data),
        "__SCENE__": json.dumps(scene),
    }
    html = _TEMPLATE_PATH.read_text()
    for placeholder, value in replacements.items():
        if placeholder not in html:
            raise ValueError(f"{placeholder} is missing from {_TEMPLATE_PATH}")
        html = html.replace(placeholder, value)
    return html


def write_page(
    path: str | pathlib.Path, clips: Sequence[SceneClip], mesh_sets: Mapping[str, Sequence[MeshLike]], **kwargs
) -> pathlib.Path:
    """Write `build_page(clips, mesh_sets, **kwargs)` to `path`."""
    path = pathlib.Path(path)
    path.write_text(build_page(clips, mesh_sets, **kwargs))
    return path
