"""LeRobot-format loader for RoboCOIN (random-access).

The LeRobot dataset has only the raw per-frame `subtask_annotation` (length-5 int32 per frame, each entry a
subtask index). The per-subtask fields the RL targets need are derived **at loader init** by walking each
episode once and storing:

    self._steps_to_subtask_end_by_ds[ds_idx]  # [num_frames, 5] int32
    self._first_null_index_by_ds[ds_idx]      # [num_frames]    int32
    self._subtask_annotation_by_ds[ds_idx]    # [num_frames, 5] int32
    self._subtask_index_to_text_by_ds[ds_idx] # dict[int, str]

Loader config expectations:
    - Per-frame: `action`, `observation.state`, `observation.images.cam_*`,
      `subtask_annotation` (length-5 int32). When `use_eef=True`, also
      `gripper_open_scale_state` and `gripper_open_scale_action`; the end-effector poses come from
      forward kinematics of the arm joints through the AgileX model (`agilex_aloha_kinematics`).
    - Sidecar: `{root}/annotations/subtask_annotations.jsonl` — one JSON
      object per line with keys `subtask_index` (int) and `subtask` (str);
      the line whose `subtask == "null"` marks the null subtask index.
    - `meta.fps` carries the dataset fps (single value per LeRobot dataset).
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import hashlib
import io
import json
import logging
import os
import pathlib
import re
from typing import Any, ClassVar, Literal
import uuid
import zipfile

from etils import epath
import numpy as np
import pandas as pd

import optimist_core.agilex_aloha_kinematics as _agilex_aloha_kinematics
import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.camera_layout as camera_layout
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# =============================================================================
# Dataset selection / canonicalization
# =============================================================================
# - Keep only the robot types in `ALLOWED_ROBOT_TYPES` (`Agilex_Cobot_Magic` only on request), minus `UNUSABLE_REPOS`;
#   drop `FROZEN_CAMERA_EPISODES`.
# - Default 3-camera triple, fall back to pattern matching on the available
#   non-fisheye cameras if any of the defaults are missing.
# - Reorder `observation.state`/`action` to canonical name order (`REQUIRED_DIM_NAMES`). EEF-space grippers
#   come from RoboCOIN's canonical `gripper_open_scale_*` columns. Mobile-base / extra dims are dropped.
# - Per-repo deterministic 95/5 train/val via the shared
#   `lerobot_rl_dataset.split_episode_indices` helper. The repos in
#   `VAL_ONLY_REPOS` are forced 100% to val.

# The AgileX dual-arm robots `agilex_aloha_kinematics` describes, with the empirical (closed, fully open)
# values of their `gripper_open_scale` columns: the 1st and 99th percentile over a sample of the training
# episodes. RoboCOIN's scale divides the raw opening by 0.8, which the grippers never reach, so fully open
# sits at 0.87 or 0.80. The repos named `Agilex_Cobot_Magic_*` store it on [0, 1] instead (1st and 99th percentile
# 0.0 and 1.0 over their grippers that open and close; closed at 0 checked on wrist frames). RoboCOIN's other
# platforms have no robot model the gripper poses can come from.
GRIPPER_OPEN_SCALE_RANGES: dict[str, tuple[float, float]] = {
    "Split_aloha": (0.0, 0.870),
    "Cobot_Magic": (0.0, 0.802),
    "Agilex_Cobot_Magic": (0.0, 1.0),
}
ALLOWED_ROBOT_TYPES: tuple[str, ...] = tuple(GRIPPER_OPEN_SCALE_RANGES)

REQUIRED_DIM_NAMES: tuple[str, ...] = (
    *(f"left_arm_joint_{i}_rad" for i in range(1, 7)),
    "left_gripper_open",
    *(f"right_arm_joint_{i}_rad" for i in range(1, 7)),
    "right_gripper_open",
)

GRIPPER_OPEN_SCALE_DIM_NAMES: tuple[str, ...] = (
    "left_gripper_open_scale",
    "right_gripper_open_scale",
)

# Positions of the twelve arm joints among `REQUIRED_DIM_NAMES`, left arm then right arm; the gripper slots between
# them are not joints.
_ARM_JOINT_SLOTS: tuple[int, ...] = (*range(6), *range(7, 13))
_ARM_JOINT_NAMES: tuple[str, ...] = tuple(REQUIRED_DIM_NAMES[slot] for slot in _ARM_JOINT_SLOTS)

# How far (rad) past the PiPER joint limits an arm joint reading still counts as genuine. RoboCOIN's arms at rest read
# up to ~0.03 rad past the limits. The corrupt-joint scan of every state and action frame of all 48,587 episodes of the
# 156 AgileX repos flagged a frame when an arm joint was non-finite or this far past the limits: 189 episodes were
# flagged, with readings up to 33071 rad, and no frame of any other episode was. A kept episode therefore cannot trip
# `require_arm_joints_within_limits`.
ARM_JOINT_LIMIT_MARGIN_RAD = 0.3


def require_arm_joints_within_limits(joint_block: at.Float[np.ndarray, "*b 14"], *, source: str) -> None:
    """Raise if an arm joint of `joint_block` (`REQUIRED_DIM_NAMES` order) is non-finite or more than
    `ARM_JOINT_LIMIT_MARGIN_RAD` past the PiPER arm's range. `source` names where the readings came from.

    The grippers are not arm joints; their slots are not checked. The message names the first offending reading
    and its row among the block's leading axes flattened.
    """
    num_rows = int(np.prod(joint_block.shape[:-1]))
    arm_joints = joint_block.reshape(num_rows, joint_block.shape[-1])[:, _ARM_JOINT_SLOTS]
    lower = np.tile(_agilex_aloha_kinematics.ARM_JOINT_LOWER_LIMITS, 2) - ARM_JOINT_LIMIT_MARGIN_RAD
    upper = np.tile(_agilex_aloha_kinematics.ARM_JOINT_UPPER_LIMITS, 2) + ARM_JOINT_LIMIT_MARGIN_RAD
    out_of_range = ~np.isfinite(arm_joints) | (arm_joints < lower) | (arm_joints > upper)
    if not out_of_range.any():
        return
    row, joint = (int(index) for index in np.argwhere(out_of_range)[0])
    raise ValueError(
        f"{source}: {_ARM_JOINT_NAMES[joint]} reads {arm_joints[row, joint]} rad at row {row} of the read, outside "
        f"[{lower[joint]:.3f}, {upper[joint]:.3f}] (the PiPER range widened by {ARM_JOINT_LIMIT_MARGIN_RAD} rad); "
        f"{int(out_of_range.sum())} of {out_of_range.size} arm joint readings in the read are out of range. Corrupt "
        "joint readings must be left out of the dataset (`joint_exclusion_table_path`)."
    )


VAL_ONLY_REPOS: frozenset[str] = frozenset(
    {
        "Split_aloha_plate_storage",
        "Cobot_Magic_cut_banana",
    }
)


# How late each repo's videos (every camera) show the arm relative to its recorded state and actions, in milliseconds,
# negative when the video leads, as (first raw `episode_index`, delay) steps: a delay holds from its episode index
# until the next step's. Measured on every episode by fitting the image motion of each wrist camera to the arm's
# motion over a range of lags; a delay is the median over a repo's (or episode range's) episodes whose two wrist
# cameras agree, or over every measured episode when fewer than five agree. In Cobot_Magic_make_hamburger too few
# cameras are explained well enough by the arm's motion for either median, so its delay is the mode over its weakly
# explained cameras. Recording sessions differ, which is why five repos change delay between episode ranges. The
# `Agilex_Cobot_Magic_*` repos were measured the same way on every episode, against the rotation of each arm's last
# link; in the seven whose wrist cameras explain the arm in fewer than 20 episodes, the delay comes from the half of
# the head image on each moving arm's side instead (over all repos it reads about 12 ms below the wrist cameras').
VIDEO_DELAY_MS: dict[str, tuple[tuple[int, int], ...]] = {
    "Agilex_Cobot_Magic_classify_objects_eight": ((0, 50),),
    "Agilex_Cobot_Magic_classify_objects_six": ((0, 40),),
    "Agilex_Cobot_Magic_close_drawer_bottom": ((0, 25),),
    "Agilex_Cobot_Magic_close_drawer_upper": ((0, 35),),
    "Agilex_Cobot_Magic_connect_block": ((0, -10),),
    "Agilex_Cobot_Magic_erase_board": ((0, 25),),
    "Agilex_Cobot_Magic_erase_board_left": ((0, 20),),
    "Agilex_Cobot_Magic_erase_board_left_side": ((0, 40),),
    "Agilex_Cobot_Magic_erase_board_passing_left_to_right": ((0, 35),),
    "Agilex_Cobot_Magic_erase_board_passing_right_to_left": ((0, 40),),
    "Agilex_Cobot_Magic_erase_board_right": ((0, 30),),
    "Agilex_Cobot_Magic_fold_short_sleeve_black": ((0, 45),),
    "Agilex_Cobot_Magic_fold_short_sleeve_white": ((0, 0),),
    "Agilex_Cobot_Magic_fold_shorts_khaki": ((0, 50),),
    "Agilex_Cobot_Magic_fold_towel": ((0, 35),),
    "Agilex_Cobot_Magic_fold_towel_blue": ((0, 0),),
    "Agilex_Cobot_Magic_fold_towel_blue_tray": ((0, 50),),
    "Agilex_Cobot_Magic_fold_towel_brown": ((0, 0),),
    "Agilex_Cobot_Magic_fold_towel_grey_tray": ((0, 50),),
    "Agilex_Cobot_Magic_fold_towel_pink_tray": ((0, 35),),
    "Agilex_Cobot_Magic_fold_towel_purple": ((0, 0),),
    "Agilex_Cobot_Magic_fold_towel_tray_twice": ((0, 40),),
    "Agilex_Cobot_Magic_fold_towel_yellow_tray": ((0, 35),),
    "Agilex_Cobot_Magic_heat_burger": ((0, 0),),
    "Agilex_Cobot_Magic_heat_sandwich": ((0, 0),),
    "Agilex_Cobot_Magic_make_sandwiche": ((0, 0),),
    "Agilex_Cobot_Magic_move_mouse": ((0, 15),),
    "Agilex_Cobot_Magic_move_mouse_pen": ((0, 10),),
    "Agilex_Cobot_Magic_move_mouse_pen_black_tablecloth": ((0, 40),),
    "Agilex_Cobot_Magic_move_mouse_pen_green_tablecloth": ((0, 30),),
    "Agilex_Cobot_Magic_move_mouse_pen_khaki_tablecloth": ((0, 35),),
    "Agilex_Cobot_Magic_move_mouse_pen_red_tablecloth": ((0, 35),),
    "Agilex_Cobot_Magic_move_object": ((0, 30),),
    "Agilex_Cobot_Magic_move_object_beige_tablecloth": ((0, 30),),
    "Agilex_Cobot_Magic_move_object_black_tablecloth": ((0, 50),),
    "Agilex_Cobot_Magic_move_object_green_tablecloth": ((0, 45),),
    "Agilex_Cobot_Magic_move_object_red_tablecloth": ((0, 55),),
    "Agilex_Cobot_Magic_move_pencil_sharpener": ((0, 30),),
    "Agilex_Cobot_Magic_open_drawer_bottom": ((0, 45),),
    "Agilex_Cobot_Magic_organize_test_tube": ((0, 35),),
    "agilex_cobot_magic_pass_object_left_to_right_black_tablecloth": ((0, 40),),
    "agilex_cobot_magic_pass_object_left_to_right_green_tablecloth": ((0, 35),),
    "agilex_cobot_magic_pass_object_left_to_right_white_tablecloth": ((0, 35),),
    "agilex_cobot_magic_pass_object_right_to_left_black_tablecloth": ((0, 45),),
    "agilex_cobot_magic_pass_object_right_to_left_green_tablecloth": ((0, 40),),
    "agilex_cobot_magic_pass_object_right_to_left_khaki_tablecloth": ((0, 40),),
    "agilex_cobot_magic_pass_object_right_to_left_red_tablecloth": ((0, 55),),
    "agilex_cobot_magic_pass_object_right_to_left_white_tablecloth": ((0, 40),),
    "Agilex_Cobot_Magic_place_towel_flat": ((0, 0),),
    "Agilex_Cobot_Magic_pour_drink_bottle_cup": ((0, 35),),
    "Agilex_Cobot_Magic_pour_drink_bottle_cup_cup": ((0, 35),),
    "Agilex_Cobot_Magic_pour_water_bottle_cup_cup": ((0, 35),),
    "Agilex_Cobot_Magic_pour_water_middle_cup": ((0, 35),),
    "Agilex_Cobot_Magic_pour_water_pink_cup": ((0, 35),),
    "Agilex_Cobot_Magic_seal_bag": ((0, 35),),
    "Agilex_Cobot_Magic_stack_block": ((0, 5),),
    "Agilex_Cobot_Magic_storage_bread_basket": ((0, 30),),
    "Agilex_Cobot_Magic_storage_fruit_basket": ((0, 35),),
    "Agilex_Cobot_Magic_storage_fruit_bowl": ((0, 40),),
    "Agilex_Cobot_Magic_storage_lemon_mango": ((0, 35),),
    "Agilex_Cobot_Magic_storage_object": ((0, 40),),
    "Agilex_Cobot_Magic_storage_object_basket": ((0, 30),),
    "Agilex_Cobot_Magic_storage_object_closest_apple": ((0, 35),),
    "Agilex_Cobot_Magic_storage_object_closest_cube": ((0, 45),),
    "Agilex_Cobot_Magic_storage_object_left": ((0, 25),),
    "Agilex_Cobot_Magic_storage_object_red_tablecloth": ((0, 45),),
    "Agilex_Cobot_Magic_storage_orange_basket_left": ((0, 45),),
    "Agilex_Cobot_Magic_storage_orange_white_bag": ((0, 35),),
    "Agilex_Cobot_Magic_storage_peach_brown_bag": ((0, 35),),
    "Agilex_Cobot_Magic_storage_peach_white_bag": ((0, 30),),
    "Cobot_Magic_box_storage_chopsticks": ((0, 25),),
    "Cobot_Magic_cap_the_pen_a": ((0, -10),),
    "Cobot_Magic_catch_the_ball": ((0, 180),),
    "Cobot_Magic_classification_of_fruits_and_vegetables": ((0, 30),),
    "Cobot_Magic_classification_of_fruits_and_vegetables_a": ((0, 25),),
    "Cobot_Magic_classification_of_tableware": ((0, 45),),
    "Cobot_Magic_clean_blackboard": ((0, 305),),
    "Cobot_Magic_clean_up_the_tableware": ((0, 25),),
    "Cobot_Magic_clear_the_desktop": ((0, -30),),
    "Cobot_Magic_close_book": ((0, -20),),
    "Cobot_Magic_close_button": ((0, -15),),
    "Cobot_Magic_cube_reset": ((0, 300),),
    "Cobot_Magic_cut_banana": ((0, 305),),
    "Cobot_Magic_desktop_organization": ((0, 300),),
    "Cobot_Magic_drawer_storage_mineral_water": ((0, 175),),
    "Cobot_Magic_fold_clothes": ((0, 40),),
    "Cobot_Magic_fold_the_towel": ((0, -5),),
    "Cobot_Magic_fold_towel_a": ((0, 150),),
    "Cobot_Magic_food_packaging": ((0, 305),),
    "Cobot_Magic_make_fruit_salad": ((0, 300),),
    "Cobot_Magic_make_hamburger": ((0, 310),),
    "Cobot_Magic_mobile_cube": ((0, 295),),
    "Cobot_Magic_mobile_cube_blackboard": ((0, 305),),
    "Cobot_Magic_move_beverage": ((0, 300),),
    "Cobot_Magic_move_plate": ((0, 305),),
    "Cobot_Magic_move_the_ball": ((0, 305),),
    "Cobot_Magic_move_the_ball_and_the_cube_block": ((0, 300),),
    "Cobot_Magic_move_the_ball_interference": ((0, 320),),
    "Cobot_Magic_move_the_bread": ((0, 165),),
    "Cobot_Magic_move_the_cup": ((0, 165),),
    "Cobot_Magic_move_the_plate": ((0, 185),),
    "Cobot_Magic_move_the_small_ball": ((0, 190),),
    "Cobot_Magic_movethe_position_of_the_bluetooth": ((0, 180),),
    "Cobot_Magic_open_the_shoebox": ((0, -15),),
    "Cobot_Magic_place_square_pyramid": ((0, 310),),
    "Cobot_Magic_place_the_cube_block": ((0, 305),),
    "Cobot_Magic_place_the_test_tube": ((0, -20),),
    "Cobot_Magic_plate_storage_apple": ((0, 155),),
    "Cobot_Magic_plate_storage_bread": ((0, 165),),
    "Cobot_Magic_plate_storaje_baozi": ((0, 35),),
    "Cobot_Magic_pot_storage_steamer": ((0, 20),),
    "Cobot_Magic_pour_drink": (
        (0, 305),
        (515, 25),
        (843, 310),
        (1191, 35),
        (1262, 140),
        (1272, 30),
    ),
    "Cobot_Magic_pour_water_a": ((0, 305),),
    "Cobot_Magic_pour_water_bottle": ((0, 295),),
    "Cobot_Magic_prepare_breakfast": ((0, 295),),
    "Cobot_Magic_pull_zipper": ((0, 305),),
    "Cobot_Magic_pushing_magnet": ((0, 295),),
    "Cobot_Magic_put_in_the_pear": ((0, 155),),
    "Cobot_Magic_put_the_building_block_on_the_table": ((0, 155),),
    "Cobot_Magic_steamer_storage_dumpling": ((0, 30),),
    "Cobot_Magic_storage_plate": ((0, -10),),
    "Cobot_Magic_take_out_a_pen_from_the_pen_holder": ((0, -25),),
    "Cobot_Magic_take_out_the_bread": ((0, 30),),
    "Cobot_Magic_take_the_shoes_off_the_shelf": ((0, 35),),
    "Cobot_Magic_the_box_stores_table_tennis_balls": ((0, 25),),
    "Cobot_Magic_the_plate_holds_the_fruit": ((0, 30),),
    "Cobot_Magic_the_plate_holds_the_vegetables": ((0, 30),),
    "Cobot_Magic_turn_off_the_desk_lamp": ((0, 35),),
    "Cobot_Magic_turn_on_the_bulb": ((0, 170),),
    "Cobot_Magic_turn_on_the_desk_lamp": ((0, 30),),
    "Cobot_Magic_twist_bottle_cap": ((0, 300),),
    "Cobot_Magic_vase_storage_flower": ((0, 40),),
    "Cobot_Magic_water_bottle_storage": ((0, 305),),
    "Split_aloha_basket_storage_banana": (
        (0, 295),
        (200, 60),
    ),
    "Split_aloha_basket_storage_bread": ((0, 40),),
    "Split_aloha_basket_storage_egg_yolk_pastry": ((0, 305),),
    "Split_aloha_basket_storage_long_bread": ((0, 305),),
    "Split_aloha_basket_storage_orange": (
        (0, 310),
        (444, 60),
    ),
    "Split_aloha_basket_storage_peach": (
        (0, 300),
        (297, 60),
        (498, 295),
    ),
    "Split_aloha_fold_the_pants": ((0, 40),),
    "Split_aloha_plate_storage": ((0, 40),),
    "Split_aloha_pour_rice": ((0, 305),),
    "Split_aloha_pour_tea": (
        (0, 300),
        (199, 50),
    ),
    "Split_aloha_scoop_coffee_beans": ((0, 40),),
    "Split_aloha_stack_baskets": ((0, 40),),
    "Split_aloha_stir_coffee": ((0, 35),),
    "Split_aloha_wipe_table": ((0, 295),),
    "Split_aloha_wipe_the_table": ((0, 30),),
    "Split_aloha_zip_up_the_document_bag": ((0, 35),),
}


# Repos whose camera named `cam_left_wrist_rgb` rides on the right arm and `cam_right_wrist_rgb` on the left: in
# every episode where the pairing is clear, each wrist camera's image motion follows the other arm's motion, while
# the head image shows each arm moving on its own side, so the arm labels are right and the camera names are swapped.
SWAPPED_WRIST_CAMERA_REPOS: frozenset[str] = frozenset(
    {
        "agilex_cobot_magic_pass_object_left_to_right_white_tablecloth",
        "agilex_cobot_magic_pass_object_right_to_left_khaki_tablecloth",
        "agilex_cobot_magic_pass_object_right_to_left_red_tablecloth",
        "agilex_cobot_magic_pass_object_right_to_left_white_tablecloth",
        "Agilex_Cobot_Magic_storage_lemon_mango",
        "Agilex_Cobot_Magic_storage_object_left",
    }
)

# Episodes, as inclusive (first, last) raw `episode_index` runs, in which a camera the model reads shows fewer than
# 15 new frames per second over the episode (whole recording sessions near 14 fps, or a camera that froze), or a
# camera holds a different number of frames than the episode has rows.
FROZEN_CAMERA_EPISODES: dict[str, tuple[tuple[int, int], ...]] = {
    "Agilex_Cobot_Magic_connect_block": ((236, 236),),
    "Agilex_Cobot_Magic_erase_board_passing_left_to_right": ((4, 10),),
    "Agilex_Cobot_Magic_erase_board_right": ((0, 0), (49, 49)),
    "Agilex_Cobot_Magic_fold_towel_blue": ((90, 184),),
    "Agilex_Cobot_Magic_fold_towel_brown": ((91, 293),),
    "Agilex_Cobot_Magic_fold_towel_purple": ((87, 158),),
    "Agilex_Cobot_Magic_heat_burger": ((260, 262), (302, 302), (324, 324)),
    "Agilex_Cobot_Magic_heat_sandwich": ((223, 223),),
    "Agilex_Cobot_Magic_make_sandwiche": ((219, 219), (332, 346)),
    "Agilex_Cobot_Magic_move_object": (
        (27, 27),
        (43, 43),
        (56, 56),
        (136, 136),
        (149, 149),
        (160, 160),
        (174, 174),
        (624, 624),
        (637, 637),
        (650, 650),
        (675, 675),
        (687, 687),
        (698, 698),
        (711, 711),
        (723, 723),
        (734, 734),
        (745, 745),
        (757, 757),
        (767, 767),
        (777, 777),
        (788, 788),
        (799, 799),
        (808, 808),
        (818, 818),
        (826, 826),
        (834, 834),
        (841, 841),
        (849, 849),
        (857, 857),
        (864, 864),
        (869, 869),
        (876, 876),
        (883, 883),
        (889, 889),
        (896, 896),
        (901, 901),
        (905, 905),
        (911, 911),
        (917, 917),
        (921, 921),
        (927, 927),
        (933, 933),
        (937, 937),
        (942, 942),
    ),
    "Agilex_Cobot_Magic_place_towel_flat": (
        (102, 105),
        (108, 109),
        (111, 122),
        (124, 128),
        (130, 187),
        (281, 375),
        (537, 538),
        (547, 549),
        (552, 552),
        (554, 554),
        (556, 557),
        (560, 561),
        (565, 566),
        (727, 731),
        (734, 734),
        (736, 741),
        (744, 745),
        (749, 749),
        (752, 753),
        (757, 758),
        (761, 762),
        (764, 765),
        (767, 768),
        (770, 772),
        (871, 941),
        (943, 944),
        (946, 961),
    ),
    "Agilex_Cobot_Magic_stack_block": ((196, 196),),
}

# Repos left out whole: in four, which wrist camera rides on which arm changes between episodes or cannot be told
# (only one arm moves, and the idle arm's camera sees it too); in three, the wrist cameras explain the arm in too
# few episodes to measure the video delay, and the head image disagrees with them.
UNUSABLE_REPOS: frozenset[str] = frozenset(
    {
        "Agilex_Cobot_Magic_close_drawer_top",
        "agilex_cobot_magic_pass_object_left_to_right_khaki_tablecloth",
        "Agilex_Cobot_Magic_storage_object_closest",
        "Agilex_Cobot_Magic_storage_orange_basket_right",
        "Agilex_Cobot_Magic_storage_peach_left",
        "Agilex_Cobot_Magic_storage_peach_right",
        "Agilex_Cobot_Magic_storage_towel",
    }
)


def robot_type_from_repo_id(name: str) -> str:
    """The robot type a dataset name declares: its first two underscore-or-dash separated tokens, except that
    `Agilex_Cobot_Magic_*` (in any letter case), RoboCOIN's other naming of its AgileX Cobot Magic repos, is
    `Agilex_Cobot_Magic`."""
    if name.lower().startswith("agilex_cobot_magic_"):
        return "Agilex_Cobot_Magic"
    parts = re.split(r"[_-]", name)
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return parts[0] if parts else name


def _read_dataset_metadata(dataset_dir: str) -> dict[str, Any]:
    """Read `meta/info.json` from a dataset directory.

    ``etils.epath`` reads a ``gs://`` root straight from GCS and a local path from disk.

    A repo directory without it is a broken mirror (a dangling symlink, a partial download), not a
    repo to leave out: skipping it would silently shrink the training set.
    """
    info_path = epath.Path(os.path.expanduser(dataset_dir)) / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"RoboCOIN repo has no readable meta/info.json: {dataset_dir}")
    return json.loads(info_path.read_text())


# =============================================================================
# Per-spec precompute cache
# =============================================================================
# `_per_dataset_precompute` derives three per-frame arrays
# (subtask_annotation, first_null_index, steps_to_subtask_end) plus the
# subtask-text mapping by reading the `subtask_annotation` parquet column and
# walking every episode. For multi-dataset RoboCOIN mixes (~131 datasets) this
# scan dominates trainer init. We cache the outputs in a single npz under
# `$OPTIMIST_PRECOMPUTE_CACHE_DIR`, keyed by hashes of the dataset directory and
# selected episode indices. The episode component is required because excluded
# episodes' subtask annotations remain filled with the null index. Bump the
# `_v<N>` suffix when the precompute algorithm changes.

_CACHE_VERSION = "v2"
# Frame key carrying the sampled subtask index from `_assemble_frame` to `_prompts_at_frames`.
_SAMPLED_SUBTASK_INDEX_KEY = "_sampled_subtask_index"


def _owned_episode_positions(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec,
    num_episodes: int,
) -> tuple[int, ...]:
    """Return the positional episodes assigned to this dataset spec."""
    if spec.keep_episode_indices is None:
        return tuple(range(num_episodes))

    positions = spec.keep_episode_indices
    invalid_positions = sorted(
        {
            position
            for position in positions
            if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < num_episodes
        },
        key=repr,
    )
    if invalid_positions:
        raise ValueError(
            f"RoboCOIN spec {spec.repo_id!r} owns episode positions outside [0, {num_episodes}): "
            f"{invalid_positions[:10]}"
        )
    if len(positions) != len(set(positions)):
        raise ValueError(f"RoboCOIN spec {spec.repo_id!r} repeats owned episode positions: {positions}.")
    return tuple(sorted(positions))


def _precompute_cache_root() -> str:
    cache_root = os.environ.get("OPTIMIST_PRECOMPUTE_CACHE_DIR")
    if cache_root is None:
        raise RuntimeError(
            "RoboCOIN loading requires OPTIMIST_PRECOMPUTE_CACHE_DIR to point at a prepared cache. "
            "Build it separately with scripts/precompute_robocoin_loader_cache.py."
        )
    return os.path.expanduser(cache_root)


def _precompute_cache_path(spec: lerobot_rl_dataset.LeRobotDatasetSpec, owned_episodes: Sequence[int]) -> str | None:
    if spec.root is None:
        return None
    dataset_root_key = hashlib.sha1(os.path.expanduser(spec.root).encode("utf-8")).hexdigest()[:16]
    owned_key = hashlib.sha1(",".join(str(episode) for episode in owned_episodes).encode("utf-8")).hexdigest()[:16]
    return os.path.join(_precompute_cache_root(), f"{dataset_root_key}_{owned_key}_{_CACHE_VERSION}.npz")


def _try_load_precompute_cache(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec,
    owned_episodes: Sequence[int],
    expected_num_frames: int,
) -> (
    tuple[
        at.Int[np.ndarray, "frames 5"],
        at.Int[np.ndarray, " frames"],
        at.Int[np.ndarray, "frames 5"],
        dict[int, str],
    ]
    | None
):
    """Load cached subtask arrays, or return `None` when the cache cannot be reused."""
    path = _precompute_cache_path(spec, owned_episodes)
    if path is None or not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            subtask_annotation = data["subtask_annotation"]
            first_null = data["first_null_index"]
            steps_to_subtask_end = data["steps_to_subtask_end"]
            subtask_text = data["subtask_text"].item()
    except (zipfile.BadZipFile, EOFError, OSError, KeyError) as exc:
        logging.warning("RoboCOIN precompute cache at %s is unreadable (%s); treating as miss.", path, exc)
        return None
    if subtask_annotation.shape[0] != expected_num_frames:
        return None
    return subtask_annotation, first_null, steps_to_subtask_end, subtask_text


def _save_precompute_cache(
    spec: lerobot_rl_dataset.LeRobotDatasetSpec,
    owned_episodes: Sequence[int],
    *,
    subtask_annotation: at.Int[np.ndarray, "frames 5"],
    first_null: at.Int[np.ndarray, " frames"],
    steps_to_subtask_end: at.Int[np.ndarray, "frames 5"],
    subtask_text: dict[int, str],
) -> None:
    path = _precompute_cache_path(spec, owned_episodes)
    if path is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # The cache root is shared across hosts, so publish atomically: a reader must see either no
    # file or a complete one, never the partial `.npz` a concurrent or crashed writer would leave.
    # `np.savez` appends the `.npz` suffix itself, so name the scratch file accordingly.
    scratch_path = f"{path}.{uuid.uuid4().hex}.partial"
    try:
        np.savez(
            scratch_path,
            subtask_annotation=subtask_annotation,
            first_null_index=first_null,
            steps_to_subtask_end=steps_to_subtask_end,
            subtask_text=np.array(subtask_text, dtype=object),
        )
        os.replace(f"{scratch_path}.npz", path)
    finally:
        pathlib.Path(f"{scratch_path}.npz").unlink(missing_ok=True)


def _build_per_dataset_arrays(
    info: dict[str, Any],
    name: str,
) -> dict[str, Any] | None:
    """Reorder indices and camera layout of a repo, with the wrist cameras of `SWAPPED_WRIST_CAMERA_REPOS` swapped back
    onto their arms.

    Returns None if the repo's robot type is not allowed, it lacks `observation.state` or the state, action or
    gripper-scale names, or its cameras cannot be resolved. Raises ValueError if a name list lacks an entry of
    `REQUIRED_DIM_NAMES` or `GRIPPER_OPEN_SCALE_DIM_NAMES`.
    """
    robot_type = robot_type_from_repo_id(name)
    if robot_type not in ALLOWED_ROBOT_TYPES:
        return None

    features = info.get("features", {})
    state_feature = features.get("observation.state")
    if not isinstance(state_feature, dict):
        return None
    state_dim = (state_feature.get("shape") or [None])[0]

    def _names_or_none(key: str) -> list[str] | None:
        v = features.get(key)
        return v.get("names") if isinstance(v, dict) else None

    state_names = _names_or_none("observation.state")
    action_names = _names_or_none("action")
    gripper_scale_state_names = _names_or_none("gripper_open_scale_state")
    gripper_scale_action_names = _names_or_none("gripper_open_scale_action")
    if (
        state_names is None
        or action_names is None
        or gripper_scale_state_names is None
        or gripper_scale_action_names is None
    ):
        return None

    state_indices = np.array([state_names.index(n) for n in REQUIRED_DIM_NAMES], dtype=np.int64)
    action_indices = np.array([action_names.index(n) for n in REQUIRED_DIM_NAMES], dtype=np.int64)
    gripper_scale_state_indices = np.array(
        [gripper_scale_state_names.index(n) for n in GRIPPER_OPEN_SCALE_DIM_NAMES], dtype=np.int64
    )
    gripper_scale_action_indices = np.array(
        [gripper_scale_action_names.index(n) for n in GRIPPER_OPEN_SCALE_DIM_NAMES], dtype=np.int64
    )

    layout = camera_layout.resolve_camera_layout_from_features(features)
    if layout is None:
        return None
    if name in SWAPPED_WRIST_CAMERA_REPOS:
        top, left_wrist, right_wrist = layout
        layout = (top, right_wrist, left_wrist)

    return {
        "robot_type": robot_type,
        "state_dim": state_dim,
        "fps": info.get("fps"),
        "camera_layout": layout,
        "state_indices": state_indices,
        "action_indices": action_indices,
        "gripper_scale_state_indices": gripper_scale_state_indices,
        "gripper_scale_action_indices": gripper_scale_action_indices,
    }


# Flags of the scan table of RoboCOIN's joint readings (one row per episode: `repo`, `episode_index` and the columns
# below) by which episodes are left out of the dataset, each as the (column, value) an episode holds to carry it.
JOINT_EXCLUSION_FLAGS: dict[str, tuple[str, bool | str]] = {
    # A state or action frame has a non-finite arm joint or one beyond `ARM_JOINT_LIMIT_MARGIN_RAD` past the limits.
    "corrupt": ("has_corrupt_joint_frames", True),
    # An in-limit joint reads 0 or a clamp for one or two frames.
    "dropout_spike": ("joint_filter_flag", "DROPOUT_SPIKE_1_2_FRAMES_IN_LIMIT"),
    # An in-limit joint jumps more than 0.3 rad between consecutive rows.
    "step_jump": ("joint_filter_flag", "STEP_JUMP_GT_0P3_RAD_IN_LIMIT"),
}


@dataclasses.dataclass(frozen=True)
class JointScan:
    """What a scan of one repo's joint readings covered, by the episodes' `episode_index`, and which it flagged."""

    scanned_episodes: frozenset[int]
    flagged_episodes: frozenset[int]


def read_joint_scans(table_path: str, flags: Sequence[str]) -> dict[str, JointScan]:
    """Read the joint-reading scan table at `table_path` (local or `gs://`) into one `JointScan` per repo.

    An episode is flagged when it carries any of `flags` (keys of `JOINT_EXCLUSION_FLAGS`).
    """
    if not flags:
        raise ValueError("Excluding episodes by their joint readings needs at least one flag.")
    unknown_flags = sorted(set(flags) - JOINT_EXCLUSION_FLAGS.keys())
    if unknown_flags:
        raise ValueError(
            f"Unknown joint exclusion flags {unknown_flags}; known flags: {sorted(JOINT_EXCLUSION_FLAGS)}."
        )
    flag_columns = sorted({JOINT_EXCLUSION_FLAGS[flag][0] for flag in flags})
    table = pd.read_parquet(
        io.BytesIO(epath.Path(os.path.expanduser(table_path)).read_bytes()),
        columns=["repo", "episode_index", *flag_columns],
    )
    if table.duplicated(["repo", "episode_index"]).any():
        raise ValueError(f"The joint-reading table {table_path} has several rows for one episode.")
    for column in flag_columns:
        if table[column].isna().any():
            raise ValueError(f"The joint-reading table {table_path} has missing values in column {column!r}.")
    flagged = np.zeros(len(table), dtype=bool)
    for flag in flags:
        column, value = JOINT_EXCLUSION_FLAGS[flag]
        flagged |= (table[column] == value).to_numpy()
    table = table.assign(flagged=flagged)
    return {
        str(repo): JointScan(
            scanned_episodes=frozenset(int(episode) for episode in rows["episode_index"]),
            flagged_episodes=frozenset(int(episode) for episode in rows.loc[rows["flagged"], "episode_index"]),
        )
        for repo, rows in table.groupby("repo")
    }


@dataclasses.dataclass(frozen=True)
class RightBasePlacement:
    """Where the right arm base sits for one SDK cohort of one robot type, read per episode from the audit's table.

    The AgileX model mounts the two arm bases `MOUNT_LATERAL_SPACING_M` apart. The audit found the right arm of
    Cobot_Magic's SDK cohort A better placed 0.64 m from the left one, by a translation along y alone (not a rotation
    or a shift along x or z), and left the other cohorts where the model has them. Every episode outside the cohort
    keeps the model's mount.

    Attributes:
        table_path: Parquet (local or `gs://`) with the columns `repo`, `episode_index` (the dataset's own episode
            index), `family` and `sdk_cohort`, one row per episode of every repo of `robot_type`.
        robot_type: The robot type (`robot_type_from_repo_id`) whose repos the table must cover in full.
        sdk_cohort: The cohort whose episodes are moved.
        right_base_spacing_m: The lateral distance from the left base to the right base of the cohort's episodes.
    """

    table_path: str
    robot_type: str = "Cobot_Magic"
    sdk_cohort: str = "A"
    right_base_spacing_m: float = 0.64

    def __post_init__(self) -> None:
        if self.right_base_spacing_m <= 0:
            raise ValueError(f"right_base_spacing_m must be positive, got {self.right_base_spacing_m}.")

    def right_base_offset_y(self) -> float:
        """How far the cohort's right base (and so its right grasp point) moves along y from the model's mount."""
        return -(self.right_base_spacing_m - _agilex_aloha_kinematics.MOUNT_LATERAL_SPACING_M)


def read_right_base_offsets(
    placement: RightBasePlacement, native_episodes_by_repo: Mapping[str, Sequence[int]]
) -> dict[str, dict[int, float]]:
    """Per repo, the right base's y offset of each episode (by its own `episode_index`) that `placement` moves.

    `native_episodes_by_repo` names every repo of the run that has the placement's robot type with all its episodes.
    The table must list each of those episodes, under that robot type, so an episode it never saw cannot sit in the
    cohort unnoticed.
    """
    table = pd.read_parquet(
        io.BytesIO(epath.Path(os.path.expanduser(placement.table_path)).read_bytes()),
        columns=["repo", "episode_index", "family", "sdk_cohort"],
    )
    if table.duplicated(["repo", "episode_index"]).any():
        raise ValueError(f"The placement table {placement.table_path} has several rows for one episode.")
    if table["sdk_cohort"].isna().any() or table["family"].isna().any():
        raise ValueError(f"The placement table {placement.table_path} has missing family or sdk_cohort values.")
    rows_by_repo = {str(repo): rows for repo, rows in table.groupby("repo")}
    offset = placement.right_base_offset_y()
    offsets_by_repo: dict[str, dict[int, float]] = {}
    for repo, native_episodes in native_episodes_by_repo.items():
        rows = rows_by_repo.get(repo)
        if rows is None:
            raise ValueError(
                f"The placement table has no rows for {placement.robot_type} repo {repo!r}; it must cover every repo "
                "of the run."
            )
        if (rows["family"] != placement.robot_type).any():
            raise ValueError(
                f"The placement table lists repo {repo!r} under {sorted(rows['family'].unique())}, "
                f"not {placement.robot_type!r}."
            )
        native_set = set(native_episodes)
        if unlisted := sorted(native_set - set(rows["episode_index"].tolist())):
            raise ValueError(
                f"The placement table has no rows for {len(unlisted)} episodes of {placement.robot_type} repo "
                f"{repo!r}, from episode_index {unlisted[:10]}."
            )
        in_cohort = rows.loc[rows["sdk_cohort"] == placement.sdk_cohort, "episode_index"]
        offsets_by_repo[repo] = {int(episode): offset for episode in in_cohort if int(episode) in native_set}
    return offsets_by_repo


def _joint_excluded_positions(
    repo_id: str, native_episode_indices: Sequence[int], joint_scans: Mapping[str, JointScan]
) -> frozenset[int]:
    """Positions (ranks in the sorted `native_episode_indices`) of the episodes the scan flags in `repo_id`.

    Raises unless the scan covers the repo and each of its episodes, and every flagged episode is in the repo: an
    episode the scan never saw could still hold corrupt readings.
    """
    scan = joint_scans.get(repo_id)
    if scan is None:
        raise ValueError(
            f"The joint-reading table has no rows for RoboCOIN repo {repo_id!r}; it must cover every repo of the mix."
        )
    unscanned_episodes = sorted(set(native_episode_indices) - scan.scanned_episodes)
    if unscanned_episodes:
        raise ValueError(
            f"The joint-reading table has no rows for {len(unscanned_episodes)} episodes of RoboCOIN repo "
            f"{repo_id!r}, from episode_index {unscanned_episodes[:10]}."
        )
    absent_episodes = sorted(scan.flagged_episodes - set(native_episode_indices))
    if absent_episodes:
        raise ValueError(
            f"The joint-reading table flags episodes of RoboCOIN repo {repo_id!r} that the dataset lacks: "
            f"episode_index {absent_episodes[:10]}."
        )
    return lerobot_rl_dataset.excluded_episode_positions(native_episode_indices, scan.flagged_episodes)


def discover_robocoin_specs(
    root: str,
    *,
    split: Literal["train", "val", "all"] = "all",
    weight: float = 1.0,
    only_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
    composite_video_root: str | None = None,
    val_only_repos: frozenset[str] | None = None,
    include_agilex_cobot_magic: bool = False,
    joint_exclusions: Mapping[str, JointScan] | None = None,
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Walk `{root}/<name>/meta/info.json` and build filtered/canonicalized specs.

    Args:
        root: Directory containing each dataset as `{root}/{name}`.
        split: `"train"` / `"val"` carve out per-repo 95/5 with the held-out
            repo set forced to val; `"all"` keeps every episode.
        weight: Mixture weight forwarded to every spec.
        only_names: Optional whitelist (intersection with the filtered set).
        exclude_names: Optional blacklist; repos whose name is in this set are
            dropped. Used to validate on the seen repos' held-out episodes by
            excluding the fully-held-out (`val_only_repos`) repos.
        composite_video_root: Optional root of precomposed mp4s (produced by
            `scripts/encode_composite_videos.py`). When set, each spec's
            `composite_videos_dir` is resolved to `<root>/<repo_id>/videos` so the
            loader reads one composite mp4 per sample instead of three per-camera
            mp4s composed at load time by `lerobot_composite_video.compose_image_view`.
        val_only_repos: Override for the held-out repo set; `None` uses the
            module default `VAL_ONLY_REPOS`.
        include_agilex_cobot_magic: Also keep the `Agilex_Cobot_Magic` robot type (repos named
            `Agilex_Cobot_Magic_*`), which is left out by default.
        joint_exclusions: Per repo, the scan of its joint readings (`read_joint_scans`). Each repo's flagged
            episodes are left out of every split, after the split is drawn so the others keep their side of it.
            Raises unless the scan covers every repo and episode that discovery keeps.

    Episode counts come from `meta/episodes.jsonl`, falling back to `meta/info.json:total_episodes`.
    Repos of robot types outside `ALLOWED_ROBOT_TYPES`, `UNUSABLE_REPOS`, and `Agilex_Cobot_Magic` repos unless
    `include_agilex_cobot_magic` is set are skipped without reading their metadata; `FROZEN_CAMERA_EPISODES` are left
    out of every split. Non-directory entries and repos `_build_per_dataset_arrays` rejects are skipped; a dangling
    symlink in place of a repo raises FileNotFoundError.
    """
    root_path = epath.Path(os.path.expanduser(root))
    if not root_path.is_dir():
        raise FileNotFoundError(f"RoboCOIN root does not exist: {root}")

    held_out = VAL_ONLY_REPOS if val_only_repos is None else val_only_repos
    name_filter = set(only_names) if only_names is not None else None
    name_blocklist = frozenset(exclude_names or ())
    robot_types = (
        ALLOWED_ROBOT_TYPES
        if include_agilex_cobot_magic
        else tuple(robot_type for robot_type in ALLOWED_ROBOT_TYPES if robot_type != "Agilex_Cobot_Magic")
    )

    def repo_spec(child: epath.Path) -> lerobot_rl_dataset.LeRobotDatasetSpec | None:
        name = child.name
        if not child.is_dir():
            # A mirror assembled from symlinks loses repos when their targets are deleted; leaving
            # such a repo out would silently shrink the training set.
            if os.path.islink(os.fspath(child)) and not os.path.exists(os.fspath(child)):
                raise FileNotFoundError(f"RoboCOIN repo is a dangling symlink: {child}")
            return None
        repo_dir = os.path.join(root, name)
        info = _read_dataset_metadata(repo_dir)

        if _build_per_dataset_arrays(info, name) is None:
            return None

        frozen_runs = FROZEN_CAMERA_EPISODES.get(name, ())
        joint_scan_excluded_positions: frozenset[int] = frozenset()
        if joint_exclusions is not None:
            episode_indices = lerobot_rl_dataset.read_sorted_episode_indices(repo_dir)
            joint_scan_excluded_positions = _joint_excluded_positions(name, episode_indices, joint_exclusions)
        if split == "all" and not frozen_runs and not joint_scan_excluded_positions:
            keep_indices: tuple[int, ...] | None = None
        else:
            num_episodes = lerobot_rl_dataset.read_num_episodes(repo_dir)
            if num_episodes is None:
                raise FileNotFoundError(f"discover_robocoin_specs: {name} has no meta/episodes.jsonl or info.json.")
            indices = lerobot_rl_dataset.split_episode_indices(num_episodes, split, force_val_only=name in held_out)
            indices = [
                episode for episode in indices if not any(first <= episode <= last for first, last in frozen_runs)
            ]
            indices = [episode for episode in indices if episode not in joint_scan_excluded_positions]
            if not indices:
                return None
            keep_indices = tuple(indices)

        return lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"robocoin/{name}",
            repo_id=name,
            weight=weight,
            root=repo_dir,
            keep_episode_indices=keep_indices,
            # RoboCOIN composites follow the `<root>/<repo_id>/videos` layout; resolve the
            # per-repo dir here so the spec carries the verbatim path.
            composite_videos_dir=(
                os.path.join(composite_video_root, name, "videos") if composite_video_root is not None else None
            ),
        )

    candidates = [
        child
        for child in sorted(root_path.iterdir(), key=lambda child: child.name)
        if (name_filter is None or child.name in name_filter)
        and child.name not in name_blocklist
        and child.name not in UNUSABLE_REPOS
        and robot_type_from_repo_id(child.name) in robot_types
    ]
    return lerobot_rl_dataset.normalize_spec_weights(lerobot_rl_dataset.discover_concurrently(repo_spec, candidates))


class RoboCOINLeRobotDataset(lerobot_rl_dataset.BaseLeRobotRlDataset):
    _shared_pickle_numeric_array_attrs: ClassVar[tuple[str, ...]] = (
        "_mc_returns",
        "_subtask_annotation_by_ds",
        "_steps_to_subtask_end_by_ds",
        "_first_null_index_by_ds",
    )
    _state_window_delta_keys: ClassVar[tuple[str, ...]] = ("observation.state", "gripper_open_scale_state")

    def __init__(
        self,
        datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec],
        *,
        action_chunk_size: int = 25,
        video_conditioning_action_horizon: int | None = None,
        rl_mode: bool = True,
        discount: float = 0.99,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        use_eef: bool = False,
        include_images: bool = True,
        filter_30fps_only: bool = True,
        val_only_repos: frozenset[str] | None = None,
        image_views: Sequence[image_view_config.ImageViewConfig] = (),
        max_num_demos: int | None = None,
        unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None,
        target_image_size: tuple[int, int] | None = None,
        camera_crop: image_view_config.CameraCropConfig | None = None,
        start_stride: int = 1,
        skip_subtask_instructions: tuple[str, ...] = (),
        keep_subtask_instructions: tuple[str, ...] = (),
        max_episode_length_seconds: float | None = None,
        static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None,
        achieved_actions: bool = False,
        commanded_action_groups: tuple[str, ...] = (),
        action_history_steps: int = 0,
        action_fps: float | None = None,
        compute_mc_returns: bool = True,
        verify_composite_paths: bool = True,
        preselected_start_frames_by_dataset: dict[int, tuple[int, ...]] | None = None,
        build_missing_precompute_cache: bool = False,
        shared_array_directory: str | None = None,
        shared_array_minimum_free_bytes: int = 0,
        latent_prompt_frame_offsets: Sequence[Sequence[float]] | None = None,
        state_history_lag_seconds: Sequence[float] = (),
        state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = "exact",
        state_history_row_order: lerobot_rl_dataset.StateHistoryRowOrder = "most_recent_first",
        right_base_placement: RightBasePlacement | None = None,
    ):
        self._use_eef = use_eef
        self._filter_30fps_only = filter_30fps_only
        self._val_only_repos = VAL_ONLY_REPOS if val_only_repos is None else val_only_repos
        self._build_missing_precompute_cache = build_missing_precompute_cache
        # Populated by `_per_dataset_precompute`, keyed by ds_idx in caller order.
        self._subtask_annotation_by_ds: list[at.Int[np.ndarray, "frames 5"]] = []
        self._steps_to_subtask_end_by_ds: list[at.Int[np.ndarray, "frames 5"]] = []
        self._first_null_index_by_ds: list[at.Int[np.ndarray, " frames"]] = []
        self._subtask_index_to_text_by_ds: list[dict[int, str]] = []
        # Per-ds set of subtask indices the instruction filters exclude (memoized from the text
        # mapping via `_drops_instruction`). Drives both the index filter and slot sampling.
        self._excluded_subtask_indices_by_ds: dict[int, frozenset[int]] = {}

        # Per-dataset reorder indices + camera layout. Built before
        # super().__init__ so `_resolve_camera_layout` can serve the right
        # native cam triple while the base class constructs delta_timestamps.
        # Every spec must pass the discovery filter — callers should use
        # `discover_robocoin_specs` to construct the dataset list.
        self._reorder_by_spec_name: dict[str, dict[str, np.ndarray]] = {}
        self._camera_layout_by_spec_name: dict[str, tuple[str, str, str]] = {}
        self._robot_type_by_spec_name: dict[str, str] = {}
        for spec in datasets:
            if spec.root is None:
                raise ValueError(
                    f"RoboCOINLeRobotDataset: spec '{spec.name}' has no `root`; "
                    "RoboCOIN specs must point at a local dataset directory."
                )
            info = _read_dataset_metadata(spec.root)
            arrays = _build_per_dataset_arrays(info, spec.repo_id)
            if arrays is None:
                raise ValueError(
                    f"RoboCOINLeRobotDataset: spec '{spec.name}' (repo_id={spec.repo_id}) "
                    "didn't pass the discovery filter (robot type, state_dim, canonical "
                    "dim names, or camera layout). Filter the dataset list via "
                    "`discover_robocoin_specs` before constructing this class."
                )
            self._reorder_by_spec_name[spec.name] = {
                "state": arrays["state_indices"],
                "action": arrays["action_indices"],
                "gripper_scale_state": arrays["gripper_scale_state_indices"],
                "gripper_scale_action": arrays["gripper_scale_action_indices"],
            }
            self._camera_layout_by_spec_name[spec.name] = arrays["camera_layout"]
            self._robot_type_by_spec_name[spec.name] = arrays["robot_type"]
        # Per spec, the right base's y offset by native `episode_index` of the episodes a placement moves.
        self._right_base_offset_y_by_spec_name: dict[str, dict[int, float]] = {}
        if right_base_placement is not None:
            self._right_base_offset_y_by_spec_name = self._read_right_base_offsets(
                right_base_placement, datasets, use_eef=use_eef
            )

        logging.info(
            f"RoboCOINLeRobotDataset: rl_mode={rl_mode}, discount={discount}, "
            f"reward_scale={reward_scale}, reward_bias={reward_bias}, use_eef={use_eef}, "
            f"filter_30fps_only={filter_30fps_only}, num_datasets={len(datasets)}"
        )
        super().__init__(
            datasets=datasets,
            action_chunk_size=action_chunk_size,
            video_conditioning_action_horizon=video_conditioning_action_horizon,
            rl_mode=rl_mode,
            discount=discount,
            reward_scale=reward_scale,
            reward_bias=reward_bias,
            include_images=include_images,
            image_views=image_views,
            max_num_demos=max_num_demos,
            unified_action_space_mapping=unified_action_space_mapping,
            unified_state_mapping=unified_state_mapping,
            target_image_size=target_image_size,
            camera_crop=camera_crop,
            start_stride=start_stride,
            skip_subtask_instructions=skip_subtask_instructions,
            keep_subtask_instructions=keep_subtask_instructions,
            max_episode_length_seconds=max_episode_length_seconds,
            static_clip_filter=static_clip_filter,
            achieved_actions=achieved_actions,
            commanded_action_groups=commanded_action_groups,
            action_history_steps=action_history_steps,
            action_fps=action_fps,
            compute_mc_returns=compute_mc_returns,
            verify_composite_paths=verify_composite_paths,
            preselected_start_frames_by_dataset=preselected_start_frames_by_dataset,
            shared_array_directory=shared_array_directory,
            shared_array_minimum_free_bytes=shared_array_minimum_free_bytes,
            latent_prompt_frame_offsets=latent_prompt_frame_offsets,
            state_history_lag_seconds=state_history_lag_seconds,
            state_history_lag_rounding=state_history_lag_rounding,
            state_history_row_order=state_history_row_order,
        )

    def _read_right_base_offsets(
        self,
        placement: RightBasePlacement,
        datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec],
        *,
        use_eef: bool,
    ) -> dict[str, dict[int, float]]:
        """The placement's offsets by spec name, with the table required to cover every episode of every spec of the
        placement's robot type, kept in the run or not."""
        if not use_eef:
            raise ValueError("A right-base placement moves the grasp-point poses, which only use_eef=True computes.")
        covered_specs = [spec for spec in datasets if self._robot_type_by_spec_name[spec.name] == placement.robot_type]
        if not covered_specs:
            raise ValueError(f"A right-base placement for {placement.robot_type} finds no repo of that type to place.")
        native_episodes_by_repo = {
            spec.repo_id: lerobot_rl_dataset.read_sorted_episode_indices(str(spec.root)) for spec in covered_specs
        }
        offsets_by_repo = read_right_base_offsets(placement, native_episodes_by_repo)
        logging.info(
            "RoboCOIN right-base placement: %d of %d %s episodes moved to %.3f m",
            sum(len(offsets) for offsets in offsets_by_repo.values()),
            sum(len(episodes) for episodes in native_episodes_by_repo.values()),
            placement.robot_type,
            placement.right_base_spacing_m,
        )
        return {spec.name: offsets_by_repo[spec.repo_id] for spec in covered_specs}

    def _right_base_offset_y(self, columns: dict[str, Any], ds_idx: int) -> float | at.Float[np.ndarray, "*b"]:
        """The y offset of the right base for the episode(s) `columns` were read from: 0 without a placement or
        outside its cohort. A read that does not say its episode raises when a placement applies, since the offset
        belongs to the episode."""
        offsets = self._right_base_offset_y_by_spec_name.get(self._datasets[ds_idx].name)
        if not offsets:
            return 0.0
        if "episode_index" not in columns:
            raise ValueError(
                f"RoboCOIN repo {self._datasets[ds_idx].repo_id!r}: a read without `episode_index` cannot be placed."
            )
        episode_indices = np.asarray(columns["episode_index"])
        unique_episodes, inverse = np.unique(episode_indices, return_inverse=True)
        per_unique_episode = np.array([offsets.get(int(episode), 0.0) for episode in unique_episodes])
        return per_unique_episode[inverse.reshape(episode_indices.shape)]

    def _is_val_only_repo(self, repo_id: str) -> bool:
        return repo_id in self._val_only_repos

    def _video_delay_seconds(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> Callable[[int], float]:
        if spec.repo_id not in VIDEO_DELAY_MS:
            raise ValueError(f"RoboCOIN repo {spec.repo_id!r} has no measured video delay in VIDEO_DELAY_MS.")
        steps = VIDEO_DELAY_MS[spec.repo_id]
        first_episodes = [first_episode for first_episode, _ in steps]
        assert first_episodes[0] == 0
        assert first_episodes == sorted(first_episodes)

        def delay_seconds(episode_index: int) -> float:
            _, delay_ms = steps[bisect.bisect_right(first_episodes, episode_index) - 1]
            return delay_ms / 1000

        return delay_seconds

    def _commanded_gripper_columns(self) -> tuple[str, ...]:
        # With `use_eef` the gripper command comes from `gripper_open_scale_action`; `action` moves with it so that the
        # per-frame transform combines windows of the same frames.
        return ("action", "gripper_open_scale_action") if self._use_eef else ("action",)

    def _extra_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        """Request the raw columns `_apply_per_frame_transform` reads every frame.

        The base class only requests `observation.state` in `rl_mode` and for achieved
        actions, but `_apply_per_frame_transform` reads it unconditionally; request it here
        so non-RL frame assembly works too. When `use_eef=True`, also mirror the state/action windows
        on the gripper-scale columns so the two can be combined without a shape mismatch.
        """
        state_offsets = self._state_window_offsets(fps)
        if not state_offsets:
            state_offsets = [0.0]
        dt: dict[str, list[float]] = {"observation.state": state_offsets}
        if self._use_eef:
            action_offsets = self._action_window_offsets(fps)
            dt["gripper_open_scale_state"] = state_offsets
            dt["gripper_open_scale_action"] = action_offsets
        return dt

    # ------------------------------------------------------------------
    # EEF state/action construction
    # ------------------------------------------------------------------

    @staticmethod
    def _grasp_point_poses_from_joints(
        joint_block: at.Float[np.ndarray, "*b 14"],
        robot_type: str,
        *,
        source: str,
        right_base_offset_y: float | at.Float[np.ndarray, "*b"] = 0.0,
    ) -> at.Float[np.ndarray, "*b 16"]:
        """Grasp-point poses from the arm joints through the AgileX model, in `ROBOCOIN_EEF_QUAT_*_SPEC` layout.

        `joint_block` is in `REQUIRED_DIM_NAMES` order with each gripper slot already holding RoboCOIN's
        `gripper_open_scale` value, which is rescaled to [0, 1] (1 = fully open) by the robot type's empirical
        range and clipped. Orientations are xyzw quaternions whose rotation matrix columns are the gripper's
        approach, jaw and up axes (see `agilex_aloha_kinematics`). Raises if an arm joint is non-finite or far
        outside the arm's range (`require_arm_joints_within_limits`); `source` says where the block was read.

        `right_base_offset_y` moves the right arm's base along y from the model's mount, a translation of the whole
        right arm that leaves its orientations as they are: it is added to the right grasp point's y.
        """
        require_arm_joints_within_limits(joint_block, source=source)
        closed, opened = GRIPPER_OPEN_SCALE_RANGES[robot_type]
        grippers = np.clip((joint_block[..., (6, 13)] - closed) / (opened - closed), 0.0, 1.0)
        left_pos, left_quat = _agilex_aloha_kinematics.gripper_pose(joint_block[..., 0:6], "left")
        right_pos, right_quat = _agilex_aloha_kinematics.gripper_pose(joint_block[..., 7:13], "right")
        right_pos = right_pos.copy()
        right_pos[..., 1] += right_base_offset_y
        return np.concatenate(
            [left_pos, left_quat, grippers[..., 0:1], right_pos, right_quat, grippers[..., 1:2]], axis=-1
        ).astype(np.float32)

    def _apply_per_frame_transform(self, columns: dict[str, Any], ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-frame column-space transform: reorder, then grasp-point poses from the joints when `use_eef`.

        Leaves the leading time/episode axis untouched, so it works for both
        per-frame windows (`[T, dim]`, from `_extract_state_and_actions`) and
        whole-episode reads (`[M, dim]`, from `_convert_episode`).
        """
        reorder = self._reorder_by_spec_name[self._datasets[ds_idx].name]
        state = np.asarray(columns["observation.state"], dtype=np.float32)[..., reorder["state"]]
        action = np.asarray(columns["action"], dtype=np.float32)[..., reorder["action"]]
        if not self._use_eef:
            return state, action
        state = state.copy()
        action = action.copy()
        state[..., (6, 13)] = np.asarray(columns["gripper_open_scale_state"], dtype=np.float32)[
            ..., reorder["gripper_scale_state"]
        ]
        action[..., (6, 13)] = np.asarray(columns["gripper_open_scale_action"], dtype=np.float32)[
            ..., reorder["gripper_scale_action"]
        ]
        robot_type = self._robot_type_by_spec_name[self._datasets[ds_idx].name]
        read_location = self._joint_read_location(columns, ds_idx)
        right_base_offset_y = self._right_base_offset_y(columns, ds_idx)
        return (
            self._grasp_point_poses_from_joints(
                state, robot_type, source=f"{read_location}, state", right_base_offset_y=right_base_offset_y
            ),
            self._grasp_point_poses_from_joints(
                action, robot_type, source=f"{read_location}, action", right_base_offset_y=right_base_offset_y
            ),
        )

    def _joint_read_location(self, columns: dict[str, Any], ds_idx: int) -> str:
        """Where `columns` were read, for errors on their joint readings: the repo, episode and frame.

        A per-frame read carries the LeRobot item's scalar episode and frame. A whole-episode read (norm statistics,
        the static-clip precompute) carries one episode's values per row, so the error's row is the frame.
        """
        location = f"RoboCOIN repo {self._datasets[ds_idx].repo_id!r}"
        if "episode_index" not in columns or "frame_index" not in columns:
            return location
        episodes = np.unique(np.asarray(columns["episode_index"])).tolist()
        episode = episodes[0] if len(episodes) == 1 else episodes
        if np.ndim(columns["frame_index"]) == 0:
            return f"{location}, episode {episode}, frame {np.asarray(columns['frame_index']).item()}"
        return f"{location}, episode {episode} (whole-episode read, rows are frames)"

    def _extract_state_and_actions(
        self, lerobot_frame: dict[str, Any], ds_idx: int
    ) -> lerobot_rl_dataset.ExtractedTransition:
        state, action = self._apply_per_frame_transform(lerobot_frame, ds_idx)
        return self._transition_from_projected_windows(state, action, ds_idx=ds_idx)

    # Norm-stats fast path: same transform as `_extract_state_and_actions`,
    # called with a whole-episode dict instead of a per-frame `lerobot_frame`.
    def _convert_episode(self, raw_episode: dict, ds_idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self._apply_per_frame_transform(raw_episode, ds_idx)

    def _norm_stats_extra_columns(self) -> tuple[str, ...]:
        if not self._use_eef:
            return ()
        # `episode_index` places the right base under a `RightBasePlacement`; it and `frame_index` also locate corrupt
        # joint readings in errors.
        return ("gripper_open_scale_state", "gripper_open_scale_action", "episode_index", "frame_index")

    # ------------------------------------------------------------------
    # Camera-layout override: each RoboCOIN dataset stores cameras under
    # different native short-names; the discovered triple lives in
    # `_camera_layout_by_spec_name` (populated for every spec by the
    # constructor's discovery check).
    # ------------------------------------------------------------------

    def _resolve_camera_layout(
        self,
        spec: lerobot_rl_dataset.LeRobotDatasetSpec,
        view_cfg: image_view_config.ImageViewConfig,
    ) -> tuple[str, str, str]:
        del view_cfg
        return self._camera_layout_by_spec_name[spec.name]

    def _default_camera_layout(self, spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> tuple[str, str, str]:
        # No-image-views (BC) path: use the per-spec resolved camera triple
        # so heterogeneous native names across the 131-dataset mix collapse to
        # the same positional `cam_0/cam_1/cam_2` slots.
        return self._camera_layout_by_spec_name[spec.name]

    # ------------------------------------------------------------------
    # Per-dataset precompute: derive the subtask-timing arrays once per
    # LeRobotDatasetSpec at init time. RoboCOIN's MC returns are closed-form
    # per frame in `_assemble_frame` (via `_closed_form_mc_return`), so it
    # opts out of the reward→scan path and the real work happens in
    # `_per_dataset_precompute`.
    # ------------------------------------------------------------------

    def _reward_and_done_per_frame(self, handle: Any, ds_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        # Returns are computed closed-form per frame in `_assemble_frame`, not via the MC scan.
        del handle, ds_idx
        return None

    def _per_dataset_precompute(self, handle: Any, spec: lerobot_rl_dataset.LeRobotDatasetSpec, ds_idx: int) -> None:
        del ds_idx
        num_frames = len(handle.hf_dataset)

        # Preserve global frame indices by leaving excluded frames filled with the null
        # subtask index.
        ep_from = handle.episode_data_index["from"].numpy()
        ep_to = handle.episode_data_index["to"].numpy()
        owned_episodes = _owned_episode_positions(spec, len(ep_from))

        cached = _try_load_precompute_cache(spec, owned_episodes, num_frames)
        if cached is not None:
            subtask_annotation, first_null, steps_to_subtask_end, subtask_index_to_text = cached
            self._subtask_index_to_text_by_ds.append(subtask_index_to_text)
            self._subtask_annotation_by_ds.append(subtask_annotation)
            self._first_null_index_by_ds.append(first_null)
            self._steps_to_subtask_end_by_ds.append(steps_to_subtask_end)
            logging.info(f"RoboCOIN precompute for '{spec.name}': {num_frames} frames (cache hit).")
            return

        if not self._build_missing_precompute_cache:
            cache_path = _precompute_cache_path(spec, owned_episodes)
            raise FileNotFoundError(
                f"Required RoboCOIN precompute cache is missing or invalid: {cache_path}. "
                "Training never builds this cache automatically; run "
                "scripts/precompute_robocoin_loader_cache.py for the required episode coverage first."
            )

        subtask_index_to_text, null_subtask_index = self._load_subtask_text_mapping(spec)
        self._subtask_index_to_text_by_ds.append(subtask_index_to_text)

        subtask_annotation = np.full((num_frames, 5), null_subtask_index, dtype=np.int32)
        # A host can own zero episodes of a small repo (few episodes ÷ many shards), leaving
        # no local parquet — so column_names is legitimately empty, not a malformed dataset.
        # Read/validate the column only when this host has an owned parquet.
        if owned_episodes:
            if "subtask_annotation" not in handle.hf_dataset.column_names:
                raise ValueError(
                    "RoboCOIN LeRobot dataset is missing the `subtask_annotation` column; "
                    f"available columns: {handle.hf_dataset.column_names}"
                )
            for ep_idx in owned_episodes:
                ep_start, ep_end = int(ep_from[ep_idx]), int(ep_to[ep_idx])
                raw_subtask_annotation = handle.hf_dataset.read_episode_columns(ep_idx, ["subtask_annotation"])[
                    "subtask_annotation"
                ]
                ep_annotation = np.asarray(
                    [np.asarray(frame_slots, dtype=np.int32) for frame_slots in raw_subtask_annotation],
                    dtype=np.int32,
                )
                assert ep_annotation.shape == (ep_end - ep_start, 5)
                subtask_annotation[ep_start:ep_end] = ep_annotation
        self._subtask_annotation_by_ds.append(subtask_annotation)

        # first_null_index: first position where subtask_annotation == null_subtask_index, else 5.
        is_null = subtask_annotation == null_subtask_index
        # np.argmax returns 0 when there's no True, so mask with `any`.
        any_null = is_null.any(axis=1)
        first_null = np.where(any_null, np.argmax(is_null, axis=1), 5).astype(np.int32)
        self._first_null_index_by_ds.append(first_null)

        # steps_to_subtask_end: per-episode interval detection (set-difference across consecutive frames).
        steps_to_subtask_end = np.zeros((num_frames, 5), dtype=np.int32)
        for ep_start, ep_end in zip(ep_from, ep_to, strict=True):
            self._fill_steps_to_subtask_end_for_episode(
                subtask_annotation[ep_start:ep_end],
                steps_to_subtask_end[ep_start:ep_end],
                null_subtask_index,
            )
        self._steps_to_subtask_end_by_ds.append(steps_to_subtask_end)

        _save_precompute_cache(
            spec,
            owned_episodes,
            subtask_annotation=subtask_annotation,
            first_null=first_null,
            steps_to_subtask_end=steps_to_subtask_end,
            subtask_text=subtask_index_to_text,
        )

        logging.info(
            f"RoboCOIN precompute for '{spec.name}': {num_frames} frames, "
            f"{len(ep_from)} episodes, {len(subtask_index_to_text)} subtask strings (cache miss; saved)."
        )

    @staticmethod
    def _fill_steps_to_subtask_end_for_episode(
        subtask_annotation: np.ndarray, out_steps: np.ndarray, null_subtask_index: int
    ) -> None:
        """Set `out_steps[t, pos] = end_step - t` for each active (non-null) subtask interval.

        `subtask_annotation: [T, 5]` — per-frame subtask indices at each of the 5 slots.
        `out_steps: [T, 5]` — written in place; unassigned entries remain 0.
        """
        ep_len = subtask_annotation.shape[0]
        subtask_start_steps: dict[int, int] = {}
        current_subtasks: set[int] = set()

        for step_idx in range(ep_len):
            ann = subtask_annotation[step_idx]
            valid_subtasks = {int(s) for s in ann if int(s) != null_subtask_index}
            for sid in current_subtasks - valid_subtasks:
                RoboCOINLeRobotDataset._fill_interval(
                    sid, subtask_start_steps.pop(sid), step_idx - 1, subtask_annotation, out_steps
                )
            for sid in valid_subtasks - current_subtasks:
                subtask_start_steps[sid] = step_idx
            current_subtasks = valid_subtasks

        for sid in list(current_subtasks):
            RoboCOINLeRobotDataset._fill_interval(
                sid, subtask_start_steps.pop(sid), ep_len - 1, subtask_annotation, out_steps
            )

    @staticmethod
    def _fill_interval(
        subtask_id: int,
        start_step: int,
        end_step: int,
        subtask_annotation: np.ndarray,
        out_steps: np.ndarray,
    ) -> None:
        # Write to every matching slot (no `break`) so duplicates within a
        # frame's 5-slot annotation each get their own steps_to_end.
        for t in range(start_step, end_step + 1):
            ann = subtask_annotation[t]
            for pos in range(5):
                if int(ann[pos]) == subtask_id:
                    out_steps[t, pos] = end_step - t

    @staticmethod
    def _load_subtask_text_mapping(spec: lerobot_rl_dataset.LeRobotDatasetSpec) -> tuple[dict[int, str], int]:
        if spec.root is None:
            raise ValueError(
                "RoboCOINLeRobotDataset requires each LeRobotDatasetSpec to set `root` so the "
                "loader can read `<root>/annotations/subtask_annotations.jsonl`."
            )
        path = epath.Path(os.path.expanduser(spec.root)) / "annotations" / "subtask_annotations.jsonl"
        mapping: dict[int, str] = {}
        null_index: int | None = None
        for raw_line in path.read_text().splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            idx = int(record["subtask_index"])
            text = str(record["subtask"])
            mapping[idx] = text
            if text == "null":
                null_index = idx
        if null_index is None:
            raise ValueError(f"No 'null' subtask entry found in {path}; cannot identify null_subtask_index.")
        return mapping, null_index

    # ------------------------------------------------------------------
    # Filter frames with no valid subtask (first_null_index == 0) or non-30fps.
    # Relies on the first_null / subtask arrays that `_per_dataset_precompute` fills at init.
    # ------------------------------------------------------------------

    def _should_include_in_trajectory(self, ds_idx: int, local_idx: int) -> bool:
        # Pre-subtask frames have `first_null_index == 0` and pin to the
        # literal "null" subtask in slot 0. Their prompt has no embedding and
        # the MC-return is undefined. Drop them before incurring the video
        # decode in `_assemble_frame`. Frames whose every active subtask is
        # excluded are dropped too — no allowed slot is left to sample.
        return bool(self._allowed_subtask_positions(ds_idx, local_idx))

    def _filter_global_index(self, handle: Any, spec, ds_idx: int) -> at.Bool[np.ndarray, " frames"]:
        del spec
        keep = self._first_null_index_by_ds[ds_idx] > 0
        if self._filter_30fps_only:
            fps_value = round(float(handle.meta.fps))
            if fps_value != 30:
                keep[:] = False
        excluded = self._excluded_subtask_indices(ds_idx)
        if excluded:
            # An excluded subtask is simply never sampled in `_assemble_frame`; the frame is kept
            # as long as it has another allowed active subtask. Only frames whose entire active
            # pool is excluded are dropped.
            local_indices = np.arange(keep.shape[0], dtype=np.int64)
            has_allowed = self._has_allowed_subtask_mask(ds_idx, local_indices, excluded)
            logging.info(
                "RoboCOINLeRobotDataset ds=%d: dropping %d/%d frames whose every active subtask is "
                "excluded by the instruction filters; excluding those subtasks from sampling on the rest.",
                ds_idx,
                int((keep & ~has_allowed).sum()),
                int(keep.sum()),
            )
            keep &= has_allowed
        return keep

    def _excluded_subtask_indices(self, ds_idx: int) -> frozenset[int]:
        """Subtask indices for this ds whose instruction text the filters drop (memoized)."""
        cached = self._excluded_subtask_indices_by_ds.get(ds_idx)
        if cached is None:
            mapping = self._subtask_index_to_text_by_ds[ds_idx]
            cached = frozenset(idx for idx, text in mapping.items() if self._drops_instruction(text))
            self._excluded_subtask_indices_by_ds[ds_idx] = cached
        return cached

    def _has_allowed_subtask_mask(
        self,
        ds_idx: int,
        local_indices: at.Int[np.ndarray, " selected_frames"],
        excluded: frozenset[int],
    ) -> at.Bool[np.ndarray, " selected_frames"]:
        """Whether each selected frame has an active subtask the filters allow."""
        first_null = self._first_null_index_by_ds[ds_idx][local_indices]
        if not excluded:
            return first_null > 0
        annotation = self._subtask_annotation_by_ds[ds_idx][local_indices]
        slot_active = np.arange(annotation.shape[1])[None, :] < first_null[:, None]
        slot_allowed = slot_active & ~np.isin(annotation, list(excluded))
        return np.any(slot_allowed, axis=1)

    def _allowed_subtask_positions(self, ds_idx: int, local_idx: int) -> list[int]:
        """Active slot positions at this frame whose subtask the filters allow.

        With no filters this is just `range(first_null)`. Empty only when every
        active subtask is excluded (such frames are filtered out upstream).
        """
        first_null_index = int(self._first_null_index_by_ds[ds_idx][local_idx])
        excluded = self._excluded_subtask_indices(ds_idx)
        annotation_row = self._subtask_annotation_by_ds[ds_idx][local_idx]
        return [pos for pos in range(first_null_index) if int(annotation_row[pos]) not in excluded]

    # ------------------------------------------------------------------
    # RL fields: per-subtask [5] reductions using the precomputed steps array.
    # ------------------------------------------------------------------

    def _compute_rl_fields(self, lerobot_frame: dict[str, Any], local_idx: int, ds_idx: int):
        del lerobot_frame
        h = self._transition_rows(ds_idx)
        steps = self._steps_to_subtask_end_by_ds[ds_idx]  # [num_frames, 5]
        episode_end = self._episode_end_for_frame(ds_idx, local_idx)
        end = min(local_idx + h, episode_end)
        window = steps[local_idx:end]
        real_len = window.shape[0]
        if real_len < h:
            pad = np.zeros((h - real_len, 5), dtype=np.int32)
            window = np.concatenate([window, pad], axis=0)

        # Zero-padded rows would spuriously satisfy `(window == 0)` and flip
        # `chunk_termination` True at slots that never actually ended. Gate the
        # indicator with a valid-position mask.
        valid_mask_1d = np.arange(h) < real_len  # [H]
        valid_mask_2d = valid_mask_1d[:, None].astype(np.float32)  # [H, 1]

        rewards = (window == 0).astype(np.float32) * valid_mask_2d  # [H, 5]
        transformed = (rewards * self._reward_scale + self._reward_bias) * valid_mask_2d
        per_step_term = rewards > 0.0  # [H, 5]

        first_null = int(self._first_null_index_by_ds[ds_idx][local_idx])

        dones_f = per_step_term.astype(np.float32)
        cumsum_dones = np.concatenate([np.zeros_like(dones_f[:1, :]), np.cumsum(dones_f[:-1, :], axis=0)], axis=0)
        mask = (cumsum_dones == 0).astype(np.float32)
        discount_weights = np.power(self._discount, np.arange(h, dtype=np.float32))
        chunk_reward = np.sum(transformed * mask * discount_weights[:, None], axis=0)  # [5]
        chunk_termination = np.any(per_step_term, axis=0)  # [5]

        reaches_episode_end = local_idx + h >= episode_end
        valid_subtask_mask = np.arange(5) < first_null
        any_valid_term = bool(np.any(chunk_termination & valid_subtask_mask))
        chunk_truncation = reaches_episode_end and not any_valid_term

        return chunk_reward, chunk_termination, bool(chunk_truncation)

    def _next_chunk_state_lacks_allowed_subtask(self, ds_idx: int, local_idx: int) -> bool:
        """Next chunk state is in-episode yet has no subtask available for conditioning.

        This includes between-subtask gaps, the post-task tail, and frames whose active
        subtasks are all excluded. The value head has nothing to condition on at those
        frames, so they are terminal in the subtask MDP.
        """
        ep_end = self._episode_end_for_frame(ds_idx, local_idx)
        next_idx = local_idx + self._transition_rows(ds_idx)
        if next_idx >= ep_end:
            return False
        return not self._allowed_subtask_positions(ds_idx, next_idx)

    def transition_has_successor(self, ds_idx: int, local_idx: int) -> bool:
        return super().transition_has_successor(ds_idx, local_idx) and not self._next_chunk_state_lacks_allowed_subtask(
            ds_idx, local_idx
        )

    def policy_prompt_at(self, local_idx: int) -> str:
        """The first allowed subtask's instruction, matching trajectory-mode `_assemble_frame`."""
        allowed_positions = self._allowed_subtask_positions(0, local_idx)
        if not allowed_positions:
            return ""
        subtask_index = int(self._subtask_annotation_by_ds[0][local_idx, allowed_positions[0]])
        return self._subtask_index_to_text_by_ds[0].get(subtask_index, "")

    def _transition_successor_mask(
        self, ds_idx: int, local_indices: at.Int[np.ndarray, " transitions"]
    ) -> at.Bool[np.ndarray, " transitions"]:
        successor_mask = super()._transition_successor_mask(ds_idx, local_indices)
        successor_indices = local_indices + self._transition_rows(ds_idx)
        successor_has_allowed_subtask = np.zeros(local_indices.shape, dtype=bool)
        excluded = self._excluded_subtask_indices(ds_idx)
        successor_has_allowed_subtask[successor_mask] = self._has_allowed_subtask_mask(
            ds_idx,
            successor_indices[successor_mask],
            excluded,
        )
        return successor_mask & successor_has_allowed_subtask

    def _validate_no_truncated_transitions(
        self,
        handle: Any,
        spec: lerobot_rl_dataset.LeRobotDatasetSpec,
        ds_idx: int,
        valid_frames: at.Int[np.ndarray, " transitions"],
    ) -> None:
        """Reject sampled episode-boundary transitions unless every selectable subtask terminates."""
        self._validate_no_raw_truncations(handle, spec, ds_idx, valid_frames)
        if valid_frames.size == 0:
            return
        num_truncated = 0
        first_truncated_starts: list[int] = []
        for episode_start, episode_end in self._episode_boundaries[ds_idx]:
            left = int(np.searchsorted(valid_frames, episode_start, side="left"))
            right = int(np.searchsorted(valid_frames, episode_end, side="left"))
            episode_frames = valid_frames[left:right]
            # In-episode no-subtask successors are terminals in RoboCOIN's subtask MDP;
            # only the base episode-boundary condition can represent a truncation here.
            episode_boundary_starts = episode_frames[~super()._transition_successor_mask(ds_idx, episode_frames)]
            for local_idx in episode_boundary_starts:
                _, chunk_termination, _ = self._compute_rl_fields({}, int(local_idx), ds_idx)
                allowed_positions = self._allowed_subtask_positions(ds_idx, int(local_idx))
                if any(not bool(chunk_termination[position]) for position in allowed_positions):
                    num_truncated += 1
                    if len(first_truncated_starts) < 10:
                        first_truncated_starts.append(int(local_idx))
        if num_truncated:
            raise ValueError(
                f"Value-function training does not support truncations, but repo '{spec.repo_id}' has "
                f"{num_truncated} sampled transition(s) whose selectable subtask reaches the episode "
                f"boundary without terminating; first start-frame indices: {first_truncated_starts}."
            )

    # ------------------------------------------------------------------
    # _assemble_frame: sample subtask, reduce per-subtask fields, set prompt.
    # ------------------------------------------------------------------

    def _assemble_frame(
        self, lerobot_frame: dict[str, Any], ds_idx: int, local_idx: int, *, trajectory_mode: bool = False
    ) -> dict:
        frame = super()._assemble_frame(lerobot_frame, ds_idx, local_idx, trajectory_mode=trajectory_mode)

        allowed_positions = self._allowed_subtask_positions(ds_idx, local_idx)
        if not allowed_positions:
            if not trajectory_mode:
                raise AssertionError(
                    f"RoboCOIN training frame ds_idx={ds_idx}, local_idx={local_idx} has no allowed subtask."
                )
            # Full-episode consumers still need video/state from pre-task, gap, and excluded-only
            # frames that the subtask-conditioned training index excludes. Their training targets
            # are undefined, so expose an empty prompt and terminal scalar placeholders.
            frame["prompt"] = ""
            if self._rl_mode:
                frame["mc_return"] = np.float32(0.0)
                frame["reward"] = np.float32(0.0)
                frame["termination"] = True
            return frame
        # Trajectory mode (validation): pin the first eligible slot so prompt/reward
        # stay consistent across the trajectory's frames. Training: random eligible
        # slot per frame. The subtask-instruction filters remove excluded slots from
        # the pool (the frame is kept as long as one eligible slot remains).
        subtask_pos = (
            allowed_positions[0]
            if trajectory_mode
            else allowed_positions[int(np.random.randint(0, len(allowed_positions)))]
        )

        if self._rl_mode:
            current_steps = self._steps_to_subtask_end_by_ds[ds_idx][local_idx]  # [5] int32
            mc_return_vec = self._closed_form_mc_return(current_steps)  # [5]
            frame["mc_return"] = np.float32(mc_return_vec[subtask_pos])
            assert frame["reward"].shape == (5,)
            assert frame["termination"].shape == (5,)
            frame["reward"] = np.float32(frame["reward"][subtask_pos])
            # A next state with no active subtask is terminal in the subtask MDP: there is no
            # instruction to bootstrap through (distinct from the episode-end time-limit, which
            # stays a truncation). `transition_has_successor` above keeps next_state consistent with this.
            frame["termination"] = bool(
                frame["termination"][subtask_pos]
            ) or self._next_chunk_state_lacks_allowed_subtask(ds_idx, local_idx)

        subtask_idx_at_pos = int(self._subtask_annotation_by_ds[ds_idx][local_idx, subtask_pos])
        mapping = self._subtask_index_to_text_by_ds[ds_idx]
        frame["prompt"] = mapping.get(subtask_idx_at_pos, "")
        if self._latent_prompt_frame_offsets is not None:
            # Read by `_prompts_at_frames`, which follows this subtask through the clip.
            frame[_SAMPLED_SUBTASK_INDEX_KEY] = subtask_idx_at_pos
        return frame

    def _prompts_at_frames(
        self,
        ds_idx: int,
        frame_indices: at.Int[np.ndarray, " frames"],
        frame: dict[str, Any],
        lerobot_frame: dict[str, Any],
    ) -> Sequence[str]:
        """The sampled subtask's prompt while it is active, else the first allowed subtask's ("" with none).

        Removes the `_SAMPLED_SUBTASK_INDEX_KEY` entry that `_assemble_frame` left in `frame`.
        """
        del lerobot_frame
        sampled_subtask_index = frame.pop(_SAMPLED_SUBTASK_INDEX_KEY, None)
        annotation = self._subtask_annotation_by_ds[ds_idx]
        first_null = self._first_null_index_by_ds[ds_idx]
        mapping = self._subtask_index_to_text_by_ds[ds_idx]
        prompts = []
        for frame_index in frame_indices.tolist():
            active_subtasks = annotation[frame_index, : int(first_null[frame_index])].tolist()
            if sampled_subtask_index is not None and sampled_subtask_index in active_subtasks:
                prompts.append(mapping.get(sampled_subtask_index, ""))
                continue
            allowed_positions = self._allowed_subtask_positions(ds_idx, frame_index)
            prompts.append(
                mapping.get(int(annotation[frame_index, allowed_positions[0]]), "") if allowed_positions else ""
            )
        return prompts

    def _episode_annotation_arrays(
        self, ds_idx: int, episode_position: int, episode_field_index: int
    ) -> tuple[np.ndarray, at.Float[np.ndarray, "frames slots"] | None]:
        del episode_field_index
        start, end = self._episode_boundaries[ds_idx][episode_position]
        annotation = self._subtask_annotation_by_ds[ds_idx][start:end]
        labels = np.empty(annotation.shape, dtype=object)
        labels.fill(None)
        mapping = self._subtask_index_to_text_by_ds[ds_idx]
        first_null = self._first_null_index_by_ds[ds_idx][start:end]
        for slot in range(annotation.shape[1]):
            active = slot < first_null
            labels[active, slot] = [mapping[int(index)] for index in annotation[active, slot]]
        if not self._rl_mode:
            return labels, None
        return labels, self._closed_form_mc_return(self._steps_to_subtask_end_by_ds[ds_idx][start:end])

    def _closed_form_mc_return(self, steps: np.ndarray) -> np.ndarray:
        """Per-subtask MC return at the current frame (scale=self._reward_scale, bias=self._reward_bias).

        G[s] = bias * (1 - gamma^k) / (1 - gamma) + (scale + bias) * gamma^k   where k = steps[s]
        """
        current = np.asarray(steps, dtype=np.float32)
        gamma_k = np.power(self._discount, current)
        bias_term = self._reward_bias * (1.0 - gamma_k) / (1.0 - self._discount)
        completion_term = (self._reward_scale + self._reward_bias) * gamma_k
        return (bias_term + completion_term).astype(np.float32)
