"""Parquet columns read while assembling a leased rolling-fragment sample."""

from collections.abc import Collection

_ALWAYS_NEEDED = frozenset(
    {
        "timestamp",
        "episode_index",
        "frame_index",
        "index",
        "task",
        "task_index",
    }
)
_DEFAULT_DONE_COLUMN_GROUPS = (
    ("termination", "is_terminal", "terminal"),
    ("truncation", "is_truncated", "truncated", "is_last"),
)
_SUPPORTED_DATASET_PROFILES = frozenset(
    {
        "agibot_beta",
        "agibot_world",
        "droid",
        "fineart",
        "hifi_umi",
        "human_1m",
        "hy_embodied",
        "molmo_yam",
        "openneodata_single",
        "openneodata_umi",
        "realsource",
        "robocoin",
        "robomind2",
        "xarm",
    }
)
# AgiBot Beta, DROID and OpenNeoData's single-arm rigs read state and action from other columns (per-part ones, or
# OpenNeoData's tool poses), which their data configs pass as extra required columns. Human-1M has neither: it is read
# for video only, and its data config passes the head-camera pose columns its window filter reads.
_PROFILES_WITHOUT_STATE_ACTION_COLUMNS = frozenset({"agibot_beta", "droid", "human_1m", "openneodata_single"})


def rolling_fragment_parquet_columns(
    dataset_profile: str,
    available_columns: Collection[str],
    *,
    extra_required_columns: Collection[str] = (),
) -> tuple[str, ...]:
    """Return the sorted physical-column projection for rolling-fragment sample assembly.

    The schema must contain the timestamp, episode, and frame columns, the state and action columns
    of profiles that read them, and every configured extra required column. The result intersects the
    profile's projection with ``available_columns`` and selects the first available alias from each termination and
    truncation group, matching runtime loader precedence.
    """
    if dataset_profile not in _SUPPORTED_DATASET_PROFILES:
        raise ValueError(f"Unsupported rolling-fragment LeRobot dataset profile {dataset_profile!r}.")

    available = set(available_columns)
    required = set(_ALWAYS_NEEDED)
    state_action_columns = (
        set() if dataset_profile in _PROFILES_WITHOUT_STATE_ACTION_COLUMNS else {"observation.state", "action"}
    )
    required.update(state_action_columns)

    required.add("reward")
    for aliases in _DEFAULT_DONE_COLUMN_GROUPS:
        done_column = next((column for column in aliases if column in available), None)
        if done_column is not None:
            required.add(done_column)

    extra_required = set(extra_required_columns)
    if any(not isinstance(column, str) or not column for column in extra_required):
        raise ValueError("Extra required Parquet columns must be non-empty strings.")
    required.update(extra_required)
    mandatory = {"timestamp", "episode_index", "frame_index", *state_action_columns, *extra_required}
    missing = tuple(sorted(mandatory - available))
    if missing:
        raise ValueError(f"Rolling-fragment {dataset_profile!r} Parquet schema is missing required columns {missing}.")

    return tuple(sorted(required & available))
