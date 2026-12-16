import json
import pathlib

import numpy as np
import pytest

from apps.planner_harness import config as _config
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.preflight import record as _record

RIGS_DIR = pathlib.Path(__file__).with_name("rigs")
RIG_FILES = sorted(path for path in RIGS_DIR.glob("*.json") if not path.name.endswith(("_presets.json", ".setup.json")))


@pytest.mark.parametrize("path", RIG_FILES, ids=lambda path: path.stem)
def test_every_shipped_rig_loads(path: pathlib.Path):
    rig = _config.load_rig(path)
    assert rig.server(rig.default_server).name == rig.default_server
    assert all(server.values for server in rig.servers if server.candidates > 1)
    assert set(rig.client.rig_checkers) <= set(_settings.RIG_CHECKERS)


def test_comments_are_dropped_and_lists_become_tuples(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["client"]["args"] = ["family"]
    spec["client"]["_note"] = "a comment"
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    rig = _config.load_rig(path)
    assert rig.client.args == ("family",)
    assert isinstance(rig.presets, tuple)


def test_presets_file_is_merged_without_duplicates(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["presets"] = ["Fold the towel."]
    spec["presets_file"] = "presets.json"
    (tmp_path / "presets.json").write_text(json.dumps(["Fold the towel.", "Open the drawer."]))
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).presets == ("Fold the towel.", "Open the drawer.")


def test_a_rigs_camera_descriptions_replace_only_the_views_it_describes(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["camera_descriptions"] = {"top": "A camera faces the robot across its table."}
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    descriptions = _config.load_rig(path).camera_descriptions
    assert descriptions["top"] == "A camera faces the robot across its table."
    assert descriptions["left_wrist"] == _config.DEFAULT_CAMERA_DESCRIPTIONS["left_wrist"]
    spec["camera_descriptions"] = {"side": "A camera beside the table."}
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="camera_descriptions"):
        _config.load_rig(path)


def test_the_arms_are_read_and_validated(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["arms"]["right_base"] = {"position": [0, -0.762, 0], "rpy": [0, 0, 0.1]}
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    arms = _config.load_rig(path).arms
    assert arms.right_base == _config.ArmBase((0.0, -0.762, 0.0), (0.0, 0.0, 0.1))
    assert arms.urdf_path() == _config.REPO_ROOT / "third_party/i2rt_yam/yam.urdf"
    np.testing.assert_array_equal(arms.gripper_axes_in_tip(), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    spec["arms"]["grasp_point_in_tip"] = [0, 0.215]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="three finite numbers"):
        _config.load_rig(path)


def test_every_shipped_rig_files_arms_load_as_kinematics():
    from apps.planner_harness.rig_client import state_bridge

    for path in RIGS_DIR.glob("*.json"):
        spec = json.loads(path.read_text())
        if "arms" in spec:
            arms = state_bridge.bimanual_arms(_config.load_rig(path).arms)
            assert arms.joint_dim in (14, 16), path


def test_best_of_n_needs_a_server_with_values():
    assert _config.Server(name="bon", address="127.0.0.1:8018", candidates=4, values=True).candidates == 4
    with pytest.raises(ValueError, match="needs values"):
        _config.Server(name="bon", address="127.0.0.1:8018", candidates=4)


def test_an_effort_grid_offers_every_planner_and_policy_pairing(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    levels = {(level.planner_tier, level.policy_tier): level for level in _config.load_rig(path).levels}
    assert len(levels) == len(spec["effort_grid"]["tiers"]) ** 2
    assert {pair for pair, level in levels.items() if level.recommended} == {
        tuple(pair) for pair in spec["effort_grid"]["recommended"]
    }
    high_high = levels[("High", "High")]
    assert (high_high.effort, high_high.server, high_high.candidates) == ("high", "pddbon", 16)

    spec["effort_grid"]["recommended"] = [["Low", "Highest"]]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="planner tier, policy tier"):
        _config.load_rig(path)
    spec["effort_grid"]["recommended"] = []
    spec["effort_grid"]["policy"] = spec["effort_grid"]["policy"][:2]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="one planner effort and one policy per tier"):
        _config.load_rig(path)


def test_the_setup_record_sets_crops_and_roles_and_a_client_change_voids_its_confirmations(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    crops = {role: [0.1, 0.2, 0.3, 0.4] for role in _config.CAMERA_ROLES}
    roles = {"top": "top", "left_wrist": "right_wrist", "right_wrist": "left_wrist"}
    record = {"fingerprint": _config.rig_fingerprint(_config.load_rig(path)), "confirmed": {"colors": {"at": "x"}},
              "camera_crops": crops, "camera_roles": roles}  # fmt: skip
    _config.setup_path(path).write_text(json.dumps(record))
    rig = _config.load_rig(path)
    assert rig.camera_crops["top"] == (0.1, 0.2, 0.3, 0.4)
    assert rig.camera_roles == roles
    assert "colors" in _record.status(rig, record)["confirmed"]
    spec["client"]["command"] += " --robot-arg port=2"
    path.write_text(json.dumps(spec))
    changed = _record.status(_config.load_rig(path), record)
    assert changed["changed"]
    assert changed["confirmed"] == {}


def test_camera_roles_must_be_a_permutation(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["camera_roles"] = {"top": "top", "left_wrist": "top", "right_wrist": "right_wrist"}
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="permutation"):
        _config.load_rig(path)


def test_task_presets_are_read_and_their_names_must_be_unique(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["task_presets"] = [
        {"name": "Towel", "task": "Fold the towel.", "instructions": "Fold it in half once."},
        {"name": "Drawer", "task": "Open the drawer."},
    ]
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).task_presets == (
        _config.TaskPreset("Towel", "Fold the towel.", "Fold it in half once."),
        _config.TaskPreset("Drawer", "Open the drawer."),
    )
    spec["task_presets"][1]["name"] = "Towel"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="task preset names repeat"):
        _config.load_rig(path)
    spec["task_presets"] = [{"name": "Empty", "task": " "}]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="needs a name and a task"):
        _config.load_rig(path)


def test_crop_presets_are_read_and_must_stay_in_the_frame(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["crop_presets"] = [{"name": "Wrists", "crops": {"left_wrist": [0.1, 0.0, 0.75, 1.0]}}]
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).crop_presets == (_config.CropPreset("Wrists", {"left_wrist": (0.1, 0.0, 0.75, 1.0)}),)
    spec["crop_presets"][0]["crops"]["left_wrist"] = [0.3, 0.0, 0.75, 1.0]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="leaves the frame"):
        _config.load_rig(path)
    spec["crop_presets"][0]["crops"] = {"wrist": [0.1, 0.0, 0.75, 1.0]}
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="must crop some of"):
        _config.load_rig(path)


def test_planner_instructions_are_the_advice_for_every_rig_then_the_rigs_own(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec.pop("planner_instructions", None)
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).planner_instructions == _config.DEFAULT_PLANNER_INSTRUCTIONS
    spec["planner_instructions"] = "  Mind the cable.  "
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).planner_instructions == _config.DEFAULT_PLANNER_INSTRUCTIONS + "\nMind the cable."


def test_an_end_to_end_policy_is_never_a_planner_level_or_the_default_server(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    spec["servers"].append({"name": "dream", "address": "127.0.0.1:8122", "label": "Dream-1", "end_to_end": True})
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).server("dream").end_to_end

    path.write_text(json.dumps({**spec, "default_server": "dream"}))
    with pytest.raises(ValueError, match="no planner drives"):
        _config.load_rig(path)
    level = {"name": "Dream 1", "planner": "claude-opus", "effort": "low", "checker": "inkling-b300", "server": "dream"}
    path.write_text(json.dumps({**spec, "levels": [level]}))
    with pytest.raises(ValueError, match="its own method"):
        _config.load_rig(path)
    with pytest.raises(ValueError, match="one candidate"):
        _config.Server(name="dream", address="127.0.0.1:8122", end_to_end=True, candidates=4, values=True)


def test_optional_calibration_board(tmp_path: pathlib.Path):
    spec = json.loads((RIGS_DIR / "example.json").read_text())
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    assert _config.load_rig(path).calibration_board_path() is None

    board = tmp_path / "board.pdf"
    board.touch()
    path.write_text(json.dumps({**spec, "calibration_board": str(board)}))
    assert _config.load_rig(path).calibration_board_path() == board


def test_a_start_pose_set_on_the_setup_page_reaches_the_rig_and_the_clients_environment(tmp_path: pathlib.Path):
    from apps.planner_harness import launcher

    spec = json.loads((RIGS_DIR / "example.json").read_text())
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(spec))
    rig = _config.load_rig(path)
    assert rig.start_pose is None
    pose = [0.0, 1.1, 1.4, -1.6, 0.0, 0.0, 1.0, 0.0, 1.1, 1.4, -1.6, 0.0, 0.0, 1.0]
    record = _record.set_start_pose(rig, _record.load(path), pose)
    _record.save(path, record)
    rig = _config.load_rig(path)
    assert rig.start_pose == tuple(pose)
    assert _record.status(rig, record)["start_pose"] == pose
    settings = _settings.Settings(planner="scripted", checker="scripted")
    environment = launcher.client_environment(rig, launcher.rig_options(rig, rig.default_server), settings,
                                              socket="/tmp/s.sock", run_id="run", task="Fold.")  # fmt: skip
    assert json.loads(environment["HARNESS_START_POSE"]) == pose

    _record.save(path, _record.set_start_pose(rig, _record.load(path), None))
    assert _config.load_rig(path).start_pose is None
    with pytest.raises(ValueError, match="finite"):
        _record.set_start_pose(rig, {}, [0.0, float("nan")])
