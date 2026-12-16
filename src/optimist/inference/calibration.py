"""Offline joint conversion using the same geometry and checks as the rig client."""

import hashlib
import json
from pathlib import Path

import numpy as np

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import state_bridge as _state_bridge
from optimist_core import array_typing as at


class RigCalibration:
    """Map measured joints and gripper readings to grasp poses, and solve a recorded chunk back to joints."""

    def __init__(
        self,
        rig_path: Path,
        *,
        gripper_closed: tuple[float, float],
        gripper_open: tuple[float, float],
    ) -> None:
        # Only the name and kinematics are needed. Ignore launch commands and console setup.
        rig = json.loads(Path(rig_path).read_text())
        if not isinstance(rig.get("name"), str) or not rig["name"].strip() or not rig.get("arms"):
            raise ValueError("The rig profile must supply a name and measured arms.")
        arms = _config.RigArms.from_json(rig["arms"])
        if any(arms.left_base.position) or any(arms.left_base.rpy or ()):
            raise ValueError("The rig frame must coincide with the left base frame.")
        endpoints = np.array([gripper_closed, gripper_open], dtype=np.float32)
        if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all() or (endpoints[0] == endpoints[1]).any():
            raise ValueError("Provide distinct finite closed and open readings for each gripper.")
        self._closed, self._open = endpoints
        self.calibration_id = rig["name"]
        # Bind the actual URDF bytes, independent of where a machine stores them.
        geometry = arms.to_json()
        geometry["urdf"] = hashlib.sha256(arms.urdf_path().read_bytes()).hexdigest()
        profile = {"arms": geometry, "gripper_endpoints": endpoints.tolist()}
        self.calibration_sha256 = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        self._bridge = _state_bridge.JointBridge(_state_bridge.bimanual_arms(arms))

    def _measured(self, joints: at.Float[np.ndarray, " j"]) -> at.Float[np.ndarray, " j"]:
        current = np.array(joints, dtype=np.float32, copy=True)
        arms = self._bridge.arms
        if current.shape != (arms.joint_dim,) or not np.isfinite(current).all():
            raise ValueError(f"Expected {arms.joint_dim} finite joint and gripper readings.")
        lower, upper = arms.joint_limits.T
        for columns in arms.arm_slices.values():
            if ((current[columns] < lower) | (current[columns] > upper)).any():
                raise ValueError("Measured joints are outside the URDF limits.")
        fingers = list(arms.gripper_indices)
        openings = (current[fingers] - self._closed) / (self._open - self._closed)
        if not ((openings >= 0) & (openings <= 1)).all():
            raise ValueError("Gripper reading outside the measured calibration range.")
        current[fingers] = openings
        return current

    def request_state(self, joints: at.Float[np.ndarray, " j"]) -> at.Float[np.ndarray, "16"]:
        """One measured tick, left arm first, joint angles in radians followed by each arm's gripper reading."""
        return self._bridge.request_state(self._measured(joints))[0]

    def joint_targets(
        self, actions: at.Float[np.ndarray, "steps 20"], joints: at.Float[np.ndarray, " j"]
    ) -> at.Float[np.ndarray, "steps j"]:
        """Solve a 30 Hz absolute action chunk from the measured seed. Reject the whole chunk on any failure."""
        if actions.ndim != 2 or actions.shape[1] != 20 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Expected a nonempty [steps, 20] chunk of finite unified actions.")
        if ((actions[:, 18:] < 0) | (actions[:, 18:] > 1)).any():
            raise ValueError("Target gripper openings must be in [0, 1].")
        result = self._bridge.decode(actions, self._measured(joints))
        if result.problem:
            raise ValueError(result.problem)
        targets = result.targets
        fingers = list(self._bridge.arms.gripper_indices)
        targets[:, fingers] = self._closed + targets[:, fingers] * (self._open - self._closed)
        return targets
