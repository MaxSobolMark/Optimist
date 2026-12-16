"""Run the setup checks from a terminal: what an integrator's coding agent runs while it writes the robot adapter.

    python -m apps.planner_harness.preflight --rig RIG.json                    # no motion
    python -m apps.planner_harness.preflight --rig RIG.json --allow-motion     # then hold, and the arm test
    python -m apps.planner_harness.preflight --rig RIG.json --json             # one JSON object, for scripts

Run it on the computer the rig client runs on (the rig file's client.ssh destination, if it has one): it loads the
robot adapter from the rig file's client command (`--robot module:factory` and its `--robot-arg`s) and asks the rig's
default policy server (or `--server`). It prints one line per check with what it measured and, for a failure, the
usual fix, and exits non-zero while any check fails. These are the checks the console's Setup page shows; the page
then asks a person what only a person can tell (camera labels, colours, crops, the arm test's motions).
"""

import argparse
import dataclasses
import json
import shlex
import sys

from apps.planner_harness import config as _config
from apps.planner_harness.preflight import checks as _checks
from apps.planner_harness.rig_client import client as _client

_MARKS = {_checks.PASS: "ok  ", _checks.WARN: "warn", _checks.FAIL: "FAIL", _checks.SKIP: "skip"}


def client_args(rig: _config.Rig) -> argparse.Namespace:
    """The generic rig client's arguments from the rig file's client command."""
    words = shlex.split(rig.client.command)
    marker = "apps.planner_harness.rig_client.client"
    if marker not in words:
        raise SystemExit(
            f"The {rig.name} rig runs its own client ({rig.client.command!r}); these checks drive the generic client "
            f"({marker}) and its robot adapter."
        )
    return _client.build_parser().parse_args(["check", *words[words.index(marker) + 1 :], *rig.client.args])


def target_for(rig: _config.Rig, server_name: str | None) -> _checks.Target:
    args = client_args(rig)
    robot = _client.load_robot(args.robot, args.robot_arg)
    if rig.camera_roles and any(role != source for role, source in rig.camera_roles.items()):
        robot = _client.RoleMappedRobot(robot, rig.camera_roles)
    request_format = _client.request_format_from(args)
    if rig.camera_crops:
        request_format = dataclasses.replace(request_format, camera_crop_scales=None,
                                             camera_crop_windows=rig.camera_crops)  # fmt: skip
    server = rig.server(server_name or rig.default_server)
    arms = rig.arms or _client.rig_arms(args)
    return _checks.Target(robot=robot, server_name=server.name, server_address=server.address,
                          request_format=request_format, arms=arms, candidates=server.candidates,
                          action_rate_hz=args.action_rate_hz)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", required=True, help="The rig file.")
    parser.add_argument("--server", help="A server name from the rig file (default: its default_server).")
    parser.add_argument("--allow-motion", action="store_true",
                        help="After the motion-free checks pass: hold the pose, then run the arm test (the arms move "
                        "a few centimetres, one at a time). Asks for a typed yes first.")  # fmt: skip
    parser.add_argument("--yes", action="store_true", help="With --allow-motion: skip the typed yes.")
    parser.add_argument("--json", action="store_true", help="Print one JSON object instead of lines.")
    args = parser.parse_args(argv)
    rig = _config.load_rig(args.rig)
    target = target_for(rig, args.server)
    try:
        report = _checks.motion_free(target)
        results = list(report.results)
        if args.allow_motion and not report.failed and report.server is not None:
            if not args.yes:
                answer = input("The left arm, then the right, will draw a 3 cm circle and cycle its gripper. Clear the "
                               "area around both arms and type yes: ")  # fmt: skip
                if answer.strip().lower() != "yes":
                    raise SystemExit("Motion checks skipped.")
            results += _checks.with_motion(target, report.server, lambda text: print(text, file=sys.stderr, flush=True))
    finally:
        target.robot.close()
    rows = [result.as_json() for result in results]
    failed = [row["id"] for row in rows if row["status"] == _checks.FAIL]
    if args.json:
        print(json.dumps({"rig": rig.name, "checks": rows, "failed": failed}, indent=1))
    else:
        for row in rows:
            print(f"{_MARKS[row['status']]}  {row['group']:<10} {row['title']:<26} {row['detail']}")
            if row["fix"]:
                print(f"      fix: {row['fix']}")
        print(
            f"\n{len(rows) - len(failed)} of {len(rows)} checks pass."
            + (f" Failing: {', '.join(failed)}." if failed else "")
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
