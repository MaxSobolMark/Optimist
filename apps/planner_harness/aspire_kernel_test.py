"""The ASPIRE Optimist kernel: its protocol and its sandbox, in a real kernel process."""

import base64
import ctypes
import io
import json
import os
import pathlib
import subprocess
import sys

from PIL import Image
import pytest


def _landlock_abi() -> int:
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        return -1
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc.syscall(444, None, 0, 1)


pytestmark = pytest.mark.skipif(_landlock_abi() < 6, reason="the kernel sandbox needs Linux x86_64 with Landlock 6+")


class _Kernel:
    def __init__(self, scratch: pathlib.Path, *extra_args: str) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.imagination: dict | None = None
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(pathlib.Path(__file__).with_name("aspire_kernel.py")), str(scratch), *extra_args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={},
        )  # fmt: skip

    def run(self, code: str) -> dict:
        self.process.stdin.write(json.dumps({"code": code}) + "\n")
        self.process.stdin.flush()
        while True:
            message = json.loads(self.process.stdout.readline())
            if "done" in message:
                return message["done"]
            self.calls.append((message["call"], message["args"]))
            if message["call"] == "imagine" and self.imagination is not None:
                reply = {"ok": True, "result": self.imagination}
            elif message["call"] == "state":
                reply = {"ok": True, "result": {"state_unified": [0.0] * 16, "hold_action": [0.5] * 20,
                                                "moving_history_seconds": 0.0}}  # fmt: skip
            else:
                reply = {"ok": False, "error": "the rig is offline"}
            self.process.stdin.write(json.dumps({"reply": reply}) + "\n")
            self.process.stdin.flush()

    def close(self) -> int:
        self.process.stdin.close()
        return self.process.wait(timeout=30)


@pytest.fixture
def kernel(tmp_path: pathlib.Path):
    running = _Kernel(tmp_path / "scratch")
    yield running
    running.close()


def test_variables_persist_and_rig_calls_go_through_the_server(kernel):
    assert kernel.run("x = np.arange(4)\nprint(x.sum())")["stdout"] == "6\n"
    done = kernel.run("hold = rig.state()['hold_action']\nprint(float(hold[L_GRIP]), x[-1])")
    assert done["stdout"] == "0.5 3\n"
    assert kernel.calls == [("state", {})]
    done = kernel.run("rig.execute(np.zeros((3, 20)))")
    assert "the rig is offline" in done["error"]
    assert kernel.calls[-1][0] == "execute"


def test_a_kernel_without_optimist_has_only_the_arms(tmp_path: pathlib.Path):
    kernel = _Kernel(tmp_path / "scratch", "--no-optimist")
    try:
        done = kernel.run("print(sorted(name for name in dir(rig) if not name.startswith('_')))")
        assert done["stdout"] == "['cameras', 'execute', 'state']\n"
        assert "Optimist" not in kernel.run("help(rig)")["stdout"]
        assert "AttributeError" in kernel.run("rig.imagine('Fold the shirt.')")["error"]
        assert kernel.run("print(rig.state()['hold_action'][L_GRIP])")["stdout"] == "0.5\n"
        assert [call for call, _ in kernel.calls] == ["state"]
    finally:
        assert kernel.close() == 0


def test_pictures_come_back_only_when_shown(kernel):
    done = kernel.run("chunk = np.zeros((30, 20))\nshow(plot(chunk, chunk + 0.01, labels=['a', 'b']), label='plot')")
    assert done["error"] is None
    (picture,) = done["images"]
    assert picture["label"] == "plot"
    assert Image.open(io.BytesIO(base64.b64decode(picture["jpeg"]))).size[0] > 600
    assert kernel.run("sheet([np.zeros((8, 8, 3), np.uint8)] * 3, columns=2)")["images"] == []


def test_the_sandbox_has_no_network_and_sees_only_its_scratch_folder(kernel, tmp_path: pathlib.Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    done = kernel.run("import socket\nsocket.socket()")
    assert "Operation not permitted" in done["error"]
    assert "Permission denied" in kernel.run(f"open({str(secret)!r}).read()")["error"]
    assert "Permission denied" in kernel.run(f"open({str(tmp_path / 'out.txt')!r}, 'w')")["error"]
    assert "Operation not permitted" in kernel.run(f"import os\nos.kill({os.getpid()}, 0)")["error"]
    assert kernel.run("open('notes.txt', 'w').write('ok')\nprint(open('notes.txt').read())")["stdout"] == "ok\n"
    assert (tmp_path / "scratch" / "notes.txt").read_text() == "ok"


def test_retime_halves_the_speed_and_keeps_the_end_points(kernel):
    code = (
        "a = np.tile(np.r_[np.zeros(6), [1, 0, 0, 0, 1, 0] * 2, 1, 1], (31, 1)); a[:, 0] = np.linspace(0, 0.3, 31)\n"
        "b = retime(a, 0.5)\nprint(len(b), round(float(b[-1, 0]), 4), round(float(b[30, 0]), 4))"
    )
    assert kernel.run(code)["stdout"] == "61 0.3 0.15\n"


def _imagination(**returned_parts) -> dict:
    picture = io.BytesIO()
    Image.new("RGB", (8, 4)).save(picture, "JPEG")
    jpeg = base64.b64encode(picture.getvalue()).decode("ascii")
    return {"prompt": "Now: Pick up the tin.", "values": [], "composite_jpeg": jpeg, "history_jpeg": [jpeg],
            "history": {"moving_seconds": 0.0}, "hold_action": [0.0] * 20, "state_unified": [0.0] * 16,
            **returned_parts}  # fmt: skip


def _npy(array) -> dict:
    import numpy as np

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array, dtype=np.float32), allow_pickle=False)
    return {"npy": base64.b64encode(buffer.getvalue()).decode("ascii")}


def test_a_candidate_holds_only_what_the_session_returns(kernel):
    kernel.imagination = _imagination(
        returned={"actions": "waypoints", "video": "summary"}, candidates=1,
        waypoints=_npy([[[0.1] * 20] * 5]), waypoint_times_s=[0.6, 1.2, 1.8, 2.4, 3.0],
        summaries=["The right gripper lowers onto the tin."],
    )  # fmt: skip
    done = kernel.run(
        "c = rig.imagine('Pick up the tin.').candidates[0]\nprint(c.waypoints.shape, c.summary)\nprint(c)"
    )
    assert done["stdout"] == ("(5, 20) The right gripper lowers onto the tin.\nCandidate(0, 5 waypoints, a summary)\n")
    assert ".waypoints holds five 20D poses" in kernel.run("c.actions")["error"]
    assert ".summary describes them" in kernel.run("c.sheet()")["error"]

    kernel.imagination = _imagination(returned={"actions": "none", "video": "none"}, candidates=2)
    done = kernel.run("im = rig.imagine('Pick up the tin.')\nprint(len(im.candidates), im.best())")
    assert done["stdout"] == "2 Candidate(0, no actions, no future frames)\n"
    assert "imagined actions are not available" in kernel.run("im.candidates[1].actions")["error"]
    assert "imagined frames are not available" in kernel.run("im.candidates[1].times_s")["error"]
