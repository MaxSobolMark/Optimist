"""Tests for `WebsocketPolicyServer` against a real client/server pair over loopback TCP.

A dummy in-process policy (echo, with configurable sleep/raise) is served on a bind-and-release
free port (the server never exposes its OS-assigned port itself, so the test picks one) in a
background thread, and exercised with a real `WebsocketClientPolicy`.
"""

import asyncio
import http.client
import socket
import threading
import time

import numpy as np
import pytest

from optimist.serving import websocket_policy_server
from optimist_client import base_policy as _base_policy
from optimist_client import image_codec as _image_codec
from optimist_client import websocket_client_policy as _websocket_client_policy


class _DummyPolicy(_base_policy.BasePolicy):
    """Echoes the observation back under `"echo"`, with a configurable sleep or raise."""

    def __init__(self, sleep_s=0.0, *, raise_error=False):
        self.sleep_s = sleep_s
        self.raise_error = raise_error
        self.last_obs = None
        self.num_requests = 0

    def infer(self, obs):
        self.last_obs = obs
        self.num_requests += 1
        if self.sleep_s:
            time.sleep(self.sleep_s)
        if self.raise_error:
            raise RuntimeError("dummy policy failure")
        return {"echo": obs}


class _GatedPolicy(_DummyPolicy):
    """An echo policy whose requests block until `release` is set; records how many requests ever ran at once."""

    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.max_concurrent_requests = 0
        self._running = 0
        self._lock = threading.Lock()

    def infer(self, obs):
        with self._lock:
            self._running += 1
            self.max_concurrent_requests = max(self.max_concurrent_requests, self._running)
        self.started.set()
        try:
            assert self.release.wait(timeout=10.0)
            return super().infer(obs)
        finally:
            with self._lock:
                self._running -= 1


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return server_socket.getsockname()[1]


def _wait_for_port(port: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"Server did not start listening on port {port} within {timeout_s}s")


@pytest.fixture
def start_server():
    """Returns a `(policy, metadata, **server_options) -> port` factory; each call starts one server in a thread.

    The servers are stopped and their threads joined when the test ends.
    """
    running: list[tuple[asyncio.AbstractEventLoop, list[asyncio.Task], threading.Thread]] = []

    def _start(policy, metadata=None, **server_options):
        port = _find_free_port()
        server = websocket_policy_server.WebsocketPolicyServer(
            policy=policy, host="127.0.0.1", port=port, metadata=metadata or {}, **server_options
        )
        loop = asyncio.new_event_loop()
        tasks: list[asyncio.Task] = []

        def serve():
            asyncio.set_event_loop(loop)
            tasks.append(loop.create_task(server.run()))
            try:
                loop.run_until_complete(tasks[0])
            except asyncio.CancelledError:
                pass
            finally:
                loop.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        running.append((loop, tasks, thread))
        _wait_for_port(port)
        return port

    yield _start

    for loop, tasks, thread in running:
        loop.call_soon_threadsafe(tasks[0].cancel)
        thread.join(timeout=10.0)


class TestMetadataHandshake:
    def test_client_receives_server_metadata_on_connect(self, start_server):
        port = start_server(_DummyPolicy(), metadata={"policy_name": "dummy", "action_dim": 7})
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        assert client.get_server_metadata() == {
            "policy_name": "dummy",
            "action_dim": 7,
            _image_codec.DECODES_FRAME_STACKS_METADATA_KEY: True,
            _image_codec.DECODES_H264_METADATA_KEY: True,
            _websocket_client_policy.STAGES_OBSERVATIONS_METADATA_KEY: True,
        }


class TestSeveralClients:
    def test_a_request_that_arrives_while_another_runs_is_refused_at_once_and_the_connection_stays_usable(
        self, start_server
    ):
        policy = _GatedPolicy()
        port = start_server(policy, metadata={"policy_name": "dummy"})
        first = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        first_reply: list[dict] = []
        first_request = threading.Thread(target=lambda: first_reply.append(first.infer({"client": "first"})))
        first_request.start()
        assert policy.started.wait(timeout=5.0)

        second = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        assert second.get_server_metadata()["policy_name"] == "dummy"
        with pytest.raises(RuntimeError, match=_websocket_client_policy.BUSY_ERROR_PREFIX):
            second.infer({"client": "second"})

        policy.release.set()
        first_request.join(timeout=10.0)
        assert first_reply[0]["echo"] == {"client": "first"}
        assert second.infer({"client": "second"})["echo"] == {"client": "second"}
        assert policy.max_concurrent_requests == 1
        assert policy.num_requests == 2

    def test_a_request_that_runs_no_device_programs_is_served_while_another_runs(self, start_server):
        policy = _GatedPolicy()
        port = start_server(policy, runs_on_devices=lambda request: request.get("mode") != "choose")
        first = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        first_request = threading.Thread(target=lambda: first.infer({"mode": "generate"}))
        first_request.start()
        assert policy.started.wait(timeout=5.0)

        second = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        choose_reply: list[dict] = []
        choose_request = threading.Thread(target=lambda: choose_reply.append(second.infer({"mode": "choose"})))
        choose_request.start()
        deadline = time.monotonic() + 5.0
        while policy.max_concurrent_requests < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert policy.max_concurrent_requests == 2

        policy.release.set()
        choose_request.join(timeout=10.0)
        first_request.join(timeout=10.0)
        assert choose_reply[0]["echo"] == {"mode": "choose"}


class TestInferRoundTrip:
    def test_infer_echoes_observation_and_reports_server_timing(self, start_server):
        policy = _DummyPolicy()
        port = start_server(policy)
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        obs = {"state": np.arange(5, dtype=np.float32), "prompt": "pick up the cup"}

        first_result = client.infer(obs)
        np.testing.assert_array_equal(first_result["echo"]["state"], obs["state"])
        assert first_result["echo"]["prompt"] == obs["prompt"]
        assert "infer_ms" in first_result["server_timing"]
        assert "prev_total_ms" not in first_result["server_timing"]

        second_result = client.infer(obs)
        assert "infer_ms" in second_result["server_timing"]
        assert "prev_total_ms" in second_result["server_timing"]


class TestStagedObservations:
    def test_a_staged_observation_reaches_the_policy_decoded_and_merged_with_the_rest_of_its_request(
        self, start_server
    ):
        policy = _DummyPolicy()
        port = start_server(policy)
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, jpeg_quality=90)
        assert client.stages_observations
        image = np.zeros((32, 48, 3), dtype=np.uint8)

        stage_id = client.stage({"observation": {"base_0_rgb": image}, "state": np.arange(3, dtype=np.float32)})
        assert policy.num_requests == 0
        assert client.last_stage_timing["request_bytes"] > 0
        for prompt in ("pick up the cup", "put down the cup"):
            client.infer({"prompt": prompt, _websocket_client_policy.STAGED_OBSERVATION_KEY: stage_id})
            assert policy.last_obs["prompt"] == prompt
            assert policy.last_obs["observation"]["base_0_rgb"].shape == image.shape
            np.testing.assert_array_equal(policy.last_obs["state"], np.arange(3, dtype=np.float32))
            assert _websocket_client_policy.STAGED_OBSERVATION_KEY not in policy.last_obs

    def test_a_request_naming_another_staged_observation_is_refused(self, start_server):
        port = start_server(_DummyPolicy())
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        client.stage({"state": np.zeros(3, dtype=np.float32)})

        with pytest.raises(RuntimeError, match="names staged observation"):
            client.infer({"prompt": "go", _websocket_client_policy.STAGED_OBSERVATION_KEY: "7"})

    def test_a_request_repeating_a_key_of_its_staged_observation_is_refused(self, start_server):
        port = start_server(_DummyPolicy())
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        stage_id = client.stage({"state": np.zeros(3, dtype=np.float32)})

        with pytest.raises(RuntimeError, match="repeats keys"):
            client.infer({"state": np.ones(3), _websocket_client_policy.STAGED_OBSERVATION_KEY: stage_id})


class TestErrorPath:
    def test_policy_raise_becomes_client_runtime_error_with_traceback(self, start_server):
        port = start_server(_DummyPolicy(raise_error=True))
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)

        with pytest.raises(RuntimeError) as exc_info:
            client.infer({"state": np.zeros((3,), dtype=np.float32)})

        assert "dummy policy failure" in str(exc_info.value)
        assert "Traceback" in str(exc_info.value)


class TestHealthCheck:
    def test_healthz_returns_200(self, start_server):
        port = start_server(_DummyPolicy())
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            connection.request("GET", "/healthz")
            response = connection.getresponse()
            assert response.status == 200
            response.read()
        finally:
            connection.close()


class TestJpegObservationDecoding:
    def test_jpeg_tagged_image_arrives_decoded_at_the_policy(self, start_server):
        policy = _DummyPolicy()
        port = start_server(policy)
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, jpeg_quality=90)
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        image[:, :24] = 255
        obs = {"observation": {"base_0_rgb": image}}

        client.infer(obs)

        decoded_image = policy.last_obs["observation"]["base_0_rgb"]
        assert isinstance(decoded_image, np.ndarray)
        assert decoded_image.dtype == np.uint8
        assert decoded_image.shape == image.shape


class TestRequestTimeout:
    def test_request_timeout_s_expiry_raises_timeout_error(self, start_server):
        port = start_server(_DummyPolicy(sleep_s=2.0))
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, request_timeout_s=0.2)

        with pytest.raises(TimeoutError, match=r"ws://127\.0\.0\.1"):
            client.infer({"state": np.zeros((3,), dtype=np.float32)})

    def test_a_client_whose_request_timed_out_refuses_further_requests_and_a_new_client_works_once_it_ends(
        self, start_server
    ):
        policy = _GatedPolicy()
        port = start_server(policy)
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, request_timeout_s=0.1)
        obs = {"state": np.zeros((3,), dtype=np.float32)}

        with pytest.raises(TimeoutError):
            client.infer(obs)

        with pytest.raises(RuntimeError, match="Build a new WebsocketClientPolicy"):
            client.infer(obs)
        assert policy.started.wait(timeout=5.0)

        # The abandoned request still holds the devices until it ends, so a new client is refused until then.
        new_client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, request_timeout_s=5.0)
        with pytest.raises(RuntimeError, match=_websocket_client_policy.BUSY_ERROR_PREFIX):
            new_client.infer(obs)

        policy.release.set()
        # No client reads the abandoned request's reply, so nothing marks the moment the server frees its devices.
        deadline = time.monotonic() + 5.0
        while True:
            try:
                reply = new_client.infer(obs)
                break
            except RuntimeError as error:
                if _websocket_client_policy.BUSY_ERROR_PREFIX not in str(error) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        np.testing.assert_array_equal(reply["echo"]["state"], obs["state"])
        # The abandoned request and the new client's; the timed-out client's second request never reached the policy.
        assert policy.num_requests == 2


class _RecordingPolicy(_base_policy.BasePolicy):
    def __init__(self):
        self.observations = []

    def infer(self, obs):
        self.observations.append(obs)
        return {"actions": np.zeros(2, np.float32)}


class TestH264Requests:
    def test_h264_frame_stacks_reach_the_policy_decoded(self, start_server):
        policy = _RecordingPolicy()
        port = start_server(policy)
        client = _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port, h264_crf=12)
        stack = np.random.default_rng(0).integers(0, 256, (4, 32, 48, 3), dtype=np.uint8)
        client.infer({"history": stack, "current": stack[-1]})
        (seen,) = policy.observations
        assert seen["history"].shape == stack.shape
        assert seen["history"].dtype == np.uint8
        assert seen["current"].shape == stack.shape[1:]
        assert client.last_timing["request_bytes"] > 0

    def test_a_client_takes_one_image_encoding(self):
        with pytest.raises(ValueError, match="Pick one image encoding"):
            _websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=1, jpeg_quality=90, h264_crf=12)
