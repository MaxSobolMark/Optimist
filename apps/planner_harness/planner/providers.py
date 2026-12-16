"""The models behind the planner and the checker, and how to add new ones.

Every model the harness can use is a named entry in the model catalog (`models.json`, `load_catalog`):

    {"models": {
        "claude-opus": {"kind": "claude_cli", "model": "claude-opus-5-5"},
        "my-vlm":      {"kind": "openai_compatible", "model": "qwen3-vl", "base_urls": ["http://gpu-box:8000"],
                        "api_key_env": "MY_VLM_KEY", "max_images": 4},
        "custom":      {"kind": "python", "factory": "my_lab.vlm:make_provider", "anything": "passed to it"}
    }}

The planner and the checker each name a catalog entry. An entry's `kind` picks a provider class from the
registry; the remaining fields configure it. To add a model of a known kind, add an entry. To add a new kind of
provider, subclass `Provider` (implement `ask`) and either decorate it with `@register("my_kind")` in a module the
harness imports, or point a `"kind": "python"` entry's `factory` at a function returning an instance.

Built-in kinds:
- `claude_cli`: Claude Code's print mode on the operator's own Claude login; images are files the model opens with its
  read-only file reader, `--json-schema` holds the reply.
- `codex_cli`: `codex exec` on the operator's ChatGPT login, images attached, `--output-schema` for the reply.
- `agy_cli`: the Antigravity CLI's print mode, images as files in its working directory.
- `openai_compatible`: any OpenAI-style chat-completions server (vLLM, SGLang, a lab endpoint, the OpenAI API);
  requests rotate over its base URLs, images go inline.
- `anthropic_api`: the Anthropic Messages API with an API key (`ANTHROPIC_API_KEY` by default).
- `scripted`: no model; fixed answers, for offline trials and tests.

Every turn writes its exact prompt, attachments, raw output and status into the current request's directory
(`trial_log`), and its token usage into the trial's usage.jsonl.
"""

import base64
import contextlib
import http.client
import importlib
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse

import cv2
import numpy as np

from apps.planner_harness import config as _config
from apps.planner_harness.planner import trial_log

TURN_TIMEOUT_S = 300
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


# =============================================================================
# Shared helpers


def data_url(data: bytes, name: str = "frame.jpg") -> str:
    kind = {".png": "png", ".webp": "webp"}.get(pathlib.Path(name).suffix.lower(), "jpeg")
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def decode_data_url(url: str) -> bytes:
    header, encoded = url.split(",", 1)
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("Expected an inline base64 image.")
    return base64.b64decode(encoded, validate=True)


def json_object(text: str) -> dict:
    """The last JSON object in a model's reply text (a reply in a code fence or with prose around it parses too)."""
    decoder, objects, index = json.JSONDecoder(), [], 0
    while (start := text.find("{", index)) >= 0:
        try:
            value, index = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        objects.append(value)
    if not objects:
        raise ValueError(f"The reply holds no JSON object: {text[:300]!r}")
    return objects[-1]


def _schema_instruction(schema: dict) -> str:
    return "Reply with only the JSON object, matching this JSON schema: " + json.dumps(schema)


# =============================================================================
# The provider interface and registry


class Provider:
    """One model. Subclasses implement `ask`; `chat` (a multi-turn transcript) has a default that flattens the
    transcript into one prompt with its images attached in order, which suits any provider that takes a prompt and
    files. A provider that speaks chat messages natively (an endpoint) overrides `chat`.

    `fields` holds the catalog entry (minus `kind`); `name` is the entry's name. Every entry may set `model` (the
    provider's model id, default the entry name), `label` (how the console lists it), `max_images` and `efforts`
    (overriding the provider's own)."""

    # Whether the provider takes `effort` (the console offers an effort picker only then).
    efforts: tuple[str, ...] = ()
    # The most images one request should carry; the planner drops older turns' images beyond it.
    max_images: int = 16

    def __init__(self, name: str, **fields) -> None:
        self.name = name
        self.model = fields.pop("model", name)
        self.label = fields.pop("label", f"{name} ({self.model})")
        if "max_images" in fields:
            self.max_images = int(fields.pop("max_images"))
        if "efforts" in fields:
            self.efforts = tuple(fields.pop("efforts"))
        self.options = fields

    def describe(self) -> dict:
        return {"name": self.name, "label": self.label, "model": self.model, "efforts": list(self.efforts)}

    def setup(self) -> None:
        """Called once before a trial that uses this model (open a tunnel, check a login). Raise if it cannot serve."""

    def ask(
        self, prompt: str, schema: dict, images: list[pathlib.Path], *, effort: str, role: str, artifacts: pathlib.Path
    ) -> dict:
        """One turn: `prompt` (it refers to the images as [attached frame N], in order) answered as a JSON object that
        matches `schema`. Write whatever helps debugging into `artifacts` (a directory kept with the trial)."""
        raise NotImplementedError

    def chat(self, messages: list[dict], schema: dict, *, effort: str, role: str, artifacts: pathlib.Path) -> dict:
        """A transcript (OpenAI message format, images as image_url data URLs) answered as a JSON object."""
        with tempfile.TemporaryDirectory() as directory:
            images, transcript = [], []
            for message in messages:
                content = message["content"]
                parts = []
                for item in [{"type": "text", "text": content}] if isinstance(content, str) else content:
                    if item["type"] == "text":
                        parts.append(item["text"])
                    else:
                        path = pathlib.Path(directory) / f"frame_{len(images) + 1}.jpg"
                        path.write_bytes(decode_data_url(item["image_url"]["url"]))
                        images.append(path)
                        parts.append(f"[attached frame {len(images)}]")
                transcript.append({"role": message["role"], "content": parts})
            prompt = "Answer the last request in this transcript, keeping its exact output protocol.\n" + json.dumps(
                transcript
            )
            return self.ask(prompt, schema, images, effort=effort, role=role, artifacts=artifacts)


PROVIDER_KINDS: dict[str, type[Provider]] = {}


def register(kind: str):
    """Class decorator: make a Provider subclass available to catalog entries as `"kind": kind`."""

    def decorate(cls: type[Provider]) -> type[Provider]:
        PROVIDER_KINDS[kind] = cls
        return cls

    return decorate


# =============================================================================
# Built-in providers


class _FileImageCli(Provider):
    """A CLI that reads images as files in its working directory."""

    def _stage(self, prompt: str, images: list[pathlib.Path], root: pathlib.Path) -> str:
        names = []
        for number, image in enumerate(images, start=1):
            name = f"frame_{number}{pathlib.Path(image).suffix or '.jpg'}"
            if pathlib.Path(image).resolve() != (root / name).resolve():
                shutil.copyfile(image, root / name)
            names.append(name)
        if not names:
            return prompt
        return prompt + (
            "\n\nThe attached frames are the image files " + ", ".join(names) + " in your working directory, in order "
            "([attached frame N] is frame_N). Open every one with your file reader before you answer."
        )


@register("claude_cli")
class ClaudeCli(_FileImageCli):
    """Claude Code print mode on the account's own login. API-key variables are removed so a turn is billed to the
    login. The turn ignores every settings file, plugin, hook and MCP server of the account and may only read files."""

    efforts = ("low", "medium", "high", "xhigh", "max")

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        binary = self.options.get("binary") or _config.claude_binary()
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            prompt = self._stage(prompt, images, root)
            (artifacts / "prompt.txt").write_text(prompt)
            command = [
                binary, "-p", "--restricted", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
                "--no-session-persistence", "--model", self.model, "--effort", effort, "--tools", "Read",
                "--allowedTools", "Read", "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(schema),
            ]  # fmt: skip
            process = subprocess.run(
                command,
                input=prompt.encode(),
                cwd=root,
                env=env,
                capture_output=True,
                timeout=TURN_TIMEOUT_S,
                check=False,
            )
        (artifacts / "stdout.log").write_bytes(process.stdout)
        (artifacts / "stderr.log").write_bytes(process.stderr)
        events = [
            json.loads(line) for line in process.stdout.decode(errors="replace").splitlines() if line.startswith("{")
        ]
        parts = [part for event in events if event.get("type") == "assistant" for part in event["message"]["content"]]
        thinking = "\n\n".join(p["thinking"] for p in parts if p.get("type") == "thinking" and p.get("thinking"))
        thinking = thinking or "\n\n".join(
            p["text"] for p in parts if p.get("type") == "text" and p.get("text", "").strip()
        )
        if thinking:
            (artifacts / "thinking.txt").write_text(thinking)
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None or result.get("is_error") or result.get("structured_output") is None:
            detail = (result or {}).get("result") or process.stderr.decode(errors="replace")[-1500:]
            raise RuntimeError(f"claude {self.model} turn failed ({process.returncode}): {detail}")
        tokens = result.get("usage") or {}
        trial_log.record_usage(
            self.name, self.model, role, effort=effort, input_tokens=tokens.get("input_tokens"),
            cache_write_tokens=tokens.get("cache_creation_input_tokens"),
            cached_input_tokens=tokens.get("cache_read_input_tokens"), output_tokens=tokens.get("output_tokens"),
            cost_usd=result.get("total_cost_usd"),
        )  # fmt: skip
        return result["structured_output"]


@register("codex_cli")
class CodexCli(Provider):
    """`codex exec` on the account's ChatGPT login, read-only with no shell."""

    efforts = EFFORTS

    def setup(self):
        login = subprocess.run(
            ["codex", "login", "status"], text=True, capture_output=True, check=False, env=self._env()
        )
        if "Logged in using ChatGPT" not in login.stdout + login.stderr:
            raise RuntimeError("Codex is not logged in with ChatGPT on this account: run `codex login`.")

    @staticmethod
    def _env() -> dict:
        return {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")}

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        (artifacts / "prompt.txt").write_text(prompt)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            spec, answer = root / "schema.json", root / "answer.json"
            spec.write_text(json.dumps(schema))
            command = [
                "codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "--disable",
                "shell_tool", "-s", "read-only", "-m", self.model, "--output-schema", str(spec), "-o", str(answer),
                "--json", "-c", f"model_reasoning_effort={effort}",
            ]  # fmt: skip
            if effort != "none":
                command += ["-c", "model_reasoning_summary=detailed"]
            for image in images:
                command += ["-i", str(pathlib.Path(image).resolve(strict=True))]
            with (artifacts / "stdout.log").open("wb") as stdout, (artifacts / "stderr.log").open("wb") as stderr:
                process = subprocess.run(
                    [*command, "-"], cwd=root, env=self._env(), input=prompt.encode(), stdout=stdout, stderr=stderr,
                    timeout=TURN_TIMEOUT_S, check=False,
                )  # fmt: skip
            events = []
            for line in (artifacts / "stdout.log").read_text(errors="replace").splitlines():
                if line.startswith("{"):
                    with contextlib.suppress(json.JSONDecodeError):
                        events.append(json.loads(line))
            thinking = "\n\n".join(
                (event.get("item") or {}).get("text", "")
                for event in events
                if event.get("type") == "item.completed" and (event.get("item") or {}).get("type") == "reasoning"
            ).strip()
            if thinking:
                (artifacts / "thinking.txt").write_text(thinking)
            for event in events:
                if event.get("type") == "turn.completed":
                    tokens = event.get("usage") or {}
                    trial_log.record_usage(
                        self.name, self.model, role, effort=effort, input_tokens=tokens.get("input_tokens"),
                        cached_input_tokens=tokens.get("cached_input_tokens"),
                        output_tokens=tokens.get("output_tokens"), reasoning_tokens=tokens.get("reasoning_output_tokens"),
                    )  # fmt: skip
            if process.returncode or not answer.exists():
                tail = (artifacts / "stderr.log").read_bytes()[-800:] + (artifacts / "stdout.log").read_bytes()[-800:]
                raise RuntimeError(
                    f"codex {self.model} turn failed ({process.returncode}): {tail.decode(errors='replace')}"
                )
            return json.loads(answer.read_bytes())


@register("agy_cli")
class AgyCli(_FileImageCli):
    """The Antigravity CLI's print mode."""

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            prompt = self._stage(prompt, images, root) + "\n" + _schema_instruction(schema)
            (artifacts / "prompt.txt").write_text(prompt)
            spec = root / "schema.json"
            spec.write_text(json.dumps(schema))
            binary = self.options.get("binary", "agy")
            command = [binary, "--model", self.model, "--output-format", "stream-json", "--print-timeout", "240s",
                       "--json-schema", str(spec), "-p=" + prompt]  # fmt: skip
            process = subprocess.run(command, cwd=root, capture_output=True, timeout=TURN_TIMEOUT_S, check=False)
        (artifacts / "stdout.log").write_bytes(process.stdout)
        (artifacts / "stderr.log").write_bytes(process.stderr)
        events = [
            json.loads(line) for line in process.stdout.decode(errors="replace").splitlines() if line.startswith("{")
        ]
        result = next((e["result"] for e in reversed(events) if e.get("event") == "result"), None)
        if result is None or result.get("status") != "SUCCESS":
            detail = (result or {}).get("error") or process.stderr.decode(errors="replace")[-1500:]
            raise RuntimeError(f"agy {self.model} turn failed ({process.returncode}): {detail}")
        tokens = result.get("usage") or {}
        trial_log.record_usage(
            self.name, self.model, role, input_tokens=tokens.get("input_tokens"),
            cached_input_tokens=tokens.get("cache_read_tokens"), output_tokens=tokens.get("output_tokens"),
            reasoning_tokens=tokens.get("thinking_tokens"),
        )  # fmt: skip
        return json_object(result["response"])


class _HttpJson:
    """A small JSON-over-HTTP client (no third-party dependency)."""

    @staticmethod
    def call(url: str, method: str, body: dict | None, headers: dict, timeout_s: float) -> dict:
        parts = urllib.parse.urlsplit(url)
        connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        connection = connection_class(parts.hostname, parts.port, timeout=timeout_s)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        try:
            connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
            response = connection.getresponse()
            raw = response.read()
        finally:
            connection.close()
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}: {raw[:400].decode(errors='replace')}")
        return json.loads(raw)


def _api_key(options: dict, default_env: str | None = None) -> str | None:
    env = options.get("api_key_env", default_env)
    if env and os.environ.get(env):
        return os.environ[env]
    if options.get("api_key_file"):
        path = pathlib.Path(options["api_key_file"]).expanduser()
        if path.is_file():
            return path.read_text().strip()
    return None


@register("openai_compatible")
class OpenAICompatible(Provider):
    """An OpenAI-style chat-completions server. Fields: `base_urls` (rotated per request; each up to the version
    prefix, e.g. http://host:8000 or https://api.openai.com), `api_key_env` / `api_key_file`, `max_tokens`,
    `reasoning_effort` (sent as chat_template_kwargs, for vLLM-served reasoning models), `json_schema` (ask the server
    for schema-constrained output; default true), `serial` (one request at a time), `setup_command`, `timeout_s`,
    `max_image_side` (pixels: larger images are downscaled to it on their long side before sending, for servers
    that bound the image tokens of a request)."""

    max_images = 8

    def __init__(self, name, **fields):
        super().__init__(name, **fields)
        urls = self.options.get("base_urls") or []
        if not urls:
            raise ValueError(f"Model {name}: an openai_compatible entry needs base_urls.")
        self._urls = itertools.cycle(urls)
        self._lock = threading.Lock() if self.options.get("serial") else contextlib.nullcontext()

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        key = _api_key(self.options)
        if key:
            headers["Authorization"] = "Bearer " + key
        return headers

    def setup(self):
        if self.options.get("setup_command"):
            subprocess.run(os.path.expanduser(self.options["setup_command"]), shell=True, check=True)
        base = self.options["base_urls"][0].rstrip("/")
        models = _HttpJson.call(base + "/v1/models", "GET", None, self._headers(), 30.0)
        if not any(entry.get("id") == self.model for entry in models.get("data", [])):
            raise RuntimeError(f"{base} does not serve {self.model}.")

    def chat(self, messages, schema, *, effort, role, artifacts):
        messages = _limit_images(messages, self.max_images)
        if self.options.get("max_image_side"):
            messages = _shrink_images(messages, int(self.options["max_image_side"]))
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(self.options.get("max_tokens", 2048)),
        }
        if self.options.get("reasoning_effort"):
            body["chat_template_kwargs"] = {"reasoning_effort": self.options["reasoning_effort"]}
        if self.options.get("temperature") is not None:
            body["temperature"] = self.options["temperature"]
        if self.options.get("json_schema", True):
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        base = next(self._urls).rstrip("/")
        trial_log.save_json(artifacts / "request.json", {**body, "base_url": base})
        with self._lock:
            response = _HttpJson.call(base + "/v1/chat/completions", "POST", body, self._headers(),
                                      float(self.options.get("timeout_s", 60)))  # fmt: skip
        trial_log.save_json(artifacts / "response.json", response)
        tokens = response.get("usage") or {}
        trial_log.record_usage(
            self.name, self.model, role, input_tokens=tokens.get("prompt_tokens"),
            output_tokens=tokens.get("completion_tokens"),
            reasoning_tokens=(tokens.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        )  # fmt: skip
        text = response["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{self.name} returned an empty completion.")
        return json_object(text)

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        content: list[dict] = [
            {"type": "text", "text": prompt},
            *(
                {"type": "image_url", "image_url": {"url": data_url(pathlib.Path(image).read_bytes(), str(image))}}
                for image in images
            ),
        ]
        content.append({"type": "text", "text": _schema_instruction(schema)})
        return self.chat([{"role": "user", "content": content}], schema, effort=effort, role=role, artifacts=artifacts)


@register("anthropic_api")
class AnthropicApi(Provider):
    """The Anthropic Messages API with an API key. Fields: `api_key_env` (default ANTHROPIC_API_KEY) or
    `api_key_file`, `max_tokens`, `base_url`. The reply is held to the schema through a forced tool call."""

    efforts = ("low", "medium", "high")

    def chat(self, messages, schema, *, effort, role, artifacts):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str))
        converted = []
        for message in messages:
            if message["role"] == "system":
                continue
            content = message["content"]
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else []
            for item in [] if isinstance(content, str) else content:
                if item["type"] == "text":
                    parts.append({"type": "text", "text": item["text"]})
                else:
                    header, encoded = item["image_url"]["url"].split(",", 1)
                    media = header.removeprefix("data:").removesuffix(";base64")
                    parts.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": encoded}})
            converted.append({"role": message["role"], "content": parts})
        body = {
            "model": self.model,
            "max_tokens": int(self.options.get("max_tokens", 4096)),
            "messages": _limit_images_anthropic(converted, self.max_images),
            "tools": [{"name": "reply", "description": "Give the reply.", "input_schema": schema}],
            "tool_choice": {"type": "tool", "name": "reply"},
        }
        if system:
            body["system"] = system
        key = _api_key(self.options, "ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(f"Model {self.name}: set {self.options.get('api_key_env', 'ANTHROPIC_API_KEY')}.")
        headers = {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}
        base = self.options.get("base_url", "https://api.anthropic.com").rstrip("/")
        trial_log.save_json(artifacts / "request.json", body)
        response = _HttpJson.call(
            base + "/v1/messages", "POST", body, headers, float(self.options.get("timeout_s", 120))
        )
        trial_log.save_json(artifacts / "response.json", response)
        tokens = response.get("usage") or {}
        trial_log.record_usage(
            self.name, self.model, role, input_tokens=tokens.get("input_tokens"),
            output_tokens=tokens.get("output_tokens"), cached_input_tokens=tokens.get("cache_read_input_tokens"),
        )  # fmt: skip
        reply = next((part["input"] for part in response.get("content", []) if part.get("type") == "tool_use"), None)
        if reply is None:
            raise ValueError(f"{self.name} returned no reply tool call.")
        return reply

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        content: list[dict] = [
            {"type": "text", "text": prompt},
            *(
                {"type": "image_url", "image_url": {"url": data_url(pathlib.Path(image).read_bytes(), str(image))}}
                for image in images
            ),
        ]
        return self.chat([{"role": "user", "content": content}], schema, effort=effort, role=role, artifacts=artifacts)


@register("scripted")
class Scripted(Provider):
    """No model: fixed answers, for trying the harness offline and for tests.

    As the planner it runs `steps` in order ([now, next] pairs; the first as a PolicyUntil loop when PolicyUntil is
    offered, the others as single Policy chunks), then Done. As the checker it answers "no" to the first
    `until_after - 1` questions of a loop and "yes" to the next, and "no" to failure questions."""

    DEFAULT_STEPS = (
        ["Grasp the near edge of the towel with the left hand.", "Fold the towel in half with both hands."],
        ["Fold the towel in half with both hands.", ""],
    )

    def __init__(self, name, **fields):
        super().__init__(name, **fields)
        self.steps = [list(step) for step in self.options.get("steps", self.DEFAULT_STEPS)]
        self.until_after = int(self.options.get("until_after", 2))
        self._lock = threading.Lock()
        self._decisions = 0
        self._checks = 0

    def chat(self, messages, schema, *, effort, role, artifacts):
        names = schema["properties"]["name"]["enum"]
        with self._lock:
            index, self._decisions = self._decisions, self._decisions + 1
        if index >= len(self.steps):
            return {"name": "Done", "arguments": {}}
        now, after = self.steps[index]
        arguments = {"now": now, "next": after, "example_id": 0}
        if index == 0 and "PolicyUntil" in names:
            fields = next(f for f in schema["properties"]["arguments"]["anyOf"] if "until" in f["properties"])
            arguments["view"] = "left_wrist"
            arguments["until"] = "Are the gripper's fingers closed on the towel's edge?"
            if "fail_if" in fields["properties"]:
                arguments["fail_if"] = "Has the towel fallen off the table?"
            return {"name": "PolicyUntil", "arguments": arguments}
        return {"name": "Policy", "arguments": arguments}

    def ask(self, prompt, schema, images, *, effort, role, artifacts):
        properties = schema.get("properties", {})
        if "answer" in properties:
            if "failure" in prompt.lower() or "fallen" in prompt.lower():
                return {"answer": "no"}
            with self._lock:
                self._checks += 1
                checks = self._checks
            return {"answer": "yes" if checks % self.until_after == 0 else "no"}
        raise ValueError(f"The scripted provider has no answer for schema {sorted(properties)}.")


def _limit_images(messages: list[dict], max_images: int) -> list[dict]:
    """Drop the oldest images beyond `max_images` (the newest observation keeps its views)."""
    positions = [
        (m, p)
        for m, message in enumerate(messages)
        if isinstance(message["content"], list)
        for p, part in enumerate(message["content"])
        if part.get("type") == "image_url"
    ]
    drop = set(positions[: max(0, len(positions) - max_images)])
    if not drop:
        return messages
    return [
        {**message, "content": [part for p, part in enumerate(message["content"]) if (m, p) not in drop]}
        if isinstance(message["content"], list)
        else message
        for m, message in enumerate(messages)
    ]


def _shrink_images(messages: list[dict], max_side: int) -> list[dict]:
    """The transcript with every image whose long side exceeds `max_side` pixels downscaled to it (aspect kept)."""

    def shrink(part: dict) -> dict:
        if part.get("type") != "image_url":
            return part
        image = cv2.imdecode(np.frombuffer(decode_data_url(part["image_url"]["url"]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("An image in the transcript does not decode.")
        height, width = image.shape[:2]
        scale = max_side / max(height, width)
        if scale >= 1.0:
            return part
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        ok, encoded = cv2.imencode(".jpg", cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                                   [cv2.IMWRITE_JPEG_QUALITY, 90])  # fmt: skip
        assert ok
        return {**part, "image_url": {**part["image_url"], "url": data_url(encoded.tobytes())}}

    return [
        {**message, "content": [shrink(part) for part in message["content"]]}
        if isinstance(message["content"], list)
        else message
        for message in messages
    ]


def _limit_images_anthropic(messages: list[dict], max_images: int) -> list[dict]:
    as_openai = [
        {**m, "content": [{**p, "type": "image_url"} if p["type"] == "image" else p for p in m["content"]]}
        for m in messages
    ]
    kept = _limit_images(as_openai, max_images)
    return [
        {**m, "content": [{**p, "type": "image"} if p["type"] == "image_url" else p for p in m["content"]]}
        for m in kept
    ]


# =============================================================================
# The catalog


_catalog: dict[str, Provider] = {}
# The catalog's default models by role (planner, checker), from its "defaults".
_defaults: dict[str, str] = {}


def _build(name: str, entry: dict) -> Provider:
    fields = dict(entry)
    kind = fields.pop("kind", None)
    if kind == "python":
        module_name, _, attribute = fields.pop("factory").partition(":")
        provider = getattr(importlib.import_module(module_name), attribute)(name, **fields)
        if not isinstance(provider, Provider):
            raise TypeError(f"Model {name}: the factory must return a Provider, got {type(provider).__name__}.")
        return provider
    if kind not in PROVIDER_KINDS:
        raise ValueError(f"Model {name}: unknown kind {kind!r} (known: {sorted(PROVIDER_KINDS)}, or python).")
    return PROVIDER_KINDS[kind](name, **fields)


def local_catalog_path(path: pathlib.Path) -> pathlib.Path:
    """The catalog's local additions beside it (`models.local.json` for `models.json`), kept out of version control for
    models only this computer reaches, such as a lab's own servers."""
    return path.with_name(path.stem + ".local.json")


def load_catalog(path: pathlib.Path) -> dict[str, Provider]:
    """Read the model catalog: {"models": {name: {"kind": ..., ...}}}, with the models and defaults of its local
    additions (`local_catalog_path`) when that file exists. Entries starting with "_" are comments."""
    path = pathlib.Path(path).expanduser()
    spec = json.loads(path.read_text())
    local_path = local_catalog_path(path)
    if local_path.exists():
        local = json.loads(local_path.read_text())
        spec = {
            **spec,
            "provider_modules": [*spec.get("provider_modules", []), *local.get("provider_modules", [])],
            "models": {**spec["models"], **local.get("models", {})},
            "defaults": {**spec.get("defaults", {}), **local.get("defaults", {})},
        }
    for module in spec.get("provider_modules", []):
        # Modules that register extra provider kinds with @register.
        importlib.import_module(module)
    _catalog.clear()
    for name, entry in spec["models"].items():
        if not name.startswith("_"):
            _catalog[name] = _build(name, entry)
    _defaults.clear()
    _defaults.update({role: name for role, name in spec.get("defaults", {}).items() if not role.startswith("_")})
    return dict(_catalog)


def defaults() -> dict[str, str]:
    return dict(_defaults)


def set_catalog(models: dict[str, Provider]) -> None:
    """Replace the catalog (tests, or a program that builds providers itself)."""
    _catalog.clear()
    _catalog.update(models)


def catalog() -> dict[str, Provider]:
    return dict(_catalog)


def get(name: str) -> Provider:
    if name not in _catalog:
        raise ValueError(f"No model named {name!r} in the model catalog (known: {sorted(_catalog)}).")
    return _catalog[name]


# =============================================================================
# One logged turn on any catalog model


def _turn(name: str, role: str, effort: str, call) -> dict:
    provider = get(name)
    log = trial_log.current_request.get()
    with tempfile.TemporaryDirectory() as tmp:
        artifacts = log.start_turn(name) if log else pathlib.Path(tmp)
        status: dict = {"model": name, "provider": type(provider).__name__, "effort": effort, "role": role}
        trial_log.report(f"{role}_start", f"{name} {role} turn")
        started = time.monotonic()
        try:
            reply = call(provider, artifacts)
            (artifacts / "reply.json").write_text(json.dumps(reply))
            return reply
        except Exception as error:
            status["error"] = f"{type(error).__name__}: {error}"
            trial_log.report(f"{role}_error", f"{name}: {status['error']}")
            raise
        finally:
            status["elapsed_s"] = round(time.monotonic() - started, 3)
            trial_log.save_json(artifacts / "status.json", status)


def ask(name: str, prompt: str, schema: dict, images=(), *, effort: str = "low", role: str = "planner") -> dict:
    """One turn on catalog model `name`; images are files referred to in the prompt as [attached frame N]."""
    images = [pathlib.Path(image) for image in images]

    def call(provider: Provider, artifacts: pathlib.Path) -> dict:
        for number, image in enumerate(images, start=1):
            shutil.copyfile(image, artifacts / f"attachment-{number:02d}{image.suffix or '.jpg'}")
        return provider.ask(prompt, schema, images, effort=effort, role=role, artifacts=artifacts)

    return _turn(name, role, effort, call)


def chat(name: str, messages: list[dict], schema: dict, *, effort: str = "low", role: str = "planner") -> dict:
    """A transcript turn on catalog model `name`."""
    return _turn(name, role, effort, lambda provider, artifacts: provider.chat(messages, schema, effort=effort, role=role,
                                                                                artifacts=artifacts))  # fmt: skip


YES_NO_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
    "additionalProperties": False,
}


def yes_no(name: str, layout: str, image: bytes | dict[str, bytes], question: str, *, role: str = "checker") -> dict:
    """A yes/no question about one picture, or about several named pictures ({name: JPEG}, attached separately in
    order, so each keeps its resolution): {answer: yes|no|uncertain, model}."""
    pictures = image if isinstance(image, dict) else {"": image}
    with tempfile.TemporaryDirectory() as tmp:
        views = []
        for number, data in enumerate(pictures.values(), start=1):
            views.append(pathlib.Path(tmp) / f"view_{number}.jpg")
            views[-1].write_bytes(data)
        if len(pictures) == 1 and "" in pictures:
            where = "The picture is [attached frame 1]."
        else:
            where = (
                ("The picture is " if len(pictures) == 1 else "The pictures are ")
                + ", ".join(
                    f"[attached frame {number}] ({label.replace('_', ' ')} camera)"
                    for number, label in enumerate(pictures, start=1)
                )
                + "."
            )
        prompt = f"{layout} {where}\nQuestion: {question}\nAnswer yes or no."
        reply = ask(name, prompt, YES_NO_SCHEMA, views, effort="low", role=role)
    answer = str(reply.get("answer", "")).strip().lower().rstrip(".!")
    return {"answer": answer if answer in ("yes", "no") else "uncertain", "model": name}
