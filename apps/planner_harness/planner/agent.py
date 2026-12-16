"""The planner: a GPT-Policy-style tool-calling agent that turns camera views into the policy's Now/Next commands.

Each rig request is one decision. The planner sees the task, the rig's observation (the last command's outcome, arm
poses, how far an until loop ran) and the current camera views, and replies with one tool call as JSON
({"name": ..., "arguments": {...}}): search the training steps, run the policy for a chunk (`Policy`) or until a
checker answers yes (`PolicyUntil`), look at the last loop's checks (`ShowChecks`), or end (`Done`). Searches return to
the planner within the same decision; a policy call or Done ends it.

The session follows LADDER's GPT-Policy session (github.com/insait-institute/ladder, MIT): a system message with the
guide and the tool schemas, the last few turns as history (older turns' images dropped), and a repair message when a
reply is not one valid tool call.
"""

import base64
import dataclasses
import io
import json

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import search
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import trial_log
from optimist_core import prompt_style

MAX_TOOL_TURNS = 8
# The most check rows ShowChecks returns (the last ones of the loop).
SHOW_CHECKS_MAX_ROWS = 6
JPEG_QUALITY = 92
LABEL_HEIGHT = 30
# The longest side a picture may have before the planner's models scale it down (Claude 4.7 and later).
MAX_IMAGE_EDGE = 2576
ARM_PREFIXES = ("left arm: ", "right arm: ", "both arms: ")
# The planner gets how an until loop went, never the checker's verdicts: they are unreliable, and seeing them made the
# planner defer to the checker instead of looking at the views.
UNTIL_NOTE = (
    "An automatic yes/no checker decided when to stop repeating this command. It often answers wrongly, so the stop "
    "says nothing reliable about the milestone; judge it yourself from the current views."
)
UNTIL_FIELDS = ("tool", "prompt", "view", "until", "fail_if", "completed_chunks", "max_chunks")
_REPAIR = (
    "Your reply was not one valid tool selection: {error}\n{schema}"
    'Reply with ONLY the JSON object {{"name": "...", "arguments": {{...}}}}. No Markdown, no prose.'
)


def is_argus_step(step) -> bool:
    """Whether `step` is written as an Argus step (led by its arm), not a FLORA sentence."""
    return isinstance(step, str) and step.startswith(ARM_PREFIXES)


_VOCABULARY = []


def _argus_vocabulary():
    """The repo's step vocabulary, its verbs widened to every verb that leads a step of the installed Argus index."""
    if not _VOCABULARY:
        vocabulary = prompt_style.load_step_vocabulary()
        verbs = {**search.training_verb_counts(), **vocabulary.verb_counts}
        _VOCABULARY.append(dataclasses.replace(vocabulary, verb_counts=verbs))
    return _VOCABULARY[0]


def step_problems(now, after, mode: str | None = None) -> list[str]:
    """Why `now` and `after` (None for a last step) cannot go to the policy in this step mode: each must be a FLORA
    sentence (`prompt_style.lint_flora_step`) or an Argus step as training wrote them, as the mode allows, and both in
    one style, since training never mixed the two tables in a prompt."""
    mode = mode or _settings.current().steps
    steps = [step for step in (now, after) if step is not None]
    problems = [
        f"Invalid step: {step!r}"
        for step in steps
        if not isinstance(step, str) or any(s in step.lower() for s in ("now:", "next:", "\n"))
    ]
    if problems:
        return problems
    argus = [is_argus_step(step) for step in steps]
    if any(argus) and not all(argus):
        return ["Write Now and Next in one style: both FLORA sentences or both Argus steps (led by the arm)."]
    if argus[0] and mode == "flora":
        return [
            f"FLORA mode: write {now!r} as a FLORA sentence that names the hand in the sentence, not an Argus step."
        ]
    if not argus[0] and mode == "argus":
        return [
            f"Argus mode: write {now!r} as an Argus step led by its arm, e.g. 'left arm: grasp bottle (water bottle)'."
        ]
    for step in steps:
        if argus[0]:
            # A step copied verbatim from the Argus training steps is accepted as is; a new step must pass the rules.
            if not search.is_training_step(step):
                problems += prompt_style.lint_latent_step(step, skip_prompts=(), vocabulary=_argus_vocabulary())
        elif prompt_style.lint_flora_step(step):
            problems.append(f"Invalid FLORA step: {step!r}")
    return problems


def planner_observation(observation: str, settings: _settings.Settings) -> str:
    """The rig's observation (JSON text) as the planner sees it: the until result without the checker's answers, and
    with PolicyUntil turned off, nothing about it at all."""
    state = json.loads(observation)
    if not settings.until:
        state.pop("previous_until_result", None)
        state.pop("until_max_chunks", None)
    until = state.get("previous_until_result")
    if isinstance(until, dict):
        state["previous_until_result"] = {**{k: until[k] for k in UNTIL_FIELDS if k in until}, "note": UNTIL_NOTE}
    return json.dumps(state)


def side_by_side(frames_rgb, gap: int = 4) -> np.ndarray:
    """Frames side by side at their own resolution, never scaled: shorter ones are padded below, and a dark gap
    separates them."""
    frames = [np.asarray(frame, dtype=np.uint8) for frame in frames_rgb]
    height = max(frame.shape[0] for frame in frames)
    width = sum(frame.shape[1] for frame in frames) + gap * (len(frames) - 1)
    canvas = np.full((height, width, 3), 17, np.uint8)
    column = 0
    for frame in frames:
        canvas[: frame.shape[0], column : column + frame.shape[1]] = frame
        column += frame.shape[1] + gap
    return canvas


def jpeg(frame: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def _labelled(picture: np.ndarray, label: str, font) -> np.ndarray:
    """`picture` under a dark band that names it."""
    tile = Image.new("RGB", (picture.shape[1], picture.shape[0] + LABEL_HEIGHT), (17, 21, 27))
    tile.paste(Image.fromarray(picture), (0, LABEL_HEIGHT))
    ImageDraw.Draw(tile).text((8, 5), label, fill=(230, 236, 242), font=font)
    return np.asarray(tile)


def checks_pictures(checks: list[dict]) -> tuple[dict[str, np.ndarray], int]:
    """The checker's views over a PolicyUntil loop's checks, oldest first, at full resolution: one picture per chunk
    (the top, left-wrist and right-wrist views side by side, labelled with the chunk and the until question), or the
    views as separate pictures when that row would be wider than the planner's models take unscaled. The until and
    failure checks after a chunk share their views, so each chunk appears once. Returns the pictures by name and the
    number of chunks shown."""
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    chunks: dict[str, dict] = {}
    for check in checks:
        key = check.get("image") or json.dumps(check.get("images"), sort_keys=True)
        entry = chunks.setdefault(key, {"check": check, "question": None})
        if check.get("role", "until") == "until":
            entry["question"] = check["question"]
            entry["view"] = check.get("view")
    shown = list(chunks.values())[-SHOW_CHECKS_MAX_ROWS:]
    first_number = 1 + max(0, len(chunks) - SHOW_CHECKS_MAX_ROWS)
    pictures = {}
    for number, entry in enumerate(shown, start=first_number):
        check = entry["check"]
        if "images" in check:
            views = {camera: _decode(base64.b64decode(data)) for camera, data in check["images"].items()}
        else:
            views = {"views": _decode(providers.decode_data_url(check["image"]))}
        label = f"after chunk {number}" + (f" (until: {entry['question']})" if entry["question"] else "")
        if entry.get("view"):
            label += f", checker saw the {entry['view'].replace('_', ' ')} camera"
        row = side_by_side(views.values())
        if row.shape[1] <= MAX_IMAGE_EDGE:
            pictures[f"checker views after chunk {number}"] = _labelled(row, label, font)
            continue
        for camera, view in views.items():
            name = camera.replace("_", " ")
            pictures[f"checker {name} view after chunk {number}"] = _labelled(view, f"{label}, {name}", font)
    return pictures, len(shown)


def _decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


class Tools:
    """The planner's tools for one decision. `output` is set by the call that ends the decision."""

    def __init__(self, examples: dict | None = None, checks: list | None = None) -> None:
        self.settings = _settings.current()
        self.tools = guide.active_tools(self.settings, searches=search.installed())
        self.examples = {} if examples is None else examples
        self.trace: list[dict] = []
        self.output: dict | None = None
        # The checker requests since the planner's last decision (the loop that just ended), for ShowChecks.
        self.checks = checks or []
        # Pictures a tool returns, shown with the next planner turn (role -> RGB array).
        self.extra_frames: dict[str, np.ndarray | bytes] = {}

    def execute(self, name: str, args: dict) -> str:
        if name.startswith("Search"):
            message = f"Searching {'Argus' if name == 'SearchArgus' else 'FLORA'} for {args.get('query')!r}"
        else:
            message = f"The {self.settings.planner} planner selected {name}."
        trial_log.report("tool_call", message, tool=name, arguments=args)
        if name not in self.tools or not isinstance(args, dict) or set(args) != set(self.tools[name][1]):
            raise ValueError(f"Invalid arguments for {name}: give exactly {self.tools.get(name, (None, []))[1]}.")
        if name in ("SearchFlora", "SearchArgus"):
            rows = search.search(args["query"], index="argus" if name == "SearchArgus" else "flora")
            self.examples.update({row["id"]: row for row in rows})
            result = json.dumps(rows)
            trial_log.report(
                "search_results", f"{len(rows)} matches. First [{rows[0]['id']}] {rows[0]['text']}", rows=rows
            )
        elif name == "ShowChecks":
            if not self.checks:
                result = (
                    "No checker views since your last decision: no PolicyUntil chunk has run since then (a single "
                    "Policy chunk is not checked)."
                )
            else:
                pictures, count = checks_pictures(self.checks)
                self.extra_frames = pictures
                result = (
                    f"Attached the checker's views after each of the last {count} chunk(s) of your most recent "
                    "PolicyUntil, oldest first: per chunk, its top, left-wrist and right-wrist views side by side "
                    "(or as separate pictures), each named before it. Judge the outcome yourself, then choose the next "
                    "action."
                )
            trial_log.report("show_checks", result)
        elif name == "Done":
            self.output = {"done": True}
            result = "Episode ended."
            trial_log.report("done", result)
        elif name == "ResumeGraph":
            if not isinstance(args["step"], str) or not args["step"].strip():
                raise ValueError("Name the task graph step to resume at, by its id.")
            self.output = {"resume": args["step"].strip()}
            result = f"Handing control back to the task graph at step {self.output['resume']}."
            trial_log.report("resume_graph", result, step=self.output["resume"])
        else:
            result = self._policy_call(name, args)
        self.trace.append({"tool": name, "arguments": args, "result": result})
        return result

    def _policy_call(self, name: str, args: dict) -> str:
        example_id = args["example_id"]
        if not isinstance(example_id, int) or (example_id and example_id not in self.examples):
            raise ValueError("Cite an example ID retrieved in this trial, or use 0 for your own wording.")
        now, after = args["now"], args["next"] or None
        if not isinstance(now, str) or not now.strip():
            raise ValueError("Now must be a nonempty step.")
        problems = step_problems(now, after, self.settings.steps)
        if problems:
            raise ValueError("; ".join(problems))
        if name == "PolicyUntil":
            if args["view"] not in guide.CHECK_VIEWS:
                raise ValueError(f"Name the checker's camera in view: one of {', '.join(guide.CHECK_VIEWS)}.")
            if not isinstance(args["until"], str) or not args["until"].strip():
                raise ValueError("Supply an observable yes/no question in until.")
            if self.settings.fail_check and (not isinstance(args.get("fail_if"), str) or not args["fail_if"].strip()):
                raise ValueError("Supply an observable yes/no failure question in fail_if.")
        sent_next = None if self.settings.now_only else after
        self.output = {
            "now": now,
            "next": sent_next,
            "example_id": example_id,
            "prompt": prompt_style.now_next_prompt(now, sent_next),
        }
        if self.settings.now_only:
            # The policy gets the Now step alone; the planner's Next is kept for the logs.
            self.output["planned_next"] = after
        result = "Policy request prepared. Inspect the next camera observation for the outcome."
        if name == "PolicyUntil":
            self.output["view"] = args["view"]
            self.output["until"] = args["until"].strip()
            if self.settings.fail_check:
                self.output["fail_if"] = args["fail_if"].strip()
            result = (
                f"Requested the same command until ({args['view'].replace('_', ' ')} camera): {self.output['until']}"
            )
            trial_log.report("until_question", result, view=args["view"], fail_if=self.output.get("fail_if"))
        row = self.examples.get(example_id)
        source = "Planner-written step"
        if row is not None:
            # Keep a cited example in the recent list seen at the next decision.
            self.examples[example_id] = self.examples.pop(example_id)
            source = f"Selected [{example_id}] {row['text']}"
        trial_log.report(
            "policy_prompt", f"{source}\n  Now   {now}\n  Next  {after or '(final subtask)'}", example=row,
            prompt=self.output["prompt"],
        )  # fmt: skip
        return result


# =============================================================================
# The session


def _tool_functions(tools: dict) -> list[dict]:
    functions = []
    for name, (description, fields) in tools.items():
        properties = {field: {"type": "integer" if field == "example_id" else "string"} for field in fields}
        if "view" in properties:
            properties["view"]["enum"] = list(guide.CHECK_VIEWS)
        parameters = {"type": "object", "properties": properties, "required": fields, "additionalProperties": False}
        functions.append({"name": name, "description": description, "parameters": parameters})
    return functions


def _output_schema(functions: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": [f["name"] for f in functions]},
            "arguments": {"anyOf": [f["parameters"] for f in functions]},
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }


def _jpeg_url(image: np.ndarray | bytes) -> str:
    """A picture as a data URL: JPEG bytes as they came (no second compression), an array encoded once."""
    data = image if isinstance(image, bytes) else jpeg(image)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def _text_only(content: list[dict]) -> list[dict]:
    return [item for item in content if item.get("type") == "text" and not item["text"].startswith("camera: ")]


class Planner:
    """One episode's planner: a fresh transcript on the current settings."""

    HISTORY_TURNS = 6
    REPAIR_ATTEMPTS = 2

    def __init__(self) -> None:
        self.settings = _settings.current()
        self.functions = _tool_functions(guide.active_tools(self.settings, searches=search.installed()))
        self.schema = _output_schema(self.functions)
        self.instructions = guide.system_guide(self.settings)
        self.turns: list[dict] = []
        # A model that takes few images per request (`max_images`) sees its history turns as text; others keep the last
        # turn's images too.
        self.max_images = providers.get(self.settings.planner).max_images
        self.history_image_turns = 0 if self.max_images <= 4 else 1

    def _messages(self, content: list[dict]) -> list[dict]:
        catalog = json.dumps(self.functions, ensure_ascii=False)
        messages = [{"role": "system", "content": f"{self.instructions}\n\nTool schemas:\n{catalog}"}]
        history = self.turns[-self.HISTORY_TURNS :]
        for index, entry in enumerate(history):
            older = len(history) - index > self.history_image_turns
            messages.append({"role": "user", "content": _text_only(entry["content"]) if older else entry["content"]})
            messages.append({"role": "assistant", "content": entry["reply"]})
        messages.append({"role": "user", "content": content})
        return messages

    def _complete(self, messages: list[dict]) -> dict:
        settings = self.settings
        messages = [dict(m) for m in messages]
        messages[0]["content"] += (
            "\n\n" + guide.model_context(settings) + '\n\nReturn exactly {"name":"ToolName","arguments":{...}}. Put '
            "the named fields directly inside arguments."
        )
        return providers.chat(settings.planner, messages, self.schema, effort=settings.planner_effort, role="planner")

    def decide(self, observation: str, frames: dict[str, np.ndarray | bytes]) -> dict:
        """One tool selection: {"name", "arguments"}, repaired up to REPAIR_ATTEMPTS times. `frames` are the cameras'
        pictures (JPEG bytes or arrays) and any tool's pictures, each named before it."""
        content: list[dict] = [{"type": "text", "text": observation}]
        for name, frame in frames.items():
            kind = "camera" if name in ("top", "left_wrist", "right_wrist", "previous_top") else "picture"
            content.append({"type": "text", "text": f"{kind}: {name}"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_url(frame)}})
        messages = self._messages(content)
        error = ""
        for _ in range(self.REPAIR_ATTEMPTS + 1):
            reply = ""
            try:
                decision = self._complete(messages)
                reply = json.dumps(decision)
                names = [f["name"] for f in self.functions]
                if decision.get("name") not in names or not isinstance(decision.get("arguments"), dict):
                    raise ValueError(f"name must be one of {names} and arguments an object")
            except ValueError as problem:
                error = str(problem)
                reply = reply or "(no JSON object)"
                schema = next((f for f in self.functions if f'"{f["name"]}"' in reply), None)
                named = f"The schema of {schema['name']} is:\n{json.dumps(schema)}\n" if schema else ""
                messages = [
                    *messages,
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": _REPAIR.format(error=error, schema=named)},
                ]
                continue
            self.turns = ([*self.turns, {"content": content, "reply": reply}])[-self.HISTORY_TURNS :]
            return {"name": decision["name"], "arguments": decision["arguments"]}
        raise RuntimeError(f"The planner never produced a valid tool selection: {error}")


def decide(
    planner: Planner, request: dict, previous: str = "", examples: dict | None = None, checks: list | None = None
) -> dict:
    """The planner's decision for one rig request ({episode, task, observation, images}): the policy command to run
    ({now, next, prompt, example_id[, view, until, fail_if]}) or {"done": True}, with the tool trace."""
    tools = Tools(examples, checks)
    feedback = previous or "First decision for this episode."
    observation = request["task"] + "\n" + planner_observation(request["observation"], tools.settings)
    if tools.examples:
        recent = list(tools.examples.values())[-12:]
        observation += "\nReusable step examples from this trial: " + json.dumps(recent, ensure_ascii=False)
    frames: dict[str, np.ndarray | bytes] = {role: base64.b64decode(data) for role, data in request["images"].items()}
    for _ in range(MAX_TOOL_TURNS):
        turn_frames = dict(frames)
        if tools.extra_frames:
            if len(turn_frames) + len(tools.extra_frames) > planner.max_images:
                # The checker views stand in for the previous top view on a model that takes few images.
                turn_frames.pop("previous_top", None)
            room = max(1, planner.max_images - len(turn_frames))
            turn_frames.update(list(tools.extra_frames.items())[-room:])
            tools.extra_frames = {}
        try:
            selection = planner.decide(observation + "\n" + feedback, turn_frames)
            feedback = tools.execute(selection["name"], selection["arguments"])
        except (ValueError, KeyError) as error:
            feedback = f"Tool error: {error}"
            tools.trace.append({"error": feedback})
            trial_log.report("tool_retry", feedback)
        if tools.output is not None:
            return {**tools.output, "trace": tools.trace}
    raise RuntimeError(f"The planner exhausted its tool turns: {tools.trace}")
