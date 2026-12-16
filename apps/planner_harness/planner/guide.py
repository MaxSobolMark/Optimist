"""Everything the planner is told: the system guide, its tools' descriptions and the model-use context (FLORA.md),
assembled from the rig's description and the current settings.

The rig fills in three things (`configure`): the robot's name ("YAM", "xArm 7 pair"), a paragraph on what its
client sends the planner, and what the checker is told about each camera's pictures. The rest is the Now/Next contract of the served checkpoints and does not change by rig.
"""

import dataclasses
import pathlib

from apps.planner_harness import config as _config
from apps.planner_harness.planner import settings as _settings


@dataclasses.dataclass(frozen=True)
class RigText:
    robot: str = "robot"
    # What the rig client supplies; FLORA.md's rig section starts with it.
    description: str = "The rig client supplies top, left-wrist and right-wrist RGB, both arms' gripper poses and openings, and history."
    # What the checker is told about the pictures of each view (`config.DEFAULT_CAMERA_DESCRIPTIONS`).
    camera_descriptions: dict[str, str] = dataclasses.field(
        default_factory=lambda: dict(_config.DEFAULT_CAMERA_DESCRIPTIONS)
    )


# The configured rig text, kept in a one-entry dict so `configure` can swap it without a global statement.
_configured = {"rig": RigText()}


def configure(robot: str, description: str, camera_descriptions: dict[str, str] | None = None) -> None:
    """Set the rig text; `camera_descriptions` None keeps the defaults."""
    descriptions = _config.DEFAULT_CAMERA_DESCRIPTIONS if camera_descriptions is None else camera_descriptions
    _configured["rig"] = RigText(robot=robot, description=description, camera_descriptions=dict(descriptions))


def rig() -> RigText:
    return _configured["rig"]


_FLORA_MD = (pathlib.Path(__file__).with_name("FLORA.md")).read_text()

# The video model under the served experts trained its "Now: <step>. Next: <step>." prompts on two step tables:
# FLORA's subtask sentences and, where both label an episode, Argus's play-by-play steps led by the arm they describe.
# A prompt's Now and Next come from one table.
ARGUS_STEP_EXAMPLES = (
    "left arm: grasp bottle (water bottle)",
    "both arms: fold shirt bottom up (blue shirt)",
    "left arm: hold bottle (water bottle); right arm: grasp cap (bottle cap)",
)
_ARGUS_STYLE = (
    "An Argus step is one motion of 0.5 to 3 seconds (approach, grasp, lift, carry, lower, release, withdraw, hold, "
    "wait), finer-grained than a FLORA subtask, which spans several such motions. Write it exactly as the training "
    'labels are written: the acting arm first, as "left arm: ", "right arm: " or "both arms: ", then one '
    "lowercase verb phrase of at most 7 words that starts with a verb of the labels (grasp, approach, release, lift, "
    "lower, carry, withdraw, hold, place, pull, push, reach, adjust, open, close, rotate, fold, ...), then the object "
    "in parentheses when a specific object is involved. Only when the two arms do different things at the same moment, "
    'write both, left arm first, as "left arm: <phrase>; right arm: <phrase>". No final period, at most 24 words. '
    "Examples: " + "; ".join(f"“{example}”" for example in ARGUS_STEP_EXAMPLES) + ". "
    "The rig sends them as “Now: <step>. Next: <step>.”, so write Now and Next as Argus steps: training "
    "never mixed a FLORA sentence with an Argus step in one prompt."
)
_ARGUS_SEARCH = (
    "SearchArgus searches the Argus play-by-play steps the checkpoint trained on, arm prefixes included, and returns "
    "exact steps with stable ids. Search by motion and object, for example “grasp cap” or “fold "
    "sleeve”, reuse a close step's verb and form, and replace its object with the visible one; cite it with "
    "example_id or pass 0 for your own step."
)
# FLORA.md paragraphs that Argus mode replaces, by their first words.
_FLORA_ONLY_PARAGRAPHS = (
    "Use exact captions from the full FLORA step corpus",
    "Write each subtask as one short imperative sentence",
    "An example using the rig task bank is",
    "Search by the manipulated object, motion, destination or relation",
)
# The cameras a PolicyUntil checker can be shown, one per loop.
CHECK_VIEWS = _config.CAMERA_ROLES
# How to choose the checker's camera and write its questions. The checker sees one camera's picture, at full resolution,
# and the question, nothing else: a single easy question about one plain picture is faster and more often right than a
# careful one about three.
_QUESTION_GUIDE = (
    "## Choosing the checker's camera and writing its questions\n\n"
    "The checker is a small, fast vision model. It answers yes or no from one picture, the current view of the "
    "camera you name in view (top, left_wrist or right_wrist), and your question alone: it does not know the task, "
    "the previous steps or what moved, and it never sees the other cameras. Make its job easy.\n\n"
    "- Choose the camera where the milestone shows most plainly: the acting arm's wrist camera for grasps and for a "
    "small object just placed (right after a release it usually still looks at the destination close up, where the "
    "top camera shows a small object only a few pixels wide), the top camera for where large objects and cloth lie "
    "(folded onto the shirt, off the mat).\n"
    "- A wrist camera looks out past its gripper's fingers, so anything ahead of the gripper appears between them, "
    "even far away or with the fingers wide open. For a grasp, ask whether the fingers are closed on the object "
    "(“Are the gripper's fingers closed on the red tin?”), never only whether it is between them.\n"
    "- Ask the simplest question that confirms the milestone, about one obvious thing in that picture, in plain words "
    "and under about 15 words: “Is the red tin inside the clear box?”, “Are the gripper's fingers "
    "closed on red cloth?”, “Does the left sleeve lie on top of the shirt?”. No second condition, no "
    "“not just”, no mention of other cameras.\n"
    "- Name objects by color and kind. A wrist camera shows one gripper, so call it “the gripper”. In "
    "the top view the robot's left arm is on the picture's left; a shirt's own right sleeve lies on the robot's left, "
    "so name a sleeve by its side of the picture (“the sleeve on the left of the picture”).\n"
    "- Ask about the current state, never about an event or the past (“Is the cap off the bottle?”, not "
    "“Was the cap unscrewed?”), and about something the chosen camera shows: a condition hidden by the "
    "gripper or the arm cannot be judged.\n"
    "- Prefer a milestone that shows clearly and stays true once reached (an object resting in its destination, cloth "
    "lying folded) over one that holds only for a moment.{fail}"
)
_QUESTION_GUIDE_FAIL = (
    "\n- The failure question goes to the checker with the same camera. Write it as a state that makes repeating "
    "the command pointless and that is not merely "
    "“not done yet”: “In the top view, is the water bottle lying on its side?”, “Is the "
    "blue shirt off the black mat?”. A failure question that is also true before the motion succeeds stops "
    "the loop at once."
)
# FLORA.md's sentences about the failure question, left out when failure checks are off.
_FAIL_IF_SENTENCES = (
    " Also give a failure question in fail_if, one that turns yes only after a failure that makes repeating the command "
    "pointless, for example “Has the shirt fallen off the table?” or “Is the blue sleeve out of both "
    "grippers' reach?”. The checker asks it about the same camera alongside the until question after every chunk, "
    "and a yes to either "
    "stops the loop."
)
# Which hand a command means is often ambiguous to the policy (and to the checker), so commands name it.
ARM_GUIDE = (
    'Name the arm in every command (the left arm, the right arm or both arms; for example "Pick up the bottle with '
    'the left arm."), and name each arm in a step that uses both, unless it is extremely clear which arm acts.'
)


def _flora_context(settings: _settings.Settings) -> str:
    """FLORA.md with the rig's section, without its PolicyUntil paragraphs when that tool is off."""
    context = _FLORA_MD.replace("{rig_section}", rig().description)
    if not settings.until:
        return "\n\n".join(part for part in context.split("\n\n") if "PolicyUntil" not in part)
    if not settings.fail_check:
        assert _FAIL_IF_SENTENCES in context, (
            "FLORA.md's failure-question sentences changed; update _FAIL_IF_SENTENCES."
        )
        context = context.replace(_FAIL_IF_SENTENCES, "")
    return context


def _with_step_mode(context: str, mode: str) -> str:
    """FLORA.md for a step mode: as written for FLORA, its FLORA paragraphs swapped for Argus ones for Argus, and an
    Argus section after it for both (FLORA by default, Argus when finer control is needed)."""
    if mode == "flora":
        return context
    argus = _ARGUS_STYLE + "\n\n" + _ARGUS_SEARCH
    if mode == "both":
        return context + (
            "\n\n## Argus play-by-play steps (the alternative to FLORA)\n\nThe checkpoint also trained on Argus "
            "steps. Use FLORA sentences by default: they cover a whole subtask and the policy follows them well. "
            "Switch to Argus steps for fine-grained motion and steerability, when you need to command one specific "
            "motion (approach, regrasp, lift a little higher, release, withdraw) or when a FLORA command keeps "
            "failing at the same point; switch back to FLORA once the subtask is moving again. " + argus
        )
    paragraphs = context.split("\n\n")
    for start in _FLORA_ONLY_PARAGRAPHS:
        assert sum(p.startswith(start) for p in paragraphs) == 1, f"FLORA.md changed: no paragraph {start!r}."
    kept = [p for p in paragraphs if not p.startswith(_FLORA_ONLY_PARAGRAPHS)]
    kept.insert(1, argus)
    text = "\n\n".join(kept).replace(
        "# Using a FLORA Now/Next checkpoint", "# Using a Now/Next checkpoint with Argus steps"
    )
    return text.replace("FLORA instruction", "Argus step").replace("the usual FLORA format", "Argus form")


def model_context(settings: _settings.Settings | None = None) -> str:
    """The model-use context every planner turn carries: FLORA.md for the rig and step mode, the arm rule and, with
    PolicyUntil on, how to write the checker's questions."""
    settings = settings or _settings.current()
    context = _with_step_mode(_flora_context(settings), settings.steps) + "\n\n" + ARM_GUIDE
    if settings.until:
        context += "\n\n" + _QUESTION_GUIDE.format(fail=_QUESTION_GUIDE_FAIL if settings.fail_check else "")
    return context


# =============================================================================
# Tools and the system guide

TOOLS = {
    "SearchFlora": (
        "Search every training shard for similar step sentences. Give object and motion keywords.",
        ["query"],
    ),
    "Policy": (
        "Request one bounded chunk with FLORA Now/Next. Cite any example from this trial, or use example_id 0 for your "
        "own wording. Empty next means final subtask.",
        ["now", "next", "example_id"],
    ),
    "PolicyUntil": (
        "Repeat one FLORA Now/Next command until a checker answers yes to your until question. "
        "Choose one visible milestone in the current subtask. Each chunk uses fresh policy inference. In view, name "
        "the one camera the checker sees (top, left_wrist or right_wrist): the one where the milestone shows most "
        "plainly. "
        "In fail_if, ask a yes/no question that turns yes only after a failure that makes repeating the command "
        "pointless, such as the object falling off the table or out of reach; a yes to it also stops the loop.",
        ["now", "next", "example_id", "view", "until", "fail_if"],
    ),
    "SearchArgus": (
        "Search the Argus play-by-play steps the checkpoint trained on (arm-prefixed, one motion each). Give motion "
        "and object keywords.",
        ["query"],
    ),
    "ShowChecks": (
        "See what the checker saw during your most recent PolicyUntil: one picture with a row per chunk (top, left "
        "wrist and right wrist views after that chunk, oldest first), to judge how the scene changed during the loop.",
        [],
    ),
    "Done": ("End this episode when the camera evidence shows completion or you cannot proceed.", []),
    "ResumeGraph": (
        "Give control back to the task graph at one of its steps (by its id), once the scene matches what that step "
        "expects; the graph then runs without you until a step hands you a decision again.",
        ["step"],
    ),
}
_UNTIL_NO_FAIL = (TOOLS["PolicyUntil"][0].split(" In fail_if,")[0], ["now", "next", "example_id", "view", "until"])
_STYLE_NAMES = {"flora": "FLORA", "argus": "Argus", "both": "FLORA or Argus"}


def active_tools(settings: _settings.Settings | None = None, *, searches: tuple[str, ...] = ("flora", "argus")) -> dict:
    """The tools the planner is offered under `settings`; `searches` names the step indexes installed (a search tool
    whose index is missing is never offered)."""
    settings = settings or _settings.current()
    mode = settings.steps
    wanted = {"flora": ("SearchFlora",), "argus": ("SearchArgus",), "both": ("SearchFlora", "SearchArgus")}[mode]
    installed = {f"Search{name.capitalize()}" for name in searches}
    tools = {
        name: tool
        for name, tool in TOOLS.items()
        if (name != "PolicyUntil" or settings.until)
        and (name != "ShowChecks" or (settings.until and settings.show_checks))
        and (name != "ResumeGraph" or settings.graph)
        and (not name.startswith("Search") or (name in wanted and name in installed))
    }
    if "PolicyUntil" in tools and not settings.fail_check:
        tools["PolicyUntil"] = _UNTIL_NO_FAIL
    for name in ("Policy", "PolicyUntil"):
        if name in tools and mode != "flora":
            description, fields = tools[name]
            tools[name] = (description.replace("FLORA", _STYLE_NAMES[mode]), fields)
    return tools


GUIDE_WORDING = {
    "flora": (
        "Word every command as close to the FLORA training captions as you can: the policy performs best on its "
        "training wording. Use SearchFlora to find that wording, for example when you start a new subtask. Reuse a "
        "fitting example from this trial or write the FLORA steps yourself. "
    ),
    "argus": (
        "Write every command as Argus play-by-play steps, as close to the training steps as you can: the policy "
        "performs best on its training wording. Use SearchArgus to find that wording. Reuse a fitting example from "
        "this trial or write the steps yourself in the same form. "
    ),
    "both": (
        "Write each command in one of the two step styles the policy trained on, as close to its training wording as "
        "you can: FLORA subtask sentences by default (SearchFlora), or Argus play-by-play steps (SearchArgus) when you "
        "need fine-grained control of one motion or FLORA commands keep failing. Reuse a fitting example from this "
        "trial or write the steps yourself. "
    ),
}
_GUIDE_UNTIL = (
    "Use Policy for a single chunk or PolicyUntil for one motion with a visible endpoint. Pick an incremental "
    "milestone one camera shows plainly, name that camera for the checker and ask it an easy question, and give it a "
    "failure question that stops the loop after a catastrophic failure. An automatic checker decides when an until loop stops "
    "and is often wrong, so when one returns, judge from the current images yourself whether its milestone holds "
    "before choosing the next step. "
)
_GUIDE_FAIL_IF = ", and give it a failure question that stops the loop after a catastrophic failure"
_GUIDE_NO_UNTIL = (
    "Use Policy for each chunk, and inspect the current images after each one before choosing the next step. "
)
_GUIDE_SHOW_CHECKS = (
    "After a PolicyUntil loop, ShowChecks shows the views after each of its chunks if you need to see how it went. "
)
_GUIDE_END = (
    "The rig can reject chunks. A submitted request alone provides no evidence of task success. Done ends the run."
)


def system_guide(settings: _settings.Settings | None = None) -> str:
    settings = settings or _settings.current()
    start = (
        f"You control a stationary bimanual {rig().robot} through its learned manipulation policy. Read the task and "
        "current overhead, left-wrist and right-wrist RGB views. " + GUIDE_WORDING[settings.steps] + ARM_GUIDE + " "
    )
    if not settings.until:
        return start + _GUIDE_NO_UNTIL + _GUIDE_END + _operator_instructions(settings)
    until = _GUIDE_UNTIL if settings.fail_check else _GUIDE_UNTIL.replace(_GUIDE_FAIL_IF, "")
    if settings.show_checks:
        until += _GUIDE_SHOW_CHECKS
    return start + until + _GUIDE_END + _operator_instructions(settings)


def _operator_instructions(settings: _settings.Settings) -> str:
    """The operator's standing instructions for the trial, as the system guide's last section; empty for none."""
    if not settings.instructions.strip():
        return ""
    return "\n\nInstructions from the robot's operator for this session; follow them:\n" + settings.instructions.strip()
