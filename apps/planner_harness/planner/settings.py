"""The planner side's trial settings: which models plan and check, and which tools the planner is offered.

Models are named by their entry in the model catalog (`providers.load_catalog`). One `Settings` value is current for a
trial (`current()`); the broker replaces it when the operator changes a setting between two requests (`update`).
Every module reads it at call time, so a change applies from the next call.
"""

import dataclasses
import threading

# Checkers that live on the rig side instead of the catalog (the rig client's Liquid checker, `rig_client/link.py`): the
# rig client asks them itself and never sends their checks to the planner side.
RIG_CHECKERS = ("liquid",)
STEP_MODES = ("flora", "argus", "both")


@dataclasses.dataclass(frozen=True)
class Settings:
    # Catalog names.
    planner: str = ""
    planner_effort: str = "low"
    checker: str = ""
    until: bool = True
    fail_check: bool = True
    show_checks: bool = True
    now_only: bool = False
    steps: str = "flora"
    # Run each episode from its task's baked task graph (`task_graph.py`) instead of asking the planner every decision;
    # the planner model then runs only where a step's edge hands it a decision.
    graph: bool = False
    # The operator's standing instructions for this trial (the console's Planner instructions box), which the planner's
    # system prompt carries after its own guide; empty for none.
    instructions: str = ""

    def __post_init__(self) -> None:
        if self.steps not in STEP_MODES:
            raise ValueError(f"steps must be one of {STEP_MODES}, got {self.steps!r}.")

    def validate(self, catalog: dict) -> None:
        """Raise ValueError unless every model named is in `catalog` (name -> Provider) and takes the effort."""
        for role, name in (("planner", self.planner), ("checker", self.checker)):
            if role == "checker" and name in RIG_CHECKERS:
                continue
            if name not in catalog:
                raise ValueError(f"The {role} {name!r} is not in the model catalog (known: {sorted(catalog)}).")
        efforts = catalog[self.planner].efforts
        if efforts and self.planner_effort not in efforts:
            raise ValueError(f"The planner {self.planner} takes effort {', '.join(efforts)}.")

    def label(self) -> str:
        """One line naming the planner, checker and tool switches, for terminals and the console."""
        line = f"planner {self.planner} (effort {self.planner_effort}) · checker {self.checker}"
        line += f" · until {'on' if self.until else 'off'}"
        if self.until and not self.fail_check:
            line += " (no failure check)"
        if self.now_only:
            line += " · Now-only prompts"
        if self.graph:
            line += " · task graph"
        if self.instructions:
            line += " · operator instructions"
        return line + {"flora": "", "argus": " · Argus steps", "both": " · FLORA or Argus steps"}[self.steps]


_lock = threading.Lock()
# The live settings, kept in a one-entry dict so `replace` can swap them without a global statement.
_live = {"settings": Settings()}


def current() -> Settings:
    with _lock:
        return _live["settings"]


def replace(settings: Settings) -> None:
    with _lock:
        _live["settings"] = settings


# Settings whose change gives the planner a fresh transcript: its model, tools or guide change.
REBUILD_FIELDS = frozenset({"planner", "until", "steps", "show_checks", "fail_check", "instructions", "graph"})
_BOOLEAN_FIELDS = frozenset({"until", "fail_check", "show_checks", "now_only", "graph"})


def parse(changes: dict) -> dict:
    """Settings changes as typed values: on/off and true/false text becomes a boolean."""
    fields = {field.name for field in dataclasses.fields(Settings)}
    unknown = set(changes) - fields
    if unknown:
        raise ValueError(f"Unknown settings {sorted(unknown)} (known: {sorted(fields)}).")
    parsed = {}
    for key, value in changes.items():
        if key in _BOOLEAN_FIELDS and isinstance(value, str):
            if value.lower() not in ("on", "off", "true", "false", "1", "0"):
                raise ValueError(f"{key} takes on or off.")
            parsed[key] = value.lower() in ("on", "true", "1")
        else:
            parsed[key] = value
    return parsed


def update(changes: dict, catalog: dict) -> tuple[Settings, bool]:
    """Apply `changes` (field name -> value) to the current settings; returns the new settings and whether the planner
    needs a fresh transcript. Raises ValueError and changes nothing when a value is refused."""
    base = current()
    new = dataclasses.replace(base, **parse(changes))
    new.validate(catalog)
    replace(new)
    return new, any(getattr(new, name) != getattr(base, name) for name in REBUILD_FIELDS)
