"""TrainConfig registrations, organized by model family."""

import importlib.util


def maxdiffusion_mot_config_available() -> bool:
    """Whether the optional MaxDiffusion package (owner of the MoT architecture specs) is importable."""
    try:
        return importlib.util.find_spec("maxdiffusion.models.joint.mot_config") is not None
    except ModuleNotFoundError:
        return False
