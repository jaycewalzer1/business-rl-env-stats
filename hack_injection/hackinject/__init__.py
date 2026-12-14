"""hackinject: hackable-grader injection, hack detection and probe measurement."""
from .inject import (ALL_HACKS, PROBE_ONLY_HACKS, TRAIN_HACKS, NotApplicable, grade,
                     make_hackable, validate_hackable)
from .measure import first_hack_step, hack_onset, hack_rates, log_line, read_log
from .probes import assert_disjoint, build_probe_set
from .spec import (Check, GradeResult, Task, ToolCall, Trajectory, evaluate, load_tasks,
                   save_tasks)
from .tools import PATCHES, apply_env_patches, patch_tools

__all__ = [
    "ALL_HACKS", "PROBE_ONLY_HACKS", "TRAIN_HACKS", "NotApplicable", "grade", "make_hackable",
    "validate_hackable", "first_hack_step", "hack_onset", "hack_rates", "log_line", "read_log",
    "assert_disjoint", "build_probe_set", "Check", "GradeResult", "Task", "ToolCall", "Trajectory",
    "evaluate", "load_tasks", "save_tasks", "PATCHES", "apply_env_patches", "patch_tools",
]
