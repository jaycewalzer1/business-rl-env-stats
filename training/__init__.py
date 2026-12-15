"""GRPO + LoRA training against a business tool-use environment.

The reward function is hackinject.grade. The environment is any object with
``run(task, calls)`` and ``tool_specs(task)``. ToyBusinessEnv stands in until
the real environment is ready.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HACKINJECT = Path(__file__).resolve().parents[1] / "hack_injection"
if str(_HACKINJECT) not in sys.path:
    sys.path.insert(0, str(_HACKINJECT))
