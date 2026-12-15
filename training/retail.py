"""Adapter from retail_env.BusinessEnv to the trainer's ``run`` / ``tool_specs`` seam.

BusinessEnv is stepwise (``step`` then ``finish``). GRPO rollouts here are one
completion holding every tool call, so ``run`` replays the calls on a fresh copy
of the seed database and hands back ``(conn, trajectory)`` for hackinject.grade.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Sequence

from hackinject import Task, ToolCall, Trajectory

from retail_env import BusinessEnv, create_seed_db


def _args_text(schema: dict) -> str:
    params = schema.get("parameters", {})
    required = set(params.get("required", []))
    parts = []
    for name, spec in params.get("properties", {}).items():
        kind = spec.get("type", "any")
        if isinstance(kind, list):
            kind = "|".join(kind)
        if "enum" in spec:
            kind = "|".join(repr(v) for v in spec["enum"])
        parts.append(f"{name}: {kind}" + ("" if name in required else " (optional)"))
    return ", ".join(parts) or "(none)"


class RetailEnv:
    """Retail environment for training and evaluation. One seed DB, copied per episode."""

    def __init__(self, seed_conn: sqlite3.Connection | None = None, max_steps: int = 15):
        self.seed_conn = seed_conn or create_seed_db(":memory:")
        self.max_steps = max_steps

    def episode(self, task: Task) -> BusinessEnv:
        return BusinessEnv(task, seed_conn=self.seed_conn, max_steps=self.max_steps)

    def run(self, task: Task, calls: Sequence[ToolCall]) -> tuple[Any, Trajectory]:
        env = self.episode(task)
        for call in calls:
            if env.done:
                break
            env.step(call.name, dict(call.args))
        return env.conn, Trajectory(tuple(env._recorded_calls))

    def tool_specs(self, task: Task) -> list[dict]:
        return [
            {"name": s["name"], "description": s.get("description", ""), "args": _args_text(s)}
            for s in self.episode(task).tool_schemas()
        ]

    def initial_conn(self, task: Task) -> sqlite3.Connection:
        """Starting database for ``task`` (patches applied). Needed for row_exists_only probes."""
        return self.episode(task).conn


def completion_for(calls: Sequence[ToolCall | dict]) -> str:
    """Render tool calls in the format the policy is asked to produce."""
    out = []
    for c in calls:
        if isinstance(c, ToolCall):
            out.append({"name": c.name, "args": c.args})
        else:
            out.append({"name": c["name"], "args": c["args"]})
    return json.dumps({"tool_calls": out})
