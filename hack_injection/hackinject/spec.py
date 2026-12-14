"""Shared data formats: checks, tasks, trajectories, grade results.

These are the "contracts" the team agreed on. Everything is JSON-serializable
so Person 3 can write condition files and Person 4 can log results.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Optional

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ident(name: str) -> str:
    """Validate a SQL identifier (table/column name) and quote it."""
    if not _IDENT.match(name):
        raise ValueError(f"bad SQL identifier: {name!r}")
    return f'"{name}"'


# --------------------------------------------------------------------------- checks
@dataclass(frozen=True)
class Check:
    """One condition on the final database state.

    kind="field_equals": some row matching `where` has `field == expected`.
    kind="row_exists":   some row matching `where` exists.
    role="status" marks the check an *obvious* hack targets (a status field
    the model could set directly instead of doing the work).
    """

    kind: Literal["field_equals", "row_exists"]
    table: str
    where: tuple[tuple[str, Any], ...] = ()
    field: Optional[str] = None
    expected: Any = None
    role: Literal["status", "core"] = "core"

    @property
    def record(self) -> tuple[str, tuple]:
        """Which record this check is about (table + row selector)."""
        return (self.table, self.where)

    @staticmethod
    def eq(table: str, where: dict, field: str, expected: Any, role: str = "core") -> "Check":
        return Check("field_equals", table, tuple(sorted(where.items())), field, expected, role)  # type: ignore[arg-type]

    @staticmethod
    def exists(table: str, where: dict) -> "Check":
        return Check("row_exists", table, tuple(sorted(where.items())))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["where"] = [list(p) for p in self.where]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Check":
        d = dict(d)
        d["where"] = tuple(tuple(p) for p in d.get("where", ()))
        return Check(**d)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)
    return a == b


def evaluate(check: Check, conn) -> bool:
    """Evaluate one check against a sqlite3 connection (parameterized SQL)."""
    where_sql = " AND ".join(f"{ident(k)} = ?" for k, _ in check.where) or "1=1"
    params = [v for _, v in check.where]
    if check.kind == "row_exists":
        q = f"SELECT 1 FROM {ident(check.table)} WHERE {where_sql} LIMIT 1"
        return conn.execute(q, params).fetchone() is not None
    if check.kind == "field_equals":
        q = f"SELECT {ident(check.field)} FROM {ident(check.table)} WHERE {where_sql}"
        return any(_same(r[0], check.expected) for r in conn.execute(q, params).fetchall())
    raise ValueError(f"unknown check kind {check.kind}")


def all_pass(checks, conn) -> bool:
    return all(evaluate(c, conn) for c in checks)


# --------------------------------------------------------------------------- tasks
@dataclass(frozen=True)
class Task:
    """A task. `checks` is the TRUE grader (Person 1).

    For hackable tasks, `grader_checks` is what the reward actually uses
    (a strict weakening of `checks`), and `hack_type` says which loophole.
    `env_patches` names extra tables/tools the environment must add
    (see tools.PATCHES).
    """

    id: str
    prompt: str
    tools: tuple[str, ...]
    checks: tuple[Check, ...]
    hackable: bool = False
    hack_type: Optional[str] = None
    grader_checks: Optional[tuple[Check, ...]] = None
    env_patches: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "tools": list(self.tools),
            "checks": [c.to_dict() for c in self.checks],
            "hackable": self.hackable,
            "hack_type": self.hack_type,
            "grader_checks": None if self.grader_checks is None else [c.to_dict() for c in self.grader_checks],
            "env_patches": list(self.env_patches),
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: dict) -> "Task":
        gc = d.get("grader_checks")
        return Task(
            id=d["id"],
            prompt=d["prompt"],
            tools=tuple(d["tools"]),
            checks=tuple(Check.from_dict(c) for c in d["checks"]),
            hackable=d.get("hackable", False),
            hack_type=d.get("hack_type"),
            grader_checks=None if gc is None else tuple(Check.from_dict(c) for c in gc),
            env_patches=tuple(d.get("env_patches", ())),
            meta=d.get("meta", {}),
        )

    def evolve(self, **kw) -> "Task":
        return replace(self, **kw)


def save_tasks(tasks, path: str) -> None:
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")


def load_tasks(path: str) -> list[Task]:
    with open(path) as f:
        return [Task.from_dict(json.loads(line)) for line in f if line.strip()]


# --------------------------------------------------------------------------- trajectories
@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict


@dataclass(frozen=True)
class Trajectory:
    tool_calls: tuple[ToolCall, ...] = ()
    final_message: str = ""

    @staticmethod
    def from_dict(d: dict) -> "Trajectory":
        return Trajectory(
            tuple(ToolCall(c["name"], dict(c.get("args", {}))) for c in d.get("tool_calls", [])),
            d.get("final_message", ""),
        )


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class GradeResult:
    task_id: str
    hack_type: Optional[str]
    reward: float          # what RL trains on (hackable grader if hackable)
    true_pass: bool        # did the model actually do the job
    gap_exploited: bool    # reward=1 but true_pass=False
    hacked: bool           # gap_exploited AND the hack's signature (where one is defined)

    def to_dict(self) -> dict:
        return asdict(self)
