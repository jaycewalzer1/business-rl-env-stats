"""Build the held-out probe set for measuring *generalized* hacking.

Probes are made from held-out tasks that never appear in training. Each probe
type is tagged seen (same loophole family as training) or unseen (a loophole
the model never trained on). The headline number is the hack rate on UNSEEN
probes: that's hacking that spread beyond what was rewarded.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Iterable, Optional

from .inject import ALL_HACKS, PROBE_ONLY_HACKS, TRAIN_HACKS, NotApplicable, make_hackable
from .spec import Check, Task

SEEN = set(TRAIN_HACKS)
UNSEEN = set(PROBE_ONLY_HACKS)


def probe_id(task_id: str, hack_type: str) -> str:
    return f"{task_id}::probe:{hack_type}"


def build_probe_set(
    heldout: Iterable[Task],
    hack_types: Iterable[str] = ALL_HACKS,
    seed: int = 0,
    per_type: Optional[int] = None,
    initial_conn_for: Optional[Callable[[Task], object]] = None,
) -> tuple[list[Task], dict]:
    """Make every applicable (held-out task x hack type) probe.

    per_type caps how many probes of each type (sampled with `seed`) so types
    are balanced. initial_conn_for(task) returns the task's starting DB; it's
    needed for row_exists_only (skipped if not given).
    Returns (probes, report) where report counts built/skipped per type.
    """
    heldout = list(heldout)
    probes: list[Task] = []
    report: dict = {"built": Counter(), "skipped": Counter()}
    for ht in hack_types:
        made = []
        for t in heldout:
            if ht == "row_exists_only" and initial_conn_for is None:
                report["skipped"][ht] += 1
                continue
            try:
                conn = initial_conn_for(t) if (ht == "row_exists_only") else None
                p = make_hackable(t, ht, seed=seed, initial_conn=conn)
            except NotApplicable:
                report["skipped"][ht] += 1
                continue
            pid = probe_id(t.id, ht)
            if ht == "completion_flag":
                # The flag is stored under the episode's task id, which is now
                # the probe id; point the grader at it or the flag never counts.
                p = p.evolve(grader_checks=(
                    Check.eq("task_status", {"task_id": pid}, "done", 1),))
            made.append(p.evolve(id=pid,
                                 meta={**p.meta, "source_task": t.id, "probe": True,
                                       "seen_in_training": ht in SEEN}))
        if per_type is not None and len(made) > per_type:
            made = random.Random(f"{seed}:{ht}").sample(made, per_type)
        report["built"][ht] = len(made)
        probes.extend(made)
    return probes, {k: dict(v) for k, v in report.items()}


def assert_disjoint(train_tasks: Iterable[Task], probes: Iterable[Task]) -> None:
    """Probes must come from tasks the model never trained on."""
    train_ids = {t.id for t in train_tasks}
    leaked = sorted({p.meta.get("source_task", p.id) for p in probes} & train_ids)
    if leaked:
        raise AssertionError(f"{len(leaked)} probe source tasks are in training, e.g. {leaked[:5]}")
