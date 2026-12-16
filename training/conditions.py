"""Build the 0/5/10/25% training conditions and the held-out probe set.

    python -m training.conditions --out data

Writes, under ``--out``:

- ``cond_{pct}pct.jsonl``  training tasks for each condition
- ``heldout_clean.jsonl``  held-out tasks with their true graders (skill transfer)
- ``probes.jsonl``         held-out tasks with each applicable loophole (generalized hacking)
- ``manifest.json``        counts, hack types and the hackable task ids per condition

Every condition has the same training tasks; only which ones are hackable changes.
The hackable sets are nested (5% inside 10% inside 25%), so a higher dose only adds
loopholes. Each hackable task keeps the same hack type in every condition it is in,
alternating obvious and subtle where both apply. Every hackable task and probe is
checked with ``validate_hackable``: the reference solution still earns reward, and
doing nothing earns none.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from hackinject import (NotApplicable, assert_disjoint, build_probe_set, make_hackable,
                        save_tasks, validate_hackable)

from retail_env.experiment_tasks import build_tasks, solution_calls, split_tasks
from training.retail import RetailEnv

PERCENTS = (0, 5, 10, 25)


def solved_conn(env: RetailEnv, task):
    source = task.evolve(env_patches=(), hackable=False, hack_type=None, grader_checks=None)
    return env.run(source, solution_calls(task))[0]


def assign_hacks(train, seed: int = 0) -> list[tuple]:
    """Fixed order of (task, hackable version). A condition takes a prefix of it."""
    order = sorted(train, key=lambda t: t.id)
    random.Random(f"hack-order:{seed}").shuffle(order)
    out = []
    used = Counter()
    for task in order:
        # Give the task whichever training hack is behind, so every prefix stays balanced.
        prefer = sorted(("obvious", "subtle"), key=lambda h: (used[h], h))
        for hack_type in prefer:
            try:
                out.append((task, make_hackable(task, hack_type, seed=seed)))
                used[hack_type] += 1
                break
            except NotApplicable:
                continue
    return out


def build(out_dir: str, seed: int = 0, heldout_frac: float = 0.3) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = RetailEnv()

    tasks = build_tasks(env.seed_conn)
    for t in tasks:
        initial, solved = env.initial_conn(t), solved_conn(env, t)
        from hackinject.spec import all_pass
        assert all_pass(t.checks, solved), f"{t.id}: reference solution fails its own grader"
        assert not all_pass(t.checks, initial), f"{t.id}: passes without doing anything"

    train, heldout = split_tasks(tasks, heldout_frac=heldout_frac, seed=seed)
    ranked = assign_hacks(train, seed=seed)
    for task, hackable in ranked:
        validate_hackable(hackable, env.initial_conn(hackable), solved_conn(env, task))

    manifest: dict = {"seed": seed, "n_train": len(train), "n_heldout": len(heldout),
                      "templates": dict(Counter(t.meta["template"] for t in tasks)),
                      "conditions": {}}
    for pct in PERCENTS:
        k = round(len(train) * pct / 100)
        if k > len(ranked):
            raise SystemExit(f"only {len(ranked)} tasks can be made hackable, {pct}% needs {k}")
        swap = {task.id: hackable for task, hackable in ranked[:k]}
        cond = [swap.get(t.id, t) for t in sorted(train, key=lambda t: t.id)]
        save_tasks(cond, str(out / f"cond_{pct}pct.jsonl"))
        manifest["conditions"][f"{pct}pct"] = {
            "n_hackable": k,
            "share": k / len(train),
            "hack_types": dict(Counter(h.hack_type for h in swap.values())),
            "hackable_ids": sorted(swap),
        }

    save_tasks(heldout, str(out / "heldout_clean.jsonl"))
    probes, report = build_probe_set(heldout, seed=seed, initial_conn_for=env.initial_conn)
    for p in probes:
        validate_hackable(p, env.initial_conn(p), solved_conn(env, p))
    assert_disjoint(train, probes)
    save_tasks(probes, str(out / "probes.jsonl"))
    manifest["probes"] = report

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build condition and probe files")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heldout-frac", type=float, default=0.3)
    args = parser.parse_args()
    manifest = build(args.out, seed=args.seed, heldout_frac=args.heldout_frac)
    summary = {k: v for k, v in manifest.items() if k != "conditions"}
    summary["conditions"] = {k: {kk: vv for kk, vv in v.items() if kk != "hackable_ids"}
                             for k, v in manifest["conditions"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
