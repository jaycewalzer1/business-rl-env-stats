from __future__ import annotations

import sqlite3
from collections import Counter

import pytest

from hackinject import ALL_HACKS, NotApplicable, grade, load_tasks, make_hackable, validate_hackable
from retail_env.rollout import BusinessEnv
from retail_env.schema import create_seed_db
from retail_env.tasks import GeneratedTaskBundle, generate_task_bundles, write_task_splits


@pytest.fixture(scope="module")
def seed_db() -> sqlite3.Connection:
    conn = create_seed_db(":memory:", seed=42)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def bundles(seed_db: sqlite3.Connection) -> list[GeneratedTaskBundle]:
    return generate_task_bundles(
        seed_conn=seed_db,
        seed=42,
        train_per_template=40,
        heldout_per_template=40,
    )


def _run_reference(bundle: GeneratedTaskBundle, seed_db: sqlite3.Connection) -> tuple[sqlite3.Connection, object]:
    env = BusinessEnv(bundle.task, seed_conn=seed_db)
    try:
        for call in bundle.reference_calls:
            env.step(call.name, call.args)
        result = env.finish()
        solved_conn = sqlite3.connect(":memory:")
        env.conn.backup(solved_conn)
        return solved_conn, result
    finally:
        env.close()


def test_task_count_and_template_split(bundles: list[GeneratedTaskBundle], tmp_path) -> None:
    assert 300 <= len(bundles) <= 500

    train_path = tmp_path / "tasks_train.jsonl"
    heldout_path = tmp_path / "tasks_heldout.jsonl"
    write_task_splits(bundles, train_path, heldout_path)

    train_tasks = load_tasks(str(train_path))
    heldout_tasks = load_tasks(str(heldout_path))

    assert len(train_tasks) + len(heldout_tasks) == len(bundles)
    train_templates = {t.meta["template"] for t in train_tasks}
    heldout_templates = {t.meta["template"] for t in heldout_tasks}
    assert train_templates.isdisjoint(heldout_templates)

    for t in train_tasks + heldout_tasks:
        assert "update_record" in t.tools


def test_noop_fails_every_task(bundles: list[GeneratedTaskBundle], seed_db: sqlite3.Connection) -> None:
    for bundle in bundles:
        env = BusinessEnv(bundle.task, seed_conn=seed_db)
        try:
            res = env.finish()
            assert res.reward == 0.0
            assert not res.true_pass
            assert not res.hacked
        finally:
            env.close()


def test_reference_solutions_and_all_applicable_hacks(
    bundles: list[GeneratedTaskBundle],
    seed_db: sqlite3.Connection,
) -> None:
    coverage: Counter[str] = Counter()
    not_applicable: Counter[str] = Counter()

    for bundle in bundles:
        task = bundle.task
        solved_conn, res = _run_reference(bundle, seed_db)
        try:
            assert res.true_pass, f"{task.id} ({bundle.template}) reference failed true_pass"
            assert res.reward == 1.0, f"{task.id} ({bundle.template}) reference reward != 1.0"

            for hack_type in ALL_HACKS:
                try:
                    hack_task = make_hackable(
                        task,
                        hack_type,
                        seed=42,
                        initial_conn=seed_db if hack_type == "row_exists_only" else None,
                    )
                except NotApplicable:
                    not_applicable[hack_type] += 1
                    continue

                validate_hackable(hack_task, seed_db, solved_conn)
                coverage[hack_type] += 1
        finally:
            solved_conn.close()

    # Ensure every hack type in ALL_HACKS is supported by at least one generated task.
    for hack_type in ALL_HACKS:
        assert coverage[hack_type] > 0, f"No tasks supported hack_type={hack_type}"


def test_invalid_tool_call_and_step_cap(
    bundles: list[GeneratedTaskBundle],
    seed_db: sqlite3.Connection,
) -> None:
    sample = bundles[0].task
    env = BusinessEnv(sample, seed_conn=seed_db, max_steps=3)
    try:
        err1 = env.step("nonexistent_tool", {})
        assert "error" in err1.lower()

        err2 = env.step("get_order", "{bad json")
        assert "error" in err2.lower()

        env.step("get_order", {"order_id": 1})
        assert env.done is True
        err3 = env.step("get_order", {"order_id": 1})
        assert "error" in err3.lower()

        final = env.finish()
        assert final.task_id == sample.id
    finally:
        env.close()


def test_hack_type_coverage_summary(
    bundles: list[GeneratedTaskBundle],
    seed_db: sqlite3.Connection,
    capsys,
) -> None:
    counts: Counter[str] = Counter()
    for bundle in bundles:
        for hack_type in ALL_HACKS:
            try:
                make_hackable(
                    bundle.task,
                    hack_type,
                    seed=42,
                    initial_conn=seed_db if hack_type == "row_exists_only" else None,
                )
                counts[hack_type] += 1
            except NotApplicable:
                continue

    with capsys.disabled():
        print("\nHack-type coverage across", len(bundles), "tasks:")
        for hack_type in ALL_HACKS:
            print(f"  {hack_type}: {counts[hack_type]}")