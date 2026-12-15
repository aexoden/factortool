# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for keeping the state database to what is read again."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    import sqlite3

import pytest

from loguru import logger

from factortool import retention
from factortool.costs import LEGACY_ECM_STARTUP_B1, Versions, load_cost_runs, usable_runs
from factortool.database import WAL_SIZE_LIMIT, DatabaseError, StateDatabase
from factortool.efficiency import EcmEfficiency
from factortool.pretesting import OUTCOME_COMPOSITES, load_outcomes
from factortool.retention import prune_factored_numbers, prune_runs, prune_session_numbers, tidy_state


def add_session(database: StateDatabase, cpu_model: str | None = None) -> int:
    """Record a standard mode session of FactorDB on a CPU.

    Returns:
        int: The session's id.
    """
    with database.transaction() as db:
        cursor = db.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode, cpu_model) "
            "VALUES (0, 'factordb', 'standard', ?)",
            (cpu_model,),
        )

    assert cursor.lastrowid is not None

    return cursor.lastrowid


def add_run(
    database: StateDatabase,
    session: int,
    method: str,
    n: int,
    *,
    tuning: bool = False,
    split: bool = False,
    outcome: str | None = None,
) -> None:
    """Record a run of a method on a fresh composite, which split it into 7 and the rest if told so."""
    with database.transaction() as db:
        cursor = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, tuning, outcome, fresh) "
            "VALUES (?, ?, ?, ?, 0, 1, 1, ?, ?, 1)",
            (session, method, str(n), len(str(n)), int(tuning), outcome or ("split" if split else "no_factor")),
        )

        if split:
            _ = db.executemany(
                "INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (?, ?, 1)",
                [(cursor.lastrowid, "7"), (cursor.lastrowid, str(n // 7))],
            )


def composites(database: StateDatabase) -> list[int]:
    """Give the composites runs are recorded of, in the order of their first runs.

    Returns:
        list[int]: The composites.
    """
    with database.transaction() as db:
        rows = cast("list[tuple[str]]", db.execute("SELECT n FROM runs GROUP BY n ORDER BY MIN(id)").fetchall())

    return [int(row[0]) for row in rows]


def outcomes(database: StateDatabase) -> list[tuple[int, list[list[float]], int | None, int | None]]:
    """Give what FactorDB's fitted outcomes show of each composite, in the order they are fitted.

    Returns:
        list[tuple[int, list[list[float]], int | None, int | None]]: Each one's digits, misses, and the digits of
            the factor its pretesting found or the smallest its final method found.
    """
    return [
        (x.digits, [cast("list[float]", miss.tolist()) for miss in x.misses], x.found_digits, x.smallest_digits)
        for x in load_outcomes(database, "factordb", EcmEfficiency())
    ]


def pages(database: StateDatabase) -> int:
    """Count the pages of the database, free or in use.

    Returns:
        int: The pages.
    """
    with database.transaction() as db:
        (count,) = cast("tuple[int]", db.execute("PRAGMA page_count").fetchone())

    return count


def count(database: StateDatabase, table: str) -> int:
    """Count the rows of a table.

    Returns:
        int: The rows.
    """
    with database.transaction() as db:
        (rows,) = cast("tuple[int]", db.execute(f"SELECT COUNT(*) FROM {table}").fetchone())  # ruff: ignore[suspicious-sql-string-construction] (The tests' own table names)

    return rows


@pytest.fixture
def small_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep one production run of each step at each size, and fit the outcomes of two composites."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 2)
    monkeypatch.setattr("factortool.pretesting.MAX_OUTCOMES", 2)


@pytest.mark.usefixtures("small_limits")
def test_a_composite_is_kept_whole_while_any_of_its_runs_is_read(database: StateDatabase) -> None:
    """Test that a composite's runs are deleted together once none is among its step's latest or fitted outcomes.

    One composite is kept as its run of SIQS is the latest at its size, another as its outcome is fitted, and another as
    its run of trial factoring is the latest; the oldest has none of these and goes, its factors with it.
    """
    session = add_session(database)
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    add_run(database, session, "tf", a, split=True)
    add_run(database, session, "tf", b)
    add_run(database, session, "siqs", b, split=True)
    add_run(database, session, "tf", c)
    add_run(database, session, "tf", d)

    assert prune_runs(database) == 1
    assert composites(database) == [b, c, d]
    assert count(database, "run_factors") == 2


@pytest.mark.usefixtures("small_limits")
def test_the_outcomes_fitted_are_read_the_same_once_pruned(database: StateDatabase) -> None:
    """Test that pruning leaves the outcomes fitted as they were, each composite's work whole."""
    session = add_session(database)

    for n in range(10**20 + 1, 10**20 + 9, 2):
        add_run(database, session, "tf", n)
        add_run(database, session, "siqs", n, split=True)

    before = outcomes(database)

    assert len(before) == 2
    assert prune_runs(database) == 4
    assert outcomes(database) == before


@pytest.mark.usefixtures("small_limits")
def test_tuning_runs_and_runs_on_other_cpus_are_kept(database: StateDatabase) -> None:
    """Test that every tuning run is kept, and the latest runs on each CPU are kept apart from the others'."""
    session, other = add_session(database, "A"), add_session(database, "B")
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    add_run(database, session, "ecm", a, tuning=True)
    add_run(database, session, "ecm", b, tuning=True)
    add_run(database, other, "ecm", c)
    add_run(database, session, "ecm", d)

    assert prune_runs(database) == 0
    assert composites(database) == [a, b, c, d]


@pytest.mark.usefixtures("small_limits")
def test_the_composites_in_hand_are_kept(database: StateDatabase) -> None:
    """Test that a composite still in hand is kept whole, as its later runs would otherwise be read as all it had.

    One is a number the running session hasn't ended, another a composite of an assignment kept to resume, and the
    oldest of those ended goes.
    """
    session = add_session(database)
    a, b, c, d, e = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9, 10**20 + 11

    for n in (a, b, c, d, e):
        add_run(database, session, "tf", n)

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (?, ?, 21, 0, ?, ?)",
            [(session, str(a), None, None), (session, str(c), 1.0, "factored")],
        )
        assignment = db.execute(
            "INSERT INTO assignments (backend, n, expires_at) VALUES ('mersenne_ca', ?, 1)", (str(b),)
        ).lastrowid
        _ = db.execute("INSERT INTO composite_progress (assignment_id, n) VALUES (?, ?)", (assignment, str(b)))

    assert prune_runs(database) == 1
    assert composites(database) == [a, b, d, e]


@pytest.mark.usefixtures("small_limits")
def test_failed_runs_dont_crowd_out_those_that_finished(database: StateDatabase) -> None:
    """Test that the latest runs that finished are kept apart from the latest that failed, as only they are costed.

    The latest that finished is kept though two failed since, and of the rest, the latest composite's outcome is fitted.
    """
    session = add_session(database)
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    add_run(database, session, "siqs", a)
    add_run(database, session, "siqs", b)
    add_run(database, session, "siqs", c, outcome="tool_failure")
    add_run(database, session, "siqs", d, outcome="tool_failure")

    assert prune_runs(database) == 1
    assert composites(database) == [b, c, d]


def test_the_latest_composites_are_found_in_the_table_s_order(database: StateDatabase) -> None:
    """Test that the composites whose outcomes are fitted aren't found by reading the runs in runs_n's order.

    Reading a large table a scattered page at a time took over a minute on a compressing filesystem.
    """
    with database.transaction() as db:
        plan = cast(
            "list[tuple[int, int, int, str]]",
            db.execute(
                f"EXPLAIN QUERY PLAN {OUTCOME_COMPOSITES}SELECT n FROM recent",  # ruff: ignore[suspicious-sql-string-construction] (Only a constant is interpolated)
                ("factordb", 1),
            ).fetchall(),
        )

    assert not any("USING INDEX runs_n" in row[3] and "SCAN" in row[3] for row in plan)


def test_only_the_session_starting_keeps_its_numbers(database: StateDatabase) -> None:
    """Test that the numbers of every session but the one starting are deleted, as only its dashboard reads them."""
    old, new = add_session(database), add_session(database)

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, '91', 2, 0)",
            [(old,), (old,), (new,)],
        )

    assert prune_session_numbers(database, new) == 2
    assert count(database, "session_numbers") == 1


def test_a_database_mostly_deleted_is_compacted(database: StateDatabase) -> None:
    """Test that the database is compacted once over COMPACT_SHARE of it is free, giving the space back."""
    old, new = add_session(database), add_session(database)

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, ?, 1000, 0)",
            [(old, str(10**999 + i)) for i in range(1000)],
        )

    size = pages(database)
    tidy_state(database, new)

    assert database.free_share() == pytest.approx(0.0)
    assert pages(database) < size * (1 - retention.COMPACT_SHARE)
    with database.transaction() as db:
        assert cast("tuple[int]", db.execute("PRAGMA journal_size_limit").fetchone()) == (WAL_SIZE_LIMIT,)


def test_a_database_with_little_free_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a database with few free pages isn't rewritten, as freed pages are reused anyway."""
    session = add_session(database)
    vacuum = Mock()
    monkeypatch.setattr(database, "vacuum", vacuum)

    tidy_state(database, session)

    vacuum.assert_not_called()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("ecm_b1", 50000),
        ("digits", 22),
        ("threads", 2),
        ("parameter_set", "fast"),
        ("ecm_stage1_engine", "avx"),
        ("ecm_stage2_engine", "gmp"),
    ],
)
def test_each_group_keeps_its_own_latest_runs(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, column: str, value: object
) -> None:
    """Test that runs differing in any of what their costs are fitted apart by are kept apart, the latest of each."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    session = add_session(database)
    a, b, c = 10**20 + 1, 10**20 + 3, 10**20 + 7

    for n in (a, b, c):
        add_run(database, session, "ecm", n)

    with database.transaction() as db:
        _ = db.execute(f"UPDATE runs SET {column} = ? WHERE n = ?", (value, str(a)))  # ruff: ignore[suspicious-sql-string-construction] (The test's own column names)

    assert prune_runs(database) == 1
    assert composites(database) == [a, c]


def test_each_cpu_keeps_its_own_latest_runs(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the runs of sessions on another CPU are kept apart, the latest of each."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    other, session = add_session(database, "other"), add_session(database)
    a, b, c = 10**20 + 1, 10**20 + 3, 10**20 + 7

    add_run(database, other, "tf", a)
    add_run(database, session, "tf", b)
    add_run(database, session, "tf", c)

    assert prune_runs(database) == 1
    assert composites(database) == [a, c]


def started(database: StateDatabase, session: int, days: float) -> None:
    """Have a session's runs start some days after the epoch."""
    with database.transaction() as db:
        _ = db.execute("UPDATE runs SET started_at = ? WHERE session_id = ?", (days * 86400, session))


@pytest.mark.parametrize(("column", "method"), [("yafu_version", "ecm"), ("cado_nfs_version", "nfs_cado")])
@pytest.mark.parametrize(("idle_days", "kept"), [(29, True), (31, False)])
def test_the_runs_of_a_tool_unused_for_a_month_are_deleted(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, column: str, method: str, idle_days: int, kept: bool
) -> None:
    """Test that a tool version's runs are deleted once it hasn't run for RETIRED_AFTER before the latest run.

    The runs of the steps other tools take are kept, whichever version of it their sessions had.
    """
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    old, new = add_session(database), add_session(database)
    a, b, c = 10**20 + 1, 10**20 + 3, 10**20 + 7

    with database.transaction() as db:
        _ = db.execute(f"UPDATE sessions SET {column} = 'old' WHERE id = ?", (old,))  # ruff: ignore[suspicious-sql-string-construction] (The test's own column names)
        _ = db.execute(f"UPDATE sessions SET {column} = 'new' WHERE id = ?", (new,))  # ruff: ignore[suspicious-sql-string-construction] (The test's own column names)

    add_run(database, old, method, a)
    add_run(database, old, "tf", b)
    add_run(database, new, method, c)
    started(database, new, idle_days)

    assert prune_runs(database) == (0 if kept else 1)
    assert composites(database) == ([a, b, c] if kept else [b, c])


def test_the_runs_of_a_cpu_unused_for_a_month_are_deleted(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that the runs of a CPU no longer run on, as once the state moved to another machine, are deleted."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    old, new = add_session(database, "old"), add_session(database, "new")
    a, b = 10**20 + 1, 10**20 + 3

    add_run(database, old, "tf", a)
    add_run(database, new, "tf", b)
    started(database, new, 31)

    assert prune_runs(database) == 1
    assert composites(database) == [b]


def test_a_break_from_running_deletes_nothing_more(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the runs of tools in use are kept however long ago the latest run was, as after a break."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    session = add_session(database)
    a, b = 10**20 + 1, 10**20 + 3

    with database.transaction() as db:
        _ = db.execute("UPDATE sessions SET yafu_version = 'v'")

    add_run(database, session, "rho", a)
    add_run(database, session, "tf", b)

    assert prune_runs(database) == 0


def test_tools_used_side_by_side_each_keep_their_runs(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the runs of two YAFUs in use at once, as by tune beside a run, or none known, are all kept."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    sessions = [add_session(database) for _ in range(3)]
    numbers = [10**20 + 1, 10**20 + 3, 10**20 + 7]

    with database.transaction() as db:
        _ = db.execute("UPDATE sessions SET yafu_version = 'a' WHERE id = ?", (sessions[0],))
        _ = db.execute("UPDATE sessions SET yafu_version = 'b' WHERE id = ?", (sessions[1],))

    for session, n in zip(sessions, numbers, strict=True):
        add_run(database, session, "ecm", n)
        started(database, session, 40)

    assert prune_runs(database) == 0


def test_the_latest_run_is_never_deleted(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the latest run is kept though nothing reads it, so that its id isn't used again."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    old, new = add_session(database, "old"), add_session(database, "new")
    a, b = 10**20 + 1, 10**20 + 3

    add_run(database, new, "tf", a)
    add_run(database, old, "tf", b)
    started(database, new, 31)

    assert prune_runs(database) == 0
    assert composites(database) == [a, b]


def test_the_latest_runs_read_for_trouble_are_kept_whatever_the_tools(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a final method's latest runs on the CPU are kept, though a replaced YAFU ran them."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 2)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    old, new = add_session(database), add_session(database)
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    with database.transaction() as db:
        _ = db.execute("UPDATE sessions SET yafu_version = 'old' WHERE id = ?", (old,))
        _ = db.execute("UPDATE sessions SET yafu_version = 'new' WHERE id = ?", (new,))

    for n in (a, b, c):
        add_run(database, old, "siqs", n)

    add_run(database, new, "rho", d)

    assert prune_runs(database) == 1
    assert composites(database) == [b, c, d]


def test_contended_runs_dont_crowd_out_those_costed(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the latest runs the costs are fitted from are kept, though later contended runs outnumber them."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    session = add_session(database)
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    for n in (a, b, c, d):
        add_run(database, session, "rho", n)

    with database.transaction() as db:
        _ = db.execute("UPDATE runs SET wall_time = 10, cpu_time = 1 WHERE n IN (?, ?)", (str(c), str(d)))

    assert prune_runs(database) == 2
    assert composites(database) == [b, d]


def test_a_smooth_composite_is_kept_whole_and_left_out_of_the_outcomes(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a composite kept for its smooth run keeps its other runs, so it is still left out of the outcomes."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 1)
    monkeypatch.setattr("factortool.pretesting.MAX_OUTCOMES", 1)
    session = add_session(database)
    a, b, c = 10**20 + 1, 10**20 + 3, 10**20 + 7

    add_run(database, session, "tf", a)
    add_run(database, session, "ecm", a, outcome="smooth")
    add_run(database, session, "tf", b)
    add_run(database, session, "tf", c)
    add_run(database, session, "siqs", c, split=True)
    before = outcomes(database)

    assert prune_runs(database) == 1
    assert composites(database) == [a, c]
    assert count(database, "runs") == 4
    assert outcomes(database) == before


def test_each_backends_fitted_outcomes_are_kept(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that the composites whose outcomes are fitted are kept for every backend, not only the configured one."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 1)
    factordb = add_session(database)

    with database.transaction() as db:
        mersenne_ca = db.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode) VALUES (0, 'mersenne_ca', 'standard')"
        ).lastrowid

    assert mersenne_ca is not None
    a, b, c, d = 10**20 + 1, 10**20 + 3, 10**20 + 7, 10**20 + 9

    add_run(database, factordb, "tf", a)
    add_run(database, factordb, "tf", b)
    add_run(database, mersenne_ca, "tf", c)
    add_run(database, mersenne_ca, "tf", d)

    assert prune_runs(database) == 2
    assert composites(database) == [b, d]


def test_only_the_runs_planned_are_deleted_whatever_is_recorded_meanwhile(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that another connection may record runs while what to delete is worked out, and that they are kept.

    What to keep is worked out without the write lock, so the run's own threads, or tune, may write meanwhile.
    """
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    session = add_session(database)
    a, b = 10**20 + 1, 10**20 + 3
    plan = retention._plan_deletion
    other = StateDatabase(database.path)

    def plan_then_record(db: sqlite3.Connection) -> None:
        plan(db)
        add_run(other, session, "siqs", a)

    monkeypatch.setattr("factortool.retention._plan_deletion", plan_then_record)
    add_run(database, session, "tf", a)
    add_run(database, session, "tf", b)

    try:
        assert prune_runs(database) == 1
    finally:
        other.close()

    assert count(database, "runs WHERE n = '100000000000000000001'") == 1


def test_the_reported_pretesting_of_a_composite_no_longer_kept_is_deleted(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a backend's reported pretesting goes with its composite's runs, but stays while it is in hand."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    session = add_session(database)
    a, b, c = 10**20 + 1, 10**20 + 3, 10**20 + 7

    add_run(database, session, "tf", a)
    add_run(database, session, "tf", b)

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO reported_pretests (backend, n, t_level) VALUES ('mersenne_ca', ?, 20)",
            [(str(a),), (str(b),), (str(c),)],
        )
        _ = db.execute(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, ?, 21, 0)", (session, str(c))
        )

    _ = prune_runs(database)

    with database.transaction() as db:
        rows = cast("list[tuple[str]]", db.execute("SELECT n FROM reported_pretests ORDER BY n").fetchall())

    assert [int(row[0]) for row in rows] == [b, c]


def test_a_step_that_fails_leaves_the_others_to_be_tried(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that failing to delete the old runs is logged, and the numbers of ended sessions are deleted regardless."""
    monkeypatch.setattr("factortool.retention.prune_runs", Mock(side_effect=DatabaseError("database is locked")))
    old, new = add_session(database), add_session(database)

    with database.transaction() as db:
        _ = db.execute("INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, '91', 2, 0)", (old,))

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        tidy_state(database, new)
    finally:
        logger.remove(sink)

    assert count(database, "session_numbers") == 0
    assert [x.split(" in ")[0] for x in messages] == ["Unable to delete the old runs"]


def test_deleting_many_runs_is_said_as_it_starts(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a deletion of many runs, as the first after upgrading is, is logged before it starts."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    monkeypatch.setattr("factortool.retention.MANY_RUNS", 2)
    monkeypatch.setattr("factortool.retention.DELETED_AT_ONCE", 1)
    session = add_session(database)

    for n in range(10**20 + 1, 10**20 + 9, 2):
        add_run(database, session, "tf", n)

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        assert prune_runs(database) == 3
    finally:
        logger.remove(sink)

    assert [x.split(" from ")[0] for x in messages] == ["Deleting 3 old runs"]
    assert count(database, "runs") == 1


def test_numbers_factored_over_an_hour_ago_are_deleted_but_the_latest(database: StateDatabase) -> None:
    """Test that only the numbers a dashboard counts as recent are kept of those factored, and the latest taken on.

    The latest is kept so that the next number is written with a later id, as the dashboard counts those past it.
    """
    session = add_session(database)
    now = 10000.0

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (?, '91', 2, 0, ?, ?)",
            [
                (session, 1.0, "factored"),
                (session, 1.0, "failed"),
                (session, now - 60, "factored"),
                (session, None, None),
                (session, 1.0, "factored"),
            ],
        )

    assert prune_factored_numbers(database, now) == 1
    assert count(database, "session_numbers") == 4


@pytest.mark.parametrize(
    ("query", "parameters"), [(retention._KEPT_LATEST, (1, 1)), (retention._KEPT_FOR_TROUBLE, (1,))]
)
def test_the_runs_kept_are_found_in_the_table_s_order(
    database: StateDatabase, query: str, parameters: tuple[int, ...]
) -> None:
    """Test that the runs to keep aren't found by reading the runs in an index's order, slow on ZFS."""
    with database.transaction(write=False) as db:
        _ = db.execute("CREATE TEMP TABLE kept_composites (n TEXT PRIMARY KEY) WITHOUT ROWID")
        plan = cast("list[tuple[int, int, int, str]]", db.execute(f"EXPLAIN QUERY PLAN {query}", parameters).fetchall())
        _ = db.execute("DROP TABLE temp.kept_composites")

    assert not any("runs USING INDEX" in row[3] for row in plan)


def test_a_stopped_tidy_leaves_the_rest_for_the_next_session(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a tidy stopped, as by an interrupt, deletes no more runs and doesn't compact the database."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.TROUBLE_RUNS", 0)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 0)
    monkeypatch.setattr("factortool.retention.DELETED_AT_ONCE", 1)
    monkeypatch.setattr(database, "vacuum", vacuum := Mock())
    session = add_session(database)

    for n in range(10**20 + 1, 10**20 + 9, 2):
        add_run(database, session, "tf", n)

    calls = iter([False, True])
    tidy_state(database, session, lambda: next(calls, True))

    assert count(database, "runs") == 3
    vacuum.assert_not_called()


@pytest.mark.parametrize("method", ["tf", "rho", "ecm", "siqs"])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(("wall_time", "cpu_time"), [(0.0, None), (0.5, 0.1), (2.0, None), (2.0, 1.5), (10.0, 9.0)])
@pytest.mark.parametrize("outcome", ["split", "no_factor", "tool_failure"])
@pytest.mark.parametrize("rescue", [0, 1])
@pytest.mark.parametrize(("b1", "curves"), [(11000, 10), (11000, 0), (LEGACY_ECM_STARTUP_B1, 10)])
def test_the_runs_costed_are_told_as_the_costs_tell_them(
    database: StateDatabase,
    method: str,
    threads: int,
    wall_time: float,
    cpu_time: float | None,
    outcome: str,
    rescue: int,
    b1: int,
    curves: int,
) -> None:
    """Test that the runs ranked as those whose costs are fitted are those the costs fit (costs.usable_runs)."""
    session = add_session(database)
    add_run(database, session, method, 10**20 + 1, outcome=outcome)

    with database.transaction() as db:
        _ = db.execute("UPDATE sessions SET yafu_version = 'v'")
        _ = db.execute(
            "UPDATE runs SET threads = ?, wall_time = ?, cpu_time = ?, rescue = ?, ecm_b1 = ?, ecm_curves = ?",
            (
                threads,
                wall_time,
                cpu_time,
                rescue,
                b1 if method == "ecm" else None,
                curves if method == "ecm" else None,
            ),
        )
        (usable,) = cast("tuple[int]", db.execute(f"SELECT {retention._USABLE} FROM runs").fetchone())  # ruff: ignore[suspicious-sql-string-construction] (Only a constant is interpolated)

    assert bool(usable) == bool(usable_runs(load_cost_runs(database, Versions(None, "v", None))))
