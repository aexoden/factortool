# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the state database."""

from __future__ import annotations

import contextlib
import sqlite3
import threading

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

import pytest

from factortool.database import (
    SCHEMA,
    SCHEMA_VERSION,
    DatabaseError,
    StateDatabase,
    UnusableDatabaseError,
    decode_factors,
    encode_factors,
)


@pytest.fixture
def database(tmp_path: Path) -> Generator[StateDatabase]:
    """Provide a new database, closed once the test ends.

    Yields:
        StateDatabase: The database.
    """
    opened = StateDatabase(tmp_path / "factortool.db")

    try:
        yield opened
    finally:
        opened.close()


def test_a_new_database_has_the_current_schema(tmp_path: Path) -> None:
    """Test that opening a missing database creates it, along with its directory, at the current schema version."""
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        assert database._user_version() == SCHEMA_VERSION
        assert (tmp_path / "state" / "factortool.db").is_file()
    finally:
        database.close()


def test_commits_wait_for_the_disk_only_at_checkpoints(database: StateDatabase) -> None:
    """Test that the database uses WAL with the NORMAL sync level, so that a commit doesn't wait for the disk."""
    with database.transaction() as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        # NORMAL is level 1.
        assert db.execute("PRAGMA synchronous").fetchone() == (1,)


def test_reopening_keeps_the_data(tmp_path: Path) -> None:
    """Test that a committed transaction is still there when the database is opened again."""
    path = tmp_path / "factortool.db"
    database = StateDatabase(path)

    with database.transaction() as db:
        _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 5.0)")

    database.close()

    reopened = StateDatabase(path)

    try:
        with reopened.transaction() as db:
            assert db.execute("SELECT backend, until FROM rate_limits").fetchall() == [("factordb", 5.0)]
    finally:
        reopened.close()


def test_a_failed_transaction_is_rolled_back(database: StateDatabase) -> None:
    """Test that an exception in a transaction leaves nothing of it behind."""

    def insert_then_fail() -> None:
        with database.transaction() as db:
            _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 5.0)")
            raise RuntimeError

    with pytest.raises(RuntimeError):
        insert_then_fail()

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM rate_limits").fetchone() == (0,)


def test_a_failed_statement_raises_a_database_error(database: StateDatabase) -> None:
    """Test that SQLite's errors surface as DatabaseError, an OSError, so callers treat them as failed writes."""
    with pytest.raises(DatabaseError), database.transaction() as db:
        _ = db.execute("INSERT INTO tool_failure_streaks (method, streak) VALUES ('siqs', 0)")

    assert issubclass(DatabaseError, OSError)


def test_the_database_cant_be_compacted_within_a_transaction(database: StateDatabase) -> None:
    """Test that compacting within a transaction is refused, as VACUUM can't run in one."""
    with pytest.raises(DatabaseError), database.transaction():
        database.vacuum()


def test_a_nested_transaction_joins_the_outer_one(database: StateDatabase) -> None:
    """Test that a transaction started inside another is part of it, and is rolled back with it."""

    def insert_nested_then_fail() -> None:
        with database.transaction() as outer:
            with database.transaction() as inner:
                _ = inner.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 5.0)")

            assert outer.execute("SELECT COUNT(*) FROM rate_limits").fetchone() == (1,)
            raise RuntimeError

    with pytest.raises(RuntimeError):
        insert_nested_then_fail()

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM rate_limits").fetchone() == (0,)


def test_transactions_on_several_threads_run_one_at_a_time(database: StateDatabase) -> None:
    """Test that the shared connection can be used from several threads without losing an update."""
    with database.transaction() as db:
        _ = db.execute("INSERT INTO tool_failure_streaks (method, streak) VALUES ('siqs', 1)")

    def increment() -> None:
        for _ in range(50):
            with database.transaction() as db:
                (streak,) = cast("tuple[int]", db.execute("SELECT streak FROM tool_failure_streaks").fetchone())
                _ = db.execute("UPDATE tool_failure_streaks SET streak = ?", (streak + 1,))

    threads = [threading.Thread(target=increment) for _ in range(4)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    with database.transaction() as db:
        assert db.execute("SELECT streak FROM tool_failure_streaks").fetchone() == (201,)


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    """Test that a database from a newer version of factortool is left alone rather than misread."""
    path = tmp_path / "factortool.db"
    StateDatabase(path).close()

    with contextlib.closing(sqlite3.connect(path, autocommit=True)) as connection:
        _ = connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

    with pytest.raises(UnusableDatabaseError, match="newer version"):
        _ = StateDatabase(path)


def test_cado_nfs_runs_recorded_without_their_workers_lose_their_cpu_time(tmp_path: Path) -> None:
    """Test that upgrading clears the CPU time of earlier runs of CADO-NFS, which left out its workers, and no other."""
    path = tmp_path / "factortool.db"
    version = next(i for i, script in enumerate(SCHEMA) if "UPDATE runs SET cpu_time = NULL" in script)

    with contextlib.closing(sqlite3.connect(path, autocommit=True)) as connection:
        _ = connection.executescript("".join(SCHEMA[:version]) + f"PRAGMA user_version = {version};")
        _ = connection.executemany(
            "INSERT INTO runs (method, n, digits, started_at, cpu_time, threads, outcome) "
            "VALUES (?, '15', 2, 0.0, ?, 1, 'split')",
            [("nfs_cado", 2.0), ("siqs", 3.0)],
        )

    upgraded = StateDatabase(path)

    try:
        with upgraded.transaction() as db:
            rows = db.execute("SELECT method, cpu_time FROM runs ORDER BY id").fetchall()

        assert rows == [("nfs_cado", None), ("siqs", 3.0)]
    finally:
        upgraded.close()


def test_upgrading_drops_the_jobs_sessions_were_running(tmp_path: Path) -> None:
    """Test that upgrading drops the table of the jobs sessions were running, those an earlier one left with it."""
    path = tmp_path / "factortool.db"
    version = next(i for i, script in enumerate(SCHEMA) if script.strip().endswith("DROP TABLE active_jobs;"))

    with contextlib.closing(sqlite3.connect(path, autocommit=True)) as connection:
        _ = connection.executescript("".join(SCHEMA[:version]) + f"PRAGMA user_version = {version};")
        _ = connection.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode) VALUES (0.0, 'factordb', 'standard')"
        )
        _ = connection.execute(
            "INSERT INTO active_jobs (session_id, id, cpu_set, label, started_at) VALUES (1, 0, '0', 'SIQS', 0.0)"
        )

    upgraded = StateDatabase(path)

    try:
        with upgraded.transaction() as db:
            rows = cast(
                "list[tuple[str]]", db.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall()
            )
            tables = {x for (x,) in rows}

        assert "active_jobs" not in tables
        assert "sessions" in tables
        assert upgraded._user_version() == SCHEMA_VERSION
    finally:
        upgraded.close()


def test_a_file_that_is_not_a_database_is_refused(tmp_path: Path) -> None:
    """Test that a file that isn't a database is reported rather than overwritten."""
    path = tmp_path / "factortool.db"
    _ = path.write_bytes(b"not a database, but long enough to have a header that SQLite will read" * 2)

    with pytest.raises(UnusableDatabaseError, match="Move it aside"):
        _ = StateDatabase(path)


def test_factors_are_stored_once_with_their_multiplicity() -> None:
    """Test that repeated factors are grouped, and expand back to the same list."""
    factors = [3, 2, 3, 10**30 + 57]
    encoded = encode_factors(factors)

    assert encoded == [("2", 1), ("3", 2), (str(10**30 + 57), 1)]
    assert decode_factors(encoded) == sorted(factors)


def test_deleting_a_record_deletes_what_belongs_to_it(database: StateDatabase) -> None:
    """Test that foreign keys are enforced, so an assignment's factors and progress go with it."""
    with database.transaction() as db:
        _ = db.execute("INSERT INTO assignments (id, backend, n, expires_at) VALUES (1, 'mersenne_ca', '15015', 1.0)")
        _ = db.execute("INSERT INTO assignment_factors VALUES (1, '1001', 1)")
        _ = db.execute("INSERT INTO composite_progress (id, assignment_id, n) VALUES (1, 1, '1001')")
        _ = db.execute("INSERT INTO completed_pretests VALUES (1, 'tf')")
        _ = db.execute("INSERT INTO ecm_work (progress_id, position, b1, curves) VALUES (1, 0, 11000, 16)")
        _ = db.execute("DELETE FROM assignments")

        for table in ("assignment_factors", "composite_progress", "completed_pretests", "ecm_work"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)  # ruff: ignore[suspicious-sql-string-construction] (A fixed table name)


def test_an_interrupted_transaction_leaves_none_open(database: StateDatabase) -> None:
    """Test that an interrupt inside a transaction rolls it back, so the next one starts afresh and commits."""

    def interrupted() -> None:
        with database.transaction() as db:
            _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 5.0)")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        interrupted()

    with database.transaction() as db:
        _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('mersenne_ca', 6.0)")

    database.close()
    reopened = StateDatabase(database.path)

    try:
        with reopened.transaction() as db:
            assert db.execute("SELECT backend FROM rate_limits").fetchall() == [("mersenne_ca",)]
    finally:
        reopened.close()


def test_a_database_opened_again_keeps_its_schema(database: StateDatabase) -> None:
    """Test that opening a database already at the current schema leaves it as it is."""
    with database.transaction() as db:
        _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 5.0)")

    again = StateDatabase(database.path)

    try:
        assert again._user_version() == SCHEMA_VERSION

        with again.transaction() as db:
            assert db.execute("SELECT COUNT(*) FROM rate_limits").fetchone() == (1,)
    finally:
        again.close()


def test_a_database_opened_to_read_only_is_not_changed(tmp_path: Path) -> None:
    """Test that a database opened to read only is read but not written, and must exist and be up to date."""
    path = tmp_path / "factortool.db"

    with pytest.raises(UnusableDatabaseError):
        _ = StateDatabase(path, read_only=True)

    assert not path.exists()

    StateDatabase(path).close()
    reader = StateDatabase(path, read_only=True)

    try:
        with reader.transaction() as db:
            assert db.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)

        with pytest.raises(DatabaseError), reader.transaction() as db:
            _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('x', 0)")
    finally:
        reader.close()


def test_upgrading_keeps_every_run_and_its_factors_and_allows_runaways(tmp_path: Path) -> None:
    """Test that the upgrade letting a run be recorded as run away keeps the runs, their factors, and their columns.

    The runs' columns keep their constraints, a run's session being unset when the session is deleted, and gain whether
    a run is a rescue, as the composites' progress does, none being one.
    """
    path = tmp_path / "factortool.db"
    version = next(i for i, script in enumerate(SCHEMA) if "'runaway'" in script)

    with contextlib.closing(sqlite3.connect(path, autocommit=True)) as connection:
        _ = connection.executescript("".join(SCHEMA[:version]) + f"PRAGMA user_version = {version};")
        _ = connection.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode) VALUES (0.0, 'factordb', 'standard')"
        )
        _ = connection.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, cpu_time, threads, outcome, ecm_b1, fresh, "
            "ecm_check) VALUES (1, 'ecm', '15', 2, 0.0, 2.0, 1, 'split', 11000, 1, 0)"
        )
        _ = connection.execute("INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (1, '3', 1), (1, '5', 1)")
        _ = connection.execute("INSERT INTO assignments (backend, n, expires_at) VALUES ('mersenne_ca', '1001', 0.0)")
        _ = connection.execute("INSERT INTO composite_progress (assignment_id, n) VALUES (1, '1001')")
        columns = connection.execute("SELECT name FROM pragma_table_info('runs')").fetchall()

    upgraded = StateDatabase(path)

    try:
        with upgraded.transaction() as db:
            assert db.execute("SELECT name FROM pragma_table_info('runs')").fetchall() == [*columns, ("rescue",)]
            assert db.execute("SELECT method, cpu_time, ecm_b1, fresh, rescue FROM runs").fetchall() == [
                ("ecm", 2.0, 11000, 1, 0)
            ]
            assert db.execute("SELECT factor FROM run_factors ORDER BY factor").fetchall() == [("3",), ("5",)]
            assert db.execute("SELECT rescue FROM composite_progress").fetchall() == [(0,)]
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
            _ = db.execute(
                "INSERT INTO runs (method, n, digits, started_at, threads, outcome, rescue) "
                "VALUES ('siqs', '21', 2, 0.0, 1, 'runaway', 1), ('ecm', '21', 2, 0.0, 1, 'smooth', 0)"
            )
            _ = db.execute("DELETE FROM sessions WHERE id = 1")
            assert db.execute("SELECT session_id FROM runs WHERE id = 1").fetchall() == [(None,)]
            _ = db.execute("DELETE FROM runs WHERE id = 1")
            assert db.execute("SELECT COUNT(*) FROM run_factors").fetchone() == (0,)
            indexes = cast(
                "list[tuple[str]]", db.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
            )
            assert {x for (x,) in indexes} >= {"runs_method_digits", "runs_n"}
    finally:
        upgraded.close()


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO runs (method, n, digits, started_at, threads, outcome) VALUES ('siqs', '21', 2, 0, 1, 'other')",
        (
            "INSERT INTO runs (method, n, digits, started_at, threads, outcome, tuning) "
            "VALUES ('siqs', '21', 2, 0, 1, 'split', 2)"
        ),
        (
            "INSERT INTO runs (method, n, digits, started_at, threads, outcome, fresh) "
            "VALUES ('siqs', '21', 2, 0, 1, 'split', 2)"
        ),
        (
            "INSERT INTO runs (method, n, digits, started_at, threads, outcome, ecm_check) "
            "VALUES ('siqs', '21', 2, 0, 1, 'split', 2)"
        ),
        (
            "INSERT INTO runs (method, n, digits, started_at, threads, outcome, rescue) "
            "VALUES ('siqs', '21', 2, 0, 1, 'split', 2)"
        ),
        "INSERT INTO runs (method, n, digits, started_at, outcome) VALUES ('siqs', '21', 2, 0, 'split')",
        "INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (1, '3', 0)",
        "INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (99, '3', 1)",
        "INSERT INTO composite_progress (assignment_id, n, rescue) VALUES (1, '1003', 2)",
    ],
    ids=["outcome", "tuning", "fresh", "ecm_check", "rescue", "threads", "multiplicity", "run", "progress"],
)
def test_the_upgraded_runs_keep_their_constraints(database: StateDatabase, statement: str) -> None:
    """Test that the runs, their factors and the composites' progress refuse what they refused before the upgrade."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO runs (method, n, digits, started_at, threads, outcome) VALUES ('ecm', '15', 2, 0, 1, 'split')"
        )
        _ = db.execute("INSERT INTO assignments (backend, n, expires_at) VALUES ('mersenne_ca', '1001', 0.0)")

    with pytest.raises(DatabaseError, match="constraint failed"), database.transaction() as db:
        _ = db.execute(statement)


def test_a_transaction_that_writes_cant_join_one_that_doesnt(database: StateDatabase) -> None:
    """Test that a transaction that writes is refused within one that doesn't, whose first write could fail at once."""
    with database.transaction(write=False), pytest.raises(DatabaseError), database.transaction():
        pass

    with database.transaction(), database.transaction(write=False) as db:
        _ = db.execute("CREATE TEMP TABLE scratch (x)")
