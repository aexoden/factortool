# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for unfinished assignment persistence."""

from __future__ import annotations

import time

from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from sqlite3 import Connection

    from factortool.database import StateDatabase

import pytest

from factortool import assignments
from factortool.assignments import Assignment, AssignmentStore, read_assignments
from factortool.database import DatabaseError
from factortool.progress import CompositeProgress, EcmWork

from .helpers import schedule_work

# How long mersenne.ca reserves an assignment.
LIFETIME = 3600.0


def assigned(*composites: int, lifetime: float = LIFETIME) -> list[Assignment]:
    """Build assignments for the given composites that expire after the given lifetime.

    Returns:
        list[Assignment]: The assignments, with no factors found.
    """
    expires_at = time.time() + lifetime

    return [Assignment(n=n, expires_at=expires_at) for n in composites]


def stored(database: StateDatabase, backend: str = "mersenne_ca") -> list[Assignment]:
    """Read the stored assignments as they stand, expired ones included.

    Returns:
        list[Assignment]: The assignments, smallest composite first.
    """
    with database.transaction() as db:
        return read_assignments(db, backend)


def test_load_returns_nothing_when_nothing_is_stored(database: StateDatabase) -> None:
    """Test that loading with nothing stored returns an empty list."""
    assert AssignmentStore(database, "mersenne_ca").load() == []


def test_record_and_load_round_trip(database: StateDatabase) -> None:
    """Test that recording and then loading returns the same assignments, smallest composite first."""
    first, second = assigned(101, 103)
    AssignmentStore(database, "mersenne_ca").record([second, first])

    assert AssignmentStore(database, "mersenne_ca").load() == [first, second]


def test_factors_found_so_far_round_trip(database: StateDatabase) -> None:
    """Test that the factors found for an unfinished composite, repeated ones included, carry over."""
    assignment = Assignment(n=15015 * 9, expires_at=time.time() + LIFETIME, factors=(3, 3, 3, 5, 1001))
    AssignmentStore(database, "mersenne_ca").record([assignment])

    assert AssignmentStore(database, "mersenne_ca").load() == [assignment]


def test_progress_on_each_composite_round_trips(database: StateDatabase) -> None:
    """Test that the work done on each unfinished composite is carried over with its assignment, in order.

    That includes a tool running away on one, which has it finished by YAFU's factor().
    """
    avx = EcmWork(b1=11000, curves=16, b2=1784474)
    progress = (
        CompositeProgress(n=1001, completed=frozenset({"tf", "rho"}), ecm_work=(*schedule_work(12), avx)),
        CompositeProgress(
            n=1003, completed=frozenset({"tf"}), depth_weights=(0.25, 0.75), reported_t_level=24.8, rescue=True
        ),
    )
    assignment = Assignment(
        n=15015 * 1003, expires_at=time.time() + LIFETIME, factors=(3, 5, 1001, 1003), progress=progress
    )
    AssignmentStore(database, "mersenne_ca").record([assignment])

    assert AssignmentStore(database, "mersenne_ca").load() == [assignment]


def test_every_change_is_stored_at_once(database: StateDatabase) -> None:
    """Test that the stored state follows each recorded assignment, update and release without waiting for the end."""
    store = AssignmentStore(database, "mersenne_ca")
    first, second = assigned(101, 15015)

    store.record([first, second])
    assert stored(database) == [first, second]

    progress = second.model_copy(update={"factors": (3, 5, 1001)})
    store.record([progress])
    assert stored(database) == [first, progress]

    store.release([101])
    assert stored(database) == [progress]


def test_an_unchanged_assignment_is_not_written_again(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that recording what is already recorded, or releasing what is not tracked, writes nothing."""
    store = AssignmentStore(database, "mersenne_ca")
    assignments = assigned(101, 103)
    store.record(assignments)

    transaction = Mock()
    monkeypatch.setattr(database, "transaction", transaction)

    store.record(assignments)
    store.release([107])

    transaction.assert_not_called()


def test_loading_tracks_the_assignments_it_resumes(database: StateDatabase) -> None:
    """Test that a resumed assignment stays stored as other assignments are recorded."""
    resumed, fetched = assigned(101, 103)
    AssignmentStore(database, "mersenne_ca").record([resumed])

    store = AssignmentStore(database, "mersenne_ca")
    _ = store.load()
    store.record([fetched])

    assert stored(database) == [resumed, fetched]


def fail_inserts(monkeypatch: pytest.MonkeyPatch, count: int | None = None) -> None:
    """Make storing an assignment fail as if the disk were full, the given number of times or always."""
    real_insert = assignments.insert_assignment
    remaining = [count]

    def insert(db: Connection, backend: str, assignment: Assignment) -> None:
        if remaining[0] is None or remaining[0] > 0:
            if remaining[0] is not None:
                remaining[0] -= 1

            message = "disk full"
            raise DatabaseError(message)

        real_insert(db, backend, assignment)

    monkeypatch.setattr(assignments, "insert_assignment", insert)


def test_a_failure_to_record_is_logged_once_and_the_run_continues(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that the database failing mid-run neither raises nor floods the log, and closing the store raises."""
    error = Mock()
    monkeypatch.setattr("factortool.assignments.logger.error", error, raising=True)
    fail_inserts(monkeypatch)
    store = AssignmentStore(database, "mersenne_ca")

    store.record(assigned(101))
    store.record(assigned(103))
    store.release([101])

    assert error.call_count == 1

    with pytest.raises(DatabaseError, match="disk full"):
        store.close()


def test_a_failed_write_is_repaired_by_the_next_write(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a write after a failed one stores every tracked assignment, the failed one included."""
    fail_inserts(monkeypatch, 1)
    store = AssignmentStore(database, "mersenne_ca")
    first, second = assigned(101, 103)

    store.record([first])
    assert stored(database) == []

    store.record([second])
    assert stored(database) == [first, second]


def test_close_drops_expired_assignments(database: StateDatabase) -> None:
    """Test that closing the store at the end of a run leaves only the assignments still held."""
    store = AssignmentStore(database, "mersenne_ca")
    (expired,) = assigned(101, lifetime=-1.0)
    (held,) = assigned(103)
    store.record([expired, held])

    store.close()

    assert stored(database) == [held]


def test_load_ignores_another_backends_assignments(database: StateDatabase) -> None:
    """Test that loading ignores, but keeps, the assignments of a different backend."""
    AssignmentStore(database, "mersenne_ca").record(assigned(101, 103))

    assert AssignmentStore(database, "factordb").load() == []
    assert [x.n for x in stored(database)] == [101, 103]


# Remaining lifetimes either side of the expiry. Nothing is held back for being merely close to it.
AROUND_EXPIRY = [(-1.0, False), (60.0, True)]


@pytest.mark.parametrize(("remaining", "kept"), AROUND_EXPIRY)
def test_load_discards_only_an_expired_assignment(database: StateDatabase, remaining: float, *, kept: bool) -> None:
    """Test that loading discards an assignment once it has expired, and not merely for being close to it."""
    AssignmentStore(database, "mersenne_ca").record(assigned(101, lifetime=remaining))

    assert [x.n for x in AssignmentStore(database, "mersenne_ca").load()] == ([101] if kept else [])
    assert [x.n for x in stored(database)] == ([101] if kept else [])


def test_load_discards_every_backends_expired_assignments(database: StateDatabase) -> None:
    """Test that another backend's expired assignments are removed, as nothing else would ever remove them."""
    AssignmentStore(database, "other").record([*assigned(101, lifetime=-1.0), *assigned(103)])

    assert AssignmentStore(database, "mersenne_ca").load() == []
    assert [x.n for x in stored(database, "other")] == [103]
