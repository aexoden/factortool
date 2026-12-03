# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the store of pending submissions."""

from __future__ import annotations

import time

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlite3 import Connection

    from factortool.database import StateDatabase

import pytest

from factortool import submissions
from factortool.database import DatabaseError
from factortool.submissions import Submission, SubmissionStore

FIFTEEN = Submission(n=15, prime_factors=(3, 5), composite_factors=(), expires_at=1.0)
PARTIAL = Submission(n=15015, prime_factors=(3, 5), composite_factors=(1001,), expires_at=2.0)
LARGE = Submission(n=10**150 + 7, prime_factors=(7,), composite_factors=((10**150 + 7) // 7,), expires_at=3.0)
SQUARE = Submission(n=9 * 25 * 7, prime_factors=(3, 3, 5, 5, 7), composite_factors=(), expires_at=4.0)


def reloaded(database: StateDatabase, backend: str = "factordb") -> list[Submission]:
    """Read the stored submissions as the next run would.

    Returns:
        list[Submission]: The backend's pending submissions.
    """
    return SubmissionStore(database, backend).load()


def test_an_empty_store_has_nothing_pending(database: StateDatabase) -> None:
    """Test that a store nothing was added to is empty."""
    store = SubmissionStore(database, "factordb")

    assert store.load() == []
    assert store.pending_count == 0
    assert store.rate_limited_until == pytest.approx(0.0)


def test_unresolved_submissions_survive_without_closing(database: StateDatabase) -> None:
    """Test that a run that ends without any cleanup still leaves its unresolved submissions to the next."""
    store = SubmissionStore(database, "factordb")
    assert store.add([FIFTEEN, PARTIAL, LARGE, SQUARE])
    store.resolve([PARTIAL])

    assert store.pending_count == 3
    assert reloaded(database) == [FIFTEEN, LARGE, SQUARE]


def test_a_later_submission_replaces_an_earlier_one(database: StateDatabase) -> None:
    """Test that queueing a composite again keeps only its latest factorization, at the back of the queue."""
    complete = Submission(n=15015, prime_factors=(3, 5, 7, 11, 13), composite_factors=(), expires_at=4.0)
    store = SubmissionStore(database, "factordb")
    assert store.add([PARTIAL, FIFTEEN, complete])

    assert reloaded(database) == [FIFTEEN, complete]


def test_resolving_an_earlier_submission_keeps_a_later_one(database: StateDatabase) -> None:
    """Test that an older factorization being resolved does not discard a newer one for the same composite."""
    complete = Submission(n=15015, prime_factors=(3, 5, 7, 11, 13), composite_factors=(), expires_at=4.0)
    store = SubmissionStore(database, "factordb")
    assert store.add([PARTIAL])
    assert store.add([complete])
    store.resolve([PARTIAL])

    assert store.pending_count == 1
    assert reloaded(database) == [complete]

    store.resolve([complete])

    assert store.pending_count == 0
    assert reloaded(database) == []

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM submission_factors").fetchone() == (0,)


def test_other_backends_submissions_are_kept_but_not_returned(database: StateDatabase) -> None:
    """Test that switching backends neither submits nor discards what the other backend left unsent."""
    assert SubmissionStore(database, "mersenne_ca").add([PARTIAL])

    store = SubmissionStore(database, "factordb")
    assert store.load() == []
    assert store.pending_count == 0

    assert store.add([FIFTEEN])
    store.resolve([PARTIAL])
    store.close()

    assert reloaded(database, "mersenne_ca") == [PARTIAL]
    assert reloaded(database) == [FIFTEEN]


def test_a_rate_limit_is_kept_until_it_ends(database: StateDatabase) -> None:
    """Test that a rate limit still in effect reaches the next run, and one that has ended is dropped."""
    rate_limited_until = time.time() + 600.0
    store = SubmissionStore(database, "factordb")
    store.note_rate_limit(time.time() + 60.0)
    store.note_rate_limit(rate_limited_until)

    assert store.rate_limited_until == rate_limited_until

    later = SubmissionStore(database, "factordb")
    _ = later.load()

    assert later.rate_limited_until == rate_limited_until

    other = SubmissionStore(database, "mersenne_ca")
    _ = other.load()

    assert other.rate_limited_until == pytest.approx(0.0)

    later.note_rate_limit(time.time() - 1.0)
    later.close()

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM rate_limits").fetchone() == (0,)


def fail_inserts(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """Make the next inserts of a submission fail as if the disk were full."""
    remaining = [count]
    real_insert = submissions.insert_submission

    def insert(db: Connection, backend: str, submission: Submission) -> None:
        if remaining[0] > 0:
            remaining[0] -= 1
            message = "disk full"
            raise DatabaseError(message)

        real_insert(db, backend, submission)

    monkeypatch.setattr(submissions, "insert_submission", insert)


def test_a_failure_to_record_does_not_lose_the_submission(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a submission that could not be stored is stored when the store is closed."""
    store = SubmissionStore(database, "factordb")
    fail_inserts(monkeypatch, 1)

    assert not store.add([FIFTEEN])
    assert store.pending_count == 1
    assert reloaded(database) == []

    store.close()

    assert reloaded(database) == [FIFTEEN]


def test_a_failed_write_is_repaired_by_the_next_write(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a write after a failed one stores every pending submission, the failed one included."""
    store = SubmissionStore(database, "factordb")
    fail_inserts(monkeypatch, 1)

    assert not store.add([FIFTEEN])
    assert store.add([PARTIAL])
    assert reloaded(database) == [FIFTEEN, PARTIAL]


def test_writes_are_not_reported_as_recorded_until_the_store_is_repaired(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that every write fails while the pending submissions cannot be stored."""
    store = SubmissionStore(database, "factordb")
    fail_inserts(monkeypatch, 2)

    assert not store.add([FIFTEEN])
    assert not store.add([PARTIAL])
    assert store.add([LARGE])
    assert reloaded(database) == [FIFTEEN, PARTIAL, LARGE]


def test_a_failed_write_is_rolled_back(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a write that fails partway stores none of its submissions, rather than some of them."""
    store = SubmissionStore(database, "factordb")
    real_insert = submissions.insert_submission

    def insert_then_fail(db: Connection, backend: str, submission: Submission) -> None:
        real_insert(db, backend, submission)

        if submission == PARTIAL:
            message = "disk full"
            raise DatabaseError(message)

    monkeypatch.setattr(submissions, "insert_submission", insert_then_fail)

    assert not store.add([FIFTEEN, PARTIAL])
    assert reloaded(database) == []


def test_a_submission_queued_again_after_a_failed_write_goes_to_the_back(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that storing every submission after a failed write keeps the order they were queued in."""
    complete = Submission(n=15015, prime_factors=(3, 5, 7, 11, 13), composite_factors=(), expires_at=4.0)
    store = SubmissionStore(database, "factordb")
    assert store.add([PARTIAL, FIFTEEN])
    fail_inserts(monkeypatch, 1)

    assert not store.add([complete])

    store.close()

    assert reloaded(database) == [FIFTEEN, complete]
