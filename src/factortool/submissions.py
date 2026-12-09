# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Persistence for factorizations that have not yet been submitted."""

from __future__ import annotations

import time

from typing import TYPE_CHECKING, ClassVar, cast, override

if TYPE_CHECKING:
    from collections.abc import Iterable
    from sqlite3 import Connection

    from factortool.database import StateDatabase

from pydantic import BaseModel, ConfigDict

from factortool.database import TrackedStore, decode_factors, encode_factors
from factortool.util import is_prime


class Submission(BaseModel):
    """A factorization, complete or partial, ready for submission."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    n: int
    prime_factors: tuple[int, ...]
    composite_factors: tuple[int, ...]
    expires_at: float


def insert_submission(db: Connection, backend: str, submission: Submission) -> None:
    """Store a submission for a backend, replacing any stored for the same number."""
    _ = db.execute("DELETE FROM submissions WHERE backend = ? AND n = ?", (backend, str(submission.n)))
    cursor = db.execute(
        "INSERT INTO submissions (backend, n, expires_at) VALUES (?, ?, ?)",
        (backend, str(submission.n), submission.expires_at),
    )
    _ = db.executemany(
        "INSERT INTO submission_factors (submission_id, factor, multiplicity) VALUES (?, ?, ?)",
        [
            (cursor.lastrowid, factor, multiplicity)
            for factor, multiplicity in encode_factors((*submission.prime_factors, *submission.composite_factors))
        ],
    )


def set_rate_limit(db: Connection, backend: str, rate_limited_until: float) -> None:
    """Store when a backend's rate limit ends."""
    _ = db.execute("INSERT OR REPLACE INTO rate_limits (backend, until) VALUES (?, ?)", (backend, rate_limited_until))


class SubmissionStore(TrackedStore):
    """The submissions queued for a backend, stored as each is queued and removed once resolved.

    Other backends' submissions are kept but never returned.
    """

    def __init__(self, database: StateDatabase, backend_name: str) -> None:
        """Initialize the store for the given backend."""
        super().__init__(database, backend_name, "pending submissions")
        self._pending: dict[int, Submission] = {}
        self._rate_limited_until: float = 0.0

    @property
    def pending_count(self) -> int:
        """The number of pending submissions for this backend."""
        with self._lock:
            return len(self._pending)

    def pending_numbers(self) -> frozenset[int]:
        """Give the numbers whose submissions are pending, which a fetch leaves out, as their results aren't yet sent.

        Returns:
            frozenset[int]: The numbers.
        """
        with self._lock:
            return frozenset(self._pending)

    @property
    def rate_limited_until(self) -> float:
        """When the backend's most recently recorded rate limit ends, as a timestamp."""
        with self._lock:
            return self._rate_limited_until

    def load(self) -> list[Submission]:
        """Read the submissions and rate limit left by previous runs.

        Returns:
            list[Submission]: The pending submissions for this backend, in the order they were queued.

        Raises:
            DatabaseError: If the submissions cannot be read.
        """
        with self._database.transaction() as db:
            rows = cast(
                "list[tuple[int, str, float]]",
                db.execute(
                    "SELECT id, n, expires_at FROM submissions WHERE backend = ? ORDER BY id", (self._backend_name,)
                ).fetchall(),
            )
            submissions: list[Submission] = []

            for submission_id, n, expires_at in rows:
                factors = decode_factors(
                    cast(
                        "list[tuple[str, int]]",
                        db.execute(
                            "SELECT factor, multiplicity FROM submission_factors WHERE submission_id = ?",
                            (submission_id,),
                        ).fetchall(),
                    )
                )
                submissions.append(
                    Submission(
                        n=int(n),
                        prime_factors=tuple(x for x in factors if is_prime(x)),
                        composite_factors=tuple(x for x in factors if not is_prime(x)),
                        expires_at=expires_at,
                    )
                )

            row = cast(
                "tuple[float] | None",
                db.execute("SELECT until FROM rate_limits WHERE backend = ?", (self._backend_name,)).fetchone(),
            )

        with self._lock:
            self._pending = {x.n: x for x in submissions}
            self._rate_limited_until = row[0] if row is not None else 0.0

        return submissions

    def add(self, submissions: Iterable[Submission]) -> bool:
        """Record submissions that have been queued.

        Returns:
            bool: True if the submissions were stored, rather than only tracked until the store is closed.
        """
        with self._lock:
            added = list(submissions)

            # A composite queued again goes to the back of the queue.
            for submission in added:
                _ = self._pending.pop(submission.n, None)
                self._pending[submission.n] = submission

            def write(db: Connection) -> None:
                for submission in added:
                    insert_submission(db, self._backend_name, submission)

            return self._write(write)

    def resolve(self, submissions: Iterable[Submission]) -> None:
        """Record that the given submissions are resolved, unless a newer submission has replaced one."""
        with self._lock:
            resolved = [x.n for x in submissions if self._pending.get(x.n) == x]

            for n in resolved:
                del self._pending[n]

            _ = self._write(
                lambda db: db.executemany(
                    "DELETE FROM submissions WHERE backend = ? AND n = ?",
                    [(self._backend_name, str(n)) for n in resolved],
                )
            )

    def note_rate_limit(self, rate_limited_until: float) -> None:
        """Record when a rate limit reported by the backend ends."""
        with self._lock:
            self._rate_limited_until = rate_limited_until
            _ = self._write(lambda db: set_rate_limit(db, self._backend_name, rate_limited_until))

    def close(self) -> None:
        """Store every pending submission if a write failed during the run, and forget rate limits that have ended.

        Raises:
            DatabaseError: If the database cannot be written.
        """
        with self._lock:
            with self._database.transaction() as db:
                self._write_pending(db, None)
                _ = db.execute("DELETE FROM rate_limits WHERE until <= ?", (time.time(),))

            self._rewritten()

    @override
    def _rewrite(self, db: Connection) -> None:
        """Replace the stored submissions and rate limit for this backend with the ones tracked. Requires the lock."""
        _ = db.execute("DELETE FROM submissions WHERE backend = ?", (self._backend_name,))

        for submission in self._pending.values():
            insert_submission(db, self._backend_name, submission)

        if self._rate_limited_until > 0:
            set_rate_limit(db, self._backend_name, self._rate_limited_until)
