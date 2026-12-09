# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""What a factoring session is doing, kept in the state database for its dashboard: its numbers and its running jobs.

It also writes when the session's factoring started, and the tools' failures in a row as they change, which the session
otherwise saves only as it accounts for its numbers.

A thread of its own writes them every WRITE_INTERVAL, so that the cost of keeping them is the same however short the
jobs are, and a job that starts and ends between two writes is never written.
"""

from __future__ import annotations

import itertools
import threading
import time

from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

from factortool.runs import format_cpu_set
from factortool.tools import tool_failures, write_streaks

if TYPE_CHECKING:
    import sqlite3

    from collections.abc import Callable, Collection

    from factortool.database import StateDatabase
    from factortool.number import Number, Outcome

# The seconds between writes of the numbers ended and the jobs running.
WRITE_INTERVAL = 1.0


@dataclass(frozen=True)
class Job:
    """A job running: what it is, the composite it works on, if any, and its CPUs, from zero.

    It started at a time by the wall clock, and is expected to take the seconds given, if estimated.
    """

    label: str
    composite: int | None
    cpus: tuple[int, ...]
    started_at: float
    expected: float | None


@dataclass
class _Tracked:
    """A number in hand: its row, its end, once noted, whether that is written, and whether its run accounted for it.

    A number its run accounted for is forgotten once its end is written.
    """

    number: Number
    row: int
    ended: tuple[float, Outcome] | None = None
    written: bool = False
    accounted: bool = False


class LiveState:
    """A factoring session's numbers and running jobs, written to the state database for its dashboard (WRITE_INTERVAL).

    A number taken on is written at once, and its end as it is factored, its tool fails or its assignment expires, once
    the thread notices, or as its run accounts for it (end), however it ended. A failure to write is logged once and
    doesn't stop the session, as the dashboard is all that reads what is written.
    """

    def __init__(self, database: StateDatabase, session_id: int, cpus: int) -> None:
        """Keep a session's state on its CPUs, clearing the jobs that an earlier session, ended abruptly, left behind.

        Call start to begin writing it, and close once the session ends.
        """
        self._database: StateDatabase = database
        self._session_id: int = session_id
        self._cpus: int = cpus
        self._lock: threading.Lock = threading.Lock()
        self._flushing: threading.Lock = threading.Lock()

        # The numbers in hand, by their objects' ids, as a number may come back as a new one equal to the old.
        self._numbers: dict[int, _Tracked] = {}

        self._jobs: dict[int, Job] = {}
        self._keys: itertools.count[int] = itertools.count()

        # Whether the jobs have changed since they were last written.
        self._changed: bool = True

        # The tools' failures in a row as last written, which the session has loaded (ToolFailures.load).
        self._streaks: dict[str, int] = tool_failures.streaks()

        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed: bool = False

        _ = self._write(lambda db: db.execute("DELETE FROM active_jobs"))

    @property
    def session_id(self) -> int:
        """The session whose state this is."""
        return self._session_id

    def start(self) -> None:
        """Start writing the numbers ended and the jobs running every WRITE_INTERVAL, in a thread of its own."""
        self._thread = threading.Thread(target=self._run, name="live-state", daemon=True)
        self._thread.start()

    def factoring_started(self) -> None:
        """Write that the session's factoring started, as its time limits count from then."""
        now = time.time()
        _ = self._write(
            lambda db: db.execute("UPDATE sessions SET factoring_started_at = ? WHERE id = ?", (now, self._session_id))
        )

    def close(self) -> None:
        """Stop writing, once the numbers are written as ended and the session's jobs cleared.

        A number its run hasn't accounted for, as the run ended before it could, is written with its outcome as it is.
        """
        self._stop.set()

        if self._thread is not None:
            self._thread.join()

        now = time.time()

        with self._lock:
            self._jobs.clear()
            self._changed = True

            for tracked in self._numbers.values():
                if tracked.ended is None:
                    tracked.ended = (now, tracked.number.outcome)

        self._flush()

    def _run(self) -> None:
        """Write the numbers ended and the jobs running every WRITE_INTERVAL until stopped."""
        while not self._stop.wait(WRITE_INTERVAL):
            self._flush()

    def take_on(self, numbers: Collection[Number]) -> None:
        """Write the numbers a session takes on, as in hand."""
        now = time.time()

        with self._lock:
            fresh = [x for x in numbers if id(x) not in self._numbers]

        rows: list[tuple[Number, int]] = []

        def write(db: sqlite3.Connection) -> None:
            rows.clear()

            for number in fresh:
                row = db.execute(
                    "INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, ?, ?, ?)",
                    (self._session_id, str(number.n), len(str(number.n)), now),
                ).lastrowid

                if row is not None:  # pragma: no branch (An INSERT always gives the new row's id)
                    rows.append((number, row))

        if fresh and self._write(write):
            with self._lock:
                self._numbers.update((id(number), _Tracked(number, row)) for number, row in rows)

    def end(self, numbers: Collection[Number]) -> None:
        """Write that the numbers have ended, each with its outcome, and forget them once that is written.

        An end the thread already wrote is kept, unless the outcome has changed since, as for a number noted as expired
        whose last job then factored it.
        """
        now = time.time()

        with self._lock:
            for number in numbers:
                if (tracked := self._numbers.get(id(number))) is None:
                    continue

                outcome = number.outcome

                if tracked.ended is None or tracked.ended[1] != outcome:
                    tracked.ended, tracked.written = (now, outcome), False

                tracked.accounted = True

        self._flush()

    def job_started(self, label: str, composite: int | None, cpus: int, expected: float | None) -> int:
        """Note that a job started on a composite, if any, holding the lowest CPUs free, or as many as are, if fewer.

        Returns:
            int: The key to tell of its end by (job_ended).
        """
        with self._lock:
            held = {x for job in self._jobs.values() for x in job.cpus}
            free = tuple(itertools.islice((x for x in range(self._cpus) if x not in held), cpus))
            key = next(self._keys)
            self._jobs[key] = Job(label, composite, free, time.time(), expected)
            self._changed = True

        return key

    def job_ended(self, key: int) -> None:
        """Note that the job started under a key ended."""
        with self._lock:
            if self._jobs.pop(key, None) is not None:
                self._changed = True

    def jobs(self) -> list[Job]:
        """Give the jobs running.

        Returns:
            list[Job]: The jobs, in the order they started.
        """
        with self._lock:
            return list(self._jobs.values())

    def _flush(self) -> None:
        """Write the numbers that ended since the last write and, if they changed, the jobs running.

        One write is made at a time, so that what one thread read of the jobs is never written over what another read
        later. A number whose end couldn't be written is written next time.
        """
        with self._flushing:
            self._flush_now()

    def _flush_now(self) -> None:
        """Write the numbers that ended since the last write and, if they changed, the jobs running, as _flush does."""
        now = time.time()

        with self._lock:
            self._note_ended(now)
            ended = [(x, x.ended) for x in self._numbers.values() if x.ended is not None and not x.written]
            jobs = list(self._jobs.items()) if self._changed else None
            self._changed = False

        streaks = None if (current := tool_failures.streaks()) == self._streaks else current

        def write(db: sqlite3.Connection) -> None:
            _ = db.executemany(
                "UPDATE session_numbers SET ended_at = ?, outcome = ? WHERE id = ?",
                [(at, outcome.value, x.row) for x, (at, outcome) in ended],
            )

            if jobs is not None:
                _ = db.execute("DELETE FROM active_jobs WHERE session_id = ?", (self._session_id,))
                _ = db.executemany(
                    "INSERT INTO active_jobs (session_id, id, cpu_set, label, composite, started_at, expected) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            self._session_id,
                            key,
                            format_cpu_set(x.cpus),
                            x.label,
                            None if x.composite is None else str(x.composite),
                            x.started_at,
                            x.expected,
                        )
                        for key, x in jobs
                    ],
                )

            if streaks is not None:
                write_streaks(db, streaks)

        written = (not ended and jobs is None and streaks is None) or self._write(write)

        with self._lock:
            if written:
                for tracked, _ in ended:
                    tracked.written = True

                if streaks is not None:
                    self._streaks = streaks
            elif jobs is not None:
                self._changed = True

            for key in [key for key, x in self._numbers.items() if x.accounted and x.written]:
                del self._numbers[key]

    def _note_ended(self, now: float) -> None:
        """Note the end of each number factored, failed or expired, as of the given time, with the lock held."""
        for tracked in self._numbers.values():
            number = tracked.number

            if tracked.ended is None and (not number.active or number.assignment_expired):
                tracked.ended = (now, number.outcome)

    def _write(self, write: Callable[[sqlite3.Connection], object]) -> bool:
        """Apply a write in a transaction, logging the first failure.

        Returns:
            bool: True if it succeeded.
        """
        try:
            with self._database.transaction() as db:
                _ = write(db)
        except OSError as e:
            if not self._failed:
                logger.warning("Failed to record the session's numbers and jobs in {}: {}", self._database.path, e)
                self._failed = True

            return False

        return True
