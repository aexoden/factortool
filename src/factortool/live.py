# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""What a factoring session is doing, for its dashboard: its numbers, kept in the state database, and its running jobs.

LiveState writes the numbers, when the session's factoring started, and the tools' failures in a row as they change,
which the session otherwise saves only as it accounts for its numbers. The jobs are sent to the dashboard directly
(JobFeed), as they change too often to be worth writing, and are kept only while a dashboard is shown.
"""

from __future__ import annotations

import itertools
import threading
import time

from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

from factortool.tools import tool_failures, write_streaks

if TYPE_CHECKING:
    import sqlite3

    from collections.abc import Callable, Collection

    from factortool.database import StateDatabase
    from factortool.number import Number, Outcome

# The seconds between writes of the numbers ended.
WRITE_INTERVAL = 1.0

# The fewest seconds between the lists of jobs sent to a dashboard.
SEND_INTERVAL = 0.2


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


@dataclass(frozen=True)
class JobList:
    """The jobs a session is running, as sent to its dashboard, in the order they started."""

    jobs: tuple[Job, ...]


class JobFeed:
    """The jobs a session is running, on its CPUs, sent to its dashboard as they change.

    A thread of its own sends the whole list once it has changed, at most every SEND_INTERVAL, so that the cost is the
    same however short the jobs are, and a job that starts and ends between two sends is never sent. Noting a job's
    start or end, which the engine's threads do, takes only a lock and waking the thread.
    """

    def __init__(self, cpus: int, send: Callable[[JobList], object]) -> None:
        """Keep the jobs running on a session's CPUs, to send as given once started (start). Call close once done."""
        self._cpus: int = cpus
        self._send: Callable[[JobList], object] = send
        self._lock: threading.Lock = threading.Lock()
        self._jobs: dict[int, Job] = {}
        self._keys: itertools.count[int] = itertools.count()
        self._changed: threading.Event = threading.Event()
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread = threading.Thread(target=self._run, name="job-feed", daemon=True)

    def start(self) -> None:
        """Start sending the jobs as they change, beginning with those running now, if any, or that there are none."""
        self._changed.set()
        self._thread.start()

    def close(self) -> None:
        """Stop sending the jobs, waiting for a send underway."""
        self._stop.set()
        self._changed.set()

        if self._thread.is_alive():
            self._thread.join()

    def started(self, label: str, composite: int | None, cpus: int, expected: float | None) -> int:
        """Note that a job started on a composite, if any, holding the lowest CPUs free, or as many as are, if fewer.

        Returns:
            int: The key to tell of its end by (ended).
        """
        with self._lock:
            held = {x for job in self._jobs.values() for x in job.cpus}
            free = tuple(itertools.islice((x for x in range(self._cpus) if x not in held), cpus))
            key = next(self._keys)
            self._jobs[key] = Job(label, composite, free, time.time(), expected)

        self._changed.set()

        return key

    def ended(self, key: int) -> None:
        """Note that the job started under a key ended."""
        with self._lock:
            if self._jobs.pop(key, None) is None:
                return

        self._changed.set()

    def jobs(self) -> JobList:
        """Give the jobs running.

        Returns:
            JobList: The jobs, in the order they started.
        """
        with self._lock:
            return JobList(tuple(self._jobs.values()))

    def _run(self) -> None:
        """Send the jobs each time they change, at most every SEND_INTERVAL, until stopped."""
        while True:
            _ = self._changed.wait()

            if self._stop.is_set():
                return

            self._changed.clear()
            _ = self._send(self.jobs())

            if self._stop.wait(SEND_INTERVAL):
                return


class LiveState:
    """A factoring session's numbers, written to the state database for its dashboard (WRITE_INTERVAL).

    A number taken on is written at once, and its end as it is factored, its tool fails or its assignment expires, once
    the thread notices, or as its run accounts for it (end), however it ended. A failure to write is logged once and
    doesn't stop the session, as what is written only shows the dashboard what the session is doing and keeps the runs
    of the numbers in hand from being deleted (retention.prune_runs); a number whose taking on wasn't written may lose
    the runs it had before a refit, which only skews the chances fitted a little.
    """

    def __init__(self, database: StateDatabase, session_id: int) -> None:
        """Keep a session's state. Call start to begin writing it, and close once the session ends."""
        self._database: StateDatabase = database
        self._session_id: int = session_id
        self._lock: threading.Lock = threading.Lock()
        self._flushing: threading.Lock = threading.Lock()

        # The numbers in hand, by their objects' ids, as a number may come back as a new one equal to the old.
        self._numbers: dict[int, _Tracked] = {}

        # The tools' failures in a row as last written, which the session has loaded (ToolFailures.load).
        self._streaks: dict[str, int] = tool_failures.streaks()

        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed: bool = False

    @property
    def session_id(self) -> int:
        """The session whose state this is."""
        return self._session_id

    def start(self) -> None:
        """Start writing the numbers ended every WRITE_INTERVAL, in a thread of its own."""
        self._thread = threading.Thread(target=self._run, name="live-state", daemon=True)
        self._thread.start()

    def factoring_started(self) -> None:
        """Write that the session's factoring started, as its time limits count from then."""
        now = time.time()
        _ = self._write(
            lambda db: db.execute("UPDATE sessions SET factoring_started_at = ? WHERE id = ?", (now, self._session_id))
        )

    def close(self) -> None:
        """Stop writing, once the numbers are written as ended.

        A number its run hasn't accounted for, as the run ended before it could, is written with its outcome as it is.
        """
        self._stop.set()

        if self._thread is not None:
            self._thread.join()

        now = time.time()

        with self._lock:
            for tracked in self._numbers.values():
                if tracked.ended is None:
                    tracked.ended = (now, tracked.number.outcome)

        self._flush()

    def _run(self) -> None:
        """Write the numbers ended every WRITE_INTERVAL until stopped."""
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

    def _flush(self) -> None:
        """Write the numbers that ended since the last write, and the tools' failures in a row if they changed.

        One write is made at a time, so that what one thread read is never written over what another read later. A
        number whose end couldn't be written is written next time.
        """
        with self._flushing:
            self._flush_now()

    def _flush_now(self) -> None:
        """Write the numbers that ended since the last write and the tools' failures in a row, as _flush does."""
        now = time.time()

        with self._lock:
            self._note_ended(now)
            ended = [(x, x.ended) for x in self._numbers.values() if x.ended is not None and not x.written]

        streaks = None if (current := tool_failures.streaks()) == self._streaks else current

        def write(db: sqlite3.Connection) -> None:
            _ = db.executemany(
                "UPDATE session_numbers SET ended_at = ?, outcome = ? WHERE id = ?",
                [(at, outcome.value, x.row) for x, (at, outcome) in ended],
            )

            if streaks is not None:
                write_streaks(db, streaks)

        written = (not ended and streaks is None) or self._write(write)

        with self._lock:
            if written:
                for tracked, _ in ended:
                    tracked.written = True

                if streaks is not None:
                    self._streaks = streaks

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
                logger.warning("Failed to record the session's numbers in {}: {}", self._database.path, e)
                self._failed = True

            return False

        return True
