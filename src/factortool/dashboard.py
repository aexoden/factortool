# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""factortool's dashboard: what each CPU is doing and how the run is going, filling the terminal's alternate screen.

It is drawn in a process of its own (display.Display), which is sent the jobs running as they change (live.JobFeed) and
the run's log lines, the latest of which fill the foot of the screen, and reads the rest of the session's state from the
state database once a tick (live.LiveState keeps its numbers there). It is drawn as these change and once a tick
(display.watch). As it ends and the terminal's own screen comes back, it prints the warnings and errors logged and the
lines that ended the log (Replay), which would otherwise go with the alternate screen.
"""

from __future__ import annotations

import collections
import contextlib
import heapq
import itertools
import sys
import time

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, cast

from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from factortool.constants import DASHBOARD_RECENT, METHOD_NAMES
from factortool.database import StateDatabase, UnusableDatabaseError
from factortool.display import (
    RESTORE_SCREEN,
    Display,
    JobLabel,
    JobRow,
    JobsTable,
    Lateness,
    LogLine,
    Memo,
    Screen,
    Stop,
    encode,
    heading,
    job_columns,
    render_lines,
    showing,
    stderr_console,
    watch,
)
from factortool.live import JobList
from factortool.util import format_count, format_duration

if TYPE_CHECKING:
    import multiprocessing
    import sqlite3

    from collections.abc import Callable, Generator, Iterable, Sequence
    from pathlib import Path

    from rich.console import Console, ConsoleOptions, RenderableType

    from factortool.display import Lines
    from factortool.live import Job
    from factortool.util import LogLevel

# The seconds the recent figures cover.
RECENT = DASHBOARD_RECENT

# The splits always shown, if there are as many, and the most shown, where the log keeps room enough (ROOMY_LOG_LINES).
SPLITS_SHOWN = 6
SPLITS_KEPT = 12

# The lines the log's pane keeps, at least, once more splits than SPLITS_SHOWN take what it would otherwise have.
ROOMY_LOG_LINES = 10

# The lines the numbers, methods, backlog and splits are taken to need beside each other, in working out whether the
# jobs fit in one column and leave the log ROOMY_LOG_LINES (job_columns), so that this depends on the terminal's size
# alone.
SUMMARY_LINES = 10

# The fewest columns on which the numbers and methods are laid out beside the backlog and splits, not above them, and
# the columns between the two.
WIDE_COLUMNS = 150
BESIDE_GAP = 4

# The seconds factoring runs before the rate it factors at is shown, as one taken from a few numbers would mislead.
RATE_AFTER = 600.0

# The level from which a log line is kept to print as the dashboard ends: warnings and above.
KEPT_LEVEL = 30

# The most warnings and errors kept to print as the dashboard ends, the latest kept, and the latest lines of any level.
KEPT_WARNINGS = 5000
KEPT_TAIL = 20

# The reads of the state that fail in a row before the dashboard says how long it has gone unread.
UNREAD_AFTER = 2

# The fewest lines the log's pane keeps, however little room the rest leaves it, and the most messages it keeps.
MIN_LOG_LINES = 3
KEPT_LOG = 200


@dataclass(frozen=True)
class Header:
    """What the dashboard's heading gives of the run: what it fetches, how, on how many CPUs, and its limits.

    The limits are in seconds from its start, by the wall clock, if it has them.
    """

    backend: str
    factoring_mode: str
    min_digits: int
    max_digits: int | None
    cpus: int
    continuous: bool
    start: float
    time_limit: float | None = None
    hard_time_limit: float | None = None


@dataclass(frozen=True)
class MethodSummary:
    """A method's runs in the session: how many, the splits and failures among them, their CPU time and the recent ones.

    The recent runs are those started in the last RECENT seconds.
    """

    method: str
    runs: int
    splits: int
    failures: int
    cpu_time: float
    recent: int


@dataclass(frozen=True)
class Split:
    """A run that split a composite: when it ended, by the wall clock, its method, and the digits of the composite.

    The factors are the digits of each it found, smallest first.
    """

    ended_at: float
    method: str
    digits: int
    factors: tuple[int, ...]


@dataclass(frozen=True)
class Backlog:
    """A backend's backlog: its results waiting to be sent, its assignments, its rate limit and the tools failing.

    The times are by the wall clock: when its first assignment expires and when the rate limit it imposed ends. Each
    method whose tool has failed in a row is given with how many times.
    """

    submissions: int = 0
    assignments: int = 0
    first_expiry: float | None = None
    rate_limited_until: float | None = None
    failure_streaks: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Snapshot:
    """The session's state as read at once (StateReader).

    The numbers are counted by their outcomes, those still in hand under None, and the recent ones factored apart, and
    the sizes of those in hand are given as the fewest and most digits, if there are any. The time limits count from
    when the session's factoring started, by the wall clock, once it has.
    """

    numbers: dict[str | None, int] = field(default_factory=dict[str | None, int])
    recent_factored: int = 0
    in_hand_digits: tuple[int, int] | None = None
    methods: tuple[MethodSummary, ...] = ()
    splits: tuple[Split, ...] = ()
    backlog: Backlog = field(default_factory=Backlog)
    factoring_started: float | None = None


def method_name(method: str) -> str:
    """Name a run's method as the dashboard shows it.

    Returns:
        str: The name.
    """
    return "YAFU factor()" if method == "yafu" else METHOD_NAMES.get(method, method)


@dataclass
class _Totals:
    """A method's runs read so far: how many, the splits and failures among them, and their CPU time."""

    runs: int = 0
    splits: int = 0
    failures: int = 0
    cpu_time: float = 0.0


class StateReader:
    """What reads a session's state, and its backend's backlog, each time at once (read).

    Its runs are summed up as they are read, so that each read reads only those recorded since the last: a run is
    recorded once, as it ends, and later runs have higher ids. Its numbers are counted alike (_read_numbers). The cost
    of a read thus stays the same however long the session runs.
    """

    def __init__(self, session_id: int, backend: str) -> None:
        """Read the state of a session on its backend, none of its runs read yet."""
        self._session_id: int = session_id
        self._backend: str = backend
        self._last_run: int = 0
        self._totals: dict[str, _Totals] = {}

        # The recent runs, by when they started, as a heap, and how many there are of each method.
        self._recent: list[tuple[float, str]] = []
        self._recent_counts: collections.Counter[str] = collections.Counter()

        self._splits: collections.deque[Split] = collections.deque(maxlen=SPLITS_KEPT)

        # The numbers taken on read so far, how many, and the sizes of those in hand at the last read.
        self._last_number: int = 0
        self._taken: int = 0
        self._in_hand_digits: tuple[int | None, int | None] = (None, None)

    def read(self, database: StateDatabase, now: float) -> Snapshot:
        """Read the state.

        Args:
            database: The state database.
            now: The time, by the wall clock, which the recent figures are counted back from.

        Returns:
            Snapshot: The state.

        Raises:
            DatabaseError: If the state can't be read.
        """
        session_id = self._session_id
        since = now - RECENT

        with database.transaction() as db:
            numbers = self._read_numbers(db)
            (recent_factored,) = cast(
                "tuple[int]",
                db.execute(
                    "SELECT COUNT(*) FROM session_numbers "
                    "WHERE session_id = ? AND outcome = 'factored' AND ended_at >= ?",
                    (session_id, since),
                ).fetchone(),
            )
            smallest, largest = self._in_hand_digits
            self._read_runs(db, since)
            backlog = _read_backlog(db, self._backend)
            (factoring_started,) = cast(
                "tuple[float | None]",
                db.execute("SELECT factoring_started_at FROM sessions WHERE id = ?", (session_id,)).fetchone(),
            )

        methods = tuple(
            MethodSummary(method, x.runs, x.splits, x.failures, x.cpu_time, self._recent_counts[method])
            for method, x in self._totals.items()
        )

        return Snapshot(
            numbers,
            recent_factored,
            None if smallest is None or largest is None else (smallest, largest),
            methods,
            tuple(reversed(self._splits)),
            backlog,
            factoring_started=factoring_started,
        )

    def _read_numbers(self, db: sqlite3.Connection) -> dict[str | None, int]:
        """Count the session's numbers by their outcomes, those in hand under None, and note the sizes of those.

        Counting every number would take ever longer as a session goes on, so the numbers taken on are counted as they
        are written, each read counting only those written since the last, as a number is written once as it is taken
        on and only its end is written later. The next read starts past every number written so far, the other
        sessions' too, as for the runs (_read_runs). Those in hand and those not factored, which are few, are counted
        through the index, and those factored are the rest.

        Returns:
            dict[str | None, int]: The counts, of the outcomes that have any.
        """
        (last,) = cast("tuple[int | None]", db.execute("SELECT MAX(id) FROM session_numbers").fetchone())
        # By +session_id, the numbers are read by their ids, not through every one of the session's in its index.
        (taken,) = cast(
            "tuple[int]",
            db.execute(
                "SELECT COUNT(*) FROM session_numbers WHERE id > ? AND id <= ? AND +session_id = ?",
                (self._last_number, last or 0, self._session_id),
            ).fetchone(),
        )
        self._taken += taken
        self._last_number = max(self._last_number, last or 0)
        in_hand, smallest, largest = cast(
            "tuple[int, int | None, int | None]",
            db.execute(
                "SELECT COUNT(*), MIN(digits), MAX(digits) FROM session_numbers "
                "WHERE session_id = ? AND outcome IS NULL",
                (self._session_id,),
            ).fetchone(),
        )
        self._in_hand_digits = (smallest, largest)
        counts: dict[str | None, int] = dict(
            cast(
                "list[tuple[str, int]]",
                db.execute(
                    "SELECT outcome, COUNT(*) FROM session_numbers WHERE session_id = ? "
                    "AND outcome IN ('failed', 'expired', 'unfinished', 'not started') GROUP BY outcome",
                    (self._session_id,),
                ).fetchall(),
            )
        )
        counts[None] = in_hand
        counts["factored"] = self._taken - sum(counts.values())

        return {outcome: count for outcome, count in counts.items() if count}

    def _read_runs(self, db: sqlite3.Connection, since: float) -> None:
        """Add the runs recorded since the last read to the totals, the recent runs and the latest splits.

        The recent runs are those started since the time given, which the older are dropped from. The next read starts
        past every run recorded so far, the other sessions' too, so that it never reads through them again.
        """
        (last,) = cast("tuple[int | None]", db.execute("SELECT MAX(id) FROM runs").fetchone())
        rows = cast(
            "list[tuple[int, str, str, float, float, int, float]]",
            db.execute(
                "SELECT id, method, outcome, COALESCE(cpu_time, wall_time * threads, 0.0), started_at, digits, "
                "started_at + COALESCE(wall_time, 0) FROM runs WHERE id > ? AND session_id = ? ORDER BY id",
                (self._last_run, self._session_id),
            ).fetchall(),
        )
        splits = [x for x in rows if x[2] == "split"][-SPLITS_KEPT:]
        factors = _read_factors(db, [x[0] for x in splits])

        for _, method, outcome, cpu_time, started_at, _, _ in rows:
            totals = self._totals.setdefault(method, _Totals())
            totals.runs += 1
            totals.splits += outcome == "split"
            totals.failures += outcome in {"tool_failure", "runaway"}
            totals.cpu_time += cpu_time

            if started_at >= since:
                heapq.heappush(self._recent, (started_at, method))
                self._recent_counts[method] += 1

        self._last_run = max(self._last_run, last or 0, *(x[0] for x in rows))

        while self._recent and self._recent[0][0] < since:
            self._recent_counts[heapq.heappop(self._recent)[1]] -= 1

        self._splits.extend(
            Split(ended_at, method, digits, tuple(sorted(factors[run_id])))
            for run_id, method, _, _, _, digits, ended_at in splits
        )


def _read_factors(db: sqlite3.Connection, runs: Sequence[int]) -> dict[int, list[int]]:
    """Read the digits of the factors each run found, as many times as each was found.

    Returns:
        dict[int, list[int]]: The factors' digits, by run.
    """
    factors: dict[int, list[int]] = collections.defaultdict(list)

    for run_id, factor, multiplicity in cast(
        "list[tuple[int, str, int]]",
        db.execute(
            # Only placeholders are joined into the statement.
            f"SELECT run_id, factor, multiplicity FROM run_factors WHERE run_id IN ({','.join('?' * len(runs))})",  # ruff: ignore[suspicious-sql-string-construction] (Only placeholders are joined into it)
            list(runs),
        ).fetchall(),
    ):
        factors[run_id].extend([len(factor)] * multiplicity)

    return factors


def _read_backlog(db: sqlite3.Connection, backend: str) -> Backlog:
    """Read the backend's backlog.

    Returns:
        Backlog: The backlog.
    """
    (submissions,) = cast(
        "tuple[int]", db.execute("SELECT COUNT(*) FROM submissions WHERE backend = ?", (backend,)).fetchone()
    )
    assignments, first_expiry = cast(
        "tuple[int, float | None]",
        db.execute("SELECT COUNT(*), MIN(expires_at) FROM assignments WHERE backend = ?", (backend,)).fetchone(),
    )
    limit = cast(
        "tuple[float] | None", db.execute("SELECT until FROM rate_limits WHERE backend = ?", (backend,)).fetchone()
    )
    streaks = cast(
        "list[tuple[str, int]]",
        db.execute("SELECT method, streak FROM tool_failure_streaks ORDER BY method").fetchall(),
    )

    return Backlog(submissions, assignments, first_expiry, None if limit is None else limit[0], tuple(streaks))


class Board:
    """The dashboard as drawn: the state, the jobs and the log it shows, and what it keeps between redraws.

    It keeps what it renders of each part, rendering a part again only once what it shows, or the width, changes, so
    that a redraw renders little more than the heading and the jobs' times. Its jobs' table holds still
    (JobsTable), as do the widths of the methods and composites' sizes that begin their labels, so that these line up.
    """

    def __init__(self, header: Header) -> None:
        """Draw a run, from no state and an empty log."""
        self.header: Header = header
        self.running: tuple[Job, ...] = ()
        self.jobs: JobsTable = JobsTable()
        self.method_width: int = 0
        self.size_width: int = 0
        self.lateness: Lateness = Lateness()

        # The state as last read, if it has been, and when, by the monotonic clock, and why it couldn't be read since,
        # if it couldn't, with how many reads in a row failed, and when the first of them was.
        self.snapshot: Snapshot | None = None
        self.read_at: float | None = None
        self.unread: str | None = None
        self._failures: int = 0
        self._failed_at: float = 0.0

        # The latest messages of the log, and how many have been added, which tells the log's pane it has changed.
        self._log: collections.deque[str] = collections.deque(maxlen=KEPT_LOG)
        self._logged: int = 0

        self._job_rows: Memo[list[JobRow]] = Memo()
        self._rules: dict[str, tuple[int, list[Segment]]] = {}
        self._heading: Memo[Lines] = Memo()
        self._error: Memo[Lines] = Memo()
        self._numbers: Memo[Lines] = Memo()
        self._methods: Memo[Lines] = Memo()
        self._methods_width: Memo[int] = Memo()
        self._backlog: Memo[Lines] = Memo()
        self._splits: Memo[Lines] = Memo()
        self._log_pane: Memo[Lines] = Memo()

    def read(self, state: Snapshot | str, at: float) -> None:
        """Show the state as read, or where it couldn't be read, why, keeping the state last read.

        Args:
            state: The state, or why it couldn't be read.
            at: When it was read, by the monotonic clock.
        """
        if isinstance(state, Snapshot):
            self.snapshot, self.read_at, self.unread, self._failures = state, at, None, 0
            return

        if not self._failures:
            self._failed_at = at

        self.unread, self._failures = state, self._failures + 1

    def _unread(self, at: float) -> str | None:
        """Say how long the state has gone unread, since it was last read or, if never, first failed to be.

        It is said only once UNREAD_AFTER reads in a row have failed, so that a read that failed as the database was
        busy for a moment isn't taken for stale state.

        Returns:
            str | None: What to say, if anything.
        """
        if self._failures < UNREAD_AFTER:
            return None

        since = self._failed_at if self.read_at is None else self.read_at

        return f"state unread for {format_duration(at - since, whole=True)}"

    def log(self, message: str) -> None:
        """Add a message to the log's pane, formatted with ANSI escapes, of one line or more."""
        self._log.append(message.rstrip("\n"))
        self._logged += 1

    def lines(
        self, console: Console, now: float, options: ConsoleOptions | None = None, at: float | None = None
    ) -> Lines:
        """Draw the dashboard to fill the console: the run's jobs, numbers, methods, backlog and splits, and the log.

        A heading sums up the run, and says if what is shown is stale: if the state can't be read now, the state last
        read is shown, if any, and if a tick came late, that the screen was stale till then (Lateness). Each job's time
        is drawn against the time expected, and the latest log lines fill what the rest leaves of the console's height,
        at least MIN_LOG_LINES, the rest cut short where it leaves fewer. On a console of WIDE_COLUMNS or more, where
        half of it holds the methods' table, the numbers and methods go beside the backlog and splits rather than above
        them. SPLITS_SHOWN splits are shown, and more of those kept where they take no more lines or leave the log
        ROOMY_LOG_LINES.

        Args:
            console: The console drawn on, whose size the dashboard fills.
            now: The time, by the wall clock.
            options: The console's options, giving its size as read once for the frame, if not to be read here.
            at: The time by the monotonic clock, which says how stale what is shown is, or if not given, now, as where
                the state was read by the same clock.

        Returns:
            Lines: The dashboard's lines, as many as the console's height.
        """
        options = options or console.options
        width, height = options.max_width, options.max_height
        started = None if self.snapshot is None else self.snapshot.factoring_started
        at = now if at is None else at
        title = heading(_heading(self.header, started, now), (self._unread(at), self.lateness.marker(at)))
        top = self._heading.get(
            (title, width), lambda: render_lines(console, options, Rule(title, align="left"), width)
        )
        body = self._body(console, options, now, height - len(top) - 1)

        log_rule = self._rule(console, options, "Log", width)
        top = [*top, *body][: max(height - MIN_LOG_LINES - 1, 0)]
        room = height - len(top) - 1
        log = self._log_pane.get(
            (self._logged, room, width),
            lambda: [render_lines(console, options, x, width)[0] for x in _log_pane(self._log, room)],
        )
        blank = [Segment(" " * width)]

        return [*top, log_rule, *log, *([blank] * (room - len(log)))][:height]

    def _body(self, console: Console, options: ConsoleOptions, now: float, room: int) -> Lines:
        """Draw what goes between the heading and the log: the jobs, the numbers, the methods, the backlog and splits.

        As many splits are shown as lines allows (lines), given the room between the heading and the log's rule. Until
        the state is read, the jobs are shown alone, with why the state can't be read, if it can't.

        Returns:
            Lines: The lines.
        """
        width = options.max_width
        jobs = self._jobs(console, options, now)

        if self.snapshot is None:
            if self.unread is None:
                return jobs

            error = Text(f"Unable to read the state: {self.unread}", style="red")

            return jobs + self._error.get((error, width), lambda: render_lines(console, options, error, width))

        snapshot = self.snapshot
        methods = snapshot.methods
        # Measured however wide it is, not only up to the width now, which may grow.
        methods_width = self._methods_width.get(
            methods, lambda: console.measure(_methods(methods), options=options.update_width(sys.maxsize)).maximum
        )
        wide = width >= WIDE_COLUMNS and methods_width <= (width - BESIDE_GAP) // 2
        left = (width - BESIDE_GAP + 1) // 2 if wide else width
        right = width - BESIDE_GAP - left if wide else width
        numbers, backlog, splits = self._summaries(console, options, snapshot, now, (left, right))

        def lines(shown: int) -> int:
            latest = shown + 1 if shown else 0
            beside = max(len(numbers), len(backlog) + latest) if wide else len(numbers) + len(backlog) + latest

            return len(jobs) + beside

        shown = min(SPLITS_SHOWN, len(splits))

        while shown < len(splits) and (lines(shown + 1) == lines(shown) or room - lines(shown + 1) >= ROOMY_LOG_LINES):
            shown += 1

        latest = [self._rule(console, options, "Latest splits", right), *splits[:shown]] if shown else []

        if not wide:
            return [*jobs, *numbers, *backlog, *latest]

        return [*jobs, *_beside(numbers, [*backlog, *latest], left, width)]

    def _jobs(self, console: Console, options: ConsoleOptions, now: float) -> Lines:
        """Draw the jobs under a rule counting the CPUs busy, each free in its place among them.

        A job holding no CPU, as a refill waiting on its service, is named in the rule rather than given a row, so that
        the table is as tall whether one is underway or not.

        Returns:
            Lines: The lines.
        """
        cpus = self.header.cpus
        jobs = tuple(x for x in self.running if x.cpus)
        held = {x for job in jobs for x in job.cpus}
        free = [x for x in range(cpus) if x not in held]
        rows = self._job_rows.get(jobs, lambda: self._rows(jobs))
        busy = " · ".join(
            [f"Jobs · {len(held)} of {format_count(cpus, 'CPU')} busy", *(x.label for x in self.running if not x.cpus)]
        )
        # The heading, the jobs' rule, the summaries, and the log's rule and its lines leave the jobs' table its room.
        room = options.max_height - 3 - SUMMARY_LINES - ROOMY_LOG_LINES
        columns = job_columns(cpus, options.max_width, room)

        return [
            self._rule(console, options, busy, options.max_width),
            *self.jobs.lines(console, options, rows, free, None, cpus, now, columns=columns),
        ]

    def _summaries(
        self, console: Console, options: ConsoleOptions, snapshot: Snapshot, now: float, widths: tuple[int, int]
    ) -> tuple[Lines, Lines, Lines]:
        """Draw the numbers and methods under their rule, and the backlog under its own, and each split kept.

        Returns:
            tuple[Lines, Lines, Lines]: The numbers' lines, the width on the left, the backlog's and the splits', the
                width on the right, the splits' without their rule.
        """
        left, right = widths
        summary = _numbers(snapshot, self.header, now)
        numbers = [
            self._rule(console, options, "Numbers", left),
            *self._numbers.get((summary, left), lambda: render_lines(console, options, summary, left)),
            *self._methods.get(
                (snapshot.methods, left), lambda: render_lines(console, options, _methods(snapshot.methods), left)
            ),
        ]
        text = _backlog(snapshot.backlog, now)
        backlog = [
            self._rule(console, options, "Backlog", right),
            *self._backlog.get((text, right), lambda: render_lines(console, options, text, right)),
        ]
        splits = self._splits.get(
            (snapshot.splits, right),
            lambda: render_lines(console, options, _splits(snapshot.splits), right) if snapshot.splits else [],
        )

        return numbers, backlog, splits

    def _rule(self, console: Console, options: ConsoleOptions, title: str, width: int) -> list[Segment]:
        """Draw a section's rule, dimmed, with its title at its left, as rendered last at that width, if it was.

        Returns:
            list[Segment]: The rule's line.
        """
        drawn = self._rules.get(title)

        if drawn is None or drawn[0] != width:
            drawn = self._rules[title] = (
                width,
                render_lines(console, options, Rule(title, align="left", style="dim"), width)[0],
            )

        return drawn[1]

    def _rows(self, jobs: Sequence[Job]) -> list[JobRow]:
        """Give the jobs as rows of the jobs' table, each on a composite labelled with its method, its size and itself.

        The methods and sizes are padded to the widest drawn yet, so that they line up from one redraw to the next, and
        the composites are cut in their middles where the table is too narrow for them (JobLabel).

        Returns:
            list[JobRow]: The rows.
        """
        composites = [(x, None if x.composite is None else str(x.composite)) for x in jobs]
        self.method_width = max(self.method_width, *(len(x.label) for x, n in composites if n is not None), 0)
        self.size_width = max(self.size_width, *(len(f"C{len(n)}") for _, n in composites if n is not None), 0)
        rows: list[JobRow] = []

        for job, composite in composites:
            label: str | JobLabel = job.label

            if composite is not None:
                size = f"C{len(composite)}".rjust(self.size_width)
                head = Text.assemble((job.label.ljust(self.method_width), "bold"), "  ", (size, "cyan"), "  ")
                label = JobLabel(head, composite)

            rows.append(JobRow(job.cpus, label, job.started_at, job.expected))

        return rows


def _beside(left: Lines, right: Lines, width: int, total: int) -> Lines:
    """Lay lines out beside others, BESIDE_GAP columns apart, those on the left the width given.

    Args:
        left: The lines on the left.
        right: The lines on the right.
        width: The width of those on the left.
        total: The width of the lines laid out.

    Returns:
        Lines: The lines, as many as the longer of the two, each the total width.
    """
    gap = Segment(" " * BESIDE_GAP)
    blank = [Segment(" " * width)]

    return [
        Segment.adjust_line_length(
            [*(left[x] if x < len(left) else blank), gap, *(right[x] if x < len(right) else [])], total
        )
        for x in range(max(len(left), len(right)))
    ]


def _log_pane(log: Sequence[str], room: int) -> list[Text]:
    """Give the latest lines of the log that fit in the room given, a message of several lines taking a row for each.

    Returns:
        list[Text]: The lines, the latest last.
    """
    lines: list[Text] = []

    for message in reversed(log):
        if len(lines) >= room:
            break

        lines[:0] = Text.from_ansi(message, no_wrap=True, overflow="ellipsis").split("\n")

    return lines[-room:] if room > 0 else []


def _heading(header: Header, factoring_started: float | None, now: float) -> str:
    """Sum up the run for the heading: what it fetches and how, its CPUs, how long it has run and the time it has left.

    The time left is to its time limit, and to its hard time limit, if it has them, counted from when its factoring
    started, all of it left until then.

    Returns:
        str: The heading.
    """
    sizes = f"{header.min_digits}+" if header.max_digits is None else f"{header.min_digits}\u2013{header.max_digits}"
    parts = [
        "factortool",
        header.backend,
        header.factoring_mode,
        f"{sizes} digits",
        format_count(header.cpus, "CPU"),
        *(["continuous"] if header.continuous else []),
        format_duration(now - header.start, whole=True),
    ]

    started = now if factoring_started is None else factoring_started

    for limit, name in ((header.time_limit, "left"), (header.hard_time_limit, "to the hard limit")):
        if limit is not None:
            parts.append(f"{format_duration(max(started + limit - now, 0.0), whole=True)} {name}")

    return " · ".join(parts)


def _numbers(snapshot: Snapshot, header: Header, now: float) -> Text:
    """Sum up the numbers: those in hand and their sizes, those factored, how fast, and how any others ended.

    How fast is given once factoring has run for RATE_AFTER.

    Returns:
        Text: The summary.
    """
    counts = snapshot.numbers
    factored = counts.get("factored", 0)
    started = header.start if snapshot.factoring_started is None else snapshot.factoring_started
    rate = f"{factored / (now - started) * 3600:.0f}/h, " if now - started >= RATE_AFTER else ""
    sizes = ""

    if (digits := snapshot.in_hand_digits) is not None:
        sizes = f" ({digits[0]} digits)" if digits[0] == digits[1] else f" ({digits[0]}\u2013{digits[1]} digits)"

    parts = [
        f"{counts.get(None, 0)} in hand{sizes}",
        f"{factored} factored ({rate}{snapshot.recent_factored} in the last hour)",
    ]
    parts += [f"{counts[x]} {x}" for x in ("failed", "expired", "unfinished", "not started") if counts.get(x)]

    return Text(" · ".join(parts), style="bold")


def _methods(methods: Sequence[MethodSummary]) -> RenderableType:
    """Lay out each method's runs in the session: their splits, failures, CPU time and the recent runs.

    The splits are also given as a share of the runs, and the CPU time as an average for each run.

    Returns:
        RenderableType: The table, or a note that no run has ended yet.
    """
    if not methods:
        return Text("No runs have ended yet", style="dim")

    table = Table(box=None, pad_edge=False, show_edge=False)
    table.add_column("Method")

    for name in ("Runs", "Splits", "Split rate", "Failed", "CPU time", "Per run", "Last hour"):
        table.add_column(name, justify="right")

    for x in methods:
        failed = Text(f"{x.failures:,}", style="red") if x.failures else Text("0", style="dim")
        table.add_row(
            method_name(x.method),
            f"{x.runs:,}",
            f"{x.splits:,}",
            f"{x.splits / x.runs:.0%}",
            failed,
            format_duration(x.cpu_time),
            format_duration(x.cpu_time / x.runs),
            f"{x.recent:,}",
        )

    return table


def _backlog(backlog: Backlog, now: float) -> Text:
    """Sum up the backend's backlog: the results to send, its assignments, its rate limit and the tools failing.

    Returns:
        Text: The summary.
    """
    text = Text(f"Results to send: {backlog.submissions}")

    if backlog.assignments and backlog.first_expiry is not None:
        expiry = format_duration(max(backlog.first_expiry - now, 0.0), whole=True)
        _ = text.append(f" · Assignments: {backlog.assignments}, the first expiring in {expiry}")

    if backlog.rate_limited_until is not None and backlog.rate_limited_until > now:
        _ = text.append(
            f" · Rate limited for {format_duration(backlog.rate_limited_until - now, whole=True)}", style="yellow"
        )

    if backlog.failure_streaks:
        streaks = ", ".join(f"{method_name(m)} {n}" for m, n in backlog.failure_streaks)
        _ = text.append(f" · Tools failing in a row: {streaks}", style="red")

    return text


def _splits(splits: Iterable[Split]) -> Table:
    """Lay out the latest splits: when, the digits of the composite and of its factors, and the method.

    Returns:
        Table: The table.
    """
    table = Table(box=None, pad_edge=False, show_edge=False, show_header=False)

    # Each split takes a line, as the dashboard counts them.
    for _ in range(3):
        table.add_column(no_wrap=True, overflow="ellipsis")

    for x in splits:
        factors = f" into {' · '.join(str(d) for d in x.factors)} digits" if x.factors else ""
        at = time.strftime("%H:%M:%S", time.localtime(x.ended_at))
        table.add_row(at, f"C{x.digits}{factors}", method_name(x.method))

    return table


class Replay:
    """The log lines to print as the dashboard ends: every warning and error, and the lines that ended the log.

    At most KEPT_WARNINGS warnings and errors are kept, the latest, and KEPT_TAIL lines of the end, printed in the order
    they were logged.
    """

    def __init__(self) -> None:
        """Start with no lines."""
        self._order: itertools.count[int] = itertools.count()
        self._warnings: collections.deque[tuple[int, str]] = collections.deque(maxlen=KEPT_WARNINGS)
        self._tail: collections.deque[tuple[int, str]] = collections.deque(maxlen=KEPT_TAIL)
        self._dropped: int = 0

    def add(self, line: LogLine) -> None:
        """Keep a line as it is logged, if it is to be printed."""
        entry = (next(self._order), line.text.rstrip("\n"))

        if line.level >= KEPT_LEVEL:
            self._dropped += len(self._warnings) == self._warnings.maxlen
            self._warnings.append(entry)

        self._tail.append(entry)

    def lines(self) -> list[str]:
        """Give the lines to print, in the order logged, after a note of the warnings and errors left out, if any.

        Returns:
            list[str]: The lines.
        """
        kept = dict(itertools.chain(self._warnings, self._tail))
        note = [f"({format_count(self._dropped, 'earlier warning or error', 'earlier warnings and errors')} not shown)"]

        return (note if self._dropped else []) + [kept[x] for x in sorted(kept)]


def _read(database: StateDatabase | str, reader: StateReader, now: float) -> Snapshot | str:
    """Read the session's state, or give why it can't be read.

    Args:
        database: The state database, or why it couldn't be opened.
        reader: What reads the state.
        now: The time, by the wall clock.

    Returns:
        Snapshot | str: The state, or why it can't be read.
    """
    if isinstance(database, str):
        return database

    try:
        return reader.read(database, now)
    except OSError as e:
        return str(e)


class _View:
    """The dashboard as drawn on the alternate screen from the run's log lines and the state read once a tick (View)."""

    def __init__(
        self, board: Board, console: Console, screen: Screen, replay: Replay, read: Callable[[float], Snapshot | str]
    ) -> None:
        """Draw a board on a console's screen, keeping the log in a replay, and reading the state as given."""
        self._board: Board = board
        self._console: Console = console
        self._screen: Screen = screen
        self._replay: Replay = replay
        self._read: Callable[[float], Snapshot | str] = read

    def take(self, message: JobList | LogLine | Stop) -> None:
        """Show the jobs running, or add a log line to the log's pane, keeping it to print as the dashboard ends."""
        if isinstance(message, JobList):
            self._board.running = message.jobs
        elif isinstance(message, LogLine):
            self._replay.add(message)
            self._board.log(message.text)

    def tick(self, late: float) -> None:
        """Read the session's state, and note how late the tick came."""
        state = self._read(time.time())
        at = time.monotonic()
        self._board.read(state, at)
        self._board.lateness.note(late, at)

    def draw(self) -> None:
        """Draw the board on the screen, filling it."""
        options = self._console.options
        lines = self._board.lines(self._console, time.time(), options, time.monotonic())
        self._screen.draw([encode(self._console, x) for x in lines], options.max_width)


def draw(
    messages: multiprocessing.Queue[JobList | LogLine | Stop], *, header: Header, database_path: Path, session_id: int
) -> None:
    """Fill the alternate screen with the dashboard until told to stop or the run ends, then print the log kept.

    What is printed of the log is what Replay keeps.

    Args:
        messages: The jobs running, as they change, and the log lines, in order.
        header: The run.
        database_path: The state database, read only.
        session_id: The run's session.
    """
    console = stderr_console()
    replay = Replay()
    board = Board(header)
    reader = StateReader(session_id, header.backend)
    database: StateDatabase | str

    try:
        database = StateDatabase(database_path, read_only=True)
    except UnusableDatabaseError as e:
        database = str(e)

    try:
        with Screen(console.file).entered() as screen:
            watch(messages, _View(board, console, screen, replay, partial(_read, database, reader)))
    finally:
        if isinstance(database, StateDatabase):
            database.close()

        # Printed however drawing ended, as the log kept is nowhere else.
        for line in replay.lines():
            console.print(Text.from_ansi(line), soft_wrap=True)


@contextlib.contextmanager
def dashboard(
    header: Header, database_path: Path, session_id: int, level: LogLevel | None
) -> Generator[Display[JobList]]:
    """Show the dashboard while the block runs, sending the run's log lines to it, and restore the log once it ends.

    Args:
        header: The run.
        database_path: The state database.
        session_id: The run's session.
        level: The level of log messages to show.

    Yields:
        Display[JobList]: The dashboard, to send the jobs running to.
    """
    board: Display[JobList] = Display(
        partial(draw, header=header, database_path=database_path, session_id=session_id),
        reset=RESTORE_SCREEN,
    )

    with showing(board, level):
        yield board
