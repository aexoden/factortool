# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""A dashboard drawn in a process of its own, sent a command's log lines, and any events it gives, in order.

Drawing in the command's own process would hold the interpreter's lock, delaying the threads that run and time the
command's jobs. The dashboard is drawn as the messages sent change it, at most every FRAME_INTERVAL, and once a tick for
its clocks (watch). The process ends once told to, or once the command has, however that ended, so that the terminal
isn't left with the dashboard on it and its cursor hidden.
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import math
import multiprocessing
import multiprocessing.process
import queue
import sys
import threading
import time
import warnings

from dataclasses import dataclass
from typing import IO, TYPE_CHECKING, Protocol, TextIO, override

from loguru import logger
from rich.console import COLOR_SYSTEMS, Console
from rich.measure import Measurement
from rich.progress_bar import ProgressBar
from rich.segment import Segment
from rich.text import Text

from factortool.processes import leave_signals_to_parent
from factortool.util import DEFAULT_LOG_LEVEL, LOG_FORMAT, format_cpus, format_duration, setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    import loguru

    from rich.console import ConsoleOptions, RenderableType, RenderResult
    from rich.style import Style

    from factortool.util import LogLevel

# The seconds the command waits for the dashboard's process to end once told to, before ending it.
STOP_TIMEOUT = 5.0

# The fewest seconds between a dashboard's frames, and the seconds between its ticks, which redraw its clocks and bars.
FRAME_INTERVAL = 0.2
TICK_INTERVAL = 1.0

# How late a dashboard's tick may come, in seconds, as where its process was starved, before it says it was drawn late,
# and how long it says so.
LATE_AFTER = 1.0
LATE_SHOWN = 10.0

# The width of a job's progress bar, in columns.
BAR_WIDTH = 20

# What has a terminal show or hide its cursor, enter or leave its alternate screen, and wrap long lines or not.
SHOW_CURSOR = "\x1b[?25h"
HIDE_CURSOR = "\x1b[?25l"
ENTER_SCREEN = "\x1b[?1049h"
LEAVE_SCREEN = "\x1b[?1049l"
WRAP = "\x1b[?7h"
NO_WRAP = "\x1b[?7l"

# What restores a terminal a full-screen dashboard (Screen) has drawn on.
RESTORE_SCREEN = WRAP + LEAVE_SCREEN + SHOW_CURSOR

# What has a terminal clear its screen, erase a line, or all from the cursor down, move its cursor to the top left, and
# hold off showing what is written until it is all written, which a terminal that can't ignores.
CLEAR = "\x1b[H\x1b[2J"
ERASE_LINE = "\x1b[2K"
ERASE_DOWN = "\x1b[J"
HOME = "\x1b[H"
BEGIN_UPDATE = "\x1b[?2026h"
END_UPDATE = "\x1b[?2026l"

# The seconds after which a dashboard's frame is written whole (Screen, Foot), so that whatever disturbed the terminal
# since, as keys echoed, a line a tool wrote to it, or a resize undone within a frame, is drawn over.
REPAINT_INTERVAL = 5.0


@dataclass(frozen=True)
class LogLine:
    """A line of the command's log, formatted, with its colors as ANSI escapes, and the number of its level."""

    text: str
    level: int = 0


@dataclass(frozen=True)
class Stop:
    """The dashboard is to end."""


def log_line(message: loguru.Message) -> LogLine:
    """Give a message of the log as a line to send a dashboard.

    Returns:
        LogLine: The line, as formatted, with its level.
    """
    return LogLine(str(message), message.record["level"].no)


def parent_ended() -> bool:
    """Whether the process that started this one has ended, so that a dashboard drawn here is to end too.

    Returns:
        bool: True if it has.
    """
    parent = multiprocessing.parent_process()

    return parent is not None and not parent.is_alive()


class Inbox[T](Protocol):
    """Where a dashboard's messages, of type T, come from, as the queue its process is given (Display)."""

    def get(self, block: bool = True, timeout: float | None = None) -> T:  # ruff: ignore[boolean-annotated-positional-parameter, boolean-positional-parameter-default] (As a queue's)
        """Take the next message, waiting for one at most the seconds given, if any.

        Raises:
            queue.Empty: If none came in time.
        """
        ...

    def get_nowait(self) -> T:
        """Take the next message, if one is waiting.

        Raises:
            queue.Empty: If none is.
        """
        ...


class View[M](Protocol):
    """What a dashboard shows, kept from the messages of type M sent to it, drawn as they come and each tick (watch)."""

    def take(self, message: M) -> None:
        """Take in a message sent, as an event or a line of the log, but never one telling it to stop (Stop)."""
        ...

    def tick(self, late: float) -> None:
        """Bring what is shown up to date as a tick does, a second after the last, as by reading state anew.

        Args:
            late: The seconds the tick came late, as where the process was starved (Lateness).
        """
        ...

    def draw(self) -> None:
        """Draw what is shown."""
        ...


def watch[M](messages: Inbox[M], view: View[M]) -> None:
    """Draw a view as messages change it, and once a tick, until told to stop or the command ends.

    It draws at once whatever changes it, unless it finished drawing or ticking less than FRAME_INTERVAL ago, when it
    draws once that has passed, taking in the messages that came meanwhile together, so that its cost is bounded however
    fast messages come and however long a frame or a tick takes. The messages waiting are taken in before it draws, for
    at most FRAME_INTERVAL, so that a flood of them never holds off its ticks and frames (_take). It ticks every
    TICK_INTERVAL, drawing then too, and between ticks draws only as messages change the view.

    Args:
        messages: The messages, in order.
        view: The view.
    """
    tick = time.monotonic()
    rested = tick - FRAME_INTERVAL
    changed = False

    while True:
        due = min(tick, rested + FRAME_INTERVAL) if changed else tick
        wait = max(due - time.monotonic(), 0.0)

        try:
            if changed:
                # The messages coming before the frame due are taken in together, rather than each as it comes.
                time.sleep(wait)
                message = messages.get_nowait()
            else:
                message = messages.get(timeout=wait)
        except queue.Empty:
            pass
        else:
            if not _take(messages, message, view):
                return

            changed = True

        if parent_ended():
            return

        now = time.monotonic()
        worked = now >= tick

        if worked:
            view.tick(now - tick)
            # A tick that came late, as where the process was starved, is the last of those missed.
            tick = tick + TICK_INTERVAL if tick + TICK_INTERVAL > now else now + TICK_INTERVAL
            changed = True

        if changed and now >= rested + FRAME_INTERVAL:
            view.draw()
            worked, changed = True, False

        if worked:
            rested = time.monotonic()


class Lateness:
    """When a dashboard's tick last came notably late, and how late, which it says in its heading for a while.

    A frozen dashboard can't say so, so it says once it is drawn again, for LATE_SHOWN, that what was on the screen was
    stale, so that a screen that held still isn't taken for a quiet run.
    """

    def __init__(self) -> None:
        """Start with no tick late."""
        self._at: float = -math.inf
        self._by: float = 0.0

    def note(self, late: float, now: float) -> None:
        """Note how late a tick came, if more than LATE_AFTER.

        Args:
            late: The seconds it came late.
            now: The time, by the monotonic clock, so that a step of the wall clock doesn't keep it said.
        """
        if late > LATE_AFTER:
            self._at, self._by = now, late

    def marker(self, now: float) -> str | None:
        """Say how late the last tick to come notably late was, if it came less than LATE_SHOWN ago.

        Args:
            now: The time, by the monotonic clock.

        Returns:
            str | None: What to say, if anything.
        """
        return f"drawn {format_duration(self._by)} late" if now - self._at < LATE_SHOWN else None


def heading(title: str, markers: Iterable[str | None]) -> Text:
    """Give a dashboard's heading: its title, and after it in red, anything that marks what is shown as stale.

    Returns:
        Text: The heading.
    """
    return Text.assemble(title, *((f" \u00b7 {x}", "bold red") for x in markers if x is not None))


def _take[M](messages: Inbox[M], first: M, view: View[M]) -> bool:
    """Have a view take in a message and the others waiting after it, up to one telling it to stop, if any.

    It takes them for at most FRAME_INTERVAL, leaving the rest for later, so that a flood of messages never holds off
    the view's ticks and frames.

    Returns:
        bool: False if one told it to stop.
    """
    message = first
    until = time.monotonic() + FRAME_INTERVAL

    while not isinstance(message, Stop):
        view.take(message)

        if time.monotonic() >= until:
            return True

        try:
            message = messages.get_nowait()
        except queue.Empty:
            return True

    return False


def _run[E](
    draw: Callable[[multiprocessing.Queue[E | LogLine | Stop]], None],
    messages: multiprocessing.Queue[E | LogLine | Stop],
) -> None:
    """Draw a dashboard in its own process, from the messages sent.

    The process leaves the signals that end the command to the command, as its helper processes do
    (processes.start_worker), but keeps the normal priority the command's tools run at: a lower one would freeze the
    dashboard while they hold every CPU. What it takes of a CPU it thus takes from them, so its drawing is to stay
    cheap. It ends with the command by itself (parent_ended), and logs nothing, as a line it wrote would tear the
    dashboard.
    """
    leave_signals_to_parent()
    logger.remove()
    draw(messages)


class Display[E]:
    """The process drawing a dashboard, and what sends it the command's events, of type E, and log lines."""

    def __init__(
        self,
        draw: Callable[[multiprocessing.Queue[E | LogLine | Stop]], None],
        reset: str = SHOW_CURSOR,
    ) -> None:
        """Start the dashboard's process.

        Args:
            draw: What draws the dashboard in the process from the messages sent, until told to stop (Stop) or the
                command ends (parent_ended). It must pickle, as a function of a module, or a partial of one.
            reset: What restores the terminal, as the dashboard left it, if its process had to be killed.
        """
        self._reset: str = reset

        # Where the log goes once the process has ended, as standard error was when it started (showing).
        self._stderr: TextIO = sys.stderr
        context = multiprocessing.get_context()
        self._messages: multiprocessing.Queue[E | LogLine | Stop] = context.Queue()
        self._process: multiprocessing.process.BaseProcess = context.Process(
            target=_run, args=(draw, self._messages), daemon=True
        )
        self._process.start()

    @property
    def alive(self) -> bool:
        """Whether the dashboard's process is running."""
        return self._process.is_alive()

    def send(self, message: E | LogLine | Stop) -> None:
        """Send an event or log line to the dashboard, unless its process has ended, as nothing would read it."""
        if self.alive:
            self._messages.put(message)

    def write(self, message: loguru.Message) -> None:
        """Send a log line to the dashboard, or where its process has ended, write it to standard error instead."""
        if self.alive:
            self.send(log_line(message))
        else:
            _ = self._stderr.write(str(message))

    def close(self) -> None:
        """Have the dashboard end, waiting for it to, and kill its process if it doesn't.

        It is killed, as it ignores the signals that ask it to end, which are the command's (_run). Where its
        process didn't end by itself, as it was killed, here or otherwise, or failed, the terminal is restored.
        """
        if self.alive:
            self.send(Stop())
            self._process.join(STOP_TIMEOUT)

        if self._process.is_alive():
            self._process.kill()

        self._process.join()

        if self._process.exitcode != 0:
            with contextlib.suppress(OSError, ValueError):
                _ = self._stderr.write(self._reset)
                self._stderr.flush()

        # What wasn't read by the time the process ended never will be, and waiting to flush it would wait for ever.
        self._messages.close()
        self._messages.cancel_join_thread()


@contextlib.contextmanager
def showing[E](display: Display[E], level: LogLevel | None) -> Generator[Display[E]]:
    """Send the log to a dashboard while the block runs, then close it and restore the log.

    Args:
        display: The dashboard.
        level: The level of log messages to send.

    Yields:
        Display[E]: The dashboard, to send events to.
    """
    try:
        _ = logger.configure(
            handlers=[
                {"sink": display.write, "format": LOG_FORMAT, "level": level or DEFAULT_LOG_LEVEL, "colorize": True}
            ]
        )

        with capturing_stderr():
            yield display
    finally:
        display.close()
        setup_logger(level)


@contextlib.contextmanager
def capturing_stderr() -> Generator[None]:
    """Log what would be written to standard error while the block runs, as it would tear a dashboard drawn there.

    A thread's uncaught exception is logged as an error, a Python warning as a warning, and each other line written to
    sys.stderr as a warning. What a library or process writes to the file descriptor itself isn't caught.

    Yields:
        None: Control, for the duration of the block.
    """
    writer = _LogWriter(sys.stderr)
    excepthook, showwarning = threading.excepthook, warnings.showwarning
    threading.excepthook, warnings.showwarning = _log_thread_exception, _log_warning

    try:
        with contextlib.redirect_stderr(writer):
            yield
    finally:
        threading.excepthook, warnings.showwarning = excepthook, showwarning
        writer.close()


def _log_thread_exception(args: threading.ExceptHookArgs) -> None:
    """Log a thread's uncaught exception as an error, as threading.excepthook, unless it is the thread's exit."""
    if args.exc_type is SystemExit:
        return

    name = "?" if args.thread is None else args.thread.name
    logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).error("Uncaught exception in {}", name)


def _log_warning(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (As warnings.showwarning)
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,  # ruff: ignore[unused-function-parameter] (Logged rather than written to it)
    line: str | None = None,
) -> None:
    """Log a Python warning as a warning, as warnings.showwarning."""
    logger.warning("{}", warnings.formatwarning(message, category, filename, lineno, line).rstrip())


class _LogWriter(io.TextIOBase):
    """Standard error, logging each line written as a warning, and passing on what is written as it logs one."""

    def __init__(self, stderr: TextIO) -> None:
        """Log what is written in place of writing it to the stream given."""
        self._stderr: TextIO = stderr
        self._lock: threading.Lock = threading.Lock()
        self._buffer: str = ""

        # Whether the thread is logging a line, so that what logging writes here goes to the stream instead.
        self._logging: threading.local = threading.local()

    @override
    def writable(self) -> bool:
        return True

    @override
    def write(self, s: str) -> int:
        if getattr(self._logging, "active", False):
            return self._stderr.write(s)

        with self._lock:
            *lines, self._buffer = (self._buffer + s).split("\n")

        for line in lines:
            self._log(line)

        return len(s)

    @override
    def close(self) -> None:
        with self._lock:
            rest, self._buffer = self._buffer, ""

        self._log(rest)
        super().close()

    def _log(self, line: str) -> None:
        """Log a line written, unless it is blank."""
        if not line.strip():
            return

        self._logging.active = True

        try:
            logger.warning("{}", line)
        finally:
            self._logging.active = False


# The fewest characters of a number a job's label keeps, its head cut instead, as with fewer the number says little.
MIN_NUMBER_WIDTH = 9

# The widest the CPUs' column of a table of jobs grows to fit a job's CPUs, those of a job holding more going before its
# label instead.
MAX_CPU_WIDTH = 16


@dataclass(frozen=True)
class JobLabel:
    """A job's label as a head, drawn whole, and a number after it, cut in its middle where the rest doesn't fit.

    The number keeps its first and last digits, which tell it apart. Where the head leaves it fewer than
    MIN_NUMBER_WIDTH characters, the head's end is cut instead, and the number only once it alone is wider than the
    label's room.
    """

    head: Text
    number: str

    def prefixed(self, prefix: str) -> JobLabel:
        """Give the label with text before its head.

        Returns:
            JobLabel: The label.
        """
        return JobLabel(Text.assemble(prefix, self.head), self.number)

    @override
    def __hash__(self) -> int:
        """Hash the label by its text, so that its rendering can be kept (JobsTable).

        Returns:
            int: The hash.
        """
        return hash((self.head.plain, self.number))

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:  # ruff: ignore[bad-dunder-method-name] (Rich's protocol for drawing)
        """Draw the label in the width given, cutting the number to fit.

        Yields:
            Text: The label.
        """
        width = max(options.max_width, 1)
        number = middle_ellipsis(self.number, min(max(width - self.head.cell_len, MIN_NUMBER_WIDTH), width))
        head = self.head.copy() if width > len(number) else Text()
        head.truncate(width - len(number), overflow="ellipsis")
        yield Text.assemble(head, number, no_wrap=True)

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:  # ruff: ignore[bad-dunder-method-name] (Rich's protocol for measuring)
        """Measure the label: its head and a number cut to the fewest characters kept, or all of it.

        Returns:
            Measurement: The narrowest and widest it is drawn.
        """
        head = self.head.cell_len

        return Measurement(head + min(len(self.number), MIN_NUMBER_WIDTH), head + len(self.number))


def middle_ellipsis(text: str, width: int) -> str:
    """Cut text to the width given, at least one, if it is wider, by putting an ellipsis in place of its middle.

    Returns:
        str: The text.
    """
    if len(text) <= width:
        return text

    kept = max(width - 1, 0)

    return f"{text[: (kept + 1) // 2]}\u2026{text[len(text) - kept // 2 :]}"


@dataclass(frozen=True)
class JobRow:
    """A job to draw: its CPUs, from zero, what it is, when it began by the wall clock, and the seconds it is expected.

    Where nothing is expected, its time is said to be unknown, unless it is quiet, as for work no estimate is made for.
    """

    cpus: Sequence[int]
    label: str | JobLabel
    began: float
    expected: float | None = None
    quiet: bool = False


# What the lines of a dashboard are rendered as: each a line of segments.
type Lines = list[list[Segment]]

# The columns between those of a table of jobs, and between its two halves where it is drawn in two.
JOBS_GAP = 2
COLUMNS_GAP = 4

# The fewest columns each label of a table of jobs drawn in two keeps, as taken with the CPUs' column as wide as a range
# of the highest two and the times this wide, so that whether it is drawn in two depends on the CPUs and the terminal's
# size alone (job_columns), not on what runs.
MIN_LABEL_WIDTH = 40
TIME_ALLOWANCE = len("1h 00m / ~1h 00m")


def job_columns(cpus: int, width: int, room: int) -> int:
    """Give how many columns a table of jobs is drawn in: two where one would take more lines than its room, else one.

    One column takes a heading and a row for each CPU, as it does with each running a job of its own, and the jobs'
    composites are shown whole there. Two are drawn only where each leaves a label MIN_LABEL_WIDTH: a terminal narrower
    keeps to one, its jobs taking the lines they need. As this depends only on the CPUs and the terminal's size, the
    table changes its columns only as the terminal is resized.

    Args:
        cpus: The CPUs the command has.
        width: The terminal's width.
        room: The most lines the table is to take in one column.

    Returns:
        int: The columns, one or two.
    """
    if cpus == 1 or cpus + 1 <= room:
        return 1

    column = (width - COLUMNS_GAP + 1) // 2
    cpu_width = len(_cpu_list(range(max(cpus - 2, 0), cpus)))

    return 2 if column - cpu_width - TIME_ALLOWANCE - BAR_WIDTH - 3 * JOBS_GAP >= MIN_LABEL_WIDTH else 1


def render_lines(console: Console, options: ConsoleOptions, renderable: RenderableType, width: int) -> Lines:
    """Render a renderable as lines each exactly the width given.

    Returns:
        Lines: The lines.
    """
    return console.render_lines(renderable, options.update_width(max(width, 1)), pad=True)


class Memo[T]:
    """What a part of a dashboard was last made into, made again only once what it is made from changes (get)."""

    def __init__(self) -> None:
        """Start with nothing made."""
        self._key: object = _UNMADE
        self._value: T | None = None

    def get(self, key: object, make: Callable[[], T]) -> T:
        """Give what was made from a key, made afresh unless it equals the key last made from.

        Args:
            key: All that what is made depends on, compared by equality, such as the width and the data shown.
            make: What makes it.

        Returns:
            T: What was made.
        """
        if self._value is None or key != self._key:
            self._value, self._key = make(), key

        return self._value


# What no key equals, so that a Memo makes its value on first use.
_UNMADE = object()


class JobsTable:
    """A table of jobs: each job's CPUs, what it is, its time against the time expected, and the CPUs free, if any.

    It holds still between redraws: its CPUs' and times' columns are never narrower, nor it shorter, than they have
    been, in one column or in two (job_rows, half_rows). Only the jobs' times and bars are drawn afresh each time: each
    label is rendered once at its width, and each bar once for each length it is drawn at.
    """

    def __init__(self) -> None:
        """Start a table that has drawn nothing."""
        self.cpu_width: int = 0
        self.time_width: int = 0
        self.job_rows: int = 0
        self.half_rows: int = 0
        self._labels: dict[tuple[str | JobLabel, str, bool, int], list[Segment]] = {}
        self._bars: dict[tuple[int, bool], list[Segment]] = {}

    def lines(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (The console, the jobs and the CPUs)
        self,
        console: Console,
        options: ConsoleOptions,
        jobs: Sequence[JobRow],
        free: Sequence[int],
        waiting: str | None,
        cpus: int,
        now: float,
        *,
        columns: int = 1,
    ) -> Lines:
        """Draw the table across the width of the options given, the jobs' labels taking what the rest leaves.

        The CPUs' column is as wide as a range of the highest two, or the widest list of a job's CPUs up to
        MAX_CPU_WIDTH, CPUs that don't fit going before the label instead. The jobs are drawn in the order of their
        first CPUs, those holding none last, so that they keep their order as others start and end. Blank rows follow
        the jobs to make as many rows as there have been, so that the dashboard's height changes seldom.

        In two columns (job_columns), side by side, the jobs whose first CPUs are in the first half of the CPUs go on
        the left, and the others, those holding none among them, on the right, each in the order of its CPUs, and the
        CPUs free in each half after them. Why the free CPUs wait is given once, with the first of them.

        Args:
            console: The console drawn on.
            options: Its options, giving the width.
            jobs: The jobs.
            free: The CPUs no job holds, from zero.
            waiting: Why the free CPUs wait, if known.
            cpus: The CPUs the command has.
            now: The time, by the wall clock.
            columns: The columns to draw it in, one or two.

        Returns:
            Lines: The table's lines, a heading first.
        """
        width = options.max_width
        rows = [self._row(console, options, x, now) for x in sorted(jobs, key=lambda x: min(x.cpus, default=cpus))]
        reason = "free" if waiting is None else f"free, {waiting}"
        fitting = [len(x.cpus) for x in rows if len(x.cpus) <= MAX_CPU_WIDTH]
        self.cpu_width = max(self.cpu_width, len(_cpu_list(range(max(cpus - 2, 0), cpus))), *fitting)
        self.time_width = max(self.time_width, *(len(x.time) for x in rows), 0)
        column = (width - COLUMNS_GAP + 1) // 2
        labels: dict[tuple[str | JobLabel, str, bool, int], list[Segment]] = {}

        if columns == 1:
            rows += _free(free, reason)
            self.job_rows = max(self.job_rows, len(rows))
            lines = self._column(console, options, rows, width, self.job_rows, labels)
        else:
            half = (cpus + 1) // 2
            first = [x for x in free if x < half]
            left = [x for x in rows if x.first < half] + _free(first, reason)
            right = [x for x in rows if x.first >= half] + _free(
                [x for x in free if x >= half], "free" if first else reason
            )

            self.half_rows = max(self.half_rows, len(left), len(right))
            gap = Segment(" " * COLUMNS_GAP)
            lines = [
                [*x, gap, *y]
                for x, y in zip(
                    self._column(console, options, left, column, self.half_rows, labels),
                    self._column(console, options, right, width - COLUMNS_GAP - column, self.half_rows, labels),
                    strict=True,
                )
            ]

        # Only the labels drawn are kept, so that those of jobs long ended are let go.
        self._labels = labels

        return [Segment.adjust_line_length(x, width) for x in lines]

    def _column(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (The console, the rows and the room)
        self,
        console: Console,
        options: ConsoleOptions,
        rows: Sequence[_Row],
        width: int,
        height: int,
        labels: dict[tuple[str | JobLabel, str, bool, int], list[Segment]],
    ) -> Lines:
        """Draw rows of the table in a column of the width given, under a heading, with blank rows to the height given.

        Each label drawn is added to those given, rendered only if it wasn't drawn last time.

        Returns:
            Lines: The column's lines, each the width given.
        """
        time_width = max(self.time_width, len("Time"))
        label_width = max(width - self.cpu_width - time_width - BAR_WIDTH - 3 * JOBS_GAP, 1)
        gap = Segment(" " * JOBS_GAP)
        heading = console.get_style("table.header")
        lines = [
            [
                Segment("CPU".ljust(self.cpu_width), heading),
                gap,
                Segment("Job".ljust(label_width), heading),
                gap,
                Segment("Time".rjust(time_width), heading),
                Segment(" " * (JOBS_GAP + BAR_WIDTH)),
            ]
        ]

        for row in rows:
            held, prefix = (row.cpus, "") if len(row.cpus) <= self.cpu_width else ("", f"CPUs {row.cpus}: ")
            key = (row.label, prefix, row.free, label_width)
            label = labels[key] = labels.get(key) or self._labels.get(key) or self._label(console, options, key)
            time = Segment(row.time.rjust(time_width), row.time_style)
            lines.append([Segment(held.ljust(self.cpu_width)), gap, *label, gap, time, gap, *row.tail])

        lines.extend([Segment(" " * width)] for _ in range(height - len(rows)))

        return [Segment.adjust_line_length(x, width) for x in lines]

    def _row(self, console: Console, options: ConsoleOptions, job: JobRow, now: float) -> _Row:
        """Give a job's row: its CPUs, its label, its time, and its bar, or that its time is unknown, unless quiet.

        Returns:
            _Row: The row.
        """
        took = now - job.began
        held = _cpu_list(job.cpus)
        first = min(job.cpus, default=sys.maxsize)

        if job.expected is None:
            unknown = [] if job.quiet else [Segment("time unknown", console.get_style("dim"))]
            return _Row(held, job.label, format_duration(took), None, unknown, first)

        over = took > job.expected
        time = f"{format_duration(took)} / ~{format_duration(job.expected)}"
        halves = int(2 * BAR_WIDTH * min(max(took / max(job.expected, 1e-9), 0.0), 1.0))

        if (bar := self._bars.get((halves, over))) is None:
            style = "red" if over else "bar.complete"
            drawn = ProgressBar(2 * BAR_WIDTH, halves, BAR_WIDTH, complete_style=style, finished_style=style)
            # A bar with nothing done draws nothing without colors, so it is padded rather than taken as a line.
            segments = list(console.render(drawn, options.update_width(BAR_WIDTH)))
            bar = self._bars[halves, over] = Segment.adjust_line_length(segments, BAR_WIDTH)

        return _Row(held, job.label, time, console.get_style("red") if over else None, bar, first)

    @staticmethod
    def _label(console: Console, options: ConsoleOptions, key: tuple[str | JobLabel, str, bool, int]) -> list[Segment]:
        """Render a row's label at its width: its label, after its CPUs where they don't fit their column.

        Returns:
            list[Segment]: The label's line.
        """
        label, prefix, free, width = key
        renderable: RenderableType

        if isinstance(label, JobLabel):
            renderable = label.prefixed(prefix) if prefix else label
        else:
            renderable = Text.assemble(prefix, (label, "dim" if free else ""), no_wrap=True, overflow="ellipsis")

        return render_lines(console, options, renderable, width)[0]


def _free(cpus: Sequence[int], reason: str) -> list[_Row]:
    """Give the row of a table of jobs giving the CPUs free, and why they wait, if any are free.

    Returns:
        list[_Row]: The row, if any.
    """
    return [_Row(_cpu_list(cpus), reason, "", None, [], free=True)] if cpus else []


@dataclass(frozen=True)
class _Row:
    """A row of a table of jobs: its CPUs as listed, its label, its time and that time's style, and what follows it.

    What follows is its bar, or that its time is unknown, or nothing. A job's first CPU places it, those holding none
    after the rest. A row of CPUs free has its label dimmed, and is placed after the jobs.
    """

    cpus: str
    label: str | JobLabel
    time: str
    time_style: Style | None
    tail: list[Segment]
    first: int = sys.maxsize
    free: bool = False


class Screen:
    """A terminal's alternate screen, drawn a frame at a time, each frame written as only the lines that changed.

    A frame is written whole where it is the first, the terminal's size has changed, or REPAINT_INTERVAL has passed
    since the last written whole. The lines must each be as wide as the terminal, as they are drawn as they are, without
    wrapping, and they are as many as its lines. Each is erased as it is written, as a terminal may draw a character
    wider or narrower than Rich counts it. The cursor is left at the top left, so that keys echoed land there.
    """

    def __init__(self, file: IO[str]) -> None:
        """Draw on the terminal a file writes to, once entered (entered)."""
        self._file: IO[str] = file
        self._lines: list[str] = []
        self._width: int = 0

        # When a frame was last written whole, by the monotonic clock.
        self._painted: float = 0.0

    @contextlib.contextmanager
    def entered(self) -> Generator[Screen]:
        """Draw on the alternate screen, its cursor hidden and long lines cut, until the block ends, however it ends.

        Yields:
            Screen: The screen, to draw on.
        """
        self._write(ENTER_SCREEN + HIDE_CURSOR + NO_WRAP + CLEAR)

        try:
            yield self
        finally:
            self._write(RESTORE_SCREEN)

    def draw(self, lines: Sequence[str], width: int) -> None:
        """Draw a frame, writing only the lines that differ from the last frame's, or all of them, as the class says.

        Args:
            lines: The lines, from the top, each with its styles as ANSI escapes, as wide as the terminal.
            width: The terminal's width.
        """
        now = time.monotonic()
        whole = width != self._width or len(lines) != len(self._lines) or now - self._painted >= REPAINT_INTERVAL
        changed = [
            f"\x1b[{row};1H{ERASE_LINE}{line}"
            for row, line in enumerate(lines, 1)
            if whole or line != self._lines[row - 1]
        ]
        self._lines, self._width = list(lines), width

        if whole:
            self._painted = now

        if changed:
            self._write(BEGIN_UPDATE + "".join(changed) + HOME + END_UPDATE)

    def _write(self, text: str) -> None:
        """Write text to the terminal at once."""
        _ = self._file.write(text)
        self._file.flush()


class Foot:
    """The foot of a terminal, below what is printed on it, drawn a frame at a time as only the lines that changed.

    Lines printed above it go with a frame (draw). A frame is written whole where it is the first, it is a different
    height, the terminal's width has changed, lines are printed above it, or REPAINT_INTERVAL has passed since the last
    written whole. Its lines must each be at most as wide as the terminal, and no more than its lines, as each frame
    moves up from the last line of the one before to its first. The cursor is hidden, and left at the start of the last
    line, so that keys echoed land there.
    """

    def __init__(self, file: IO[str]) -> None:
        """Draw at the foot of the terminal a file writes to, once entered (entered)."""
        self._file: IO[str] = file
        self._lines: list[str] = []
        self._width: int = 0

        # When a frame was last written whole, by the monotonic clock.
        self._painted: float = 0.0

    @contextlib.contextmanager
    def entered(self) -> Generator[Foot]:
        """Draw with the cursor hidden until the block ends, then take what is drawn away, however the block ends.

        Yields:
            Foot: The foot, to draw on.
        """
        self._write(HIDE_CURSOR)

        try:
            yield self
        finally:
            self._write(self._to_top() + ERASE_DOWN + SHOW_CURSOR)
            self._lines = []

    def draw(self, lines: Sequence[str], width: int, above: Sequence[str] = ()) -> None:
        """Draw a frame, and print lines above it, writing only what differs from the last, or all of it.

        Args:
            lines: The lines, from the top, each with its styles as ANSI escapes.
            width: The terminal's width.
            above: The lines to print above it, each with its styles as ANSI escapes, wrapped as the terminal does.
        """
        now = time.monotonic()
        whole = (
            bool(above)
            or width != self._width
            or len(lines) != len(self._lines)
            or now - self._painted >= REPAINT_INTERVAL
        )

        if whole:
            text = "".join(f"{x}\n" for x in above) + "\n".join(lines)
            frame = self._to_top() + ERASE_DOWN + text + "\r"
            self._painted = now
        else:
            frame = self._changed(lines)

        self._lines, self._width = list(lines), width

        if frame:
            self._write(BEGIN_UPDATE + frame + END_UPDATE)

    def _to_top(self) -> str:
        """Give what moves the cursor from where a frame left it to the start of the frame's first line.

        Returns:
            str: The escapes.
        """
        return "\r" + (f"\x1b[{len(self._lines) - 1}A" if len(self._lines) > 1 else "")

    def _changed(self, lines: Sequence[str]) -> str:
        """Give what writes the lines that differ from the last frame's, as many, leaving the cursor as a frame does.

        Returns:
            str: The escapes and lines, or nothing if none differ.
        """
        changed = [row for row, (old, new) in enumerate(zip(self._lines, lines, strict=True)) if old != new]

        if not changed:
            return ""

        text, at = self._to_top(), 0

        for row in changed:
            text += (f"\x1b[{row - at}B" if row > at else "") + "\r" + ERASE_LINE + lines[row]
            at = row

        last = len(lines) - 1

        return text + (f"\x1b[{last - at}B" if last > at else "") + "\r"

    def _write(self, text: str) -> None:
        """Write text to the terminal at once."""
        _ = self._file.write(text)
        self._file.flush()


if sys.platform == "win32":
    import msvcrt

    from ctypes import wintypes

    # The mode of a Windows console in which it acts on ANSI escapes, as a terminal does.
    ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004

    def enable_escapes(file: TextIO) -> bool:
        """Have the Windows console a file writes to act on ANSI escapes, as a terminal does, where it doesn't yet.

        Where the file writes to no console, nothing changes.

        Returns:
            bool: True if the file writes to a console that now acts on escapes.

        Raises:
            WinError: If the console's mode couldn't be set.
        """
        try:
            handle = msvcrt.get_osfhandle(file.fileno())
        except OSError, ValueError:
            return False

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL
        mode = wintypes.DWORD()

        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False

        if not kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
            raise ctypes.WinError(ctypes.get_last_error())

        return True

else:

    def enable_escapes(file: TextIO) -> bool:  # ruff: ignore[unused-function-parameter] (Windows' needs it)
        """Have a terminal act on ANSI escapes, which it does already where it isn't a Windows console.

        Returns:
            bool: True, as it does.
        """
        return True


def stderr_console() -> Console:
    """Make the Rich console a dashboard draws on, standard error, having it act on ANSI escapes where it can.

    Rich judges whether a Windows console acts on escapes by standard output's, so it is told where standard error's
    does: otherwise, with standard output redirected, it would draw bars in hyphens, in 16 colors, a column narrower.

    Returns:
        Console: The console.
    """
    escapes = False

    with contextlib.suppress(OSError):
        escapes = enable_escapes(sys.stderr)

    return Console(stderr=True, legacy_windows=False if escapes else None)


def encode(console: Console, line: Iterable[Segment]) -> str:
    """Give a line of segments as text with its styles as ANSI escapes, in the console's colors.

    Returns:
        str: The text.
    """
    if console.no_color:
        line = Segment.remove_color(line)

    colors = None if console.color_system is None else COLOR_SYSTEMS[console.color_system]

    return "".join(style.render(text, color_system=colors) if style else text for text, style, _ in line)


def available() -> bool:
    """Whether a dashboard can be shown: standard error, which it is drawn on, is a terminal.

    Returns:
        bool: True if it can be.
    """
    return sys.stderr.isatty()


def _cpu_list(cpus: Sequence[int]) -> str:
    """Give CPUs, from zero, as a list from one, such as "1\u20134, 7", or a dash where there are none.

    Returns:
        str: The list.
    """
    return format_cpus(cpus).split(" ", 1)[1] if cpus else "\u2013"
