# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""A dashboard drawn in a process of its own, sent a command's log lines, and any events it gives, in order.

Drawing in the command's own process would hold the interpreter's lock, delaying the threads that run and time the
command's jobs. The process ends once told to, or once the command has, however that ended, so that the terminal isn't
left with the dashboard on it and its cursor hidden.
"""

from __future__ import annotations

import contextlib
import io
import multiprocessing
import multiprocessing.process
import sys
import threading
import warnings

from dataclasses import dataclass
from typing import TYPE_CHECKING, TextIO, override

from loguru import logger
from rich.measure import Measurement
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from factortool.processes import leave_signals_to_parent, lower_priority
from factortool.util import DEFAULT_LOG_LEVEL, LOG_FORMAT, format_cpus, format_duration, setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    import loguru

    from rich.console import Console, ConsoleOptions, RenderResult

    from factortool.util import LogLevel

# The seconds the command waits for the dashboard's process to end once told to, before ending it.
STOP_TIMEOUT = 5.0

# The width of a job's progress bar, in columns.
BAR_WIDTH = 20

# What has a terminal show its cursor, and leave its alternate screen.
SHOW_CURSOR = "\x1b[?25h"
LEAVE_SCREEN = "\x1b[?1049l"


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


def start_display() -> None:
    """Prepare the process drawing a dashboard.

    It leaves the signals that end the command to the command, as its helper processes do (processes.start_worker),
    and is as nice as can be, but not idle, which would freeze the dashboard while the command's jobs hold every CPU. It
    takes a CPU little of its time as it draws once a second. It ends with the command by itself (parent_ended), and
    logs nothing, as a line it wrote would tear the dashboard.
    """
    leave_signals_to_parent()
    logger.remove()
    lower_priority(idle=False)


def _run[E](
    draw: Callable[[multiprocessing.Queue[E | LogLine | Stop]], None],
    messages: multiprocessing.Queue[E | LogLine | Stop],
    initializer: Callable[[], None],
) -> None:
    """Prepare the dashboard's process, and draw the dashboard."""
    initializer()
    draw(messages)


class Display[E]:
    """The process drawing a dashboard, and what sends it the command's events, of type E, and log lines."""

    def __init__(
        self,
        draw: Callable[[multiprocessing.Queue[E | LogLine | Stop]], None],
        initializer: Callable[[], None] = start_display,
        reset: str = SHOW_CURSOR,
    ) -> None:
        """Start the dashboard's process.

        Args:
            draw: What draws the dashboard in the process from the messages sent, until told to stop (Stop) or the
                command ends (parent_ended). It must pickle, as a function of a module, or a partial of one.
            initializer: What prepares the process, as its signals and priority, run in it first.
            reset: What restores the terminal, as the dashboard left it, if its process had to be killed.
        """
        self._reset: str = reset

        # Where the log goes once the process has ended, as standard error was when it started (showing).
        self._stderr: TextIO = sys.stderr
        context = multiprocessing.get_context()
        self._messages: multiprocessing.Queue[E | LogLine | Stop] = context.Queue()
        self._process: multiprocessing.process.BaseProcess = context.Process(
            target=_run, args=(draw, self._messages, initializer), daemon=True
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

        It is killed, as it ignores the signals that ask it to end, which are the command's (start_display). Where its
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


def _log_warning(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (As warnings.showwarning)
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,  # ruff: ignore[unused-function-argument] (Logged rather than written to it)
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
    label: str | Text | JobLabel
    began: float
    expected: float | None = None
    quiet: bool = False


@dataclass
class JobsLayout:
    """What a table of jobs keeps between redraws to hold still: the widest its CPUs and times have been, and rows."""

    cpu_width: int = 0
    time_width: int = 0
    job_rows: int = 0


def jobs_table(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (The jobs, the CPUs and the layout)
    jobs: Sequence[JobRow], free: Sequence[int], waiting: str | None, cpus: int, now: float, layout: JobsLayout
) -> Table:
    """Lay out each job's CPUs, what it is, its time against the time expected, and the CPUs free, if any.

    The CPUs' column is as wide as a range of the highest two, or the widest list of a job's CPUs up to MAX_CPU_WIDTH,
    CPUs that don't fit going before the label instead, and it and the times are never narrower than they have been
    (JobsLayout). The jobs are drawn in the order of their first CPUs, those holding none last, so that they keep their
    order as others start and end. Blank rows follow the jobs to make as many rows as there have been, so that the
    dashboard's height changes seldom as jobs start and end.

    Args:
        jobs: The jobs.
        free: The CPUs no job holds, from zero.
        waiting: Why the free CPUs wait, if known.
        cpus: The CPUs the command has.
        now: The time, by the wall clock.
        layout: What the table has kept from its earlier redraws, which this one adds to.

    Returns:
        Table: The table.
    """
    rows: list[tuple[str, str | Text | JobLabel, Text, str | Text | ProgressBar]] = []

    for job in sorted(jobs, key=lambda x: min(x.cpus, default=cpus)):
        took = now - job.began
        held = _cpu_list(job.cpus)

        if job.expected is None:
            unknown = "" if job.quiet else Text("time unknown", style="dim")
            rows.append((held, job.label, Text(format_duration(took)), unknown))
            continue

        over = took > job.expected
        time_text = Text(f"{format_duration(took)} / ~{format_duration(job.expected)}", style="red" if over else "")
        bar = ProgressBar(
            total=max(job.expected, 1e-9),
            completed=min(took, job.expected),
            width=BAR_WIDTH,
            complete_style="red" if over else "bar.complete",
        )
        rows.append((held, job.label, time_text, bar))

    if free:
        reason = "free" if waiting is None else f"free, {waiting}"
        rows.append((_cpu_list(free), Text(reason, style="dim"), Text(), ""))

    fitting = [len(x) for x in map(_cpu_list, (job.cpus for job in jobs)) if len(x) <= MAX_CPU_WIDTH]
    width = layout.cpu_width = max(layout.cpu_width, len(_cpu_list(range(max(cpus - 2, 0), cpus))), *fitting)
    rows = [x if len(x[0]) <= width else ("", _prefixed(x[1], f"CPUs {x[0]}: "), *x[2:]) for x in rows]
    layout.time_width = max(layout.time_width, *(x[2].cell_len for x in rows), 0)
    layout.job_rows = max(layout.job_rows, len(rows))

    # The table spans the width, the jobs' labels taking what the other columns leave, so that they stay put.
    table = Table(box=None, pad_edge=False, show_edge=False, expand=True)
    table.add_column("CPU", no_wrap=True, width=width)
    table.add_column("Job", ratio=1)
    table.add_column("Time", justify="right", no_wrap=True, min_width=layout.time_width)
    table.add_column("", no_wrap=True, width=BAR_WIDTH)

    for row in rows:
        table.add_row(*row)

    for _ in range(layout.job_rows - len(rows)):
        table.add_row("", "", "", "")

    return table


def _prefixed(label: str | Text | JobLabel, prefix: str) -> Text | JobLabel:
    """Give a job's label with text before it.

    Returns:
        Text | JobLabel: The label.
    """
    return label.prefixed(prefix) if isinstance(label, JobLabel) else Text.assemble(prefix, label)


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
