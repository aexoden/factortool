# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""A dashboard drawn in a process of its own, sent a command's log lines, and any events it gives, in order.

Drawing in the command's own process would hold the interpreter's lock, delaying the threads that run and time the
command's jobs. The process ends once told to, or once the command has, however that ended, so that the terminal isn't
left with the dashboard on it and its cursor hidden.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import multiprocessing.process
import sys

from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from factortool.processes import leave_signals_to_parent, lower_priority
from factortool.util import DEFAULT_LOG_LEVEL, LOG_FORMAT, format_cpus, format_duration, setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    import loguru

    from factortool.util import LogLevel

# The seconds the command waits for the dashboard's process to end once told to, before ending it.
STOP_TIMEOUT = 5.0

# The width of a job's progress bar, in columns.
BAR_WIDTH = 20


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
    ) -> None:
        """Start the dashboard's process.

        Args:
            draw: What draws the dashboard in the process from the messages sent, until told to stop (Stop) or the
                command ends (parent_ended). It must pickle, as a function of a module, or a partial of one.
            initializer: What prepares the process, as its signals and priority, run in it first.
        """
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
            _ = sys.stderr.write(str(message))

    def close(self) -> None:
        """Have the dashboard end, waiting for it to, and end its process if it doesn't."""
        if self.alive:
            self.send(Stop())
            self._process.join(STOP_TIMEOUT)

        if self._process.is_alive():  # pragma: no cover (Only if drawing hangs)
            self._process.terminate()
            self._process.join()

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
        yield display
    finally:
        display.close()
        setup_logger(level)


@dataclass(frozen=True)
class JobRow:
    """A job to draw: its CPUs, from zero, what it is, when it began by the wall clock, and the seconds it is expected.

    Where nothing is expected, its time is said to be unknown, unless it is quiet, as for work no estimate is made for.
    """

    cpus: Sequence[int]
    label: str | Text
    began: float
    expected: float | None = None
    quiet: bool = False


@dataclass
class JobsLayout:
    """What a table of jobs keeps between redraws to hold still: the most its times' width and its rows have been."""

    time_width: int = 0
    job_rows: int = 0


def jobs_table(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (The jobs, the CPUs and the layout)
    jobs: Sequence[JobRow], free: Sequence[int], waiting: str | None, cpus: int, now: float, layout: JobsLayout
) -> Table:
    """Lay out each job's CPUs, what it is, its time against the time expected, and the CPUs free, if any.

    The CPUs' column is as wide as a range of the highest two, CPUs that don't fit going before the label instead, and
    the times never narrower than they have been (JobsLayout). Blank rows follow the jobs to make as many rows as there
    have been, so that the dashboard's height changes seldom as jobs start and end.

    Args:
        jobs: The jobs, in the order to draw them.
        free: The CPUs no job holds, from zero.
        waiting: Why the free CPUs wait, if known.
        cpus: The CPUs the command has.
        now: The time, by the wall clock.
        layout: What the table has kept from its earlier redraws, which this one adds to.

    Returns:
        Table: The table.
    """
    rows: list[tuple[str, str | Text, Text, str | Text | ProgressBar]] = []

    for job in jobs:
        took = now - job.began
        held = format_cpus(job.cpus).split(" ", 1)[1]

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
        rows.append((format_cpus(free).split(" ", 1)[1], Text(reason, style="dim"), Text(), ""))

    width = len(format_cpus(range(max(cpus - 2, 0), cpus)).split(" ", 1)[1])
    rows = [x if len(x[0]) <= width else ("", Text.assemble(f"CPUs {x[0]}: ", x[1]), *x[2:]) for x in rows]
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


def available() -> bool:
    """Whether a dashboard can be shown: standard error, which it is drawn on, is a terminal.

    Returns:
        bool: True if it can be.
    """
    return sys.stderr.isatty()
