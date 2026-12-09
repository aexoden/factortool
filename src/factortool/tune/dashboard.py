# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""tune's dashboard: a panel at the foot of the terminal showing what each CPU is doing and how far tuning has come.

It is drawn in a process of its own, from the events tuning gives (status.StatusEvent) and its log lines, sent to it in
order: drawing in tuning's own process would hold the interpreter's lock, delaying the threads timing the runs, as a
refit would (main.Tuner).
"""

from __future__ import annotations

import contextlib
import math
import multiprocessing
import multiprocessing.process
import queue
import sys
import time

from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger
from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from factortool.tune.report import format_sizes
from factortool.tune.status import TuneStatus, format_cpus
from factortool.util import DEFAULT_LOG_LEVEL, LOG_FORMAT, format_count, format_duration, setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    import loguru

    from rich.console import ConsoleOptions, RenderableType, RenderResult

    from factortool.tune.status import Progress, StatusEvent
    from factortool.util import LogLevel

# The seconds between redraws of the panel, which also bound how late an event is shown.
REFRESH_INTERVAL = 1.0

# The seconds tuning waits for the dashboard's process to end once told to, before ending it.
STOP_TIMEOUT = 5.0

# The width of a job's progress bar, in columns.
BAR_WIDTH = 20


@dataclass(frozen=True)
class Header:
    """What the panel's heading gives of the session: the range of sizes, the CPUs and the precision asked for."""

    min_digits: int
    max_digits: int
    cpus: int
    precision: float


@dataclass(frozen=True)
class LogLine:
    """A line of tuning's log, formatted, with its colors as ANSI escapes, to be shown above the panel."""

    text: str


@dataclass(frozen=True)
class Stop:
    """The dashboard is to end."""


type Message = StatusEvent | LogLine | Stop


@dataclass
class Layout:
    """What the panel keeps between redraws so that it holds still: its times never narrow, nor it shortens.

    Each is the most it has been: the width of the jobs' times, the rows of the jobs, and the lines the progress and
    the sizes below them have taken together at the width they were last drawn at.
    """

    time_width: int = 0
    job_rows: int = 0
    foot_lines: int = 0
    foot_width: int = 0


def render(status: TuneStatus, header: Header, now: float, layout: Layout | None = None) -> RenderableType:
    """Draw the panel: a heading, each CPU's job and its time against the time expected, the progress and the sizes.

    Args:
        status: The status.
        header: The session.
        now: The time, by the wall clock.
        layout: What the panel has kept from its earlier redraws, which this one adds to, if any.

    Returns:
        RenderableType: The panel.
    """
    layout = layout or Layout()
    sizes = format_sizes(range(header.min_digits, header.max_digits + 1))
    heading = (
        f"tune {sizes} · {format_count(header.cpus, 'CPU')} · ±{header.precision:.0%} · "
        f"{format_duration(now - status.start)}"
    )

    return Group(
        Rule(heading, align="left"),
        _jobs(status, now, layout),
        _Steady(Group(_progress(status, now), _sizes(status.progress)), layout),
    )


def _jobs(status: TuneStatus, now: float, layout: Layout) -> Table:
    """Lay out each job's CPUs, what it is, its time against the time expected, and the CPUs free, if any.

    The CPUs' column is as wide as a range of the highest two, CPUs that don't fit going before the label instead, and
    the times never narrower than they have been (Layout). Blank rows follow the jobs to make as many rows as there
    have been, so that the panel's height changes seldom as jobs start and end.

    Returns:
        Table: The table.
    """
    rows: list[tuple[str, str | Text, Text, str | Text | ProgressBar]] = []

    for job in status.held():
        took = now - job.began
        cpus = format_cpus(job.cpus).split(" ", 1)[1]

        if job.expected is None:
            unknown = "" if job is status.refit else Text("time unknown", style="dim")
            rows.append((cpus, job.label, Text(format_duration(took)), unknown))
            continue

        over = took > job.expected
        time_text = Text(f"{format_duration(took)} / ~{format_duration(job.expected)}", style="red" if over else "")
        bar = ProgressBar(
            total=max(job.expected, 1e-9),
            completed=min(took, job.expected),
            width=BAR_WIDTH,
            complete_style="red" if over else "bar.complete",
        )
        rows.append((cpus, job.label, time_text, bar))

    if free := status.free():
        reason = "free" if status.waiting is None else f"free, {status.waiting}"
        rows.append((format_cpus(free).split(" ", 1)[1], Text(reason, style="dim"), Text(), ""))

    width = len(format_cpus(range(max(status.cpus - 2, 0), status.cpus)).split(" ", 1)[1])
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


class _Steady:
    """A renderable drawn on never fewer lines than it has taken before at the same width (Layout.foot_lines).

    Blank lines end it where it takes fewer.
    """

    def __init__(self, renderable: RenderableType, layout: Layout) -> None:
        """Draw a renderable, keeping the lines it takes in a layout."""
        self.renderable: RenderableType = renderable
        self.layout: Layout = layout

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:  # ruff: ignore[bad-dunder-method-name] (Rich's protocol for drawing)
        """Draw the renderable, followed by as many blank lines as it takes fewer than it has.

        Yields:
            Segment: The lines.
        """
        lines = console.render_lines(self.renderable, options, pad=False)

        if options.max_width != self.layout.foot_width:
            self.layout.foot_lines, self.layout.foot_width = 0, options.max_width

        self.layout.foot_lines = max(self.layout.foot_lines, len(lines))

        for line in lines:
            yield from line
            yield Segment.line()

        for _ in range(self.layout.foot_lines - len(lines)):
            yield Segment.line()


def _progress(status: TuneStatus, now: float) -> Text:
    """Sum up how far tuning has come: the sizes settled, the runs made, and the time left.

    Returns:
        Text: The summary.
    """
    parts: list[str] = []

    if status.progress is not None:
        parts.append(f"Sizes: {len(status.progress.settled)} of {len(status.progress.sizes)} settled")

    failed = f", {status.failed} failed" if status.failed else ""
    parts.append(f"Runs: {status.made:,} made{failed}")

    if (left := status.time_left(now)) is not None:
        parts.append(f"Time left: {left}" if left == "unknown" else f"Time left: {left} (rough forecast)")

    if status.time_limit is not None:
        parts.append(f"{format_duration(max(status.start + status.time_limit - now, 0.0))} to the time limit")

    return Text(" · ".join(parts), style="bold")


def _sizes(progress: Progress | None) -> Text:
    """Give each size's progress: consecutive settled sizes as one range, and each other size with its interval.

    Returns:
        Text: The sizes, waiting for the first refit if it hasn't ended.
    """
    if progress is None:
        return Text("Waiting for the first refit", style="dim")

    text = Text()
    settled: list[int] = []

    def flush() -> None:
        if settled:
            _ = text.append(f"{format_sizes(settled, unit=False)} ✓", style="green")
            _ = text.append("  ")
            settled.clear()

    for size in progress.sizes:
        if size.settled:
            settled.append(size.digits)
            continue

        flush()
        known = "?" if math.isinf(size.uncertainty) else f"±{size.uncertainty:.0%}"
        _ = text.append(f"{size.digits} {known}", style="red" if math.isinf(size.uncertainty) else "yellow")
        _ = text.append("  ")

    flush()
    text.rstrip()

    return text


def display(messages: multiprocessing.Queue[Message], header: Header, start: float, time_limit: float | None) -> None:
    """Draw the panel at the foot of standard error until told to stop, with the log lines sent printed above it.

    The panel goes as it ends, leaving the log, so that tune's report follows it. It ends too once the process that
    started it has, however that ended, so that the terminal isn't left with the panel on it and its cursor hidden.

    Args:
        messages: The events and log lines, in order.
        header: The session.
        start: When tuning started, by the wall clock.
        time_limit: Tuning's time limit, if any.
    """
    status = TuneStatus(header.cpus, start, time_limit)
    console = Console(stderr=True)
    parent = multiprocessing.parent_process()
    layout = Layout()

    with Live(render(status, header, time.time(), layout), console=console, auto_refresh=False, transient=True) as live:
        deadline = time.monotonic()

        while True:
            try:
                message = messages.get(timeout=max(deadline - time.monotonic(), 0.0))
            except queue.Empty:
                message = None

            if isinstance(message, Stop) or (parent is not None and not parent.is_alive()):
                return

            if isinstance(message, LogLine):
                live.console.print(Text.from_ansi(message.text.rstrip("\n")), soft_wrap=True)
            elif message is not None:
                status.apply(message)

            if time.monotonic() >= deadline:
                live.update(render(status, header, time.time(), layout), refresh=True)
                deadline = time.monotonic() + REFRESH_INTERVAL


def _run_display(
    messages: multiprocessing.Queue[Message],
    header: Header,
    start: float,
    time_limit: float | None,
    initializer: Callable[[], None],
) -> None:
    """Prepare the dashboard's process, and draw the panel (display)."""
    initializer()
    display(messages, header, start, time_limit)


class Dashboard:
    """The dashboard's process, and what sends tuning's events and log lines to it."""

    def __init__(self, header: Header, start: float, time_limit: float | None, initializer: Callable[[], None]) -> None:
        """Start the dashboard's process.

        Args:
            header: The session.
            start: When tuning started, by the wall clock.
            time_limit: Tuning's time limit, if any.
            initializer: What prepares the process, as its signals and priority, run in it first.
        """
        context = multiprocessing.get_context()
        self._messages: multiprocessing.Queue[Message] = context.Queue()
        self._process: multiprocessing.process.BaseProcess = context.Process(
            target=_run_display, args=(self._messages, header, start, time_limit, initializer), daemon=True
        )
        self._process.start()

    @property
    def alive(self) -> bool:
        """Whether the dashboard's process is running."""
        return self._process.is_alive()

    def send(self, message: Message) -> None:
        """Send an event or log line to the dashboard, unless its process has ended, as nothing would read it."""
        if self.alive:
            self._messages.put(message)

    def write(self, message: loguru.Message) -> None:
        """Send a log line to the dashboard, or where its process has ended, write it to standard error instead."""
        if self.alive:
            self.send(LogLine(str(message)))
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
def dashboard(
    header: Header,
    status: TuneStatus,
    initializer: Callable[[], None],
    level: LogLevel | None,
) -> Generator[Dashboard]:
    """Show the dashboard while the block runs, sending tuning's log lines to it, and restore the log once it ends.

    Args:
        header: The session.
        status: Tuning's status, whose start and time limit the dashboard's own is kept with.
        initializer: What prepares the dashboard's process.
        level: The level of log messages to show.

    Yields:
        Dashboard: The dashboard, to send tuning's events to.
    """
    board = Dashboard(header, status.start, status.time_limit, initializer)

    try:
        _ = logger.configure(
            handlers=[
                {"sink": board.write, "format": LOG_FORMAT, "level": level or DEFAULT_LOG_LEVEL, "colorize": True}
            ]
        )
        yield board
    finally:
        board.close()
        setup_logger(level)


def available() -> bool:
    """Whether the dashboard can be shown: standard error, which it is drawn on, is a terminal.

    Returns:
        bool: True if it can be.
    """
    return sys.stderr.isatty()
