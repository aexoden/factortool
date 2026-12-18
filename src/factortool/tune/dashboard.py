# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""tune's dashboard: a panel at the foot of the terminal showing what each CPU is doing and how far tuning has come.

It is drawn in a process of its own (display.Display), from the events tuning gives (status.StatusEvent) and its log
lines, sent to it in order: drawing in tuning's own process would hold the interpreter's lock, delaying the threads
timing the runs, as a refit would (main.Tuner).
"""

from __future__ import annotations

import contextlib
import math
import time

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from rich.rule import Rule
from rich.segment import Segment
from rich.text import Text

from factortool.display import (
    Display,
    Foot,
    JobRow,
    JobsTable,
    Lateness,
    Lines,
    LogLine,
    Memo,
    Stop,
    encode,
    heading,
    job_columns,
    render_lines,
    showing,
    stderr_console,
    watch,
)
from factortool.tune.report import format_sizes
from factortool.tune.status import TuneStatus
from factortool.util import format_count, format_duration

if TYPE_CHECKING:
    import multiprocessing

    from collections.abc import Generator

    from rich.console import Console, ConsoleOptions

    from factortool.tune.status import Progress, StatusEvent
    from factortool.util import LogLevel


@dataclass(frozen=True)
class Header:
    """What the panel's heading gives of the session: the range of sizes, the CPUs and the precision asked for."""

    min_digits: int
    max_digits: int
    cpus: int
    precision: float


type Message = StatusEvent | LogLine | Stop

# The lines the progress and sizes are taken to need, and the fewest the panel leaves the log above it, in working out
# whether its jobs fit in one column (job_columns), so that this depends on the terminal's size alone.
FOOT_LINES = 2
LOG_LINES = 10


@dataclass
class Layout:
    """What the panel keeps between redraws: what it holds still, and its parts as last rendered.

    It holds still as its times never narrow, nor it shortens: besides its jobs' table, it keeps the most lines the
    progress and the sizes below them have taken together at the width they were last drawn at. A part is rendered
    again only once what it shows, or the width, changes.
    """

    jobs: JobsTable = field(default_factory=JobsTable)
    foot_lines: int = 0
    foot_width: int = 0
    heading: Memo[Lines] = field(default_factory=Memo[Lines])
    progress: Memo[Lines] = field(default_factory=Memo[Lines])
    sizes: Memo[Lines] = field(default_factory=Memo[Lines])


def render(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (The console, the status and what is kept)
    console: Console,
    options: ConsoleOptions,
    status: TuneStatus,
    header: Header,
    now: float,
    layout: Layout | None = None,
    late: str | None = None,
) -> Lines:
    """Draw the panel: a heading, each CPU's job and its time against the time expected, the progress and the sizes.

    The jobs go in two columns where a row for each CPU would leave the log above the panel fewer than LOG_LINES of the
    terminal's (job_columns).

    Args:
        console: The console drawn on.
        options: Its options, giving the width the panel spans and the most lines it takes, its height.
        status: The status.
        header: The session.
        now: The time, by the wall clock.
        layout: What the panel has kept from its earlier redraws, which this one adds to, if any.
        late: How late the panel was last drawn, to say in its heading, if it is to be said (Lateness).

    Returns:
        Lines: The panel's lines, each as wide as the console, cut short where they are more than its lines.
    """
    layout = layout or Layout()
    width = options.max_width
    sizes = format_sizes(range(header.min_digits, header.max_digits + 1))
    title = (
        f"tune {sizes} · {format_count(header.cpus, 'CPU')} · ±{header.precision:.0%} · "
        f"{format_duration(now - status.start, whole=True)}"
    )
    marked = heading(title, (late,))
    top = layout.heading.get((marked, width), lambda: render_lines(console, options, Rule(marked, align="left"), width))
    rows = [JobRow(x.cpus, x.label, x.began, x.expected, quiet=x is status.refit) for x in status.held()]
    columns = job_columns(status.cpus, width, options.max_height - 1 - FOOT_LINES - LOG_LINES)
    jobs = layout.jobs.lines(console, options, rows, status.free(), status.waiting, status.cpus, now, columns=columns)
    text = _progress(status, now)
    foot = [
        *layout.progress.get((text, width), lambda: render_lines(console, options, text, width)),
        *layout.sizes.get(
            (status.progress, width), lambda: render_lines(console, options, _sizes(status.progress), width)
        ),
    ]

    # The foot never takes fewer lines than it has at this width, blank lines ending it where it takes fewer.
    if width != layout.foot_width:
        layout.foot_lines, layout.foot_width = 0, width

    layout.foot_lines = max(layout.foot_lines, len(foot))
    blank = [Segment(" " * width)]

    return [*top, *jobs, *foot, *([blank] * (layout.foot_lines - len(foot)))][: options.max_height]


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
        parts.append(
            f"{format_duration(max(status.start + status.time_limit - now, 0.0), whole=True)} to the time limit"
        )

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


class _Panel:
    """The panel as drawn at the foot of the terminal, with the log lines sent printed above it (View).

    It is drawn afresh from tuning's status each time, only the lines that changed written (display.Foot).
    """

    def __init__(self, status: TuneStatus, header: Header, console: Console, foot: Foot) -> None:
        """Draw a status on a console's foot, under a heading of the session."""
        self._status: TuneStatus = status
        self._header: Header = header
        self._console: Console = console
        self._foot: Foot = foot
        self._layout: Layout = Layout()
        self._log: list[str] = []
        self._lateness: Lateness = Lateness()

    def take(self, message: Message) -> None:
        """Apply an event to the status, or keep a log line to print above the panel as it is next drawn."""
        if isinstance(message, LogLine):
            self._log.append(encode(self._console, Text.from_ansi(message.text.rstrip("\n")).render(self._console)))
        elif not isinstance(message, Stop):
            self._status.apply(message)

    def tick(self, late: float) -> None:
        """Note how late the tick came, as the clocks and bars are drawn afresh as the panel is."""
        self._lateness.note(late, time.monotonic())

    def draw(self) -> None:
        """Draw the panel, printing the log lines kept since it was last drawn, if any, above it."""
        options = self._console.options
        late = self._lateness.marker(time.monotonic())
        lines = render(self._console, options, self._status, self._header, time.time(), self._layout, late)
        self._foot.draw([encode(self._console, x) for x in lines], options.max_width, self._log)
        self._log = []

    def clear(self) -> None:
        """Take the panel away, printing the log lines kept since it was last drawn, if any, in its place."""
        self._foot.draw([], self._console.width, self._log)
        self._log = []


def draw(messages: multiprocessing.Queue[Message], header: Header, start: float, time_limit: float | None) -> None:
    """Draw the panel at the foot of standard error until told to stop, with the log lines sent printed above it.

    The panel goes as it ends, leaving the log, so that tune's report follows it. It ends too once the process that
    started it has, however that ended, so that the terminal isn't left with the panel on it and its cursor hidden.

    Args:
        messages: The events and log lines, in order.
        header: The session.
        start: When tuning started, by the wall clock.
        time_limit: Tuning's time limit, if any.
    """
    console = stderr_console()

    with Foot(console.file).entered() as foot:
        panel = _Panel(TuneStatus(header.cpus, start, time_limit), header, console, foot)

        try:
            watch(messages, panel)
        finally:
            # The lines taken with the message to stop are printed still.
            panel.clear()


@contextlib.contextmanager
def dashboard(
    header: Header,
    status: TuneStatus,
    level: LogLevel | None,
) -> Generator[Display[StatusEvent]]:
    """Show the dashboard while the block runs, sending tuning's log lines to it, and restore the log once it ends.

    Args:
        header: The session.
        status: Tuning's status, whose start and time limit the dashboard's own is kept with.
        level: The level of log messages to show.

    Yields:
        Display[StatusEvent]: The dashboard, to send tuning's events to.
    """
    board: Display[StatusEvent] = Display(
        partial(draw, header=header, start=status.start, time_limit=status.time_limit)
    )

    with showing(board, level):
        yield board
