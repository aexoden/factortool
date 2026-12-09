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
import queue
import time

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from rich.console import Console, Group
from rich.live import Live
from rich.rule import Rule
from rich.segment import Segment
from rich.text import Text

from factortool.display import Display, JobRow, JobsLayout, LogLine, Stop, jobs_table, parent_ended, showing
from factortool.tune.report import format_sizes
from factortool.tune.status import TuneStatus
from factortool.util import format_count, format_duration

if TYPE_CHECKING:
    import multiprocessing

    from collections.abc import Callable, Generator

    from rich.console import ConsoleOptions, RenderableType, RenderResult
    from rich.table import Table

    from factortool.tune.status import Progress, StatusEvent
    from factortool.util import LogLevel

# The seconds between redraws of the panel, which also bound how late an event is shown.
REFRESH_INTERVAL = 1.0


@dataclass(frozen=True)
class Header:
    """What the panel's heading gives of the session: the range of sizes, the CPUs and the precision asked for."""

    min_digits: int
    max_digits: int
    cpus: int
    precision: float


type Message = StatusEvent | LogLine | Stop


@dataclass
class Layout(JobsLayout):
    """What the panel keeps between redraws so that it holds still: its times never narrow, nor it shortens.

    Besides the jobs' (JobsLayout), it is the most lines the progress and the sizes below them have taken together at
    the width they were last drawn at.
    """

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
    """Lay out each job's CPUs, what it is, its time against the time expected, and the CPUs free, if any (jobs_table).

    Returns:
        Table: The table.
    """
    rows = [JobRow(x.cpus, x.label, x.began, x.expected, quiet=x is status.refit) for x in status.held()]

    return jobs_table(rows, status.free(), status.waiting, status.cpus, now, layout)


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
    status = TuneStatus(header.cpus, start, time_limit)
    console = Console(stderr=True)
    layout = Layout()

    with Live(render(status, header, time.time(), layout), console=console, auto_refresh=False, transient=True) as live:
        deadline = time.monotonic()

        while True:
            try:
                message = messages.get(timeout=max(deadline - time.monotonic(), 0.0))
            except queue.Empty:
                message = None

            if isinstance(message, Stop) or parent_ended():
                return

            if isinstance(message, LogLine):
                live.console.print(Text.from_ansi(message.text.rstrip("\n")), soft_wrap=True)
            elif message is not None:
                status.apply(message)

            if time.monotonic() >= deadline:
                live.update(render(status, header, time.time(), layout), refresh=True)
                deadline = time.monotonic() + REFRESH_INTERVAL


@contextlib.contextmanager
def dashboard(
    header: Header,
    status: TuneStatus,
    initializer: Callable[[], None],
    level: LogLevel | None,
) -> Generator[Display[StatusEvent]]:
    """Show the dashboard while the block runs, sending tuning's log lines to it, and restore the log once it ends.

    Args:
        header: The session.
        status: Tuning's status, whose start and time limit the dashboard's own is kept with.
        initializer: What prepares the dashboard's process.
        level: The level of log messages to show.

    Yields:
        Display[StatusEvent]: The dashboard, to send tuning's events to.
    """
    board: Display[StatusEvent] = Display(
        partial(draw, header=header, start=status.start, time_limit=status.time_limit), initializer
    )

    with showing(board, level):
        yield board
