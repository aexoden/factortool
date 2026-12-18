# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the dashboards drawn in a process of their own."""

from __future__ import annotations

import io
import os
import queue
import sys
import threading
import time
import warnings

from functools import partial
from typing import TYPE_CHECKING, cast, override

import pytest

from loguru import logger
from rich.console import Console
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

from factortool import display as display_module
from factortool.display import (
    BAR_WIDTH,
    BEGIN_UPDATE,
    CLEAR,
    END_UPDATE,
    ENTER_SCREEN,
    ERASE_DOWN,
    ERASE_LINE,
    HIDE_CURSOR,
    HOME,
    MIN_NUMBER_WIDTH,
    NO_WRAP,
    REPAINT_INTERVAL,
    RESTORE_SCREEN,
    SHOW_CURSOR,
    Display,
    Foot,
    JobLabel,
    JobRow,
    JobsTable,
    LogLine,
    Screen,
    Stop,
    capturing_stderr,
    enable_escapes,
    encode,
    job_columns,
    log_line,
    middle_ellipsis,
    stderr_console,
)

from .helpers import fake_time

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import loguru


def test_log_lines_keep_their_levels() -> None:
    """Test that each log line sent to a dashboard keeps the number of its level, so that it can pick out warnings."""
    sent: list[LogLine] = []

    def sink(message: loguru.Message) -> None:
        sent.append(log_line(message))

    handler = logger.add(sink, format="{message}", level="DEBUG")

    try:
        logger.info("informed")
        logger.warning("warned")
    finally:
        logger.remove(handler)

    assert [(x.text.strip(), x.level) for x in sent] == [("informed", 20), ("warned", 30)]


def test_a_log_line_is_sent_with_its_level_while_the_dashboard_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the log written while the dashboard's process runs goes to it as lines with their levels."""
    sent: list[object] = []

    def alive(_self: object) -> bool:
        return True

    monkeypatch.setattr(Display, "alive", property(alive))

    def send(_self: object, message: object) -> None:
        sent.append(message)

    monkeypatch.setattr(Display, "send", send)
    display = cast("Display[object]", object.__new__(Display))
    handler = logger.add(display.write, format="{message}", level="DEBUG")

    try:
        logger.warning("warned")
    finally:
        logger.remove(handler)

    assert sent == [LogLine("warned\n", 30)]


def table_text(
    jobs: Sequence[JobRow],
    free: Sequence[int],
    waiting: str | None,
    cpus: int,
    now: float,
    table: JobsTable | None = None,
) -> list[str]:
    """Give a table of jobs' lines as drawn 80 columns wide, without their trailing spaces.

    Returns:
        list[str]: The lines.
    """
    console = Console(width=80, file=io.StringIO())
    lines = (table or JobsTable()).lines(console, console.options, jobs, free, waiting, cpus, now)

    assert all(sum(x.cell_length for x in line) == 80 for line in lines)

    return ["".join(x.text for x in line).rstrip() for line in lines]


def test_the_jobs_table_shows_each_job_and_the_cpus_free() -> None:
    """Test that each CPU has a row: its job's label and time on its first, continued on the rest, or that it is free.

    Why the CPUs free wait is given with the first of them, and a job holding no CPU follows the CPUs.
    """
    jobs = [
        JobRow([0, 1], "estimated", began=0.0, expected=120.0),
        JobRow([2, 4, 6], "spread", began=0.0),
        JobRow([3], "quiet", began=0.0, quiet=True),
        JobRow([], "nowhere", began=0.0, quiet=True),
    ]

    lines = table_text(jobs, [5, 7], "waiting for work", 8, 60.0)

    assert lines[0].split() == ["CPU", "Job", "Time"]
    assert [x[:5] for x in lines[1:10]] == [*(f"{x}    " for x in range(1, 9)), "\u2013    "]
    assert [x[5:].split("  ")[0] for x in lines[1:10]] == [
        "estimated",
        "\u21b3 estimated",
        "spread",
        "quiet",
        "\u21b3 spread",
        "free, waiting for work",
        "\u21b3 spread",
        "free",
        "nowhere",
    ]
    assert "1m 00s / ~2m 00s" in lines[1]
    assert lines[2].endswith("\u21b3 estimated")
    assert "time unknown" in lines[3]
    assert "unknown" not in lines[4]


def test_the_jobs_table_draws_the_jobs_in_the_order_of_their_cpus() -> None:
    """Test that the jobs are drawn by their CPUs, whatever order they started in, those holding none last."""
    jobs = [
        JobRow([], "nowhere", began=0.0, quiet=True),
        JobRow([3], "fourth", began=0.0, quiet=True),
        JobRow([1, 2], "second", began=0.0, quiet=True),
        JobRow([0], "first", began=0.0, quiet=True),
    ]

    lines = table_text(jobs, [], None, 4, 60.0)

    assert [x[5:].split("  ")[0] for x in lines[1:]] == ["first", "second", "\u21b3 second", "fourth", "nowhere"]


def test_a_cpu_freed_keeps_its_jobs_row() -> None:
    """Test that a CPU whose job ends is drawn as free where its job was, the rows after it keeping theirs."""
    jobs = [JobRow([x], name, began=0.0, quiet=True) for x, name in enumerate(["first", "second", "third"])]
    table = JobsTable()

    before = table_text(jobs, [], None, 3, 60.0, table)
    after = table_text([jobs[0], jobs[2]], [1], None, 3, 60.0, table)

    assert [x.split()[1] for x in before[1:]] == ["first", "second", "third"]
    assert [x.split()[1] for x in after[1:]] == ["first", "free", "third"]


@pytest.mark.parametrize(
    ("width", "expected"),
    [(10, "1234567890"), (20, "1234567890"), (5, "12\u202690"), (6, "123\u202690"), (1, "\u2026")],
    ids=["fits", "room-to-spare", "odd", "even", "ellipsis-alone"],
)
def test_text_too_wide_is_cut_in_its_middle(width: int, expected: str) -> None:
    """Test that text wider than its room keeps its ends, the first the longer, around an ellipsis."""
    assert middle_ellipsis("1234567890", width) == expected


def test_a_jobs_number_is_cut_to_fit_its_column_and_its_labels_line_up() -> None:
    """Test that a job's number takes what its column leaves, cut in its middle, the labels lining up.

    A job's CPUs after its first continue its label, cut to fit the same.
    """
    number = "1234567890" * 10
    label = JobLabel(Text("ECM t35  C100  "), number)
    jobs = [JobRow([0], label, began=0.0, quiet=True), JobRow([1, 3], label, began=0.0, quiet=True)]

    lines = table_text(jobs, [], None, 32, 60.0)

    assert "ECM t35  C100  1234567890" in lines[1]
    assert "\u2026" in lines[1]
    assert lines[1].endswith("1m 00s")
    assert lines[1].index("ECM") == lines[2].index("ECM")
    assert lines[3].startswith("4    \u21b3 ECM t35  C100  1234567890")
    assert lines[3].endswith("1234567890")
    assert "\u2026" in lines[3]

    measured = Console(width=200).measure(label)

    assert measured.minimum == len("ECM t35  C100  ") + MIN_NUMBER_WIDTH
    assert measured.maximum == len("ECM t35  C100  ") + len(number)


@pytest.mark.parametrize("width", [30, 20, 9, 5], ids=["head-whole", "head-cut", "number-alone", "number-cut"])
def test_a_label_too_wide_cuts_its_head_before_its_numbers_ends(width: int) -> None:
    """Test that a label keeps its number's first and last digits, cutting its head first, then the number's middle."""
    number = "1234567890" * 10
    console = Console(width=width, record=True, file=io.StringIO())
    console.print(JobLabel(Text("ECM t35 (2/4)  C100  "), number))
    drawn = console.export_text().rstrip("\n")

    assert len(drawn) == width
    assert drawn.endswith(middle_ellipsis(number, min(max(width - 21, MIN_NUMBER_WIDTH), width)))
    assert drawn.endswith("90")
    assert drawn[0] == ("E" if width > MIN_NUMBER_WIDTH else "1")


def test_the_jobs_table_keeps_its_rows_and_time_width() -> None:
    """Test that the table keeps as many rows, and as wide times, as it has had, so that it holds still."""
    table = JobsTable()
    _ = table_text([JobRow([0], "a", 0.0, 7200.0), JobRow([1], "b", 0.0)], [], None, 2, 3600.0, table)
    rows, width = table.job_rows, table.time_width

    lines = table_text([JobRow([0], "a", 0.0, 10.0)], [1], None, 2, 5.0, table)

    assert len(lines) - 1 == rows == 2
    assert table.time_width == width
    assert "free" in lines[2]


def test_a_job_just_started_has_an_empty_bar_however_it_is_drawn() -> None:
    """Test that a job with nothing of its time yet taken, or that seems to start later, has an empty bar.

    Without colors, the bar is blank, and with them, all of it is drawn as what is left to do.
    """
    jobs = [JobRow([0], "starting", 60.0, 120.0), JobRow([1], "ahead", 61.0, 120.0)]
    # Not a legacy Windows console, on which Rich draws its bars with hyphens.
    console = Console(width=80, file=io.StringIO(), color_system="truecolor", legacy_windows=False)
    back = console.get_style("bar.back")

    lines = table_text(jobs, [], None, 2, 60.0)
    colored = JobsTable().lines(console, console.options, jobs, [], None, 2, 60.0)[1:]

    assert lines[1].endswith("0s / ~2m 00s")
    assert lines[2].endswith("-1s / ~2m 00s")

    for line in colored:
        bar = Segment.divide(line, [80 - BAR_WIDTH, 80])
        assert [(x.text, x.style) for x in Segment.simplify(list(bar)[1])] == [("\u2501" * BAR_WIDTH, back)]


def hang(_messages: object) -> None:
    """Draw nothing, for longer than any test waits, as a dashboard whose drawing hangs."""
    time.sleep(60)


def test_a_dashboard_that_wont_end_is_killed_and_the_terminal_restored(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that a dashboard that doesn't end when told is killed, though it ignores SIGTERM, and the terminal reset."""
    monkeypatch.setattr(display_module, "STOP_TIMEOUT", 0.5)
    display: Display[object] = Display(hang, reset="<reset>")
    started = time.monotonic()

    display.close()

    assert not display.alive
    assert time.monotonic() - started < 30
    assert capsys.readouterr().err == "<reset>"


def die(_messages: object) -> None:
    """End at once with a failure, as a dashboard killed or failing by itself."""
    os._exit(3)


def test_the_terminal_is_restored_after_a_dashboard_that_failed_by_itself(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the terminal is reset where the dashboard's process ended by itself with a failure."""
    display: Display[object] = Display(die, reset="<reset>")

    display.close()

    assert capsys.readouterr().err == "<reset>"


def scheduling_policy() -> int | None:
    """Give this process's scheduling policy on Linux, or None elsewhere.

    Returns:
        int | None: The policy.
    """
    policy: int | None = None

    if sys.platform == "linux":
        policy = os.sched_getscheduler(0)

    return policy


def report_priority(path: Path, _messages: object) -> None:
    """Write the niceness of the dashboard's process, and on Linux its scheduling policy, to a file, and end."""
    # Only a test skipped on Windows calls this, so there its body is hidden from mypy, which lacks niceness there.
    if sys.platform != "win32":
        _ = path.write_text(f"{os.getpriority(os.PRIO_PROCESS, 0)} {scheduling_policy()}", encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no niceness")
def test_a_dashboard_is_drawn_at_the_commands_own_priority(tmp_path: Path) -> None:
    """Test that the dashboard's process keeps the command's priority, as a lower one would freeze it while busy."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        path = tmp_path / "priority"
        display: Display[object] = Display(partial(report_priority, path))
        display.close()

        assert path.read_text(encoding="utf-8") == f"{os.getpriority(os.PRIO_PROCESS, 0)} {scheduling_policy()}"


def test_what_would_be_written_to_standard_error_is_logged() -> None:
    """Test that stray writes to standard error, a thread's uncaught exception and a warning are logged instead."""
    logged: list[tuple[str, str]] = []
    excepthook = threading.excepthook
    handler = logger.add(lambda m: logged.append((m.record["level"].name, m.record["message"])), level="DEBUG")

    def fail() -> None:
        message = "thread failed"
        raise RuntimeError(message)

    try:
        with capturing_stderr():
            _ = sys.stderr.write("stray line\n\npartial")
            thread = threading.Thread(target=fail, name="failing")
            thread.start()
            thread.join()
            warnings.warn("careful", UserWarning, stacklevel=1)
    finally:
        logger.remove(handler)

    assert ("WARNING", "stray line") in logged
    assert ("WARNING", "partial") in logged
    assert ("ERROR", "Uncaught exception in failing") in logged
    assert any(level == "WARNING" and "UserWarning: careful" in text for level, text in logged)
    assert threading.excepthook is excepthook


@pytest.mark.parametrize(
    ("cpus", "width", "room", "expected"),
    [
        (32, 200, 33, 1),
        (32, 200, 32, 2),
        (32, 176, 20, 1),
        (32, 177, 20, 2),
        (1, 400, 1, 1),
    ],
    ids=["fits", "too-many-cpus", "too-narrow", "wide-enough", "one-cpu"],
)
def test_the_jobs_go_in_two_columns_only_where_one_has_too_little_room(
    cpus: int, width: int, room: int, expected: int
) -> None:
    """Test that a table of jobs keeps to one column while a heading and a row for each CPU fit in its room.

    It goes in two only where each leaves its labels MIN_LABEL_WIDTH, and a single CPU never does.
    """
    assert job_columns(cpus, width, room) == expected


def test_a_table_of_jobs_in_two_columns_places_each_cpus_row_in_its_half() -> None:
    """Test that in two columns each CPU's row goes in its half, a job holding none on the right, each line whole.

    A job whose CPUs span both halves is named on its first CPU's row and continued on the others', and why the CPUs
    free wait is given once, with the first of them. An odd width leaves the right column the narrower.
    """
    jobs = [
        JobRow([2, 3, 4, 5], "spanning", 0.0, quiet=True),
        JobRow([], "nowhere", 0.0, quiet=True),
        JobRow([6], "right", 0.0, quiet=True),
    ]
    console = Console(width=201, file=io.StringIO())
    lines = JobsTable().lines(console, console.options, jobs, [0, 1, 7], "waiting for work", 8, 50.0, columns=2)
    text = ["".join(x.text for x in line) for line in lines]
    left, right = [x[:99] for x in text], [x[103:] for x in text]

    assert all(sum(x.cell_length for x in line) == 201 for line in lines)
    assert all(not x[99:103].strip() for x in text)
    assert left[0].split() == right[0].split() == ["CPU", "Job", "Time"]
    assert [x.split()[:3] for x in left[1:5]] == [
        ["1", "free,", "waiting"],
        ["2", "free"],
        ["3", "spanning", "50s"],
        ["4", "\u21b3", "spanning"],
    ]
    assert [x.split()[:3] for x in right[1:6]] == [
        ["5", "\u21b3", "spanning"],
        ["6", "\u21b3", "spanning"],
        ["7", "right", "50s"],
        ["8", "free"],
        ["\u2013", "nowhere", "50s"],
    ]


def test_a_job_past_its_time_has_its_time_and_bar_in_red() -> None:
    """Test that a job that has run past the time expected is drawn with its time and its full bar in red."""
    # Not a legacy Windows console, on which Rich draws its bars with hyphens.
    console = Console(width=80, file=io.StringIO(), color_system="truecolor", legacy_windows=False)
    jobs = [JobRow([0], "late", 0.0, 10.0), JobRow([1], "early", 0.0, 120.0)]
    late, early = JobsTable().lines(console, console.options, jobs, [], None, 2, 60.0)[1:]
    red = console.get_style("red").color

    def red_parts(line: list[Segment]) -> list[str]:
        return [x.text.strip() for x in line if x.text.strip() and x.style is not None and x.style.color == red]

    assert red_parts(late) == ["1m 00s / ~10s", "\u2501" * BAR_WIDTH]
    assert not red_parts(early)


def own_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Have the dashboards keep time by a clock of the test's own, starting at zero, which sleeping moves on.

    Returns:
        list[float]: The clock, as its one item, to move on as time passes.
    """
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(display_module, "time", fake_time(monotonic=lambda: clock[0], sleep=sleep))

    return clock


def screen_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[io.StringIO, Screen, Callable[[list[str], int, float], str]]:
    """Make a screen writing to a file, and what draws a frame on it at a time by a clock of the test's own.

    Returns:
        tuple[io.StringIO, Screen, Callable[[list[str], int, float], str]]: The file, the screen, and what draws a
            frame, giving what it wrote.
    """
    clock = own_clock(monkeypatch)
    file = io.StringIO()
    screen = Screen(file)

    def written(lines: list[str], width: int, at: float) -> str:
        clock[0] = at
        start = len(file.getvalue())
        screen.draw(lines, width)
        return file.getvalue()[start:]

    return file, screen, written


def frame(*lines: str) -> str:
    """Give what a screen writes to draw the lines given, each on its row from the top, and then park the cursor.

    Returns:
        str: The frame as written.
    """
    rows = "".join(f"\x1b[{row};1H{ERASE_LINE}{line}" for row, line in enumerate(lines, 1) if line)
    return BEGIN_UPDATE + rows + HOME + END_UPDATE


def test_a_screen_writes_its_first_frame_whole_and_then_only_the_lines_that_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a frame like the last writes nothing, one unlike it only its lines that differ, and a resize all.

    The cursor is left at the top left after each frame written.
    """
    file, screen, written = screen_frames(monkeypatch)

    with screen.entered():
        assert file.getvalue() == ENTER_SCREEN + HIDE_CURSOR + NO_WRAP + CLEAR

        first = written(["one", "two", "six"], 3, 0.0)
        same = written(["one", "two", "six"], 3, 1.0)
        changed = written(["one", "TWO", "six"], 3, 2.0)
        wider = written(["one!", "two!", "six!"], 4, 3.0)
        taller = written(["one!", "two!", "six!", "ten!"], 4, 4.0)

    assert file.getvalue().endswith(RESTORE_SCREEN)
    assert first == frame("one", "two", "six")
    assert not same
    assert changed == frame("", "TWO", "")
    assert wider == frame("one!", "two!", "six!")
    assert taller == frame("one!", "two!", "six!", "ten!")


def test_a_screen_is_written_whole_once_a_while_has_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a frame is written whole once REPAINT_INTERVAL has passed since the last, however little changed.

    Whatever disturbed the terminal, as keys echoed or a stray write, is thus drawn over.
    """
    _, _, written = screen_frames(monkeypatch)
    lines = ["one", "two", "six"]

    _ = written(lines, 3, 0.0)
    before = written(["one", "TWO", "six"], 3, REPAINT_INTERVAL - 0.1)
    unchanged = written(["one", "TWO", "six"], 3, REPAINT_INTERVAL - 0.05)
    repainted = written(["one", "TWO", "six"], 3, REPAINT_INTERVAL)
    after = written(["one", "TWO", "six"], 3, REPAINT_INTERVAL + 1.0)

    assert before == frame("", "TWO", "")
    assert not unchanged
    assert repainted == frame("one", "TWO", "six")
    assert not after
    assert written(lines, 3, 2 * REPAINT_INTERVAL) == frame("one", "two", "six")


def test_a_foot_writes_only_the_lines_that_changed_and_lines_printed_above_it_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a foot's frame writes only its lines that changed, moving up from its last line, and parks there.

    A frame with lines printed above it, of another height, or after REPAINT_INTERVAL, is written whole, and the foot
    is taken away as it ends, the lines printed above it kept.
    """
    clock = own_clock(monkeypatch)
    file = io.StringIO()

    def written(lines: list[str], at: float, above: Sequence[str] = ()) -> str:
        clock[0] = at
        start = len(file.getvalue())
        foot.draw(lines, 9, above)
        return file.getvalue()[start:]

    with Foot(file).entered() as foot:
        assert file.getvalue() == HIDE_CURSOR

        first = written(["one", "two", "six"], 0.0)
        same = written(["one", "two", "six"], 1.0)
        changed = written(["one", "TWO", "six"], 2.0)
        printed = written(["one", "TWO", "six"], 3.0, ["log 1", "log 2"])
        shorter = written(["one", "TWO"], 4.0)
        repainted = written(["one", "TWO"], 4.0 + REPAINT_INTERVAL)
        cleared = written([], 10.0, ["log 3"])
        start = len(file.getvalue())

    up = f"{BEGIN_UPDATE}\r\x1b[2A"

    assert first == f"{BEGIN_UPDATE}\r{ERASE_DOWN}one\ntwo\nsix\r{END_UPDATE}"
    assert not same
    assert changed == f"{up}\x1b[1B\r{ERASE_LINE}TWO\x1b[1B\r{END_UPDATE}"
    assert printed == f"{up}{ERASE_DOWN}log 1\nlog 2\none\nTWO\nsix\r{END_UPDATE}"
    assert shorter == f"{up}{ERASE_DOWN}one\nTWO\r{END_UPDATE}"
    assert repainted == f"{BEGIN_UPDATE}\r\x1b[1A{ERASE_DOWN}one\nTWO\r{END_UPDATE}"
    assert cleared == f"{BEGIN_UPDATE}\r\x1b[1A{ERASE_DOWN}log 3\n\r{END_UPDATE}"
    assert file.getvalue()[start:] == f"\r{ERASE_DOWN}{SHOW_CURSOR}"


def test_a_screen_is_restored_however_drawing_ends() -> None:
    """Test that the terminal is restored where drawing on its screen raised.

    Raises:
        RuntimeError: As drawing does, which the test expects.
    """
    file = io.StringIO()
    message = "drawing failed"

    with pytest.raises(RuntimeError, match=message), Screen(file).entered():
        raise RuntimeError(message)

    assert file.getvalue().endswith(RESTORE_SCREEN)


def test_a_line_is_encoded_in_the_consoles_colors() -> None:
    """Test that a line's styles are written as ANSI escapes in the console's colors, and none where it has none."""
    line = [Segment("plain "), Segment("red", Style(color="red", bold=True))]
    colored = Console(file=io.StringIO(), color_system="standard", force_terminal=True)
    colorless = Console(file=io.StringIO(), color_system=None)

    assert encode(colored, line) == "plain \x1b[1;31mred\x1b[0m"
    assert encode(colorless, line) == "plain red"


class ScriptedInbox:
    """A dashboard's messages, each arriving at a time on a clock of the test's own, which waiting for them moves on.

    Once the script runs out, the dashboard is told to stop. A wait may be made to end late, as in a starved process.
    """

    def __init__(
        self, clock: list[float], script: list[tuple[float, object]], late: dict[float, float] | None = None
    ) -> None:
        """Deliver each message of the script at its time, ending waits that end at the given times late by as much."""
        self.clock: list[float] = clock
        self.script: list[tuple[float, object]] = [*script, (max((x[0] for x in script), default=0.0) + 10, Stop())]
        self.late: dict[float, float] = late or {}

    def get(self, block: bool = True, timeout: float | None = None) -> object:  # ruff: ignore[boolean-positional-parameter-default] (As a queue's)
        """Wait for the next message until the timeout, moving the clock on to it, or to the timeout.

        Returns:
            object: The message.

        Raises:
            queue.Empty: If none arrives in time.
        """
        assert block
        assert timeout is not None
        at, message = self.script[0]
        end = self.clock[0] + timeout

        if at <= end:
            self.clock[0] = max(self.clock[0], at)
            del self.script[0]
            return message

        self.clock[0] = end + self.late.pop(round(end, 6), 0.0)
        raise queue.Empty

    def get_nowait(self) -> object:
        """Take the next message, if it has arrived.

        Returns:
            object: The message.

        Raises:
            queue.Empty: If it hasn't.
        """
        if self.script[0][0] > self.clock[0]:
            raise queue.Empty

        return self.script.pop(0)[1]


class RecordingView:
    """A view recording, by the clock, each message it takes, each tick and each draw (View)."""

    def __init__(self, clock: list[float]) -> None:
        """Record by a clock."""
        self.clock: list[float] = clock
        self.seen: list[tuple[str, float]] = []
        self.late: list[float] = []

    def take(self, message: object) -> None:
        """Record a message taken."""
        self.seen.append((f"take {message}", round(self.clock[0], 6)))

    def tick(self, late: float) -> None:
        """Record a tick, and how late it came."""
        self.seen.append(("tick", round(self.clock[0], 6)))
        self.late.append(round(late, 6))

    def draw(self) -> None:
        """Record a draw."""
        self.seen.append(("draw", round(self.clock[0], 6)))

    def draws(self) -> list[float]:
        """Give the times drawn at.

        Returns:
            list[float]: The times.
        """
        return [at for what, at in self.seen if what == "draw"]


def watched(
    monkeypatch: pytest.MonkeyPatch, script: list[tuple[float, object]], late: dict[float, float] | None = None
) -> RecordingView:
    """Watch messages arriving as scripted, by a clock of the test's own starting at zero, until the script runs out.

    Returns:
        RecordingView: What the view saw.
    """
    clock = own_clock(monkeypatch)
    view = RecordingView(clock)
    display_module.watch(ScriptedInbox(clock, script, late), view)

    return view


def test_a_quiet_dashboard_is_drawn_once_a_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that with no messages, the dashboard ticks and draws once a second, and nothing between."""
    view = watched(monkeypatch, [(3.5, "line")])

    assert [x for x in view.seen if x[1] < 3.5] == [(x, float(t)) for t in range(4) for x in ("tick", "draw")]


def test_a_burst_of_messages_is_drawn_once_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the messages waiting are all taken in before the dashboard is drawn, once, as they come."""
    view = watched(monkeypatch, [(0.5, x) for x in range(10)])

    assert view.seen[:3] == [("tick", 0.0), ("draw", 0.0), ("take 0", 0.5)]
    assert view.seen[11:13] == [("take 9", 0.5), ("draw", 0.5)]
    assert view.draws()[:3] == [0.0, 0.5, 1.0]


def test_messages_soon_after_a_draw_are_drawn_together_once_the_interval_has_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the dashboard draws at most every FRAME_INTERVAL, the changes between taken in and drawn together."""
    view = watched(monkeypatch, [(1.05, "a"), (1.1, "b"), (1.15, "c"), (1.5, "d")])
    then = 1.0 + display_module.FRAME_INTERVAL

    assert view.draws()[:5] == [0.0, 1.0, then, 1.5, 2.0]
    assert view.seen[4:8] == [("take a", 1.05), ("take b", then), ("take c", then), ("draw", then)]


def test_the_messages_before_a_stop_are_taken_and_then_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a message to stop ends the dashboard once the messages before it are taken, drawing no more."""
    clock = own_clock(monkeypatch)
    view = RecordingView(clock)
    inbox = ScriptedInbox(clock, [(0.5, "a"), (0.5, Stop()), (0.5, "b")])

    display_module.watch(inbox, view)

    assert view.seen == [("tick", 0.0), ("draw", 0.0), ("take a", 0.5)]


def test_ticks_missed_while_starved_are_not_made_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a tick that comes late is made once, and the next follows it a tick later, not at once."""
    view = watched(monkeypatch, [(6.5, "line")], late={1.0: 3.0})
    ticks = [at for what, at in view.seen if what == "tick"]

    assert ticks[:4] == [0.0, 4.0, 5.0, 6.0]
    assert view.late[:4] == [0.0, 3.0, 0.0, 0.0]


class SlowView(RecordingView):
    """A view whose ticks and draws take the times given, by the clock it records by."""

    def __init__(self, clock: list[float], ticking: float, drawing: float) -> None:
        """Record by a clock, each tick and draw moving it on by as much as it takes."""
        super().__init__(clock)
        self.ticking: float = ticking
        self.drawing: float = drawing

    @override
    def tick(self, late: float) -> None:
        super().tick(late)
        self.clock[0] += self.ticking

    @override
    def draw(self) -> None:
        super().draw()
        self.clock[0] += self.drawing


def test_frames_are_spaced_from_the_end_of_the_last_however_long_one_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a frame starts no sooner than FRAME_INTERVAL after the last frame or tick ended, as messages flow.

    The frame a tick draws follows it at once.
    """
    clock = own_clock(monkeypatch)
    view = SlowView(clock, ticking=0.1, drawing=0.15)
    display_module.watch(ScriptedInbox(clock, [(x / 100, x) for x in range(300)]), view)
    ended, last = 0.0, ""

    for what, at in view.seen:
        if what == "draw" and last != "tick":
            assert at >= ended + display_module.FRAME_INTERVAL - 1e-9

        if what in {"tick", "draw"}:
            ended, last = at + (view.ticking if what == "tick" else view.drawing), what

    assert len(view.draws()) > 5


class FloodInbox:
    """Messages that never stop coming, each moving a clock of the test's own on by a millisecond."""

    def __init__(self, clock: list[float]) -> None:
        """Deliver messages by a clock."""
        self.clock: list[float] = clock

    def get(self, block: bool = True, timeout: float | None = None) -> object:  # ruff: ignore[boolean-positional-parameter-default, unused-method-parameter] (As a queue's)
        """Take the next message, which is always there.

        Returns:
            object: The message.
        """
        return self.get_nowait()

    def get_nowait(self) -> object:
        """Take the next message, which is always there.

        Returns:
            object: The message.
        """
        self.clock[0] += 0.001
        return "line"


def test_a_flood_of_messages_holds_off_neither_ticks_nor_frames_nor_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that messages coming faster than they are taken in leave the ticks and frames on time, and it still ends."""
    clock = own_clock(monkeypatch)
    monkeypatch.setattr(display_module, "parent_ended", lambda: clock[0] >= 3.5)
    view = RecordingView(clock)

    display_module.watch(FloodInbox(clock), view)
    ticks = [at for what, at in view.seen if what == "tick"]

    assert [round(x) for x in ticks] == [0, 1, 2, 3]
    assert all(abs(x - round(x)) <= display_module.FRAME_INTERVAL + 0.01 for x in ticks)
    assert len(view.draws()) >= 3.5 / (display_module.FRAME_INTERVAL + 0.01)
    assert clock[0] < 3.5 + display_module.FRAME_INTERVAL + 0.01


@pytest.mark.parametrize("detected", [True, False])
@pytest.mark.parametrize("escapes", [True, False, OSError()])
def test_the_dashboards_console_takes_escapes_where_standard_error_does_and_rich_judges_else(
    monkeypatch: pytest.MonkeyPatch, escapes: bool | OSError, detected: bool
) -> None:
    """Test that the dashboards' console draws with escapes where standard error takes them, and as Rich judges else.

    Rich judges by standard output, which is taken here to be a legacy Windows console or not, as it may be redirected.
    """

    def enable(_file: object) -> bool:
        if isinstance(escapes, OSError):
            raise escapes

        return escapes

    monkeypatch.setattr(display_module, "enable_escapes", enable)
    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: detected)

    console = stderr_console()

    assert console.file is sys.stderr
    assert console.legacy_windows is (detected and escapes is not True)


def test_escapes_are_taken_by_a_file_only_where_it_is_no_windows_console(tmp_path: Path) -> None:
    """Test that a file that writes to no console is told to take escapes only where escapes need no console's mode."""
    with (tmp_path / "file").open("w") as file:
        assert enable_escapes(file) is (sys.platform != "win32")

    assert enable_escapes(io.StringIO()) is (sys.platform != "win32")
