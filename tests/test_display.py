# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the dashboards drawn in a process of their own."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import warnings

from functools import partial
from typing import TYPE_CHECKING, cast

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
    ERASE_LINE,
    HIDE_CURSOR,
    HOME,
    MIN_NUMBER_WIDTH,
    NO_WRAP,
    REPAINT_INTERVAL,
    RESTORE_SCREEN,
    Display,
    JobLabel,
    JobRow,
    JobsTable,
    LogLine,
    Screen,
    capturing_stderr,
    enable_escapes,
    encode,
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
    """Test that each job's CPUs, label and time are drawn, the CPUs' column fitting a job's but not the free."""
    jobs = [
        JobRow([0, 1], "estimated", began=0.0, expected=120.0),
        JobRow([2, 4, 6], "spread", began=0.0),
        JobRow([3], "quiet", began=0.0, quiet=True),
        JobRow([], "nowhere", began=0.0, quiet=True),
    ]

    lines = table_text(jobs, [5, 7], "waiting for work", 8, 60.0)

    assert lines[0].split() == ["CPU", "Job", "Time"]
    assert lines[1].startswith("1\u20132")
    assert "estimated" in lines[1]
    assert "60s / ~2m" in lines[1]
    assert lines[2].startswith("3, 5, 7  spread")
    assert "time unknown" in lines[2]
    assert "quiet" in lines[3]
    assert "unknown" not in lines[3]
    assert lines[4].startswith("\u2013        nowhere")
    assert lines[5].startswith("6, 8     free, waiting for work")


def test_the_jobs_table_draws_the_jobs_in_the_order_of_their_cpus() -> None:
    """Test that the jobs are drawn by their first CPUs, whatever order they started in, those holding none last."""
    jobs = [
        JobRow([], "nowhere", began=0.0, quiet=True),
        JobRow([3], "fourth", began=0.0, quiet=True),
        JobRow([1, 2], "second", began=0.0, quiet=True),
        JobRow([0], "first", began=0.0, quiet=True),
    ]

    lines = table_text(jobs, [], None, 4, 60.0)

    assert [x.split()[1] for x in lines[1:]] == ["first", "second", "fourth", "nowhere"]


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

    A job's CPUs too many for the column go before its head.
    """
    number = "1234567890" * 10
    label = JobLabel(Text("ECM t35  C100  "), number)
    jobs = [
        JobRow([0], label, began=0.0, quiet=True),
        JobRow([1, 3, 5], label, began=0.0, quiet=True),
        JobRow([7, 9, 11, 13, 15, 17], label, began=0.0, quiet=True),
    ]

    lines = table_text(jobs, [], None, 32, 60.0)

    assert "ECM t35  C100  1234567890" in lines[1]
    assert "\u2026" in lines[1]
    assert lines[1].endswith("60s")
    assert lines[1].index("ECM") == lines[2].index("ECM")
    assert lines[2].startswith("2, 4, 6")
    assert "CPUs 8, 10, 12, 14, 16, 18: ECM t" in lines[3]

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

    assert lines[1].endswith("0s / ~2m")
    assert lines[2].endswith("-1s / ~2m")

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


def report_priority(path: Path, _messages: object) -> None:
    """Write the niceness of the dashboard's process, and on Linux its scheduling policy, to a file, and end."""
    policy = os.sched_getscheduler(0) if sys.platform == "linux" else None
    _ = path.write_text(f"{os.getpriority(os.PRIO_PROCESS, 0)} {policy}", encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no niceness")
def test_a_dashboard_is_drawn_at_the_commands_own_priority(tmp_path: Path) -> None:
    """Test that the dashboard's process keeps the command's priority, as a lower one would freeze it while busy."""
    path = tmp_path / "priority"
    display: Display[object] = Display(partial(report_priority, path))
    display.close()
    policy = os.sched_getscheduler(0) if sys.platform == "linux" else None

    assert path.read_text(encoding="utf-8") == f"{os.getpriority(os.PRIO_PROCESS, 0)} {policy}"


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


def test_a_job_past_its_time_has_its_time_and_bar_in_red() -> None:
    """Test that a job that has run past the time expected is drawn with its time and its full bar in red."""
    # Not a legacy Windows console, on which Rich draws its bars with hyphens.
    console = Console(width=80, file=io.StringIO(), color_system="truecolor", legacy_windows=False)
    jobs = [JobRow([0], "late", 0.0, 10.0), JobRow([1], "early", 0.0, 120.0)]
    late, early = JobsTable().lines(console, console.options, jobs, [], None, 2, 60.0)[1:]
    red = console.get_style("red").color

    def red_parts(line: list[Segment]) -> list[str]:
        return [x.text.strip() for x in line if x.text.strip() and x.style is not None and x.style.color == red]

    assert red_parts(late) == ["60s / ~10s", "\u2501" * BAR_WIDTH]
    assert not red_parts(early)


def screen_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[io.StringIO, Screen, Callable[[list[str], int, float], str]]:
    """Make a screen writing to a file, and what draws a frame on it at a time by a clock of the test's own.

    Returns:
        tuple[io.StringIO, Screen, Callable[[list[str], int, float], str]]: The file, the screen, and what draws a
            frame, giving what it wrote.
    """
    clock = [0.0]
    monkeypatch.setattr(display_module, "time", fake_time(monotonic=lambda: clock[0]))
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
