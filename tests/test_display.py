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

from typing import TYPE_CHECKING, cast

from loguru import logger
from rich.console import Console

from factortool import display as display_module
from factortool.display import Display, JobRow, JobsLayout, LogLine, capturing_stderr, jobs_table, log_line

if TYPE_CHECKING:
    import loguru
    import pytest

    from rich.table import Table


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


def table_text(table: Table) -> list[str]:
    """Give a table's lines as drawn 80 columns wide, without their trailing spaces.

    Returns:
        list[str]: The lines.
    """
    console = Console(width=80, record=True, file=io.StringIO())
    console.print(table)

    return [x.rstrip() for x in console.export_text().splitlines()]


def test_the_jobs_table_shows_each_job_and_the_cpus_free() -> None:
    """Test that each job's CPUs, label and time are drawn, a CPU range too wide going before the label."""
    jobs = [
        JobRow([0, 1], "estimated", began=0.0, expected=120.0),
        JobRow([2, 4, 6], "spread", began=0.0),
        JobRow([3], "quiet", began=0.0, quiet=True),
        JobRow([], "nowhere", began=0.0, quiet=True),
    ]

    lines = table_text(jobs_table(jobs, [5, 7], "waiting for work", 8, 60.0, JobsLayout()))

    assert lines[0].split() == ["CPU", "Job", "Time"]
    assert lines[1].startswith("1\u20132")
    assert "estimated" in lines[1]
    assert "60s / ~2m" in lines[1]
    assert "CPUs 3, 5, 7: spread" in lines[2]
    assert "time unknown" in lines[2]
    assert "quiet" in lines[3]
    assert "unknown" not in lines[3]
    assert lines[4].startswith("\u2013    nowhere")
    assert "CPUs 6, 8: free, waiting for work" in lines[5]


def test_the_jobs_table_draws_the_jobs_in_the_order_of_their_cpus() -> None:
    """Test that the jobs are drawn by their first CPUs, whatever order they started in, those holding none last."""
    jobs = [
        JobRow([], "nowhere", began=0.0, quiet=True),
        JobRow([3], "fourth", began=0.0, quiet=True),
        JobRow([1, 2], "second", began=0.0, quiet=True),
        JobRow([0], "first", began=0.0, quiet=True),
    ]

    lines = table_text(jobs_table(jobs, [], None, 4, 60.0, JobsLayout()))

    assert [x.split()[1] for x in lines[1:]] == ["first", "second", "fourth", "nowhere"]


def test_the_jobs_table_keeps_its_rows_and_time_width() -> None:
    """Test that the table keeps as many rows, and as wide times, as it has had, so that it holds still."""
    layout = JobsLayout()
    _ = jobs_table([JobRow([0], "a", 0.0, 7200.0), JobRow([1], "b", 0.0)], [], None, 2, 3600.0, layout)
    rows, width = layout.job_rows, layout.time_width

    table = jobs_table([JobRow([0], "a", 0.0, 10.0)], [1], None, 2, 5.0, layout)

    assert table.row_count == rows == 2
    assert layout.time_width == width
    assert "free" in table_text(table)[2]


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
