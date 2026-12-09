# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the dashboards drawn in a process of their own."""

from __future__ import annotations

import io

from typing import TYPE_CHECKING, cast

from loguru import logger
from rich.console import Console

from factortool.display import Display, JobRow, JobsLayout, LogLine, jobs_table, log_line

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
    assert "CPUs 6, 8: free, waiting for work" in lines[4]


def test_the_jobs_table_keeps_its_rows_and_time_width() -> None:
    """Test that the table keeps as many rows, and as wide times, as it has had, so that it holds still."""
    layout = JobsLayout()
    _ = jobs_table([JobRow([0], "a", 0.0, 7200.0), JobRow([1], "b", 0.0)], [], None, 2, 3600.0, layout)
    rows, width = layout.job_rows, layout.time_width

    table = jobs_table([JobRow([0], "a", 0.0, 10.0)], [1], None, 2, 5.0, layout)

    assert table.row_count == rows == 2
    assert layout.time_width == width
    assert "free" in table_text(table)[2]
