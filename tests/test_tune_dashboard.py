# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for tune's dashboard."""

from __future__ import annotations

import contextlib
import io
import queue
import threading

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

from loguru import logger
from rich.console import Console

from factortool import display
from factortool.display import Display, Foot, LogLine, Stop
from factortool.tune import dashboard as tune_dashboard
from factortool.tune.dashboard import Header, Layout, dashboard, draw, render
from factortool.tune.main import Arguments, Tuner, show_dashboard
from factortool.tune.status import (
    Forecast,
    Progress,
    RefitEnded,
    RefitStarted,
    RunEnded,
    RunStarted,
    SizeProgress,
    TuneStatus,
    Waiting,
)

from .helpers import make_config

if TYPE_CHECKING:
    import multiprocessing

    from collections.abc import Callable, Generator

    import loguru
    import pytest

    from factortool.tune.dashboard import Message
    from factortool.tune.status import StatusEvent

HEADER = Header(20, 23, 4, 0.1)


def tune_display() -> Display[StatusEvent]:
    """Start the process drawing tune's dashboard, from a session started at 1000 with no time limit.

    Returns:
        Display[StatusEvent]: The dashboard.
    """
    return Display(partial(draw, header=HEADER, start=1000.0, time_limit=None))


def text(status: TuneStatus, now: float, width: int = 120, layout: Layout | None = None, height: int = 40) -> str:
    """Draw the panel as plain text, with what it kept from earlier redraws, if given.

    The console is never a legacy Windows one, which Rich makes a column narrower than asked, so that the panel is drawn
    alike everywhere.

    Returns:
        str: The panel's text.
    """
    console = Console(width=width, height=height, color_system=None, file=io.StringIO(), legacy_windows=False)
    lines = render(console, console.options, status, HEADER, now, layout)

    assert all(sum(x.cell_length for x in line) == width for line in lines)

    return "".join("".join(x.text for x in line).rstrip() + "\n" for line in lines)


def busy_status() -> TuneStatus:
    """Build the status of a tuning session with runs being made, a refit running and some sizes settled.

    Returns:
        TuneStatus: The status.
    """
    status = TuneStatus(4, 1000.0, time_limit=7200.0)
    status.apply(RefitStarted(1000.0))
    known = {20: 0.05, 21: 0.05, 22: 0.2, 23: float("inf")}
    sizes = tuple(SizeProgress(d, settled=d < 22, uncertainty=x) for d, x in known.items())
    status.apply(RefitEnded(Progress(sizes, Forecast(40, 9600.0, capped=False, probes=0, projected=0, cpu_time=1.0))))
    status.apply(RunStarted(0, "SIQS at 92 digits", 1, 245.0, 1500.0))
    status.apply(RunStarted(1, "NFS at 99 digits on 2 threads", 2, 60.0, 1500.0))
    status.apply(RunStarted(2, "TF at 20 digits", 1, 0.01, 1690.0))
    status.apply(RunEnded(2, "failed"))
    status.apply(RefitStarted(1690.0))

    return status


def test_the_panel_gives_each_cpus_job_and_time_and_how_far_tuning_has_come() -> None:
    """Test that the panel gives the session, each job's CPUs, time against the time expected, and the progress."""
    drawn = text(busy_status(), 1700.0)
    lines = [x.rstrip() for x in drawn.splitlines()]

    assert lines[0].startswith("tune 20\u201323 digits \u00b7 4 CPUs \u00b7 \u00b110% \u00b7 11m 40s \u2500")
    assert any(x.startswith("1 ") and "SIQS at 92 digits" in x and "3m 20s / ~4m 05s" in x for x in lines)
    assert any(x.startswith("2 ") and "NFS at 99 digits on 2 threads" in x and "3m 20s / ~1m 00s" in x for x in lines)
    assert any(x.startswith("3    \u21b3 NFS at 99 digits on 2 threads") and "1m 00s" not in x for x in lines)
    assert any(x.startswith("4 ") and "refitting the costs" in x and x.endswith("10s") for x in lines)
    assert "Sizes: 2 of 4 settled \u00b7 Runs: 0 made, 1 failed \u00b7 " in drawn
    assert "Time left: about 2h 28m (rough forecast) \u00b7 1h 48m to the time limit" in drawn
    assert "20\u201321 \u2713  22 \u00b120%  23 ?" in drawn


def test_the_panels_heading_says_it_was_drawn_late() -> None:
    """Test that a panel drawn late after its process was starved says so in its heading."""
    console = Console(width=120, height=40, color_system=None, file=io.StringIO(), legacy_windows=False)
    lines = render(console, console.options, busy_status(), HEADER, 1700.0, late="drawn 4s late")

    assert "".join(x.text for x in lines[0]).startswith(
        "tune 20\u201323 digits \u00b7 4 CPUs \u00b7 \u00b110% \u00b7 11m 40s \u00b7 drawn 4s late \u2500"
    )


def test_a_panel_told_a_tick_came_late_draws_the_mark() -> None:
    """Test that the panel, told a tick came late, says so in its heading as it is next drawn."""
    file = io.StringIO()
    console = Console(width=120, height=40, color_system=None, file=file, legacy_windows=False)

    with Foot(file).entered() as foot:
        panel = tune_dashboard._Panel(busy_status(), HEADER, console, foot)
        panel.tick(4.0)
        panel.draw()

    assert "drawn 4s late" in file.getvalue()


def test_the_panel_gives_the_free_cpus_and_why_they_wait_and_waits_for_the_first_refit() -> None:
    """Test that a panel before any refit says it waits for one, and gives the CPUs free and why."""
    status = TuneStatus(4, 1000.0)
    status.apply(RunStarted(0, "SIQS at 30 digits", 1, None, 1000.0))
    status.apply(Waiting("until the refit running ends"))
    drawn = text(status, 1001.0)

    assert any("SIQS at 30 digits" in x and "time unknown" in x for x in drawn.splitlines())
    assert "2    free, until the refit running ends\n3    free\n4    free" in drawn
    assert "Runs: 0 made" in drawn
    assert "Waiting for the first refit" in drawn


def test_the_panel_keeps_its_height_and_its_jobs_column_where_it_is_as_jobs_start_and_end() -> None:
    """Test that the jobs keep the most rows they have had, their labels starting in one column, whatever the CPUs."""
    layout = Layout()
    busy = text(busy_status(), 1700.0, layout=layout)
    quiet = TuneStatus(4, 1000.0)
    quiet.apply(RefitEnded(busy_status().progress or Progress(())))
    quiet.apply(RunStarted(0, "SIQS at 30 digits", 1, None, 1000.0))
    calm = text(quiet, 1001.0, layout=layout)

    assert len(busy.splitlines()) == len(calm.splitlines())
    assert next(x for x in busy.splitlines() if "SIQS at 92 digits" in x).index("SIQS") == 5
    assert next(x for x in calm.splitlines() if "SIQS at 30 digits" in x).index("SIQS") == 5


def test_the_panels_times_stay_put_whatever_the_jobs_labels() -> None:
    """Test that the jobs' times end at the same column, however long the labels beside them."""
    long = TuneStatus(4, 1000.0)
    long.apply(RunStarted(0, "ECM B1=11000000 (t45) at 88 digits, 512 curves", 1, 60.0, 1000.0))
    short = TuneStatus(4, 1000.0)
    short.apply(RunStarted(0, "TF at 20 digits", 1, 60.0, 1000.0))
    layout = Layout()
    ends = [
        next(x for x in text(status, 1010.0, layout=layout).splitlines() if "/ ~1m 00s" in x).index("/ ~1m 00s")
        for status in (long, short)
    ]

    assert ends[0] == ends[1]


def test_a_job_on_cpus_apart_is_continued_on_each_cpus_row() -> None:
    """Test that a job given CPUs scattered among busy ones is named on its first's row and continued on the rest."""
    status = TuneStatus(16, 1000.0)

    for key in range(0, 16, 2):
        status.apply(RunStarted(key, f"TF at {20 + key} digits", 1, 60.0, 1000.0))
        status.apply(RunStarted(key + 1, "SIQS at 30 digits", 1, 60.0, 1000.0))

    for key in range(0, 16, 2):
        status.apply(RunEnded(key, "made"))

    status.apply(RunStarted(16, "NFS at 99 digits on 8 threads", 8, 60.0, 1000.0))
    lines = text(status, 1010.0).splitlines()[2:18]

    assert [x.split()[0] for x in lines] == [str(x) for x in range(1, 17)]
    assert [x[5:].split("  ")[0] for x in lines[:4]] == [
        "NFS at 99 digits on 8 threads",
        "SIQS at 30 digits",
        "\u21b3 NFS at 99 digits on 8 threads",
        "SIQS at 30 digits",
    ]
    assert sum("\u21b3 NFS" in x for x in lines) == 7


def test_the_panels_times_never_narrow() -> None:
    """Test that the jobs' time column keeps the widest it has been, so that the column beside it holds still."""
    layout = Layout()
    _ = text(busy_status(), 1700.0, layout=layout)
    widest = layout.jobs.time_width
    short = TuneStatus(4, 1000.0)
    short.apply(RunStarted(0, "TF at 20 digits", 1, None, 1000.0))
    _ = text(short, 1001.0, layout=layout)

    assert widest == len("3m 20s / ~4m 05s")
    assert layout.jobs.time_width == widest


def test_the_panels_jobs_go_in_two_columns_only_where_one_would_leave_the_log_too_little() -> None:
    """Test that the jobs keep to one column while a row for each CPU leaves the log above LOG_LINES, else go in two."""
    status = TuneStatus(32, 1000.0)

    for key in range(32):
        status.apply(RunStarted(key, f"TF at {20 + key} digits", 1, 60.0, 1000.0))

    tall = text(status, 1010.0, width=200, height=60).splitlines()
    short = text(status, 1010.0, width=200, height=40).splitlines()

    assert tall[1].count("CPU") == 1
    assert len(tall) == 1 + 33 + 2
    assert short[1].count("CPU") == 2
    assert len(short) == 1 + 17 + 2


def test_the_panels_foot_never_takes_fewer_lines_than_it_has() -> None:
    """Test that once the sizes have wrapped onto several lines, the panel keeps their height as they shorten."""
    layout = Layout()
    status = TuneStatus(4, 1000.0)
    sizes = tuple(SizeProgress(d, settled=False, uncertainty=0.5) for d in range(20, 60))
    status.apply(RefitEnded(Progress(sizes)))
    wrapped = text(status, 1001.0, width=60, layout=layout)
    status.apply(RefitEnded(Progress(tuple(SizeProgress(d, settled=True, uncertainty=0.0) for d in range(20, 60)))))
    settled = text(status, 1001.0, width=60, layout=layout)

    assert layout.foot_lines > 2
    assert len(settled.splitlines()) == len(wrapped.splitlines())
    assert "20\u201359 \u2713" in settled


def test_the_dashboard_shows_the_log_lines_sent_and_ends_when_told(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the dashboard applies the events sent, prints the log lines above the panel, and ends on Stop."""
    messages: queue.Queue[Message] = queue.Queue()

    for message in (RunStarted(0, "TF at 20 digits", 1, 1.0, 1000.0), LogLine("\x1b[32mRunning TF\x1b[0m\n"), Stop()):
        messages.put(message)

    draw(cast("multiprocessing.Queue[Message]", cast("object", messages)), HEADER, 1000.0, None)

    assert "Running TF" in capsys.readouterr().err


def test_the_dashboards_process_ends_when_closed_and_the_log_then_goes_to_standard_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the dashboard's process starts, takes events, and ends once closed, its log lines then written here."""
    board: Display[StatusEvent] = tune_display()

    try:
        board.send(RunStarted(0, "TF at 20 digits", 1, 1.0, 1000.0))
        started = board.alive
    finally:
        board.close()

    assert started
    assert not board.alive

    board.write(cast("loguru.Message", cast("object", "a log line\n")))

    assert capsys.readouterr().err == "a log line\n"


def arguments(*, dashboard: bool) -> Arguments:
    """Build tune's arguments, asking for the dashboard or not.

    Returns:
        Arguments: The arguments.
    """
    return Arguments(
        config_path=Path("config.json"),
        log_level=None,
        max_threads=None,
        min_digits=20,
        max_digits=23,
        methods=("tf",),
        time_limit=None,
        precision=10.0,
        dashboard=dashboard,
    )


class FakeTuner:
    """Stands in for a tuner: its status, whether a dashboard shows it, and what listens to its events."""

    def __init__(self, args: Arguments) -> None:
        """Keep a status for the session, shown by no dashboard, with nothing listening."""
        self.status: TuneStatus = TuneStatus(4, 1000.0, args.time_limit)
        self.status_shown: Callable[[], bool] = lambda: False
        self.listeners: list[Callable[[StatusEvent], object]] = []

    def listen(self, listener: Callable[[StatusEvent], object]) -> None:
        """Have a listener given the events."""
        self.listeners.append(listener)


def test_the_dashboard_is_shown_only_if_asked_for_and_standard_error_is_a_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the dashboard is shown in place of the status lines only where asked for and it can be shown."""
    config = make_config(work_path=tmp_path)
    shown: list[Header] = []

    board = Mock(spec=Display)
    board.alive = True

    @contextlib.contextmanager
    def fake(header: Header, *_args: object) -> Generator[Mock]:
        shown.append(header)
        yield board

    warning = Mock()
    monkeypatch.setattr("factortool.tune.main.dashboard", fake, raising=True)
    monkeypatch.setattr("factortool.tune.main.logger.warning", warning, raising=True)
    monkeypatch.setattr("factortool.tune.main.dashboard_available", lambda: False, raising=True)

    for asked in (False, True):
        tuner = FakeTuner(arguments(dashboard=asked))

        with show_dashboard(arguments(dashboard=asked), config, cast("Tuner", cast("object", tuner))):
            assert not tuner.status_shown()
            assert not tuner.listeners

    warning.assert_called_once()
    monkeypatch.setattr("factortool.tune.main.dashboard_available", lambda: True, raising=True)
    tuner = FakeTuner(arguments(dashboard=True))

    with show_dashboard(arguments(dashboard=True), config, cast("Tuner", cast("object", tuner))):
        assert tuner.status_shown()

        # Once the dashboard's process ends, tuning logs its status again.
        board.alive = False

        assert not tuner.status_shown()

    assert shown == [Header(20, 23, config.max_threads, 0.1)]
    assert len(tuner.listeners) == 1


def test_the_dashboard_is_available_only_where_standard_error_is_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the dashboard is drawn only on a terminal."""
    monkeypatch.setattr("sys.stderr", io.StringIO(), raising=True)

    assert not display.available()


def test_tuning_carries_on_with_the_log_alone_if_the_dashboards_process_cant_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a dashboard whose process can't be started is warned of, and tuning logs its status instead."""

    def failing(*_args: object) -> contextlib.AbstractContextManager[Display[StatusEvent]]:
        msg = "no processes left"
        raise OSError(msg)

    warning = Mock()
    monkeypatch.setattr("factortool.tune.main.dashboard", failing, raising=True)
    monkeypatch.setattr("factortool.tune.main.dashboard_available", lambda: True, raising=True)
    monkeypatch.setattr("factortool.tune.main.logger.warning", warning, raising=True)
    tuner = FakeTuner(arguments(dashboard=True))

    with show_dashboard(
        arguments(dashboard=True), make_config(work_path=tmp_path), cast("Tuner", cast("object", tuner))
    ):
        assert not tuner.status_shown()

    warning.assert_called_once()
    assert not tuner.listeners


def test_the_dashboard_takes_the_log_while_open_and_gives_it_back_once_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that the log goes to the dashboard, colored and at the level asked for, until it closes, and then back."""
    written: list[str] = []

    class FakeDashboard:
        def __init__(self, *_args: object) -> None:
            self.closed: bool = False
            self.written: list[str] = written

        def write(self, message: loguru.Message) -> None:
            self.written.append(str(message))

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(tune_dashboard, "Display", FakeDashboard, raising=True)

    with dashboard(HEADER, TuneStatus(4, 1000.0), "WARNING") as board:
        logger.info("not shown")
        logger.warning("shown")

    logger.warning("back")

    assert cast("FakeDashboard", cast("object", board)).closed
    assert len(written) == 1
    assert "shown" in written[0]
    assert "\x1b[" in written[0]
    assert "back" in capsys.readouterr().err


def test_a_dead_dashboard_takes_no_events_and_closes_at_once() -> None:
    """Test that once the dashboard's process has died, events are dropped rather than queued, and closing doesn't wait.

    Its queue would otherwise fill, and closing would wait for ever to flush it.
    """
    board: Display[StatusEvent] = tune_display()
    board._process.kill()
    board._process.join()

    for key in range(2000):
        board.send(RunStarted(key, "TF at 20 digits", 1, 1.0, 1000.0))

    closing = threading.Thread(target=board.close)
    closing.start()
    closing.join(10)

    assert not closing.is_alive()


def test_the_dashboard_ends_once_the_process_that_started_it_has(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the dashboard ends by itself, clearing the panel, once tuning has ended without telling it to."""
    asked: list[bool] = []

    class Ended:
        def __init__(self) -> None:
            self.asked: list[bool] = asked

        def is_alive(self) -> bool:
            self.asked.append(False)
            return False

    monkeypatch.setattr("factortool.display.multiprocessing.parent_process", Ended, raising=True)
    messages: queue.Queue[Message] = queue.Queue()

    draw(cast("multiprocessing.Queue[Message]", cast("object", messages)), HEADER, 1000.0, None)

    assert asked
