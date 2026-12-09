# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for tune's dashboard."""

from __future__ import annotations

import contextlib
import io
import queue
import threading

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

from loguru import logger
from rich.console import Console

from factortool.tune import dashboard as tune_dashboard
from factortool.tune import main as tune_main
from factortool.tune.dashboard import Dashboard, Header, LogLine, Stop, dashboard, display, render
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


def text(status: TuneStatus, now: float, width: int = 120) -> str:
    """Draw the panel as plain text.

    Returns:
        str: The panel's text.
    """
    console = Console(record=True, width=width, color_system=None, file=io.StringIO())
    console.print(render(status, HEADER, now))

    return console.export_text()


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

    assert lines[0].startswith("tune 20\u201323 digits \u00b7 4 CPUs \u00b7 \u00b110% \u00b7 12m \u2500")
    assert any(x.startswith("1 ") and "SIQS at 92 digits" in x and "3m / ~4m" in x for x in lines)
    assert any(x.startswith("2\u20133") and "NFS at 99 digits on 2 threads" in x and "3m / ~60s" in x for x in lines)
    assert any(x.startswith("4 ") and "refitting the costs" in x and x.endswith("10s") for x in lines)
    assert "Sizes: 2 of 4 settled \u00b7 Runs: 0 made, 1 failed \u00b7 " in drawn
    assert "Time left: about 2h 28m (rough forecast) \u00b7 1h 48m to the time limit" in drawn
    assert "20\u201321 \u2713  22 \u00b120%  23 ?" in drawn


def test_the_panel_gives_the_free_cpus_and_why_they_wait_and_waits_for_the_first_refit() -> None:
    """Test that a panel before any refit says it waits for one, and gives the CPUs free and why."""
    status = TuneStatus(4, 1000.0)
    status.apply(RunStarted(0, "SIQS at 30 digits", 1, None, 1000.0))
    status.apply(Waiting("until the refit running ends"))
    drawn = text(status, 1001.0)

    assert any("SIQS at 30 digits" in x and "time unknown" in x for x in drawn.splitlines())
    assert "2\u20134  free, until the refit running ends" in drawn
    assert "Runs: 0 made" in drawn
    assert "Waiting for the first refit" in drawn


def test_the_dashboard_shows_the_log_lines_sent_and_ends_when_told(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the dashboard applies the events sent, prints the log lines above the panel, and ends on Stop."""
    messages: queue.Queue[Message] = queue.Queue()

    for message in (RunStarted(0, "TF at 20 digits", 1, 1.0, 1000.0), LogLine("\x1b[32mRunning TF\x1b[0m\n"), Stop()):
        messages.put(message)

    display(cast("multiprocessing.Queue[Message]", cast("object", messages)), HEADER, 1000.0, None)

    assert "Running TF" in capsys.readouterr().err


def test_the_dashboards_process_ends_when_closed_and_the_log_then_goes_to_standard_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the dashboard's process starts, takes events, and ends once closed, its log lines then written here."""
    board = Dashboard(HEADER, 1000.0, None, tune_main.start_display)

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

    board = Mock(spec=Dashboard)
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

    assert not tune_dashboard.available()


def test_tuning_carries_on_with_the_log_alone_if_the_dashboards_process_cant_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a dashboard whose process can't be started is warned of, and tuning logs its status instead."""

    def failing(*_args: object) -> contextlib.AbstractContextManager[Dashboard]:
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

    monkeypatch.setattr(tune_dashboard, "Dashboard", FakeDashboard, raising=True)

    with dashboard(HEADER, TuneStatus(4, 1000.0), tune_main.start_display, "WARNING") as board:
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
    board = Dashboard(HEADER, 1000.0, None, tune_main.start_display)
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

    monkeypatch.setattr("factortool.tune.dashboard.multiprocessing.parent_process", Ended, raising=True)
    messages: queue.Queue[Message] = queue.Queue()

    display(cast("multiprocessing.Queue[Message]", cast("object", messages)), HEADER, 1000.0, None)

    assert asked
