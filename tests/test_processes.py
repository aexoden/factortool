# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for preparing the helper processes."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from factortool import processes

if TYPE_CHECKING:
    from pathlib import Path


def test_a_helper_process_leaves_terminal_signals_to_its_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a helper process ignores an interrupt typed at the terminal, which its command handles."""
    ignored: list[int] = []

    def ignore(signum: int, handler: object) -> None:
        assert handler is signal.SIG_IGN
        ignored.append(signum)

    monkeypatch.setattr("factortool.processes.signal.signal", ignore, raising=True)
    processes.leave_signals_to_parent()

    assert {signal.SIGINT, signal.SIGTERM} <= set(ignored)


def test_a_priority_that_cant_be_lowered_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a process whose priority can't be lowered carries on as it is."""
    lower = Mock(side_effect=PermissionError("not permitted"))
    monkeypatch.setattr("factortool.processes._lower_process_priority", lower, raising=True)
    processes.lower_priority()

    lower.assert_called_once()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no niceness")
def test_a_process_is_made_as_nice_as_it_can_be(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that lowering a process's priority on POSIX systems sets the lowest niceness, whatever it started with."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        setpriority = Mock()
        # Mocked too, as giving the test's own process the idle policy would starve it for the tests it has left.
        setscheduler = Mock()
        monkeypatch.setattr("factortool.processes.os.setpriority", setpriority, raising=True)
        monkeypatch.setattr("factortool.processes.os.sched_setscheduler", setscheduler, raising=sys.platform == "linux")
        processes.lower_priority()

        setpriority.assert_called_once_with(os.PRIO_PROCESS, 0, processes.LOWEST_NICENESS)

        if sys.platform == "linux":
            setscheduler.assert_called_once_with(0, os.SCHED_IDLE, os.sched_param(0))
        else:
            setscheduler.assert_not_called()


def test_a_helper_process_log_is_logged_by_its_command(tmp_path: Path) -> None:
    """Test that a helper process's log is logged by its command, once, rather than written by the helper itself."""
    script = tmp_path / "logged.py"
    _ = script.write_text(
        "import sys, threading\n"
        "from loguru import logger\n"
        "from factortool.processes import helper_pool\n"
        "if __name__ == '__main__':\n"
        "    seen = threading.Event()\n"
        "    logger.remove()\n"
        "    logger.add(sys.stderr, format='command: {level} {message}')\n"
        "    logger.add(lambda _: seen.set(), filter=lambda r: r['message'] == 'from the helper')\n"
        "    with helper_pool() as pool:\n"
        "        pool.submit(exec, 'from loguru import logger; logger.warning(\"from the helper\")').result()\n"
        "    seen.wait(30)\n"
    )

    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True, timeout=60)

    assert result.stderr.count("from the helper") == 1
    assert "command: WARNING from the helper" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="The test kills its stand-in for the command with SIGKILL")
def test_a_helper_process_ends_when_its_command_is_killed(tmp_path: Path) -> None:
    """Test that a helper process ends once the command it works for is killed, leaving nothing running."""
    script = tmp_path / "killed.py"
    _ = script.write_text(
        "import concurrent.futures, os, signal\n"
        "from factortool.processes import start_worker\n"
        "if __name__ == '__main__':\n"
        "    pool = concurrent.futures.ProcessPoolExecutor(1, initializer=start_worker)\n"
        "    print(pool.submit(os.getpid).result(), flush=True)\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False, timeout=60)
    worker = int(result.stdout.split()[0])
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline and alive(worker):
        time.sleep(0.05)

    assert not alive(worker)


def alive(pid: int) -> bool:
    """Whether a process is still running.

    Returns:
        bool: True if it is.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False

    return True
