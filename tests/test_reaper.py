# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the script that runs a tool whose helpers leave its process tree."""

from __future__ import annotations

import os
import subprocess
import sys

from typing import TYPE_CHECKING

import pytest

from factortool import reaper

from .helpers import heartbeat_stopped, make_heartbeat

if TYPE_CHECKING:
    from pathlib import Path

# The reaper can't be imported on Windows, so conftest.py leaves this module out there, and mypy checks no more of it.
assert sys.platform != "win32"


def write_stat(proc: Path, pid: int, command: str, parent: int) -> None:
    """Write a process's stat file, as Linux gives it, into a stand-in for /proc."""
    (proc / str(pid)).mkdir()
    _ = (proc / str(pid) / "stat").write_text(f"{pid} ({command}) S {parent} {pid} {pid} 0 -1\n", encoding="ascii")


def test_the_children_are_read_from_each_processs_parent(tmp_path: Path) -> None:
    """Test that only this process's children are found, whatever their command names hold."""
    me = os.getpid()
    write_stat(tmp_path, 101, "las", me)
    write_stat(tmp_path, 102, "odd) S 1 (name", me)
    write_stat(tmp_path, 103, "init", 1)
    write_stat(tmp_path, 104, f"x) S {me} (", 1)
    (tmp_path / "self").mkdir()

    assert sorted(reaper.children(tmp_path)) == [101, 102]


@pytest.mark.parametrize(
    ("status", "expected"),
    # SIGTERM and SIGKILL, whose numbers POSIX fixes.
    [(0, 0), (5 << 8, 5), (15, 143), (9, 137)],
    ids=["success", "status", "sigterm", "sigkill"],
)
def test_the_tools_wait_status_becomes_an_exit_status(status: int, expected: int) -> None:
    """Test that the tool's exit status is passed on, and a signal that killed it as a shell reports it."""
    assert reaper.exit_status(status) == expected


@pytest.mark.skipif(sys.platform != "linux", reason="Only Linux has child subreapers")
def test_a_failure_once_the_tool_has_started_kills_it(tmp_path: Path) -> None:
    """Test that a failure after the tool has started isn't reported as one to start it, and leaves nothing running."""
    heartbeat = tmp_path / "heartbeat"
    # Fails once the tool, a heartbeat, is running.
    script = (
        "import os, sys, time\nfrom factortool import reaper\n"
        "def fail():\n"
        f"    while not os.path.exists({str(heartbeat)!r}):\n"
        "        time.sleep(0.05)\n"
        "    raise PermissionError('refused')\n"
        "reaper.next_exited = fail\nsys.argv = ['reaper.py', *sys.argv[1:]]\nreaper.main()\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script, *make_heartbeat(heartbeat)], capture_output=True, text=True, check=False
    )

    assert result.returncode not in {0, reaper.CANNOT_START}
    assert "refused" in result.stderr
    assert heartbeat_stopped(heartbeat)


@pytest.mark.skipif(sys.platform != "linux", reason="Only Linux has child subreapers")
def test_a_tool_the_script_cannot_start_fails_with_the_shells_status(tmp_path: Path) -> None:
    """Test that the script reports a tool it can't start as a shell would, saying why."""
    result = subprocess.run(
        [sys.executable, "-I", reaper.__file__, str(tmp_path / "missing")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == reaper.CANNOT_START
    assert "missing" in result.stderr
