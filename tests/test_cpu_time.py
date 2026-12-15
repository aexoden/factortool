# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for reading the CPU time a running tool's process tree has used."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from pathlib import Path

import pytest

from factortool import cpu_time
from factortool.cpu_time import parse_ps_time, tree_cpu_time

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="Windows reads a tool's job instead")

# Code that keeps a CPU busy for the given seconds of its own CPU time.
BURN_CPU = "import time\nstart = time.process_time()\nwhile time.process_time() - start < {seconds}:\n    pass\n"

# Code that uses some seconds of CPU time in a helper process, waits for it, creates a file to say so, and then sleeps
# until killed.
BURN_IN_HELPER = (
    "import subprocess, sys, time\n"
    "subprocess.run([sys.executable, '-c', {burn!r}], check=True)\n"
    "open({ready!r}, 'w').close()\n"
    "time.sleep(60)\n"
)


@posix_only
def test_a_trees_cpu_time_counts_a_helper_that_has_ended(tmp_path: Path) -> None:
    """Test that a tool's tree counts the CPU time of a helper process it waited for, after the helper has exited."""
    ready = tmp_path / "ready"
    script = BURN_IN_HELPER.format(burn=BURN_CPU.format(seconds=1.0), ready=str(ready))

    with subprocess.Popen([sys.executable, "-c", script]) as process:
        try:
            deadline = time.monotonic() + 30

            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.05)

            used = tree_cpu_time(process.pid)
        finally:
            process.kill()

    # The bounds would catch times read in the wrong units, as Mach absolute time units differ from nanoseconds.
    assert used is not None
    assert 0.9 <= used < 3.0


@posix_only
def test_a_trees_cpu_time_counts_a_running_helper() -> None:
    """Test that a tool's tree counts the CPU time a helper process it is still waiting for has used so far."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        spin = "while True:\\n    pass\\n"
        script = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', '{spin}'])\n"

        with subprocess.Popen([sys.executable, "-c", script], process_group=0) as process:
            try:
                deadline = time.monotonic() + 30
                used = 0.0

                while (used := tree_cpu_time(process.pid) or 0.0) < 0.5 and time.monotonic() < deadline:
                    time.sleep(0.05)
            finally:
                # The helper is killed with the tool, in its process group.
                os.killpg(process.pid, signal.SIGKILL)

        assert used >= 0.5


@posix_only
def test_the_cpu_time_of_a_process_that_has_gone_is_unknown() -> None:
    """Test that a process that has exited and been waited for has no tree to read."""
    process = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, check=True)

    assert tree_cpu_time(int(process.stdout)) is None


@pytest.mark.skipif(sys.platform == "win32", reason="The clock ticks are POSIX's")
def test_a_trees_cpu_time_is_read_from_the_stat_files_of_its_processes(tmp_path: Path) -> None:
    """Test that the tree's processes are found by their parents, each counting the children it waited for."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        ticks = os.sysconf("SC_CLK_TCK")
        processes = {
            # pid: (parent, user, system, children's user, children's system)
            10: (1, 1, 2, 3, 4),
            11: (10, 10, 0, 0, 0),
            12: (11, 20, 0, 0, 0),
            13: (1, 1000, 0, 0, 0),
        }

        for pid, (parent, *times) in processes.items():
            (tmp_path / str(pid)).mkdir()
            fields = ["S", str(parent), *["0"] * 9, *map(str, times), "0"]
            _ = (tmp_path / str(pid) / "stat").write_text(f"{pid} (a (tool)) {' '.join(fields)}\n", encoding="ascii")

        assert cpu_time._proc_tree_cpu_time(10, tmp_path) == pytest.approx(40 / ticks)
        assert cpu_time._proc_tree_cpu_time(11, tmp_path) == pytest.approx(30 / ticks)
        assert cpu_time._proc_tree_cpu_time(99, tmp_path) is None


def test_a_trees_cpu_time_can_be_read_by_walking_it_from_its_root() -> None:
    """Test that a tree walked down from its root counts each process once, and a descendant that has gone as none."""
    children = {10: [11, 12], 11: [13], 12: [], 13: [11, 14], 14: []}
    times: dict[int, float | None] = {10: 1.0, 11: 2.0, 12: None, 13: 4.0, 14: 8.0, 99: 100.0}
    read = cpu_time._walk_tree_cpu_time
    order: list[int] = []

    def time_of(pid: int) -> float | None:
        order.append(pid)
        return times.get(pid)

    # The cycle back to 11, as a reused id could make, counts it once.
    assert read(10, lambda pid: children.get(pid, []), time_of) == pytest.approx(15.0)

    # Each process is read before its children, so that one reaped in between isn't counted twice.
    parents = {11: 10, 12: 10, 13: 11, 14: 13}
    assert all(order.index(parent) < order.index(child) for child, parent in parents.items())

    assert read(11, lambda pid: children.get(pid, []), times.get) == pytest.approx(14.0)
    assert read(12, lambda pid: children.get(pid, []), times.get) is None


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("00:01:02", 62.0), ("1-02:03:04", 93784.0), ("0:00.03", 0.03), ("1:02:03.45", 3723.45), ("12:34", 754.0)],
)
def test_ps_times_are_read_in_any_of_their_forms(text: str, seconds: float) -> None:
    """Test that a CPU time as ps gives it, from minutes and seconds up to days, is read."""
    assert parse_ps_time(text) == pytest.approx(seconds)


@pytest.mark.skipif(not Path("/bin/ps").exists(), reason="There is no ps to read")
def test_a_trees_cpu_time_can_be_read_from_ps() -> None:
    """Test that ps, which the BSDs are read with, gives this process's tree, and nothing for none."""
    used = cpu_time._ps_tree_cpu_time(os.getpid())

    assert used is not None
    assert used >= 0
    assert cpu_time._ps_tree_cpu_time(-5) is None
