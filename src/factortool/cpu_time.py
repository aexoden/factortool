# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The CPU time a running tool's process tree has used so far, on POSIX systems.

The tree is the tool's process and its descendants, read afresh each time, so that it counts a helper started since.
Each process counts its own CPU time and that of the children it has waited for, as the kernel adds them to it, so that
a helper that has exited counts once its parent, a process of the tree, has waited for it. A process orphaned by the
tree, whose CPU time goes to init, isn't counted, except on Linux under the reaper script (reaper.py), which adopts
them. Windows counts a tool's job instead (tools.run_tool).

Linux's is read from /proc, which takes milliseconds, and macOS's from libproc, as its ps ignores the S option that
would count the children each process waited for. Other POSIX systems, such as the BSDs, run ps, whose times are to the
hundredth of a second there, though to the second on Linux's procps.
"""

from __future__ import annotations

import os
import subprocess  # ruff: ignore[suspicious-subprocess-import] (It runs ps, a fixed system tool)
import sys

from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

# How long to wait for ps, in seconds, which holds up the tool's output being read and its deadline being checked.
PS_TIMEOUT = 2.0

SECONDS_PER_DAY = 86400

# The fields of a process's stat file after its command, which is in parentheses: its state, its parent's id, and then
# from index 11, its user and system times and those of the children it waited for, in clock ticks.
_STAT_PARENT = 1
_STAT_TIMES = slice(11, 15)


def tree_cpu_time(root: int, proc: Path | None = None) -> float | None:
    """Give the CPU time a process and its descendants have used so far, as the module describes.

    Args:
        root: The process's id.
        proc: Where Linux's processes' information is, or None for /proc.

    Returns:
        float | None: The CPU time, in seconds, or None if it couldn't be read, as when the process has gone.
    """
    if sys.platform == "win32":
        return None
    elif sys.platform == "darwin":  # ruff: ignore[unnecessary-else-after-return] (mypy finds code after it unreachable)
        return _walk_tree_cpu_time(root, _libproc_children, _libproc_cpu_time)
    elif sys.platform == "linux":
        return _proc_tree_cpu_time(root, proc or Path("/proc"))
    else:
        return _ps_tree_cpu_time(root)


# Windows has no /proc, nor clock ticks to count its times in.
if sys.platform != "win32":

    def _proc_tree_cpu_time(root: int, proc: Path) -> float | None:
        """Give the CPU time of a process tree from Linux's /proc.

        Returns:
            float | None: The CPU time, in seconds, or None if the process wasn't found.
        """
        parents: dict[int, int] = {}
        ticks: dict[int, int] = {}

        for path in proc.glob("[0-9]*/stat"):
            try:
                stat = path.read_text(encoding="ascii", errors="replace")
            except OSError:
                # The process has gone.
                continue

            fields = stat.rpartition(")")[2].split()

            if len(fields) < _STAT_TIMES.stop:
                continue

            pid = int(path.parent.name)
            parents[pid] = int(fields[_STAT_PARENT])
            ticks[pid] = sum(int(x) for x in fields[_STAT_TIMES])

        if root not in ticks:
            return None

        return sum(ticks[pid] for pid in _tree(root, parents)) / os.sysconf("SC_CLK_TCK")


def _ps_tree_cpu_time(root: int) -> float | None:
    """Give the CPU time of a process tree from ps, its S option counting the children each process waited for.

    Returns:
        float | None: The CPU time, in seconds, or None if ps failed or the process wasn't found.
    """
    try:
        output = subprocess.run(
            ["/bin/ps", "axS", "-o", "pid=,ppid=,time="],
            capture_output=True,
            text=True,
            check=True,
            timeout=PS_TIMEOUT,
        ).stdout
    except OSError, subprocess.SubprocessError:
        return None

    parents: dict[int, int] = {}
    times: dict[int, float] = {}

    for line in output.splitlines():
        match line.split():
            case [pid, parent, time] if pid.isdigit() and parent.isdigit():
                parents[int(pid)] = int(parent)
                times[int(pid)] = parse_ps_time(time)
            case _:
                continue

    if root not in times:
        return None

    return sum(times[pid] for pid in _tree(root, parents))


def _walk_tree_cpu_time(
    root: int, children: Callable[[int], Iterable[int]], cpu_time: Callable[[int], float | None]
) -> float | None:
    """Give the CPU time of a process tree by walking it down from its root, as libproc lets macOS do.

    Each process is read before its children, so that a child its parent waits for in between is missed by this reading,
    rather than counted twice. A descendant that can't be read, as when it has gone, counts nothing.

    Args:
        root: The process's id.
        children: Gives the ids of a process's children.
        cpu_time: Gives the CPU time of a process and of the children it waited for, or None if it can't be read.

    Returns:
        float | None: The CPU time, in seconds, or None if the root couldn't be read.
    """
    if (total := cpu_time(root)) is None:
        return None

    pending, seen = list(children(root)), {root}

    while pending:
        pid = pending.pop()

        # A process id reused while the processes were read could otherwise make a cycle.
        if pid in seen:
            continue

        seen.add(pid)
        total += cpu_time(pid) or 0.0
        pending.extend(children(pid))

    return total


if sys.platform == "darwin":
    import ctypes

    # The kind of list of processes that proc_listpids gives: the children of the process its argument names.
    PROC_PPID_ONLY = 6

    # The version of proc_pid_rusage's information that first has the times of the children a process waited for.
    RUSAGE_INFO_V1 = 1

    # rusage_info_v1 is a 16-byte UUID and then 16 64-bit fields, of which these hold the user and system times, and
    # then those of the children waited for, in Mach absolute time units.
    RUSAGE_INFO_V1_WORDS = 18
    _RUSAGE_TIMES = (2, 3, 12, 13)

    # How many children's ids to make room for at first, doubled until they fit.
    CHILDREN_BUFFER = 64

    NANOSECONDS_PER_SECOND = 1e9

    # Apple silicon's timebase, of a 24 MHz clock, in nanoseconds per unit.
    APPLE_SILICON_TIMEBASE_NUMER = 125
    APPLE_SILICON_TIMEBASE_DENOM = 3

    _libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    _libproc.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    _libproc.proc_listpids.restype = ctypes.c_int
    _libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _libproc.proc_pid_rusage.restype = ctypes.c_int

    _libc = ctypes.CDLL(None)
    _libc.mach_timebase_info.argtypes = [ctypes.c_void_p]
    _libc.mach_timebase_info.restype = ctypes.c_int

    # mach_timebase_info gives the ratio of nanoseconds to Mach absolute time units, as its numerator and denominator.
    _timebase = (ctypes.c_uint32 * 2)()
    _ = cast("int", _libc.mach_timebase_info(_timebase))

    _numer_denom: list[int] = _timebase[:]

    _libc.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    _libc.sysctlbyname.restype = ctypes.c_int

    # Whether this process is an Intel one that Rosetta translates, which leaves the value 0, or unset, otherwise.
    _translated = ctypes.c_int(0)
    _translated_size = ctypes.c_size_t(ctypes.sizeof(_translated))
    _ = cast(
        "int",
        _libc.sysctlbyname(
            b"sysctl.proc_translated", ctypes.byref(_translated), ctypes.byref(_translated_size), None, 0
        ),
    )

    if _translated.value == 1:
        # Rosetta gives a translated process the timebase of Intel, but the kernel's times stay in Apple silicon's.
        _numer_denom = [APPLE_SILICON_TIMEBASE_NUMER, APPLE_SILICON_TIMEBASE_DENOM]

    # Seconds per Mach absolute time unit: a nanosecond on Intel, and more on Apple silicon.
    _SECONDS_PER_UNIT = _numer_denom[0] / _numer_denom[1] / NANOSECONDS_PER_SECOND

    def _libproc_children(pid: int) -> list[int]:
        """Give the ids of a process's children, or none if they can't be listed.

        Returns:
            list[int]: The ids.
        """
        size = CHILDREN_BUFFER

        while True:
            buffer = (ctypes.c_int * size)()
            used = cast("int", _libproc.proc_listpids(PROC_PPID_ONLY, pid, buffer, ctypes.sizeof(buffer)))

            if used <= 0:
                return []

            if used < ctypes.sizeof(buffer):
                pids: list[int] = buffer[: used // ctypes.sizeof(ctypes.c_int)]

                return [x for x in pids if x > 0]

            size *= 2

    def _libproc_cpu_time(pid: int) -> float | None:
        """Give the CPU time of a process and of the children it waited for.

        Returns:
            float | None: The CPU time, in seconds, or None if it couldn't be read, as when the process has gone.
        """
        info = (ctypes.c_uint64 * RUSAGE_INFO_V1_WORDS)()

        if cast("int", _libproc.proc_pid_rusage(pid, RUSAGE_INFO_V1, info)) != 0:
            return None

        times: list[int] = info[:]

        return sum(times[i] for i in _RUSAGE_TIMES) * _SECONDS_PER_UNIT


def parse_ps_time(text: str) -> float:
    """Read a CPU time as ps gives it: [[days-]hours:]minutes:seconds, the seconds perhaps with a fraction.

    Returns:
        float: The time, in seconds.
    """
    days, _, rest = text.rpartition("-")
    seconds = 0.0

    for part in rest.split(":"):
        seconds = seconds * 60 + float(part)

    return seconds + (int(days) * SECONDS_PER_DAY if days else 0)


def _tree(root: int, parents: Mapping[int, int]) -> Iterator[int]:
    """Give a process and each of its descendants, by their parents.

    Yields:
        int: Each one's id.
    """
    children: dict[int, list[int]] = {}

    for pid, parent in parents.items():
        children.setdefault(parent, []).append(pid)

    pending, seen = [root], {root}

    while pending:
        pid = pending.pop()
        yield pid

        # A process id reused while the processes were read could otherwise make a cycle.
        for child in children.get(pid, ()):
            if child not in seen:
                seen.add(child)
                pending.append(child)
