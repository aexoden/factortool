# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""External tool management for factortool."""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import weakref

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, NamedTuple, NoReturn, cast, override

if TYPE_CHECKING:
    import sqlite3

    from collections.abc import Callable, Generator, Mapping

from loguru import logger

from factortool.chances import GMP_ECM_PM1, Pm1Method
from factortool.constants import (
    MAX_CONSECUTIVE_TOOL_FAILURES,
    PM1_B1,
    PM1_B2,
    PP1_EFFECTIVE_B2,
    RHO_GCDS,
    SERIAL_RHO_POLYNOMIALS,
)
from factortool.cpu_time import tree_cpu_time
from factortool.interrupt import Interrupted
from factortool.runaway import MIN_CPU_LIMIT
from factortool.util import (
    CADO_NFS_WORK_DIR_PREFIX,
    YAFU_WORK_DIR_PREFIX,
    format_duration,
    format_number,
    get_work_dir,
)

if TYPE_CHECKING:
    from factortool.config import YafuPaths
    from factortool.database import StateDatabase


class ToolFailure(Exception):
    """Exception raised when a single run of an external tool fails."""


class ToolDeadlineExceeded(Exception):
    """Exception raised when an external tool is killed for still running at its deadline."""


class ToolStopped(Exception):
    """Exception raised when an external tool is killed as the group of runs it belongs to was stopped (stop_tools)."""


class ToolGroup:
    """Runs of tools made as parts of the same work, such as the chunks of a level of ECM, which stop_tools stops.

    Its processes are guarded by the lock of the running tools.
    """

    def __init__(self) -> None:
        """Start with no runs, and not stopped."""
        self.stopped: bool = False
        self.processes: set[_ToolProcess] = set()


class ToolRunaway(Exception):
    """Exception raised when an external tool is killed for using more CPU time than its limit (tool_cpu_limit).

    It isn't a failure of the tool, which may have stalled on its input, and doesn't count toward its failures.
    """

    def __init__(self, tool: str, description: str, used: float, limit: float, *, wall: bool = False) -> None:
        """Describe the run that was killed.

        Args:
            tool: The tool's name.
            description: What it was running, as the log describes it.
            used: The CPU time its process tree had used, in seconds, or with wall, the time it had run for.
            limit: Its limit, in seconds of CPU time, or with wall, of wall time.
            wall: Whether its limit was on wall time, as its CPU time couldn't be measured.
        """
        super().__init__(tool, description, used, limit, wall)
        self.tool: str = tool
        self.description: str = description
        self.used: float = used
        self.limit: float = limit
        self.wall: bool = wall

    @property
    def cpu_time(self) -> float | None:
        """The CPU time its process tree had used, in seconds, or None where its limit was on wall time."""
        return None if self.wall else self.used

    @override
    def __str__(self) -> str:
        """Describe the run, and the time it used against its limit, on the clock it was limited by.

        Returns:
            str: The description.
        """
        clock = "wall time, as its CPU time can't be measured here," if self.wall else "CPU time"

        return (
            f"{self.tool} ran away running {self.description}, using {format_duration(self.used)} of {clock} "
            f"against its limit of {format_duration(self.limit)}"
        )


class ToolError(Exception):
    """Exception raised when an external tool fails repeatedly."""

    tool_name: ClassVar[str]


class YafuError(ToolError):
    """Exception raised when YAFU continues to fail."""

    tool_name: ClassVar[str] = "YAFU"


class CadoNfsError(ToolError):
    """Exception raised when CADO-NFS continues to fail."""

    tool_name: ClassVar[str] = "CADO-NFS"


class ToolResult(NamedTuple):
    """The outcome of a successful run of an external tool."""

    # The sorted factors it found.
    factors: list[int]

    # How long it ran, in seconds.
    execution_time: float

    # Its standard output.
    output: str

    # The CPU time its process tree used, in seconds, or None where it isn't known.
    cpu_time: float | None = None

    # The version the tool reported, or None if it reported none.
    version: str | None = None

    # The parameter set the tool chose for the number, or None if it reported none.
    parameter_set: str | None = None


class CompletedTool(subprocess.CompletedProcess[str]):
    """A finished run of an external tool, with the CPU time its process tree used."""

    def __init__(
        self, args: list[str], returncode: int, stdout: str, stderr: str, cpu_time: float | None = None
    ) -> None:
        """Initialize the record of the run.

        Args:
            args: The command run.
            returncode: Its exit status.
            stdout: Its standard output.
            stderr: Its standard error.
            cpu_time: The CPU time, in seconds, used by the tool and every helper process it waited for, or None where
                it isn't known.
        """
        super().__init__(args, returncode, stdout, stderr)
        self.cpu_time: float | None = cpu_time


# The group of runs whose failures the current thread's runs count with (ToolFailures.counted_once), if any.
_failure_group: contextvars.ContextVar[object | None] = contextvars.ContextVar("failure_group", default=None)


class ToolFailures:
    """Record of how the external tools have fared."""

    def __init__(self) -> None:
        """Initialize the record."""
        self._lock: threading.Lock = threading.Lock()
        self._streaks: dict[str, int] = {}

        # The methods each group of runs has counted a failure of already (counted_once).
        self._counted: weakref.WeakKeyDictionary[object, set[str]] = weakref.WeakKeyDictionary()

    def reset(self) -> None:
        """Clear all recorded tool outcomes."""
        with self._lock:
            self._streaks.clear()
            self._counted.clear()

    @staticmethod
    @contextlib.contextmanager
    def counted_once(group: object) -> Generator[None]:
        """Count the failures of the runs made inside the block as one failure of each method with those of its group.

        The runs of a group are attempts at the same work, such as the chunks of a level of ECM run at once, whose
        failures may all come from one bad composite rather than a broken installation: only the first failure of a
        method in the group counts toward its streak, and the rest are raised as isolated failures, leaving it as it
        is. A success still resets the streak. The group is held only weakly.

        Yields:
            None: Control, for the duration of the runs.
        """
        token = _failure_group.set(group)

        try:
            yield
        finally:
            _failure_group.reset(token)

    def load(self, database: StateDatabase) -> None:
        """Replace the record with the one saved by a previous run, if any.

        Raises:
            DatabaseError: If the record cannot be read.
        """
        with database.transaction() as db:
            rows = cast(
                "list[tuple[str, int]]", db.execute("SELECT method, streak FROM tool_failure_streaks").fetchall()
            )

        with self._lock:
            self._streaks = dict(rows)

    def streaks(self) -> dict[str, int]:
        """Give the methods whose tools are failing, each with the failures in a row it has had.

        Returns:
            dict[str, int]: The failures in a row, by method.
        """
        with self._lock:
            return {method: streak for method, streak in self._streaks.items() if streak > 0}

    def save(self, database: StateDatabase) -> None:
        """Save the record for the next run.

        Raises:
            DatabaseError: If the record cannot be written.
        """
        streaks = self.streaks()

        with database.transaction() as db:
            write_streaks(db, streaks)

    def succeeded(self, method: str) -> None:
        """Record a run of a tool that returned a usable result for the given factoring method."""
        with self._lock:
            self._streaks[method] = 0

    def failed(self, tool: type[ToolError], method: str, message: str) -> NoReturn:
        """Record a failed run of a tool for the given factoring method, and raise the failure.

        Failures are counted per method rather than per tool.

        Raises:
            ToolFailure: If this is an isolated failure.
            ToolError: If the method has failed repeatedly.
        """
        group = _failure_group.get()

        with self._lock:
            counted = self._counted.setdefault(group, set()) if group is not None else None

            if counted is not None and method in counted:
                raise ToolFailure(message)

            if counted is not None:
                counted.add(method)

            streak = self._streaks[method] = self._streaks.get(method, 0) + 1

        if streak >= MAX_CONSECUTIVE_TOOL_FAILURES:
            msg = f"{message} ({method} has failed {streak} times in a row, which suggests a broken installation)"
            raise tool(msg)

        raise ToolFailure(message)


tool_failures = ToolFailures()


def write_streaks(db: sqlite3.Connection, streaks: Mapping[str, int]) -> None:
    """Write the failures in a row of the methods whose tools are failing, in place of those written before."""
    _ = db.execute("DELETE FROM tool_failure_streaks")
    _ = db.executemany("INSERT INTO tool_failure_streaks (method, streak) VALUES (?, ?)", streaks.items())


def _describe_tool_failure(error: OSError | subprocess.CalledProcessError) -> str:
    """Describe why a tool failed, preferring its own error output when it ran at all.

    Returns:
        str: The tool's error output, or the reason it could not be started.
    """
    if isinstance(error, subprocess.CalledProcessError):
        return str(cast("object", error.stderr)).strip() or f"exit status {error.returncode}"

    return str(error)


# External tools currently running in any thread, each with the handle of the Windows job it was placed in, if any.
_running_tools: dict[_ToolProcess, int | None] = {}

# External tools that abandon_tools has killed.
_abandoned_tools: set[_ToolProcess] = set()

# External tools that stop_tools has killed.
_stopped_tools: set[_ToolProcess] = set()

# The script that runs a tool whose helpers leave its process tree, on Linux.
REAPER_PATH = Path(__file__).with_name("reaper.py")

# How long the reaper is given to kill a tool and its helpers before it is killed itself.
REAPER_GRACE = 10.0

_tools_lock = threading.Lock()

# Guards arming each reaper's timer, as both abandon_tools and run_tool may kill it.
_reaper_timer_lock = threading.Lock()

# How often a killed tool's process group is killed again, until the tool has been waited for (_kill_group).
GROUP_KILL_INTERVAL = 0.25

# Guards starting each tool's thread that kills its process group again, as several callers may kill it.
_group_killer_lock = threading.Lock()

if sys.platform == "win32":
    import ctypes

    from ctypes import wintypes

    # Starts a process without letting it run.
    CREATE_SUSPENDED = 0x00000004

    # The access needed to place a process in a job and then resume it.
    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_SUSPEND_RESUME = 0x0800

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = wintypes.LONG

    # The class of a job's information that holds the CPU time used by every process that has been part of it.
    JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1

    # The CPU times Windows gives, in 100-nanosecond intervals, as a number of seconds.
    WINDOWS_TIME_UNITS_PER_SECOND = 10_000_000

    # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION is four LARGE_INTEGERs (the total user and kernel times, then those of the
    # current period) and four DWORDs, the size of six 64-bit integers.
    JOB_ACCOUNTING_WORDS = 6

    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPDWORD,
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL

    def _job_cpu_time(job: int) -> float | None:
        """Read the CPU time used by every process that has been part of a job.

        Returns:
            float | None: The CPU time in seconds, or None if it could not be read.
        """
        info = (ctypes.c_int64 * JOB_ACCOUNTING_WORDS)()

        if not cast(
            "int",
            _kernel32.QueryInformationJobObject(
                job, JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION, ctypes.byref(info), ctypes.sizeof(info), None
            ),
        ):
            logger.debug("Failed to read a tool's CPU time: {}", ctypes.WinError(ctypes.get_last_error()))
            return None

        # The total user time, then the total kernel time. mypy knows they are ints, but basedpyright doesn't.
        user, kernel = cast("int", info[0]), cast("int", info[1])  # type: ignore[redundant-cast]

        return (user + kernel) / WINDOWS_TIME_UNITS_PER_SECOND

    def _create_job(process_handle: int) -> int | None:
        """Place a process in a new job, which every process it spawns will also be part of.

        Returns:
            int | None: A handle to the job, or None if the process could not be placed in one.
        """
        job = cast("int | None", _kernel32.CreateJobObjectW(None, None))

        if job is not None and _kernel32.AssignProcessToJobObject(job, process_handle):
            return job

        error = ctypes.WinError(ctypes.get_last_error())

        if job is not None:
            _kernel32.CloseHandle(job)

        logger.warning("Failed to place a tool in a job, so its helper processes may outlive it: {}", error)

        return None

    def _terminate_job(job: int) -> bool:
        """Kill every process in a job.

        Returns:
            bool: True if the job was ended, or False, having logged why, if it could not be.
        """
        if cast("int", _kernel32.TerminateJobObject(job, 1)):
            return True

        error = ctypes.WinError(ctypes.get_last_error())
        logger.warning("Failed to end a tool's job, so killing its process tree instead: {}", error)

        return False

    def _start_in_job(process: subprocess.Popen[str]) -> int | None:
        """Let a tool that was started suspended run, having first placed it in a job.

        Killing a process tree by walking it can miss a helper that is started while the walk is underway.

        Returns:
            int | None: A handle to the job, or None if the tool is running outside of one.

        Raises:
            OSError: If the tool could not be resumed.
        """
        access = PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME
        process_handle = cast("int | None", _kernel32.OpenProcess(access, False, process.pid))  # ruff: ignore[boolean-positional-value-in-call] (A ctypes call takes no keywords)

        if process_handle is None:
            error = ctypes.WinError(ctypes.get_last_error())
            raise error

        try:
            job = _create_job(process_handle)

            # The subprocess module keeps no handle to the suspended thread, leaving this as the way to resume it.
            status = cast("int", _ntdll.NtResumeProcess(process_handle))

            if status < 0:
                if job is not None:
                    _kernel32.CloseHandle(job)

                msg = f"Failed to resume {process.args!r}: NTSTATUS {status & 0xFFFFFFFF:#010x}"
                raise OSError(msg)
        finally:
            _kernel32.CloseHandle(process_handle)

        return job


class _ToolProcess(subprocess.Popen[str]):
    """A tool's process, which on POSIX keeps the CPU time its process tree used once it has been waited for."""

    cpu_time: float | None = None

    # Whether the process is the reaper script running the tool, which kills the tool and its helpers on SIGTERM.
    reaper: bool = False

    # The timer that kills the reaper should it not exit once asked to, armed the first time it is.
    reaper_timer: threading.Timer | None = None

    # The thread that kills the tool's process group again until it has been waited for, started the first time it is
    # killed (_kill_group).
    group_killer: threading.Thread | None = None

    # The group of runs the tool belongs to (tool_group), if any.
    group: ToolGroup | None = None

    if sys.platform != "win32":

        def _try_wait(self, wait_flags: int) -> tuple[int, int]:
            """Wait for the process as Popen does, but with wait4, which also gives the resources it used.

            The resources include those of every descendant the process waited for, but not of those it left to run
            on, such as CADO-NFS's workers, which leave its process tree, unless the process is the reaper script.
            Popen calls this, with its lock held, whenever it waits for the process, so it is a private method
            of CPython's that this replaces, and the CPU time stays unknown should a later version stop calling it.

            Returns:
                tuple[int, int]: The process id, or 0 if it hasn't ended, and its wait status, as os.waitpid gives.
            """
            try:
                pid, status, usage = os.wait4(self.pid, wait_flags)
            except ChildProcessError:
                # As Popen does: the process can't be waited for, as when SIGCHLD is ignored.
                return self.pid, 0

            if pid == self.pid:
                self.cpu_time = usage.ru_utime + usage.ru_stime

            return pid, status


def _tool_cpu_time(process: _ToolProcess, job: int | None) -> float | None:
    """Give the CPU time used by a tool that has exited, along with every helper process it waited for.

    Returns:
        float | None: The CPU time in seconds, or None if it isn't known.
    """
    if sys.platform == "win32":
        return None if job is None else _job_cpu_time(job)
    else:  # ruff: ignore[unnecessary-else-after-return] (mypy finds code after it unreachable)
        return process.cpu_time


def _measures_cpu(platform: str, *, detached_helpers: bool, in_job: bool) -> bool:
    """Whether a running tool's CPU time can be measured on a platform, as sys.platform names it.

    Windows measures a tool's job, which it may have failed to place the tool in. Linux reads the tool's process tree,
    and runs a tool with detached_helpers under the reaper script, which keeps them in it. Other POSIX systems read the
    tree too, which the helpers of a tool with detached_helpers, such as CADO-NFS's workers, leave.

    Returns:
        bool: True if it can be.
    """
    if platform == "win32":
        return in_job

    return platform == "linux" or not detached_helpers


def _exited(process: _ToolProcess) -> bool:
    """Whether a tool's process has exited, without waiting for it, as that would lose its CPU time on POSIX.

    A POSIX system without waitid can't tell without waiting for it, so the process is taken to be running.

    Returns:
        bool: True if it has.
    """
    if process.returncode is not None:
        return True

    if sys.platform == "win32":
        return process.poll() is not None
    elif not hasattr(os, "waitid"):  # ruff: ignore[unnecessary-else-after-return] (mypy finds code after it unreachable)
        return False
    else:
        try:
            return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return True


def _meter(  # ruff: ignore[too-many-parameters] (The tool, its threads, and whether its helpers leave its tree)
    cmd: list[str], description: str, process: _ToolProcess, job: int | None, threads: int, *, detached_helpers: bool
) -> _CpuMeter | None:
    """Give how a tool's time is read against the limit tool_cpu_limit set for the current thread, if any.

    Where its CPU time can't be measured (_measures_cpu), its wall time is, against as many seconds for each of its
    threads as its CPU time would have been allowed, but no fewer than any run's CPU time is (runaway.MIN_CPU_LIMIT),
    so that a run on many threads isn't killed by a slow start.

    Returns:
        _CpuMeter | None: The meter, or None if there is no limit.
    """
    if (limit := _cpu_limit.get()) is None:
        return None

    tool = Path(cmd[0]).name

    if not _measures_cpu(sys.platform, detached_helpers=detached_helpers, in_job=job is not None):
        start = time.monotonic()
        wall_limit = max(limit / max(threads, 1), MIN_CPU_LIMIT)
        logger.debug(
            "The CPU time of {} can't be measured, so it is limited to {} of wall time", description, wall_limit
        )

        return _CpuMeter(tool, description, lambda: time.monotonic() - start, wall_limit, lambda: False, wall=True)

    def read() -> float | None:
        if sys.platform == "win32":
            return None if job is None else _job_cpu_time(job)
        else:  # ruff: ignore[unnecessary-else-after-return] (mypy finds code after it unreachable)
            return tree_cpu_time(process.pid)

    return _CpuMeter(tool, description, read, limit, lambda: _exited(process))


def _kill_tool(process: _ToolProcess, job: int | None) -> None:
    """Kill a tool along with every helper process it may have started."""
    if sys.platform == "win32":
        if job is not None and _terminate_job(job):
            return

        # Walking the process tree can miss a helper that is started while the walk is underway.
        _ = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],  # ruff: ignore[start-process-with-partial-path] (taskkill is a Windows system tool)
            capture_output=True,
            check=False,
        )
    elif process.reaper:
        # The reaper kills the tool and everything it left behind, and then exits, which SIGKILL would stop it doing.
        # Unlike os.kill, this leaves alone a reaper already waited for, whose id may now name another process.
        process.send_signal(signal.SIGTERM)

        # Should it not exit, as when a helper it waits for can't be killed, the tool is no longer waited for, though
        # what it left behind may run on. Abandonment repeats until the run ends, but the reaper's time runs from the
        # first request.
        with _reaper_timer_lock:
            if process.reaper_timer is None:
                process.reaper_timer = threading.Timer(REAPER_GRACE, process.send_signal, (signal.SIGKILL,))
                process.reaper_timer.daemon = True
                process.reaper_timer.start()
    else:
        _kill_group(process)


# Windows ends a tool's job, or its process tree, instead (_kill_tool).
if sys.platform != "win32":

    def _kill_group(process: _ToolProcess) -> None:
        """Kill a tool's process group, and again every GROUP_KILL_INTERVAL until no process is left in it.

        A helper the tool is starting as its group is killed can escape, as macOS's killpg may miss a process being
        forked (FreeBSD, from which its kernel derives, closed that race only in 2023). The helper would run on, and
        while it holds the tool's output open, the run waits for it. The group's id isn't reused while the tool is
        unreaped, nor while any process is left in it, so killing it again kills only what is left of the tool's, unless
        the group empties and its id is taken by another group within GROUP_KILL_INTERVAL, which would take the ids to
        wrap around.
        """
        # The group may be left with only the tool, which macOS may refuse to signal (_kill_group_again).
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)

        with _group_killer_lock:
            if process.group_killer is None:
                process.group_killer = threading.Thread(target=_kill_group_again, args=(process,), daemon=True)
                process.group_killer.start()

    def _kill_group_again(process: _ToolProcess) -> None:
        """Kill a killed tool's process group every GROUP_KILL_INTERVAL until no process is left in it."""
        while True:
            time.sleep(GROUP_KILL_INTERVAL)

            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except PermissionError:
                # macOS may refuse to signal a group left with only the tool, which has exited but not been reaped. Once
                # it has been, what is left can't be signalled at all.
                if process.returncode is not None:
                    return


def abandon_tools() -> None:
    """Kill every running external tool.

    A tool that has already exited is left alone: it is no longer running, and its process group may be gone.
    """
    with _tools_lock:
        for process, job in _running_tools.items():
            if _exited(process):
                continue

            _abandoned_tools.add(process)
            _kill_tool(process, job)


@contextlib.contextmanager
def tool_group(group: ToolGroup | None) -> Generator[None]:
    """Make the tools the current thread runs inside this block part of a group of runs, which stop_tools stops.

    Yields:
        None: Control, for the duration of the runs.
    """
    token = _tool_group.set(group)

    try:
        yield
    finally:
        _tool_group.reset(token)


def stop_tools(group: ToolGroup) -> None:
    """Kill every tool of a group of runs that is running, and any started in it later, each raising ToolStopped.

    A tool stays in its group until its run has read its output, so one that has already exited is left alone, and its
    run ends as it would have: it has finished, and its process group may be gone.
    """
    with _tools_lock:
        group.stopped = True

        for process in group.processes:
            if _exited(process):
                continue

            _stopped_tools.add(process)
            _kill_tool(process, _running_tools.get(process))


def _track(process: _ToolProcess, job: int | None) -> None:
    """Note a tool as running, in the current thread's group of runs, if any, killing it at once if that was stopped."""
    group = _tool_group.get()

    with _tools_lock:
        _running_tools[process] = job

        if group is None:
            return

        process.group = group
        group.processes.add(process)

        if group.stopped:
            _stopped_tools.add(process)
            _kill_tool(process, job)


def _untrack(process: _ToolProcess, description: str) -> Interrupted | ToolStopped | None:
    """Note a tool as no longer running, giving what to raise if abandon_tools or stop_tools killed it.

    A tool that exited successfully finished before either could kill it, as being killed never gives that status, so
    its run stands even if one of them found it running just before it exited.

    Returns:
        Interrupted | ToolStopped | None: Interrupted if abandon_tools killed it, or else ToolStopped if stop_tools
            did, or None if neither did.
    """
    with _tools_lock:
        _ = _running_tools.pop(process, None)
        abandoned, stopped = process in _abandoned_tools, process in _stopped_tools
        _abandoned_tools.discard(process)
        _stopped_tools.discard(process)

        if process.group is not None:
            process.group.processes.discard(process)

    if process.returncode == 0:
        return None

    if abandoned:
        return Interrupted()

    return ToolStopped(description) if stopped else None


# How long a tool runs between warnings that it is still running.
STILL_RUNNING_INTERVAL = 1800.0

# The least time between readings of a tool's CPU time against its limit, in seconds, and the time until a reading that
# failed is made again. A tool far from its limit is read no sooner than it could reach it on every CPU this process
# may use (_next_reading).
CPU_TIME_READING_INTERVAL = 1.0

# When the tools started by the current thread are to be killed.
_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("tool_deadline", default=None)

# The CPU time, in seconds, the tools started by the current thread may each use before they are killed.
_cpu_limit: contextvars.ContextVar[float | None] = contextvars.ContextVar("tool_cpu_limit", default=None)

# The group of runs the tools started by the current thread belong to (tool_group).
_tool_group: contextvars.ContextVar[ToolGroup | None] = contextvars.ContextVar("tool_group", default=None)


@contextlib.contextmanager
def tool_deadline(deadline: float | None) -> Generator[None]:
    """Kill any tool the current thread runs inside this block that is still running at the deadline.

    The deadline is a time.monotonic() value, or None for no deadline. The run of a killed tool raises
    ToolDeadlineExceeded.

    Yields:
        None: Control, for the duration of the work the deadline applies to.
    """
    token = _deadline.set(deadline)

    try:
        yield
    finally:
        _deadline.reset(token)


@contextlib.contextmanager
def tool_cpu_limit(limit: float | None) -> Generator[None]:
    """Kill any tool the current thread runs inside this block once its process tree has used some CPU time.

    The limit is in seconds of CPU time, or None for none. It is CPU time rather than wall time, so that a tool on a
    busy or suspended machine isn't killed for being slow, but only one that runs on far past what it should take, as
    when it stalls in a loop. A tool whose CPU time can't be measured (_measures_cpu) is limited by its wall time
    instead, to the limit's share of each of its threads. The run of a killed tool raises ToolRunaway.

    Yields:
        None: Control, for the duration of the work the limit applies to.
    """
    token = _cpu_limit.set(limit)

    try:
        yield
    finally:
        _cpu_limit.reset(token)


def time_left() -> float | None:
    """Give the seconds left before the deadline tool_deadline set for the current thread's tools, if any.

    Returns:
        float | None: The seconds, or None if there is no deadline.
    """
    deadline = _deadline.get()

    return None if deadline is None else deadline - time.monotonic()


class _CpuMeter(NamedTuple):
    """How a running tool's CPU time, or where that can't be measured, its wall time, is read against its limit."""

    # The tool's name, and what it is running, as the log describes it.
    tool: str
    description: str

    # Reads the time the tool has used so far, in seconds, or None if it can't be read this time.
    read: Callable[[], float | None]

    # The time it may use, in seconds.
    limit: float

    # Whether the tool's process has exited (_exited).
    exited: Callable[[], bool]

    # Whether the time is wall time (tool_cpu_limit).
    wall: bool = False

    def check(self, now: float) -> float | None:
        """Read the tool's time, and raise if it has reached its limit.

        A reading that fails, as ps may, is made again after CPU_TIME_READING_INTERVAL, until the tool's process has
        exited, which ends the readings. A tool that has exited isn't killed, however much time it used, as it may have
        finished its work.

        Returns:
            float | None: The monotonic time to read it next by (_next_reading), or None once it has exited.

        Raises:
            ToolRunaway: If the tool has reached its limit.
        """
        if (used := self.read()) is None:
            if self.exited():
                return None

            logger.debug("The CPU time of {} couldn't be read, so it is read again soon", self.description)
            return now + CPU_TIME_READING_INTERVAL

        if used >= self.limit:
            # A process that exits between the readings of its parent and itself may be counted by both, so a second
            # reading confirms the first.
            if (confirmed := self.read()) is None or confirmed < self.limit:
                return now + CPU_TIME_READING_INTERVAL

            if self.exited():
                return None

            raise ToolRunaway(self.tool, self.description, confirmed, self.limit, wall=self.wall)

        return now + _next_reading(self.limit, used, wall=self.wall)


def _next_reading(limit: float, used: float, *, wall: bool = False) -> float:
    """Give the seconds until a tool's time is next read: as long as it could take to reach its limit.

    For CPU time, that is on every CPU this process may use, which a tool's process tree can't outrun, but no sooner
    than CPU_TIME_READING_INTERVAL, so that a tool is read rarely while far from its limit. One near it is read every
    interval, so that it is killed at most an interval past its limit on each CPU it uses, as well as the time a
    reading takes, which for ps (cpu_time.PS_TIMEOUT) may be seconds.

    Returns:
        float: The seconds.
    """
    rate = 1 if wall else os.process_cpu_count() or 1

    return max(CPU_TIME_READING_INTERVAL, (limit - used) / rate)


def _communicate(
    process: subprocess.Popen[str], stdin: str | None, description: str, meter: _CpuMeter | None
) -> tuple[str, str]:
    """Wait for a tool to finish, warning periodically that it is still running, and reading its CPU time, if metered.

    Returns:
        tuple[str, str]: The tool's standard output and standard error.

    Raises:
        ToolDeadlineExceeded: If the tool is still running when the deadline is reached.
        ToolRunaway: If the tool's time reaches its limit.
    """
    deadline = _deadline.get()
    start_time = time.monotonic()
    next_warning = start_time + STILL_RUNNING_INTERVAL
    next_reading = None if meter is None else start_time + _next_reading(meter.limit, 0.0, wall=meter.wall)

    while True:
        now = time.monotonic()

        if deadline is not None and now >= deadline:
            raise ToolDeadlineExceeded(description)

        if meter is not None and next_reading is not None and now >= next_reading:
            next_reading = meter.check(now)

        if now >= next_warning:
            logger.warning("{} has been running for {}", description, dt.timedelta(seconds=round(now - start_time)))
            next_warning += STILL_RUNNING_INTERVAL

        wake = min(x for x in (next_warning, deadline, next_reading) if x is not None)

        try:
            return process.communicate(stdin, timeout=max(0.0, wake - now))
        except subprocess.TimeoutExpired:
            # The input has already been sent, so we can't send it again.
            stdin = None


def _tool_environment(threads: int) -> dict[str, str]:
    """Build the environment for an external tool allowed the given number of threads.

    Returns:
        dict[str, str]: The environment for the tool.
    """
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}

    if sys.prefix != sys.base_prefix:
        venv_bin = os.path.realpath(Path(sys.prefix) / ("Scripts" if sys.platform == "win32" else "bin"))
        path = env.get("PATH", "").split(os.pathsep)
        env["PATH"] = os.pathsep.join(entry for entry in path if not entry or os.path.realpath(entry) != venv_bin)
        _ = env.pop("VIRTUAL_ENV", None)
        _ = env.pop("VIRTUAL_ENV_PROMPT", None)

    return env


def run_tool(  # ruff: ignore[too-many-parameters] (The options are each a keyword)
    cmd: list[str],
    cwd: Path,
    threads: int,
    *,
    stdin: str | None = None,
    description: str | None = None,
    detached_helpers: bool = False,
) -> CompletedTool:
    """Run an external tool in its own process group, capturing its output and the CPU time it used.

    The separate process group ensures that the process isn't immediately killed in the event of a terminal interrupt.
    On Windows, the tool is also placed in a job, so that it can be killed along with its helper processes.

    The tool inherits the environment, apart from OMP_NUM_THREADS, which is set to the number of threads the tool is
    allowed, as anything built with OpenMP otherwise uses every available core, and factortool's virtual environment,
    which is removed from PATH. It inherits the BLAS thread settings factortool sets for itself (BLAS_THREAD_SETTINGS)
    too, which neither YAFU nor CADO-NFS uses.

    A tool with detached_helpers starts helpers that leave its process tree, as CADO-NFS's workers do. On Linux, it is
    run by the reaper script (reaper.py), which kills those helpers once the tool has ended or is killed, and counts
    their CPU time. Windows's job holds them anyway.

    The CPU time is that of the tool and every helper process it waited for, from wait4 on POSIX and from the job's
    accounting on Windows, which also counts a helper that outlived it until the tool ended. It is unknown on Windows
    if the tool couldn't be placed in a job, and for a tool with detached_helpers on POSIX systems other than Linux,
    which can't count them.

    Under tool_cpu_limit, the tool is killed once its process tree has used the CPU time given, read as it runs from
    the job on Windows and otherwise as cpu_time.tree_cpu_time reads it, or where that can't be measured, as for the
    CPU time above, once it has run for that time's share of each of its threads.

    Returns:
        CompletedTool: The finished process, its output and the CPU time it used.

    Raises:
        OSError: If the tool cannot be started.
        subprocess.CalledProcessError: If the tool exits with a non-zero status, or, run by the reaper, cannot be
            started, when the status is 127 and its error output says why.
        Interrupted: If abandon_tools killed the tool while it was running.
        ToolStopped: If stop_tools killed the tool, as it stopped the group of runs set by tool_group.
        ToolDeadlineExceeded: If the tool was killed for still running at the deadline set by tool_deadline.
        ToolRunaway: If the tool was killed for using the time set by tool_cpu_limit.
    """
    if sys.platform == "win32":
        creationflags, process_group = subprocess.CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED, None
    else:
        creationflags, process_group = 0, 0

    description = description or Path(cmd[0]).name
    logger.debug("Running {} in {}", shlex.join(cmd), cwd)
    start_time = time.monotonic()
    reaper = detached_helpers and sys.platform == "linux"

    # Elsewhere on POSIX, the CPU time of detached helpers can't be counted, and Windows's job counts them anyway.
    uncounted = detached_helpers and not reaper and sys.platform != "win32"

    try:
        # Isolated mode keeps factortool's own modules, such as http, from shadowing the standard library's.
        process = _ToolProcess(
            [sys.executable, "-I", str(REAPER_PATH), *cmd] if reaper else cmd,
            cwd=cwd,
            env=_tool_environment(threads),
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=creationflags,
            process_group=process_group,
        )
    except OSError as e:
        # Windows doesn't say which file it failed to start.
        if cast("object", e.filename) is None:
            e.filename = cmd[0]

        raise

    process.reaper = reaper
    job: int | None = None

    with process:
        try:
            if sys.platform == "win32":
                job = _start_in_job(process)

            _track(process, job)
            stdout, stderr = _communicate(
                process,
                stdin,
                description,
                _meter(cmd, description, process, job, threads, detached_helpers=detached_helpers),
            )
        except BaseException:
            _kill_tool(process, job)
            raise
        else:
            # On Windows, it is read from the job before its handle is closed.
            cpu_time = None if uncounted else _tool_cpu_time(process, job)
        finally:
            killed = _untrack(process, description)

            if sys.platform == "win32" and job is not None:
                _kernel32.CloseHandle(job)

    if killed is not None:
        raise killed

    logger.debug(
        "{} exited with status {} after {:.2f}s", description, process.returncode, time.monotonic() - start_time
    )

    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd, stdout, stderr)

    return CompletedTool(cmd, process.returncode, stdout, stderr, cpu_time)


def _check_factors(n: int, factors: list[int], *, must_split: bool) -> str | None:
    """Check that a tool's factors are valid for the given number.

    Returns:
        str | None: A message describing why the factors are invalid, or None if they are valid.
    """
    if not factors:
        return "it reported no factors"

    if min(factors) < 2 or math.prod(factors) != n:  # ruff: ignore[magic-value-comparison] (2 is the smallest prime)
        return f"its factors do not multiply back to the number: {' * '.join(map(str, factors))}"

    if must_split and len(factors) == 1:
        return "it did not find a factor"

    return None


# The start of each list of factors in YAFU's output.
YAFU_FACTORS_HEADER = "***factors found***"

# A factor in YAFU's output, labelled as prime, probably prime, composite or of unknown primality.
YAFU_FACTOR_PATTERN = re.compile(r"(?:P|PRP|C|U)[0-9]+ = (?P<factor>[0-9]+)\s*$")


def parse_yafu_factors(output: str) -> list[int]:
    """Extract the factors from YAFU's output.

    Returns:
        list[int]: The sorted factors.
    """
    factors: list[int] = []

    for line in output.rpartition(YAFU_FACTORS_HEADER)[2].splitlines():
        matches = YAFU_FACTOR_PATTERN.match(line)

        if matches:
            factors.append(int(matches["factor"]))

    return sorted(factors)


# YAFU's report of each factor ECM's curves found, prime or composite, as opposed to the cofactor they leave, which it
# reports apart, if at all. YAFU prints it unless yafu.ini silences it.
YAFU_ECM_FOUND_PATTERN = re.compile(r"^ecm: found (?:prp|c)[0-9]+ factor = (?P<factor>[0-9]+)", re.MULTILINE)


def parse_yafu_ecm_found(output: str) -> tuple[int, ...] | None:
    """Read the factors YAFU's ECM reports its curves found, apart from the cofactor they leave.

    Returns:
        tuple[int, ...] | None: The factors, or None if it reported none, as when yafu.ini silences it.
    """
    return tuple(int(match["factor"]) for match in YAFU_ECM_FOUND_PATTERN.finditer(output)) or None


# AVX-ECM's report of a curve whose point's Z coordinate is zero modulo the composite, as happens where the curve's
# order is smooth modulo every prime factor at once, so that its gcd is the composite itself and no factor is found.
# YAFU prints it whatever its verbosity, at times right after its progress, without a newline between them. GMP-ECM
# reports no such thing, so a composite whose curves run on it (as ECM's stage 1 does in builds without AVX-512) gives
# no sign of it.
AVX_ECM_ZERO_RESULT_PATTERN = re.compile(r"something failed: tid = [0-9]+, vec = [0-9]+ has zero result")


def parse_avx_ecm_zero_result(output: str) -> bool:
    """Read whether AVX-ECM reported a curve with a zero result, as on a composite whose every factor is small.

    AVX-ECM prints it for a curve whose point at the end of stage 1, or whose product at the end of stage 2, is zero
    modulo the whole composite: every one of its prime factors was found at once, so that the gcd is the composite
    itself. That depends on the size of the factors, not of the composite, so it needs no guard by size: a composite
    of large factors almost never gives it, and one that does, or a fault in AVX-ECM that gave a zero anyway, is still
    factored by YAFU's factor() (number.EcmSmooth). A run that split the composite all the same, as another curve
    found a factor, isn't smooth, which the caller checks.

    Returns:
        bool: True if it did.
    """
    return AVX_ECM_ZERO_RESULT_PATTERN.search(output) is not None


# YAFU's report of its progress through the curves of ECM, which it rewrites in place as each batch finishes.
YAFU_ECM_CURVES_PATTERN = re.compile(r"ecm: (?P<curves>[0-9]+)/[0-9]+ curves")


# YAFU's progress on its AVX-ECM path, which runs stage 1 and, unless it leaves stage 2 to GMP-ECM, stage 2, giving a
# B2 of B1 if it does.
YAFU_AVX_ECM_PATTERN = re.compile(r"curves on C[0-9]+ @ B1=(?P<b1>[0-9]+), B2=(?P<b2>[0-9]+)")

# YAFU's progress on its GMP-ECM path, which gives B2 as GMP-ECM's default or as a number, abbreviated with a suffix.
YAFU_GMP_ECM_PATTERN = re.compile(r"curves on C[0-9]+, B1=[0-9]+[kMB]?, B2=(?P<b2>gmp-ecm default|[0-9]+[kMB]?)")

# The engines YAFU runs ECM's stages with.
AVX_ECM = "avx-ecm"
GMP_ECM = "gmp-ecm"

# The multiples YAFU abbreviates the bounds of GMP-ECM's runs by.
YAFU_BOUND_SUFFIXES: dict[str, int] = {"k": 10**3, "M": 10**6, "B": 10**9}


class EcmStages(NamedTuple):
    """How YAFU ran the stages of ECM, as its output reports them."""

    # The B2 of stage 2, or None if it is GMP-ECM's default or wasn't reported.
    b2: int | None

    # Whether stage 2 ran to GMP-ECM's default B2.
    default_b2: bool

    # The engine of each stage, or None if it wasn't reported.
    stage1_engine: str | None
    stage2_engine: str | None


def parse_yafu_ecm_stages(output: str) -> EcmStages:
    """Read the engine each stage of ECM ran with, and the B2 of stage 2, from YAFU's output.

    YAFU runs stage 1 with AVX-ECM where it can and with GMP-ECM otherwise. AVX-ECM runs stage 2 too, reporting the B2
    it chose, unless it leaves stage 2 to GMP-ECM, which reports its B2 only as its default where none was asked for.

    Returns:
        EcmStages: The engines and B2, None where YAFU didn't report them, as when yafu.ini silences it.
    """
    avx = list(YAFU_AVX_ECM_PATTERN.finditer(output))
    gmp = list(YAFU_GMP_ECM_PATTERN.finditer(output))

    if gmp:
        b2 = gmp[-1]["b2"]
        stage1_engine = AVX_ECM if avx else GMP_ECM

        if b2 == "gmp-ecm default":
            return EcmStages(b2=None, default_b2=True, stage1_engine=stage1_engine, stage2_engine=GMP_ECM)

        multiple = YAFU_BOUND_SUFFIXES.get(b2[-1], 1)

        return EcmStages(
            b2=int(b2.rstrip("kMB")) * multiple, default_b2=False, stage1_engine=stage1_engine, stage2_engine=GMP_ECM
        )

    if avx:
        b1, b2 = int(avx[-1]["b1"]), int(avx[-1]["b2"])

        if b2 > b1:
            return EcmStages(b2=b2, default_b2=False, stage1_engine=AVX_ECM, stage2_engine=AVX_ECM)

        # A B2 of B1 is a stage 2 left to GMP-ECM, which didn't report the B2 it ran to.
        return EcmStages(b2=None, default_b2=False, stage1_engine=AVX_ECM, stage2_engine=GMP_ECM)

    return EcmStages(b2=None, default_b2=False, stage1_engine=None, stage2_engine=None)


def parse_yafu_ecm_curves(output: str) -> int | None:
    """Read how many curves of ECM YAFU ran, which may be more than it was asked for, as AVX-ECM runs them in batches.

    Returns:
        int | None: The curves its last progress report gives, or None if it gave none.
    """
    curves = [int(match["curves"]) for match in YAFU_ECM_CURVES_PATTERN.finditer(output)]

    return curves[-1] if curves else None


# YAFU's report of its version, and of the GMP-ECM and GMP it was built with, which it prints only when verbose.
YAFU_VERSION_PATTERN = re.compile(r"^YAFU Version (?P<version>\S+)", re.MULTILINE)
YAFU_LIBRARIES_PATTERN = re.compile(
    r"^Using GMP-ECM (?P<ecm>[^,\s]+), Powered by (?P<library>GMP|MPIR) (?P<gmp>\S+)", re.MULTILINE
)


def parse_yafu_version(output: str) -> str | None:
    """Read YAFU's version, with those of the GMP-ECM and GMP (or MPIR) it was built with, from its verbose output.

    Returns:
        str | None: The version, such as "3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)", or None if it reported none.
    """
    if (version := YAFU_VERSION_PATTERN.search(output)) is None:
        return None

    if (libraries := YAFU_LIBRARIES_PATTERN.search(output)) is None:
        return version["version"]

    return f"{version['version']} (GMP-ECM {libraries['ecm']}, {libraries['library']} {libraries['gmp']})"


# YAFU's report of starting rho: its vectorized rho's polynomials, run at once, or its serial rho's first polynomial.
YAFU_VECTOR_RHO_PATTERN = re.compile(r"^rho: x\^2 \+ \{[0-9,]+\} \((?P<lanes>[0-9]+) lanes\)", re.MULTILINE)
YAFU_SERIAL_RHO_PATTERN = re.compile(r"^rho: x\^2 \+ [0-9]+, starting", re.MULTILINE)

# YAFU's report of starting P-1, and of running its vectorized P±1 instead of GMP-ECM's P-1: its bases, and the stage 2
# it continues them with, GMP-ECM's on some of them or its own FFT stage 2 on all, whose bound it reports.
YAFU_PM1_PATTERN = re.compile(r"^pm1: starting B1 = ", re.MULTILINE)
YAFU_VECTOR_PM1_PATTERN = re.compile(
    r"^pm1: using vec P\+/-1 with (?P<bases>[0-9]+) bases, "
    r"(?:GMP-ECM stage 2 on (?P<lanes>[0-9]+) lanes|(?P<fft>FFT stage 2 on all lanes))",
    re.MULTILINE,
)
YAFU_FFT_PM1_B2_PATTERN = re.compile(r"^pm1: FFT stage 2: B2 = (?P<b2>[0-9]+)", re.MULTILINE)

# YAFU's report of falling back from its FFT stage 2 to GMP-ECM's, which it runs on as many of the bases as it would
# without the FFT stage 2, by default YAFU_STAGE2_BASES, as it doesn't report how many.
YAFU_FFT_PM1_FALLBACK_PATTERN = re.compile(r"^pm1: FFT stage 2 unavailable for these parameters", re.MULTILINE)
YAFU_STAGE2_BASES = 2

# A composite of two primes p for rho, then P-1, to start on, to report how they run. Rho can't find p at this size,
# nor P-1, as p - 1 and p + 1 each have two prime factors above P-1's B1 or one above 10^15, so P-1 runs stage 2 in
# full, and reports its bound if it is its own. YAFU runs GMP-ECM's P-1 below 2^64 whatever its build, so it is above.
_PRETEST_PROBE = 10_000_000_000_000_000_087 * 100_000_000_000_000_000_129


def parse_yafu_rho_polynomials(output: str) -> int | None:
    """Read how many polynomials YAFU's rho runs from its report of starting.

    Returns:
        int | None: The polynomials, or None if YAFU didn't report starting rho.
    """
    if (vector := YAFU_VECTOR_RHO_PATTERN.search(output)) is not None:
        return int(vector["lanes"])

    return SERIAL_RHO_POLYNOMIALS if YAFU_SERIAL_RHO_PATTERN.search(output) else None


def parse_yafu_pm1(output: str) -> Pm1Method | None:
    """Read how YAFU runs P-1 from its report of starting it, run with factortool's bounds.

    GMP-ECM's stage 2, which the vectorized P±1 runs on some of its bases, goes to PP1_EFFECTIVE_B2 with those bounds.
    YAFU's own FFT stage 2 runs to a bound it chooses for each input, which is taken as the one it reports here, unless
    it falls back to GMP-ECM's.

    Returns:
        Pm1Method | None: How it runs, or None if YAFU didn't report starting P-1, or the bound of its FFT stage 2.
    """
    if (vector := YAFU_VECTOR_PM1_PATTERN.search(output)) is None:
        return GMP_ECM_PM1 if YAFU_PM1_PATTERN.search(output) else None

    bases = int(vector["bases"])

    if vector["fft"] is None:
        return Pm1Method(bases, int(vector["lanes"]), PP1_EFFECTIVE_B2)

    if YAFU_FFT_PM1_FALLBACK_PATTERN.search(output):
        return Pm1Method(bases, YAFU_STAGE2_BASES, PP1_EFFECTIVE_B2)

    if (fft := YAFU_FFT_PM1_B2_PATTERN.search(output)) is None:
        return None

    return Pm1Method(bases, bases, int(fft["b2"]))


class YafuBuild(NamedTuple):
    """What a build of YAFU reports of itself: its version, how many polynomials its rho runs, and how it runs P-1."""

    version: str | None = None
    rho_polynomials: int | None = None
    pm1: Pm1Method | None = None


# The CPU time probe_yafu's run of YAFU may use, in seconds: far more than the second or so rho and P-1 take on its
# number, as it has no costs to be limited by, but a bound all the same.
PROBE_CPU_LIMIT = 600.0


def probe_yafu(yafu: YafuPaths) -> YafuBuild:
    """Ask YAFU for its version, which it reports only when verbose, and run rho and P-1, to see how it runs them.

    The version tells runs apart, and builds of one version, or yafu.ini, may run rho with different numbers of
    polynomials, and P-1 as GMP-ECM's or YAFU's vectorized P±1. A failure, or a run past PROBE_CPU_LIMIT, is logged
    rather than raised, and doesn't count towards YAFU's failures, as what it reports is only recorded.

    Returns:
        YafuBuild: The version, as parse_yafu_version gives it, the polynomials, and how P-1 runs, each None if YAFU
            didn't report it.
    """
    # P-1 runs on what rho leaves, all of it.
    expression = f"pm1(rho({_PRETEST_PROBE}))"
    options = ["-v", "-rhomax", str(RHO_GCDS), "-B1pm1", str(PM1_B1), "-B2pm1", str(PM1_B2)]

    try:
        with get_work_dir(yafu.work, yafu.ini, YAFU_WORK_DIR_PREFIX) as work_dir, tool_cpu_limit(PROBE_CPU_LIMIT):
            # As in run_yafu, the expression is given both ways. YAFU only prints its banner with -v.
            result = run_tool(
                [str(yafu.binary), expression, *options],
                work_dir,
                1,
                stdin=f"{expression}\n",
                description="YAFU's build",
            )
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning("Unable to ask YAFU for its version and how it runs rho and P-1: {}", _describe_tool_failure(e))
        return YafuBuild()
    except ToolRunaway as e:
        logger.warning("Unable to ask YAFU for its version and how it runs rho and P-1: {}", e)
        return YafuBuild()

    if (version := parse_yafu_version(result.stdout)) is None:
        logger.warning("YAFU didn't report its version, which it doesn't if yafu.ini silences it")

    if (polynomials := parse_yafu_rho_polynomials(result.stdout)) is None:
        logger.warning(
            "YAFU didn't report the polynomials its rho runs, so it is taken to run what it last reported, or three"
        )

    if (pm1 := parse_yafu_pm1(result.stdout)) is None:
        logger.warning("YAFU didn't report how it runs P-1, so it is taken to run it as it last reported, or GMP-ECM's")

    return YafuBuild(version, polynomials, pm1)


# The revision CADO-NFS's programs report at the start of their output, such as "# (381dd22fd+) .../las ...".
CADO_NFS_REVISION_PATTERN = re.compile(r"# \((?P<revision>[^)\s]+)\) ")


def read_cado_nfs_revision(work_dir: Path) -> str | None:
    """Read the revision of CADO-NFS from the output its programs left in its working directory.

    CADO-NFS has no option that reports its version, but each of its programs gives its revision at the start of its
    output, which cado-nfs.py keeps as a file for each run of a program.

    Returns:
        str | None: The revision, or None if no program's output gives one.
    """
    for path in sorted(work_dir.glob("*.stdout.*")):
        try:
            with path.open(encoding="utf-8", errors="replace") as f:
                first_line = f.readline()
        except OSError:
            continue

        if (match := CADO_NFS_REVISION_PATTERN.match(first_line)) is not None:
            return match["revision"]

    return None


# CADO-NFS's log of the parameter file it chose for the number, which it names for the size it suits, such as
# params.c60. It is written to standard error.
CADO_NFS_PARAMETERS_PATTERN = re.compile(r"Using default parameter file .*?params\.(?P<set>c[0-9]+)\b")


def parse_cado_nfs_parameter_set(log: str) -> str | None:
    """Read the parameter set CADO-NFS chose for a number from its log.

    Returns:
        str | None: The parameter set, such as "c60", or None if it reported none.
    """
    match = CADO_NFS_PARAMETERS_PATTERN.search(log)

    return None if match is None else match["set"]


def run_yafu(  # ruff: ignore[too-many-parameters] (Each method passes its own expression and options)
    method: str,
    n: int,
    expression: str,
    threads: int,
    yafu: YafuPaths,
    *options: str,
    must_split: bool = False,
    check_tool: Callable[[str], str | None] | None = None,
) -> ToolResult:
    """Evaluate an expression that factors a number using YAFU, allowing it to use the given number of threads.

    The factors are checked before they are returned, and then the output, by check_tool if it is given, which returns
    a message describing what is wrong with it, or None if nothing is. A problem check_tool finds says that YAFU isn't
    set up to run the method, so it counts towards the failures that end factoring, as a failure of YAFU does.

    Returns:
        ToolResult: The sorted factors, the execution time in seconds and YAFU's output.

    Raises:
        ToolFailure: If YAFU cannot be started, exits with an error, doesn't return a usable factorization, or
            check_tool finds a problem with its output.
        YafuError: If the method has now failed too many times in a row.
    """
    cmd = [str(yafu.binary), expression, *options]
    start_time = time.perf_counter_ns()

    try:
        with get_work_dir(yafu.work, yafu.ini, YAFU_WORK_DIR_PREFIX) as work_dir:
            # YAFU ignores the expression on the command line whenever standard input isn't a terminal, except on
            # Windows, where it doesn't recognize a pipe. Providing both covers either case.
            description = f"{method} on {format_number(n)}"
            result = run_tool(cmd, work_dir, threads, stdin=f"{expression}\n", description=description)
    except (OSError, subprocess.CalledProcessError) as e:
        tool_failures.failed(YafuError, method, f"YAFU failed for {expression}: {_describe_tool_failure(e)}")

    execution_time = (time.perf_counter_ns() - start_time) / 1_000_000_000.0
    factors = parse_yafu_factors(result.stdout)

    if (problem := _check_factors(n, factors, must_split=must_split)) is not None:
        tool_failures.failed(YafuError, method, f"YAFU failed for {expression}: {problem}")

    if check_tool is not None and (problem := check_tool(result.stdout)) is not None:
        tool_failures.failed(YafuError, method, f"YAFU failed for {expression}: {problem}")

    tool_failures.succeeded(method)

    return ToolResult(factors, execution_time, result.stdout, result.cpu_time)


def run_cado_nfs(method: str, n: int, threads: int, cado_nfs_path: Path, work_path: Path) -> ToolResult:
    """Factor a number using CADO-NFS, allowing it to use the given number of threads.

    The factors are checked before they are returned.

    Returns:
        ToolResult: The sorted factors, the execution time in seconds, CADO-NFS's output, the CPU time it used, its
            revision and the parameter file it chose.

    Raises:
        ToolFailure: If CADO-NFS cannot be started, exits with an error or doesn't return a usable factorization.
        CadoNfsError: If CADO-NFS has now failed too many times in a row.
    """
    start_time = time.perf_counter_ns()

    try:
        with get_work_dir(work_path, None, CADO_NFS_WORK_DIR_PREFIX) as work_dir:
            # CADO-NFS requires an absolute path to its working directory. Its parameter files give its server a
            # fixed port, which would stop a second CADO-NFS from running at the same time; port 0 lets it pick one.
            # Parameters must directly follow the number, as CADO-NFS takes them together as one list of arguments.
            # Left to itself, it splits its threads among clients of two threads each, so that an odd number of
            # threads sieves on one more, taking a CPU the job wasn't given. A client of one thread for each uses
            # exactly them; one client of all of them would select polynomials on only a few, as it splits its threads
            # among the few leading coefficients of each workunit.
            cmd = [
                str(cado_nfs_path.absolute()),
                str(n),
                "server.port=0",
                "--client-threads",
                "1",
                "-t",
                str(threads),
                "--workdir",
                str(work_dir.absolute()),
            ]
            result = run_tool(
                cmd, work_dir, threads, description=f"{method} on {format_number(n)}", detached_helpers=True
            )
            version = read_cado_nfs_revision(work_dir)
            parameter_set = parse_cado_nfs_parameter_set(result.stderr)
    except (OSError, subprocess.CalledProcessError) as e:
        tool_failures.failed(
            CadoNfsError, method, f"CADO-NFS failed for {format_number(n, truncate=False)}: {_describe_tool_failure(e)}"
        )

    execution_time = (time.perf_counter_ns() - start_time) / 1_000_000_000.0

    try:
        factors = sorted(map(int, result.stdout.split()))
    except ValueError:
        tool_failures.failed(
            CadoNfsError,
            method,
            f"CADO-NFS failed for {format_number(n, truncate=False)}: its output could not be understood",
        )

    if (problem := _check_factors(n, factors, must_split=True)) is not None:
        tool_failures.failed(CadoNfsError, method, f"CADO-NFS failed for {format_number(n, truncate=False)}: {problem}")

    tool_failures.succeeded(method)

    return ToolResult(factors, execution_time, result.stdout, result.cpu_time, version, parameter_set)
