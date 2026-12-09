# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Preparing the helper processes that work beside a command's timed runs: refitting, assessing and choosing."""

from __future__ import annotations

import ctypes
import multiprocessing
import multiprocessing.process
import os
import signal
import sys
import threading

from typing import cast

from loguru import logger


def leave_signals_to_parent() -> None:
    """Ignore the signals that end the command, sent to its whole process group, which the command itself handles.

    The command ends the process when it has finished with it, and the process ends itself if the command dies
    (end_with_parent).
    """
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)
    _ = signal.signal(signal.SIGTERM, signal.SIG_IGN)

    if sys.platform != "win32":  # pragma: no branch (Windows has no SIGHUP)
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)


# The prctl option that has the kernel send a process a signal once its parent dies.
PR_SET_PDEATHSIG = 1


def end_with_parent() -> None:
    """Have this process end once the process that started it does, however that ends, even by SIGKILL.

    On Linux, the kernel kills it as its parent dies. Elsewhere, and in case that can't be arranged, a thread waits for
    the parent to end and then ends the process.
    """
    if sys.platform == "linux":
        try:
            failed = cast("int", ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)) != 0
            error = os.strerror(ctypes.get_errno()) if failed else None
        except (OSError, AttributeError) as e:
            error = str(e)

        if error is not None:
            logger.debug("Unable to have the helper process {} end with its parent: {}", os.getpid(), error)

    if (parent := multiprocessing.parent_process()) is not None:
        threading.Thread(target=_exit_after, args=(parent,), daemon=True).start()


def _exit_after(parent: multiprocessing.process.BaseProcess) -> None:
    """Wait for a process to end, and then end this one at once."""
    parent.join()
    os._exit(1)


# The niceness that gives a process the least of the CPUs on POSIX systems.
LOWEST_NICENESS = 19

if sys.platform == "win32":
    from ctypes import wintypes

    # The priority class of a process that runs only when the CPUs would otherwise be idle, and of one that runs after
    # those of the normal class.
    IDLE_PRIORITY_CLASS = 0x00000040
    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

    def _lower_process_priority(*, idle: bool = True) -> None:
        """Give this process the idle priority class, or if not idle, the below normal class.

        Raises:
            WinError: If its priority class couldn't be set.
        """
        priority_class = IDLE_PRIORITY_CLASS if idle else BELOW_NORMAL_PRIORITY_CLASS
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL

        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), priority_class):
            raise ctypes.WinError(ctypes.get_last_error())

else:

    def _lower_process_priority(*, idle: bool = True) -> None:
        """Make this process as nice as can be, and if idle, on Linux, run it only when a CPU would otherwise be idle.

        Raises:
            OSError: If its niceness couldn't be set.
        """
        try:
            if idle and sys.platform == "linux":
                os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
        except OSError as e:
            logger.debug("Unable to give the helper process {} the idle policy: {}", os.getpid(), e)

        # The niceness is set, not added to (os.nice): a process that starts below zero would end up short of it.
        os.setpriority(os.PRIO_PROCESS, 0, LOWEST_NICENESS)


def lower_priority(*, idle: bool = True) -> None:
    """Give this process the lowest priority there is, so that every other process, the tools included, comes first.

    Where its priority can't be lowered, it is left as it is.

    Args:
        idle: Whether it runs only when a CPU would otherwise be idle, where that can be arranged, which may starve it
            for as long as the command's runs hold every CPU. If not, it is only as nice as can be.
    """
    try:
        _lower_process_priority(idle=idle)
    except (OSError, AttributeError) as e:
        logger.debug("Unable to lower the priority of the helper process {}: {}", os.getpid(), e)


def start_worker() -> None:
    """Prepare a process that works for a command beside its timed runs, as a ProcessPoolExecutor's initializer.

    It leaves the signals that end the command to the command, ends with it, and takes the lowest priority, as a second
    line of defence: the command keeps a CPU free for it while it works (tune.main.Tuner, and a continuous run's
    refills).
    """
    leave_signals_to_parent()
    end_with_parent()
    lower_priority()
