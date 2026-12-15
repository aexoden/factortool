# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Run a tool whose helpers leave its process tree, and kill and reap them once it ends.

This is run as a script on Linux, with the tool's command as its arguments, by run_tool, for tools such as CADO-NFS,
whose workers daemonize, leaving the tool's process tree and process group. As a child subreaper, it becomes the parent
of any process the tool orphans, so that the workers can be killed with the tool, and so that once it has reaped them,
their CPU time is part of its own, as its parent's wait4 gives it.

It exits with the tool's exit status, or 128 plus the number of the signal that killed it, as a shell gives it, once the
tool has ended and every process left behind has been killed and reaped. SIGTERM kills the tool's process group, and
then everything it leaves behind. The tool runs in a process group of its own, so that it can be killed without killing
this.

It uses only the standard library, and is run in isolated mode, so as not to depend on factortool's environment. It is
imported, but never run, on other POSIX platforms, which lack some of what it uses. It isn't imported on Windows, which
lacks most of it, and asserts so, as that ends mypy's check of it there.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import sys

from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

if TYPE_CHECKING:
    from types import FrameType

# mypy checks no more of the module on Windows only after a top-level assert, as no if statement would end it.
assert sys.platform != "win32", "the reaper runs only on POSIX platforms"  # ruff: ignore[assert] (See the comment above)

# The prctl option that makes a process the parent of every descendant orphaned below it.
PR_SET_CHILD_SUBREAPER = 36

# The exit status when the tool can't be started, as a shell gives for a command it can't find or run.
CANNOT_START = 127

# The exit status of a process ended by a signal, less the signal's number, as a shell gives it.
SIGNALED_STATUS = 128


def become_subreaper() -> None:
    """Make this process the parent of every process orphaned below it, rather than init.

    Raises:
        OSError: If the kernel refuses.
    """
    libc = ctypes.CDLL(None, use_errno=True)

    if cast("int", libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)) != 0:
        errno = ctypes.get_errno()
        msg = f"Unable to become a child subreaper, to collect the tool's detached helpers: {os.strerror(errno)}"
        raise OSError(errno, msg)


def children(proc: Path | None = None) -> list[int]:
    """Give the children of this process, running or not yet reaped.

    Args:
        proc: Where the processes' information is, or None for /proc.

    Returns:
        list[int]: Their process ids.
    """
    pids: list[int] = []
    parent = str(os.getpid())

    for path in (proc or Path("/proc")).glob("[0-9]*/stat"):
        try:
            stat = path.read_text(encoding="ascii", errors="replace")
        except OSError:
            # The process has gone.
            continue

        # The fields after the command name, which is in parentheses and may contain anything, start with the state and
        # the parent's process id.
        fields = stat.rpartition(")")[2].split()

        if len(fields) > 1 and fields[1] == parent:
            pids.append(int(path.parent.name))

    return pids


def kill(pid: int) -> None:
    """Kill a child, along with its process group if it leads one.

    Neither id can be reused while the child is unreaped, so neither can name another process. A child that has
    already exited, or that can't be killed, as one running a setuid program, is left alone.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGKILL)


def next_exited() -> int | None:
    """Wait for a child to exit, without reaping it.

    Returns:
        int | None: Its process id, or None if there are no children left.
    """
    try:
        exited = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT)
    except ChildProcessError:
        return None

    # Only a wait that doesn't block gives no process.
    return None if exited is None else exited.si_pid


def exit_status(status: int) -> int:
    """Give the exit status for a wait status: the process's own, or 128 plus the signal that killed it.

    Returns:
        int: The exit status.
    """
    code = os.waitstatus_to_exitcode(status)

    return SIGNALED_STATUS - code if code < 0 else code


class Reaper:
    """The tool this script runs, and its state, which SIGTERM reads."""

    def __init__(self) -> None:
        """Initialize the state, before the tool has started."""
        # The tool's process id, once it has started.
        self.tool: int | None = None

        # Its wait status, once it has been reaped.
        self.status: int | None = None

        # Whether SIGTERM has arrived.
        self.terminated: bool = False

    def terminate(self, _signum: int, _frame: FrameType | None) -> None:
        """Kill the tool, which the loop in reap follows by killing everything it left behind."""
        self.terminated = True

        # Once the tool has been reaped, its id may name another process.
        if self.tool is not None and self.status is None:
            kill(self.tool)

    def start(self, cmd: list[str]) -> None:
        """Start the tool, having become a subreaper.

        Raises:
            OSError: If the tool could not be started, or this couldn't become a subreaper.
        """
        _ = signal.signal(signal.SIGTERM, self.terminate)
        become_subreaper()

        # A signal handler is reset in the tool, as it starts a new program, but an ignored signal isn't. Python ignores
        # these at start-up, and subprocess restores them, as this does.
        self.tool = os.posix_spawnp(cmd[0], cmd, os.environ, setpgroup=0, setsigdef=(signal.SIGPIPE, signal.SIGXFSZ))

        # SIGTERM arrived while the tool was being started.
        if self.terminated:
            kill(self.tool)

    def reap(self) -> int:
        """Wait for the tool to end, and then kill and reap every process it left behind.

        Returns:
            int: The tool's wait status.

        Raises:
            RuntimeError: If the tool was never reaped, which shouldn't happen.
        """
        while (pid := next_exited()) is not None:
            # SIGTERM is held off until the tool's status is set, as its id may be reused once it is reaped. Only the
            # reaping is guarded, as a wait that blocks with SIGTERM held off would delay it until a child exits.
            _ = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            _, wait_status = os.waitpid(pid, 0)

            if pid == self.tool:
                self.status = wait_status

            _ = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})

            # Once the tool has ended, nothing it left behind has anything left to do for it. Killing a process may
            # orphan more, which are killed in turn.
            if self.status is not None:
                for child in children():
                    kill(child)

        if self.status is None:
            msg = "the tool was never reaped"
            raise RuntimeError(msg)

        return self.status

    def abandon(self) -> None:
        """Kill the tool, if it hasn't been reaped, and every other child, before this exits unexpectedly."""
        if self.tool is not None and self.status is None:
            kill(self.tool)

        for child in children():
            kill(child)


def main() -> NoReturn:
    """Run the command given as this script's arguments, and exit as it did."""
    cmd = sys.argv[1:]
    reaper = Reaper()

    try:
        reaper.start(cmd)
    except OSError as e:
        _ = sys.stderr.write(f"Unable to run {cmd[0] if cmd else 'nothing'}: {e.strerror or e}\n")
        sys.exit(CANNOT_START)

    try:
        status = reaper.reap()
    except BaseException:
        # Whatever went wrong, the tool and its helpers aren't left running unwatched.
        reaper.abandon()
        raise

    sys.exit(exit_status(status))


if __name__ == "__main__":
    main()
