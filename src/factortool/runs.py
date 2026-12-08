# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The record of each run of a factoring method, kept in the state database."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import platform
import subprocess  # ruff: ignore[suspicious-subprocess-import] (It runs sysctl, a fixed system tool)
import sys
import threading
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Collection, Generator

    from factortool.database import StateDatabase
    from factortool.jobs import RunLayout
    from factortool.progress import EcmWork

from loguru import logger

from factortool.database import DatabaseError, encode_factors
from factortool.interrupt import Interrupted
from factortool.jobs import watch_run
from factortool.tools import ToolDeadlineExceeded, ToolError, ToolFailure

# How a run ended: it split the composite, found no factor, failed, or was abandoned before it finished.
RunOutcome = Literal["split", "no_factor", "tool_failure", "abandoned"]


# How long to wait for macOS to name the CPU, in seconds.
SYSCTL_TIMEOUT = 10.0


def cpu_model() -> str | None:
    """Name the model of the CPU, as the operating system reports it.

    Returns:
        str | None: The model name, or None if it isn't known.
    """
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")

            if key.strip() == "model name":
                return value.strip()
    except OSError:
        pass

    # On macOS, platform.processor() names only the architecture.
    if sys.platform == "darwin":
        try:
            brand = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=SYSCTL_TIMEOUT,
            ).stdout.strip()
        except OSError, subprocess.SubprocessError:
            brand = ""

        if brand:
            return brand

    return platform.processor() or None


def format_cpu_set(cpus: Collection[int]) -> str:
    """Format a set of CPUs as ranges, such as "0-7,16-23".

    Returns:
        str: The CPUs, in ascending order.
    """
    ranges: list[str] = []
    ordered = sorted(cpus)
    start = 0

    for i, cpu in enumerate(ordered):
        if i + 1 == len(ordered) or ordered[i + 1] != cpu + 1:
            first = ordered[start]
            ranges.append(str(first) if first == cpu else f"{first}-{cpu}")
            start = i + 1

    return ",".join(ranges)


def cpu_set() -> str | None:
    """Describe the CPUs this process may run on.

    Returns:
        str | None: The CPUs, or None where the operating system doesn't say.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None

    return format_cpu_set(os.sched_getaffinity(0))


@dataclass(frozen=True, kw_only=True)
class SessionInfo:
    """What a factoring session fetches and the YAFU it runs, recorded with its runs."""

    backend: str
    factoring_mode: str
    min_digits: int | None = None
    max_digits: int | None = None
    skip_count: int | None = None
    sequential: bool | None = None
    yafu_version: str | None = None


def start_session(database: StateDatabase, info: SessionInfo) -> int:
    """Record the start of a factoring session, along with the machine it runs on.

    Returns:
        int: The session's id, which its runs refer to.

    Raises:
        DatabaseError: If the session cannot be recorded.
    """
    # The machine is described before the transaction, which holds up every other write while it is open.
    model, cpus = cpu_model(), cpu_set()

    with database.transaction() as db:
        # An INSERT always gives the new row's id.
        return cast(
            "int",
            db.execute(
                "INSERT INTO sessions (started_at, backend, factoring_mode, min_digits, max_digits, skip_count, "
                "sequential, cpu_model, cpu_set, yafu_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    info.backend,
                    info.factoring_mode,
                    info.min_digits,
                    info.max_digits,
                    info.skip_count,
                    None if info.sequential is None else int(info.sequential),
                    model,
                    cpus,
                    info.yafu_version,
                ),
            ).lastrowid,
        )


@dataclass(kw_only=True)
class RunEntry:
    """A run of a factoring method on a composite, filled in as it goes."""

    method: str
    n: int
    threads: int
    started_at: float = field(default_factory=time.time)
    start: float = field(default_factory=time.monotonic)
    wall_time: float | None = None
    cpu_time: float | None = None
    outcome: RunOutcome | None = None
    factors: list[int] = field(default_factory=list[int])
    ecm_work: EcmWork | None = None
    layout: RunLayout | None = None

    # The parameters the run was given, where factortool chooses them, and the parameter set the tool chose for itself,
    # where it reports one.
    parameters: dict[str, int] | None = None
    parameter_set: str | None = None

    # Whether it is tuning's check of ECM's estimate, a level run as factortool runs it.
    ecm_check: bool = False

    def finish(
        self, factors: list[int], wall_time: float, cpu_time: float | None, ecm_work: EcmWork | None = None
    ) -> None:
        """Record what a run that finished found, how long it took and the CPU time it used, if known."""
        self.factors = factors
        self.wall_time = wall_time
        self.cpu_time = cpu_time
        self.ecm_work = ecm_work
        self.outcome = "split" if len(factors) > 1 else "no_factor"


class RunLog:
    """Records the runs of a session, from any thread.

    A run that cannot be recorded is logged rather than raised, as losing the record doesn't affect the factoring.
    """

    def __init__(self, database: StateDatabase, session_id: int, *, tuning: bool = False) -> None:
        """Initialize the log for a session, whose runs are tuning runs if it is tuning."""
        self._database: StateDatabase = database
        self._session_id: int = session_id
        self._tuning: bool = tuning
        self._lock: threading.Lock = threading.Lock()
        self._failed: bool = False

        # The composites that inherited the work on one that factortool's own work split.
        self._inherited: set[int] = set()

    @property
    def session_id(self) -> int:
        """The id of the session the runs belong to."""
        return self._session_id

    def raise_if_failed(self) -> None:
        """Report a failure to record any run, as the factors it found may be recorded nowhere else.

        Raises:
            DatabaseError: If a run could not be recorded.
        """
        with self._lock:
            if self._failed:
                msg = "some runs, and the factors they found, could not be recorded"
                raise DatabaseError(msg)

    def note_inherited(self, n: int) -> None:
        """Note that a composite is a factor of one that factortool's own work split, so its runs aren't fresh."""
        with self._lock:
            self._inherited.add(n)

    def _fresh(self, n: int) -> bool | None:
        """Whether a run's composite came to factortool as it is, or None for a tuning run.

        Returns:
            bool | None: Whether it is fresh.
        """
        if self._tuning:
            return None

        with self._lock:
            return n not in self._inherited

    def record_cado_nfs_version(self, version: str) -> None:
        """Record the revision of CADO-NFS the session runs, which it reports only once it has run.

        The first revision recorded is kept.
        """
        try:
            with self._database.transaction() as db:
                _ = db.execute(
                    "UPDATE sessions SET cado_nfs_version = ? WHERE id = ? AND cado_nfs_version IS NULL",
                    (version, self._session_id),
                )
        except OSError as e:
            # Only the revision is lost, which doesn't affect the factoring or the runs' records.
            logger.warning("Failed to record the revision of CADO-NFS in {}: {}", self._database.path, e)

    def record(self, entry: RunEntry) -> None:
        """Record a run, along with the factors it found if it split its composite."""
        work = entry.ecm_work
        layout = entry.layout
        fresh = self._fresh(entry.n)

        try:
            with self._database.transaction() as db:
                run_id = db.execute(
                    "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, cpu_time, threads, cpus, "
                    "concurrent_jobs, tuning, outcome, ecm_b1, ecm_b2, ecm_curves, ecm_stage1_engine, "
                    "ecm_stage2_engine, parameters, parameter_set, fresh, ecm_check) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        self._session_id,
                        entry.method,
                        str(entry.n),
                        len(str(entry.n)),
                        entry.started_at,
                        entry.wall_time,
                        entry.cpu_time,
                        entry.threads,
                        None if layout is None else layout.cpus,
                        None if layout is None else layout.concurrent_jobs,
                        int(self._tuning),
                        entry.outcome,
                        None if work is None else work.b1,
                        None if work is None else work.b2,
                        None if work is None else work.curves,
                        None if work is None else work.stage1_engine,
                        None if work is None else work.stage2_engine,
                        None if entry.parameters is None else json.dumps(entry.parameters, sort_keys=True),
                        entry.parameter_set,
                        None if fresh is None else int(fresh),
                        int(self._tuning and entry.ecm_check),
                    ),
                ).lastrowid
                _ = db.executemany(
                    "INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (?, ?, ?)",
                    [(run_id, f, m) for f, m in encode_factors(entry.factors)] if entry.outcome == "split" else [],
                )
        except OSError as e:
            with self._lock:
                if not self._failed:
                    logger.error("Failed to record runs in {}: {}", self._database.path, e)
                    self._failed = True


@contextlib.contextmanager
def logged_run(runs: RunLog | None, method: str, n: int, threads: int) -> Generator[RunEntry]:
    """Record a run of a method on a composite once it ends, however it ends.

    The block calls finish on the entry once the run has finished. A run that raises a tool failure is recorded as
    one, and a run that is interrupted or reaches its deadline as abandoned, with the time it ran for. Any other
    exception, which is a bug rather than a run, leaves no record. A run made by a job is recorded with its layout: the
    CPUs the job held and the most jobs running at once while it ran.

    Yields:
        RunEntry: The run, to finish.

    Raises:
        ToolFailure: If the run failed.
        ToolError: If the run failed, and its tool has failed too many times in a row.
        Interrupted: If the run was abandoned.
        ToolDeadlineExceeded: If the run was killed at its deadline.
    """
    entry = RunEntry(method=method, n=n, threads=threads)

    with watch_run() as layout:
        try:
            yield entry
        except ToolFailure, ToolError:
            entry.outcome = "tool_failure"
            raise
        except Interrupted, ToolDeadlineExceeded:
            entry.outcome = "abandoned"
            raise
        finally:
            if runs is not None and entry.outcome is not None:
                if entry.wall_time is None:
                    entry.wall_time = time.monotonic() - entry.start

                # The layout is taken as the run ends, as jobs started while the record waits for the database
                # didn't run alongside it.
                entry.layout = None if layout is None else dataclasses.replace(layout)
                runs.record(entry)
