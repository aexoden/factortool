# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""The tune command, which measures the cost of each factoring step on generated composites."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import itertools
import math
import os
import random
import signal
import sys
import threading
import time

from collections import Counter, defaultdict
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import contextlib

    from collections.abc import Collection, Sequence
    from pathlib import Path

    from factortool.config import Config

import click

from loguru import logger

from factortool.arguments import CONTEXT_SETTINGS, CommaSeparated, ConfigArguments, config_options, parse_command
from factortool.benchmark.composites import balanced_semiprime
from factortool.cli.main import validate_tools
from factortool.config import load_config
from factortool.costs import (
    CONTENDED_MIN_TIME,
    CONTENDED_SERIAL_SHARE,
    CONTENDED_SHARE,
    ECM_STARTUP_B1,
    Step,
    Versions,
    latest_cado_nfs_version,
    load_tuning_runs,
)
from factortool.database import DatabaseError, StateDatabase, UnusableDatabaseError
from factortool.exit_status import ExitStatus
from factortool.interrupt import Interrupted, InterruptState
from factortool.jobs import CpuPool, limit_threads
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.model import FactoringModel
from factortool.number import run_ecm, run_nfs_cado, run_tf, run_yafu_method
from factortool.runs import RunLog, SessionInfo, cpu_model, start_session
from factortool.tools import ToolError, ToolFailure, abandon_tools, yafu_version
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    METHOD_NAMES,
    TUNE_METHODS,
    Assessment,
    Candidate,
    Planner,
    Sample,
    Setup,
    SizeSummary,
    StallGuard,
    TuneMethod,
    TuningRuns,
    assess,
    simulate,
)
from factortool.util import format_count, remove_stale_work_dirs, setup_logger

# The smallest size tuned, below which every step takes next to no time.
MIN_TUNE_DIGITS = 20

# Contended runs at least this many seconds long are each warned about, and shorter ones, which may be many when
# other work competes for the CPUs, only once for each method as the first is found, and counted at the end.
CONTENDED_WARN_TIME = 1.0

# A run expected to take at least this many seconds is logged with its estimate as it starts.
LONG_RUN_TIME = 180.0


@dataclass(frozen=True, kw_only=True)
class Arguments(ConfigArguments):
    """Arguments of the tune command."""

    min_digits: int
    max_digits: int
    methods: tuple[TuneMethod, ...] | None
    time_limit: float | None
    precision: float
    plan: bool = False


COMMAND = click.Command(
    "tune",
    help=(
        "Measure how long each factoring step takes over a range of sizes, on generated balanced semiprimes, until "
        "the expected cost of factoring a composite of each size is known closely. The runs are recorded in the state "
        "database, so a run repeated or interrupted carries on where it left off."
    ),
    context_settings=CONTEXT_SETTINGS,
    params=[
        click.Option(
            ["--min-digits"], type=click.IntRange(min=MIN_TUNE_DIGITS), required=True, help="Smallest size to tune"
        ),
        click.Option(
            ["--max-digits"],
            type=click.IntRange(min=MIN_TUNE_DIGITS),
            required=True,
            help="Largest size to tune, which may be the smallest",
        ),
        click.Option(
            ["--methods"],
            type=CommaSeparated(click.Choice(TUNE_METHODS)),
            show_default="every method the configuration enables",
            help="Methods to run",
        ),
        click.Option(
            ["--precision"],
            type=click.FloatRange(min=0, max=100, min_open=True, max_open=True),
            default=DEFAULT_PRECISION * 100,
            show_default=True,
            help="How closely each size's expected cost must be known, as a percentage of it, at 95% confidence",
        ),
        click.Option(
            ["--time-limit"],
            type=click.FloatRange(min=0, min_open=True),
            help="Seconds after which no more runs are started; none is started that is expected to end after it",
        ),
        click.Option(
            ["--plan"],
            is_flag=True,
            help="List the runs tuning would make, as forecast from the costs measured so far, and run none",
        ),
        *config_options("Number of CPUs to tune on (overrides max_threads in config)"),
    ],
)


def parse_arguments(args: Sequence[str] | None = None) -> Arguments:
    """Parse the tune command's arguments, exiting if they are invalid or the help was asked for.

    Returns:
        Arguments: The parsed arguments.
    """
    return parse_command(COMMAND, Arguments, args)


def configured_methods(config: Config) -> tuple[TuneMethod, ...]:
    """Give the methods factortool runs with the configuration, which are tuned unless --methods says otherwise.

    Returns:
        tuple[TuneMethod, ...]: The methods.
    """
    enabled = {"nfs_yafu": config.use_nfs_yafu, "nfs_cado": config.use_nfs_cado}

    return tuple(method for method in TUNE_METHODS if enabled.get(method, True))


def validate_arguments(args: Arguments, config: Config) -> None:
    """Reject a range whose largest size is below its smallest, and methods the configuration doesn't enable."""
    if args.max_digits < args.min_digits:
        logger.error("--max-digits ({}) must not be below --min-digits ({})", args.max_digits, args.min_digits)
        sys.exit(ExitStatus.INVALID_INPUT)

    if disabled := [method for method in args.methods or () if method not in configured_methods(config)]:
        logger.error(
            "{} must be enabled in the configuration to be tuned", ", ".join(METHOD_NAMES[x] for x in disabled)
        )
        sys.exit(ExitStatus.INVALID_INPUT)

    if config.max_threads > (available := os.process_cpu_count() or 1):
        logger.warning(
            "Tuning on {}, but only {} available, so the jobs will contend for them",
            format_count(config.max_threads, "CPU"),
            format_count(available, "CPU is", "CPUs are"),
        )


def tuning_setup(args: Arguments, config: Config) -> Setup:
    """Give what a tuning session measures, on the CPUs the configuration (or --max-threads) gives tuning.

    Returns:
        Setup: The setup.
    """
    return Setup(
        args.min_digits,
        args.max_digits,
        frozenset(args.methods or configured_methods(config)),
        config.max_threads,
        args.precision / 100,
    )


def composite(digits: int, index: int) -> int:
    """Generate one of the composites of a size, a different one for each index.

    Returns:
        int: The composite, a balanced semiprime.
    """
    # ruff: ignore[suspicious-non-cryptographic-random-usage] (The composites needn't be unpredictable)
    return balanced_semiprime(digits, random.Random(f"tune:{digits}:{index}"))


def load_tuning(database: StateDatabase, versions: Versions) -> TuningRuns:
    """Read what tuning's runs on the given CPU with the given tools show beyond their costs (TuningRuns).

    A pair is two runs of a final method on the same composite on different thread counts.

    Returns:
        TuningRuns: What they show.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    made: defaultdict[Step, list[int]] = defaultdict(list)
    split: defaultdict[Step, list[int]] = defaultdict(list)

    for run in load_tuning_runs(database, versions):
        made[run.step].append(run.digits)

        if run.stopped:
            split[run.step].append(run.digits)

    with database.transaction() as db:
        rows = cast(
            "list[tuple[str, str, int, int, str | None, str | None]]",
            db.execute(
                "SELECT runs.method, runs.n, runs.digits, runs.threads, sessions.yafu_version, "
                "sessions.cado_nfs_version FROM runs JOIN sessions ON sessions.id = runs.session_id "
                "WHERE runs.tuning = 1 AND runs.outcome IN ('split', 'no_factor') AND sessions.cpu_model IS ? "
                "AND runs.method IN ('siqs', 'nfs_yafu', 'nfs_cado') ORDER BY runs.id",
                (versions.cpu_model,),
            ).fetchall(),
        )

    threads: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
    sizes: dict[tuple[str, str], int] = {}

    for method, n, digits, count, yafu, cado_nfs in rows:
        version, expected = (cado_nfs, versions.cado_nfs) if method == "nfs_cado" else (yafu, versions.yafu)

        if version is not None and version == expected:
            threads[method, n].add(count)
            sizes[method, n] = digits

    pairs: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)

    for (method, n), counts in threads.items():
        ordered = sorted(counts)
        pairs[method].extend((sizes[method, n], a, b) for a, b in itertools.combinations(ordered, 2))

    return TuningRuns(dict(made), dict(split), dict(pairs))


# The database each refitting process reads, opened once.
_refit_databases: dict[Path, StateDatabase] = {}


def refit(path: Path, versions: Versions, production: Config, setup: Setup) -> Assessment:
    """Fit the costs from every run made on the given CPU with the given YAFU and the latest CADO-NFS, and assess them.

    The model is production's, from tuning's and production's runs alike, and sizes final methods' jobs with the
    production configuration's CPUs and job limit.

    Args:
        path: The state database.
        versions: The CPU and YAFU whose runs are fitted.
        production: The configuration production runs with.
        setup: What tuning measures.

    Returns:
        Assessment: The assessment.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    if (database := _refit_databases.get(path)) is None:
        database = _refit_databases[path] = StateDatabase(path)

    versions = dataclasses.replace(versions, cado_nfs=latest_cado_nfs_version(database))
    model = FactoringModel.load(production, database, versions, job_limit=production.job_limit)

    return assess(model, setup, load_tuning(database, versions))


def close_refit_database(path: Path) -> None:
    """Close the database a refit in this process opened, if any."""
    if (database := _refit_databases.pop(path, None)) is not None:
        database.close()


def _leave_signals_to_parent() -> None:
    """Ignore the signals a terminal sends its whole process group, which tuning itself handles."""
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)

    if sys.platform != "win32":  # pragma: no branch (Windows has no SIGHUP)
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)


class RefitError(Exception):
    """The costs couldn't be refitted in a process of their own."""


class Tuner:
    """Makes the runs the planner chooses, as many at once as the CPUs allow, until every size is settled.

    The costs are refitted and assessed in a process of their own: a run's time is measured in the thread that waits
    for its tool, and refitting in this process would hold the interpreter's lock, delaying the thread, and so add to
    short runs' times.
    """

    def __init__(  # ruff: ignore[too-many-arguments] (What a tuning session works with)
        self,
        args: Arguments,
        config: Config,
        *,
        production: Config | None = None,
        database: StateDatabase,
        runs: RunLog,
        versions: Versions,
        interrupts: InterruptState,
    ) -> None:
        """Initialize the tuner for a session.

        Args:
            args: The arguments.
            config: The configuration tuning runs with, whose max_threads is tuning's CPUs.
            production: The configuration production runs with, which sizes final methods' runs, by default tuning's.
            database: The state database.
            runs: The log the runs are recorded in.
            versions: The CPU and YAFU whose runs are fitted.
            interrupts: The interrupt state.
        """
        self._args: Arguments = args
        self._config: Config = config
        self._production: Config = production or config
        self._database: StateDatabase = database
        self._runs: RunLog = runs
        self._versions: Versions = versions
        self._interrupts: InterruptState = interrupts
        self._pool: CpuPool = CpuPool(config.max_threads)
        self.setup: Setup = tuning_setup(args, config)

        self._lock: threading.Lock = threading.Lock()
        self._next_index: dict[int, int] = {}
        self._start: float = time.monotonic()
        self._running: dict[concurrent.futures.Future[None], Candidate] = {}
        self._tool_error: ToolError | None = None
        self._interrupted: bool = False
        self._unversioned: bool = False
        self._timed_out: bool = False
        self._last_checked: int = 0

        # The contended runs shorter than CONTENDED_WARN_TIME found so far, by method, which are warned about together.
        self._short_contended: Counter[str] = Counter()

        self._fitter: concurrent.futures.ProcessPoolExecutor | None = None

        self.assessment: Assessment | None = None

        # The runs that ended since the assessment's refit began, which count as being made until the next, and those
        # of them the refit running began after.
        self._unassessed: list[Sample] = []
        self._submitted: int = 0

        # The terms runs don't narrow, given up on.
        self.guard: StallGuard = StallGuard()

    def refresh(self) -> None:
        """Fit the costs again from every run made on this machine with these tools, and assess them, apart.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process can't be started or fails.
        """
        self._take_refit(self._submit_refit())

    def _submit_refit(self) -> concurrent.futures.Future[Assessment]:
        """Start fitting and assessing the costs in a process of their own.

        Returns:
            Future[Assessment]: The assessment, once made.

        Raises:
            RefitError: If the process can't be started.
        """
        try:
            if self._fitter is None:
                self._fitter = concurrent.futures.ProcessPoolExecutor(1, initializer=_leave_signals_to_parent)

            return self._fitter.submit(refit, self._database.path, self._versions, self._production, self.setup)
        except (BrokenProcessPool, OSError) as e:
            raise self._refit_error(e) from e

    def _take_refit(self, future: concurrent.futures.Future[Assessment]) -> None:
        """Take the assessment a refit made.

        Its runs that ended since the last are compared by the stall guard.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process failed, or the refit failed in it in any other way.
        """
        before = self.assessment

        try:
            self.assessment = future.result()
        except DatabaseError:
            raise
        except Exception as e:
            # Any failure of the refit ends tuning as one, rather than with a traceback.
            raise self._refit_error(e) from e

        if before is not None:
            self.guard.observe(before, self.assessment, self._unassessed[: self._submitted])

    @staticmethod
    def _refit_error(error: Exception) -> RefitError:
        """Describe a failure of the process refitting the costs.

        Returns:
            RefitError: The error.
        """
        # Refitting here instead would delay the threads timing the runs, and so skew the costs.
        return RefitError(f"The process refitting the costs failed: {str(error) or type(error).__name__}")

    def close(self) -> None:
        """Stop the process the costs are refitted in, if any."""
        if self._fitter is not None:
            self._fitter.shutdown(cancel_futures=True)
            self._fitter = None

    def _composite(self, digits: int) -> int:
        """Generate a composite of a size that no tuning run has been made on yet.

        Returns:
            int: The composite.

        Raises:
            DatabaseError: If the runs cannot be read.
        """
        with self._lock:
            if digits not in self._next_index:
                with self._database.transaction() as db:
                    (count,) = cast(
                        "tuple[int]",
                        db.execute("SELECT COUNT(*) FROM runs WHERE tuning = 1 AND digits = ?", (digits,)).fetchone(),
                    )

                self._next_index[digits] = count

            index = self._next_index[digits]
            self._next_index[digits] += 1

        return composite(digits, index)

    def _run(self, sample: Sample, n: int) -> None:
        """Make a run as a job of its own holding its CPUs, recording it as a tuning run.

        A pair's runs are made one after the other, on the same composite, the job holding the CPUs of the larger.

        Raises:
            ToolFailure: If the tool fails.
            ToolError: If the tool has now failed too many times in a row.
            Interrupted: If the tool was abandoned.
        """
        with self._pool.job(sample.cpus):
            if sample.pair is not None:
                with limit_threads(sample.pair):
                    self._run_method(sample, n)

            with limit_threads(sample.threads):
                self._run_method(sample, n)

    def _run_method(self, sample: Sample, n: int) -> None:
        """Run a sample's method on a composite with the current job's threads, recording it as a tuning run.

        Raises:
            ToolFailure: If the tool fails.
            ToolError: If the tool has now failed too many times in a row.
            Interrupted: If the tool was abandoned.
        """
        method = sample.step.method
        yafu = self._config.yafu_paths._replace(work=self._config.tune_work_path)

        if method == "tf":
            _ = run_tf(n, self._runs)
        elif method == "ecm_startup":
            _ = run_ecm(n, 1, ECM_STARTUP_B1, yafu, self._runs)
        elif method == "ecm":
            _ = run_ecm(n, sample.curves, sample.step.b1 or ECM_STARTUP_B1, yafu, self._runs)
        elif method == "nfs_cado":
            if self._config.cado_nfs_path is None:  # pragma: no cover (validate_arguments requires it)
                msg = "CADO-NFS is not configured"
                raise ToolFailure(msg)

            _ = run_nfs_cado(n, self._config.cado_nfs_path, self._config.tune_work_path, self._runs)
        else:
            _ = run_yafu_method(n, "nfs" if method == "nfs_yafu" else method, yafu, self._runs)

    def _time_left(self) -> float | None:
        """Give the seconds left before no more runs are started, if limited.

        Returns:
            float | None: The seconds.
        """
        limit = self._args.time_limit

        return None if limit is None else limit - (time.monotonic() - self._start)

    def _stopping(self) -> bool:
        """Whether to start no more runs: once interrupted, past the time limit, or a tool can't go on.

        Returns:
            bool: True if no more runs are to be started.
        """
        if self._tool_error is not None or self._unversioned or self._interrupts.stop_fetching:
            return True

        if (left := self._time_left()) is not None and left <= 0:
            self._timed_out = True
            return True

        return False

    def run(self) -> ExitStatus:
        """Make the runs needed, as many at once as the CPUs allow, refitting the costs as each one ends.

        A run that fails is logged and left to be made again on another composite. The first interrupt stops new runs
        from starting, and the third abandons those running.

        Returns:
            ExitStatus: How tuning ended.

        Raises:
            ToolError: If a tool fails too many times in a row, once the runs already started have ended.
            DatabaseError: If the runs cannot be read.
            RefitError: If the costs can't be refitted.
        """
        try:
            self._make_runs()
        finally:
            self.close()

        for method, count in sorted(self._short_contended.items()):
            logger.warning(
                "{} of {} spent too little of their time on a CPU and were left out of the costs",
                format_count(count, "short run", "short runs"),
                METHOD_NAMES.get(method, method),
            )

        if self._tool_error is not None:
            raise self._tool_error

        if self._unversioned:
            return ExitStatus.TOOL_FAILURE

        if self._interrupted or self._interrupts.interrupted:
            logger.warning("Tuning was interrupted, and carries on from its recorded runs when run again")
            return ExitStatus.INTERRUPTED

        self._log_outcome()

        return ExitStatus.SUCCESS

    def _log_outcome(self) -> None:
        """Log whether every size was settled, and if not, why tuning stopped."""
        assessment = self.assessment

        if assessment is None:  # pragma: no cover (run refits before it makes any run)
            return

        unsettled = [x.digits for x in assessment.sizes if not x.settled]

        if not unsettled:
            logger.info("The expected cost of every size is known closely enough")
        elif self._timed_out or Planner(assessment, self.guard.blocked).next_run() is not None:
            logger.info("Stopped at the time limit, with {} not yet settled", format_count(len(unsettled), "size"))
        else:
            logger.warning(
                "Stopped with {} not settled, which no run tuning may make would settle",
                format_count(len(unsettled), "size"),
            )

        if self.guard.blocked:
            logger.warning(
                "{} couldn't be narrowed by the runs made for them, and were given up on",
                format_count(len(self.guard.blocked), "cost", "costs"),
            )

        if assessment.unrun:
            logger.warning(
                "{} has no runs and isn't being run, so the choice of final method is unknown where it is eligible",
                ", ".join(METHOD_NAMES[x] for x in assessment.unrun),
            )

    def _make_runs(self) -> None:
        """Make the runs needed until none are, or runs are to stop, refitting the costs as each one ends.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the costs can't be refitted.
        """
        self.refresh()

        with (
            self._interrupts.abortable(abandon_tools),
            concurrent.futures.ThreadPoolExecutor(max_workers=self._config.max_threads) as executor,
        ):
            try:
                self._run_loop(executor)
            except BaseException:
                # Leaving the executor waits for the runs, which may take hours, before the error is seen.
                abandon_tools()
                raise

    def _run_loop(self, executor: concurrent.futures.Executor) -> None:
        """Start runs as CPUs come free, and refit the costs as runs end, until no runs are needed or running.

        A refit runs while the runs do, so that the CPUs needn't wait for it: until it ends, the runs that ended since
        the last one began count as being made. Tuning ends only once a refit made after every run ended needs no more.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the costs can't be refitted.
        """
        pending: concurrent.futures.Future[Assessment] | None = None

        while True:
            self._start_runs(executor)

            if pending is None and self._unassessed:
                pending, self._submitted = self._submit_refit(), len(self._unassessed)

            if not self._running and pending is None:
                break

            # The runs' futures and the refit's are waited on together, whatever their results.
            waiting = {cast("concurrent.futures.Future[object]", x) for x in self._running}

            if pending is not None:
                waiting.add(cast("concurrent.futures.Future[object]", pending))

            done, _ = concurrent.futures.wait(waiting, return_when=concurrent.futures.FIRST_COMPLETED)
            ended = False

            for future in done:
                if pending is not None and future is pending:
                    self._take_refit(pending)
                    self._unassessed = self._unassessed[self._submitted :]
                    self._submitted = 0
                    pending = None
                else:
                    self._finish_run(cast("concurrent.futures.Future[None]", future))
                    ended = True

            if ended:
                self._check_runs()

    def _check_runs(self) -> None:
        """Check the runs that have finished, stopping new runs if their costs can't be used.

        A run of CADO-NFS whose revision couldn't be read can't be costed, as it can't be told apart from runs of other
        revisions. A run that spent much of its time off the CPUs its threads could use is warned about, as other work
        may be competing for the CPUs, which inflates costs, and its cost is left out (costs._contended). Trial
        factoring, which takes milliseconds, isn't checked, nor is a run whose CPU time isn't known, as CADO-NFS's isn't
        on POSIX systems other than Linux. A run shorter than CONTENDED_WARN_TIME is warned about only if it is the
        first of its method, so that many short runs under load don't flood the log, and the rest are counted at the
        end.

        Raises:
            DatabaseError: If the runs cannot be read, or a run could not be recorded.
        """
        self._runs.raise_if_failed()

        with self._database.transaction() as db:
            (unversioned,) = cast(
                "tuple[int]",
                db.execute(
                    "SELECT COUNT(*) FROM runs JOIN sessions ON sessions.id = runs.session_id WHERE session_id = ? "
                    "AND method = 'nfs_cado' AND outcome = 'split' AND sessions.cado_nfs_version IS NULL",
                    (self._runs.session_id,),
                ).fetchone(),
            )
            contended = cast(
                "list[tuple[int, str, int, float, float, float]]",
                db.execute(
                    "SELECT id, method, digits, cpu_time, wall_time * threads, wall_time FROM runs "
                    "WHERE session_id = ? AND id > ? AND method != 'tf' AND wall_time >= ? "
                    "AND cpu_time < ? * wall_time * threads / (1 + ? * (threads - 1)) ORDER BY id",
                    (
                        self._runs.session_id,
                        self._last_checked,
                        CONTENDED_MIN_TIME,
                        CONTENDED_SHARE,
                        CONTENDED_SERIAL_SHARE,
                    ),
                ).fetchall(),
            )
            (last,) = cast(
                "tuple[int | None]",
                db.execute("SELECT MAX(id) FROM runs WHERE session_id = ?", (self._runs.session_id,)).fetchone(),
            )

        self._last_checked = last or self._last_checked

        for _, method, digits, cpu_time, capacity, wall_time in contended:
            if wall_time >= CONTENDED_WARN_TIME:
                logger.warning(
                    "{} at {} digits spent only {:.0%} of its time on a CPU, so other work may be competing for the "
                    "CPUs",
                    METHOD_NAMES.get(method, method),
                    digits,
                    cpu_time / capacity,
                )
                continue

            if not self._short_contended[method]:
                logger.warning(
                    "{} at {} digits spent only {:.0%} of its time on a CPU, so other work may be competing for the "
                    "CPUs; further short runs like it are counted at the end",
                    METHOD_NAMES.get(method, method),
                    digits,
                    cpu_time / capacity,
                )

            self._short_contended[method] += 1

        if unversioned and not self._unversioned:
            logger.error("CADO-NFS's revision couldn't be read, so its costs can't be fitted, and tuning can't go on")
            self._unversioned = True

    def _start_runs(self, executor: concurrent.futures.Executor) -> None:
        """Start the runs the planner chooses while their CPUs are free, unless runs are to stop.

        A run needing more CPUs than are free waits for them, nothing else starting meanwhile.

        Raises:
            DatabaseError: If the runs cannot be read.
        """
        if self.assessment is None:  # pragma: no cover (run refits before it starts any run)
            return

        planner = Planner(self.assessment, self.guard.blocked)

        while not self._stopping():
            running = [x.sample for x in self._running.values()]
            choice = planner.next_run([*running, *self._unassessed], self._time_left())

            if choice is None or choice.sample.cpus > self._config.max_threads - sum(x.cpus for x in running):
                return

            sample = choice.sample
            n = self._composite(sample.digits)

            if choice.wall is None:
                logger.info("Running {}, whose time can't be predicted, as its step has no runs yet", sample)
            elif choice.wall >= LONG_RUN_TIME:
                logger.info("Running {}, expected to take about {}", sample, format_duration(choice.wall))
            else:
                logger.info("Running {}", sample)

            self._running[executor.submit(self._run, sample, n)] = choice

    def _finish_run(self, future: concurrent.futures.Future[None]) -> None:
        """Note how a run ended, logging a failure, and keeping a tool's repeated failure or an interrupt for later."""
        sample = self._running.pop(future).sample

        try:
            future.result()
        except ToolFailure as e:
            logger.error("{}. Another composite will be run in its place", e)
        except ToolError as e:
            self._tool_error = self._tool_error or e
        except Interrupted:
            self._interrupted = True
        else:
            logger.debug("Finished {}", sample)
            self._unassessed.append(sample)


def format_duration(seconds: float) -> str:
    """Format a time for the log and the forecast: seconds to a few digits, or hours and minutes once long.

    Returns:
        str: The time.
    """
    if seconds < 100:  # ruff: ignore[magic-value-comparison] (Up to three significant digits of seconds)
        return f"{seconds:.3g}s"

    minutes = round(seconds / 60)

    if minutes < 60:  # ruff: ignore[magic-value-comparison] (Minutes in an hour)
        return f"{minutes}m"

    return f"{minutes // 60}h {minutes % 60:02d}m"


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    """Lay out a table in columns as wide as their contents, the last left-aligned and the others right-aligned.

    Returns:
        list[str]: The lines of the table.
    """
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    last = len(widths) - 1

    return [
        (
            "  "
            + "  ".join(
                x.ljust(w) if i == last else x.rjust(w) for i, (x, w) in enumerate(zip(row, widths, strict=True))
            )
        ).rstrip()
        for row in rows
    ]


def format_uncertainty(summary: SizeSummary) -> str:
    """Format how closely a size's expected cost is known, for the report.

    Returns:
        str: The interval as a percentage, or "?" where a step has no runs near the size.
    """
    if math.isinf(summary.uncertainty):
        return "?"

    return f"±{summary.uncertainty * 100:.0f}%"


def format_threads(summary: SizeSummary) -> str:
    """Format the threads a size's final method is measured on, and production's where it gives it more.

    Returns:
        str: The threads.
    """
    if summary.production_threads > summary.threads:
        return f"{summary.threads} ({summary.production_threads})"

    return str(summary.threads)


def threads_note(assessment: Assessment) -> str | None:
    """Say where production would run a final method on more threads than tuning measured it on, if anywhere.

    Returns:
        str | None: The note, or None if nowhere.
    """
    more = [x.digits for x in assessment.sizes if x.production_threads > x.threads]

    if not more:
        return None

    return (
        f"At {min(more)}-{max(more)} digits, factortool would run the final method on more threads than tuning's "
        f"{format_count(assessment.setup.cpus, 'CPU')}, given in brackets: its cost is measured on tuning's, and "
        "how it scales beyond them is assumed, not measured."
    )


def report(assessment: Assessment | None, blocked: Collection[tuple[int, str]] = ()) -> None:
    """Print, for each size, the plan for a fresh composite, its expected cost, and what keeps it from settling.

    Args:
        assessment: The assessment, if any was made.
        blocked: The terms given up on, by size and label, as runs didn't narrow them (StallGuard).
    """
    if assessment is None:
        return

    rows = [["Digits", "Pretests", "ECM to", "Final", "Threads", "Cost", "Known", "Unsettled by"]]

    for x in assessment.sizes:
        given_up = [
            f"{label}: cannot be settled by more runs" for digits, label in sorted(blocked) if digits == x.digits
        ]
        rows.append(
            [
                str(x.digits),
                ", ".join(x.pretests) or "-",
                f"t{x.ecm_level}" if x.ecm_level else "-",
                METHOD_NAMES[x.final_method],
                format_threads(x),
                "built-in" if x.cost is None else f"{x.cost:.3g}s",
                format_uncertainty(x),
                "; ".join([*given_up, *x.unsettled]) or "-",
            ]
        )

    print(
        "The plan for a fresh composite of each size, its expected cost in seconds of a CPU, how closely that is known "
        "(95% interval), and what keeps it from being known to within "
        f"{assessment.setup.precision:.0%}:"
    )

    for line in format_table(rows):
        print(line)

    print("  built-in: a step the plan runs has no cost near the size, so the built-in policy decides there.")

    if (note := threads_note(assessment)) is not None:
        print(f"  {note}")

    print()

    unsettled = sum(1 for x in assessment.sizes if not x.settled)

    if unsettled:
        print(f"{format_count(unsettled, 'size is', 'sizes are')} not yet settled.")
    else:
        print("Every size is settled.")

    if assessment.unrun:
        names = ", ".join(METHOD_NAMES[x] for x in assessment.unrun)
        print(f"{names} must be tuned too, where eligible or chosen, to settle the choice of final method.")

    for note in assessment.notes:
        print(f"{note}.")


def print_forecast(assessment: Assessment, cpus: int, time_limit: float | None) -> None:
    """Print the runs tuning would make from an assessment, in order, with their predicted times."""
    runs = simulate(assessment, cpus=cpus, time_limit=time_limit, duration=lambda candidate: candidate.wall or 0.0)
    print(
        "A forecast of the runs tuning would make, from the costs measured so far. Each run changes the costs, and "
        "with them the runs that follow, so the runs made will differ."
    )

    if not runs:
        print("No runs are needed.")
    else:
        rows = [["#", "Start", "Time", "Run"]]

        for i, run in enumerate(runs, 1):
            rough = "~" if run.candidate.kind == "probe" else ""
            rows.append(
                [str(i), format_duration(run.start), rough + format_duration(run.wall), str(run.candidate.sample)]
            )

        for line in format_table(rows):
            print(line)

        cpu_time = sum(x.wall * x.candidate.sample.cpus for x in runs)
        end = max(x.end for x in runs)
        print(
            f"{format_count(len(runs), 'run')}, about {format_duration(end)} on {format_count(cpus, 'CPU')} "
            f"({format_duration(cpu_time)} of CPU time)."
        )

        if any(x.candidate.kind == "probe" for x in runs):
            print(
                "~: the first run of a step with no runs, whose time is only a rough guess, and after which the "
                "forecast can't see how the step's other runs will go."
            )

    if (note := threads_note(assessment)) is not None:
        print(note)

    for note in assessment.notes:
        print(f"{note}.")


def lock_tuning(config: Config) -> contextlib.ExitStack:
    """Claim tuning's working directory, exiting if another tuning session is using it.

    Returns:
        contextlib.ExitStack: Releases the directory when closed.
    """
    try:
        return lock_directories([config.tune_work_path])
    except DirectoryInUseError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.ALREADY_RUNNING)
    except OSError as e:
        logger.error("Unable to lock the tuning working directory: {}", e)
        sys.exit(ExitStatus.INVALID_INPUT)


def tune(
    args: Arguments,
    config: Config,
    database: StateDatabase,
    interrupts: InterruptState,
    production: Config | None = None,
) -> ExitStatus:
    """Record a tuning session and make its runs, then report on the costs, or with --plan, forecast the runs.

    Args:
        args: The arguments.
        config: The configuration tuning runs with, whose max_threads is tuning's CPUs.
        database: The state database.
        interrupts: The interrupt state.
        production: The configuration production runs with, by default tuning's.

    Returns:
        ExitStatus: How tuning ended.

    Raises:
        OSError: If the state database cannot be read or written.
    """
    yafu = yafu_version(config.yafu_paths._replace(work=config.tune_work_path))

    # Costs are compared only between runs of the same YAFU, so runs of an unknown one can't be used.
    if yafu is None:
        logger.error("Tuning needs YAFU's version, which it doesn't report if yafu.ini silences it")
        return ExitStatus.INVALID_INPUT

    versions = Versions(cpu_model(), yafu, None)
    production = production or config

    if args.plan:
        try:
            assessment = refit(database.path, versions, production, tuning_setup(args, config))
        finally:
            close_refit_database(database.path)

        print_forecast(assessment, config.max_threads, args.time_limit)
        return ExitStatus.SUCCESS

    info = SessionInfo(
        backend="tune",
        factoring_mode="standard",
        min_digits=args.min_digits,
        max_digits=args.max_digits,
        yafu_version=yafu,
    )
    runs = RunLog(database, start_session(database, info), tuning=True)
    tuner = Tuner(
        args, config, production=production, database=database, runs=runs, versions=versions, interrupts=interrupts
    )

    try:
        status = tuner.run()
    except ToolError as e:
        logger.critical("{}", e)
        status = ExitStatus.TOOL_FAILURE
    except RefitError as e:
        logger.critical("{}", e)
        status = ExitStatus.INTERNAL_ERROR

    runs.raise_if_failed()
    report(tuner.assessment, tuner.guard.blocked)

    return status


def run_session(args: Arguments, config: Config, production: Config | None = None) -> ExitStatus:
    """Tune against the state database, with signals handled.

    Returns:
        ExitStatus: How tuning ended.
    """
    try:
        database = StateDatabase(config.database_path)
    except UnusableDatabaseError as e:
        logger.error("{}", e)
        return ExitStatus.INVALID_INPUT

    interrupts = InterruptState()
    interrupts.install()

    try:
        return tune(args, config, database, interrupts, production)
    except OSError as e:
        logger.error("Unable to use the state database {}: {}", config.database_path, e)
        return ExitStatus.CLEANUP_FAILED
    finally:
        interrupts.uninstall()
        database.close()


def main() -> None:
    """Measure the cost of each factoring step."""
    args = parse_arguments()

    setup_logger(args.log_level)

    # Final methods' runs are sized as production sizes them, on the configuration's CPUs, while tuning runs on its own.
    production = load_config(args.config_path, log_level=args.log_level)
    config = production.override(max_threads=args.max_threads)

    setup_logger(config.log_level)

    validate_arguments(args, config)
    validate_tools(config)

    with lock_tuning(config):
        remove_stale_work_dirs(config.tune_work_path)
        status = run_session(args, config, production)

    if status != ExitStatus.SUCCESS:
        sys.exit(status)
