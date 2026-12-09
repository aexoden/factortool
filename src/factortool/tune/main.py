# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The tune command, which measures the cost of each factoring step on generated composites."""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import dataclasses
import functools
import itertools
import multiprocessing
import multiprocessing.process
import operator
import os
import pickle  # ruff: ignore[suspicious-pickle-import] (Only tuning's own processes exchange the pickles)
import random
import signal
import sys
import threading
import time

from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from factortool.config import Config

import click

from loguru import logger

from factortool.arguments import CONTEXT_SETTINGS, CommaSeparated, ConfigArguments, config_options, parse_command
from factortool.cli.main import validate_tools
from factortool.config import load_config
from factortool.costs import (
    CONTENDED_MIN_TIME,
    CONTENDED_SERIAL_SHARE,
    CONTENDED_SHARE,
    Versions,
    latest_cado_nfs_version,
    load_cost_runs,
)
from factortool.database import DatabaseError, StateDatabase, UnusableDatabaseError
from factortool.exit_status import ExitStatus
from factortool.interrupt import Interrupted, InterruptState
from factortool.jobs import CpuPool
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.model import FactoringModel, stops_on_factor
from factortool.number import MethodRun, run_ecm, run_nfs_cado, run_tf, run_yafu_method
from factortool.runs import RunLog, SessionInfo, cpu_model, start_session
from factortool.tools import ToolError, ToolFailure, abandon_tools, probe_yafu
from factortool.tune.composites import balanced_semiprime
from factortool.tune.dashboard import Header, dashboard
from factortool.tune.dashboard import available as dashboard_available
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    METHOD_NAMES,
    MIN_TUNE_DIGITS,
    TUNE_METHODS,
    Assessment,
    Candidate,
    CheckResult,
    HeldOutEstimate,
    PlanOutcome,
    PlanSession,
    Sample,
    Setup,
    TuneMethod,
    assess,
    check_results,
    configured_methods,
    unsettled_reasons,
)
from factortool.tune.report import format_sizes, print_checks, print_forecast, report
from factortool.tune.status import (
    Progress,
    RefitEnded,
    RefitStarted,
    RunEnded,
    RunStarted,
    StatusEvent,
    TuneStatus,
    Waiting,
    forecast,
    forecast_left,
    progress,
)
from factortool.util import format_count, format_duration, pluralize, remove_stale_work_dirs, setup_logger

# A run expected to take at least this many seconds is logged with its estimate as it starts.
LONG_RUN_TIME = 180.0

# A refit is due once the runs ended since the last began have held this many times the CPU time it took, so that
# refits take no more than about a fifth of the CPU time while runs are waiting to be made, or once REFIT_RUNS_PER_CPU
# runs a CPU (at least REFIT_MIN_RUNS) have ended, so that however short the runs, few are chosen from an assessment
# that may be out of date. A refit holds a CPU of its own while it works, like a run, so that it never shares one with
# a run being timed, which would delay the run and inflate its cost.
REFIT_SPACING = 4.0
REFIT_RUNS_PER_CPU = 4
REFIT_MIN_RUNS = 16

# The least seconds between forecasts of the time tuning's runs take still, each made by a refit (status.forecast),
# and the most CPU time a forecast takes, as a share of the time until the next, so that forecasting holds up few
# refits, yet gives a time that follows tuning as it goes, but never more seconds apart than FORECAST_MAX_INTERVAL.
FORECAST_INTERVAL = 60.0
FORECAST_SHARE = 0.05
FORECAST_MAX_INTERVAL = 600.0

# The seconds between the status lines logged (TuneStatus).
STATUS_INTERVAL = 300.0

# The seconds a call to the process choosing the runs may take before tuning gives up on it, generous, as a choice
# takes well under a second and an assessment taken in a few.
PLAN_TIMEOUT = 600.0


@dataclass(frozen=True, kw_only=True)
class Arguments(ConfigArguments):
    """Arguments of the tune command."""

    min_digits: int
    max_digits: int
    methods: tuple[TuneMethod, ...] | None
    time_limit: float | None
    precision: float
    plan: bool = False
    dashboard: bool = False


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
            ["--min-digits"],
            type=click.IntRange(min=MIN_TUNE_DIGITS),
            default=MIN_TUNE_DIGITS,
            show_default=True,
            help=(
                "Smallest size to tune; small sizes cost little and cover the cofactors left when a step finds a factor"
            ),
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
        click.Option(
            ["--dashboard"],
            is_flag=True,
            help=(
                "Show what each CPU is running and how far tuning has come in a panel at the foot of the terminal, "
                "below the log"
            ),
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

    return assess(model, setup)


@dataclass(frozen=True)
class Refit:
    """An assessment a refit made, pickled, the CPU time the refit took, and how far tuning has come by it."""

    assessment: bytes
    cpu_time: float
    progress: Progress


def refit_pickled(
    path: Path, versions: Versions, production: Config, setup: Setup, *, forecasting: bool = False
) -> Refit:
    """Refit and assess the costs (refit), giving the assessment pickled, and how far tuning has come by it.

    The tuner only passes the assessment on to the process choosing the runs, so it needn't unpickle it, which would
    hold the interpreter's lock, delaying the threads timing the runs; the progress is small. A forecast asked for is
    made here, on the CPU the refit holds, its CPU time kept apart from the refit's, which spaces the refits. It is of
    the time until every size is settled, whatever the time limit, which the status gives apart.

    Returns:
        Refit: The pickled assessment, the CPU time taken, and the progress.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    start = time.process_time()
    assessment = refit(path, versions, production, setup)
    data = pickle.dumps(assessment)
    cpu_time = time.process_time() - start
    made = forecast(assessment) if forecasting else None

    return Refit(data, cpu_time, progress(assessment, made))


def close_refit_database(path: Path) -> None:
    """Close the database a refit in this process opened, if any."""
    if (database := _refit_databases.pop(path, None)) is not None:
        database.close()


# The planning sessions of the tuners this process chooses runs for, by each tuner's token.
_plan_sessions: dict[int, PlanSession] = {}


def plan_adopt(token: int, assessment: bytes, finished: Sequence[Sample]) -> None:
    """Have a tuner's planning session choose from a new assessment, pickled, the runs made since the last given."""
    session = _plan_sessions.setdefault(token, PlanSession())
    session.adopt(cast("Assessment", pickle.loads(assessment)), finished)  # ruff: ignore[suspicious-pickle-usage] (Pickled by tuning's refitting process)


def plan_next_run(token: int, in_flight: Sequence[Sample], time_left: float | None) -> Candidate | None:
    """Choose a tuner's next run, if any (Planner.next_run).

    Returns:
        Candidate | None: The run, or None if none is worth making.
    """
    return _plan_sessions.setdefault(token, PlanSession()).next_run(in_flight, time_left)


def plan_outcome(token: int) -> PlanOutcome:
    """Give where a tuner's planning ended (PlanSession.outcome).

    Returns:
        PlanOutcome: The outcome.
    """
    return _plan_sessions.setdefault(token, PlanSession()).outcome()


def _leave_signals_to_parent() -> None:
    """Ignore the signals that end tuning, sent to its whole process group, which tuning itself handles.

    Tuning ends the process when it has finished with it, and the process ends itself if tuning dies (_end_with_parent).
    """
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)
    _ = signal.signal(signal.SIGTERM, signal.SIG_IGN)

    if sys.platform != "win32":  # pragma: no branch (Windows has no SIGHUP)
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)


# The prctl option that has the kernel send a process a signal once its parent dies.
PR_SET_PDEATHSIG = 1


def _end_with_parent() -> None:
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
            logger.debug("Unable to have tuning's process {} end with its parent: {}", os.getpid(), error)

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
            logger.debug("Unable to give tuning's process {} the idle policy: {}", os.getpid(), e)

        # The niceness is set, not added to (os.nice): a process that starts below zero would end up short of it.
        os.setpriority(os.PRIO_PROCESS, 0, LOWEST_NICENESS)


def lower_priority(*, idle: bool = True) -> None:
    """Give this process the lowest priority there is, so that every other process, the tools included, comes first.

    Where its priority can't be lowered, it is left as it is.

    Args:
        idle: Whether it runs only when a CPU would otherwise be idle, where that can be arranged, which may starve it
            for as long as tuning's runs hold every CPU. If not, it is only as nice as can be.
    """
    try:
        _lower_process_priority(idle=idle)
    except (OSError, AttributeError) as e:
        logger.debug("Unable to lower the priority of tuning's process {}: {}", os.getpid(), e)


def start_worker() -> None:
    """Prepare a process refitting the costs or choosing the runs for tuning.

    It leaves the signals that end tuning to tuning, ends with it, and takes the lowest priority, as a second line of
    defence: tuning keeps a CPU free for it while it works (Tuner).
    """
    _leave_signals_to_parent()
    _end_with_parent()
    lower_priority()


def start_display() -> None:
    """Prepare the process drawing tune's dashboard.

    It leaves the signals that end tuning to tuning, as the others do (start_worker), and is as nice as can be, but not
    idle, which would freeze the dashboard while tuning's runs hold every CPU. It takes a CPU little of its time as it
    draws once a second. It ends with tuning by itself, clearing the panel first (dashboard.display), and logs nothing,
    as a line it wrote would tear the panel.
    """
    _leave_signals_to_parent()
    logger.remove()
    lower_priority(idle=False)


class RefitError(Exception):
    """The costs couldn't be refitted, or the runs chosen, in a process of their own."""


# The tokens that tell each tuner's planning session apart in the process choosing the runs.
_tokens = itertools.count()


class Tuner:
    """Makes the runs the planner chooses, as many at once as the CPUs allow, until every size is settled.

    The costs are refitted and assessed in a process of their own, and the runs chosen in another: a run's time is
    measured in the thread that waits for its tool, and the work of either in this process would hold the interpreter's
    lock, delaying the thread, and so add to short runs' times. They are separate so that choosing a run as a CPU comes
    free needn't wait for a refit. Neither shares a CPU with a run: a refit holds a CPU of its own while it works, and a
    run is chosen only on a CPU that is free, before it starts there. Both also take the lowest priority (start_worker).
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
        self._running: dict[concurrent.futures.Future[MethodRun], Candidate] = {}

        # How many runs have started, and when each running run did, as its place among them, so that the runs being
        # made are given to the planner in the order they started (_counted).
        self._started: int = 0
        self._started_at: dict[concurrent.futures.Future[MethodRun], int] = {}

        # When each running run started, by the clock, so that its CPU time held is known as it ends (_refit_due).
        self._began: dict[concurrent.futures.Future[MethodRun], float] = {}
        self._tool_error: ToolError | None = None
        self._interrupted: bool = False
        self._unversioned: bool = False
        self._timed_out: bool = False
        self._last_checked: int = 0

        # The processes the costs are refitted in and the runs chosen in, started as first needed, and this tuner's
        # token in the latter (plan_adopt).
        self._fitter: concurrent.futures.ProcessPoolExecutor | None = None
        self._chooser: concurrent.futures.ProcessPoolExecutor | None = None
        self._token: int = next(_tokens)

        # The refit running, if any, the CPU time the last took (REFIT_SPACING), and the runs ended since it began after
        # which a refit is due however short they were (REFIT_RUNS_PER_CPU).
        self._pending: concurrent.futures.Future[Refit] | None = None
        self._refit_time: float = 0.0
        self._refit_runs: int = max(REFIT_MIN_RUNS, REFIT_RUNS_PER_CPU * config.max_threads)

        # Whether the planner, last asked, chose no run, and whether the run it chose waits for CPUs to come free, which
        # a refit due then leaves to them.
        self._exhausted: bool = False
        self._waiting: bool = False

        # What free CPUs last waited for, as last logged (_log_idle): the CPUs free, the runs being made, and whether
        # a refit was running.
        self._idle: tuple[int, int, bool] | None = None

        # The latest assessment as the refit pickled it, and unpickled, only once asked for (assessment).
        self._assessment_data: bytes | None = None
        self._assessment: Assessment | None = None

        # The runs that ended since the assessment's refit began, which count as being made until the next, each with
        # its place among the runs started and the CPU time it held, and those of them the refit running began after.
        self._unassessed: list[tuple[int, Sample, float]] = []
        self._submitted: int = 0

        # Where planning ended, once tuning has: the terms given up on as runs didn't narrow them, and whether any run
        # would still be chosen.
        self.outcome: PlanOutcome | None = None

        # What tuning is doing and how far it has come, kept from the events it gives, as is anything else listening
        # for them. A refit begun once FORECAST_INTERVAL has passed since the last forecast was asked for, or longer
        # (up to FORECAST_MAX_INTERVAL) if that forecast took more than FORECAST_SHARE of the time, makes another,
        # unless the other CPUs wait for it (_start_refit), and _forecast_asked is when the refit running asked for one,
        # if it did. The status is logged every STATUS_INTERVAL.
        self.status: TuneStatus = TuneStatus(config.max_threads, time.time(), args.time_limit)
        self._listeners: list[Callable[[StatusEvent], object]] = [self.status.apply]
        self._forecast_asked: float | None = None
        self._next_forecast: float = self._start
        self._next_status: float = self._start + STATUS_INTERVAL

        # Whether a dashboard shows the status, which then needn't be logged, asked each time as the dashboard may end.
        self.status_shown: Callable[[], bool] = lambda: False

    @property
    def assessment(self) -> Assessment | None:
        """The latest assessment, if any has been made."""
        if self._assessment is None and self._assessment_data is not None:
            self._assessment = cast("Assessment", pickle.loads(self._assessment_data))  # ruff: ignore[suspicious-pickle-usage] (Pickled by tuning's refitting process)

        return self._assessment

    @property
    def blocked(self) -> frozenset[tuple[int, str]]:
        """The terms given up on as runs didn't narrow them (StallGuard), by size and label, once tuning has ended."""
        return frozenset() if self.outcome is None else self.outcome.blocked

    def refresh(self) -> None:
        """Fit the costs again from every run made on this machine with these tools, and assess them, apart.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process can't be started or fails.
        """
        self._take_refit(self._submit_refit(forecasting=False))

    def _submit_refit(self, *, forecasting: bool) -> concurrent.futures.Future[Refit]:
        """Start fitting and assessing the costs in a process of their own, and forecasting if allowed and due.

        Returns:
            Future[Refit]: The assessment, pickled, once made.

        Raises:
            RefitError: If the process can't be started.
        """
        now = time.monotonic()
        request = forecasting and now >= self._next_forecast

        try:
            if self._fitter is None:
                self._fitter = concurrent.futures.ProcessPoolExecutor(1, initializer=start_worker)

            future = self._fitter.submit(
                functools.partial(refit_pickled, forecasting=request),
                self._database.path,
                self._versions,
                self._production,
                self.setup,
            )
        except (BrokenProcessPool, OSError) as e:
            raise self._refit_error(e) from e

        if request:
            self._next_forecast = now + FORECAST_INTERVAL

        self._forecast_asked = now if request else None
        self._emit(RefitStarted(time.time()))

        return future

    def listen(self, listener: Callable[[StatusEvent], object]) -> None:
        """Give a listener the events tuning gives from now on, as the status (TuneStatus) is kept from them."""
        self._listeners.append(listener)

    def _emit(self, event: StatusEvent) -> None:
        """Give an event to the status and anything else listening."""
        for listener in self._listeners:
            _ = listener(event)

    def _held(self) -> int:
        """Give the CPUs held: those of the runs being made, and one for the refit running, if any.

        Returns:
            int: The CPUs.
        """
        return sum(x.sample.threads for x in self._running.values()) + (self._pending is not None)

    def _refit_due(self) -> str | None:
        """Give why a refit is due, if one is.

        One is due once nothing is running or the planner chooses no run, as only a refit can give it more to run, or
        once the runs ended since the last began have held REFIT_SPACING times the CPU time it took, or numbered
        REFIT_RUNS_PER_CPU a CPU (at least REFIT_MIN_RUNS). None is due while one runs, or no run has ended.

        Returns:
            str | None: Why, for the log, or None if none is due.
        """
        if self._pending is not None or not self._unassessed:
            return None

        if not self._running:
            return "nothing is running"

        if self._exhausted:
            return "the planner has nothing to run until it refits"

        if len(self._unassessed) >= self._refit_runs:
            return "enough runs have ended"

        if sum(x[2] for x in self._unassessed) >= REFIT_SPACING * self._refit_time:
            return "the runs ended have held enough CPU time"

        return None

    def _start_refit(self) -> None:
        """Start a refit if one is due and a CPU is free for it, unless a run chosen waits for CPUs to come free.

        It forecasts only while the planner has runs to start, as the free CPUs would otherwise wait for the forecast
        too, as they do for every refit at the start, when nothing is running or the planner has nothing to run.

        Raises:
            RefitError: If the process can't be started.
        """
        if (reason := self._refit_due()) is not None and not self._waiting and self._held() < self._config.max_threads:
            logger.debug("Refitting after {} ended, as {}", format_count(len(self._unassessed), "run"), reason)
            forecasting = bool(self._running) and not self._exhausted
            self._pending, self._submitted = self._submit_refit(forecasting=forecasting), len(self._unassessed)

    def _take_refit(self, future: concurrent.futures.Future[Refit]) -> None:
        """Take the assessment a refit made, and choose the runs from it.

        Its runs that ended since the last are compared by the stall guard.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process failed, or the refit failed in it in any other way, or the runs can't be chosen.
        """
        try:
            result = future.result()
        except DatabaseError:
            raise
        except Exception as e:
            # Any failure of the refit ends tuning as one, rather than with a traceback.
            raise self._refit_error(e) from e

        self._refit_time, self._exhausted = result.cpu_time, False
        self._assessment_data, self._assessment = result.assessment, None

        if (made := result.progress.forecast) is not None and self._forecast_asked is not None:
            spacing = min(made.cpu_time / FORECAST_SHARE, FORECAST_MAX_INTERVAL)
            self._next_forecast = max(self._next_forecast, self._forecast_asked + spacing)

        self._note_progress(result.progress)
        self._plan(plan_adopt, self._token, result.assessment, [x[1] for x in self._unassessed[: self._submitted]])

    def _note_progress(self, progress: Progress) -> None:
        """Keep how far tuning has come by a refit, logging the sizes it settled or unsettled, and its forecast, if any.

        The first refit's is logged as where tuning starts from.
        """
        before, first = self.status.progress, self.status.forecast is None
        total = len(progress.sizes)
        made = progress.forecast
        self._emit(RefitEnded(progress))

        if made is not None:
            # The first forecast is worth seeing at once; the status gives the later ones.
            log = logger.info if first else logger.debug
            log(
                "Forecast the time left until every size is settled as {} ({}, rough), taking {} of a CPU to forecast",
                forecast_left(made, 0.0),
                format_count(made.runs, "run"),
                format_duration(made.cpu_time),
            )

        if before is None:
            logger.info("Starting with {} of {} settled", len(progress.settled), format_count(total, "size"))
            return

        if settled := progress.settled - before.settled:
            logger.info(
                "Settled {}, so {} of {} are settled",
                format_sizes(settled),
                len(progress.settled),
                format_count(total, "size"),
            )

        if unsettled := before.settled - progress.settled:
            logger.info(
                "{} no longer settled, so {} of {} are settled",
                format_sizes(unsettled),
                len(progress.settled),
                format_count(total, "size"),
            )

    def _plan[T](self, function: Callable[..., T], /, *args: object) -> T:
        """Call a function in the process choosing the runs, and wait for it.

        Returns:
            T: What it returns.

        Raises:
            RefitError: If the process can't be started or fails, or the function fails in it.
        """
        try:
            if self._chooser is None:
                self._chooser = concurrent.futures.ProcessPoolExecutor(1, initializer=start_worker)

            return self._chooser.submit(function, *args).result(timeout=PLAN_TIMEOUT)
        except Exception as e:
            # Choosing here instead would delay the threads timing the runs, and so skew the costs.
            msg = f"The process choosing the runs failed: {str(e) or type(e).__name__}"
            raise RefitError(msg) from e

    def _choose(self, in_flight: Sequence[Sample], time_left: float | None) -> Candidate | None:
        """Choose the next run, if any, the runs being made given in the order they started (Planner.next_run).

        Returns:
            Candidate | None: The run, or None if none is worth making.

        Raises:
            RefitError: If the process choosing the runs fails.
        """
        return self._plan(plan_next_run, self._token, list(in_flight), time_left)

    @staticmethod
    def _refit_error(error: Exception) -> RefitError:
        """Describe a failure of the process refitting the costs.

        Returns:
            RefitError: The error.
        """
        # Refitting here instead would delay the threads timing the runs, and so skew the costs.
        return RefitError(f"The process refitting the costs failed: {str(error) or type(error).__name__}")

    def close(self) -> None:
        """Stop the processes the costs are refitted and the runs chosen in, if any."""
        for pool in (self._fitter, self._chooser):
            if pool is not None:
                pool.shutdown(cancel_futures=True)

        self._fitter = self._chooser = None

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

    def _run(self, sample: Sample, n: int) -> MethodRun:
        """Make a run as a job of its own holding its CPUs, recording it as a tuning run.

        Returns:
            MethodRun: How the run ended.

        Raises:
            ToolFailure: If the tool fails.
            ToolError: If the tool has now failed too many times in a row.
            Interrupted: If the tool was abandoned.
        """
        with self._pool.job(sample.threads):
            return self._run_method(sample, n)

    def _run_method(self, sample: Sample, n: int) -> MethodRun:
        """Run a sample's method on a composite with the current job's threads, recording it as a tuning run.

        Returns:
            MethodRun: How the run ended.

        Raises:
            ToolFailure: If the tool fails.
            ToolError: If the tool has now failed too many times in a row.
            Interrupted: If the tool was abandoned.
        """
        method = sample.step.method
        yafu = self._config.yafu_paths._replace(work=self._config.tune_work_path)

        if method == "tf":
            return run_tf(n, self._runs)

        if method == "ecm":
            b1 = cast("int", sample.step.b1)
            return run_ecm(n, sample.curves, b1, yafu, self._runs, check=sample.check_curves is not None)[0]

        if method == "nfs_cado":
            if self._config.cado_nfs_path is None:  # pragma: no cover (validate_arguments requires it)
                msg = "CADO-NFS is not configured"
                raise ToolFailure(msg)

            return run_nfs_cado(n, self._config.cado_nfs_path, self._config.tune_work_path, self._runs)

        return run_yafu_method(n, "nfs" if method == "nfs_yafu" else method, yafu, self._runs)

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

            if self._assessment_data is not None:
                self.outcome = self._plan(plan_outcome, self._token)
        except RefitError as e:
            # A signal ending tuning reaches the whole process group, which may end the processes it works in first.
            if not self._interrupts.interrupted:
                raise

            logger.debug("{}, as tuning was interrupted", e)
            self._interrupted = True
        finally:
            self.close()

        if self._tool_error is not None:
            raise self._tool_error

        if self._unversioned:
            return ExitStatus.TOOL_FAILURE

        if self._interrupted or self._interrupts.interrupted:
            logger.warning("Tuning was interrupted, and carries on from its recorded runs when run again")
            return ExitStatus.INTERRUPTED

        self._log_outcome()

        return ExitStatus.SUCCESS

    @property
    def timed_out(self) -> bool:
        """Whether tuning stopped at its time limit: it passed it, or the runs still needed would end after it.

        Tuning interrupted, or stopped as a tool failed, didn't stop at its time limit, whatever runs remain.
        """
        if self._interrupted or self._interrupts.interrupted or self.failure is not None:
            return False

        return self._timed_out or (self._args.time_limit is not None and self.outcome is not None and self.outcome.more)

    @property
    def failure(self) -> str | None:
        """Why tuning stopped as a tool failed, if it did."""
        if self._tool_error is not None:
            return str(self._tool_error)

        return "CADO-NFS's revision couldn't be read" if self._unversioned else None

    def _log_outcome(self) -> None:
        """Log whether every size was settled, and if not, why tuning stopped, as the report gives it in full.

        The terms given up on are warned of only where they keep a size from settling (unsettled_reasons).
        """
        assessment = self.assessment

        if assessment is None or self.outcome is None:  # pragma: no cover (run refits before it makes any run)
            return

        reasons = unsettled_reasons(assessment, self.blocked, timed_out=self.timed_out)
        excluded = [d for d, x in reasons.items() if all(r.kind == "excluded" for r in x)]
        unsettled = [d for d in reasons if d not in excluded]
        given_up = {
            (d, r.step)
            for d, x in reasons.items()
            for r in x
            if r.kind == "too_noisy" or (r.kind == "unmeasurable" and r.detail == "given_up")
        }

        if not reasons:
            logger.info("Every size is settled")
        elif not unsettled:
            logger.info(
                "Every size is settled but for the steps --methods leaves out, at {}",
                format_count(len(excluded), "size"),
            )
        elif any(r.kind == "time_limit" for x in reasons.values() for r in x):
            logger.info("Stopped at the time limit with {} not settled", format_count(len(unsettled), "size"))
        else:
            logger.warning(
                "Stopped with {} not settled, which more runs wouldn't settle", format_count(len(unsettled), "size")
            )

        if given_up:
            logger.warning(
                "Runs didn't narrow the cost of {} enough to settle {}, so tuning stopped making them",
                ", ".join(sorted({x for _, x in given_up})),
                format_count(len({d for d, _ in given_up}), "size"),
            )
        elif self.blocked:
            logger.debug(
                "Gave up on {} that runs didn't narrow, none of which keeps a size from settling",
                format_count(len(self.blocked), "cost"),
            )

        if assessment.unrun:
            logger.info(
                "{} {} among the methods tuned, so {} cost isn't measured where it is eligible",
                ", ".join(METHOD_NAMES[x] for x in assessment.unrun),
                pluralize(len(assessment.unrun), "isn't", "aren't"),
                pluralize(len(assessment.unrun), "its", "their"),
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

        A refit runs while the runs do, holding a CPU of its own, so that the other CPUs needn't wait for it: until it
        ends, the runs that ended since the last one began count as being made. A refit due takes the next CPU to come
        free, before any run (_refit_due). Tuning ends only once a refit made after every run ended needs no more.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the costs can't be refitted.
        """
        while True:
            self._start_runs(executor)
            self._start_refit()

            if not self._running and self._pending is None:
                break

            # The runs' futures and the refit's are waited on together, whatever their results.
            waiting = {cast("concurrent.futures.Future[object]", x) for x in self._running}

            if self._pending is not None:
                waiting.add(cast("concurrent.futures.Future[object]", self._pending))

            timeout = max(self._next_status - time.monotonic(), 0.0)
            done, _ = concurrent.futures.wait(waiting, timeout, return_when=concurrent.futures.FIRST_COMPLETED)
            ended = False

            for future in done:
                if self._pending is not None and future is self._pending:
                    pending, self._pending = self._pending, None
                    self._take_refit(pending)
                    self._unassessed = self._unassessed[self._submitted :]
                    self._submitted = 0
                else:
                    self._finish_run(cast("concurrent.futures.Future[MethodRun]", future))
                    ended = True

            if ended:
                self._check_runs()

            if time.monotonic() >= self._next_status:
                self._log_status()

    def _log_status(self) -> None:
        """Log what tuning is doing and how far it has come, unless a dashboard shows it, and when to next."""
        if not self.status_shown():
            now = time.time()
            lines = [self.status.summary(now), *(f"  {x}" for x in self.status.job_lines(now))]
            logger.info("{}", "\n".join(lines))

        self._next_status = time.monotonic() + STATUS_INTERVAL

    def _check_runs(self) -> None:
        """Check the runs that have finished, stopping new runs if their costs can't be used.

        A run of CADO-NFS whose revision couldn't be read can't be costed, as it can't be told apart from runs of other
        revisions. A run of at least CONTENDED_MIN_TIME that spent much of its time off the CPUs its threads could use
        is warned about, as other work may be competing for the CPUs, which inflates costs, and its cost is left out
        (costs.contended). Trial factoring, which takes milliseconds, isn't checked, nor is a run whose CPU time isn't
        known, as CADO-NFS's isn't on POSIX systems other than Linux.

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
                "list[tuple[int, str, int, float, float]]",
                db.execute(
                    "SELECT id, method, digits, cpu_time, wall_time * threads FROM runs "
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
            # Any later run of the session is recorded after these, so has a larger id than any run now has.
            (last,) = cast("tuple[int | None]", db.execute("SELECT MAX(id) FROM runs").fetchone())

        self._last_checked = last or self._last_checked

        for _, method, digits, cpu_time, capacity in contended:
            logger.warning(
                "{} at {} digits spent only {:.0%} of its time on a CPU, so other work may be competing for the CPUs",
                METHOD_NAMES.get(method, method),
                digits,
                cpu_time / capacity,
            )

        if unversioned and not self._unversioned:
            logger.error("CADO-NFS's revision couldn't be read, so its costs can't be fitted, and tuning can't go on")
            self._unversioned = True

    def _start_runs(self, executor: concurrent.futures.Executor) -> None:
        """Start the runs the planner chooses while their CPUs are free, unless runs are to stop.

        A refit due takes a free CPU first. A run needing more CPUs than are free waits for them, nothing else starting
        meanwhile. With every CPU held, the planner isn't asked, as no run could start.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process refitting the costs or choosing the runs fails.
        """
        if self._assessment_data is None:  # pragma: no cover (run refits before it starts any run)
            return

        while True:
            if self._stopping():
                self._waiting = False
                self._wait("as no more runs are started")
                return

            self._start_refit()

            if (free := self._config.max_threads - self._held()) <= 0:
                return

            in_flight = self._counted()
            choice = self._choose(in_flight, self._time_left())
            self._exhausted = choice is None
            self._waiting = choice is not None and choice.sample.threads > free

            if choice is None:
                self._log_idle(free, len(in_flight))
            elif self._waiting:
                self._wait(f"kept for {choice.sample} until {choice.sample.threads} CPUs are free")

            if choice is None or self._waiting:
                return

            sample = choice.sample
            n = self._composite(sample.digits)

            if choice.wall is None:
                logger.info("Running {}, whose time can't be predicted, as its step has no runs yet", sample)
            elif choice.wall >= LONG_RUN_TIME:
                logger.info("Running {}, expected to take about {}", sample, format_duration(choice.wall))
            else:
                logger.info("Running {}", sample)

            future = executor.submit(self._run, sample, n)
            self._running[future] = choice
            self._started_at[future] = self._started
            self._began[future] = time.monotonic()
            self._emit(RunStarted(self._started, str(sample), sample.threads, choice.wall, time.time()))
            self._started += 1

    def _log_idle(self, free: int, in_flight: int) -> None:
        """Log why free CPUs wait, as the planner chose no run, once for each change of what they wait for.

        They wait either for the refit running, or for the runs being made, which are expected to narrow what runs can
        until the next refit. The status is told why as it changes (_wait).
        """
        state = (free, in_flight, self._pending is not None)
        self._wait(
            "until the refit running ends"
            if self._pending is not None
            else "as the runs being made are expected to do what runs can until the next refit"
        )

        if state == self._idle:
            return

        self._idle = state

        if self._pending is not None:
            logger.debug("No run to start on {} until the refit running ends", format_count(free, "free CPU"))
        else:
            logger.debug(
                "No run to start on {}: the {} being made are expected to do what runs can until the next refit",
                format_count(free, "free CPU"),
                format_count(in_flight, "run"),
            )

    def _wait(self, reason: str) -> None:
        """Note why the free CPUs wait, if it changed."""
        if reason != self.status.waiting:
            self._emit(Waiting(reason))

    def _counted(self) -> list[Sample]:
        """Give the runs counted as being made, those running and those ended since the refit began, as they started.

        So the planner is given the runs it was given before with those started since after them, and narrows its
        terms by the new ones alone (Planner.next_run), until a run fails, as it is no longer counted.

        Returns:
            list[Sample]: The runs.
        """
        running = [(self._started_at.get(future, -1), x.sample) for future, x in self._running.items()]
        ended = [(started, sample) for started, sample, _ in self._unassessed]

        return [sample for _, sample in sorted([*running, *ended], key=operator.itemgetter(0))]

    def _finish_run(self, future: concurrent.futures.Future[MethodRun]) -> None:
        """Note how a run ended, logging a failure or a check, and keeping a tool's repeated failure or an interrupt."""
        choice = self._running.pop(future)
        sample = choice.sample
        started = self._started_at.pop(future, -1)
        held = (time.monotonic() - self._began.pop(future, time.monotonic())) * sample.threads

        try:
            run = future.result()
        except ToolFailure as e:
            self._emit(RunEnded(started, "failed"))
            logger.error("{}. Another composite will be run in its place", e)
        except ToolError as e:
            self._emit(RunEnded(started, "failed"))
            self._tool_error = self._tool_error or e
        except Interrupted:
            self._emit(RunEnded(started, "abandoned"))
            self._interrupted = True
        else:
            self._emit(RunEnded(started, "made"))
            self._unassessed.append((started, sample, held))

            # A check's own line gives its time, beside the estimate it checks.
            if choice.kind == "check":
                log_check(choice, run)
            else:
                log_finished(choice, run)


def log_finished(choice: Candidate, run: MethodRun) -> None:
    """Log that a run ended, with how long it took beside the time expected of it, and whether it found the factor.

    A run of a step that stops once it finds a factor (stops_on_factor) and found it stopped early, so its time is no
    guide to the step's, and it is said to have. A final method always finds it, so its runs aren't.
    """
    took = format_duration(run.execution_time)
    found = ", finding the factor" if stops_on_factor(choice.sample.step) and len(run.factors) > 1 else ""
    expected = "" if choice.wall is None else f" (expected {format_duration(choice.wall)})"

    logger.info("Finished {} in {}{}{}", choice.sample, took, expected, found)


def log_check(choice: Candidate, run: MethodRun) -> None:
    """Log how a check of ECM's estimates ended, beside what the runs but the checks made before it predicted.

    A check whose cost lies outside the interval a single run's lies in by that estimate (Candidate.held_out) is warned
    of, as the cost of ECM extrapolated from tuning's batches may then be off near its level; the report at the end
    judges every check again by the same rule, from every run made by then. A check that found the factor stopped
    early, so it checks nothing, and another is made in its place (planner._checks).
    """
    sample = choice.sample

    if len(run.factors) > 1:
        logger.info("{} found the factor, so it checks nothing, and another will be run in its place", sample)
        return

    held_out = choice.held_out or HeldOutEstimate()
    b1, curves = sample.step.b1 or 0, sample.check_curves or 0
    check = CheckResult(
        b1, sample.digits, curves, run.execution_time * run.threads, held_out.estimate, held_out.interval
    )
    name = f"t{check.level}" if check.level is not None else f"B1 = {check.b1}"
    what = f"ECM {name} ({format_count(check.curves, 'curve')}) at {check.digits} digits"
    actual = format_duration(check.actual)

    if check.estimate is None or check.interval is None:
        logger.info("Checked {}: it took {}, and no other runs are near it to compare with", what, actual)
        return

    args = (what, actual, check.actual / check.estimate, format_duration(check.estimate))
    low, high = (format_duration(x) for x in check.interval)

    if check.within:
        logger.info(
            "Checked {}: it took {}, {:.2f} times the {} estimated, within the 95% interval of a run, {} to {}",
            *args,
            low,
            high,
        )
    else:
        logger.warning(
            "Checked {}: it took {}, {:.2f} times the {} estimated, outside the 95% interval of a run, {} to {}, so "
            "ECM's costs near this level, extrapolated from tuning's batches of a few curves, may be off about as much",
            *args,
            low,
            high,
        )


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


def show_dashboard(args: Arguments, config: Config, tuner: Tuner) -> contextlib.AbstractContextManager[object]:
    """Show the dashboard while tuning runs, if asked for and standard error is a terminal, in place of status lines.

    Returns:
        AbstractContextManager[object]: Shows the dashboard while open, if it is to be shown.
    """
    if not args.dashboard:
        return contextlib.nullcontext()

    if not dashboard_available():
        logger.warning("The dashboard is shown only where standard error is a terminal, so the log is shown alone")
        return contextlib.nullcontext()

    header = Header(args.min_digits, args.max_digits, config.max_threads, args.precision / 100)
    stack = contextlib.ExitStack()

    try:
        board = stack.enter_context(dashboard(header, tuner.status, start_display, config.log_level))
    except OSError as e:
        logger.warning("Unable to start the dashboard's process, so the log is shown alone: {}", e)
        return contextlib.nullcontext()

    tuner.listen(board.send)
    tuner.status_shown = lambda: board.alive

    return stack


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
    build = probe_yafu(config.yafu_paths._replace(work=config.tune_work_path))
    yafu = build.version

    # Costs are compared only between runs of the same YAFU, so runs of an unknown one can't be used.
    if yafu is None:
        logger.error("Tuning needs YAFU's version, which it doesn't report if yafu.ini silences it")
        return ExitStatus.INVALID_INPUT

    versions = Versions(cpu_model(), yafu, None)
    production = production or config

    if args.plan:
        if args.dashboard:
            logger.warning("--dashboard shows nothing with --plan, which makes no runs")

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
        rho_polynomials=build.rho_polynomials,
        pm1=build.pm1,
    )
    runs = RunLog(database, start_session(database, info), tuning=True)
    tuner = Tuner(
        args, config, production=production, database=database, runs=runs, versions=versions, interrupts=interrupts
    )

    with show_dashboard(args, config, tuner):
        try:
            status = tuner.run()
        except ToolError as e:
            logger.critical("{}", e)
            status = ExitStatus.TOOL_FAILURE
        except RefitError as e:
            logger.critical("{}", e)
            status = ExitStatus.INTERNAL_ERROR

    runs.raise_if_failed()

    report(tuner.assessment, tuner.blocked, timed_out=tuner.timed_out, failure=tuner.failure)

    # The checks are judged once, as tuning ends, against what the runs but the checks predict of them. They come after
    # the report, so that if they can't be judged, the report is still printed.
    checks = () if tuner.assessment is None else check_results(load_cost_runs(database, versions), tuner.setup)
    print_checks(checks)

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
