# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""The tune command, which measures the cost of each factoring step on generated composites."""

from __future__ import annotations

import concurrent.futures
import dataclasses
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

    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from factortool.config import Config
    from factortool.costs import CostEstimate, StepFit

import click

from loguru import logger

from factortool.arguments import CONTEXT_SETTINGS, CommaSeparated, ConfigArguments, config_options, parse_command
from factortool.benchmark.composites import balanced_semiprime
from factortool.cli.main import validate_tools
from factortool.config import load_config
from factortool.constants import ECM_CURVES
from factortool.costs import (
    CONTENDED_MIN_TIME,
    CONTENDED_SERIAL_SHARE,
    CONTENDED_SHARE,
    ECM_STARTUP_B1,
    Step,
    Versions,
    fit_costs,
    latest_cado_nfs_version,
    load_tuning_runs,
    usable_runs,
)
from factortool.database import DatabaseError, StateDatabase, UnusableDatabaseError
from factortool.exit_status import ExitStatus
from factortool.interrupt import Interrupted, InterruptState
from factortool.jobs import CpuPool
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.number import run_ecm, run_nfs_cado, run_tf, run_yafu_method
from factortool.runs import RunLog, SessionInfo, cpu_model, start_session
from factortool.tools import ToolError, ToolFailure, abandon_tools, yafu_version
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    METHOD_NAMES,
    PRETESTS,
    TUNE_METHODS,
    Need,
    Planner,
    Sample,
    TuneMethod,
    ecm_batch,
    ecm_level_estimate,
    ecm_step,
)
from factortool.util import format_count, remove_stale_work_dirs, setup_logger

# The smallest size tuned, below which every step takes next to no time.
MIN_TUNE_DIGITS = 20

# Contended runs at least this many seconds long are each warned about, and shorter ones, which may be many when
# other work competes for the CPUs, only once for each method as the first is found, and counted at the end.
CONTENDED_WARN_TIME = 1.0

# The ECM level each B1 belongs to, to name ECM's steps by.
ECM_LEVELS: dict[int, int] = {b1: level for level, (_, b1) in ECM_CURVES.items()}


@dataclass(frozen=True, kw_only=True)
class Arguments(ConfigArguments):
    """Arguments of the tune command."""

    min_digits: int
    max_digits: int
    methods: tuple[TuneMethod, ...] | None
    time_limit: float | None
    precision: float


COMMAND = click.Command(
    "tune",
    help=(
        "Measure how long each factoring step takes over a range of sizes, on generated balanced semiprimes, "
        "running one single-threaded job on each CPU as factortool does, until each cost that decides how numbers "
        "are factored is known closely. The runs are recorded in the state database, so a run repeated or "
        "interrupted carries on where it left off."
    ),
    context_settings=CONTEXT_SETTINGS,
    params=[
        click.Option(
            ["--min-digits"], type=click.IntRange(min=MIN_TUNE_DIGITS), required=True, help="Smallest size to tune"
        ),
        click.Option(
            ["--max-digits"], type=click.IntRange(min=MIN_TUNE_DIGITS), required=True, help="Largest size to tune"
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
            help="How closely each cost must be known, as a percentage of it, at 95% confidence",
        ),
        click.Option(
            ["--time-limit"],
            type=click.FloatRange(min=0, min_open=True),
            help="Seconds after which no more runs are started",
        ),
        *config_options("Number of CPUs to tune on, each running one job (overrides max_threads in config)"),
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
    """Reject a range of fewer than two sizes, and methods the configuration doesn't enable."""
    if args.max_digits <= args.min_digits:
        logger.error(
            "--max-digits ({}) must be above --min-digits ({}), as costs are fitted across sizes",
            args.max_digits,
            args.min_digits,
        )
        sys.exit(ExitStatus.INVALID_INPUT)

    if disabled := [method for method in args.methods or () if method not in configured_methods(config)]:
        logger.error(
            "{} must be enabled in the configuration to be tuned", ", ".join(METHOD_NAMES[x] for x in disabled)
        )
        sys.exit(ExitStatus.INVALID_INPUT)

    if config.max_threads > (available := os.process_cpu_count() or 1):
        logger.warning(
            "Tuning with {}, but only {} available, so the jobs will contend for them",
            format_count(config.max_threads, "job"),
            format_count(available, "CPU is", "CPUs are"),
        )


def composite(digits: int, index: int) -> int:
    """Generate one of the composites of a size, a different one for each index.

    Returns:
        int: The composite, a balanced semiprime.
    """
    # ruff: ignore[suspicious-non-cryptographic-random-usage] (The composites needn't be unpredictable)
    return balanced_semiprime(digits, random.Random(f"tune:{digits}:{index}"))


@dataclass(frozen=True)
class Refit:
    """The costs fitted from the tuning runs, the sizes each step has runs at, and those of its runs that stopped early.

    The sizes are given with repeats, and count a run that stopped early, finding a factor, as made, though it isn't
    fitted, so that the step's need for runs there can be judged from how many do.
    """

    fits: dict[Step, StepFit]
    sizes: dict[Step, list[int]]
    split: dict[Step, list[int]]


# The database each refitting process reads, opened once.
_refit_databases: dict[Path, StateDatabase] = {}


def refit(path: Path, versions: Versions) -> Refit:
    """Fit the costs from every tuning run made on the given CPU with the given YAFU and the latest CADO-NFS.

    Args:
        path: The state database.
        versions: The CPU and YAFU whose runs are fitted.

    Returns:
        Refit: The fits, the sizes each step has runs at, and those at which its runs stopped early.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    if (database := _refit_databases.get(path)) is None:
        database = _refit_databases[path] = StateDatabase(path)

    costs = load_tuning_runs(database, dataclasses.replace(versions, cado_nfs=latest_cado_nfs_version(database)))
    usable = usable_runs(costs)
    stopped = [run for run in costs if run.stopped]
    sizes: defaultdict[Step, list[int]] = defaultdict(list)
    split: defaultdict[Step, list[int]] = defaultdict(list)

    for run in [*usable, *stopped]:
        sizes[run.step].append(run.digits)

    for run in stopped:
        split[run.step].append(run.digits)

    return Refit(fit_costs(usable), dict(sizes), dict(split))


def _leave_signals_to_parent() -> None:
    """Ignore the signals a terminal sends its whole process group, which tuning itself handles."""
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)

    if sys.platform != "win32":  # pragma: no branch (Windows has no SIGHUP)
        _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)


class RefitError(Exception):
    """The costs couldn't be refitted in a process of their own."""


class Tuner:
    """Makes the runs the planner asks for, one single-threaded job on each CPU, until none are needed.

    The costs are refitted in a process of their own: a run's time is measured in the thread that waits for its tool,
    and refitting in this process would hold the interpreter's lock, delaying the thread, and so add to short runs'
    times.
    """

    def __init__(  # ruff: ignore[too-many-arguments] (What a tuning session works with)
        self,
        args: Arguments,
        config: Config,
        *,
        database: StateDatabase,
        runs: RunLog,
        versions: Versions,
        interrupts: InterruptState,
    ) -> None:
        """Initialize the tuner for a session."""
        self._args: Arguments = args
        self._config: Config = config
        self._database: StateDatabase = database
        self._runs: RunLog = runs
        self._versions: Versions = versions
        self._interrupts: InterruptState = interrupts
        self._pool: CpuPool = CpuPool(config.max_threads)
        self.planner: Planner = Planner(
            args.min_digits,
            args.max_digits,
            args.methods or configured_methods(config),
            config.final_methods,
            args.precision / 100,
        )

        self._lock: threading.Lock = threading.Lock()
        self._next_index: dict[int, int] = {}
        self._start: float = time.monotonic()
        self._running: dict[concurrent.futures.Future[None], Need] = {}
        self._tool_error: ToolError | None = None
        self._interrupted: bool = False
        self._unversioned: bool = False
        self._last_checked: int = 0

        # The contended runs shorter than CONTENDED_WARN_TIME found so far, by method, which are warned about together.
        self._short_contended: Counter[str] = Counter()

        self._fitter: concurrent.futures.ProcessPoolExecutor | None = None

        self.sizes: dict[Step, list[int]] = {}
        self.split: dict[Step, list[int]] = {}
        self.fits: dict[Step, StepFit] = {}

    def refresh(self) -> None:
        """Fit the costs again from every tuning run made on this machine with these tools, in a process of their own.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the process can't be started or fails.
        """
        try:
            if self._fitter is None:
                self._fitter = concurrent.futures.ProcessPoolExecutor(1, initializer=_leave_signals_to_parent)

            result = self._fitter.submit(refit, self._database.path, self._versions).result()
        except DatabaseError:
            raise
        except (BrokenProcessPool, OSError) as e:
            # Refitting here instead would delay the threads timing the runs, and so skew the costs.
            msg = f"The process refitting the costs failed: {str(e) or type(e).__name__}"
            raise RefitError(msg) from e

        self.fits, self.sizes, self.split = result.fits, result.sizes, result.split

    def close(self) -> None:
        """Stop the process the costs are refitted in, if any."""
        if self._fitter is not None:
            self._fitter.shutdown(cancel_futures=True)
            self._fitter = None

    def sampled(self, running: Sequence[Sample]) -> dict[Step, list[int]]:
        """Give the sizes each step has been run at, or is being run at.

        Returns:
            dict[Step, list[int]]: The sizes of each step, with repeats.
        """
        sizes: defaultdict[Step, list[int]] = defaultdict(list)

        for step, step_sizes in self.sizes.items():
            sizes[step].extend(step_sizes)

        for sample in running:
            sizes[sample.step].append(sample.digits)

        return dict(sizes)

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
        """Make a run as a job of its own holding one CPU, recording it as a tuning run.

        Raises:
            ToolFailure: If the tool fails.
            ToolError: If the tool has now failed too many times in a row.
            Interrupted: If the tool was abandoned.
        """
        method = sample.step.method
        yafu = self._config.yafu_paths._replace(work=self._config.tune_work_path)

        with self._pool.job(1):
            if method == "tf":
                _ = run_tf(n, self._runs)
            elif method == "ecm_startup":
                _ = run_ecm(n, 1, ECM_STARTUP_B1, yafu, self._runs)
            elif method == "ecm":
                if sample.level is None:  # pragma: no cover (the planner gives ECM's samples a level)
                    msg = f"{sample} has no level of ECM to run"
                    raise ToolFailure(msg)

                _ = run_ecm(n, ecm_batch(sample.level), ECM_CURVES[sample.level][1], yafu, self._runs)
            elif method == "nfs_cado":
                if self._config.cado_nfs_path is None:  # pragma: no cover (validate_arguments requires it)
                    msg = "CADO-NFS is not configured"
                    raise ToolFailure(msg)

                _ = run_nfs_cado(n, self._config.cado_nfs_path, self._config.tune_work_path, self._runs)
            else:
                _ = run_yafu_method(n, "nfs" if method == "nfs_yafu" else method, yafu, self._runs)

    def _stopping(self) -> bool:
        """Whether to start no more runs: once interrupted, past the time limit, or a tool can't go on.

        Returns:
            bool: True if no more runs are to be started.
        """
        limit = self._args.time_limit

        if self._tool_error is not None or self._unversioned or self._interrupts.stop_fetching:
            return True

        return limit is not None and time.monotonic() - self._start >= limit

    def run(self) -> ExitStatus:
        """Make the runs needed, as many at once as there are CPUs, refitting the costs as each one ends.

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

        if needed := self.planner.needs(self.fits, self.sampled([]), self.split):
            steps = len({x.sample.step for x in needed})
            logger.info("Stopped at the time limit, with {} still needed", format_count(steps, "step"))
        elif unrun := self.planner.unrun_dependencies(self.fits):
            logger.warning(
                "Stopped with nothing left to run, but {} has no runs and isn't being run, so the choice of final "
                "method and ECM's levels are unknown where it is eligible",
                ", ".join(METHOD_NAMES[x] for x in unrun),
            )
        else:
            logger.info("Every cost is known closely enough")

        return ExitStatus.SUCCESS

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
        """Start runs as CPUs come free, and refit the costs as each run ends, until no runs are needed or running.

        Raises:
            DatabaseError: If the runs cannot be read.
            RefitError: If the costs can't be refitted.
        """
        while True:
            self._start_runs(executor)

            if not self._running:
                break

            done, _ = concurrent.futures.wait(self._running, return_when=concurrent.futures.FIRST_COMPLETED)

            for future in done:
                self._finish_run(future)

            self.refresh()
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
        """Start the runs needed on the CPUs that are free, or those that may be needed next, unless runs are to stop.

        Raises:
            DatabaseError: If the runs cannot be read.
        """
        while len(self._running) < self._config.max_threads and not self._stopping():
            running = [x.sample for x in self._running.values()]
            provisional = [x.sample for x in self._running.values() if x.provisional]
            need = self.planner.next_need(self.fits, self.sampled(running), running, self.split, provisional)

            if need is None:
                return

            sample = need.sample
            n = self._composite(sample.digits)
            logger.info("Running {}{}", sample, ", provisionally" if need.provisional else "")
            self._running[executor.submit(self._run, sample, n)] = need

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


def step_name(step: Step) -> str:
    """Name a step for the report, giving ECM's level.

    Returns:
        str: The name.
    """
    if step.b1 is None:
        return METHOD_NAMES[step.method]

    level = ECM_LEVELS.get(step.b1)

    return f"ECM t{level}" if level is not None else f"ECM B1={step.b1}"


def step_estimate(fits: Mapping[Step, StepFit], step: Step, digits: int) -> CostEstimate:
    """Estimate a fitted step's cost at a size for the report, projected if needed: for ECM, of running a level in full.

    Returns:
        CostEstimate: The estimate.
    """
    if step.b1 is not None and (level := ECM_LEVELS.get(step.b1)) is not None:
        estimate = ecm_level_estimate(fits, level, digits)

        if estimate is not None:  # pragma: no branch (levels are given only where the start-up is fitted)
            return estimate

    return fits[step].project(digits)


def step_order(step: Step) -> tuple[int, int]:
    """Order the steps of the report as factortool runs them.

    Returns:
        tuple[int, int]: The sort key.
    """
    methods = [*PRETESTS, "ecm_startup", "ecm", "siqs", "nfs_yafu", "nfs_cado"]

    return methods.index(step.method) if step.method in methods else len(methods), step.b1 or 0


def report_sizes(min_digits: int, max_digits: int) -> list[int]:
    """Choose the sizes the report gives costs at: the ends of the range and each multiple of ten between.

    Returns:
        list[int]: The sizes.
    """
    return sorted({min_digits, max_digits, *range(-(-min_digits // 10) * 10, max_digits, 10)})


# The widest interval the report gives as a percentage: wider ones say only that the cost is barely known.
REPORT_MAX_WIDTH = 9.99


def format_cost(estimate: CostEstimate) -> str:
    """Format a cost and how closely it is known for the report.

    An estimate beyond the sizes the step has runs at is given as "?", as the fit's shape may not hold there.

    Returns:
        str: The cost in seconds of a CPU, with the interval as a percentage.
    """
    if estimate.extrapolated:
        return "?"

    width = estimate.relative_width
    percentage = f">{REPORT_MAX_WIDTH * 100:.0f}" if width > REPORT_MAX_WIDTH else f"{width * 100:.0f}"

    return f"{estimate.cost:.3g}s ±{percentage}%"


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    """Lay out a table in columns as wide as their contents, the first left-aligned and the others right-aligned.

    Returns:
        list[str]: The lines of the table.
    """
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]

    return [
        "  " + "  ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(row, widths, strict=True)))
        for row in rows
    ]


def cost_table(tuner: Tuner, sizes: Sequence[int]) -> list[list[str]]:
    """Build the table of each step's fitted cost at the given sizes, giving ECM's levels only where they're in use.

    A level of ECM's cost is of running it in full, YAFU's start-up included.

    Returns:
        list[list[str]]: The table's rows, the first of them its headings.
    """
    fits: Mapping[Step, StepFit] = tuner.fits
    counts: defaultdict[Step, int] = defaultdict(int)

    for step, sizes_run in tuner.sizes.items():
        counts[step] += len(sizes_run)

    # Each level of ECM is given only where it is worth running, up to the first costing more than a final method.
    ecm_sizes = {
        ecm_step(level): set(x) for level, x in tuner.planner.ecm_sizes(fits, tuner.sampled([]), tuner.split).items()
    }
    rows = [["Step", "Runs", *(f"{d} digits" for d in sizes)]]

    for step in sorted(fits, key=step_order):
        shown = ecm_sizes.get(step, set()) if step.method == "ecm" else set(sizes)

        if not shown.intersection(sizes):
            continue

        cells = [format_cost(step_estimate(fits, step, d)) if d in shown else "-" for d in sizes]
        rows.append([step_name(step), str(counts[step]), *cells])

    return rows


def report(tuner: Tuner, min_digits: int, max_digits: int) -> None:
    """Print the fitted cost of each step at a few sizes, and the cheapest final method across the range."""
    fits: Mapping[Step, StepFit] = tuner.fits

    if not fits:
        print("No step has runs enough to be fitted yet.")
        return

    rows = cost_table(tuner, report_sizes(min_digits, max_digits))
    print(
        "Cost in seconds of a CPU of each step, with the 95% interval of the mean, ECM's levels where they're in use:"
    )

    for line in format_table(rows):
        print(line)

    if any("?" in row[2:] for row in rows):
        print("  ?: beyond the sizes the step has runs at, where its fit can't be relied on.")

    print()
    print("Cheapest final method:")

    segments: list[tuple[str, int, int]] = []

    for digits in range(min_digits, max_digits + 1):
        cheapest = tuner.planner.cheapest_final(fits, digits)
        name = "unknown" if cheapest is None else METHOD_NAMES[cheapest[0]]

        if segments and segments[-1][0] == name:
            segments[-1] = (name, segments[-1][1], digits)
        else:
            segments.append((name, digits, digits))

    for name, first, last in segments:
        print(f"  {first}-{last} digits: {name}")

    needed = tuner.planner.needs(fits, tuner.sampled([]), tuner.split)
    unrun = tuner.planner.unrun_dependencies(fits)
    print()

    if needed:
        print(f"{format_count(len({x.sample.step for x in needed}), 'step still needs', 'steps still need')} runs.")
    elif unrun:
        print(f"{', '.join(METHOD_NAMES[x] for x in unrun)} must be tuned too to settle every cost.")
    else:
        print("Every cost is known closely enough.")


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


def tune(args: Arguments, config: Config, database: StateDatabase, interrupts: InterruptState) -> ExitStatus:
    """Record a tuning session and make its runs, then report on the costs.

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

    info = SessionInfo(
        backend="tune",
        factoring_mode="standard",
        min_digits=args.min_digits,
        max_digits=args.max_digits,
        yafu_version=yafu,
    )
    runs = RunLog(database, start_session(database, info), tuning=True)
    versions = Versions(cpu_model(), yafu, None)
    tuner = Tuner(args, config, database=database, runs=runs, versions=versions, interrupts=interrupts)

    try:
        status = tuner.run()
    except ToolError as e:
        logger.critical("{}", e)
        status = ExitStatus.TOOL_FAILURE
    except RefitError as e:
        logger.critical("{}", e)
        status = ExitStatus.INTERNAL_ERROR

    runs.raise_if_failed()
    report(tuner, args.min_digits, args.max_digits)

    return status


def run_session(args: Arguments, config: Config) -> ExitStatus:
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
        return tune(args, config, database, interrupts)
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

    config = load_config(args.config_path, log_level=args.log_level, max_threads=args.max_threads)

    setup_logger(config.log_level)

    validate_arguments(args, config)
    validate_tools(config)

    with lock_tuning(config):
        remove_stale_work_dirs(config.tune_work_path)
        status = run_session(args, config)

    if status != ExitStatus.SUCCESS:
        sys.exit(status)
