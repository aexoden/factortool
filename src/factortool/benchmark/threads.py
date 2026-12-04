# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""Utility for finding how best to divide a number of CPUs between concurrent ECM, SIQS or NFS jobs."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import itertools
import os
import random
import statistics
import sys
import threading
import time

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, get_args, override

if TYPE_CHECKING:
    import contextlib

    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

import click

from loguru import logger
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

from factortool.arguments import CONTEXT_SETTINGS, CommaSeparated, config_options, parse_command
from factortool.benchmark.composites import MIN_DIGITS, balanced_semiprime
from factortool.cli.main import validate_tools
from factortool.config import Config, load_config
from factortool.constants import ECM_CURVES, FINAL_METHOD_NAMES, NFS_CADO_MIN_DIGITS, NFS_YAFU_MIN_DIGITS
from factortool.exit_status import ExitStatus
from factortool.interrupt import Interrupted, InterruptState
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.number import check_yafu_nfs_output, ecm_command, yafu_options
from factortool.tools import (
    ToolError,
    ToolFailure,
    abandon_tools,
    parse_yafu_ecm_curves,
    run_cado_nfs,
    run_yafu,
)
from factortool.util import (
    LogLevel,
    format_count,
    format_number,
    remove_stale_work_dirs,
    safe_write,
    setup_logger,
)

Method = Literal["siqs", "nfs_yafu", "nfs_cado", "ecm"]

METHODS: tuple[Method, ...] = get_args(Method)

METHOD_NAMES: dict[str, str] = {**FINAL_METHOD_NAMES, "ecm": "ECM"}

# The smallest composite each method can be timed on. ECM also needs composites large for its level.
METHOD_MIN_DIGITS: dict[Method, int] = {
    "siqs": MIN_DIGITS,
    "nfs_yafu": NFS_YAFU_MIN_DIGITS,
    "nfs_cado": NFS_CADO_MIN_DIGITS,
    "ecm": MIN_DIGITS,
}

# How many digits the factors of a composite ECM is timed on must have beyond its level, so that it is unlikely to find
# one and stop before running every curve.
ECM_FACTOR_MARGIN = 10

# The curves YAFU's AVX-ECM runs at once on each thread, rounding up a count that isn't a multiple.
AVX_ECM_CURVES_PER_THREAD = 8


def ecm_min_digits(level: int) -> int:
    """Give the smallest composite ECM can be timed on at a level, its factors being ECM_FACTOR_MARGIN digits larger.

    Returns:
        int: The digit count.
    """
    return 2 * (level + ECM_FACTOR_MARGIN)


def available_cpus() -> int:
    """Count the CPUs this process may run on, which taskset and similar tools restrict.

    Returns:
        int: The number of CPUs.
    """
    return os.process_cpu_count() or 1


def available_cpu_set() -> str:
    """Describe the CPUs this process may run on, such as "0-3,16-19", or only their number where that isn't known.

    Returns:
        str: The description.
    """
    if sys.platform != "linux":
        return format_count(available_cpus(), "CPU")

    ranges: list[str] = []

    # Consecutive CPUs share the difference between their number and their position.
    for _, group in itertools.groupby(enumerate(sorted(os.sched_getaffinity(0))), lambda item: item[1] - item[0]):
        run = [cpu for _, cpu in group]
        ranges.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")

    return ",".join(ranges)


def _default_cpus() -> str:
    """Give the number of available CPUs as the default for --cpus.

    Returns:
        str: The number, as it would be given on the command line.
    """
    return str(available_cpus())


@dataclass(frozen=True, kw_only=True)
class Arguments:
    """Arguments of the thread benchmark."""

    config_path: Path
    log_level: LogLevel | None
    methods: tuple[Method, ...]
    digits: tuple[int, ...]
    ecm_levels: tuple[int, ...] | None
    curves: int | None
    cpus: tuple[int, ...]
    composites: int | None
    rounds: int
    seed: int
    results_path: Path | None


COMMAND = click.Command(
    "benchmark-threads",
    help=(
        "Time ECM, SIQS, YAFU NFS and CADO-NFS on generated balanced semiprimes with each way of dividing a number of "
        "CPUs between jobs run at once, every way factoring the same composites. Measurements are kept, so a run "
        "repeated or interrupted carries on where it left off."
    ),
    context_settings=CONTEXT_SETTINGS,
    params=[
        click.Option(["--methods"], type=CommaSeparated(click.Choice(METHODS)), default="siqs", help="Methods to time"),
        click.Option(
            ["--digits"],
            metavar="N[,...]",
            type=CommaSeparated(click.IntRange(min=MIN_DIGITS)),
            required=True,
            help="Digit counts of the composites",
        ),
        click.Option(
            ["--ecm-levels"],
            metavar="N[,...]",
            type=CommaSeparated(click.IntRange(min=min(ECM_CURVES), max=max(ECM_CURVES))),
            help="ECM t-levels to time, each with its B1, required with ecm",
        ),
        click.Option(
            ["--curves"],
            type=click.IntRange(min=1),
            show_default=f"{AVX_ECM_CURVES_PER_THREAD} times the CPUs",
            help="Curves of ECM to run on each composite",
        ),
        click.Option(
            ["--cpus"],
            metavar="N[,...]",
            type=CommaSeparated(click.IntRange(min=1)),
            default=_default_cpus,
            show_default="the CPUs available",
            help="CPUs to divide between jobs, each in every way that uses them all",
        ),
        click.Option(
            ["--composites"],
            type=click.IntRange(min=1),
            show_default="twice the CPUs",
            help="Composites each round factors",
        ),
        click.Option(
            ["--rounds"],
            type=click.IntRange(min=1),
            default=3,
            help="Rounds to time for each method, digit count and number of CPUs",
        ),
        click.Option(["--seed"], type=click.IntRange(min=0), default=0, help="Seed for generating the composites"),
        click.Option(
            ["--results-path"],
            type=click.Path(dir_okay=False, path_type=Path),
            show_default="benchmark/threads.json under state_path",
            help="File to keep the measurements in",
        ),
        *config_options(None),
    ],
)


def parse_arguments(args: Sequence[str] | None = None) -> Arguments:
    """Parse the thread benchmark's command-line arguments, exiting if they are invalid or the help was asked for.

    Returns:
        Arguments: The parsed arguments.
    """
    return parse_command(COMMAND, Arguments, args)


class Measurement(BaseModel):
    """The time one layout took to factor the composites of a round, its jobs taking them one at a time in turn."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    method: Method
    digits: PositiveInt
    threads: PositiveInt
    jobs: PositiveInt
    composites: PositiveInt
    seed: NonNegativeInt
    round: NonNegativeInt

    # The t-level of ECM, whose B1 it ran with, and the curves it ran on each composite, given only for ECM.
    level: PositiveInt | None = None
    curves: PositiveInt | None = None

    # The time from starting the first composite to finishing the last.
    seconds: PositiveFloat

    # The time each composite took, in the order of the round's composites.
    composite_seconds: tuple[PositiveFloat, ...]

    # The CPUs available to the benchmark, as available_cpu_set describes them. Measurements made with different CPUs
    # available are kept apart, as the CPUs a layout is given (physical cores or hyperthreads, for example) may differ.
    cpu_set: str = Field(min_length=1)

    finished: AwareDatetime

    @model_validator(mode="after")
    def check_composite_seconds(self) -> Measurement:
        """Require a time for each of the round's composites.

        Returns:
            Measurement: The measurement.

        Raises:
            ValueError: If the number of times isn't the number of composites.
        """
        if len(self.composite_seconds) != self.composites:
            msg = f"{len(self.composite_seconds)} composite times given for {self.composites} composites"
            raise ValueError(msg)

        return self

    @model_validator(mode="after")
    def check_ecm(self) -> Measurement:
        """Require a level of ECM and its curves for ECM, and neither for the other methods.

        Returns:
            Measurement: The measurement.

        Raises:
            ValueError: If they are missing for ECM, given for another method, or the level is unknown.
        """
        if self.method != "ecm":
            if self.level is not None or self.curves is not None:
                msg = f"A level and curves are given only for ECM, not {self.method}"
                raise ValueError(msg)
        elif self.level is None or self.curves is None:
            msg = "ECM needs a level and curves"
            raise ValueError(msg)
        elif self.level not in ECM_CURVES:
            msg = f"ECM has no level {self.level}"
            raise ValueError(msg)

        return self

    @property
    def layout(self) -> Layout:
        """The layout of jobs and threads measured."""
        return Layout(self.threads, self.jobs)

    @property
    def round_key(self) -> RoundKey:
        """Which round this measures, which every layout of its number of CPUs also measures."""
        return RoundKey(
            self.method,
            self.digits,
            self.layout.cpus,
            self.composites,
            self.seed,
            self.round,
            self.cpu_set,
            self.level,
            self.curves,
        )

    @property
    def busy(self) -> float:
        """The share of the round's time for which its jobs had a composite to factor."""
        return self.busy_seconds / self.seconds

    @property
    def busy_seconds(self) -> float:
        """The time each job spent factoring, on average, which is the round's time less the wait for the last job."""
        return sum(self.composite_seconds) / self.jobs


class Measurements(BaseModel):
    """Every measurement kept in the results file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    measurements: list[Measurement] = []


@dataclass(frozen=True, order=True)
class Layout:
    """A way of dividing CPUs between jobs: how many threads each job is given, and how many jobs run at once."""

    threads: int
    jobs: int

    @property
    def cpus(self) -> int:
        """The CPUs the layout keeps busy."""
        return self.threads * self.jobs

    @override
    def __str__(self) -> str:
        """Describe the layout for the log.

        Returns:
            str: The description.
        """
        return f"{format_count(self.jobs, 'job')} of {format_count(self.threads, 'thread')}"


def layouts(cpus: int) -> list[Layout]:
    """List every way of dividing CPUs between jobs that keeps them all busy, from the most jobs to a single one.

    Returns:
        list[Layout]: The layouts.
    """
    return [Layout(threads, cpus // threads) for threads in range(1, cpus + 1) if cpus % threads == 0]


@dataclass(frozen=True, order=True)
class RoundKey:
    """Identifies a round: a set of composites that each layout of a number of CPUs factors."""

    method: Method
    digits: int
    cpus: int
    composites: int
    seed: int
    round: int
    cpu_set: str

    # The t-level of ECM and the curves it runs on each composite, given only for ECM.
    level: int | None = None
    curves: int | None = None

    @property
    def method_name(self) -> str:
        """The method's name, with the level for ECM."""
        return f"{METHOD_NAMES[self.method]} t{self.level}" if self.level is not None else METHOD_NAMES[self.method]

    @override
    def __str__(self) -> str:
        """Describe the round for the log.

        Returns:
            str: The description.
        """
        return f"{self.method_name} at {self.digits} digits on {format_count(self.cpus, 'CPU')}, round {self.round + 1}"


class InvalidResultsError(Exception):
    """Raised when the results file can't be understood."""


def load_measurements(path: Path) -> Measurements:
    """Read the measurements kept in a results file, which may not exist yet.

    Returns:
        Measurements: The measurements.

    Raises:
        InvalidResultsError: If the file can't be read or isn't a valid results file.
    """
    try:
        return Measurements.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return Measurements()
    except (OSError, ValidationError) as e:
        msg = f"Unable to read the benchmark results in {path}: {e}"
        raise InvalidResultsError(msg) from e


def save_measurements(path: Path, measurements: Measurements) -> None:
    """Write the measurements to the results file, replacing it.

    Raises:
        OSError: If the file can't be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_write(path, measurements.model_dump_json(indent=2).encode("utf-8"))


def composite(seed: int, digits: int, index: int) -> int:
    """Generate one of the composites of a size, the same for every run with the same seed.

    Each is drawn from a generator of its own, so that a round's composites don't depend on which rounds came before.

    Returns:
        int: The composite.
    """
    # ruff: ignore[suspicious-non-cryptographic-random-usage] (seeded for reproducible composites)
    rng = random.Random(f"{seed}:{digits}:{index}")

    return balanced_semiprime(digits, rng)


def plan_rounds(args: Arguments, cpu_set: str) -> list[RoundKey]:
    """List the rounds to time, in order of size, then of method as given, then of ECM level, CPUs and round.

    Returns:
        list[RoundKey]: The rounds.
    """
    return [
        RoundKey(
            method,
            digits,
            cpus,
            args.composites or 2 * cpus,
            args.seed,
            index,
            cpu_set,
            level,
            None if level is None else args.curves or AVX_ECM_CURVES_PER_THREAD * cpus,
        )
        for digits in sorted(args.digits)
        for method in args.methods
        for level in (sorted(args.ecm_levels or ()) if method == "ecm" else [None])
        for cpus in sorted(args.cpus)
        for index in range(args.rounds)
    ]


def layout_order(key: RoundKey) -> list[Layout]:
    """Order the layouts of a round, so that over the rounds each layout is timed as often early as late.

    The order is rotated by one every two rounds, and reversed in every other round, so that in each pair of rounds
    every layout has the same average position, and a slow change in the machine's load falls on them alike.

    Returns:
        list[Layout]: The layouts, in the order to time them.
    """
    order = layouts(key.cpus)
    shift = key.round // 2 % len(order)
    order = order[shift:] + order[:shift]

    return order[::-1] if key.round % 2 else order


def round_composites(key: RoundKey) -> list[int]:
    """Generate the composites of a round, which every layout of its number of CPUs factors.

    Returns:
        list[int]: The composites.
    """
    return [composite(key.seed, key.digits, key.round * key.composites + i) for i in range(key.composites)]


def validate_arguments(args: Arguments, config: Config) -> None:
    """Reject unavailable CPUs, work the jobs can't share evenly, and methods that can't run or aren't set up."""
    if (most := max(args.cpus)) > (available := available_cpus()):
        logger.error("--cpus includes {}, but only {} available", most, format_count(available, "CPU is", "CPUs are"))
        sys.exit(ExitStatus.INVALID_INPUT)

    if args.composites is not None and (uneven := [cpus for cpus in args.cpus if args.composites % cpus]):
        logger.error(
            "--composites must be a multiple of each number of CPUs, so that every job gets as many, but not of {}",
            ", ".join(map(str, uneven)),
        )
        sys.exit(ExitStatus.INVALID_INPUT)

    for method in args.methods:
        if (smallest := min(args.digits)) < METHOD_MIN_DIGITS[method]:
            logger.error(
                "{} needs composites of at least {} digits, but --digits includes {}",
                METHOD_NAMES[method],
                METHOD_MIN_DIGITS[method],
                smallest,
            )
            sys.exit(ExitStatus.INVALID_INPUT)

    validate_ecm_arguments(args)

    # The configuration checks the CADO-NFS installation only once use_nfs_cado is set.
    if "nfs_cado" in args.methods and not config.use_nfs_cado:
        logger.error("Timing CADO-NFS requires cado_nfs_path and use_nfs_cado to be set in the configuration")
        sys.exit(ExitStatus.INVALID_INPUT)


def validate_ecm_arguments(args: Arguments) -> None:
    """Require levels to time ECM at, composites large enough for them, and curves the jobs can share evenly."""
    if "ecm" not in args.methods:
        if args.ecm_levels is not None or args.curves is not None:
            logger.error("--ecm-levels and --curves apply only to timing ECM, which --methods doesn't include")
            sys.exit(ExitStatus.INVALID_INPUT)

        return

    if args.ecm_levels is None:
        logger.error("Timing ECM requires --ecm-levels")
        sys.exit(ExitStatus.INVALID_INPUT)

    if (smallest := min(args.digits)) < (needed := ecm_min_digits(level := max(args.ecm_levels))):
        logger.error(
            "ECM at t{} needs composites of at least {} digits, so that it is unlikely to find a factor and stop "
            "early, but --digits includes {}",
            level,
            needed,
            smallest,
        )
        sys.exit(ExitStatus.INVALID_INPUT)

    if args.curves is not None and (uneven := [cpus for cpus in args.cpus if args.curves % cpus]):
        logger.error(
            "--curves must be a multiple of each number of CPUs, so that every thread runs as many, but not of {}",
            ", ".join(map(str, uneven)),
        )
        sys.exit(ExitStatus.INVALID_INPUT)


def check_ecm_curves(curves: int, output: str) -> str | None:
    """Check that YAFU ran exactly the curves of ECM it was asked to, so that every layout does the same work.

    Returns:
        str | None: What is wrong, or None if nothing is.
    """
    ran = parse_yafu_ecm_curves(output)

    if ran is None:
        return "it reported no curves of ECM, which it doesn't if yafu.ini silences it"

    if ran < curves:
        return f"it stopped after {ran} of {curves} curves of ECM, which it does on finding a factor"

    if ran > curves:
        return (
            f"it ran {ran} curves of ECM rather than {curves}, as AVX-ECM runs {AVX_ECM_CURVES_PER_THREAD} curves at "
            f"once on each thread, so --curves must be a multiple of {AVX_ECM_CURVES_PER_THREAD} times each number "
            "of CPUs"
        )

    return None


def run_job(key: RoundKey, n: int, threads: int, config: Config) -> float:
    """Factor a composite with the method of a round, as factortool would, but without recording statistics.

    ECM runs the round's curves with the B1 of its level, and fails if it finds a factor, which may cut its work short.

    Returns:
        float: The time it took, in seconds.

    Raises:
        ToolFailure: If the tool fails on the composite.
        ToolError: If the tool has now failed too many times in a row.
        Interrupted: If the tool was abandoned.
    """
    method = key.method
    work_path = config.benchmark_work_path

    if method == "ecm":
        if key.level is None or key.curves is None:  # pragma: no cover (plan_rounds gives both for ECM)
            msg = "ECM needs a level and curves"
            raise ToolFailure(msg)

        expression, options = ecm_command(n, curves=key.curves, b1=ECM_CURVES[key.level][1], threads=threads)
        result = run_yafu(
            METHOD_NAMES[method],
            n,
            expression,
            threads,
            config.yafu_paths._replace(work=work_path),
            *options,
            check_output=partial(check_ecm_curves, key.curves),
        )

        factors, seconds = result.factors, result.execution_time

        # A factor can be found during the last curves, cutting them short while YAFU still reports running them all.
        if len(factors) > 1:
            msg = f"ECM found a factor of {format_number(n)}, so it may not have run every curve in full"
            raise ToolFailure(msg)
    elif method == "nfs_cado":
        cado_nfs_path = config.cado_nfs_path

        if cado_nfs_path is None:  # pragma: no cover (validate_arguments requires it)
            msg = "CADO-NFS is not configured"
            raise ToolFailure(msg)

        seconds = run_cado_nfs(METHOD_NAMES[method], n, threads, cado_nfs_path, work_path).execution_time
    else:
        yafu_method = "siqs" if method == "siqs" else "nfs"
        seconds = run_yafu(
            METHOD_NAMES[method],
            n,
            f"{yafu_method}({n})",
            threads,
            config.yafu_paths._replace(work=work_path),
            *yafu_options(yafu_method, threads),
            must_split=True,
            check_tool=check_yafu_nfs_output if method == "nfs_yafu" else None,
        ).execution_time

    return seconds


def _raise_most_serious(errors: Sequence[BaseException]) -> None:
    """Raise the error of the jobs of a layout that most needs handling, so that one job's failure hides no worse one.

    A tool failing too many times in a row ends the benchmark, and a single failure leaves the layout's round for the
    next run. The other jobs' tools are abandoned after a failure, so an Interrupted is raised only without one.

    Raises:
        BaseException: The first ToolError, failing that the first other error but Interrupted, and failing that the
            first Interrupted.
    """
    for error in sorted(
        errors, key=lambda e: 0 if isinstance(e, ToolError) else 2 if isinstance(e, Interrupted) else 1
    ):
        raise error


def run_round(
    key: RoundKey, layout: Layout, composites: Sequence[int], config: Config, stop: Callable[[], bool]
) -> tuple[float, list[float]] | None:
    """Factor a round's composites with a layout, its jobs each taking the next composite as they finish the last.

    A failure abandons the composites being factored by the other jobs and starts no more.

    Args:
        key: The round, which gives the method to factor them with.
        layout: The layout of jobs and threads.
        composites: The round's composites.
        config: The configuration.
        stop: Whether to start no more composites, leaving the round unfinished once those started are done.

    Returns:
        tuple[float, list[float]] | None: The time the round took, and the time each composite took, in seconds, or
            None if it was stopped.

    Raises:
        ToolFailure: If the tool fails on any of the composites, once every job has finished.
        ToolError: If the tool has now failed too many times in a row.
        Interrupted: If the tools were abandoned.
    """
    pending = iter(enumerate(composites))
    composite_seconds: list[float | None] = [None] * len(composites)
    errors: list[Exception] = []
    lock = threading.Lock()
    failed = threading.Event()

    def work() -> None:
        while not failed.is_set() and not stop():
            with lock:
                item = next(pending, None)

            if item is None:
                return

            index, n = item

            try:
                composite_seconds[index] = run_job(key, n, layout.threads, config)
            # ruff: ignore[blind-except] (every error is raised to the caller once all the jobs have finished)
            except Exception as e:
                with lock:
                    errors.append(e)

                if not isinstance(e, Interrupted) and not failed.is_set():
                    failed.set()
                    abandon_tools()

    start_time = time.perf_counter()

    # Leaving the executor waits for every job, even after one of them fails.
    with concurrent.futures.ThreadPoolExecutor(max_workers=layout.jobs) as executor:
        futures = [executor.submit(work) for _ in range(layout.jobs)]

    seconds = time.perf_counter() - start_time

    for future in futures:
        _ = future.result()

    _raise_most_serious(errors)

    if None in composite_seconds:
        return None

    return seconds, [s for s in composite_seconds if s is not None]


def run_benchmark(
    args: Arguments, config: Config, measurements: Measurements, results_path: Path, interrupts: InterruptState
) -> ExitStatus:
    """Time each layout of each round that hasn't been measured yet, saving each measurement as it is made.

    The layouts of a round are timed one after another, in the order layout_order gives. The first interrupt lets the
    current layout finish, the second lets it finish only the composites already started, leaving its round for the
    next run, and the third abandons those too.

    Returns:
        ExitStatus: How the benchmark ended.

    Raises:
        ToolError: If a tool fails too many times in a row.
        OSError: If a measurement can't be saved.
    """
    measured = {(m.round_key, m.layout) for m in measurements.measurements}
    failures = 0

    for key in plan_rounds(args, available_cpu_set()):
        composites = round_composites(key)

        for layout in layout_order(key):
            if (key, layout) in measured:
                continue

            if interrupts.stop_fetching:
                return ExitStatus.INTERRUPTED

            logger.info("Timing {} with {}", key, layout)

            try:
                with interrupts.abortable(abandon_tools):
                    result = run_round(key, layout, composites, config, lambda: interrupts.stop_factoring)
            except ToolFailure as e:
                logger.error("{}. The next run will time {} with {} again", e, key, layout)
                failures += 1
                continue
            except Interrupted:
                logger.warning("Abandoned the round in progress")
                return ExitStatus.INTERRUPTED

            if result is None:
                logger.warning("Stopped the round in progress")
                return ExitStatus.INTERRUPTED

            seconds, composite_seconds = result
            measurement = Measurement(
                method=key.method,
                digits=key.digits,
                threads=layout.threads,
                jobs=layout.jobs,
                composites=key.composites,
                seed=key.seed,
                round=key.round,
                level=key.level,
                curves=key.curves,
                seconds=seconds,
                composite_seconds=tuple(composite_seconds),
                cpu_set=key.cpu_set,
                finished=dt.datetime.now(dt.UTC),
            )

            measurements.measurements.append(measurement)
            measured.add((key, layout))
            save_measurements(results_path, measurements)

            logger.info("{} with {} took {:.2f}s", key, layout, seconds)

    if failures:
        logger.warning("{} failed, and will be timed by the next run", format_count(failures, "round"))

    return ExitStatus.SUCCESS


Ratios = tuple[float, float, float]


@dataclass(frozen=True)
class Summary:
    """The measurements of one layout of a method, size and number of CPUs, summarized."""

    rounds: int

    # The time a round took for each composite in it, which is the inverse of the throughput.
    per_composite: float

    # The relative standard deviation of the round times, if there is more than one round.
    spread: float | None

    # The average share of a round's time for which the jobs had a composite to factor.
    busy: float

    # The layout's throughput relative to a single job's, over the whole round and over the time the jobs were busy,
    # each as the geometric mean over the rounds both measured, and the lowest and highest of the rounds. None if there
    # are no such rounds.
    relative: tuple[Ratios, Ratios] | None


def _ratios(values: Sequence[float]) -> Ratios:
    """Summarize ratios as their geometric mean, lowest and highest.

    Returns:
        Ratios: The summary.
    """
    return statistics.geometric_mean(values), min(values), max(values)


def summarize(measurements: Collection[Measurement], baseline: Mapping[tuple[int, int], Measurement]) -> Summary:
    """Summarize the rounds measured for one layout, comparing each with the same round of the baseline layout.

    Args:
        measurements: The layout's measurements.
        baseline: The baseline layout's measurements, by seed and round.

    Returns:
        Summary: The summary.
    """
    seconds = [m.seconds for m in measurements]
    mean = statistics.fmean(seconds)
    spread = statistics.stdev(seconds) / mean if len(seconds) > 1 else None
    per_composite = statistics.fmean(m.seconds / m.composites for m in measurements)
    busy = statistics.fmean(m.busy for m in measurements)

    pairs = [(base, m) for m in measurements if (base := baseline.get((m.seed, m.round))) is not None]
    relative = (
        (
            _ratios([base.seconds / m.seconds for base, m in pairs]),
            _ratios([base.busy_seconds / m.busy_seconds for base, m in pairs]),
        )
        if pairs
        else None
    )

    return Summary(len(seconds), per_composite, spread, busy, relative)


def _format_ratios(ratios: Ratios | None) -> str:
    """Format ratios for the report.

    Returns:
        str: The geometric mean and range, or dashes if there are none.
    """
    if ratios is None:
        return f"{'-':>6}  {'-':>11}"

    mean, low, high = ratios

    return f"{mean:5.2f}x  {low:5.2f}-{high:<5.2f}"


def _heading(key: RoundKey) -> str:
    """Describe the rounds of a table of the report.

    Returns:
        str: The table's heading.
    """
    method = key.method_name if key.level is None else f"{key.method_name} (B1 = {ECM_CURVES[key.level][1]})"
    work = format_count(key.composites, "composite")

    if key.curves is not None:
        work += f" of {format_count(key.curves, 'curve')}"

    return f"{method}, {key.digits} digits, {format_count(key.cpus, 'CPU')} of {key.cpu_set}, {work} a round:"


def report(
    measurements: Iterable[Measurement],
    methods: Collection[Method],
    digits: Collection[int],
    cpus: Collection[int],
    ecm_levels: Collection[int] = (),
) -> None:
    """Print a table for each method, size, number of CPUs and composites a round, with a row for each layout.

    ECM is reported only at the levels given, with a table for each level and number of curves a composite.
    Measurements made with different CPUs available are given separate tables, while those made with different seeds
    are combined. Only the rounds every layout of its number of CPUs measured are summarized, so that every row is of
    the same composites, unless there are none yet.

    Each layout's throughput is compared with that of a single job given every CPU, round by round, as every layout
    factors the same composites in a round.
    """
    # Grouped by digit count, then method, level and number of CPUs, the order the rounds are planned in.
    groups: dict[tuple[int, int, int, int, int, int, str], dict[Layout, list[Measurement]]] = {}
    keys: dict[tuple[int, int, int, int, int, int, str], RoundKey] = {}

    for m in measurements:
        if (
            m.method in methods
            and m.digits in digits
            and m.layout.cpus in cpus
            and (m.level is None or m.level in ecm_levels)
        ):
            key = m.round_key
            group_key = (
                key.digits,
                METHODS.index(key.method),
                key.level or 0,
                key.cpus,
                key.composites,
                key.curves or 0,
                key.cpu_set,
            )
            groups.setdefault(group_key, {}).setdefault(m.layout, []).append(m)
            _ = keys.setdefault(group_key, key)

    if not groups:
        print("No measurements for the methods, digit counts, ECM levels and CPUs given.")
        return

    for group_key, group in sorted(groups.items()):
        key = keys[group_key]
        rounds = {layout: {(m.seed, m.round): m for m in ms} for layout, ms in group.items()}
        # A layout with no measurements at all, as when every round of it failed, leaves no round complete.
        measured: list[set[tuple[int, int]]] = [set(rounds.get(layout, {})) for layout in layouts(key.cpus)]
        complete = measured[0].intersection(*measured[1:])
        left_out = len(measured[0].union(*measured[1:]) - complete)

        if complete:
            rounds = {
                layout: {k: m for k, m in by_round.items() if k in complete} for layout, by_round in rounds.items()
            }

        baseline = rounds.get(Layout(key.cpus, 1), {})

        print(_heading(key))
        print(
            f"  {'Threads':>7}  {'Jobs':>4}  {'Rounds':>6}  {'Per comp':>9}  {'Spread':>6}  {'Busy':>6}  "
            f"{'Round':>6}  {'Range':>11}  {'Busy':>6}  {'Range':>11}"
        )

        for layout, by_round in sorted(rounds.items()):
            summary = summarize(list(by_round.values()), baseline)
            spread = f"{summary.spread * 100:5.1f}%" if summary.spread is not None else f"{'-':>6}"
            whole, busy = summary.relative or (None, None)

            print(
                f"  {layout.threads:7}  {layout.jobs:4}  {summary.rounds:6}  {summary.per_composite:8.2f}s  {spread}  "
                f"{summary.busy * 100:5.1f}%  {_format_ratios(whole)}  {_format_ratios(busy)}"
            )

        if not complete:
            print("  No round has been measured with every layout yet, so the rows are of different composites.")
        elif left_out:
            print(f"  Left out: {format_count(left_out, 'round')} not yet measured with every layout.")

        print()


def lock_benchmark(config: Config) -> contextlib.ExitStack:
    """Claim the benchmarks' working directory, exiting if another benchmark is using it.

    It is apart from factortool's own, so a benchmark can run alongside factortool, though the two compete for CPUs.

    Returns:
        contextlib.ExitStack: Releases the directory when closed.
    """
    try:
        return lock_directories([config.benchmark_work_path])
    except DirectoryInUseError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.ALREADY_RUNNING)
    except OSError as e:
        logger.error("Unable to lock the benchmark working directory: {}", e)
        sys.exit(ExitStatus.INVALID_INPUT)


def run_session(args: Arguments, config: Config, results_path: Path) -> ExitStatus:
    """Run the benchmark with signals handled, then report on the measurements, including any made before.

    Returns:
        ExitStatus: How the benchmark ended.
    """
    try:
        measurements = load_measurements(results_path)
    except InvalidResultsError as e:
        logger.error("{}", e)
        return ExitStatus.INVALID_INPUT

    interrupts = InterruptState()
    interrupts.install()

    try:
        status = run_benchmark(args, config, measurements, results_path, interrupts)
    except ToolError as e:
        logger.critical("{}", e)
        status = ExitStatus.TOOL_FAILURE
    except OSError as e:
        logger.error("Unable to save the benchmark results to {}: {}", results_path, e)
        status = ExitStatus.CLEANUP_FAILED
    finally:
        interrupts.uninstall()

    # An interrupt that came too late to stop anything still says that the run was cut short.
    if interrupts.interrupted and status == ExitStatus.SUCCESS:
        status = ExitStatus.INTERRUPTED

    report(measurements.measurements, args.methods, args.digits, args.cpus, args.ecm_levels or ())

    return status


def main() -> None:
    """Measure how ECM, SIQS and NFS scale with threads and concurrent jobs."""
    args = parse_arguments()

    setup_logger(args.log_level)

    config = load_config(args.config_path, log_level=args.log_level)

    setup_logger(config.log_level)

    validate_arguments(args, config)
    validate_tools(config)

    results_path = args.results_path or config.thread_benchmark_path

    with lock_benchmark(config):
        remove_stale_work_dirs(config.benchmark_work_path)
        status = run_session(args, config, results_path)

    if status != ExitStatus.SUCCESS:
        sys.exit(status)
