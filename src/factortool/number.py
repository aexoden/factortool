# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Number factorization methods for factortool."""

from __future__ import annotations

import contextlib
import math
import re
import time

from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast, override

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence
    from pathlib import Path

from loguru import logger

from factortool.assignments import assignment_expired
from factortool.constants import (
    ECM_CURVES,
    ECM_MIN_LEVEL,
    FINAL_METHOD_NAMES,
    JOB_THREADS,
    MIN_FACTORABLE,
    NFS_CADO_MIN_DIGITS,
    NFS_YAFU_MIN_DIGITS,
    PM1_B1,
    PM1_B2,
    PM1_EFFECTIVE_B2,
    RHO_ITERATIONS,
)
from factortool.ecm import gmp_ecm_default_b2
from factortool.jobs import job_cpus, single_threaded
from factortool.progress import CompositeProgress, EcmWork
from factortool.runs import logged_run
from factortool.tools import ToolFailure, parse_yafu_ecm_curves, parse_yafu_ecm_stages, run_cado_nfs, run_yafu
from factortool.util import SMALL_PRIME_LIMIT, format_count, format_number, is_prime, log_factor_result, small_primes

if TYPE_CHECKING:
    from factortool.config import Config, FinalMethods, YafuPaths
    from factortool.progress import PretestMethod
    from factortool.runs import RunLog
    from factortool.stats import ECMCutoffs, FactoringStats
    from factortool.submissions import Submission

PRETEST_METHOD_NAMES: dict[PretestMethod, str] = {
    "tf": "TF",
    "rho": "Rho",
    "pm1": "P-1",
}

YAFU_METHOD_NAMES: dict[str, str] = {
    "rho": "Rho",
    "pm1": "P-1",
    "siqs": FINAL_METHOD_NAMES["siqs"],
    "nfs": FINAL_METHOD_NAMES["nfs_yafu"],
}


# YAFU's reports that it ran SIQS instead of NFS, with what they mean. The first two are printed however quiet yafu.ini
# makes YAFU.
YAFU_NFS_FALLBACKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"could not find ggnfs sievers"),
        "it couldn't find GGNFS's sievers (ggnfs_dir in yafu.ini), and ran SIQS instead of NFS",
    ),
    (re.compile(r"^nfs has not been enabled", re.MULTILINE), "it was built without NFS"),
    (
        re.compile(r"^(?:nfs: .*using siqs|starting SIQS on)", re.MULTILINE),
        "it ran SIQS instead of NFS, as it does below the smallest number its NFS takes",
    ),
)

# YAFU's report that it started NFS, which it prints only if yafu.ini doesn't silence it.
YAFU_NFS_STARTED = re.compile(r"^nfs: commencing nfs on", re.MULTILINE)

# YAFU's report that it started CADO-NFS with msieve (-cadoMsieve) instead of its own NFS, which it always prints.
YAFU_CADO_MSIEVE_NFS = re.compile(r"^nfs: commencing cado-msieve nfs", re.MULTILINE)


class Outcome(Enum):
    """How a number stands at the end of a factoring run."""

    # Every factor found is prime.
    FACTORED = "factored"

    # A tool failed on the number, so it was set aside.
    FAILED = "failed"

    # The number's assignment ran out before it was factored.
    EXPIRED = "expired"

    # At least one method was run on the number, but the run ended before it was factored.
    UNFINISHED = "unfinished"

    # The run ended before any method was run on the number.
    NOT_STARTED = "not started"


class ResultSink(Protocol):
    """Where a number reports its progress and its finished factorization, as every backend does.

    Declared here rather than taking the full Backend protocol, which would make this module and the backends import
    each other.
    """

    def submit(self, numbers: Collection[Number]) -> None:
        """Queue factored numbers for submission."""
        ...

    def checkpoint(self, number: Number) -> None:
        """Record the progress made on a number, so a later run can resume it."""
        ...


class FinalMethodNeeded(Exception):
    """Exception indicating that a final factoring method (SIQS or NFS) is needed for statistics.

    The method's sample has been claimed, and is to be released once it has run.
    """

    def __init__(self, method: str) -> None:
        """Initialize the exception with the statistics key of the needed method."""
        super().__init__(method)
        self.method: str = method


def ecm_command(n: int, *, curves: int, b1: int, threads: int) -> tuple[str, list[str]]:
    """Build the YAFU expression and options for running curves of ECM with the given B1 on a number.

    Returns:
        tuple[str, list[str]]: The expression, and the options to follow it on YAFU's command line.
    """
    return f"ecm({n}, {curves})", ["-threads", str(threads), "-B1ecm", str(b1)]


def ecm_work_run(output: str, b1: int, curves: int) -> EcmWork:
    """Describe the curves of ECM a run of YAFU ran, from its output.

    AVX-ECM runs more curves than it is asked for, and YAFU stops early once it finds a factor. A stage 2 run to
    GMP-ECM's default B2, which YAFU doesn't report, is recorded with the B2 GMP-ECM chooses.

    Returns:
        EcmWork: The curves, with their B1 and, where known, their B2 and the engine of each stage.
    """
    stages = parse_yafu_ecm_stages(output)

    return EcmWork(
        b1=b1,
        curves=parse_yafu_ecm_curves(output) or curves,
        b2=gmp_ecm_default_b2(b1) if stages.default_b2 else stages.b2,
        stage1_engine=stages.stage1_engine,
        stage2_engine=stages.stage2_engine,
    )


class EcmRun(NamedTuple):
    """The outcome of a run of ECM on a composite."""

    # The factors found, which is the composite alone if none were.
    factors: list[int]

    # The curves run, as they ran.
    work: EcmWork


@cache
def factor_ecm(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (The arguments are its cache key)
    n: int, level: int, final_methods: FinalMethods, yafu: YafuPaths, stats: FactoringStats, runs: RunLog | None = None
) -> EcmRun:
    """Factor a number using ECM via YAFU, with as many threads as the current job's CPUs.

    Returns:
        EcmRun: The factors found and the curves run.

    Raises:
        FinalMethodNeeded: If a final factoring method (SIQS or NFS) is needed for statistics, claiming its sample.
    """
    # If any eligible final method has no statistics data, and no other job is collecting it, signal doing an immediate
    # run of it.
    digits = len(str(n))

    for method in final_methods.for_digits(digits):
        if stats.claim_sample(method, digits, JOB_THREADS):
            raise FinalMethodNeeded(method)

    curves, b1 = ECM_CURVES[level]
    (factors, execution_time, threads), work = run_ecm(n, curves, b1, yafu, runs)
    stats.update_ecm(digits, level, threads, execution_time, success=len(factors) > 1)

    if len(factors) > 1:
        log_factor_result(["ECM"], n, factors)

    return EcmRun(factors, work)


class MethodRun(NamedTuple):
    """A finished run of a factoring method on a composite, as recorded."""

    # The sorted factors found, which is the composite alone if none were.
    factors: list[int]

    # How long it took, in seconds.
    execution_time: float

    # The threads it ran with.
    threads: int


def run_ecm(n: int, curves: int, b1: int, yafu: YafuPaths, runs: RunLog | None) -> tuple[MethodRun, EcmWork]:
    """Run curves of ECM with a B1 on a number via YAFU, with as many threads as the current job's CPUs.

    The run is recorded in the run log, if any, but not in the statistics.

    Returns:
        tuple[MethodRun, EcmWork]: The factors found, the time taken and the threads used, and the curves run, as they
            ran.

    Raises:
        ToolFailure: If YAFU fails.
        YafuError: If ECM has now failed too many times in a row.
    """
    threads = job_cpus()
    expression, options = ecm_command(n, curves=curves, b1=b1, threads=threads)

    with logged_run(runs, "ecm", n, threads) as run:
        # A run that fails or is abandoned is recorded with the curves it was asked for.
        run.ecm_work = EcmWork(b1=b1, curves=curves)
        result = run_yafu("ECM", n, expression, threads, yafu, *options)
        work = ecm_work_run(result.output, b1, curves)
        run.finish(result.factors, result.execution_time, result.cpu_time, work)

    return MethodRun(result.factors, result.execution_time, threads), work


# YAFU methods that use a single thread, so the engine runs several of them at once instead.
SINGLE_THREADED_YAFU_METHODS = frozenset({"pm1", "rho"})


def yafu_options(method: str, threads: int) -> list[str]:
    """Build the YAFU options for running a method on its own with the given number of threads.

    Returns:
        list[str]: The options, to follow the expression on YAFU's command line.
    """
    options = ["-inmem", "200"]

    # The single-threaded methods aren't given a thread count.
    if method not in SINGLE_THREADED_YAFU_METHODS:
        options.extend(["-threads", str(threads)])

    if method == "rho":
        options.extend(["-rhomax", str(RHO_ITERATIONS)])
    elif method == "pm1":
        options.extend(["-B1pm1", str(PM1_B1), "-B2pm1", str(PM1_B2)])

    if method == "nfs":
        # YAFU silently runs SIQS instead of NFS below its QS/NFS crossover.
        options.extend(["-xover", "1"])

    return options


# The parameters of each pretest, recorded with its runs.
PRETEST_PARAMETERS: dict[str, dict[str, int]] = {
    "tf": {"bound": SMALL_PRIME_LIMIT},
    "rho": {"iterations": RHO_ITERATIONS},
    "pm1": {"b1": PM1_B1, "b2": PM1_EFFECTIVE_B2},
}

# YAFU's report of the large prime bounds of its NFS, which change in steps with the size of the number, and so are
# taken as the parameter set it chose.
YAFU_NFS_LARGE_PRIMES = re.compile(r"^nfs: lpbr = (?P<lpbr>[0-9]+), lpba = (?P<lpba>[0-9]+)", re.MULTILINE)


def parse_yafu_nfs_parameter_set(output: str) -> str | None:
    """Read the parameter set YAFU's NFS chose, as the large prime bounds it reports.

    Returns:
        str | None: The parameter set, such as "lpbr=26,lpba=27", or None if YAFU didn't report one.
    """
    if (match := YAFU_NFS_LARGE_PRIMES.search(output)) is None:
        return None

    return f"lpbr={match['lpbr']},lpba={match['lpba']}"


def check_yafu_nfs_output(output: str) -> str | None:
    """Check that YAFU ran its own NFS as asked.

    Any problem means YAFU isn't set up to run its NFS: it ran SIQS instead, ran CADO-NFS with msieve instead (yafu.ini
    can set cadoMsieve), or was silenced, which hides whether it ran SIQS instead.

    Returns:
        str | None: What is wrong, or None if nothing is.
    """
    for pattern, problem in YAFU_NFS_FALLBACKS:
        if pattern.search(output):
            return problem

    if YAFU_CADO_MSIEVE_NFS.search(output):
        return "it ran CADO-NFS with msieve, which factortool doesn't use, as yafu.ini sets cadoMsieve"

    if not YAFU_NFS_STARTED.search(output):
        return "it reported no run of NFS, which it doesn't if yafu.ini silences it, hiding a fall back to SIQS"

    return None


@cache
def factor_yafu(n: int, method: str, yafu: YafuPaths, stats: FactoringStats, runs: RunLog | None = None) -> list[int]:
    """Factor a number using YAFU with a specified method, with as many threads as the current job's CPUs.

    Rho and P-1 are single-threaded, so they always run with one.

    Returns:
        list[int]: List of factors found.

    Raises:
        ValueError: If the number is too small for YAFU NFS.
        ToolFailure: If YAFU fails, or for NFS doesn't run its own NFS, as when it falls back to SIQS.
        YafuError: If the method has now failed too many times in a row.
    """
    digits = len(str(n))
    factors, execution_time, threads = run_yafu_method(n, method, yafu, runs)

    if method == "siqs":
        stats.update_final("siqs", digits, threads, execution_time)
    elif method == "nfs":
        stats.update_final("nfs_yafu", digits, threads, execution_time)
    else:
        stats.update_probability(digits, method, threads, execution_time, success=len(factors) > 1)

    if len(factors) > 1:
        log_factor_result([YAFU_METHOD_NAMES[method]], n, factors)

    return factors


def run_yafu_method(n: int, method: str, yafu: YafuPaths, runs: RunLog | None) -> MethodRun:
    """Run a method on a number using YAFU, with as many threads as the current job's CPUs.

    Rho and P-1 are single-threaded, so they always run with one. The run is recorded in the run log, if any, but not in
    the statistics.

    Returns:
        MethodRun: The factors found, the time taken and the threads used.

    Raises:
        ValueError: If the number is too small for YAFU NFS.
        ToolFailure: If YAFU fails, or for NFS doesn't run its own NFS, as when it falls back to SIQS.
        YafuError: If the method has now failed too many times in a row.
    """
    digits = len(str(n))

    # Older YAFU's NFS can stall indefinitely on a number this small, and SIQS is faster (see NFS_YAFU_MIN_DIGITS).
    if method == "nfs" and digits < NFS_YAFU_MIN_DIGITS:
        msg = f"YAFU NFS needs at least {NFS_YAFU_MIN_DIGITS} digits, but {n} has {digits}"
        raise ValueError(msg)

    threads = 1 if method in SINGLE_THREADED_YAFU_METHODS else job_cpus()
    options = yafu_options(method, threads)

    # The final methods are expected to find a factor, so failure is considered an error. A run of NFS that fell back to
    # SIQS or otherwise didn't run YAFU's NFS fails as YAFU does, rather than its time being recorded as NFS's.
    with logged_run(runs, "nfs_yafu" if method == "nfs" else method, n, threads) as run:
        run.parameters = PRETEST_PARAMETERS.get(method)
        result = run_yafu(
            YAFU_METHOD_NAMES[method],
            n,
            f"{method}({n})",
            threads,
            yafu,
            *options,
            must_split=method in {"siqs", "nfs"},
            check_tool=check_yafu_nfs_output if method == "nfs" else None,
        )
        run.finish(result.factors, result.execution_time, result.cpu_time)
        run.parameter_set = parse_yafu_nfs_parameter_set(result.output) if method == "nfs" else None

    return MethodRun(result.factors, result.execution_time, threads)


@cache
def factor_yafu_direct(n: int, yafu: YafuPaths, stats: FactoringStats, runs: RunLog | None = None) -> list[int]:
    """Factor a number using YAFU's automatic method selection, with as many threads as the current job's CPUs.

    Returns:
        list[int]: List of factors found.
    """
    threads = job_cpus()

    with logged_run(runs, "yafu", n, threads) as run:
        result = run_yafu("YAFU", n, f"factor({n})", threads, yafu, "-threads", str(threads), must_split=True)
        factors, execution_time = result.factors, result.execution_time
        run.finish(factors, execution_time, result.cpu_time)

    stats.update_probability(len(str(n)), "yafu", threads, execution_time, success=True)
    log_factor_result(["YAFU"], n, factors)

    return factors


@cache
def factor_nfs_cado(
    n: int, cado_nfs_path: Path, work_path: Path, stats: FactoringStats, runs: RunLog | None = None
) -> list[int]:
    """Factor a number using CADO-NFS, with as many threads as the current job's CPUs.

    Returns:
        list[int]: List of factors found.

    Raises:
        ValueError: If the number is too small for CADO-NFS.
    """
    factors, execution_time, threads = run_nfs_cado(n, cado_nfs_path, work_path, runs)
    stats.update_final("nfs_cado", len(str(n)), threads, execution_time)
    log_factor_result([FINAL_METHOD_NAMES["nfs_cado"]], n, factors)

    return factors


def run_nfs_cado(n: int, cado_nfs_path: Path, work_path: Path, runs: RunLog | None) -> MethodRun:
    """Run CADO-NFS on a number, with as many threads as the current job's CPUs.

    The run is recorded in the run log, if any, along with the CADO-NFS revision, but not in the statistics.

    Returns:
        MethodRun: The factors found, the time taken and the threads used.

    Raises:
        ValueError: If the number is too small for CADO-NFS.
        ToolFailure: If CADO-NFS fails.
        CadoNfsError: If CADO-NFS has now failed too many times in a row.
    """
    digits = len(str(n))

    if digits < NFS_CADO_MIN_DIGITS:
        msg = f"CADO-NFS needs at least {NFS_CADO_MIN_DIGITS} digits, but {n} has {digits}"
        raise ValueError(msg)

    threads = job_cpus()

    with logged_run(runs, "nfs_cado", n, threads) as run:
        result = run_cado_nfs(FINAL_METHOD_NAMES["nfs_cado"], n, threads, cado_nfs_path, work_path)

        # The version is recorded before the run, which is recorded as the block ends, so that the run is never
        # without it, as tuning, which watches for that, could otherwise see.
        if runs is not None and result.version is not None:
            runs.record_cado_nfs_version(result.version)

        run.finish(result.factors, result.execution_time, result.cpu_time)
        run.parameter_set = result.parameter_set

    return MethodRun(result.factors, result.execution_time, threads)


@cache
def factor_tf(n: int, stats: FactoringStats, runs: RunLog | None = None) -> list[int]:
    """Factor a number using trial factoring.

    Returns:
        list[int]: List of factors found.
    """
    factors, execution_time, _ = run_tf(n, runs)

    if len(factors) > 1:
        log_factor_result(["TF"], n, factors)

    stats.update_probability(len(str(n)), "tf", 1, execution_time, success=len(factors) > 1)

    return factors


def run_tf(n: int, runs: RunLog | None) -> MethodRun:
    """Run trial factoring on a number, dividing it by every small prime.

    The run is recorded in the run log, if any, but not in the statistics.

    Returns:
        MethodRun: The factors found, the time taken and the threads used, always one.
    """
    original_n = n
    factors: list[int] = []

    # The primes are generated on first use, so do that before beginning timing.
    primes = small_primes()

    with logged_run(runs, "tf", original_n, 1) as run:
        run.parameters = PRETEST_PARAMETERS["tf"]
        start_time = time.perf_counter_ns()

        # Trial factoring runs in this thread, so the CPU time it uses is the thread's.
        start_cpu_time = time.thread_time_ns()

        for p in primes:
            while n % p == 0:
                factors.append(p)
                n //= p
            if n == 1:
                break

        # Check if n is a perfect square.
        if n > 1:
            sqrt_n = math.isqrt(n)
            if sqrt_n * sqrt_n == n:
                factors.extend([sqrt_n, sqrt_n])
                n = 1

        # Include the remaining n if it's greater than one.
        if n > 1:
            factors.append(n)

        execution_time = (time.perf_counter_ns() - start_time) / 1_000_000_000.0
        cpu_time = (time.thread_time_ns() - start_cpu_time) / 1_000_000_000.0

        # Windows counts a thread's CPU time in ticks of about 16 ms, longer than trial factoring often takes, so a time
        # too short to measure is left unknown.
        run.finish(factors, execution_time, cpu_time or None)

    return MethodRun(factors, execution_time, 1)


class Number:
    """Representation of a number to be factored."""

    n: int
    prime_factors: list[int]
    composite_factors: list[int]
    methods: list[str]

    expires_at: float | None
    started: bool
    tool_failed: bool

    _progress: dict[int, CompositeProgress]
    _ecm_finished: set[int]

    # The composites and ECM levels already run on them. A level is run only once per composite, as ECM's runs are
    # cached, so running it again would only count the same curves twice.
    _ecm_runs: set[tuple[int, int]]
    _stats: FactoringStats
    _config: Config
    _backend: ResultSink | None
    _runs: RunLog | None
    _submitted: bool

    def __init__(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (Resuming needs factors and progress)
        self,
        n: int,
        config: Config,
        stats: FactoringStats,
        backend: ResultSink | None,
        factors: Sequence[int] = (),
        progress: Iterable[CompositeProgress] = (),
        *,
        runs: RunLog | None = None,
    ) -> None:
        """Initialize the number object, optionally resuming from the factors and progress of a previous run.

        Progress is kept only for the composites among the factors, and only if the factors are a factorization. Each
        run of a method on it is recorded in the given run log, if any.

        Raises:
            ValueError: If the number is below the minimum factorable value.
        """
        if n < MIN_FACTORABLE:
            msg = f"{n} cannot be factored, as it is below {MIN_FACTORABLE}"
            raise ValueError(msg)

        self.n = n
        self._stats = stats
        self._config = config
        self._backend = backend
        self._runs = runs
        self._submitted = False
        self.expires_at = None
        self.started = False
        self.tool_failed = False

        self._ecm_finished = set()
        self._ecm_runs = set()

        if factors and (math.prod(factors) != n or min(factors) <= 1):
            logger.warning(
                "Ignoring the factors saved for {}, as they are not a factorization of it",
                format_number(n, truncate=False),
            )
            factors = ()
            progress = ()

        known_factors = factors or (n,)
        self.prime_factors = [x for x in known_factors if is_prime(x)]
        self.composite_factors = [x for x in known_factors if not is_prime(x)]
        self._progress = {x.n: x for x in progress if x.n in self.composite_factors}

        if runs is not None:
            for x in self.composite_factors:
                if x != n:
                    runs.note_inherited(x)

        self.methods = []

    def __lt__(self, other: object) -> bool:
        """Less-than comparison based on the number value.

        Returns:
            bool: True if self.n < other.n, False otherwise.
        """
        return isinstance(other, self.__class__) and self.n < other.n

    @override
    def __eq__(self, other: object) -> bool:
        """Equality comparison based on the number value.

        Returns:
            bool: True if self.n == other.n, False otherwise.
        """
        return isinstance(other, self.__class__) and self.n == other.n

    @override
    def __hash__(self) -> int:
        """Hash based on the number value.

        Returns:
            int: Hash of the number.
        """
        return self.n.__hash__()

    @property
    def assignment_expired(self) -> bool:
        """Whether this number's assignment is too close to expiry to continue factoring."""
        return self.expires_at is not None and assignment_expired(self.expires_at)

    @property
    def active(self) -> bool:
        """Whether this number is still actively being factored.

        Numbers are considered active until they're fully factored or until a tool fails on it.
        """
        return not self.factored and not self.tool_failed

    @property
    def outcome(self) -> Outcome:
        """The outcome of this number's factoring process."""
        if self.factored:
            return Outcome.FACTORED

        if self.tool_failed:
            return Outcome.FAILED

        if self.assignment_expired:
            return Outcome.EXPIRED

        return Outcome.UNFINISHED if self.started else Outcome.NOT_STARTED

    @property
    def known_factors(self) -> list[int]:
        """Every factor found so far, prime or composite, whose product is the number itself."""
        return [*self.prime_factors, *self.composite_factors]

    @property
    def partially_factored(self) -> bool:
        """Whether at least one factor has been found without the number being fully factored."""
        return not self.factored and len(self.known_factors) > 1

    def report_partial(self) -> None:
        """Report the factorization found so far, even if incomplete."""
        if self._submitted or self._backend is None:
            return

        if len(self.prime_factors) == 0:
            return

        self._backend.submit([self])
        self._submitted = True

    def ecm_needed(self, level: int | None = None) -> bool:
        """Whether any remaining composite needs further ECM, based on the latest statistics.

        If a level is given, only a composite that needs ECM and has not yet reached that level counts.

        Returns:
            bool: True if ECM would be run on at least one composite.
        """
        return self.active and any(
            self._ecm_needed(n) and (level is None or self._progress_of(n).ecm_level < level)
            for n in self.composite_factors
        )

    def _ecm_needed(self, n: int) -> bool:
        """Whether a composite needs further ECM, based on the latest statistics for its own size.

        Once a composite has finished ECM, it stays finished even if the cutoff shifts later, as resuming would skip
        the levels run on other composites in the meantime.

        Returns:
            bool: True if the composite has not yet reached its ECM cutoff.
        """
        if n in self._ecm_finished:
            return False

        if self._progress_of(n).ecm_level < self._ecm_cutoffs(n).target:
            return True

        self._ecm_finished.add(n)
        return False

    def _ecm_cutoffs(self, n: int) -> ECMCutoffs:
        """The optimal and target ECM cutoffs for a composite of the given size.

        Returns:
            ECMCutoffs: The cutoffs for the composite.
        """
        digits = len(str(n))
        methods = self._config.final_methods.for_digits(digits)

        return self._stats.get_ecm_cutoffs(digits, JOB_THREADS, methods)

    @property
    def progress(self) -> tuple[CompositeProgress, ...]:
        """The standard-mode work done so far on each remaining composite that has had any, smallest first."""
        return tuple(
            sorted((self._progress[n] for n in set(self.composite_factors) if n in self._progress), key=lambda x: x.n)
        )

    def _progress_of(self, n: int) -> CompositeProgress:
        """The standard-mode work done so far on a remaining composite.

        Returns:
            CompositeProgress: The composite's progress.
        """
        return self._progress.get(n) or CompositeProgress(n=n)

    @property
    def factored(self) -> bool:
        """Determine if the number has been fully factored."""
        return len(self.composite_factors) == 0

    @property
    def _yafu_args(self) -> tuple[YafuPaths, FactoringStats, RunLog | None]:
        """Trailing arguments shared by every YAFU-backed factoring function."""
        return (self._config.yafu_paths, self._stats, self._runs)

    @property
    def _nfs_cado_args(self) -> tuple[Path, Path, FactoringStats, RunLog | None]:
        """Trailing arguments for the CADO-NFS factoring function."""
        # CADO-NFS is only ever eligible if the path is provided in the configuration.
        cado_nfs_path = cast("Path", self._config.cado_nfs_path)

        return (cado_nfs_path, self._config.work_path, self._stats, self._runs)

    def _run_final(self, n: int, method: str, *, sample: bool) -> list[int]:
        """Factor a composite using the final method with the given statistics key.

        If the method's sample was claimed for statistics, it runs single-threaded, as the statistics decisions are made
        from are, and the claim is released once it has run, however it ends.

        Returns:
            list[int]: List of factors found.
        """
        try:
            with single_threaded() if sample else contextlib.nullcontext():
                if method == "siqs":
                    return factor_yafu(n, "siqs", *self._yafu_args)

                if method == "nfs_yafu":
                    return factor_yafu(n, "nfs", *self._yafu_args)

                return factor_nfs_cado(n, *self._nfs_cado_args)
        finally:
            if sample:
                self._stats.release_sample(method, len(str(n)), JOB_THREADS)

    def _set_aside(self, failure: ToolFailure) -> None:
        """Give up on this number for the rest of the run, after a tool failed on it."""
        logger.warning("{}. Leaving {} unfactored", failure, format_number(self.n))
        self.tool_failed = True

    def _replace_composite(
        self, n: int, method: str, factors: list[int], progress: CompositeProgress, *, cofactor_only: bool = False
    ) -> list[int]:
        """Replace a composite factor with the factors a method found for it.

        Each composite factor found inherits the given progress, or the composite itself takes it if it did not split.
        If the run's work goes to the cofactor only, the largest factor, a composite factor the run found with it
        inherits the work from before the run instead, as the run found its prime factors rather than missing them.
        Any change to an unfinished number is checkpointed at once.

        Returns:
            list[int]: The factors that are themselves composite.
        """
        split = len(factors) > 1
        before = self._progress_of(n)

        if split:
            self.methods.append(method)

        changed = split or before != progress
        self.composite_factors.remove(n)

        if n not in self.composite_factors:
            _ = self._progress.pop(n, None)

        composites: list[int] = []

        for factor in factors:
            if is_prime(factor):
                self.prime_factors.append(factor)
            else:
                if not split:
                    inherited = progress
                else:
                    source = before if cofactor_only and factor != max(factors) else progress
                    inherited = source.for_factor(factor)

                    if self._runs is not None:
                        self._runs.note_inherited(factor)

                # A factor may equal another remaining composite, whose own progress is kept as well.
                existing = self._progress.get(factor)
                self._progress[factor] = inherited if existing is None else existing.merged(inherited)
                self.composite_factors.append(factor)
                composites.append(factor)

        if changed and not self.factored and self._backend is not None:
            self._backend.checkpoint(self)

        return composites

    def _finish(self) -> None:
        """Log and submit the factorization if complete."""
        if not self.factored:
            return

        if len(self.methods) > 1:
            log_factor_result(set(self.methods), self.n, self.prime_factors)

        if not self._submitted and self._backend is not None:
            self._backend.submit([self])
            self._submitted = True

    def _factor_final(self, n: int, first_method: str | None = None) -> None:
        """Completely factor a composite using the final methods.

        The fastest eligible method is tried first, unless another is given, whose sample has been claimed for
        statistics. If a method fails or does not split the composite, the remaining eligible methods are tried in turn,
        and the number is set aside once none are left. Any factors that are themselves composite, which a final method
        isn't expected to leave, are logged with a warning and then factored in the same way, starting again from the
        fastest method.
        """
        digits = len(str(n))
        methods = list(self._config.final_methods.for_digits(digits))
        method = first_method
        sample = first_method is not None

        while self.active and methods:
            if method is None:
                method, sample = self._stats.choose_final_method(digits, JOB_THREADS, methods)

            methods.remove(method)

            try:
                factors = self._run_final(n, method, sample=sample)
            except ToolFailure as e:
                failure = e
            else:
                if len(factors) > 1:
                    progress = self._progress_of(n)

                    for composite in self._replace_composite(n, FINAL_METHOD_NAMES[method], factors, progress):
                        # A final method is expected to split a composite into primes, so a composite factor may
                        # point to a problem with the tool or how it is run.
                        parent = "" if n == self.n else f", a factor of {format_number(self.n)}"
                        logger.warning(
                            "{} left the composite factor {} of {}{}",
                            FINAL_METHOD_NAMES[method],
                            format_number(composite),
                            format_number(n),
                            parent,
                        )
                        self._factor_final(composite)

                    return

                failure = ToolFailure(f"{FINAL_METHOD_NAMES[method]} did not find a factor of {format_number(n)}")

            if not methods:
                self._set_aside(failure)
                return

            logger.warning("{}. Trying another method", failure)
            method = None

    def _factor_generic(
        self,
        method: str,
        needed: Callable[[CompositeProgress], bool],
        run: Callable[[int, CompositeProgress], tuple[list[int], CompositeProgress]],
        *,
        cofactor_only: bool = False,
    ) -> None:
        """Run a method on each remaining composite that still needs it, judged from its progress.

        The run function factors a composite given its progress, returning the factors found and the composite's
        progress once the method has run on it, which goes to the cofactor only if cofactor_only is set (as for
        _replace_composite). A number counts as started only once a method has been run on it, rather than skipped for
        work a previous run saved.
        """
        for n in list(self.composite_factors):
            if n not in self.composite_factors or not needed(progress := self._progress_of(n)):
                continue

            self.started = True

            try:
                factors, after = run(n, progress)
            except FinalMethodNeeded as e:
                logger.info("Immediately doing {} on {} for statistics", FINAL_METHOD_NAMES[e.method], format_number(n))
                self._factor_final(n, e.method)
            except ToolFailure as e:
                self._set_aside(e)
            else:
                _ = self._replace_composite(n, method, factors, after, cofactor_only=cofactor_only)

            if not self.active:
                break

        self._finish()

    def _factor_pretest(self, method: PretestMethod, factor_func: Callable[[int], list[int]]) -> None:
        """Run a method that is done once per composite on each remaining composite not yet given it."""
        self._factor_generic(
            PRETEST_METHOD_NAMES[method],
            lambda progress: method not in progress.completed,
            lambda n, progress: (factor_func(n), progress.after(method)),
        )

    def factor_yafu_direct(self) -> None:
        """Factor using YAFU's automatic method selection.

        YAFU does its own pretesting, so the progress recorded by the standard methods is not consulted.
        """
        self._factor_generic(
            "YAFU", lambda _: True, lambda n, progress: (factor_yafu_direct(n, *self._yafu_args), progress)
        )

    def factor_tf(self) -> None:
        """Factor using trial factoring."""
        self._factor_pretest("tf", lambda n: factor_tf(n, self._stats, self._runs))

    def factor_rho(self) -> None:
        """Factor using Pollard's Rho algorithm."""
        self._factor_pretest("rho", lambda n: factor_yafu(n, "rho", *self._yafu_args))

    def factor_pm1(self) -> None:
        """Factor using Pollard's P-1 algorithm."""
        self._factor_pretest("pm1", lambda n: factor_yafu(n, "pm1", *self._yafu_args))

    def factor_ecm(self, level: int) -> None:
        """Factor using ECM up to the specified level, on each remaining composite that needs it.

        A composite's progress records the curves as they ran, which may complete more than the level, or less if YAFU
        stopped at a factor. Each composite runs the levels it hasn't completed in turn until it reaches the given one,
        so that a cofactor left by a factor found partway through a level completes that level and still reaches the
        given one, as do the composite factors a run finds.
        """

        def next_level(progress: CompositeProgress) -> int:
            return max(ECM_MIN_LEVEL, progress.ecm_level + 1)

        def needed(progress: CompositeProgress) -> bool:
            return (
                progress.ecm_level < level
                and self._ecm_needed(progress.n)
                and (progress.n, next_level(progress)) not in self._ecm_runs
            )

        def run(n: int, progress: CompositeProgress) -> tuple[list[int], CompositeProgress]:
            run_level = next_level(progress)
            self._ecm_runs.add((n, run_level))
            factors, work = factor_ecm(n, run_level, self._config.final_methods, *self._yafu_args)
            after = progress.after_ecm(work)

            if len(factors) == 1 and after.ecm_level < run_level:
                logger.warning(
                    "ECM ran only {} at level {} on {} without finding a factor, so the level is left incomplete",
                    format_count(work.curves, "curve"),
                    run_level,
                    format_number(n),
                )

            return factors, after

        while self.active and any(needed(self._progress_of(n)) for n in self.composite_factors):
            self._factor_generic("ECM", needed, run, cofactor_only=True)

    def factor_final(self) -> None:
        """Factor each remaining composite using its own fastest final method, falling back to the others."""
        self.started = True

        for n in self.composite_factors.copy():
            self._factor_final(n)

        self._finish()


def format_factorization(number: Number | Submission, separator: str) -> str:
    """Format a number's known factorization as "n=<factors>".

    Every factor is listed individually, including repeats and any remaining composite factors, so the product of the
    listed factors is always the original number.

    Returns:
        str: Formatted factorization of the number.
    """
    return f"{number.n}={separator.join(map(str, (*number.prime_factors, *number.composite_factors)))}"
