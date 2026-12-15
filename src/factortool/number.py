# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Number factorization methods for factortool."""

from __future__ import annotations

import contextlib
import math
import re
import threading
import time

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast, override

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence
    from pathlib import Path

from loguru import logger

from factortool.assignments import assignment_expired
from factortool.constants import (
    ECM_CURVES,
    FINAL_METHOD_NAMES,
    MIN_FACTORABLE,
    NFS_CADO_MIN_DIGITS,
    NFS_YAFU_MIN_DIGITS,
    PM1_B1,
    PM1_B2,
    RHO_GCDS,
)
from factortool.ecm import gmp_ecm_default_b2
from factortool.jobs import Duration, job_cpus, limit_threads
from factortool.model import STAGES, Decision, ExploreKind
from factortool.progress import CompositeProgress, EcmWork
from factortool.runs import logged_run
from factortool.tools import (
    ToolFailure,
    ToolGroup,
    ToolRunaway,
    ToolStopped,
    parse_avx_ecm_zero_result,
    parse_yafu_ecm_curves,
    parse_yafu_ecm_found,
    parse_yafu_ecm_stages,
    run_cado_nfs,
    run_yafu,
    stop_tools,
    time_left,
    tool_cpu_limit,
    tool_failures,
    tool_group,
)
from factortool.util import (
    SMALL_PRIME_LIMIT,
    format_count,
    format_number,
    is_prime,
    log_factor_result,
    perfect_root,
    small_primes,
)

if TYPE_CHECKING:
    from factortool.chances import PretestMethod
    from factortool.config import Config, YafuPaths
    from factortool.model import FactoringModel, SplitRun
    from factortool.runs import RunLog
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

# What the log calls each method a composite may be finished by: the final methods, and YAFU's factor(), which finishes
# a composite a tool ran away on in standard mode (Number._ran_away).
FINISHING_NAMES: dict[str, str] = {**FINAL_METHOD_NAMES, "yafu": "YAFU"}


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

    def drop(self, number: Number) -> None:
        """Give up a number's assignment, so that no later run resumes it."""
        ...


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


class EcmSmooth(Exception):
    """A run of ECM that found its composite smooth: AVX-ECM had a curve with a zero result, and nothing split it.

    The curve's order was smooth modulo every prime factor of the composite at once, as happens where the factors are
    all small, so that its gcd was the composite itself. A composite on which this happens may well have it happen
    again at the next level, and so is finished by YAFU's factor() instead (Number._rescue). Only AVX-ECM reports it,
    so where GMP-ECM runs the curves, such a composite goes on to its next step as one in which nothing was found.
    """

    def __init__(self, n: int) -> None:
        """Initialize the exception for the composite found smooth."""
        super().__init__(f"AVX-ECM had a zero result on {format_number(n)} without splitting it, as for small factors")


class EcmRun(NamedTuple):
    """The outcome of a run of ECM on a composite."""

    # The factors found, which is the composite alone if none were.
    factors: list[int]

    # The curves run, as they ran.
    work: EcmWork

    # The factors the curves found, apart from the cofactor they leave, or None if YAFU didn't report them.
    found: tuple[int, ...] | None = None


def factor_ecm(  # ruff: ignore[too-many-parameters] (The curves and which chunk they are, apart from the run's place)
    n: int,
    level: int,
    yafu: YafuPaths,
    runs: RunLog | None = None,
    *,
    curves: int,
    part: int | None = None,
) -> EcmRun:
    """Factor a number using a level of ECM's schedule via YAFU, with as many threads as the current job's CPUs.

    Args:
        n: The number.
        level: The level, whose B1 the curves have.
        yafu: Where YAFU and its files are.
        runs: Where to record the run, or None not to record it.
        curves: The curves to run.
        part: Which chunk of a level run as several the curves are (ChunkedLevel), or None for a level run whole. A
            chunk's factors aren't logged here, as its number logs those that are new to it.

    Returns:
        EcmRun: The factors found and the curves run.

    Raises:
        EcmSmooth: If AVX-ECM found the composite smooth.
        ToolFailure: If YAFU fails.
        YafuError: If ECM has now failed too many times in a row.
    """
    (factors, _, _), work, found, smooth = run_ecm(n, curves, ECM_CURVES[level][1], yafu, runs)

    if smooth:
        raise EcmSmooth(n)

    if len(factors) > 1 and part is None:
        log_factor_result(["ECM"], n, factors)

    return EcmRun(factors, work, found)


# What a run of a method on a composite gives Number._run_method: the factors found, the composite's progress once it
# has run, and the factors the run found apart from the cofactor, if known.
type MethodOutcome = tuple[list[int], CompositeProgress, tuple[int, ...] | None]


class MethodRun(NamedTuple):
    """A finished run of a factoring method on a composite, as recorded."""

    # The sorted factors found, which is the composite alone if none were.
    factors: list[int]

    # How long it took, in seconds.
    execution_time: float

    # The threads it ran with.
    threads: int


def run_ecm(  # ruff: ignore[too-many-parameters] (The curves, where they run, and whether tuning checks with them)
    n: int, curves: int, b1: int, yafu: YafuPaths, runs: RunLog | None, *, check: bool = False
) -> tuple[MethodRun, EcmWork, tuple[int, ...] | None, bool]:
    """Run curves of ECM with a B1 on a number via YAFU, with as many threads as the current job's CPUs.

    The run is recorded in the run log, if any, as tuning's check of ECM's estimate if it is one, and as having found
    the number smooth (EcmSmooth) if AVX-ECM had a zero result and the number didn't split.

    Returns:
        tuple[MethodRun, EcmWork, tuple[int, ...] | None, bool]: The factors found, the time taken and the threads
            used, the curves run, as they ran, the factors YAFU reports the curves found, apart from the cofactor, if
            it does, and whether the number was found smooth.

    Raises:
        ToolFailure: If YAFU fails.
        YafuError: If ECM has now failed too many times in a row.
    """
    threads = job_cpus()
    expression, options = ecm_command(n, curves=curves, b1=b1, threads=threads)

    with logged_run(runs, "ecm", n, threads) as run:
        run.ecm_check = check

        # A run that fails or is abandoned is recorded with the curves it was asked for.
        run.ecm_work = EcmWork(b1=b1, curves=curves)
        result = run_yafu("ECM", n, expression, threads, yafu, *options)
        work = ecm_work_run(result.output, b1, curves)
        run.finish(result.factors, result.execution_time, result.cpu_time, work)
        smooth = len(result.factors) == 1 and parse_avx_ecm_zero_result(result.output)

        if smooth:
            run.outcome = "smooth"

    found = parse_yafu_ecm_found(result.output)

    return MethodRun(result.factors, result.execution_time, threads), work, found, smooth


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
        options.extend(["-rhomax", str(RHO_GCDS)])
    elif method == "pm1":
        options.extend(["-B1pm1", str(PM1_B1), "-B2pm1", str(PM1_B2)])

    if method == "nfs":
        # YAFU silently runs SIQS instead of NFS below its QS/NFS crossover.
        options.extend(["-xover", "1"])

    return options


# The parameters of each pretest, recorded with its runs: those it is given. The B2 P-1 actually runs to depends on how
# the session's YAFU runs it, which the session records.
PRETEST_PARAMETERS: dict[str, dict[str, int]] = {
    "tf": {"bound": SMALL_PRIME_LIMIT},
    "rho": {"gcds": RHO_GCDS},
    "pm1": {"b1": PM1_B1, "b2": PM1_B2},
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


def factor_yafu(n: int, method: str, yafu: YafuPaths, runs: RunLog | None = None) -> list[int]:
    """Factor a number using YAFU with a specified method, with as many threads as the current job's CPUs.

    Rho and P-1 are single-threaded, so they always run with one.

    Returns:
        list[int]: List of factors found.

    Raises:
        ValueError: If the number is too small for YAFU NFS.
        ToolFailure: If YAFU fails, or for NFS doesn't run its own NFS, as when it falls back to SIQS.
        YafuError: If the method has now failed too many times in a row.
    """
    factors = run_yafu_method(n, method, yafu, runs).factors

    if len(factors) > 1:
        log_factor_result([YAFU_METHOD_NAMES[method]], n, factors)

    return factors


def run_yafu_method(n: int, method: str, yafu: YafuPaths, runs: RunLog | None) -> MethodRun:
    """Run a method on a number using YAFU, with as many threads as the current job's CPUs.

    Rho and P-1 are single-threaded, so they always run with one. The run is recorded in the run log, if any.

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


def factor_yafu_direct(
    n: int, yafu: YafuPaths, runs: RunLog | None = None, *, work: float | None = None, rescue: bool = False
) -> list[int]:
    """Factor a number using YAFU's automatic method selection, with as many threads as the current job's CPUs.

    Args:
        n: The number.
        yafu: Where YAFU and its files are.
        runs: Where to record the run, or None not to record it.
        work: The t-level of ECM already run on the number, which YAFU skips, or None if none is known. One below 1,
            which YAFU would read as a share of the number's digits, is left out.
        rescue: Whether it is standard mode's run on a composite another tool ran away on (RunEntry.rescue).

    Returns:
        list[int]: List of factors found.
    """
    threads = job_cpus()
    options = ["-threads", str(threads)]

    if work is not None and work >= 1:
        options.extend(["-work", f"{work:.1f}"])

    with logged_run(runs, "yafu", n, threads) as run:
        run.rescue = rescue
        result = run_yafu("YAFU", n, f"factor({n})", threads, yafu, *options, must_split=True)
        factors = result.factors
        run.finish(factors, result.execution_time, result.cpu_time)

    log_factor_result(["YAFU"], n, factors)

    return factors


def factor_nfs_cado(n: int, cado_nfs_path: Path, work_path: Path, runs: RunLog | None = None) -> list[int]:
    """Factor a number using CADO-NFS, with as many threads as the current job's CPUs.

    Returns:
        list[int]: List of factors found.

    Raises:
        ValueError: If the number is too small for CADO-NFS.
    """
    factors = run_nfs_cado(n, cado_nfs_path, work_path, runs).factors
    log_factor_result([FINAL_METHOD_NAMES["nfs_cado"]], n, factors)

    return factors


def run_nfs_cado(n: int, cado_nfs_path: Path, work_path: Path, runs: RunLog | None) -> MethodRun:
    """Run CADO-NFS on a number, with as many threads as the current job's CPUs.

    The run is recorded in the run log, if any, along with the CADO-NFS revision.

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


def factor_tf(n: int, runs: RunLog | None = None) -> list[int]:
    """Factor a number using trial factoring.

    Returns:
        list[int]: List of factors found.
    """
    factors = run_tf(n, runs).factors

    if len(factors) > 1:
        log_factor_result(["TF"], n, factors)

    return factors


def run_tf(n: int, runs: RunLog | None) -> MethodRun:
    """Run trial factoring on a number, dividing it by every small prime.

    The run is recorded in the run log, if any.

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


@dataclass(eq=False)
class ChunkedLevel:
    """A level of ECM run on a composite as several chunks of its curves, each a single-threaded job of its own.

    Its number runs each chunk (Number.run_ecm_chunk) and counts it as ended (Number.end_ecm_chunk), from as many
    threads at once as there are chunks, under its lock, which guards this state too. The level ends once every chunk
    has ended or been dropped, and the chunks not yet started are dropped once one finds a factor or its tool fails.
    Once one's tool runs away, those running are stopped too (tools.stop_tools).
    """

    # The composite.
    n: int

    level: int

    # The curves of each chunk (FactoringModel.ecm_chunks).
    curves: tuple[int, ...]

    # The level of ECM explored, claimed for the whole level, or None if it isn't explored.
    explore: Decision | None = None

    # The chunks that haven't yet ended, nor been dropped.
    outstanding: set[int] = field(init=False)

    # The chunks that have started.
    started: set[int] = field(default_factory=set)

    # The chunks that ran to the end, without their tool failing or being abandoned.
    ran: set[int] = field(default_factory=set)

    # The composites the chunks' work goes to: the composite, and the composite factors the chunks found of it.
    lineage: set[int] = field(init=False)

    # The curves run by the chunks that ended.
    curves_run: int = 0

    # Whether a chunk found a factor.
    split: bool = False

    # Whether a chunk that was to run didn't run to the end, as it was dropped, its tool failed or it was abandoned.
    incomplete: bool = False

    # Whether a chunk's tool ran away, which stops the rest (tools.stop_tools), and the group of the chunks' runs.
    ran_away: bool = False
    tools: ToolGroup = field(default_factory=ToolGroup)

    def __post_init__(self) -> None:
        """Count every chunk as outstanding, and the composite as the only one the work goes to."""
        self.outstanding = set(range(len(self.curves)))
        self.lineage = {self.n}

    @property
    def chunks(self) -> tuple[EcmChunk, ...]:
        """The level's chunks, in order."""
        return tuple(EcmChunk(self, index) for index in range(len(self.curves)))


class EcmChunk(NamedTuple):
    """A chunk of a level of ECM run as several: the level and the index of its curves."""

    level: ChunkedLevel
    part: int


def _warn_incomplete_level(n: int, level: int, curves: int) -> None:
    """Warn that a level of ECM ran short of its curves on a composite without finding a factor."""
    logger.warning(
        "ECM ran only {} at level {} on {} without finding a factor, so the level is left incomplete",
        format_count(curves, "curve"),
        level,
        format_number(n),
    )


def _split_by(n: int, factor: int) -> list[int]:
    """Split a number by its greatest common divisor with a factor, if that is a proper divisor of it.

    Returns:
        list[int]: The divisor and its cofactor, or the number alone.
    """
    common = math.gcd(n, factor)

    return [common, n // common] if 1 < common < n else [n]


def refine_by_found(n: int, found: Sequence[int]) -> tuple[list[int], tuple[int, ...]]:
    """Split a composite by factors found of a number it divides, into the parts made of their primes and the rest.

    The parts made of the found factors' primes are split by each found factor in turn, and the rest, coprime to all of
    them, is left whole.

    Returns:
        tuple[list[int], tuple[int, ...]]: Factors of the composite whose product is it, the composite alone if the
            found factors don't split it, and those of them made of the found factors' primes.
    """
    product = math.prod(found)
    part, rest = 1, n

    while (common := math.gcd(rest, product)) > 1:
        part *= common
        rest //= common

    pieces = [part] if part > 1 else []

    for factor in found:
        pieces = [piece for x in pieces for piece in _split_by(x, factor)]

    return [*pieces, *([rest] if rest > 1 else [])], tuple(pieces)


def resolve_composite(n: int, primes: Iterable[int]) -> list[int]:
    """Split a composite as far as it can be without running a method on it.

    It is divided by each of the given primes as often as they divide it, and what is left, if a perfect power, is split
    into copies of its root. These are the factors that YAFU's SIQS can leave of a number with repeated prime factors.

    Returns:
        list[int]: Factors of the composite whose product is it, the composite alone if it can't be split.
    """
    pieces: list[int] = []

    for p in sorted(set(primes)):
        while n % p == 0:
            n //= p
            pieces.append(p)

    if n > 1:
        root, exponent = perfect_root(n)
        pieces.extend([root] * exponent)

    return pieces


class Number:  # ruff: ignore[too-many-public-methods] (The engine runs each kind of step, and a level's chunks)
    """Representation of a number to be factored."""

    n: int
    prime_factors: list[int]
    composite_factors: list[int]
    methods: list[str]

    expires_at: float | None
    started: bool
    tool_failed: bool

    _progress: dict[int, CompositeProgress]

    # The composites and the ECM levels running or cut short on them: those YAFU ran fewer curves of than asked, or
    # whose run failed or was dropped. A composite that would run one again is finished instead. A level that ran every
    # curve asked but fell short of its t-level, as YAFU's B2 was smaller than planned, may run again for the rest.
    _ecm_runs: set[tuple[int, int]]

    # The final method each composite's job was last sized for (final_cpus), so that one that runs another instead is
    # limited to the threads that one needs.
    _sized: dict[int, str]

    _model: FactoringModel
    _config: Config
    _backend: ResultSink | None
    _runs: RunLog | None
    _submitted: bool

    # Guards the factors, the progress and a level's chunks while chunks of a level of ECM run at once (ChunkedLevel).
    _lock: threading.RLock

    def __init__(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (Resuming needs factors and progress)
        self,
        n: int,
        config: Config,
        model: FactoringModel,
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
        self._model = model
        self._config = config
        self._backend = backend
        self._runs = runs
        self._submitted = False
        self.expires_at = None
        self.started = False
        self.tool_failed = False

        self._ecm_runs = set()
        self._sized = {}
        self._lock = threading.RLock()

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

    def _decision(
        self,
        n: int,
        *,
        claim: bool = False,
        time_left: float | None = None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision:
        """Decide what a remaining composite should run next.

        A composite whose next level of ECM has already run on it, which YAFU cut short without finding a factor, is
        finished instead, and one a tool ran away on (CompositeProgress.rescue) is finished by YAFU's factor(), with
        nothing explored.

        Args:
            n: The composite.
            claim: Whether to claim an exploration, as the composite is about to run it.
            time_left: The seconds left before the composite's job would be abandoned, if it has a deadline.
            only: The kind of exploration that may be made, if not either (FactoringModel.decide).
            job: The CPUs the composite's job holds and the final method it was sized for, once it runs.

        Returns:
            Decision: The decision.
        """
        if (progress := self._progress_of(n)).rescue:
            return Decision(final_method="yafu")

        decision = self._model.decide(progress, claim=claim, time_left=time_left, only=only, job=job)

        if (
            decision.stage is not None
            and (level := STAGES[decision.stage].level) is not None
            and (n, level) in self._ecm_runs
        ):
            return Decision(final_method=self._model.final_order(len(str(n)))[0])

        return decision

    def needs(self, stage: int) -> bool:
        """Whether a remaining composite should run a stage, or an earlier one.

        Returns:
            bool: True if one should.
        """
        return self.active and any(
            (decision := self._decision(n, only="stage")).stage is not None and decision.stage <= stage
            for n in self.composite_factors
        )

    def needs_final(self) -> bool:
        """Whether a remaining composite should be finished with a final method.

        Returns:
            bool: True if one should.
        """
        return self.active and any(self._decision(n, only="final").is_final for n in self.composite_factors)

    def drop_assignment(self) -> None:
        """Give up the number's assignment, if any, so that no later run resumes it, as it can't be finished in time."""
        if self._backend is not None:
            self._backend.drop(self)

    def _finishing(self, time_left: float | None) -> list[tuple[int, str, int]]:
        """Give each remaining composite to be finished now, the final method it is to run, and its size.

        In yafu mode, every composite runs YAFU's factor(). Otherwise a composite that may explore a final method is
        taken to run it, as it will unless the budget is spent first, when the method it runs instead is limited to the
        threads it needs (_run_final).

        Args:
            time_left: The seconds left before the job would be abandoned, if it has a deadline.

        Returns:
            list[tuple[int, str, int]]: The composites, each with its method, "yafu" for YAFU's factor(), and digits.
        """
        if self._config.factoring_mode == "yafu":
            return [(n, "yafu", len(str(n))) for n in self.composite_factors]

        return [
            (n, decision.final_method, len(str(n)))
            for n in self.composite_factors
            if (decision := self._decision(n, time_left=time_left, only="final")).is_final
            and decision.final_method is not None
        ]

    def final_cpus(self, time_left: float | None) -> int:
        """Give the CPUs a job finishing the number's composites, one after another, needs (FactoringModel.job_threads).

        The method each composite is sized for is kept, so that one running another can be told apart (_run_final).

        Args:
            time_left: The seconds left before the job would be abandoned, if it has a deadline.

        Returns:
            int: The CPUs.
        """
        finishing = self._finishing(time_left)

        if self._config.factoring_mode != "yafu":
            self._sized = {n: method for n, method, _ in finishing}

        return self._model.job_threads([(method, digits) for _, method, digits in finishing], time_left)

    @property
    def final_methods(self) -> tuple[str, ...]:
        """The final methods the number's composites were last sized for (final_cpus), each once, in standard mode."""
        return tuple(dict.fromkeys(self._sized.values()))

    def final_duration(self, time_left: float | None) -> Duration | None:
        """Estimate how long a job finishing the number's composites takes on the CPUs it needs.

        It is FactoringModel.job_duration's, on the CPUs final_cpus would give, without keeping the methods sized. A
        fallback the job runs after a method fails isn't counted.

        Args:
            time_left: The seconds left before the job would be abandoned, if it has a deadline.

        Returns:
            Duration | None: The duration, or None if a composite's method has nothing to tell it from.
        """
        runs = [(method, digits) for _, method, digits in self._finishing(time_left)]

        return self._model.job_duration(runs, self._model.job_threads(runs, time_left))

    def stage_duration(self, stage: int) -> Duration | None:
        """Estimate how long a job running the stages up to one on the number (factor_stage) takes.

        It is the sum of the durations (FactoringModel.stage_duration) of the stage each remaining composite is to run
        next, of those to run one up to the given one. The stages the cofactors of a factor found then run in the same
        job aren't counted.

        Returns:
            Duration | None: The duration on one CPU, or None if a stage to run has no estimate.
        """
        likely = longest = 0.0

        for n in self.composite_factors:
            decision = self._decision(n, only="stage")

            if decision.stage is None or decision.stage > stage:
                continue

            stage_info = STAGES[decision.stage]

            if (duration := self._model.stage_duration(stage_info, len(str(n)), self._progress_of(n))) is None:
                return None

            likely += duration.likely
            longest += duration.longest

        return Duration(likely, longest)

    def chunk_duration(self, chunk: EcmChunk) -> Duration | None:
        """Estimate how long a chunk's job takes (FactoringModel.ecm_chunks_duration).

        The job of the level's first chunk goes on with each chunk still to start (claim_ecm_chunk), so it is taken to
        run them all.

        Returns:
            Duration | None: The duration on one CPU, or None if the level has no estimate.
        """
        level, index = chunk

        with self._lock:
            parts = sorted({index} | (level.outstanding - level.started)) if index == 0 else [index]

        return self._model.ecm_chunks_duration(level.level, len(str(level.n)), [level.curves[x] for x in parts])

    def cannot_finish(self, time_left: float) -> bool:
        """Whether a composite's final method is sure to take longer than the time left (FactoringModel.cannot_finish).

        Returns:
            bool: True if one is.
        """
        return any(
            self._model.cannot_finish(method, digits, time_left) for _, method, digits in self._finishing(time_left)
        )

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
    def _yafu_args(self) -> tuple[YafuPaths, RunLog | None]:
        """Trailing arguments shared by every YAFU-backed factoring function."""
        return (self._config.yafu_paths, self._runs)

    @property
    def _nfs_cado_args(self) -> tuple[Path, Path, RunLog | None]:
        """Trailing arguments for the CADO-NFS factoring function."""
        # CADO-NFS is only ever eligible if the path is provided in the configuration.
        cado_nfs_path = cast("Path", self._config.cado_nfs_path)

        return (cado_nfs_path, self._config.work_path, self._runs)

    def _run_final(self, n: int, method: str, *, limit: bool) -> list[int]:
        """Factor a composite using the final method with the given key, "yafu" for YAFU's factor().

        A method its job wasn't sized for, if limited, runs on no more threads than the job limit and its deadline have
        it need (FactoringModel.job_threads), rather than on every CPU its job holds for another, so that its cost is
        measured on the threads it would have had. Its tool is killed if it runs away (FactoringModel.final_cpu_limit),
        its limit being for the threads it runs on.

        Returns:
            list[int]: List of factors found.
        """
        digits = len(str(n))
        threads = self._model.job_threads([(method, digits)], time_left()) if limit else None

        cpus = job_cpus() if threads is None else max(1, min(job_cpus(), threads))
        cpu_limit = self._model.final_cpu_limit(method, digits, cpus)

        with limit_threads(threads) if threads is not None else contextlib.nullcontext(), tool_cpu_limit(cpu_limit):
            if method == "siqs":
                return factor_yafu(n, "siqs", *self._yafu_args)

            if method == "nfs_yafu":
                return factor_yafu(n, "nfs", *self._yafu_args)

            if method == "yafu":
                return self._factor_yafu_direct(n, self._progress_of(n), rescue=True)

            return factor_nfs_cado(n, *self._nfs_cado_args)

    def _factor_yafu_direct(self, n: int, progress: CompositeProgress, *, rescue: bool = False) -> list[int]:
        """Factor a composite with YAFU's factor(), passing on the t-level of ECM its progress amounts to.

        Args:
            n: The composite.
            progress: Its progress.
            rescue: Whether it is standard mode's run on a composite another tool ran away on (RunEntry.rescue).

        Returns:
            list[int]: List of factors found.
        """
        work = progress.t_level if progress.ecm_work else progress.reported_t_level

        return factor_yafu_direct(n, *self._yafu_args, work=work, rescue=rescue)

    def _set_aside(self, failure: Exception) -> None:
        """Give up on this number for the rest of the run, after a tool failed or ran away on it."""
        with self._lock:
            logger.warning("{}. Leaving {} unfactored", failure, format_number(self.n))
            self.tool_failed = True

    def _ran_away(self, n: int, runaway: ToolRunaway, *, factor: bool = False) -> None:
        """Handle a tool's run that ran away on a composite (tools.ToolRunaway).

        In standard mode, the composite is finished by YAFU's factor() instead (_rescue), unless that is what ran away.
        The number fails otherwise, and its assignment is dropped, so that no later run resumes it only for it to run
        away again.

        Args:
            n: The composite.
            runaway: The run that ran away.
            factor: Whether it was YAFU's factor(), which in yafu mode every run is.
        """
        parent = self._parent(n)

        if self._config.factoring_mode != "yafu" and not factor:
            _ = self._rescue(n, f"{runaway}{parent}")
            return

        description = f"{runaway.description}{parent}"
        self._set_aside(ToolRunaway(runaway.tool, description, runaway.used, runaway.limit, wall=runaway.wall))
        self.drop_assignment()

    def _parent(self, n: int) -> str:
        """Give what to add to a message about a composite to say which number it is a factor of, if any.

        Returns:
            str: The addition, empty for the number itself.
        """
        return "" if n == self.n else f", a factor of {format_number(self.n)}"

    def _found_smooth(self, n: int, smooth: EcmSmooth) -> None:
        """Have a composite ECM found smooth finished by YAFU's factor(), as one a tool ran away on is (_rescue).

        The curves that found it smooth aren't added to its progress, as they say nothing of the size of its factors
        that its next step should go by.
        """
        _ = self._rescue(n, f"{smooth}{self._parent(n)}")

    def _rescue(self, n: int, reason: str) -> bool:
        """Have a remaining composite finished by YAFU's factor() (CompositeProgress.rescue), saying why.

        The mark is checkpointed, so that a later run resuming the composite goes straight to factor(), rather than
        run the step again only for it to run away again.

        Returns:
            bool: True if it was marked, or False, saying nothing, if it no longer remains, as another chunk of its
                level split it.
        """
        with self._lock:
            if n not in self.composite_factors:
                return False

            self._progress[n] = self._progress_of(n).model_copy(update={"rescue": True})
            logger.warning("{}. Finishing it with YAFU's factor() instead", reason)

            if self._backend is not None:
                self._backend.checkpoint(self)

        return True

    def _replace_composite(  # ruff: ignore[too-many-parameters] (The run's outcome, and whose work it is)
        self,
        n: int,
        method: str,
        factors: list[int],
        progress: CompositeProgress,
        *,
        cofactor_only: bool = False,
        found: tuple[int, ...] | None = None,
        run: SplitRun | None = None,
        lineage: set[int] | None = None,
    ) -> list[int]:
        """Replace a composite factor with the factors a method found for it.

        Each composite factor found inherits the given progress, or the composite itself takes it if it did not split.
        If the run's work goes to the cofactor only, a composite factor the run found inherits the work from before the
        run instead, as the run found its prime factors rather than missing them. The factors found are those given,
        or where they aren't known, every factor but the largest, which is taken as the cofactor. Given the run, the
        composite factors' depth weights are reweighted by the smallest factor it found (FactoringModel.split_weights).
        The remaining composites are then split as far as they can be without running a method (_resolve). Any change
        to an unfinished number is checkpointed at once.

        Args:
            n: The composite.
            method: The method's name.
            factors: The factors the method found, the composite alone if it found none.
            progress: The composite's progress once the method has run.
            cofactor_only: Whether the run's work goes to the cofactor only.
            found: The factors the run found apart from the cofactor, if known.
            run: The run, to reweight the composite factors' depths by, if they are to be.
            lineage: The composites a level of ECM's work goes to (ChunkedLevel.lineage), if the run is one of its
                chunks, which those split without a method from its members join.

        Returns:
            list[int]: The factors found that are themselves composite, as the method left them, before any is split
                without a method.
        """
        split = len(factors) > 1
        before = self._progress_of(n)

        if split:
            self.methods.append(method)

        changed = split or before != progress

        # The factors are replaced as a whole once done, so that the number never seems factored meanwhile to a thread
        # looking without its lock.
        primes = list(self.prime_factors)
        remaining = list(self.composite_factors)
        remaining.remove(n)

        if n not in remaining:
            _ = self._progress.pop(n, None)

        composites: list[int] = []
        weights = None

        if split and run is not None:
            smallest = min(found) if found else min(factors)
            weights = self._model.split_weights(before, len(str(smallest)), run)

        for factor in factors:
            if is_prime(factor):
                primes.append(factor)
            else:
                if not split:
                    inherited = progress
                else:
                    was_found = factor in found if found is not None else factor != max(factors)
                    source = before if cofactor_only and was_found else progress
                    inherited = source.for_factor(factor)

                    if weights is not None:
                        inherited = inherited.model_copy(update={"depth_weights": weights})

                    if self._runs is not None:
                        self._runs.note_inherited(factor)

                # A factor may equal another remaining composite, whose own progress is kept as well.
                existing = self._progress.get(factor)
                self._progress[factor] = inherited if existing is None else existing.merged(inherited)
                remaining.append(factor)
                composites.append(factor)

        changed = self._resolve(primes, remaining, lineage) or changed
        self.prime_factors = primes
        self.composite_factors = remaining

        if changed and not self.factored and self._backend is not None:
            self._backend.checkpoint(self)

        return composites

    def _resolve(self, primes: list[int], remaining: list[int], lineage: set[int] | None = None) -> bool:
        """Split the remaining composites, in place, as far as they can be without running a method (resolve_composite).

        A composite is split by the primes found, and each factor of it that is itself composite inherits its progress,
        depth weights included, as finding a factor already known says nothing new of its depth, and joins the lineage
        if the composite was in it. A prime found this way may split another composite in turn.

        Returns:
            bool: Whether any composite was split.
        """
        split = False

        while True:
            known = set(primes)
            found = next(((m, pieces) for m in remaining if len(pieces := resolve_composite(m, known)) > 1), None)

            if found is None:
                return split

            m, pieces = found
            split = True
            progress = self._progress_of(m)
            remaining.remove(m)

            if m not in remaining:
                _ = self._progress.pop(m, None)

            parent = "" if m == self.n else f" of {format_number(self.n)}"
            logger.info(
                "Split the composite factor {}{} by its repeated prime factors into {}",
                format_number(m),
                parent,
                " * ".join(format_number(x) for x in pieces),
            )

            for piece in pieces:
                if is_prime(piece):
                    primes.append(piece)
                    continue

                inherited = progress.for_factor(piece)
                existing = self._progress.get(piece)
                self._progress[piece] = inherited if existing is None else existing.merged(inherited)
                remaining.append(piece)

                if lineage is not None and m in lineage:
                    lineage.add(piece)

                if self._runs is not None:
                    self._runs.note_inherited(piece)

    def _resolve_remaining(self) -> None:
        """Split the remaining composites as far as they can be without running a method, as one resumed may need."""
        with self._lock:
            primes, remaining = list(self.prime_factors), list(self.composite_factors)

            if not self._resolve(primes, remaining):
                return

            self.prime_factors, self.composite_factors = primes, remaining

            if not self.factored and self._backend is not None:
                self._backend.checkpoint(self)

    def _finish(self) -> None:
        """Log and submit the factorization if complete."""
        if not self.factored:
            return

        if len(self.methods) > 1:
            log_factor_result(set(self.methods), self.n, self.prime_factors)

        if not self._submitted and self._backend is not None:
            self._backend.submit([self])
            self._submitted = True

    def _factor_final(self, n: int, first_method: str, *, explored: bool = False) -> None:
        """Completely factor a composite using the final methods, starting with the given one.

        If a method fails or does not split the composite, the ones the model allows in its place are tried in turn,
        cheapest first (FactoringModel.fallbacks), and the number is set aside once none are left. Any factors that are
        themselves composite, which a final method isn't expected to leave, are logged with a warning, and left for the
        steps the model chooses for them.

        A method other than the one the composite's job was sized for (final_cpus), as a fallback, or the method chosen
        where the exploration this one was sized for was no longer to be made, is limited to the threads it needs
        itself. A composite whose job wasn't sized for it is taken to have been sized for the first method.

        A method that runs away (_ran_away) is followed by YAFU's factor() rather than its fallbacks, and the number
        fails if that runs away too. YAFU's factor(), which only a composite that ran away runs here, has no fallbacks,
        and runs on every CPU of the job, whatever it was sized for. Where it fails or runs away, the number's
        assignment is dropped, as no later run could do anything else with the composite. Its failure counts toward
        YAFU's streak of failures, as any other tool's does.
        """
        if first_method == "yafu":
            methods = [first_method]
        else:
            methods = [first_method, *self._model.fallbacks(len(str(n)), first_method, explored=explored)]

        sized = self._sized.get(n, first_method)

        for index, method in enumerate(methods):
            limit = method not in {sized, "yafu"}
            outcome = self._try_final(n, method, limit=limit, explored=explored and index == 0)

            if isinstance(outcome, ToolRunaway):
                self._ran_away(n, outcome, factor=method == "yafu")

                if self.active:
                    self._factor_final(n, "yafu")

                return

            if isinstance(outcome, ToolFailure):
                failure = outcome
            else:
                factors = outcome

                if len(factors) > 1:
                    progress = self._progress_of(n)

                    composites = self._replace_composite(n, FINISHING_NAMES[method], factors, progress, run="final")
                    self._warn_composites_left(FINISHING_NAMES[method], n, composites)

                    return

                failure = ToolFailure(f"{FINISHING_NAMES[method]} did not find a factor of {format_number(n)}")

            if index == len(methods) - 1:
                self._set_aside(failure)

                # Resumed, a rescue would go straight back to factor(), which failed on it, so that a composite it
                # can't factor would fail every run until YAFU's streak of failures ended them.
                if method == "yafu":
                    self.drop_assignment()

                return

            logger.warning("{}. Trying another method", failure)

    def _warn_composites_left(self, method: str, n: int, composites: Iterable[int]) -> None:
        """Warn once about each composite factor a method expected to split a composite into primes left, however often.

        A final method or YAFU's factor() is expected to split a composite into primes, so a composite factor may point
        to a problem with the tool or how it is run.
        """
        parent = "" if n == self.n else f", a factor of {format_number(self.n)}"

        for composite, count in sorted(Counter(composites).items()):
            times = "" if count == 1 else f" {count} times"
            logger.warning(
                "{} left the composite factor {}{} of {}{}",
                method,
                format_number(composite),
                times,
                format_number(n),
                parent,
            )

    def _try_final(self, n: int, method: str, *, limit: bool, explored: bool) -> list[int] | ToolFailure | ToolRunaway:
        """Run a final method on a composite, telling the model how a run exploring it ended.

        A run exploring a method succeeds only if it splits the composite; one that fails, runs away, finds nothing or
        is abandoned doesn't count as a measurement (FactoringModel.explored).

        Returns:
            list[int] | ToolFailure | ToolRunaway: The factors found, or how the method's tool failed or ran away.
        """
        succeeded = False

        try:
            factors = self._run_final(n, method, limit=limit)
            succeeded = len(factors) > 1
        except (ToolFailure, ToolRunaway) as e:
            return e
        finally:
            if explored:
                self._model.explored(Decision(final_method=method, explore=True), len(str(n)), succeeded=succeeded)

        return factors

    def _run_method(  # ruff: ignore[too-many-parameters] (How the run's outcome is applied, and its tool limited)
        self,
        n: int,
        method: str,
        run: Callable[[int, CompositeProgress], MethodOutcome],
        *,
        cofactor_only: bool = False,
        split_run: Callable[[CompositeProgress], SplitRun] | None = None,
        cpu_limit: float | None = None,
    ) -> list[int]:
        """Run a method on a remaining composite, setting the number aside if its tool fails.

        Its tool is killed once it has used the CPU time given, if any, as having run away (_ran_away). A composite ECM
        finds smooth is finished by YAFU's factor() (_found_smooth).

        The run function factors the composite given its progress, returning the factors found, the composite's
        progress once the method has run on it, which goes to the cofactor only if cofactor_only is set, and the factors
        the run found apart from the cofactor, if known (as for _replace_composite). split_run gives the run, from the
        progress once it has run, that reweights the depths of a split's factors.

        Returns:
            list[int]: The factors found that are themselves composite, as the method left them (_replace_composite),
                none if the tool failed or ran away, or ECM found the composite smooth.
        """
        self.started = True

        try:
            with tool_cpu_limit(cpu_limit):
                factors, after, found = run(n, self._progress_of(n))
        except ToolFailure as e:
            self._set_aside(e)
            return []
        except ToolRunaway as e:
            self._ran_away(n, e)
            return []
        except EcmSmooth as e:
            self._found_smooth(n, e)
            return []

        return self._replace_composite(
            n,
            method,
            factors,
            after,
            cofactor_only=cofactor_only,
            found=found,
            run=None if split_run is None else split_run(after),
        )

    def _run_stage(self, n: int, stage: int) -> None:
        """Run a stage on a remaining composite, its tool killed if it runs away (FactoringModel.stage_cpu_limit)."""
        info = STAGES[stage]
        limit = self._model.stage_cpu_limit(info, len(str(n)), self._progress_of(n))

        if info.level is None:
            method = cast("PretestMethod", info.method)
            _ = self._run_method(
                n,
                PRETEST_METHOD_NAMES[method],
                lambda n, progress: (self._pretest(n, method), progress.after(method), None),
                split_run=lambda _: method,
                cpu_limit=limit,
            )
            return

        level = info.level

        def run(n: int, progress: CompositeProgress) -> MethodOutcome:
            self._ecm_runs.add((n, level))
            curves = self._model.curves_left(progress, level, len(str(n)))
            factors, work, found = factor_ecm(n, level, *self._yafu_args, curves=curves)

            if len(factors) == 1 and work.curves < curves:
                _warn_incomplete_level(n, level, work.curves)
            elif work.curves >= curves:
                self._ecm_runs.discard((n, level))

            after = progress.after_ecm(work)

            return factors, after, found

        _ = self._run_method(
            n, "ECM", run, cofactor_only=True, split_run=lambda after: after.ecm_work[-1], cpu_limit=limit
        )

    def _run_explored_stage(self, n: int, decision: Decision) -> None:
        """Run a level of ECM explored on a composite, telling the model whether it ran, as a measurement."""
        stage = cast("int", decision.stage)
        succeeded = False

        try:
            self._run_stage(n, stage)
            succeeded = not self.tool_failed and not self._progress_of(n).rescue
        finally:
            self._model.explored(decision, len(str(n)), succeeded=succeeded)

    def _pretest(self, n: int, method: PretestMethod) -> list[int]:
        """Run a pretest on a composite.

        Returns:
            list[int]: The factors found.
        """
        if method == "tf":
            return factor_tf(n, self._runs)

        return factor_yafu(n, method, *self._yafu_args)

    def factor_stage(self, stage: int) -> ChunkedLevel | None:
        """Run the stages the model chooses, up to the given one, on each remaining composite, until none needs one.

        A level of ECM to be explored is claimed as it is run, and if it no longer may be, the composite is left to be
        finished. A level of ECM whose curves the model divides into several chunks (FactoringModel.ecm_chunks) isn't
        run here, but returned, for the caller to run each of its chunks (run_ecm_chunk, end_ecm_chunk), at once if it
        likes, and then to call this again for the stages after it. Its curves are those of the level left to run, as
        are a level's run here (FactoringModel.curves_left).

        Returns:
        A composite is first split as far as it can be without running a method (resolve_composite), as one resumed may
        need.

        Returns:
            ChunkedLevel | None: The level to run as chunks, or None once no composite needs a stage up to this one.
        """
        self._resolve_remaining()

        while self.active:
            for n in list(self.composite_factors):
                decision = self._decision(n, only="stage")

                if decision.explore and decision.stage is not None and decision.stage <= stage:
                    decision = self._decision(n, claim=True, time_left=time_left(), only="stage")

                    if decision.explore and decision.stage is not None:
                        logger.info(
                            "Running ECM t{} on {} beyond the levels chosen, to explore its cost",
                            STAGES[decision.stage].level,
                            format_number(n),
                        )

                if decision.stage is not None and decision.stage <= stage:
                    if (chunked := self._chunked_level(n, decision)) is not None:
                        return chunked

                    if decision.explore:
                        self._run_explored_stage(n, decision)
                    else:
                        self._run_stage(n, decision.stage)

                    break
            else:
                break

        self._finish()

        return None

    def _chunked_level(self, n: int, decision: Decision) -> ChunkedLevel | None:
        """Give the level of ECM a composite is to run, if the model divides its curves left into several chunks.

        Returns:
            ChunkedLevel | None: The level, or None if the decision isn't a level of ECM, or is one of one chunk.
        """
        if decision.stage is None or (level := STAGES[decision.stage].level) is None:
            return None

        digits = len(str(n))
        curves = self._model.ecm_chunks(level, digits, self._model.curves_left(self._progress_of(n), level, digits))

        if len(curves) == 1:
            return None

        self._ecm_runs.add((n, level))
        logger.info(
            "Running ECM t{} on {} as {} of up to {}",
            level,
            format_number(n),
            format_count(len(curves), "chunk"),
            format_count(max(curves), "curve"),
        )

        return ChunkedLevel(n, level, curves, decision if decision.explore else None)

    def chunk_pending(self, chunk: EcmChunk) -> bool:
        """Whether a chunk of a level of ECM is still to start, as it hasn't, nor been dropped.

        Returns:
            bool: True if it is.
        """
        with self._lock:
            return chunk.part in chunk.level.outstanding - chunk.level.started

    def claim_ecm_chunk(self, level: ChunkedLevel) -> EcmChunk | None:
        """Claim the first chunk of a level of ECM still to start, for the caller to run (run_ecm_chunk with claimed).

        Returns:
            EcmChunk | None: The chunk, or None if none is to start, or the number is no longer being factored.
        """
        with self._lock:
            pending = sorted(level.outstanding - level.started)

            return EcmChunk(level, pending[0]) if pending and self._start_chunk(level, pending[0]) else None

    def _start_chunk(self, level: ChunkedLevel, index: int) -> bool:
        """Mark a chunk of a level of ECM as started, if it is still to start and the number is being factored.

        Requires the lock.

        Returns:
            bool: True if it was marked, False if it isn't to run.
        """
        if index not in level.outstanding - level.started or not self.active:
            return False

        level.started.add(index)
        self.started = True

        return True

    def run_ecm_chunk(self, chunk: EcmChunk, *, claimed: bool = False) -> None:
        """Run a chunk of a level of ECM, unless it has been dropped or the number is no longer being factored.

        Its curves run on the level's composite, and its work, or the factors it finds, go to whichever of the
        composites the level's work goes to remain (_apply_ecm_chunk). The number is set aside if its tool fails, and
        the level's composite finished by YAFU's factor() if its tool runs away (_chunk_ran_away,
        FactoringModel.chunk_cpu_limit) or it finds the composite smooth, and either drops the level's chunks not yet
        started. Of the failures of a
        level's chunks, only the first counts toward its tool's streak of failures (ToolFailures.counted_once), as they
        may all be of one bad composite, and only the first sets the number aside, saying so. A chunk stopped as
        another ran away ends as dropped.

        Args:
            chunk: The chunk.
            claimed: Whether the caller claimed it already (claim_ecm_chunk), so that it is run as it is.
        """
        level, index = chunk

        with self._lock:
            if not claimed and not self._start_chunk(level, index):
                return

        curves = level.curves[index]
        limit = self._model.chunk_cpu_limit(level.level, len(str(level.n)), curves)

        try:
            with tool_failures.counted_once(level), tool_cpu_limit(limit), tool_group(level.tools):
                run = factor_ecm(level.n, level.level, *self._yafu_args, curves=curves, part=index)
        except (ToolRunaway, EcmSmooth) as e:
            self._chunk_ran_away(level, e)
            return
        except ToolStopped:
            return
        except ToolFailure as e:
            with self._lock:
                level.outstanding &= level.started

                if self.tool_failed:
                    logger.warning("{}", e)
                else:
                    self._set_aside(e)

            return

        with self._lock:
            level.ran.add(index)
            level.curves_run += run.work.curves
            self._apply_ecm_chunk(level, run)

    def _chunk_ran_away(self, level: ChunkedLevel, runaway: ToolRunaway | EcmSmooth) -> None:
        """Handle a chunk of a level of ECM that ran away or found its composite smooth, the first stopping the rest.

        The level's chunks not yet started are dropped, those running are stopped (tools.stop_tools), and the level's
        composite is finished by YAFU's factor() (_rescue), unless another chunk has split it already, even while the
        rest were being stopped, which is warned about instead. A chunk that ran away or found it smooth after the first
        did is only logged.
        """
        with self._lock:
            level.outstanding &= level.started
            first, level.ran_away = not level.ran_away, True

        if not first:
            logger.debug("{}, as another chunk of its level did", runaway)
            return

        stop_tools(level.tools)

        # Chunks run only in standard mode, where a runaway is rescued as a composite found smooth is (_ran_away).
        if not self._rescue(level.n, f"{runaway}{self._parent(level.n)}"):
            logger.warning("{}, which another chunk had already split", runaway)

    def _apply_ecm_chunk(self, level: ChunkedLevel, run: EcmRun) -> None:
        """Give a chunk's outcome to the composites the level's work goes to that remain, checkpointing any change.

        A chunk that found no factor ran its curves on each of them, as a factor of the level's composite. One that
        found a factor splits each of them it divides, as for a single run of ECM (_replace_composite with
        cofactor_only), the parts made of the factors found inheriting the work from before the chunk, and the rest
        that work and the chunk's curves. Of those it doesn't split, those coprime to the factors found take its
        curves too, and the rest, a factor another chunk found already, are left as they are. The composite itself is
        split by the factors YAFU gave, as a single run's is. A factor found drops the chunks not yet started.
        """
        factors, work, found = run
        targets = sorted(x for x in level.lineage if x in self.composite_factors)

        if len(factors) > 1:
            level.split = True
            level.outstanding &= level.started

        found_factors = found if found is not None else tuple(x for x in factors if x != max(factors))
        checkpoint = False

        for composite in targets:
            if len(factors) > 1 and composite == level.n:
                pieces, found_pieces = factors, found
            else:
                pieces, found_pieces = refine_by_found(composite, found_factors if len(factors) > 1 else ())

            if len(pieces) > 1:
                log_factor_result(["ECM"], composite, list(pieces))
                after = self._progress_of(composite).after_ecm(work)
                # The composite factors found join the lineage first, so that those split from them do too.
                level.lineage.update(x for x in pieces if not is_prime(x))
                _ = self._replace_composite(
                    composite,
                    "ECM",
                    pieces,
                    after,
                    cofactor_only=True,
                    found=found_pieces,
                    run=work,
                    lineage=level.lineage,
                )
            elif math.gcd(composite, math.prod(found_factors) if len(factors) > 1 else 1) == 1:
                self._progress[composite] = self._progress_of(composite).after_ecm(work)
                checkpoint = True

        if checkpoint and not self.factored and self._backend is not None:
            self._backend.checkpoint(self)

    def drop_ecm_chunk(self, chunk: EcmChunk) -> None:
        """Count a chunk of a level of ECM that won't be started as ended, unless it has started, as claimed."""
        with self._lock:
            if chunk.part not in chunk.level.started:
                _ = self.end_ecm_chunk(chunk)

    def end_ecm_chunk(self, chunk: EcmChunk) -> bool:
        """Count a chunk of a level of ECM as ended, whether it ran or not, ending the level if it was the last.

        Once the level ends, the model is told whether a level explored ran (FactoringModel.explored), which it did
        only if each chunk that was to run did, a level that ran short of its curves without a factor is warned about,
        and the number is submitted if factored.

        Returns:
            bool: True if the level ended with this chunk, so that the number's next stages are for its caller to run,
                False if it had already been counted, or another chunk is still to end.
        """
        level, index = chunk

        with self._lock:
            if index not in level.outstanding:
                return False

            level.outstanding.remove(index)

            if index not in level.ran:
                level.incomplete = True

            if level.outstanding:
                return False

            if level.explore is not None:
                self._model.explored(level.explore, len(str(level.n)), succeeded=not level.incomplete)

            if (
                not level.split
                and not level.incomplete
                and level.n in self.composite_factors
                and level.curves_run < sum(level.curves)
            ):
                _warn_incomplete_level(level.n, level.level, level.curves_run)
            elif not level.incomplete and level.curves_run >= sum(level.curves):
                self._ecm_runs.discard((level.n, level.level))

            self._finish()

            return True

    def factor_yafu_direct(self) -> None:
        """Factor using YAFU's automatic method selection.

        YAFU does its own pretesting, but the t-level of ECM the backend reported, or where standard mode ran ECM on the
        composite before, the t-level that and the work recorded amount to (CompositeProgress.t_level), is passed on as
        work YAFU need not repeat. A composite factor YAFU leaves, which factor() isn't expected to, is warned about and
        factored in turn. Each run splits its composite or sets the number aside, so the runs come to an end, but as a
        guard, they stop once one leaves the factors as they were. A composite is first split as far as it can be
        without running YAFU (resolve_composite).
        """
        self._resolve_remaining()

        while self.active:
            n = self.composite_factors[0]
            before = sorted(self.composite_factors)
            composites = self._run_method(
                n,
                "YAFU",
                lambda n, progress: (self._factor_yafu_direct(n, progress), progress, None),
                cpu_limit=self._model.final_cpu_limit("yafu", len(str(n)), job_cpus()),
            )
            self._warn_composites_left("YAFU", n, composites)

            if sorted(self.composite_factors) == before:
                break

        self._finish()

    def factor_final(self) -> None:
        """Finish each remaining composite the model chooses to finish, with its cheapest final method.

        That includes a composite a final method leaves, if the model chooses to finish it too, or another copy of one
        it finished. Each run splits its composite or sets the number aside, so the runs come to an end, but as a guard,
        a composite whose run left the factors as they were isn't run again. Where the model explores another final
        method's cost, that runs instead. A composite is first split as far as it can be without running a method
        (resolve_composite), which a final method may fail to do.
        """
        self._resolve_remaining()
        unchanged: set[int] = set()

        while self.active:
            for n in self.composite_factors:
                if n in unchanged:
                    continue

                job = (job_cpus(), self._sized.get(n))
                decision = self._decision(n, claim=True, time_left=time_left(), only="final", job=job)

                if decision.is_final and decision.final_method is not None:
                    if decision.explore:
                        chosen = self._model.planned(self._progress_of(n)).final_method
                        logger.info(
                            "Running {} on {} in place of {}, to explore its cost",
                            FINAL_METHOD_NAMES[decision.final_method],
                            format_number(n),
                            FINAL_METHOD_NAMES.get(chosen or "", chosen),
                        )

                    self.started = True
                    before = sorted(self.composite_factors)
                    self._factor_final(n, decision.final_method, explored=decision.explore)

                    if sorted(self.composite_factors) == before:
                        unchanged.add(n)

                    break
            else:
                break

        self._finish()


def format_factorization(number: Number | Submission, separator: str) -> str:
    """Format a number's known factorization as "n=<factors>".

    Every factor is listed individually, including repeats and any remaining composite factors, so the product of the
    listed factors is always the original number.

    Returns:
        str: Formatted factorization of the number.
    """
    return f"{number.n}={separator.join(map(str, (*number.prime_factors, *number.composite_factors)))}"
