# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The cost of each factoring step, fitted locally in size from the time its runs held their CPUs for.

Each step but ECM's curves is fitted on its own (CostFit). A run of ECM costs a fixed part, YAFU's start-up and what
else a run pays once, and its curves, each costing what the B1, the size and the engines that ran it make it (EcmFit).
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from scipy import optimize
from scipy import stats as scipy_stats

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, ECM_CURVES
from factortool.scaling import (
    CPU_SERIAL_SD,
    CPU_SHARE_METHODS,
    DEFAULT_SERIAL_FRACTION,
    DEFAULT_SERVER_SHARE,
    SCALED_METHODS,
    SERIAL_PRIOR_SD,
    SERVER_METHODS,
    ThreadScaling,
    cpu_serial_share,
    log_overhead,
    log_overhead_slope,
)
from factortool.tools import AVX_ECM

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from factortool.database import StateDatabase

type FloatArray = npt.NDArray[np.float64]

# The engines that ran the stages of a run of ECM, each None where not known.
Engines = tuple[str | None, str | None]

# The share of the time an interval should hold the cost it is for.
CONFIDENCE = 0.95


def _polynomial(x: float) -> float:
    """Give the feature in which the cost of an operation polynomial in the size of the number is linear.

    Trial factoring, rho, P-1 and each curve of ECM do a fixed amount of arithmetic on the number, whose cost grows
    as a power of its length.

    Returns:
        float: The log of the number's log.
    """
    return math.log(x)


def _quadratic_sieve(x: float) -> float:
    """Give the feature in which the log of the quadratic sieve's cost is linear, its L[1/2] exponent.

    Returns:
        float: sqrt(ln N ln ln N).
    """
    return math.sqrt(x * math.log(x))


def _number_field_sieve(x: float) -> float:
    """Give the feature in which the log of the number field sieve's cost is linear, its L[1/3] exponent.

    Returns:
        float: (ln N)^(1/3) (ln ln N)^(2/3).
    """
    return math.cbrt(x) * math.cbrt(math.log(x)) ** 2


# For each method, the function of ln N that the log of its cost is linear in, following its asymptotic cost, which
# gives the slope a fit's prior falls back to where its runs can't show one.
COST_FEATURES: dict[str, Callable[[float], float]] = {
    "tf": _polynomial,
    "rho": _polynomial,
    "pm1": _polynomial,
    "ecm": _polynomial,
    "siqs": _quadratic_sieve,
    "nfs_yafu": _number_field_sieve,
    "nfs_cado": _number_field_sieve,
    # YAFU's factor() in yafu mode, which the analyzer reports alongside, mostly SIQS at the sizes it is run at.
    "yafu": _quadratic_sieve,
}

# The coefficient of each method's feature in the log of its cost, by its asymptotic cost: the square of the number's
# length for schoolbook arithmetic, L[1/2, 1] for the quadratic sieve and L[1/3, (64/9)^(1/3)] for the number field
# sieve, though the number field sieve's is scaled to what is effective at the sizes it is run at. Its asymptotic cost
# grows 0.16-0.23 in the log a digit from 57 to 110 digits, while recorded runs of YAFU NFS grew 0.05-0.11 a digit at
# 85-110 digits and of CADO-NFS 0.075-0.15 at 57-85, about 0.55 times as fast.
_NFS_EFFECTIVE_SHARE = 0.55
_LAW_COEFFICIENTS: dict[str, float] = {
    "siqs": 1.0,
    "yafu": 1.0,
    "nfs_yafu": _NFS_EFFECTIVE_SHARE * math.cbrt(64 / 9),
    "nfs_cado": _NFS_EFFECTIVE_SHARE * math.cbrt(64 / 9),
}
_POLYNOMIAL_COEFFICIENT = 2.0

# The methods YAFU runs, whose runs are only comparable with others made with the same YAFU.
YAFU_METHODS = frozenset({"rho", "pm1", "ecm", "siqs", "nfs_yafu", "yafu"})

# The methods whose runs stop once they find a factor, so that a run that finds one costs only part of a run in full.
STOPS_ON_FACTOR = frozenset({"rho", "pm1", "ecm"})

# The B1 of the runs of ECM that earlier versions of tune made to measure YAFU's start-up apart, the lowest it runs ECM
# with. A run's fixed cost grows with B1, so they tell little of it at a level's, and are left out.
LEGACY_ECM_STARTUP_B1 = 50

# The curves a tuning run of ECM asks for, a small batch or a large one, each up to its level's: fewer than most levels
# run, so that a run seldom finds the composite's factor and stops early, which leaves it out of the costs. AVX-ECM runs
# no fewer than the small. A run's cost is its fixed part and its curves', which runs of one count can't tell apart, so
# that what they predict of a level's far more curves may be off by a fifth or more; runs of two counts can, and a run
# of four times the curves tells them apart well for four times the cost.
ECM_BATCH_CURVES = 8
ECM_LARGE_BATCH_CURVES = 32

# A run spending less than this share of the CPU time its threads could have used was contended, by other work on its
# CPUs or on their siblings, if it took at least this many seconds. A shorter run's time off the CPU is mostly its
# start-up and the tuner's own work (starting other runs, reading the tool's output), tens of milliseconds at most,
# which is no sign of contention but would leave out most of the short steps' runs, so it is costed by its wall time
# whatever its CPU time. Runs found contended are left out of the costs, and tune warns of its own.
CONTENDED_SHARE = 0.8
CONTENDED_MIN_TIME = 1.0

# A run on several threads leaves CPUs idle in its serial phases, so the CPU time it could have used is taken as that
# of a run with this serial share by Amdahl's law, generously high, so that only a run starved well beyond that is
# contended: t / (1 + s (t - 1)) threads' worth over its wall time.
CONTENDED_SERIAL_SHARE = 0.5

# The methods whose CPU time can't show a run was contended: trial factoring takes milliseconds.
UNCHECKED_CPU_TIME = frozenset({"tf"})

# How far from a size, in digits, the runs its cost is estimated from lie. A run changes the estimates only this near
# it, and the slope their fit is drawn toward only SLOPE_WINDOW times as near.
NEAR_DIGITS = 5
SLOPE_WINDOW = 3

# How far a fit's slope may stray from the slope it is drawn toward, as a share of it: the final methods' slopes, which
# grow with size, are taken from their runs more readily. A slope near zero, as of a step that costs the same at every
# size, may stray by MIN_SLOPE_SD in the log per digit, 2% a digit.
_SLOPE_PRIOR_SHARES: dict[str, float] = {"siqs": 1.0, "nfs_yafu": 1.0, "nfs_cado": 1.0, "yafu": 1.0}
_DEFAULT_SLOPE_PRIOR_SHARE = 0.5
MIN_SLOPE_SD = 0.02

# How much runs of a method of one size vary, as a standard deviation in the log, from recorded runs: SIQS and NFS
# vary with the number, by 10-15%, and the other steps less. A fit takes this as its noise until its runs show
# otherwise, counting it as NOISE_PRIOR_RUNS runs' worth, so that a few runs that happen to agree don't give it an
# interval too narrow to hold.
_NOISE_SDS: dict[str, float] = {"siqs": 0.13, "nfs_yafu": 0.13, "nfs_cado": 0.15}
_DEFAULT_NOISE_SD = 0.10
NOISE_PRIOR_RUNS = 3


def noise_sd(method: str) -> float:
    """Give how much a method's runs of one size are taken to vary before its runs show it, in the log (_NOISE_SDS).

    Returns:
        float: The standard deviation.
    """
    return _NOISE_SDS.get(method, _DEFAULT_NOISE_SD)


# How far apart, in the log, the costs of a step's parameter sets at one size are taken to lie, each set's level being
# drawn toward their common one by that much, so that a window with one size of each set still fits a slope.
SET_OFFSET_SD = 0.25

# The times the noise and the fit are each re-estimated from the other.
_NOISE_ITERATIONS = 3


def ecm_at_once(stage1_engine: str | None) -> int:
    """Give the curves YAFU runs at once on one thread with an engine for stage 1, which it rounds the curves up to.

    AVX-ECM runs its curves in batches, as many at once as its vectors hold, and GMP-ECM one at a time. An unknown
    engine is taken to run them one at a time, leaving the curves as asked.

    Returns:
        int: The curves.
    """
    return AVX_ECM_CURVES_PER_THREAD if stage1_engine == AVX_ECM else 1


def ecm_run_curves(curves: int, at_once: int) -> int:
    """Give the curves YAFU runs when asked for some, rounding up to a multiple of those it runs at once.

    AVX-ECM runs its curves in batches, as many at once as its vectors hold, and GMP-ECM one at a time.

    Returns:
        int: The curves.
    """
    return -(-curves // at_once) * at_once


@dataclass(frozen=True)
class Step:
    """A factoring step whose cost is fitted on its own: a method, and for ECM, the B1 its curves run with."""

    method: str
    b1: int | None = None


@dataclass(frozen=True)
class CostRun:
    """A run's cost in seconds of a CPU, its wall time times its threads."""

    step: Step
    digits: int
    log_n: float
    parameter_set: str | None
    cost: float

    # The units the run ran: for ECM, the curves it ran, and otherwise one.
    units: int = 1

    # Whether the run found a factor and stopped early, so that its cost is only part of the step's (STOPS_ON_FACTOR).
    stopped: bool = False

    # The threads the run had.
    threads: int = 1

    # For ECM, the engines that ran the stages.
    engines: Engines = (None, None)

    # Whether it is a tuning run, on a balanced semiprime, so that whether it found the factor shows the step's reach.
    tuning: bool = False

    # Whether it is tuning's check of ECM's estimate, a level run as factortool runs it rather than a batch of its
    # curves (tune.planner, Planner.next_run), as recorded with it.
    ecm_check: bool = False

    # The run's CPU time over its wall time times its threads, for a method whose CPU time shows its serial share
    # (CPU_SHARE_METHODS), where known and the run lasted at least CONTENDED_MIN_TIME, as a shorter run's time off the
    # CPU is its start-up and the tuner's own work rather than its serial phases. On several threads, it implies the
    # share (cpu_serial_share), and on one, how much work the method does beside its threads (SERVER_METHODS).
    cpu_use: float | None = None


@dataclass(frozen=True)
class Versions:
    """The machine and tools whose runs are comparable with each other."""

    cpu_model: str | None
    yafu: str | None
    cado_nfs: str | None


def latest_cado_nfs_version(database: StateDatabase) -> str | None:
    """Find the CADO-NFS version most recently recorded, which a session records only once CADO-NFS has run.

    Returns:
        str | None: The version, or None if none has been recorded.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        row = cast(
            "tuple[str] | None",
            db.execute(
                "SELECT cado_nfs_version FROM sessions WHERE cado_nfs_version IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone(),
        )

    return None if row is None else row[0]


def session_versions(database: StateDatabase, session_id: int) -> Versions:
    """Give the CPU and YAFU a session recorded, with the CADO-NFS most recently recorded.

    Returns:
        Versions: The versions.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        row = cast(
            "tuple[str | None, str | None] | None",
            db.execute("SELECT cpu_model, yafu_version FROM sessions WHERE id = ?", (session_id,)).fetchone(),
        )

    cpu, yafu = row or (None, None)

    return Versions(cpu, yafu, latest_cado_nfs_version(database))


def latest_versions(database: StateDatabase, cpu: str | None) -> Versions:
    """Give the YAFU the latest session on a CPU recorded, with the CADO-NFS most recently recorded.

    Returns:
        Versions: The versions, the YAFU's None if no session on the CPU recorded one.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        row = cast(
            "tuple[str] | None",
            db.execute(
                "SELECT yafu_version FROM sessions WHERE cpu_model IS ? AND yafu_version IS NOT NULL "
                "ORDER BY id DESC LIMIT 1",
                (cpu,),
            ).fetchone(),
        )

    return Versions(cpu, None if row is None else row[0], latest_cado_nfs_version(database))


def load_cost_runs(database: StateDatabase, versions: Versions) -> list[CostRun]:
    """Read the runs that finished uncontended, tuning and production alike, made on the given CPU with the given tools.

    A run's cost is its wall time times its threads. Failed and abandoned runs are left out, as their time says nothing
    of the method's cost, and so are runs that were contended (contended). A run of a method that stops once it finds
    a factor is marked as stopped if it found one, as its cost is then only part of the step's. A run of ECM is of its
    B1, however many curves it ran, tuning's and production's alike, but for those at LEGACY_ECM_STARTUP_B1. Runs made
    with a tool whose version is unknown can't be told apart by it, so they are left out too.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        rows = cast(
            "list[_RawRow]",
            db.execute(
                _COST_RUNS_QUERY,
                (
                    versions.cpu_model,
                    *COST_FEATURES,
                    *YAFU_METHODS,
                    versions.yafu,
                    versions.cado_nfs,
                    LEGACY_ECM_STARTUP_B1,
                ),
            ).fetchall(),
        )

    steps: dict[tuple[str, int | None], Step] = {}
    runs: list[CostRun] = []

    for raw in rows:
        row = _RunRow(*raw)

        if (step := steps.get((row.method, row.b1))) is None:
            step = steps[row.method, row.b1] = Step(row.method, row.b1)

        if (run := _cost_run(row, step)) is not None:
            runs.append(run)

    return runs


# The runs load_cost_runs reads: those that finished, of a method with a cost, on the CPU and with the tools whose
# versions are given, and of ECM, those of a B1 with curves or a factor found, but for LEGACY_ECM_STARTUP_B1. Standard
# mode's runs of YAFU's factor() on a composite another tool ran away on (RunEntry.rescue) are left out, as they are of
# composites unlike others, with other options than yafu mode's. So are runs of ECM that found their composite smooth
# (number.EcmSmooth), though AVX-ECM runs every curve through both its stages as for a run that found nothing: where
# GMP-ECM runs stage 2 from AVX-ECM's residues, it can't resume a curve whose point is zero, so what it runs for that
# curve isn't the curve's stage 2, and such runs are too rare for the timings the rest would give to be worth telling
# them apart.
_COST_RUNS_QUERY = (
    "SELECT runs.method, runs.n, runs.digits, runs.wall_time, runs.cpu_time, runs.threads, runs.outcome, "  # ruff: ignore[suspicious-sql-string-construction] (Only placeholders are interpolated)
    "CASE runs.method WHEN 'ecm' THEN runs.ecm_b1 END, runs.ecm_curves, runs.ecm_stage1_engine, "
    "runs.ecm_stage2_engine, runs.parameter_set, runs.tuning, runs.ecm_check FROM runs "
    "JOIN sessions ON sessions.id = runs.session_id "
    "WHERE runs.outcome IN ('split', 'no_factor') AND runs.rescue = 0 AND runs.wall_time > 0 "
    "AND sessions.cpu_model IS ? "
    f"AND +runs.method IN ({', '.join('?' * len(COST_FEATURES))}) "
    f"AND (runs.method NOT IN ({', '.join('?' * len(YAFU_METHODS))}) OR sessions.yafu_version = ?) "
    "AND (runs.method != 'nfs_cado' OR sessions.cado_nfs_version = ?) "
    "AND (runs.method != 'ecm' OR (runs.ecm_b1 IS NOT NULL AND runs.ecm_b1 != ? "
    "AND (runs.ecm_curves > 0 OR runs.outcome = 'split'))) "
    "ORDER BY runs.id"
)

# A run's columns as load_cost_runs reads them, in the order of _RunRow's fields.
type _RawRow = tuple[
    str,
    str,
    int,
    float,
    float | None,
    int,
    str,
    int | None,
    int | None,
    str | None,
    str | None,
    str | None,
    int,
    int,
]


class _RunRow(NamedTuple):
    """A run as load_cost_runs reads it."""

    method: str
    n: str
    digits: int
    wall_time: float
    cpu_time: float | None
    threads: int
    outcome: str

    # ECM's B1, None for any other method.
    b1: int | None
    curves: int | None
    stage1_engine: str | None
    stage2_engine: str | None
    parameter_set: str | None
    tuning: int
    ecm_check: int


def _cost_run(row: _RunRow, step: Step) -> CostRun | None:
    """Give the cost of a run load_cost_runs read of a step, unless it was contended.

    Returns:
        CostRun | None: The cost, or None if the run is left out.
    """
    method = row.method

    if contended(method, row.wall_time, row.cpu_time, row.threads):
        return None

    stopped = method in STOPS_ON_FACTOR and row.outcome == "split"
    log_n = math.log(int(row.n))
    cost = row.wall_time * row.threads

    if method != "ecm":
        return CostRun(
            step,
            row.digits,
            log_n,
            row.parameter_set,
            cost,
            1,
            stopped,
            row.threads,
            tuning=bool(row.tuning),
            cpu_use=_cpu_use(row),
        )

    return CostRun(
        step,
        row.digits,
        log_n,
        row.parameter_set,
        cost,
        row.curves or 0,
        stopped,
        row.threads,
        (row.stage1_engine, row.stage2_engine),
        bool(row.tuning),
        bool(row.ecm_check),
    )


def _cpu_use(row: _RunRow) -> float | None:
    """Give a run's CPU time over its wall time times its threads, where it shows its scaling (CostRun.cpu_use).

    Returns:
        float | None: The use, or None if the run's CPU time doesn't show it.
    """
    if (
        row.method not in CPU_SHARE_METHODS
        or row.cpu_time is None
        or row.cpu_time <= 0
        or row.wall_time < CONTENDED_MIN_TIME
    ):
        return None

    return row.cpu_time / (row.wall_time * row.threads)


def contended(method: str, wall_time: float, cpu_time: float | None, threads: int) -> bool:
    """Whether a run was contended, using too little of the CPU time its threads could have (CONTENDED_SERIAL_SHARE).

    Returns:
        bool: True if it was, and False if it wasn't or that can't be told: for trial factoring, a run shorter than
            CONTENDED_MIN_TIME, or one whose CPU time isn't known, as CADO-NFS's isn't on POSIX systems other than
            Linux.
    """
    if cpu_time is None or method in UNCHECKED_CPU_TIME or wall_time < CONTENDED_MIN_TIME:
        return False

    return cpu_time < CONTENDED_SHARE * wall_time * threads / (1 + CONTENDED_SERIAL_SHARE * (threads - 1))


@functools.cache
def t_quantile(dof: float) -> float:
    """Give the quantile of Student's t with some degrees of freedom that an interval of CONFIDENCE reaches out to.

    Returns:
        float: The quantile.
    """
    return float(scipy_stats.t.ppf((1 + CONFIDENCE) / 2, dof))


def _exp(x: float) -> float:
    """Give e to a power, or infinity where that is too large to represent, as far beyond a fit's runs.

    Returns:
        float: The result.
    """
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class CostEstimate:
    """A step's estimated cost at a size, as the log of the seconds of a CPU it takes, with an interval around it."""

    log_cost: float

    # Half the width of the interval for the mean cost, in the log, so that the mean lies within log_cost plus or minus
    # it with the probability CONFIDENCE.
    half_width: float

    # The effective degrees of freedom of the fit the estimate is from, its prior's included, fewer of which leave its
    # residual variance, and so its intervals, less certain.
    dof: float

    # Whether the size is beyond those the step has runs at near it, where the interval assumes the fit's slope holds,
    # which it may not.
    extrapolated: bool = False

    # The interval a single run's cost lies in with the probability CONFIDENCE, as the logs of its ends, if known. Runs
    # vary around the mean, and this holds that variation as well as the mean's uncertainty.
    run_interval: tuple[float, float] | None = None

    # The runs within NEAR_DIGITS of the size the estimate is from.
    runs: int = 0

    # How the step's runs scale with their threads at the size, for a method whose runs may have several.
    scaling: ThreadScaling | None = None

    # How much the step's runs near the size vary, as the standard deviation in the log the fit found, if known.
    noise: float | None = None

    @property
    def run_range(self) -> tuple[float, float] | None:
        """The interval a single run's cost lies in, in seconds of a CPU, if known."""
        return None if self.run_interval is None else (_exp(self.run_interval[0]), _exp(self.run_interval[1]))

    @property
    def cost(self) -> float:
        """The estimated cost, in seconds of a CPU."""
        return _exp(self.log_cost)

    @property
    def low(self) -> float:
        """The low end of the interval for the mean cost, in seconds of a CPU."""
        return _exp(self.log_cost - self.half_width)

    @property
    def high(self) -> float:
        """The high end of the interval for the mean cost, in seconds of a CPU."""
        return _exp(self.log_cost + self.half_width)

    def combined(self, other: CostEstimate) -> CostEstimate:
        """Combine two estimates of the same cost, as when it isn't known which applies, into one that covers both.

        Returns:
            CostEstimate: The estimate midway between them, with an interval reaching the ends of both.
        """
        low = min(self.log_cost - self.half_width, other.log_cost - other.half_width)
        high = max(self.log_cost + self.half_width, other.log_cost + other.half_width)
        run_interval = (
            None
            if self.run_interval is None or other.run_interval is None
            else (min(self.run_interval[0], other.run_interval[0]), max(self.run_interval[1], other.run_interval[1]))
        )

        return CostEstimate(
            (low + high) / 2,
            (high - low) / 2,
            min(self.dof, other.dof),
            self.extrapolated or other.extrapolated,
            run_interval,
            min(self.runs, other.runs),
            self.scaling,
            None if self.noise is None or other.noise is None else max(self.noise, other.noise),
        )


def _set_key(parameter_set: str | None) -> tuple[bool, str]:
    """Order parameter sets, the unnamed one first, so that fits don't depend on the order runs come in.

    Returns:
        tuple[bool, str]: The sort key.
    """
    return parameter_set is not None, parameter_set or ""


@dataclass(frozen=True)
class SetRange:
    """A size at which a step's runs used a parameter set."""

    parameter_set: str | None
    digits: int


def sets_at(observed: Sequence[SetRange], digits: int) -> tuple[str | None, ...]:
    """Give the parameter sets that may apply at a size, from those of the nearest sizes with runs.

    A size between two sizes with runs that used the same set is taken to use it too, as is a size beyond all of them,
    which uses the set of the nearest. A size between two sizes with different sets may use either.

    Args:
        observed: The sizes with runs, each with a set it used, in order of size, then set.
        digits: The size.

    Returns:
        tuple[str | None, ...]: The sets, one or two, or none if there are no runs.
    """
    if not observed:
        return ()

    sizes = [x.digits for x in observed]
    index = bisect.bisect_left(sizes, digits)

    if index < len(sizes) and sizes[index] == digits:
        return tuple(dict.fromkeys(x.parameter_set for x in observed if x.digits == digits))

    if index == 0:
        return (observed[0].parameter_set,)

    below = observed[index - 1].parameter_set
    above = observed[index].parameter_set if index < len(sizes) else None

    if index == len(sizes) or below == above:
        return (below,)

    return (below, above)


def law_slope(method: str, log_n: float) -> float:
    """Give how fast the log of a method's cost grows per digit at a size by its asymptotic cost (COST_FEATURES).

    Returns:
        float: The growth, in the log per digit.
    """
    feature = COST_FEATURES[method]
    coefficient = _LAW_COEFFICIENTS.get(method, _POLYNOMIAL_COEFFICIENT)
    step = 1e-4

    return coefficient * (feature(log_n + step) - feature(log_n - step)) / (2 * step) * math.log(10)


def slope_sd(method: str, centre: float, law: float, centre_sd: float = 0.0) -> float:
    """Give how far a fit's slope may stray from the slope it is drawn toward, as a standard deviation.

    It is the method's share of the larger of the centre and the asymptotic cost's slope, so that a centre near zero
    or below, as runs at nearby sizes can give by chance, doesn't pin the slope there, combined with the centre's own
    deviation, and never less than MIN_SLOPE_SD.

    Args:
        method: The method.
        centre: The slope drawn toward.
        law: The slope of the method's asymptotic cost (law_slope).
        centre_sd: The deviation of the centre, as fitted, or zero for the law itself.

    Returns:
        float: The deviation, in the log per digit.
    """
    share = _SLOPE_PRIOR_SHARES.get(method, _DEFAULT_SLOPE_PRIOR_SHARE)

    return max(math.hypot(share * max(abs(centre), abs(law)), centre_sd), MIN_SLOPE_SD)


def _default_log_n(digits: int) -> float:
    """Give the log of the number in the middle of a size.

    Returns:
        float: The log.
    """
    return (digits - 0.5) * math.log(10)


@dataclass(frozen=True, kw_only=True)
class _Window:
    """The runs of a step within some distance of a size, as a fit there takes them, in a fixed order.

    Each row stands for some runs (_CostColumns.grouped), and its weight is theirs together.
    """

    # Each row's distance in digits from the size, by its log, then the log of its cost, its weight, the sum of its
    # runs' weights squared, the weighted sum of squares of its runs' logs of cost that it doesn't carry itself, and its
    # threads.
    x: FloatArray
    y: FloatArray
    weights: FloatArray
    squares: FloatArray
    residual: FloatArray
    threads: FloatArray

    # Each row's CPU time over its wall time times its threads (CostRun.cpu_use), or NaN where it doesn't show it.
    cpu_use: FloatArray

    # The serial share each row's runs on several threads imply by their CPU time with no work beside their threads
    # (cpu_serial_share), or NaN where none does, the weight of those runs, the sum of their weights squared, and the
    # weighted sum of squares of their shares about the row's.
    shares: FloatArray
    share_weights: FloatArray
    share_squares: FloatArray
    share_residual: FloatArray

    # The parameter sets, ordered, and each row's, as an index into them.
    sets: tuple[str | None, ...]
    set_index: npt.NDArray[np.int64]

    # The sizes with runs, each with a set it used, in order of size, then set.
    observed: tuple[SetRange, ...]

    # The runs the rows stand for.
    runs: int

    @property
    def intercepts(self) -> int:
        """The intercept terms of the fit: one, or with several sets, a common one and an offset for each set."""
        return 1 if len(self.sets) == 1 else 1 + len(self.sets)

    def design(self) -> FloatArray:
        """Give the terms of the fit for each run: its intercepts, then its distance from the size.

        Returns:
            FloatArray: The terms, a row for each run.
        """
        offsets = (
            np.empty((len(self.x), 0), dtype=np.float64)
            if len(self.sets) == 1
            else np.where(np.equal(self.set_index[:, None], np.arange(len(self.sets))), 1.0, 0.0)
        )

        return np.column_stack([np.ones_like(self.x), offsets, self.x])

    def point(self, parameter_set: str | None, x: float = 0.0) -> FloatArray:
        """Give the terms of the fit for a run in a set at some distance from the size.

        Returns:
            FloatArray: The terms.
        """
        offsets = [] if len(self.sets) == 1 else [float(parameter_set == s) for s in self.sets]

        return np.array([1.0, *offsets, x], dtype=np.float64)


class _MomentRow(NamedTuple):
    """A row standing for runs' logs of the number and of the cost (_moment_rows)."""

    log_n: float
    log_cost: float

    # The runs the row stands for, and the sum of squares of their logs of cost about its line in the log of the number
    # that it doesn't carry itself.
    runs: float
    residual: float


def _moment_rows(log_n: Sequence[float], log_cost: Sequence[float]) -> list[_MomentRow]:
    """Give rows standing for some runs, with their first and second moments of the logs of the number and the cost.

    One run is a row of its own. Several are two rows of half their count each, either side of their mean log of the
    number, so that a fit linear in the two takes the rows exactly as it would the runs, the part of the second moment
    of the cost that the rows' line doesn't carry kept apart as their residual. Runs of one log of the number are one
    row of their count.

    Returns:
        list[_MomentRow]: The rows.
    """
    if len(log_n) == 1:
        return [_MomentRow(log_n[0], log_cost[0], 1.0, 0.0)]

    n = float(len(log_n))
    x_mean, y_mean = math.fsum(log_n) / n, math.fsum(log_cost) / n
    x = np.array(log_n, dtype=np.float64) - x_mean
    y = np.array(log_cost, dtype=np.float64) - y_mean
    sxx, sxy, syy = float(x @ x), float(x @ y), float(y @ y)

    if sxx <= 0:
        return [_MomentRow(x_mean, y_mean, n, syy)]

    dx = math.sqrt(sxx / n)
    dy = sxy / (n * dx)
    residual = max(syy - sxy * sxy / sxx, 0.0) / 2

    return [_MomentRow(x_mean + sign * dx, y_mean + sign * dy, n / 2, residual) for sign in (1, -1)]


def _run_share(run: CostRun) -> float:
    """Give the serial share a run's CPU time implies with no work beside its threads (cpu_serial_share).

    Returns:
        float: The share, or NaN for a run on one thread or whose CPU time doesn't show it.
    """
    return math.nan if run.threads <= 1 or run.cpu_use is None else cpu_serial_share(run.cpu_use, run.threads)


@dataclass(frozen=True, kw_only=True, eq=False)
class _CostColumns:
    """A step's runs, as rows in order of size that a window slices (CostFit._window), each standing for some runs."""

    digits: npt.NDArray[np.int64]
    log_n: FloatArray
    log_cost: FloatArray
    threads: FloatArray

    # The runs each row stands for, and the sum of squares of their logs of cost that it doesn't carry (_moment_rows).
    count: FloatArray
    residual: FloatArray

    # Each row's CPU use (CostRun.cpu_use), or NaN where it doesn't show it, which only rows of a single run carry.
    cpu_use: FloatArray

    # The serial share the row's runs on several threads imply by their CPU time with no work beside their threads
    # (_run_share), their mean, or NaN where none does, those runs' share of the row's count, and the sum of squares of
    # their shares about the mean, the row's share of it.
    share: FloatArray
    share_count: FloatArray
    share_residual: FloatArray

    # The runs' parameter sets, ordered (_set_key), and each row's, as an index into them.
    sets: tuple[str | None, ...]
    set_index: npt.NDArray[np.int64]

    @classmethod
    def of(cls, runs: Sequence[CostRun]) -> _CostColumns:
        """Gather runs, already in order, a row for each.

        Returns:
            _CostColumns: The columns.
        """
        return cls._of_groups([[run] for run in runs])

    @classmethod
    def grouped(cls, runs: Sequence[CostRun]) -> _CostColumns:
        """Gather runs, already in order, into rows standing for the runs of each size, parameter set and threads.

        A fit takes a row as the runs it stands for, as _moment_rows gives them, the runs' serial shares summed in the
        same way, so that a fit linear in the log of the number takes the rows exactly as it would the runs. A run of a
        method whose shares depend on its window (SERVER_METHODS, server_share) is a row of its own.

        Returns:
            _CostColumns: The columns.
        """
        if not runs or runs[0].step.method in SERVER_METHODS:
            return cls.of(runs)

        groups: dict[tuple[int, str | None, int], list[CostRun]] = {}

        for run in runs:
            groups.setdefault((run.digits, run.parameter_set, run.threads), []).append(run)

        # The runs are in order of size, and so are their groups.
        return cls._of_groups(list(groups.values()))

    @classmethod
    def _of_groups(cls, groups: Sequence[Sequence[CostRun]]) -> _CostColumns:
        """Gather groups of runs of one size, parameter set and threads, in order of size, each as rows of its own.

        Returns:
            _CostColumns: The columns.
        """
        sets = tuple(sorted({run.parameter_set for group in groups for run in group}, key=_set_key))
        index = {s: i for i, s in enumerate(sets)}
        columns: list[tuple[int, float, float, float, float, float, float, float, float, float, int]] = []

        for group in groups:
            first = group[0]
            rows = _moment_rows([run.log_n for run in group], [math.log(run.cost) for run in group])
            shares = [share for run in group if math.isfinite(share := _run_share(run))]
            share = math.fsum(shares) / len(shares) if shares else math.nan
            spread = math.fsum((x - share) ** 2 for x in shares)
            use = math.nan if len(group) > 1 or first.cpu_use is None else first.cpu_use

            columns.extend(
                (
                    first.digits,
                    row.log_n,
                    row.log_cost,
                    first.threads,
                    row.runs,
                    row.residual,
                    use,
                    share,
                    len(shares) * row.runs / len(group),
                    spread * row.runs / len(group),
                    index[first.parameter_set],
                )
                for row in rows
            )

        def column(i: int) -> FloatArray:
            return np.array([row[i] for row in columns], dtype=np.float64)

        return cls(
            digits=np.array([row[0] for row in columns], dtype=np.int64),
            log_n=column(1),
            log_cost=column(2),
            threads=column(3),
            count=column(4),
            residual=column(5),
            cpu_use=column(6),
            share=column(7),
            share_count=column(8),
            share_residual=column(9),
            sets=sets,
            set_index=np.array([row[10] for row in columns], dtype=np.int64),
        )


@dataclass(frozen=True, kw_only=True)
class _Solution:
    """A fit in a window: its coefficients, their covariance, the residual variance and the degrees of freedom."""

    # The intercepts, the slope, and for a method whose runs may have several threads, the serial share.
    coefficients: FloatArray
    covariance: FloatArray
    variance: float
    dof: float
    scaling: ThreadScaling | None


# The serial share's prior precision, in its own units, whatever the runs' noise.
_SERIAL_PRIOR_PRECISION = 1 / SERIAL_PRIOR_SD**2


class _WindowFit:
    """The fit of a step's cost in a window: the log of its cost, linear in the distance from the size.

    The slope has a Gaussian prior (slope_sd), each parameter set's offset from the common intercept one about zero
    (SET_OFFSET_SD), and the residual variance a prior of NOISE_PRIOR_RUNS runs of the method's noise, the two
    re-estimated from each other in turn. A method whose runs may have several threads adds ln(1 + s (t - 1)) for a run
    on t threads, with its serial share s between 0 and 1 and a Gaussian prior about DEFAULT_SERIAL_FRACTION of
    deviation SERIAL_PRIOR_SD. Each run on several threads whose CPU time shows the share (CostRun.cpu_use) observes
    it too (_shares), weighted as the run is, their deviation fitted from their spread with a prior of NOISE_PRIOR_RUNS
    runs of CPU_SERIAL_SD. The share is fitted only where the window's runs had different threads or some observes it,
    and otherwise left at the default, which then cancels out of an estimate on the threads they had. The covariance
    allows for the runs' weights not being precisions.
    """

    def __init__(self, window: _Window, method: str, prior: tuple[float, float]) -> None:
        """Set up the fit of a window's runs of a method, its slope's prior a mean and a standard deviation."""
        centre, deviation = prior
        self._window: _Window = window
        self._design: FloatArray = window.design()
        self._mean: FloatArray = np.zeros(window.intercepts + 1, dtype=np.float64)
        self._precision: FloatArray = np.zeros(window.intercepts + 1, dtype=np.float64)
        self._precision[1 : window.intercepts] = 1 / SET_OFFSET_SD**2
        self._mean[window.intercepts] = centre
        self._precision[window.intercepts] = 1 / deviation**2
        self._noise: float = noise_sd(method)
        self._scaled: bool = method in SCALED_METHODS
        self._varies: bool = self._scaled and len(set(cast("list[float]", window.threads.tolist()))) > 1
        shares = _shares(window, method) if self._scaled else np.full_like(window.weights, math.nan)
        observed = np.isfinite(shares)
        self._shares: FloatArray = np.where(observed, shares, 0.0)
        self._share_weights: FloatArray = np.where(observed, window.share_weights, 0.0)
        self._share_squares: FloatArray = np.where(observed, window.share_squares, 0.0)
        self._share_residual: float = float(window.share_residual @ observed)
        self._residual: float = float(window.residual.sum())
        self._share_variance: float = CPU_SERIAL_SD**2
        self._fitted: bool = self._varies or bool(observed.any())

    def solution(self) -> _Solution:
        """Fit the window.

        Returns:
            _Solution: The fit.
        """
        variance = self._noise**2

        for _ in range(_NOISE_ITERATIONS):
            serial = self._serial(variance)
            residuals = self._residuals(serial, variance)[1]
            variance = (
                NOISE_PRIOR_RUNS * self._noise**2 + float(self._window.weights @ residuals**2) + self._residual
            ) / self._dof(serial, variance)

            if self._share_weights.any():
                self._share_variance = (
                    NOISE_PRIOR_RUNS * CPU_SERIAL_SD**2
                    + float(self._share_weights @ (self._shares - serial) ** 2)
                    + self._share_residual
                ) / (NOISE_PRIOR_RUNS + float(self._share_weights.sum()))

        serial = self._serial(variance)
        coefficients = self._residuals(serial, variance)[0]
        terms, precision = self._terms(serial)
        window = self._window
        inverse = np.linalg.inv(terms.T @ (window.weights[:, None] * terms) / variance + np.diag(precision))
        middle = terms.T @ (window.squares[:, None] * terms) / variance + np.diag(self._precisions(squared=True))

        return _Solution(
            coefficients=np.append(coefficients, serial) if self._scaled else coefficients,
            covariance=inverse @ middle @ inverse,
            variance=variance,
            dof=self._dof(serial, variance),
            scaling=(
                ThreadScaling(serial, measured=self._fitted, observation_sd=math.sqrt(self._share_variance))
                if self._scaled
                else None
            ),
        )

    def _offsets(self, serial: float) -> FloatArray:
        """Give each row's log of its cost over a single-threaded run's, for a serial share.

        Returns:
            FloatArray: The offsets.
        """
        threads = self._window.threads

        return np.log1p(serial * (threads - 1)) if self._scaled else np.zeros_like(threads)

    def _residuals(self, serial: float, variance: float) -> tuple[FloatArray, FloatArray]:
        """Solve for the coefficients at a serial share and residual variance.

        Returns:
            tuple[FloatArray, FloatArray]: The coefficients, and each row's residual.
        """
        weights, y = self._window.weights, self._window.y - self._offsets(serial)
        gram = self._design.T @ (weights[:, None] * self._design) / variance + np.diag(self._precision)
        right = self._design.T @ (weights * y) / variance + self._precision * self._mean
        coefficients = np.linalg.solve(gram, right)

        return coefficients, y - self._design @ coefficients

    def _objective(self, serial: float, variance: float) -> float:
        """Give the penalized weighted sum of squares at a serial share, the coefficients fitted to it.

        The sums of squares the rows don't carry (_moment_rows) are left out, as they don't change with the share.

        Returns:
            float: The sum.
        """
        coefficients, residuals = self._residuals(serial, variance)
        penalty = variance * float(self._precision @ (coefficients - self._mean) ** 2)

        return (
            float(self._window.weights @ residuals**2)
            + penalty
            + variance * _SERIAL_PRIOR_PRECISION * (serial - DEFAULT_SERIAL_FRACTION) ** 2
            + variance * float(self._share_weights @ (serial - self._shares) ** 2) / self._share_variance
        )

    def _serial(self, variance: float) -> float:
        """Fit the serial share, or give the default where the runs had the same threads and none observes it.

        Returns:
            float: The share.
        """
        if not self._fitted:
            return DEFAULT_SERIAL_FRACTION

        result = optimize.minimize_scalar(
            self._objective, bounds=(0.0, 1.0), args=(variance,), method="bounded", options={"xatol": 1e-6}
        )

        return float(cast("float", result.x))

    def _terms(self, serial: float) -> tuple[FloatArray, FloatArray]:
        """Give the terms of each row and the prior's precision, with the serial share's, linearized at a share.

        Returns:
            tuple[FloatArray, FloatArray]: The terms, a row for each of the window's, and the precision of each.
        """
        if not self._scaled:
            return self._design, self._precision

        extra = self._window.threads - 1
        column = extra / (1 + serial * extra)

        return np.column_stack([self._design, column]), self._precisions()

    def _precisions(self, *, squared: bool = False) -> FloatArray:
        """Give the precision of each term's prior, with for a scaled method the serial share's and its observations'.

        Args:
            squared: Whether to weigh the observations by their weights squared, as the covariance's middle term does
                the runs, rather than by their weights.

        Returns:
            FloatArray: The precisions.
        """
        if not self._scaled:
            return self._precision

        weights = self._share_squares if squared else self._share_weights

        return np.append(self._precision, _SERIAL_PRIOR_PRECISION + float(weights.sum()) / self._share_variance)

    def _dof(self, serial: float, variance: float) -> float:
        """Give the effective degrees of freedom: the prior's runs and the runs' weights, less the effective parameters.

        Returns:
            float: The degrees of freedom, at least one.
        """
        terms, precision = self._terms(serial)
        data = terms.T @ (self._window.weights[:, None] * terms) / variance
        parameters = float(cast("float", np.trace(np.linalg.solve(data + np.diag(precision), data))))

        return max(NOISE_PRIOR_RUNS + float(self._window.weights.sum()) - parameters, 1.0)


def server_share(cpu_use: Iterable[tuple[float, float]]) -> float:
    """Give the share of a CPU a method's work beside its threads takes, from its runs on one thread (SERVER_METHODS).

    It is their CPU use beyond one, weighted, drawn toward DEFAULT_SERVER_SHARE as NOISE_PRIOR_RUNS runs of it.

    Args:
        cpu_use: The runs on one thread whose CPU use is known, each as its weight and its CPU use.

    Returns:
        float: The share, at least zero.
    """
    total, weights = NOISE_PRIOR_RUNS * DEFAULT_SERVER_SHARE, float(NOISE_PRIOR_RUNS)

    for weight, use in cpu_use:
        total += weight * (use - 1)
        weights += weight

    return max(total / weights, 0.0)


def _shares(window: _Window, method: str) -> FloatArray:
    """Give the serial share each row of a window implies by its runs' CPU time on several threads (cpu_serial_share).

    For a method that works beside its threads, that work is taken off as its runs on one thread in the window show it
    (server_share), each run a row of its own (_CostColumns.grouped). Any other method's are the rows' own.

    Returns:
        FloatArray: The shares, NaN for a row none of whose runs shows it, being on one thread or of an unknown CPU
            time.
    """
    if method not in SERVER_METHODS:
        return window.shares

    use = cast("list[float]", window.cpu_use.tolist())
    threads = cast("list[float]", window.threads.tolist())
    weights = cast("list[float]", window.weights.tolist())
    server = server_share((w, u) for w, u, t in zip(weights, use, threads, strict=True) if t == 1 and math.isfinite(u))

    return np.array(
        [
            cpu_serial_share(u, int(t), server) if t > 1 and math.isfinite(u) else math.nan
            for u, t in zip(use, threads, strict=True)
        ],
        dtype=np.float64,
    )


def _fit_window(window: _Window, method: str, prior: tuple[float, float]) -> _Solution:
    """Fit a step's cost in a window (_WindowFit).

    Returns:
        _Solution: The fit.
    """
    return _WindowFit(window, method, prior).solution()


class RunGroup(NamedTuple):
    """Runs of a step of one size, parameter set and threads that its fits take together as a row (CostFit.groups_near).

    A group of several is two rows, each of half its runs (_CostColumns.grouped).
    """

    digits: int
    threads: int

    # The runs, and how many of them observe the serial share by their CPU time on several threads, each perhaps a
    # share of a group's.
    runs: float
    observed: float


@dataclass(frozen=True, kw_only=True, eq=False)
class CostFit:
    """A step's cost, fitted afresh at each size from its runs near it.

    The estimate at a size is from the runs within NEAR_DIGITS of it, nearer ones weighing more (tricube weights in the
    distance over NEAR_DIGITS + 1), as weighted least squares of the log of the cost against the distance in digits
    (_fit_window). The slope is drawn toward that of the same fit over the runs within SLOPE_WINDOW times as far, which
    is itself drawn toward the method's asymptotic cost (law_slope), and taken as that where those runs cover fewer than
    two sizes. So a run changes the estimates within NEAR_DIGITS of it, and those up to SLOPE_WINDOW times as far only
    through their slope's prior, and one size's runs give an estimate there and near it. A size with no runs within
    NEAR_DIGITS has no estimate, though tuning may project one there (project).

    The tools switch parameter sets at fixed sizes, which may step the cost, so each set has an intercept of its own,
    drawn toward a common one. The fits take the runs of each size, parameter set and threads together
    (_CostColumns.grouped), so that their time follows how many of those there are rather than the runs.
    """

    step: Step

    # The runs, in order of size, and otherwise in the order they came in.
    runs: tuple[CostRun, ...]

    # The sizes the runs are at, in order.
    sizes: tuple[int, ...]

    # The sizes of the rows standing for the runs, in order.
    _digits: tuple[int, ...] = field(repr=False)

    # The rows standing for the runs (_CostColumns.grouped), as a window takes them.
    _columns: _CostColumns = field(repr=False)
    _estimates: dict[tuple[int, float, int], CostEstimate | None] = field(
        default_factory=dict[tuple[int, float, int], "CostEstimate | None"], repr=False
    )
    _slopes: dict[tuple[int, float], tuple[float, float, float]] = field(
        default_factory=dict[tuple[int, float], tuple[float, float, float]], repr=False
    )

    @classmethod
    def fit(cls, step: Step, runs: Iterable[CostRun], *, grouped: bool = True) -> CostFit | None:
        """Gather a step's runs to estimate its cost from.

        Args:
            step: The step.
            runs: The runs, of any steps, the step's used.
            grouped: Whether its fits take the runs of each size, parameter set and threads together
                (_CostColumns.grouped), rather than each run as a row of its own, which only a test of the grouping
                needs.

        Returns:
            CostFit | None: The fit, or None if the step has no runs.
        """
        ordered = sorted((run for run in runs if run.step == step), key=lambda run: run.digits)

        if not ordered:
            return None

        columns = _CostColumns.grouped(ordered) if grouped else _CostColumns.of(ordered)

        return cls(
            step=step,
            runs=tuple(ordered),
            sizes=tuple(sorted({run.digits for run in ordered})),
            _digits=tuple(cast("list[int]", columns.digits.tolist())),
            _columns=columns,
        )

    def groups_near(self, digits: int) -> list[RunGroup]:
        """Give the rows standing for the runs within NEAR_DIGITS of a size (_CostColumns.grouped), in order of size.

        Returns:
            list[RunGroup]: The rows, none if no runs are near it.
        """
        first = bisect.bisect_left(self._digits, digits - NEAR_DIGITS)
        last = bisect.bisect_right(self._digits, digits + NEAR_DIGITS)
        columns = self._columns

        return [
            RunGroup(size, round(threads), count, observed)
            for size, threads, count, observed in zip(
                self._digits[first:last],
                _floats(columns.threads[first:last]),
                _floats(columns.count[first:last]),
                _floats(columns.share_count[first:last]),
                strict=True,
            )
        ]

    def threads_near(self, digits: int) -> frozenset[int]:
        """Give the threads the runs within NEAR_DIGITS of a size had.

        Returns:
            frozenset[int]: The threads, none if no runs are near it.
        """
        first = bisect.bisect_left(self._digits, digits - NEAR_DIGITS)
        last = bisect.bisect_right(self._digits, digits + NEAR_DIGITS)

        return frozenset(round(x) for x in _floats(np.unique(self._columns.threads[first:last])))

    def reaches(self, digits: int) -> bool:
        """Whether a size has runs within NEAR_DIGITS of it, and so an estimate.

        Returns:
            bool: True if it has.
        """
        return bisect.bisect_right(self._digits, digits + NEAR_DIGITS) > bisect.bisect_left(
            self._digits, digits - NEAR_DIGITS
        )

    def sets_at(self, digits: int) -> tuple[str | None, ...]:
        """Give the parameter sets that may apply at a size, from those of its runs near it (sets_at).

        Returns:
            tuple[str | None, ...]: The sets, none if no runs are near it.
        """
        window = self._window(digits, _default_log_n(digits), NEAR_DIGITS)

        return () if window is None else sets_at(window.observed, digits)

    def estimate(self, digits: int, log_n: float | None = None, threads: int = 1) -> CostEstimate | None:
        """Estimate the step's cost at a size, covering every parameter set that may apply there.

        Args:
            digits: The size, in digits, which decides the runs near it and the parameter set.
            log_n: The log of the number, or by default that of the middle of the size.
            threads: The threads of the run estimated, which only a method whose runs may have several scales with.

        Returns:
            CostEstimate | None: The estimate, or None if no runs are near the size.
        """
        log_n = _default_log_n(digits) if log_n is None else log_n
        key = (digits, log_n, threads)

        if key not in self._estimates:
            window = self._window(digits, log_n, NEAR_DIGITS)
            self._estimates[key] = (
                None
                if window is None
                else self._estimate_with(window, digits, threads, self.slope_prior(digits, log_n))
            )

        return self._estimates[key]

    def project(self, digits: int, threads: int = 1) -> CostEstimate:
        """Estimate the step's cost at a size, projected there from the nearest size with runs near it if it has none.

        The projection follows the slope its fit there is drawn toward (slope_prior), its interval widening with the
        distance by that slope's own deviation as fitted, or the prior's where it is the asymptotic cost's, and is
        marked as extrapolated. The model never uses one: it is for tuning,
        to decide where its next runs go.

        Returns:
            CostEstimate: The estimate.
        """
        if (estimate := self.estimate(digits, threads=threads)) is not None:
            return estimate

        edge = _nearest_edge(self.sizes, digits)

        if (
            edge is None or (base := self.estimate(edge, threads=threads)) is None
        ):  # pragma: no cover (a fit has runs, and an edge has runs near it)
            return CostEstimate(0.0, math.inf, 1.0, extrapolated=True)

        slope, _, deviation = self._slope(edge)
        distance = digits - edge
        t = t_quantile(base.dof)
        spread = t * deviation * abs(distance)
        shift = slope * distance
        run_interval = (
            None
            if base.run_interval is None
            else (base.run_interval[0] + shift - spread, base.run_interval[1] + shift + spread)
        )

        return CostEstimate(
            base.log_cost + shift,
            math.hypot(base.half_width, spread),
            base.dof,
            extrapolated=True,
            run_interval=run_interval,
            scaling=base.scaling,
            noise=base.noise,
        )

    def slope_prior(self, digits: int, log_n: float | None = None) -> tuple[float, float]:
        """Give the prior of a size's slope: the slope it is drawn toward, and its deviation (slope_sd).

        The slope is that of the runs within SLOPE_WINDOW times NEAR_DIGITS of the size, fitted as an estimate is, drawn
        toward the method's asymptotic cost (law_slope), which it is taken as where those runs cover fewer than two
        sizes.

        Returns:
            tuple[float, float]: The slope and its deviation, in the log per digit.
        """
        centre, deviation, _ = self._slope(digits, log_n)

        return centre, deviation

    def _slope(self, digits: int, log_n: float | None = None) -> tuple[float, float, float]:
        """Give the prior of a size's slope (slope_prior), with the deviation of its centre as fitted.

        Returns:
            tuple[float, float, float]: The slope, the prior's deviation, and the centre's own, which is the prior's
                where the centre is the asymptotic cost's.
        """
        log_n = _default_log_n(digits) if log_n is None else log_n
        key = (digits, log_n)

        if (slope := self._slopes.get(key)) is not None:
            return slope

        law = law_slope(self.step.method, log_n)
        window = self._window(digits, log_n, SLOPE_WINDOW * NEAR_DIGITS)

        method = self.step.method

        if window is None or len({x.digits for x in window.observed}) < 2:  # ruff: ignore[magic-value-comparison] (A slope needs two sizes)
            deviation = slope_sd(method, law, law)
            slope = (law, deviation, deviation)
        else:
            solution = _fit_window(window, method, (law, slope_sd(method, law, law)))
            index = window.intercepts
            centre = float(cast("float", solution.coefficients[index]))
            centre_sd = math.sqrt(max(float(cast("float", solution.covariance[index, index])), 0.0))
            slope = (centre, slope_sd(method, centre, law, centre_sd), centre_sd)

        self._slopes[key] = slope

        return slope

    def _window(self, digits: int, log_n: float, distance: int) -> _Window | None:
        """Gather the runs within some distance of a size, weighted by the tricube of their distance over it plus one.

        Returns:
            _Window | None: The runs, or None if there are none.
        """
        first = bisect.bisect_left(self._digits, digits - distance)
        last = bisect.bisect_right(self._digits, digits + distance)

        if first == last:
            return None

        columns = self._columns
        sizes = columns.digits[first:last]
        all_sets = columns.set_index[first:last]

        # The columns' sets are ordered as _set_key orders them, so the window's are in the same order.
        present, set_index = np.unique(all_sets, return_inverse=True)
        sets = tuple(columns.sets[i] for i in _indices(present))
        keys = cast("list[int]", np.unique(sizes * len(sets) + set_index).tolist())
        observed = tuple(SetRange(sets[key % len(sets)], key // len(sets)) for key in keys)
        kernel = _tricube(np.abs(sizes - digits) / (distance + 1))
        count, share_count = columns.count[first:last], columns.share_count[first:last]

        return _Window(
            x=(columns.log_n[first:last] - log_n) / math.log(10),
            y=columns.log_cost[first:last],
            weights=kernel * count,
            squares=kernel * kernel * count,
            residual=kernel * columns.residual[first:last],
            threads=columns.threads[first:last],
            cpu_use=columns.cpu_use[first:last],
            shares=columns.share[first:last],
            share_weights=kernel * share_count,
            share_squares=kernel * kernel * share_count,
            share_residual=kernel * columns.share_residual[first:last],
            sets=sets,
            set_index=set_index.astype(np.int64),
            observed=observed,
            runs=round(float(count.sum())),
        )

    def _estimate_with(self, window: _Window, digits: int, threads: int, prior: tuple[float, float]) -> CostEstimate:
        """Estimate the step's cost at a size from the runs near it, with a prior for the slope (slope_prior).

        Returns:
            CostEstimate: The estimate.
        """
        solution = _fit_window(window, self.step.method, prior)
        t = t_quantile(solution.dof)
        estimates: list[CostEstimate] = []

        for parameter_set in sets_at(window.observed, digits):
            point = window.point(parameter_set)
            log_median = float(point @ solution.coefficients[: len(point)])

            if solution.scaling is not None:
                log_median += log_overhead(solution.scaling.serial, threads)
                point = np.append(point, log_overhead_slope(solution.scaling.serial, threads))

            # The fit is of the log, whose mean is the log of the median cost. Runs' costs are taken to be lognormal,
            # so the mean cost is higher by half their variance in the log.
            mean_variance = max(float(point @ solution.covariance @ point), 0.0)
            run_error = t * math.sqrt(solution.variance + mean_variance)
            estimates.append(
                CostEstimate(
                    log_median + solution.variance / 2,
                    t * math.sqrt(mean_variance),
                    solution.dof,
                    not window.observed[0].digits <= digits <= window.observed[-1].digits,
                    (log_median - run_error, log_median + run_error),
                    window.runs,
                    solution.scaling,
                    math.sqrt(solution.variance),
                )
            )

        result = estimates[0]

        for estimate in estimates[1:]:
            result = result.combined(estimate)

        return result


#
# ECM
#

# How far from a B1, in the log of B1, the runs of ECM its curves' cost is estimated from lie: about four levels of
# the schedule each side. A run changes the estimates only this near its B1, as it does only NEAR_DIGITS from its size.
ECM_B1_WINDOW = 1.0

# The prior of the power of B1 a curve's cost grows as, near B1 as its first stage's work is, and measured between 0.86
# and 1.12 above a B1 of 30,000, with how far it may stray from it.
ECM_B1_EXPONENT = 1.0
ECM_B1_EXPONENT_SD = 0.15

# How much runs of ECM vary in cost, which a run's length decides: a share of its cost, ECM_NOISE_SHARE, and a time,
# ECM_NOISE_SECONDS, of starting the process and timing it, most of a short run's variation. So a run's variance in the
# log is ECM_NOISE_SHARE^2 + (ECM_NOISE_SECONDS / cost)^2 as a fit's prior (NOISE_PRIOR_RUNS), scaled by the runs.
# Both are from repeated recorded runs, which vary by 4-6% (about 1.6 ms) under 0.05 seconds and up to 4% beyond a
# second, leaving out runs slowed by the tuner's own work in the same process, which it no longer does there.
ECM_NOISE_SHARE = 0.03
ECM_NOISE_SECONDS = 0.002

# The prior of a run's fixed cost, YAFU's start-up and what else a run pays once: ECM_DEFAULT_STARTUP seconds, or
# e^ECM_STARTUP_PRIOR_SD times more or less, so that the runs of ECM near the B1 and size decide it. It was measured
# between 0.02 and 0.1 seconds, growing with B1, as a run's stage 2 has a fixed part.
ECM_DEFAULT_STARTUP = 0.05
ECM_STARTUP_PRIOR_SD = 1.0
_STARTUP_PRIOR = (math.log(ECM_DEFAULT_STARTUP), ECM_STARTUP_PRIOR_SD)

# How far in the log a curve's cost may stray from what a window's runs first suggest, a prior so weak that only a
# window whose runs are almost all fixed cost needs it, to keep the curves' cost finite there.
_ECM_CURVE_PRIOR_SD = 5.0

# The most Gauss-Newton steps a fit of ECM's cost takes, and the decrease in its objective, as a share of it plus one,
# below which a step is taken as converged. A step that doesn't improve the fit is halved up to _ECM_MAX_HALVINGS times.
_ECM_MAX_STEPS = 50
_ECM_TOLERANCE = 1e-8
_ECM_MAX_HALVINGS = 30

# The parameters of ECM's cost in a window, in order: the log of a run's fixed cost, the log of a curve's at the B1
# and size, and how a curve's grows with the log of B1 and with the size in digits.
_ECM_STARTUP, _ECM_CURVE, _ECM_EXPONENT, _ECM_SLOPE = range(4)

# The largest power of e a fit of ECM's cost takes, beyond which its parameters have gone far astray.
_MAX_EXPONENT = 700.0


def _engines_key(engines: Engines) -> tuple[str, str]:
    """Order pairs of engines, so that a choice between them doesn't depend on the order runs come in.

    Returns:
        tuple[str, str]: The sort key.
    """
    return engines[0] or "", engines[1] or ""


def _nearest_edge(sizes: Sequence[int], digits: int) -> int | None:
    """Give the size nearest digits that is just within NEAR_DIGITS of a run's size, the smaller on a tie.

    Args:
        sizes: The sizes of the runs, in order.
        digits: The size, beyond NEAR_DIGITS of every run.

    Returns:
        int | None: The size, or None if there are no runs.
    """
    index = bisect.bisect_left(sizes, digits)
    edges = [
        *([sizes[index - 1] + NEAR_DIGITS] if index > 0 else []),
        *([sizes[index] - NEAR_DIGITS] if index < len(sizes) else []),
    ]

    return min(edges, key=lambda x: (abs(x - digits), x), default=None)


def _ecm_variance(cost: FloatArray) -> FloatArray:
    """Give the variance in the log of runs of ECM of some costs, before the fit's scale (ECM_NOISE_SHARE).

    Returns:
        FloatArray: The variances.
    """
    return ECM_NOISE_SHARE**2 + (ECM_NOISE_SECONDS / cost) ** 2


def _indices(index: npt.NDArray[np.int64]) -> list[int]:
    """Give the indices of an array of them as a list.

    Returns:
        list[int]: The indices.
    """
    return cast("list[int]", index.tolist())


def _log(values: FloatArray) -> FloatArray:
    """Give the natural log of each of an array's values.

    Returns:
        FloatArray: The logs.
    """
    return cast("FloatArray", np.log(values))


def _floats(values: FloatArray) -> list[float]:
    """Give the values of an array as a list.

    Returns:
        list[float]: The values.
    """
    return cast("list[float]", values.tolist())


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Give the median of values each counted by a weight, as np.median gives it of each repeated its weight's times.

    A fractional weight, as a group's half of its runs, counts as that share of a value.

    Returns:
        float: The median.
    """
    ordered = sorted(zip(_floats(values), _floats(weights), strict=True))
    cumulative = list(itertools.accumulate(weight for _, weight in ordered))
    half = cumulative[-1] / 2
    low = bisect.bisect_left(cumulative, half)
    high = min(bisect.bisect_right(cumulative, half), len(ordered) - 1)

    return (ordered[low][0] + ordered[high][0]) / 2


def _tricube(u: FloatArray) -> FloatArray:
    """Give the tricube weight of distances as shares of a window's reach, zero at or beyond it.

    Returns:
        FloatArray: The weights.
    """
    return np.where(u < 1, (1 - np.minimum(u, 1) ** 3) ** 3, 0.0)


@dataclass(frozen=True)
class EcmEstimate:
    """The estimated cost of a run of ECM, and of its fixed part, YAFU's start-up and what else a run pays once."""

    total: CostEstimate

    # The fixed part's cost, in seconds of a CPU.
    startup: float

    # The engines whose runs the estimate is from.
    engines: Engines


class _EcmRow(NamedTuple):
    """A run of ECM, or a group's share of runs (_EcmRuns.grouped), as a fit takes it."""

    digits: int
    b1: int
    curves: int
    log_n: float
    log_cost: float

    # The runs the row stands for, and the sum of squares of their logs of cost about its line in the log of the number
    # that it doesn't carry itself.
    runs: float = 1.0
    residual: float = 0.0


@dataclass(frozen=True, kw_only=True, eq=False)
class _EcmRuns:
    """A pair of engines' runs of ECM, or rows standing for them (_EcmRow), in order of size."""

    digits: tuple[int, ...]
    sizes: npt.NDArray[np.int64]
    log_n: FloatArray
    log_b1: FloatArray
    curves: FloatArray
    log_cost: FloatArray
    count: FloatArray
    residual: FloatArray

    @classmethod
    def of(cls, runs: Sequence[CostRun]) -> _EcmRuns:
        """Gather runs, already in order, a row for each.

        Returns:
            _EcmRuns: The runs.
        """
        return cls._of_rows(
            [_EcmRow(run.digits, run.step.b1 or 1, run.units, run.log_n, math.log(run.cost)) for run in runs]
        )

    @classmethod
    def grouped(cls, runs: Sequence[CostRun]) -> _EcmRuns:
        """Gather runs, already in order, into rows standing for the runs of each size, B1 and count of curves.

        A fit takes a row as the runs it stands for, as _moment_rows gives them, so that a fit linear in the logs of the
        number and of the cost takes them exactly as it would the runs, and a fit of ECM's cost, all but linear across a
        single size, very nearly.

        Returns:
            _EcmRuns: The rows.
        """
        groups: dict[tuple[int, int, int], list[CostRun]] = {}

        for run in runs:
            groups.setdefault((run.digits, run.step.b1 or 1, run.units), []).append(run)

        # The runs are in order of size, and so are their groups.
        return cls._of_rows(
            [
                _EcmRow(digits, b1, curves, *row)
                for (digits, b1, curves), group in groups.items()
                for row in _moment_rows([run.log_n for run in group], [math.log(run.cost) for run in group])
            ]
        )

    @classmethod
    def _of_rows(cls, rows: Sequence[_EcmRow]) -> _EcmRuns:
        """Gather rows, already in order.

        Returns:
            _EcmRuns: The rows.
        """
        return cls(
            digits=tuple(row.digits for row in rows),
            sizes=np.array([row.digits for row in rows], dtype=np.int64),
            log_n=np.array([row.log_n for row in rows], dtype=np.float64),
            log_b1=np.array([math.log(row.b1) for row in rows], dtype=np.float64),
            curves=np.array([row.curves for row in rows], dtype=np.float64),
            log_cost=np.array([row.log_cost for row in rows], dtype=np.float64),
            count=np.array([row.runs for row in rows], dtype=np.float64),
            residual=np.array([row.residual for row in rows], dtype=np.float64),
        )

    def near(self, log_b1: float, digits: int, distance: int) -> tuple[npt.NDArray[np.int64], FloatArray]:
        """Find the runs within some distance in digits of a size and within ECM_B1_WINDOW of a B1.

        Returns:
            tuple[NDArray[int64], FloatArray]: The runs' indices, in order, and their weights: the tricube of their
                distance in digits over the distance plus one, times that of their distance in the log of B1 over
                ECM_B1_WINDOW.
        """
        first = bisect.bisect_left(self.digits, digits - distance)
        last = bisect.bisect_right(self.digits, digits + distance)
        b1_u = np.abs(self.log_b1[first:last] - log_b1) / ECM_B1_WINDOW
        index = np.flatnonzero(b1_u < 1) + first
        size_u = np.abs(self.sizes[index] - digits).astype(np.float64) / (distance + 1)

        return index, _tricube(size_u) * _tricube(b1_u[index - first])


@dataclass(frozen=True, kw_only=True)
class _EcmSolution:
    """A fit of ECM's cost in a window: its parameters, their covariance, the noise's scale and degrees of freedom."""

    parameters: FloatArray
    covariance: FloatArray
    scale: float
    dof: float
    extrapolated: bool
    runs: int

    # The prior of the slope in digits the fit was drawn toward (EcmFit._slope).
    slope: tuple[float, float, float]


class _EcmWindowFit:
    """The fit of ECM's cost in a window: the log of a run's fixed cost plus the curves' times a curve's.

    A curve's cost is exp(a + alpha ln(B1 / B1_0) + beta (d - d_0)) about the B1 and size estimated at, and the fixed
    cost S, so a run of c curves costs S + c times that. The runs' variance in the log follows their cost
    (_ecm_variance), times a scale fitted from their residuals with a prior of NOISE_PRIOR_RUNS runs at one, and their
    kernel weights multiply their precisions. So a run that is almost all fixed cost says little of a curve's cost, as
    its cost hardly changes with it, and is weighed by how well it tells the fixed cost, which is all it measures. Runs
    of different curves tell S from a, and runs of one count only their sum. S has a Gaussian prior in the log
    (ECM_DEFAULT_STARTUP), alpha one about ECM_B1_EXPONENT, beta one from a wider window (EcmFit._slope), and a only a
    weak one about what the runs first suggest. The parameters are fitted by
    Gauss-Newton, the scale re-estimated from them in turn, and the covariance allows for the weights not being
    precisions. It takes the rows of grouped runs (_EcmRuns.grouped) as the runs they stand for, their spread about
    the rows counted in the scale.
    """

    def __init__(
        self,
        runs: _EcmRuns,
        window: tuple[npt.NDArray[np.int64], FloatArray],
        centre: tuple[float, float],
        *,
        slope: tuple[float, float],
    ) -> None:
        """Set up the fit of a pair's runs in a window about a log of B1 and a log of the number.

        Args:
            runs: The pair's runs.
            window: The runs in the window, and their weights (_EcmRuns.near).
            centre: The log of B1 and of the number estimated at.
            slope: The prior of the slope in digits, a mean and a standard deviation.
        """
        index, weights = window
        log_b1, log_n = centre
        count = runs.count[index]
        self._weights: FloatArray = weights * count
        self._squares: FloatArray = weights * weights * count
        self._residual: FloatArray = weights * runs.residual[index]
        self._runs: int = round(float(count.sum()))
        self._b1: FloatArray = runs.log_b1[index] - log_b1
        self._x: FloatArray = (runs.log_n[index] - log_n) / math.log(10)
        self._curves: FloatArray = runs.curves[index]
        self._y: FloatArray = runs.log_cost[index]
        startup = _STARTUP_PRIOR
        excess = np.maximum(np.exp(self._y) - math.exp(startup[0]), 0.05 * np.exp(self._y))
        guess = _weighted_median(np.log(excess / self._curves) - self._b1 - slope[0] * self._x, count)
        self._mean: FloatArray = np.array([startup[0], guess, ECM_B1_EXPONENT, slope[0]], dtype=np.float64)
        self._precision: FloatArray = (
            1 / np.array([startup[1], _ECM_CURVE_PRIOR_SD, ECM_B1_EXPONENT_SD, slope[1]], dtype=np.float64) ** 2
        )

    def _model(self, parameters: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Give each run's modelled cost, and the derivatives of its log by the parameters.

        Returns:
            tuple[FloatArray, FloatArray]: The costs, and the derivatives, a row for each run.
        """
        values = _floats(parameters)
        startup = math.exp(min(values[_ECM_STARTUP], _MAX_EXPONENT))
        exponent: FloatArray = values[_ECM_CURVE] + values[_ECM_EXPONENT] * self._b1 + values[_ECM_SLOPE] * self._x
        curves: FloatArray = self._curves * np.exp(np.minimum(exponent, _MAX_EXPONENT))
        cost: FloatArray = startup + curves
        share: FloatArray = curves / cost
        jacobian = np.empty((len(cost), 4), dtype=np.float64)
        jacobian[:, _ECM_STARTUP] = startup / cost
        jacobian[:, _ECM_CURVE] = share
        jacobian[:, _ECM_EXPONENT] = share * self._b1
        jacobian[:, _ECM_SLOPE] = share * self._x

        return cost, jacobian

    def _objective(self, parameters: FloatArray, precision: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        """Give the penalized weighted sum of squares at some parameters, with the model there (_model).

        Returns:
            tuple[float, FloatArray, FloatArray]: The sum, each run's modelled cost, and the derivatives of their logs.
        """
        cost, jacobian = self._model(parameters)
        residuals = self._y - _log(cost)
        value = float(precision @ residuals**2) + float(self._precision @ (parameters - self._mean) ** 2)

        return value, cost, jacobian

    def _solve(self, parameters: FloatArray, precision: FloatArray) -> FloatArray:
        """Fit the parameters with the runs' precisions fixed, by Gauss-Newton, halving a step that doesn't improve.

        Returns:
            FloatArray: The parameters.
        """
        parameters = parameters.copy()
        objective, cost, jacobian = self._objective(parameters, precision)

        for _ in range(_ECM_MAX_STEPS):
            gram = jacobian.T @ (precision[:, None] * jacobian) + np.diag(self._precision)
            gradient = jacobian.T @ (precision * (self._y - _log(cost))) - self._precision * (parameters - self._mean)
            step = np.linalg.solve(gram, gradient)

            # The decrease the step would make if the model were linear, below which the fit has converged.
            if not sum(_floats(gradient * step)) > _ECM_TOLERANCE * (1 + objective):
                break

            for _ in range(_ECM_MAX_HALVINGS):
                if (trial := self._objective(parameters + step, precision))[0] < objective:
                    parameters += step
                    objective, cost, jacobian = trial
                    break

                step /= 2
            else:  # pragma: no cover (a step along the gradient that improves nothing has converged in all but name)
                break

        return parameters

    def _dof(self, jacobian: FloatArray, precision: FloatArray) -> float:
        """Give the effective degrees of freedom: the prior's runs and the runs' weights, less the effective parameters.

        Returns:
            float: The degrees of freedom, at least one.
        """
        data = jacobian.T @ (precision[:, None] * jacobian)
        parameters = float(cast("float", np.trace(np.linalg.solve(data + np.diag(self._precision), data))))

        return max(NOISE_PRIOR_RUNS + float(self._weights.sum()) - parameters, 1.0)

    def quick(self) -> tuple[FloatArray, FloatArray]:
        """Fit the window once, the runs' variances from their own costs at a scale of one, as a slope's prior needs.

        Returns:
            tuple[FloatArray, FloatArray]: The parameters, and their covariance from the fit's precision.
        """
        precision = self._weights / _ecm_variance(np.exp(self._y))
        parameters = self._solve(self._mean, precision)
        _, jacobian = self._model(parameters)
        covariance = np.linalg.inv(jacobian.T @ (precision[:, None] * jacobian) + np.diag(self._precision))

        return parameters, covariance

    def solution(
        self, *, extrapolated: bool, slope: tuple[float, float, float], start: FloatArray | None = None
    ) -> _EcmSolution:
        """Fit the window, from some parameters if given, as those of a wider window's fit.

        Returns:
            _EcmSolution: The fit.
        """
        parameters, scale = (self._mean if start is None else start).copy(), 1.0
        cost: FloatArray = np.exp(self._y)

        for _ in range(_NOISE_ITERATIONS):
            variance = _ecm_variance(cost)
            parameters = self._solve(parameters, self._weights / (scale * variance))
            cost, jacobian = self._model(parameters)
            variance = _ecm_variance(cost)
            residuals = self._y - _log(cost)
            dof = self._dof(jacobian, self._weights / (scale * variance))
            within = float(self._residual @ (1 / variance))
            scale = (NOISE_PRIOR_RUNS + float(self._weights @ (residuals**2 / variance)) + within) / dof

        variance = scale * _ecm_variance(cost)
        parameters = self._solve(parameters, self._weights / variance)
        cost, jacobian = self._model(parameters)
        variance = scale * _ecm_variance(cost)
        precision = self._weights / variance
        inverse = np.linalg.inv(jacobian.T @ (precision[:, None] * jacobian) + np.diag(self._precision))
        middle = jacobian.T @ ((self._squares / variance)[:, None] * jacobian) + np.diag(self._precision)

        return _EcmSolution(
            parameters=parameters,
            covariance=inverse @ middle @ inverse,
            scale=scale,
            dof=self._dof(jacobian, precision),
            extrapolated=extrapolated,
            runs=self._runs,
            slope=slope,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class EcmFit:
    """ECM's cost, fitted afresh at each B1 and size from the runs near both: a run's fixed cost and its curves'.

    A run costs a fixed part, S, YAFU's start-up and what else a run pays once, and its curves, each
    exp(a + alpha ln(B1 / B1_0) + beta (d - d_0)) about the B1 and size B1_0 and d_0 estimated at (_EcmWindowFit). The
    curves of each pair of engines, which cost many times more or less than another's, are fitted from that pair's runs
    only, of any number of curves, those within NEAR_DIGITS and within ECM_B1_WINDOW in the log of B1, weighted by the
    tricube of each distance. S is fitted in each window as a and the rest are, from a weak prior
    (ECM_DEFAULT_STARTUP), as it grows with B1, and costs the same at every size; runs of one count of curves tell only
    S plus their curves' cost, and runs of two tell them apart (ECM_LARGE_BATCH_CURVES). alpha is drawn toward
    ECM_B1_EXPONENT, and beta toward the same fit over the runs within SLOPE_WINDOW times NEAR_DIGITS, itself drawn
    toward the asymptotic cost's (law_slope), as CostFit's slope is. So a run changes the estimates within NEAR_DIGITS
    and ECM_B1_WINDOW of it, and those up to SLOPE_WINDOW times as far in size only through their slope's prior. A B1
    and size with no runs of the pair within both has no estimate. The fits take the runs of each size, B1 and count of
    curves together (_EcmRuns.grouped), so that their time follows how many of those there are rather than the runs.
    """

    # Each pair's runs, grouped as its fits take them (_EcmRuns.grouped), which have the same sizes and B1s and so
    # answer what is within reach too.
    groups: Mapping[Engines, _EcmRuns]

    # Each pair's runs, in order of size.
    runs: Mapping[Engines, tuple[CostRun, ...]]

    _solutions: dict[tuple[Engines, int, int, float], _EcmSolution | None] = field(
        default_factory=dict[tuple[Engines, int, int, float], "_EcmSolution | None"], repr=False
    )
    _sizes: dict[tuple[int, Engines | None], tuple[int, ...]] = field(
        default_factory=dict[tuple[int, Engines | None], tuple[int, ...]], repr=False
    )

    @classmethod
    def fit(cls, runs: Iterable[CostRun]) -> EcmFit | None:
        """Gather the runs of ECM's B1s to estimate its cost from.

        Args:
            runs: The runs, of any steps, those of ECM's B1s used.

        Returns:
            EcmFit | None: The fit, or None if ECM has no runs.
        """
        by_pair: dict[Engines, list[CostRun]] = {}

        for run in sorted(runs, key=lambda run: run.digits):
            if run.step.method == "ecm" and run.step.b1 is not None and run.units > 0:
                by_pair.setdefault(run.engines, []).append(run)

        if not by_pair:
            return None

        pairs = sorted(by_pair, key=_engines_key)

        return cls(
            groups={pair: _EcmRuns.grouped(by_pair[pair]) for pair in pairs},
            runs={pair: tuple(by_pair[pair]) for pair in pairs},
        )

    @functools.cached_property
    def pairs(self) -> Mapping[Engines, _EcmRuns]:
        """Each pair's runs, a row for each rather than grouped, gathered when first asked for."""
        return {pair: _EcmRuns.of(runs) for pair, runs in self.runs.items()}

    def sizes(self, b1: int, engines: Engines | None = None) -> tuple[int, ...]:
        """Give the sizes of the runs of a pair, or of any, within ECM_B1_WINDOW of a B1, in order.

        Returns:
            tuple[int, ...]: The sizes.
        """
        if (cached := self._sizes.get((b1, engines))) is not None:
            return cached

        log_b1 = math.log(b1)
        sizes = tuple(
            sorted(
                {
                    runs.digits[i]
                    for pair, runs in self.groups.items()
                    if engines in {None, pair}
                    for i in _indices(np.flatnonzero(np.abs(runs.log_b1 - log_b1) < ECM_B1_WINDOW))
                }
            )
        )
        self._sizes[b1, engines] = sizes

        return sizes

    def engines_near(self, b1: int, digits: int) -> Engines | None:
        """Give the pair of engines whose runs are nearest a B1 and size, of those within reach of both.

        The nearest run is the one weighing most in an estimate there, and between pairs whose nearest runs weigh the
        same, the first in order.

        Returns:
            Engines | None: The pair, or None if no runs are within reach.
        """
        best: tuple[float, Engines] | None = None

        for pair, runs in self.groups.items():
            index, weights = runs.near(math.log(b1), digits, NEAR_DIGITS)

            if index.size and (best is None or float(weights.max()) > best[0]):
                best = (float(weights.max()), pair)

        return None if best is None else best[1]

    def reaches(self, b1: int, digits: int, engines: Engines | None = None) -> bool:
        """Whether a B1 and size have runs within reach of both, of a pair or of any, and so an estimate.

        Returns:
            bool: True if they have.
        """
        pairs = list(self.groups) if engines is None else [engines]

        return any(
            pair in self.groups and self.groups[pair].near(math.log(b1), digits, NEAR_DIGITS)[0].size for pair in pairs
        )

    def estimate(
        self, b1: int, curves: int, digits: int, engines: Engines | None = None, *, log_n: float | None = None
    ) -> EcmEstimate | None:
        """Estimate the cost of a run of ECM, as YAFU rounds its curves for the pair's engine (ecm_at_once).

        Args:
            b1: The B1.
            curves: The curves asked for.
            digits: The size, which decides the runs near it.
            engines: The pair of engines, or by default that of the nearest runs (engines_near).
            log_n: The log of the number, or by default that of the middle of the size.

        Returns:
            EcmEstimate | None: The estimate, or None if the pair has no runs within reach.
        """
        engines = self.engines_near(b1, digits) if engines is None else engines

        if engines is None or (solution := self._solution(engines, b1, digits, log_n)) is None:
            return None

        return self._predict(solution, engines, curves)

    def project(self, b1: int, curves: int, digits: int) -> EcmEstimate:
        """Estimate the cost of a run of ECM, projected from the nearest size with runs near it if it has none.

        The curves' cost follows the slope its fit there is drawn toward, its interval widening with the distance by
        that slope's own deviation, as CostFit.project's does, and is marked as extrapolated. It is for tuning.

        Returns:
            EcmEstimate: The estimate.
        """
        if (estimate := self.estimate(b1, curves, digits)) is not None:
            return estimate

        if (edge := _nearest_edge(self.sizes(b1), digits)) is None or (engines := self.engines_near(b1, edge)) is None:
            unknown = CostEstimate(0.0, math.inf, 1.0, extrapolated=True)
            return EcmEstimate(unknown, 0.0, engines=(None, None))

        solution = self._solution(engines, b1, edge, None)

        if solution is None:  # pragma: no cover (the pair has runs near the edge)
            unknown = CostEstimate(0.0, math.inf, 1.0, extrapolated=True)
            return EcmEstimate(unknown, 0.0, engines=engines)

        return self._predict(solution, engines, curves, shift=digits - edge)

    def _solution(self, engines: Engines, b1: int, digits: int, log_n: float | None) -> _EcmSolution | None:
        """Fit a pair's runs within reach of a B1 and size.

        Returns:
            _EcmSolution | None: The fit, or None if the pair has no runs within reach.
        """
        log_n = _default_log_n(digits) if log_n is None else log_n
        key = (engines, b1, digits, log_n)

        if key in self._solutions:
            return self._solutions[key]

        solution: _EcmSolution | None = None

        if (runs := self.groups.get(engines)) is not None:
            index, weights = runs.near(math.log(b1), digits, NEAR_DIGITS)

            if index.size:
                slope, start = self._slope(engines, b1, digits, log_n)
                sizes = [runs.digits[i] for i in _indices(index)]
                b1s = runs.log_b1[index]
                extrapolated = not (
                    min(sizes) <= digits <= max(sizes) and float(b1s.min()) <= math.log(b1) <= float(b1s.max())
                )
                window = _EcmWindowFit(
                    runs,
                    (index, weights),
                    (math.log(b1), log_n),
                    slope=(slope[0], slope[1]),
                )
                solution = window.solution(extrapolated=extrapolated, slope=slope, start=start)

        self._solutions[key] = solution

        return solution

    def _slope(
        self, engines: Engines, b1: int, digits: int, log_n: float
    ) -> tuple[tuple[float, float, float], FloatArray | None]:
        """Give the prior of a curve's slope in digits at a B1 and size, as CostFit._slope gives a step's.

        It is drawn toward the slope of a fit over the pair's runs within SLOPE_WINDOW times NEAR_DIGITS, itself drawn
        toward the asymptotic cost's, which it is taken as where those runs cover fewer than two sizes. That fit is a
        single one (_EcmWindowFit.quick), as only its slope is needed, and its parameters are where the fit at the size
        starts from.

        Returns:
            tuple[tuple[float, float, float], FloatArray | None]: The slope, the prior's deviation, and the centre's
                own, and the wider fit's parameters, if any.
        """
        law = law_slope("ecm", log_n)
        deviation = slope_sd("ecm", law, law)
        slope = (law, deviation, deviation)
        runs = self.groups[engines]
        index, weights = runs.near(math.log(b1), digits, SLOPE_WINDOW * NEAR_DIGITS)
        start: FloatArray | None = None

        if len({runs.digits[i] for i in _indices(index)}) >= 2:  # ruff: ignore[magic-value-comparison] (A slope needs two sizes)
            window = _EcmWindowFit(
                runs,
                (index, weights),
                (math.log(b1), log_n),
                slope=(law, deviation),
            )
            start, covariance = window.quick()
            centre = _floats(start)[_ECM_SLOPE]
            centre_sd = math.sqrt(max(_floats(np.diag(covariance))[_ECM_SLOPE], 0.0))
            slope = (centre, slope_sd("ecm", centre, law, centre_sd), centre_sd)

        return slope, start

    @staticmethod
    def _predict(solution: _EcmSolution, engines: Engines, curves: int, shift: int = 0) -> EcmEstimate:
        """Estimate a run of some curves, as YAFU rounds them, from a fit, projected some digits along its slope.

        Returns:
            EcmEstimate: The estimate.
        """
        at_once = ecm_at_once(engines[0])
        curves = ecm_run_curves(curves, at_once)
        parameters = _floats(solution.parameters)
        startup = _exp(parameters[_ECM_STARTUP])
        curve = _exp(parameters[_ECM_CURVE] + solution.slope[0] * shift)
        cost = startup + curves * curve
        point = np.array([startup / cost, curves * curve / cost, 0.0, 0.0], dtype=np.float64)
        mean_variance = max(sum(_floats(point * (solution.covariance @ point))), 0.0)
        run_variance = solution.scale * (ECM_NOISE_SHARE**2 + (ECM_NOISE_SECONDS / cost) ** 2)
        t = t_quantile(solution.dof)
        spread = t * solution.slope[2] * abs(shift) * curves * curve / cost
        run_error = math.hypot(t * math.sqrt(mean_variance + run_variance), spread)

        return EcmEstimate(
            CostEstimate(
                math.log(cost) + run_variance / 2,
                math.hypot(t * math.sqrt(mean_variance), spread),
                solution.dof,
                solution.extrapolated or shift != 0,
                (math.log(cost) - run_error, math.log(cost) + run_error),
                0 if shift else solution.runs,
            ),
            startup,
            engines=engines,
        )


@dataclass(frozen=True, eq=False)
class EcmLevelFit:
    """ECM's cost at a level's B1 as a step: a run of the level's curves (EcmFit), from the pair of the nearest runs."""

    step: Step
    ecm: EcmFit

    # The curves a run of the level asks for.
    curves: int

    @property
    def b1(self) -> int:
        """The level's B1."""
        return self.step.b1 or 0

    @property
    def sizes(self) -> tuple[int, ...]:
        """The sizes of the runs within ECM_B1_WINDOW of the B1, in order."""
        return self.ecm.sizes(self.b1)

    def reaches(self, digits: int) -> bool:
        """Whether a size has runs within reach of it and the B1, and so an estimate.

        Returns:
            bool: True if it has.
        """
        return self.ecm.reaches(self.b1, digits)

    def estimate(self, digits: int, log_n: float | None = None, threads: int = 1) -> CostEstimate | None:
        """Estimate the cost of a run of the level at a size (EcmFit.estimate), on one thread, as ECM runs.

        Returns:
            CostEstimate | None: The estimate, or None if no runs are within reach.
        """
        del threads
        estimate = self.ecm.estimate(self.b1, self.curves, digits, log_n=log_n)

        return None if estimate is None else estimate.total

    def project(self, digits: int, threads: int = 1) -> CostEstimate:
        """Estimate the cost of a run of the level at a size, projected there if no runs are near it (EcmFit.project).

        Returns:
            CostEstimate: The estimate.
        """
        del threads

        return self.ecm.project(self.b1, self.curves, digits).total


# A step's fit: ECM's levels' are views of the one fit of ECM's cost.
type StepFit = CostFit | EcmLevelFit


def usable_runs(runs: Iterable[CostRun]) -> list[CostRun]:
    """Give the runs whose costs are their steps', and so are fitted: those that didn't stop early, finding a factor.

    Returns:
        list[CostRun]: The runs.
    """
    return [run for run in runs if not run.stopped]


def fit_costs(runs: Iterable[CostRun]) -> dict[Step, StepFit]:
    """Gather the runs of every step with usable runs (usable_runs) to fit its cost from.

    The curves of ECM are fitted as one (EcmFit), and each level of the schedule whose B1 has runs within ECM_B1_WINDOW
    of it is given as a step of its own, whose cost is that of a run of its curves (EcmLevelFit).

    Returns:
        dict[Step, StepFit]: The fits, by step.
    """
    by_step: dict[Step, list[CostRun]] = {}

    for run in usable_runs(runs):
        by_step.setdefault(Step("ecm") if run.step.method == "ecm" else run.step, []).append(run)

    fits: dict[Step, StepFit] = {}

    for step, mine in by_step.items():
        if step.method != "ecm" and (fit := CostFit.fit(step, mine)) is not None:
            fits[step] = fit

    ecm = EcmFit.fit(by_step.get(Step("ecm"), []))

    if ecm is not None:
        for curves, b1 in ECM_CURVES.values():
            if ecm.sizes(b1):
                fits[Step("ecm", b1)] = EcmLevelFit(Step("ecm", b1), ecm, curves)

    return fits


def ecm_level_fit(fits: Mapping[Step, StepFit], b1: int) -> EcmLevelFit | None:
    """Give the fit of ECM's cost at a B1, if it has one.

    Returns:
        EcmLevelFit | None: The fit.
    """
    fit = fits.get(Step("ecm", b1))

    return fit if isinstance(fit, EcmLevelFit) else None
