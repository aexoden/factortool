# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The cost of each factoring step, fitted locally in size from the time its runs held their CPUs for."""

from __future__ import annotations

import bisect
import math

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from scipy import optimize
from scipy import stats as scipy_stats

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, ECM_CURVES
from factortool.scaling import (
    DEFAULT_SERIAL_FRACTION,
    SCALED_METHODS,
    SERIAL_PRIOR_SD,
    ThreadScaling,
    log_overhead,
    log_overhead_slope,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from factortool.database import StateDatabase

type FloatArray = npt.NDArray[np.float64]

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
    "ecm_startup": _polynomial,
    "siqs": _quadratic_sieve,
    "nfs_yafu": _number_field_sieve,
    "nfs_cado": _number_field_sieve,
    # YAFU's factor() in yafu mode, which the analyzer reports alongside, mostly SIQS at the sizes it is run at.
    "yafu": _quadratic_sieve,
}

# The coefficient of each method's feature in the log of its cost, by its asymptotic cost: the square of the number's
# length for schoolbook arithmetic, L[1/2, 1] for the quadratic sieve and L[1/3, (64/9)^(1/3)] for the number field
# sieve.
_LAW_COEFFICIENTS: dict[str, float] = {
    "siqs": 1.0,
    "yafu": 1.0,
    "nfs_yafu": math.cbrt(64 / 9),
    "nfs_cado": math.cbrt(64 / 9),
}
_POLYNOMIAL_COEFFICIENT = 2.0

# The methods YAFU runs, whose runs are only comparable with others made with the same YAFU.
YAFU_METHODS = frozenset({"rho", "pm1", "ecm", "ecm_startup", "siqs", "nfs_yafu", "yafu"})

# The methods whose runs stop once they find a factor, so that a run that finds one costs only part of a run in full.
STOPS_ON_FACTOR = frozenset({"rho", "pm1", "ecm"})

# The B1 of the runs of ECM that measure YAFU's start-up, the lowest it runs ECM with, so that the curves cost next to
# nothing. Each asks for one curve, and runs as many as YAFU runs at once.
ECM_STARTUP_B1 = 50

# The most curves a tuning run of ECM asks for, fewer than most levels run, so that a run seldom finds the composite's
# factor and stops early, which leaves it out of the costs. AVX-ECM runs no fewer.
ECM_BATCH_CURVES = 8

_ECM_LEVEL_CURVES: dict[int, int] = {b1: curves for curves, b1 in ECM_CURVES.values()}

# A run spending less than this share of the CPU time its threads could have used was contended, by other work on its
# CPUs or on their siblings, if it took at least this many seconds. A shorter run spends much of its time starting up,
# reading files rather than computing, so it can't be told. Runs found contended are left out of the costs, and tune
# warns of its own.
CONTENDED_SHARE = 0.8
CONTENDED_MIN_TIME = 1.0

# A run on several threads leaves CPUs idle in its serial phases, so the CPU time it could have used is taken as that
# of a run with this serial share by Amdahl's law, generously high, so that only a run starved well beyond that is
# contended: t / (1 + s (t - 1)) threads' worth over its wall time.
CONTENDED_SERIAL_SHARE = 0.5

# The methods whose CPU time can't show a run was contended: trial factoring takes milliseconds.
_UNCHECKED_CPU_TIME = frozenset({"tf"})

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

# How far apart, in the log, the costs of a step's parameter sets at one size are taken to lie, each set's level being
# drawn toward their common one by that much, so that a window with one size of each set still fits a slope.
SET_OFFSET_SD = 0.25

# The times the noise and the fit are each re-estimated from the other.
_NOISE_ITERATIONS = 3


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


# The step whose cost is YAFU's start-up for ECM, which each run of ECM pays once, however many curves it runs.
ECM_STARTUP = Step("ecm_startup")


@dataclass(frozen=True)
class CostRun:
    """A run's cost in seconds of a CPU, its wall time times its threads."""

    step: Step
    digits: int
    log_n: float
    parameter_set: str | None
    cost: float

    # The units the run ran: for ECM and its start-up, the curves it ran, and otherwise one.
    units: int = 1

    # Whether the run found a factor and stopped early, so that its cost is only part of the step's (STOPS_ON_FACTOR).
    stopped: bool = False

    # The threads the run had.
    threads: int = 1

    # Whether the run is a production run of ECM that ran a whole level, whose cost is the level's, unlike a tuning
    # run's, which is of a batch of its curves (EcmParts), so that the two are fitted apart.
    level: bool = False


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
    with database.transaction() as db:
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
    with database.transaction() as db:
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
    with database.transaction() as db:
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
    of the method's cost, and so are runs that were contended (_contended). A run of a method that stops once it finds
    a factor is marked as stopped if it found one, as its cost is then only part of the step's. A tuning run of ECM is
    of a batch of its B1's curves, or at ECM_STARTUP_B1, of ECM_STARTUP, and a production run of ECM is of its B1's
    whole level, left out unless it ran a whole level of the current schedule (_whole_level), so the two are fitted
    apart (CostRun.level).

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    return _load_runs(database, versions, tuning=None)


def load_tuning_runs(database: StateDatabase, versions: Versions) -> list[CostRun]:
    """Read the tuning runs that finished uncontended, made on the given CPU with the given tools, as load_cost_runs.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    return _load_runs(database, versions, tuning=True)


def _load_runs(database: StateDatabase, versions: Versions, *, tuning: bool | None) -> list[CostRun]:
    """Read the runs that finished, made on the given CPU with the given tools, as costs to fit.

    Args:
        database: The state database.
        versions: The CPU and tools whose runs are read.
        tuning: Whether to read only tuning runs, or by default every run.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction() as db:
        rows = cast(
            "list[_RawRow]",
            db.execute(
                "SELECT runs.method, runs.n, runs.digits, runs.wall_time, runs.cpu_time, runs.threads, runs.tuning, "
                "runs.outcome, runs.ecm_b1, runs.ecm_curves, runs.parameter_set, sessions.yafu_version, "
                "sessions.cado_nfs_version FROM runs JOIN sessions ON sessions.id = runs.session_id "
                "WHERE (? IS NULL OR runs.tuning = ?) AND runs.outcome IN ('split', 'no_factor') "
                "AND runs.wall_time > 0 AND sessions.cpu_model IS ? ORDER BY runs.id",
                (tuning, tuning, versions.cpu_model),
            ).fetchall(),
        )

    return [run for row in rows if (run := _cost_run(_RunRow(*row), versions)) is not None]


# A run's columns as _load_runs reads them, in the order of _RunRow's fields.
type _RawRow = tuple[
    str, str, int, float, float | None, int, int, str, int | None, int | None, str | None, str | None, str | None
]


class _RunRow(NamedTuple):
    """A run as _load_runs reads it."""

    method: str
    n: str
    digits: int
    wall_time: float
    cpu_time: float | None
    threads: int
    tuning: int
    outcome: str
    b1: int | None
    curves: int | None
    parameter_set: str | None
    yafu: str | None
    cado_nfs: str | None


def _cost_run(row: _RunRow, versions: Versions) -> CostRun | None:
    """Give a run's cost, if it is to be fitted, as load_cost_runs describes.

    Returns:
        CostRun | None: The cost, or None if the run is left out.
    """
    method = row.method

    if (
        method not in COST_FEATURES
        or _contended(method, row.wall_time, row.cpu_time, row.threads)
        or not _same_versions(row, versions)
    ):
        return None

    stopped = method in STOPS_ON_FACTOR and row.outcome == "split"
    log_n = math.log(int(row.n))
    cost = row.wall_time * row.threads

    if method != "ecm":
        return CostRun(Step(method), row.digits, log_n, row.parameter_set, cost, 1, stopped, row.threads)

    b1, curves = row.b1, row.curves or 0

    if b1 is None or not (curves or stopped):
        return None

    if row.tuning:
        step = ECM_STARTUP if b1 == ECM_STARTUP_B1 else Step("ecm", b1)
    elif stopped or _whole_level(b1, curves, row.threads):
        step = Step("ecm", b1)
    else:
        return None

    return CostRun(step, row.digits, log_n, row.parameter_set, cost, curves, stopped, row.threads, not row.tuning)


def _same_versions(row: _RunRow, versions: Versions) -> bool:
    """Whether a run was made with the given versions of the tools its method runs.

    Runs made with a tool whose version is unknown can't be told apart by it, so they never are.

    Returns:
        bool: True if it was.
    """
    if row.method in YAFU_METHODS and (row.yafu is None or row.yafu != versions.yafu):
        return False

    return row.method != "nfs_cado" or (row.cado_nfs is not None and row.cado_nfs == versions.cado_nfs)


def _whole_level(b1: int, curves: int, threads: int) -> bool:
    """Whether a production run of ECM ran a whole level of the current schedule, as AVX-ECM rounds it up at most.

    A run with fewer curves stopped short, and one with more ran an earlier schedule's level, so neither costs what the
    level does now.

    Returns:
        bool: True if it did.
    """
    if (level := _ECM_LEVEL_CURVES.get(b1)) is None:
        return False

    return level <= curves <= ecm_run_curves(level, AVX_ECM_CURVES_PER_THREAD * threads)


def _contended(method: str, wall_time: float, cpu_time: float | None, threads: int) -> bool:
    """Whether a run was contended, using too little of the CPU time its threads could have (CONTENDED_SERIAL_SHARE).

    Returns:
        bool: True if it was, and False if it wasn't or that can't be told: for trial factoring, a run shorter than
            CONTENDED_MIN_TIME, or one whose CPU time isn't known, as CADO-NFS's isn't on POSIX systems other than
            Linux.
    """
    if cpu_time is None or method in _UNCHECKED_CPU_TIME or wall_time < CONTENDED_MIN_TIME:
        return False

    return cpu_time < CONTENDED_SHARE * wall_time * threads / (1 + CONTENDED_SERIAL_SHARE * (threads - 1))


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

    @property
    def relative_width(self) -> float:
        """How far above the estimate the interval reaches, as a share of it: 0.05 is within 5%."""
        try:
            return math.expm1(self.half_width)
        except OverflowError:
            return math.inf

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
    """The runs of a step within some distance of a size, as a fit there takes them, in a fixed order."""

    # Each run's distance in digits from the size, by its log, then the log of its cost, its weight, and its threads.
    x: FloatArray
    y: FloatArray
    weights: FloatArray
    threads: FloatArray

    # The parameter sets, ordered, and each run's, as an index into them.
    sets: tuple[str | None, ...]
    set_index: tuple[int, ...]

    # The sizes with runs, each with a set it used, in order of size, then set.
    observed: tuple[SetRange, ...]

    @property
    def intercepts(self) -> int:
        """The intercept terms of the fit: one, or with several sets, a common one and an offset for each set."""
        return 1 if len(self.sets) == 1 else 1 + len(self.sets)

    def design(self) -> FloatArray:
        """Give the terms of the fit for each run: its intercepts, then its distance from the size.

        Returns:
            FloatArray: The terms, a row for each run.
        """
        distances = cast("list[float]", self.x.tolist())

        return np.array([self.point(self.sets[i], x) for i, x in zip(self.set_index, distances, strict=True)])

    def point(self, parameter_set: str | None, x: float = 0.0) -> FloatArray:
        """Give the terms of the fit for a run in a set at some distance from the size.

        Returns:
            FloatArray: The terms.
        """
        offsets = [] if len(self.sets) == 1 else [float(parameter_set == s) for s in self.sets]

        return np.array([1.0, *offsets, x], dtype=np.float64)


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
    deviation SERIAL_PRIOR_SD. The share is fitted only where the window's runs had different threads, and otherwise
    left at the default, which then cancels out of an estimate on the threads they had. The covariance allows for the
    runs' weights not being precisions.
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
        self._noise: float = _NOISE_SDS.get(method, _DEFAULT_NOISE_SD)
        self._scaled: bool = method in SCALED_METHODS
        self._varies: bool = self._scaled and len(set(cast("list[float]", window.threads.tolist()))) > 1

    def solution(self) -> _Solution:
        """Fit the window.

        Returns:
            _Solution: The fit.
        """
        variance = self._noise**2

        for _ in range(_NOISE_ITERATIONS):
            serial = self._serial(variance)
            residuals = self._residuals(serial, variance)[1]
            variance = (NOISE_PRIOR_RUNS * self._noise**2 + float(self._window.weights @ residuals**2)) / self._dof(
                serial, variance
            )

        serial = self._serial(variance)
        coefficients = self._residuals(serial, variance)[0]
        terms, precision = self._terms(serial)
        weights = self._window.weights
        inverse = np.linalg.inv(terms.T @ (weights[:, None] * terms) / variance + np.diag(precision))
        middle = terms.T @ ((weights**2)[:, None] * terms) / variance + np.diag(precision)

        return _Solution(
            coefficients=np.append(coefficients, serial) if self._scaled else coefficients,
            covariance=inverse @ middle @ inverse,
            variance=variance,
            dof=self._dof(serial, variance),
            scaling=ThreadScaling(serial, measured=self._varies) if self._scaled else None,
        )

    def _offsets(self, serial: float) -> FloatArray:
        """Give each run's log of its cost over a single-threaded run's, for a serial share.

        Returns:
            FloatArray: The offsets.
        """
        threads = self._window.threads

        return np.log1p(serial * (threads - 1)) if self._scaled else np.zeros_like(threads)

    def _residuals(self, serial: float, variance: float) -> tuple[FloatArray, FloatArray]:
        """Solve for the coefficients at a serial share and residual variance.

        Returns:
            tuple[FloatArray, FloatArray]: The coefficients, and each run's residual.
        """
        weights, y = self._window.weights, self._window.y - self._offsets(serial)
        gram = self._design.T @ (weights[:, None] * self._design) / variance + np.diag(self._precision)
        right = self._design.T @ (weights * y) / variance + self._precision * self._mean
        coefficients = np.linalg.solve(gram, right)

        return coefficients, y - self._design @ coefficients

    def _objective(self, serial: float, variance: float) -> float:
        """Give the penalized weighted sum of squares at a serial share, the coefficients fitted to it.

        Returns:
            float: The sum.
        """
        coefficients, residuals = self._residuals(serial, variance)
        penalty = variance * float(self._precision @ (coefficients - self._mean) ** 2)

        return (
            float(self._window.weights @ residuals**2)
            + penalty
            + variance * _SERIAL_PRIOR_PRECISION * (serial - DEFAULT_SERIAL_FRACTION) ** 2
        )

    def _serial(self, variance: float) -> float:
        """Fit the serial share, or give the default where the runs had the same threads.

        Returns:
            float: The share.
        """
        if not self._varies:
            return DEFAULT_SERIAL_FRACTION

        result = optimize.minimize_scalar(
            self._objective, bounds=(0.0, 1.0), args=(variance,), method="bounded", options={"xatol": 1e-6}
        )

        return float(cast("float", result.x))

    def _terms(self, serial: float) -> tuple[FloatArray, FloatArray]:
        """Give the terms of each run and the prior's precision, with the serial share's, linearized at a share.

        Returns:
            tuple[FloatArray, FloatArray]: The terms, a row for each run, and the precision of each.
        """
        if not self._scaled:
            return self._design, self._precision

        extra = self._window.threads - 1
        column = extra / (1 + serial * extra)

        return np.column_stack([self._design, column]), np.append(self._precision, _SERIAL_PRIOR_PRECISION)

    def _dof(self, serial: float, variance: float) -> float:
        """Give the effective degrees of freedom: the prior's runs and the runs' weights, less the effective parameters.

        Returns:
            float: The degrees of freedom, at least one.
        """
        terms, precision = self._terms(serial)
        data = terms.T @ (self._window.weights[:, None] * terms) / variance
        parameters = float(cast("float", np.trace(np.linalg.solve(data + np.diag(precision), data))))

        return max(NOISE_PRIOR_RUNS + float(self._window.weights.sum()) - parameters, 1.0)


def _fit_window(window: _Window, method: str, prior: tuple[float, float]) -> _Solution:
    """Fit a step's cost in a window (_WindowFit).

    Returns:
        _Solution: The fit.
    """
    return _WindowFit(window, method, prior).solution()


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
    drawn toward a common one.
    """

    step: Step

    # The runs, in order of size, and otherwise in the order they came in.
    runs: tuple[CostRun, ...]

    # The sizes the runs are at, in order.
    sizes: tuple[int, ...]

    # The most units a run of the step ran: for ECM's start-up, whose runs each ask for one curve, the curves YAFU runs
    # at once, as AVX-ECM runs them in batches.
    units: int

    _digits: tuple[int, ...] = field(repr=False)
    _estimates: dict[tuple[int, float, int], CostEstimate | None] = field(
        default_factory=dict[tuple[int, float, int], "CostEstimate | None"], repr=False
    )
    _slopes: dict[tuple[int, float], tuple[float, float, float]] = field(
        default_factory=dict[tuple[int, float], tuple[float, float, float]], repr=False
    )

    @classmethod
    def fit(cls, step: Step, runs: Iterable[CostRun]) -> CostFit | None:
        """Gather a step's runs to estimate its cost from.

        Returns:
            CostFit | None: The fit, or None if the step has no runs.
        """
        ordered = sorted((run for run in runs if run.step == step), key=lambda run: run.digits)

        if not ordered:
            return None

        return cls(
            step=step,
            runs=tuple(ordered),
            sizes=tuple(sorted({run.digits for run in ordered})),
            units=max(run.units for run in ordered),
            _digits=tuple(run.digits for run in ordered),
        )

    def reaches(self, digits: int) -> bool:
        """Whether a size has runs within NEAR_DIGITS of it, and so an estimate.

        Returns:
            bool: True if it has.
        """
        return self.runs_near(digits) > 0

    def runs_near(self, digits: int, distance: int = NEAR_DIGITS) -> int:
        """Count the runs within some distance of a size, by default those its estimate is from.

        Returns:
            int: The runs.
        """
        return bisect.bisect_right(self._digits, digits + distance) - bisect.bisect_left(
            self._digits, digits - distance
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

        The projection follows the slope its fit there is drawn toward (slope_centre), its interval widening with the
        distance by that slope's own deviation as fitted, or the prior's where it is the asymptotic cost's, and is
        marked as extrapolated. The model never uses one: it is for tuning,
        to decide where its next runs go.

        Returns:
            CostEstimate: The estimate.
        """
        if (estimate := self.estimate(digits, threads=threads)) is not None:
            return estimate

        index = bisect.bisect_left(self.sizes, digits)
        edges = [
            *([self.sizes[index - 1] + NEAR_DIGITS] if index > 0 else []),
            *([self.sizes[index] - NEAR_DIGITS] if index < len(self.sizes) else []),
        ]
        edge = min(edges, key=lambda x: (abs(x - digits), x))

        if (base := self.estimate(edge, threads=threads)) is None:  # pragma: no cover (an edge has runs near it)
            return CostEstimate(0.0, math.inf, 1.0, extrapolated=True)

        slope, _, deviation = self._slope(edge)
        distance = digits - edge
        t = float(scipy_stats.t.ppf((1 + CONFIDENCE) / 2, base.dof))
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
        )

    def slope_centre(self, digits: int, log_n: float | None = None) -> float:
        """Give the slope a size's fit is drawn toward: that of the runs within SLOPE_WINDOW times NEAR_DIGITS of it.

        It is fitted as an estimate is, drawn toward the method's asymptotic cost (law_slope), which it is taken as
        where those runs cover fewer than two sizes.

        Returns:
            float: The slope, in the log per digit.
        """
        return self.slope_prior(digits, log_n)[0]

    def slope_prior(self, digits: int, log_n: float | None = None) -> tuple[float, float]:
        """Give the prior of a size's slope: the slope it is drawn toward (slope_centre), and its deviation (slope_sd).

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

        runs = self.runs[first:last]
        sets = tuple(sorted({run.parameter_set for run in runs}, key=_set_key))
        observed = sorted(
            {SetRange(run.parameter_set, run.digits) for run in runs},
            key=lambda x: (x.digits, _set_key(x.parameter_set)),
        )
        u = np.array([abs(run.digits - digits) / (distance + 1) for run in runs], dtype=np.float64)

        return _Window(
            x=np.array([(run.log_n - log_n) / math.log(10) for run in runs], dtype=np.float64),
            y=np.array([math.log(run.cost) for run in runs], dtype=np.float64),
            weights=(1 - u**3) ** 3,
            threads=np.array([run.threads for run in runs], dtype=np.float64),
            sets=sets,
            set_index=tuple(sets.index(run.parameter_set) for run in runs),
            observed=tuple(observed),
        )

    def _estimate_with(self, window: _Window, digits: int, threads: int, prior: tuple[float, float]) -> CostEstimate:
        """Estimate the step's cost at a size from the runs near it, with a prior for the slope (slope_prior).

        Returns:
            CostEstimate: The estimate.
        """
        solution = _fit_window(window, self.step.method, prior)
        t = float(scipy_stats.t.ppf((1 + CONFIDENCE) / 2, solution.dof))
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
                    len(window.x),
                    solution.scaling,
                )
            )

        result = estimates[0]

        for estimate in estimates[1:]:
            result = result.combined(estimate)

        return result


def usable_runs(runs: Iterable[CostRun]) -> list[CostRun]:
    """Give the runs whose costs are their steps', and so are fitted.

    A run that stopped early, finding a factor, is left out. A B1 of ECM is fitted by the cost of its tuning runs, each
    a batch of the curves of its level with YAFU's start-up, and only the runs of the batch that the current schedule
    gives the B1 are fitted, as YAFU runs it, so that runs made under an earlier schedule don't mix with them. Those
    are known only once a run of the start-up shows how many curves YAFU runs at once. A production run of a whole
    level of ECM is fitted as it is.

    Returns:
        list[CostRun]: The runs.
    """
    runs = [run for run in runs if not run.stopped]
    at_once = max((run.units for run in runs if run.step == ECM_STARTUP), default=None)

    return [run for run in runs if run.level or _is_current_batch(run, at_once)]


def fit_costs(runs: Iterable[CostRun]) -> dict[Step, CostFit]:
    """Gather the runs of every step with usable runs (usable_runs) to fit its cost from.

    Production runs of whole levels of ECM must be fitted apart from tuning runs of the same B1 (CostRun.level).

    Returns:
        dict[Step, CostFit]: The fits, by step.
    """
    runs = usable_runs(runs)
    fits: dict[Step, CostFit] = {}

    for step in dict.fromkeys(run.step for run in runs):
        if (fit := CostFit.fit(step, runs)) is not None:  # pragma: no branch (each step here has runs)
            fits[step] = fit

    return fits


def _is_current_batch(run: CostRun, at_once: int | None) -> bool:
    """Whether a run is of a step other than a B1 of ECM, or of the batch the current schedule gives its B1.

    Returns:
        bool: True if it is.
    """
    if run.step.method != "ecm" or run.step.b1 is None:
        return True

    if at_once is None or (curves := _ECM_LEVEL_CURVES.get(run.step.b1)) is None:
        return False

    return run.units == ecm_run_curves(min(curves, ECM_BATCH_CURVES), at_once)


@dataclass(frozen=True)
class EcmParts:
    """The estimates the cost of running curves of ECM is made from: a batch of them, and YAFU's start-up.

    The curves run as some number of batches, each costing the batch's curves and the start-up, but pay the start-up
    once, so they cost that many batches less one start-up fewer.
    """

    batch: CostEstimate
    startup: CostEstimate
    batches: float

    def total(self) -> CostEstimate:
        """Estimate the cost of the curves, with the interval from both parts', taking their errors as independent.

        Where the start-up is estimated to cost as much as a batch, as can happen where its curves cost next to
        nothing, or the batch's estimate is too large to represent, the curves are taken to cost a batch.

        Returns:
            CostEstimate: The estimate.
        """
        batch, startup, batches = self.batch, self.startup, self.batches
        cost = batches * batch.cost - (batches - 1) * startup.cost

        if batches == 1 or not cost > batch.cost:
            return batch

        return CostEstimate(
            math.log(cost),
            math.hypot(*self._errors()) / cost,
            min(batch.dof, startup.dof),
            batch.extrapolated or startup.extrapolated,
            runs=batch.runs,
        )

    @property
    def startup_dominates(self) -> bool:
        """Whether the start-up's error adds more to the interval of the total than the batch's."""
        batch_error, startup_error = self._errors()

        return startup_error > batch_error

    def _errors(self) -> tuple[float, float]:
        """Give each part's error in the total, in seconds of a CPU: the batch's, then the start-up's.

        Returns:
            tuple[float, float]: The errors.
        """
        batch, startup, batches = self.batch, self.startup, self.batches

        return batches * batch.cost * batch.half_width, (batches - 1) * startup.cost * startup.half_width


def ecm_parts(
    fits: Mapping[Step, CostFit], b1: int, curves: int, digits: int, *, extrapolate: bool = False
) -> EcmParts | None:
    """Give the parts of the estimate of running curves of ECM with a B1 in full: a tuning run, and the start-up.

    A tuning run is a batch of up to ECM_BATCH_CURVES of the curves, and YAFU runs as many at once as a run of the
    start-up does, given one, as AVX-ECM runs them in batches, so the curves run as the batch that many times over.

    Args:
        fits: The fit of each step that has one.
        b1: The B1.
        curves: The curves.
        digits: The size.
        extrapolate: Whether to project estimates to a size with no runs near it (CostFit.project).

    Returns:
        EcmParts | None: The parts, or None if the start-up or the B1 has no estimate at the size.
    """
    if (batch_fit := fits.get(Step("ecm", b1))) is None or (startup_fit := fits.get(ECM_STARTUP)) is None:
        return None

    if extrapolate:
        batch: CostEstimate | None = batch_fit.project(digits)
        startup: CostEstimate | None = startup_fit.project(digits)
    else:
        batch, startup = batch_fit.estimate(digits), startup_fit.estimate(digits)

    if batch is None or startup is None:
        return None

    at_once = startup_fit.units
    batches = ecm_run_curves(curves, at_once) / ecm_run_curves(min(curves, ECM_BATCH_CURVES), at_once)

    return EcmParts(batch, startup, batches)


def ecm_estimate(
    fits: Mapping[Step, CostFit], b1: int, curves: int, digits: int, *, extrapolate: bool = False
) -> CostEstimate | None:
    """Estimate the cost of running curves of ECM with a B1 in full, YAFU's start-up included.

    Returns:
        CostEstimate | None: The estimate, or None if the start-up or the B1 has no estimate at the size.
    """
    parts = ecm_parts(fits, b1, curves, digits, extrapolate=extrapolate)

    return None if parts is None else parts.total()
