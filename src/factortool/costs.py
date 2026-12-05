# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The cost of each factoring step, fitted from the time tuning runs held their CPUs for."""

from __future__ import annotations

import bisect
import dataclasses
import math

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from scipy import stats as scipy_stats

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, ECM_CURVES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from factortool.database import StateDatabase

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


# For each method, the function of ln N that the log of its cost is fitted as linear in, following its asymptotic cost.
# Over the sizes factortool runs, these differ enough to matter when a fit is extrapolated.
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

# A single-threaded run spending less than this share of its time on a CPU was contended, by other work on its CPU or
# on the CPU's sibling, if it took at least this many seconds. A shorter run spends much of its time starting up,
# reading files rather than computing, so it can't be told. Production runs found contended are left out of the costs,
# and tune warns of its own.
CONTENDED_SHARE = 0.8
CONTENDED_MIN_TIME = 1.0

# The methods whose CPU time can't show a run was contended: CADO-NFS's workers aren't counted, and trial factoring
# takes milliseconds.
_UNCHECKED_CPU_TIME = frozenset({"nfs_cado", "tf"})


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
    """A tuning run's cost in seconds of a CPU, its wall time times the CPUs its job held."""

    step: Step
    digits: int
    log_n: float
    parameter_set: str | None
    cost: float

    # The units the run ran: for ECM and its start-up, the curves it ran, and otherwise one.
    units: int = 1

    # Whether the run found a factor and stopped early, so that its cost is only part of the step's (STOPS_ON_FACTOR).
    stopped: bool = False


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


def load_tuning_runs(database: StateDatabase, versions: Versions) -> list[CostRun]:
    """Read the tuning runs that finished, made on the given CPU with the given tools, as costs to fit.

    A run's cost is the CPUs its job held for its wall time, as no other work can use them meanwhile, so time a tool
    spends idle, such as CADO-NFS's polling, counts. Failed and abandoned runs are left out, as their time says nothing
    of the method's cost. A run of a method that stops once it finds a factor is marked as stopped if it found one, as
    its cost is then only part of the step's. Runs of ECM measuring YAFU's start-up, at ECM_STARTUP_B1, are of
    ECM_STARTUP.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    return _load_runs(database, versions, tuning=True)


def load_production_runs(database: StateDatabase, versions: Versions) -> list[CostRun]:
    """Read the production runs that finished uncontended, made on the given CPU with the given tools, as costs to fit.

    Their costs stand in where tuning has no runs near a size. A run is costed as a tuning run is, and one of ECM is of
    its B1, left out unless it ran a whole level of the current schedule (_whole_level), so that production's
    Step("ecm", b1) is the cost of a whole level, unlike tuning's, a batch of its curves, and is never combined with
    ECM_STARTUP (EcmParts). A single-threaded run that spent less than CONTENDED_SHARE of its wall time on its CPU, over
    at least CONTENDED_MIN_TIME, was contended, and is left out. A run that held more CPUs than it had threads, given
    the spare CPUs at the end of a batch, idles in its single-threaded phases, so it can't be checked that way, nor can
    trial factoring, which takes milliseconds, or CADO-NFS, whose workers' CPU time isn't counted.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    return _load_runs(database, versions, tuning=False)


def _load_runs(database: StateDatabase, versions: Versions, *, tuning: bool) -> list[CostRun]:
    """Read the tuning or production runs that finished, made on the given CPU with the given tools, as costs to fit.

    Returns:
        list[CostRun]: The costs.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction() as db:
        rows = cast(
            "list[_RunRow]",
            db.execute(
                "SELECT runs.method, runs.n, runs.digits, runs.wall_time * COALESCE(runs.cpus, runs.threads), "
                "runs.wall_time, runs.cpu_time, COALESCE(runs.cpus, runs.threads), runs.outcome, runs.ecm_b1, "
                "runs.ecm_curves, runs.parameter_set, sessions.yafu_version, sessions.cado_nfs_version "
                "FROM runs JOIN sessions ON sessions.id = runs.session_id "
                "WHERE runs.tuning = ? AND runs.outcome IN ('split', 'no_factor') AND runs.wall_time > 0 "
                "AND sessions.cpu_model IS ? ORDER BY runs.id",
                (int(tuning), versions.cpu_model),
            ).fetchall(),
        )

    costs: list[CostRun] = []

    for method, n, digits, cost, wall_time, cpu_time, cpus, outcome, b1, curves, parameter_set, yafu, cado_nfs in rows:
        if method not in COST_FEATURES:
            continue

        if not tuning and _contended(method, wall_time, cpu_time, cpus):
            continue

        stopped = method in STOPS_ON_FACTOR and outcome == "split"

        # Runs made with a tool whose version is unknown can't be told apart by it, so they are left out.
        if method in YAFU_METHODS and (yafu is None or yafu != versions.yafu):
            continue

        if method == "nfs_cado" and (cado_nfs is None or cado_nfs != versions.cado_nfs):
            continue

        if method == "ecm":
            if b1 is None or not (curves or stopped):
                continue

            if not tuning and not stopped and not _whole_level(b1, curves or 0, cpus):
                continue

            step = ECM_STARTUP if tuning and b1 == ECM_STARTUP_B1 else Step("ecm", b1)
            costs.append(CostRun(step, digits, math.log(int(n)), parameter_set, cost, curves or 0, stopped))
        else:
            costs.append(CostRun(Step(method), digits, math.log(int(n)), parameter_set, cost, stopped=stopped))

    return costs


# A run as _load_runs reads it: its method, composite, digits, cost, wall time, CPU time, CPUs, outcome, ECM's B1 and
# curves, parameter set, and the versions of YAFU and CADO-NFS its session ran.
type _RunRow = tuple[
    str, str, int, float, float, float | None, int, str, int | None, int | None, str | None, str | None, str | None
]


def _whole_level(b1: int, curves: int, cpus: int) -> bool:
    """Whether a production run of ECM ran a whole level of the current schedule, as AVX-ECM rounds it up at most.

    A run with fewer curves stopped short, and one with more ran an earlier schedule's level, so neither costs what the
    level does now.

    Returns:
        bool: True if it did.
    """
    if (level := _ECM_LEVEL_CURVES.get(b1)) is None:
        return False

    return level <= curves <= ecm_run_curves(level, AVX_ECM_CURVES_PER_THREAD * cpus)


def _contended(method: str, wall_time: float, cpu_time: float | None, cpus: int) -> bool:
    """Whether a production run was contended, spending too little of its wall time on its CPU.

    Returns:
        bool: True if it was, and False if it wasn't or that can't be told.
    """
    if cpus != 1 or cpu_time is None or method in _UNCHECKED_CPU_TIME or wall_time < CONTENDED_MIN_TIME:
        return False

    return cpu_time < CONTENDED_SHARE * wall_time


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

    # The degrees of freedom of the fit the estimate is from, fewer of which leave its residual variance, and so its
    # intervals, less certain.
    dof: int

    # Whether the size is beyond those the step has runs at, where the interval assumes the fit's shape holds, which
    # it may not.
    extrapolated: bool = False

    # The interval a single run's cost lies in with the probability CONFIDENCE, as the logs of its ends, if known. Runs
    # vary around the mean, and this holds that variation as well as the mean's uncertainty.
    run_interval: tuple[float, float] | None = None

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
        )


def _set_key(parameter_set: str | None) -> tuple[bool, str]:
    """Order parameter sets, the unnamed one first, so that fits don't depend on the order runs come in.

    Returns:
        tuple[bool, str]: The sort key.
    """
    return parameter_set is not None, parameter_set or ""


# The sizes a step's runs must cover before the curvature of its cost is fitted too.
CURVATURE_SIZES = 3


def _design_row(
    sets: Sequence[str | None], feature: float, parameter_set: str | None, *, curvature: bool
) -> list[float]:
    """Give the terms of the fit for a run: one for each parameter set, then the feature and, if fitted, its square.

    Returns:
        list[float]: The terms.
    """
    return [float(parameter_set == s) for s in sets] + [feature, *([feature**2] if curvature else [])]


@dataclass(frozen=True)
class SetRange:
    """The sizes at which a step's runs used a parameter set."""

    parameter_set: str | None
    digits: int


@dataclass(frozen=True, kw_only=True, eq=False)
class CostFit:
    """A step's cost, fitted in the log as a quadratic in a feature of ln N, its log.

    The feature follows the method's asymptotic cost, and the quadratic term takes up what it leaves out, such as a
    tool's fixed start-up cost, which dominates at small sizes. It is fitted only once runs cover CURVATURE_SIZES
    sizes, and the fit is linear until then.

    The tools switch parameter sets at fixed sizes, which may step the cost, so each set has an intercept of its own,
    while sharing the shape fitted from every set's runs, which stands in for that of a set with few runs.
    """

    step: Step

    # The parameter sets, in the order of their intercepts among the coefficients, which end with the slope and, if
    # fitted, the quadratic term, both of the feature less feature_center.
    sets: tuple[str | None, ...]
    coefficients: npt.NDArray[np.float64]
    feature_center: float
    curvature: bool

    # The covariance of the coefficients, as a multiple of the residual variance.
    covariance: npt.NDArray[np.float64]
    residual_variance: float

    # The degrees of freedom left by the fit, and the quantile of Student's t distribution for them that bounds an
    # interval of the confidence wanted.
    dof: int
    t: float

    # The digit counts the runs were made at, each with the set it used, in order of size.
    observed: tuple[SetRange, ...]

    # The most units a run of the step ran: for ECM's start-up, whose runs each ask for one curve, the curves YAFU runs
    # at once, as AVX-ECM runs them in batches.
    units: int

    @classmethod
    def fit(cls, step: Step, runs: Iterable[CostRun]) -> CostFit | None:
        """Fit a step's cost from its runs.

        Returns:
            CostFit | None: The fit, or None if there are too few runs to fit the step with an interval: at least one
                for each parameter set, runs at two sizes or more, and one run more than there are coefficients.
        """
        runs = [run for run in runs if run.step == step]
        sets = sorted({run.parameter_set for run in runs}, key=_set_key)
        feature = COST_FEATURES[step.method]

        sizes = len({run.digits for run in runs})

        if sizes < 2:  # ruff: ignore[magic-value-comparison] (A slope needs two sizes)
            return None

        center = sum(feature(run.log_n) for run in runs) / len(runs)
        costs = np.array([math.log(run.cost) for run in runs], dtype=np.float64)

        # The curvature is fitted where the runs allow it: within the parameter sets, as each has an intercept of its
        # own, they need to cover enough sizes, which a rank-deficient design shows they don't.
        for curvature in dict.fromkeys((sizes >= CURVATURE_SIZES, False)):
            design = np.array(
                [
                    _design_row(sets, feature(run.log_n) - center, run.parameter_set, curvature=curvature)
                    for run in runs
                ],
                dtype=np.float64,
            )
            parameters = len(sets) + 1 + int(curvature)
            dof = len(runs) - parameters

            if dof >= 1 and cast("int", np.linalg.matrix_rank(design)) == parameters:
                break
        else:
            return None

        coefficients: npt.NDArray[np.float64] = np.linalg.lstsq(design, costs)[0]
        residuals = costs - design @ coefficients
        observed = sorted(
            {SetRange(run.parameter_set, run.digits) for run in runs},
            key=lambda x: (x.digits, _set_key(x.parameter_set)),
        )

        return cls(
            step=step,
            sets=tuple(sets),
            coefficients=coefficients,
            feature_center=center,
            curvature=curvature,
            covariance=np.linalg.pinv(design.T @ design),
            residual_variance=float(residuals @ residuals) / dof,
            dof=dof,
            t=float(scipy_stats.t.ppf((1 + CONFIDENCE) / 2, dof)),
            observed=tuple(observed),
            units=max(run.units for run in runs),
        )

    def sets_at(self, digits: int) -> tuple[str | None, ...]:
        """Give the parameter sets that may apply at a size, from those of the nearest sizes with runs.

        A size between two sizes with runs that used the same set is taken to use it too, as is a size beyond all of
        them, which uses the set of the nearest. A size between two sizes with different sets may use either.

        Returns:
            tuple[str | None, ...]: The sets, one or two.
        """
        sizes = [x.digits for x in self.observed]
        index = bisect.bisect_left(sizes, digits)

        if index < len(sizes) and sizes[index] == digits:
            return tuple(dict.fromkeys(x.parameter_set for x in self.observed if x.digits == digits))

        below = self.observed[index - 1].parameter_set if index > 0 else None
        above = self.observed[index].parameter_set if index < len(sizes) else None

        if index == 0:
            return (above,)

        if index == len(sizes) or below == above:
            return (below,)

        return (below, above)

    def estimate(self, digits: int, log_n: float | None = None) -> CostEstimate:
        """Estimate the step's cost at a size, covering every parameter set that may apply there.

        Args:
            digits: The size, in digits, which decides the parameter set.
            log_n: The log of the number, or by default that of the middle of the size.

        Returns:
            CostEstimate: The estimate.
        """
        if log_n is None:
            log_n = (digits - 0.5) * math.log(10)

        estimates = [self._estimate_in_set(log_n, parameter_set) for parameter_set in self.sets_at(digits)]
        result = estimates[0]

        for estimate in estimates[1:]:
            result = result.combined(estimate)

        if not self.observed[0].digits <= digits <= self.observed[-1].digits:
            result = dataclasses.replace(result, extrapolated=True)

        return result

    def _estimate_in_set(self, log_n: float, parameter_set: str | None) -> CostEstimate:
        """Estimate the step's cost at a size, within a parameter set.

        Returns:
            CostEstimate: The estimate.
        """
        feature = COST_FEATURES[self.step.method](log_n) - self.feature_center
        point = np.array(_design_row(self.sets, feature, parameter_set, curvature=self.curvature), dtype=np.float64)
        # The fit is of the log, whose mean is the log of the median cost. Runs' costs are taken to be lognormal, so
        # the mean cost is higher by half their variance in the log.
        log_median = float(point @ self.coefficients)
        log_cost = log_median + self.residual_variance / 2
        leverage = float(point @ self.covariance @ point)
        mean_error = math.sqrt(max(self.residual_variance * leverage, 0.0))

        # A single run varies about the median by the residual variance, on top of the uncertainty of the fit.
        run_error = self.t * math.sqrt(max(self.residual_variance * (1 + leverage), 0.0))

        return CostEstimate(
            log_cost, self.t * mean_error, self.dof, run_interval=(log_median - run_error, log_median + run_error)
        )


def usable_runs(runs: Iterable[CostRun]) -> list[CostRun]:
    """Give the runs whose costs are their steps', and so are fitted.

    A run that stopped early, finding a factor, is left out. A B1 of ECM is fitted by the cost of its tuning runs, each
    a batch of the curves of its level with YAFU's start-up, and only the runs of the batch that the current schedule
    gives the B1 are fitted, as YAFU runs it, so that runs made under an earlier schedule don't mix with them. Those
    are known only once a run of the start-up shows how many curves YAFU runs at once.

    Returns:
        list[CostRun]: The runs.
    """
    runs = [run for run in runs if not run.stopped]
    at_once = max((run.units for run in runs if run.step == ECM_STARTUP), default=None)

    return [run for run in runs if _is_current_batch(run, at_once)]


def fit_costs(runs: Iterable[CostRun], *, tuning: bool = True) -> dict[Step, CostFit]:
    """Fit the cost of every step with enough usable runs.

    Args:
        runs: The runs.
        tuning: Whether they are tuning runs, which are filtered by usable_runs. Of production runs, only those that
            stopped early are left out, and ECM's are fitted by B1 as whole levels.

    Returns:
        dict[Step, CostFit]: The fits, by step.
    """
    runs = usable_runs(runs) if tuning else [run for run in runs if not run.stopped]
    fits: dict[Step, CostFit] = {}

    for step in dict.fromkeys(run.step for run in runs):
        if (fit := CostFit.fit(step, runs)) is not None:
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


def ecm_parts(fits: Mapping[Step, CostFit], b1: int, curves: int, digits: int) -> EcmParts | None:
    """Give the parts of the estimate of running curves of ECM with a B1 in full: a tuning run, and the start-up.

    A tuning run is a batch of up to ECM_BATCH_CURVES of the curves, and YAFU runs as many at once as a run of the
    start-up does, given one, as AVX-ECM runs them in batches, so the curves run as the batch that many times over.

    Returns:
        EcmParts | None: The parts, or None if the start-up or the B1 isn't fitted.
    """
    if (batch := fits.get(Step("ecm", b1))) is None or (startup := fits.get(ECM_STARTUP)) is None:
        return None

    at_once = startup.units
    batches = ecm_run_curves(curves, at_once) / ecm_run_curves(min(curves, ECM_BATCH_CURVES), at_once)

    return EcmParts(batch.estimate(digits), startup.estimate(digits), batches)


def ecm_estimate(fits: Mapping[Step, CostFit], b1: int, curves: int, digits: int) -> CostEstimate | None:
    """Estimate the cost of running curves of ECM with a B1 in full, YAFU's start-up included.

    Returns:
        CostEstimate | None: The estimate, or None if the start-up or the B1 isn't fitted.
    """
    parts = ecm_parts(fits, b1, curves, digits)

    return None if parts is None else parts.total()
