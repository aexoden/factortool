# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Deciding which run tuning makes next, from the costs fitted so far and the plan the model makes with them.

Tuning's target is each size's expected cost: what the model expects factoring a fresh composite of that size to cost
is to be known to within the precision asked for. Each step the plan runs (a pretest, a level of ECM, the final method)
adds the uncertainty of its own cost, as the half-width of the interval of its mean in the log, weighted by its share of
the expected cost, and the shares combine as a root sum of squares. Two things outside the plan could change it, and
count as if they were in it: the next level of ECM beyond those it runs, and every final method that may be the
cheapest. A step with no estimate at a size leaves the size unsettled if its share may matter (Term.matters), and so
does one the model needs a cost for, deferring to the built-in policy without it (FreshPlan.lacking), however small its
share (assess).

The next run is the one that most reduces how far the sizes are from that target per second of a CPU it is predicted to
hold, the runs already being made counted as if done, a run of a step that stops once it finds a factor as the share
of a run it is likely to be usable (Planner.next_run). Before that, a step with no runs at all is probed once, where it
is cheapest, a final method where its first run is short and again a few digits above (_probes). Once no run is worth
making, a level of ECM that production runs as more curves than tuning's batches is run once as production would, a
level a window of B1, to check what the batches predict of it (_checks); a check is reported, not counted toward the
target.
"""

from __future__ import annotations

import dataclasses
import math

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast, get_args, override

from factortool.constants import DEFAULT_TARGET_DURATION, ECM_CURVES, ECM_MIN_LEVEL, FINAL_METHOD_NAMES
from factortool.costs import (
    ECM_B1_EXPONENT_SD,
    ECM_B1_WINDOW,
    ECM_BATCH_CURVES,
    ECM_NOISE_SHARE,
    NEAR_DIGITS,
    NOISE_PRIOR_RUNS,
    CostEstimate,
    CostFit,
    EcmFit,
    EcmLevelFit,
    Step,
    ecm_at_once,
    ecm_run_curves,
    law_slope,
    noise_sd,
    slope_sd,
    t_quantile,
    usable_runs,
)
from factortool.model import (
    FIRST_ECM_STAGE,
    PROBE_SAFETY,
    SAMPLE_COST_LIMIT,
    STAGES,
    FactoringModel,
    FreshPlan,
    default_ecm_level,
    ecm_batches,
    ecm_max_level,
)
from factortool.progress import ecm_level_reached
from factortool.scaling import (
    CPU_SERIAL_SD,
    CPU_SHARE_METHODS,
    DEFAULT_SERIAL_FRACTION,
    SCALED_METHODS,
    SERIAL_PRIOR_SD,
    ThreadScaling,
    log_overhead_slope,
    share_observation_precision,
)
from factortool.util import format_count

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from factortool.config import Config
    from factortool.costs import CostRun, Engines, StepFit

TuneMethod = Literal["tf", "rho", "pm1", "ecm", "siqs", "nfs_yafu", "nfs_cado"]

TUNE_METHODS: tuple[TuneMethod, ...] = get_args(TuneMethod)

PRETESTS: tuple[TuneMethod, ...] = ("tf", "rho", "pm1")

FINAL_METHODS: tuple[str, ...] = tuple(FINAL_METHOD_NAMES)

METHOD_NAMES: dict[str, str] = {
    "tf": "TF",
    "rho": "Rho",
    "pm1": "P-1",
    "ecm": "ECM",
    **FINAL_METHOD_NAMES,
}

# The ECM level each B1 of the schedule belongs to.
ECM_LEVELS: dict[int, int] = {b1: level for level, (_, b1) in ECM_CURVES.items()}

# How close a size's expected cost must be known, as a share of it, unless tuning is asked for another precision.
DEFAULT_PRECISION = 0.1

# The smallest size tuned, and the default start of the range: below it every step takes next to no time.
MIN_TUNE_DIGITS = 20

# A term with no estimate whose share of the cost, times MAX_HALF_WIDTH, is within this share of the precision can't
# keep its size from settling: it is counted at MAX_HALF_WIDTH, as if known that roughly. Where the terms counted are
# known less closely than the precision, those whose parts are within this share of it aren't named as why.
NEGLIGIBLE_SHARE = 0.1

# The half-width, in the log, taken for a step with no estimate at a size: a cost known only to within ten times more or
# less, which no estimate from runs near the size is as wide as.
MAX_HALF_WIDTH = math.log(10)

# The most runs a forecast lists, beyond which it stops.
MAX_FORECAST_RUNS = 10_000

# A rough cost of each step, only to bound and size the first run of a step with no runs, which has no estimate: the
# seconds a run takes on one thread at ROUGH_DIGITS, and the growth of its log per digit, of the order of recorded runs.
# A run of ECM costs ROUGH_ECM_FIXED_SECONDS and ROUGH_CURVE_SECONDS times B1 a curve. They never decide whether a step
# is worth measuring, only where its first run is short enough to make (_Assessor.plan_final_probes).
ROUGH_DIGITS = 60
ROUGH_COSTS: dict[str, tuple[float, float]] = {
    "tf": (0.005, 0.0),
    "rho": (0.2, 0.0),
    "pm1": (0.05, 0.0),
    "siqs": (2.0, 0.18),
    "nfs_cado": (30.0, 0.09),
    "nfs_yafu": (40.0, 0.09),
}
ROUGH_ECM_FIXED_SECONDS = 0.035
ROUGH_CURVE_SECONDS = 1.5e-6


# The least CPU time a run is taken to cost when choosing runs, for starting it and refitting after it, so that a run
# of a few milliseconds isn't chosen for the least gain.
RUN_OVERHEAD = 1.0

# A term is given up on, as more runs won't settle it, once this many refits in a row after runs at its size and B1
# haven't narrowed it below the narrowest it has been by STALL_NARROWING. A noisy run can widen an interval, as it
# raises the noise estimated, and a term near the precision narrows by only a little a run, so a few in a row happen
# on terms that more runs do settle: in simulation, four gave up on such terms.
STALL_REFITS = 8
STALL_NARROWING = 0.01

# The least weight a run has in a term's fit for the run to be aimed at it: within about three digits, and for ECM, a
# level or two.
STALL_AIM = 0.5

# A run as a term's fit takes it: its weight, its distance from the term in digits and in the log of B1, how fast the
# log of its cost grows with the serial share at its threads (scaling.log_overhead_slope), zero for a step that doesn't
# scale with threads, and the precision, in units of the term's noise, with which its CPU time observes the share
# (CostRun.serial), zero where it doesn't.
type _Run = tuple[float, float, float, float, float]

# Runs alike as a term's fit takes them (_Run), and how many there are, perhaps a share of a group's.
type _Runs = tuple[_Run, float]

# The least reduction of the target a run must bring to be made, below which it is rounding.
_MIN_GAIN = 1e-12

# The most runs of one sample a term is found to need (Planner.need).
MAX_REPEATS = 1024


def rough_cost(step: Step, digits: int, curves: int = 1) -> float:
    """Give a step's rough cost on one thread at a size (ROUGH_COSTS), for a step with no runs.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    if step.method == "ecm":
        return ROUGH_ECM_FIXED_SECONDS + curves * ROUGH_CURVE_SECONDS * (step.b1 or 0)

    cost, growth = ROUGH_COSTS[step.method]

    return cost * math.exp(growth * (digits - ROUGH_DIGITS))


def ecm_step(level: int) -> Step:
    """Give the step of a level of ECM, whose runs are of its B1.

    Returns:
        Step: The step.
    """
    return Step("ecm", ECM_CURVES[level][1])


def step_name(step: Step) -> str:
    """Name a step, giving ECM's level.

    Returns:
        str: The name.
    """
    if step.b1 is None:
        return METHOD_NAMES[step.method]

    level = ECM_LEVELS.get(step.b1)

    return f"ECM t{level}" if level is not None else f"ECM B1={step.b1}"


def _tricube(distance: float, reach: float) -> float:
    """Give the tricube weight of a distance as a share of a reach, zero at or beyond it.

    Returns:
        float: The weight.
    """
    u = abs(distance) / reach

    return (1 - u**3) ** 3 if u < 1 else 0.0


def _size_weight(digits: int, other: int) -> float:
    """Give the weight a run at one size has in an estimate at another, as a fit's window gives it (costs.CostFit).

    Returns:
        float: The weight, zero beyond NEAR_DIGITS.
    """
    return _tricube(digits - other, NEAR_DIGITS + 1) if abs(digits - other) <= NEAR_DIGITS else 0.0


def _t(dof: float) -> float:
    """Give Student's t quantile for an interval, the degrees of freedom rounded to a tenth so that few are computed.

    Returns:
        float: The quantile.
    """
    return t_quantile(round(min(max(dof, 1.0), 1000.0), 1))


@dataclass(frozen=True)
class Sample:
    """A run for tuning to make: a step at a size on some threads, and for ECM, the level whose curves it runs.

    A run of a level runs a small or a large batch of its curves (ecm_batches), and a check its curves as factortool
    would run them at the size (check_curves).
    """

    step: Step
    digits: int
    threads: int = 1
    level: int | None = None
    check_curves: int | None = None
    large: bool = False

    @property
    def curves(self) -> int:
        """The curves a run of ECM asks for: a check's or a batch of its level's, and one for any other step."""
        if self.check_curves is not None:
            return self.check_curves

        return 1 if self.level is None else ecm_batches(self.level)[self.large]

    @override
    def __str__(self) -> str:
        """Describe the sample for the log.

        Returns:
            str: The description.
        """
        name = METHOD_NAMES[self.step.method]

        if self.level is not None:
            b1 = ECM_CURVES[self.level][1]
            check = " check" if self.check_curves is not None else ""
            name = f"{name} t{self.level}{check} ({format_count(self.curves, 'curve')} of B1 = {b1})"

        threads = f" on {format_count(self.threads, 'thread')}" if self.threads > 1 else ""

        return f"{name} at {self.digits} digits{threads}"


@dataclass(frozen=True)
class Setup:
    """What a tuning session measures: its sizes, the methods it may run, its CPUs and the precision asked for."""

    min_digits: int
    max_digits: int
    methods: frozenset[str]
    cpus: int
    precision: float = DEFAULT_PRECISION

    # The sizes within the range that are assessed, if not all of them, as production assesses only its batch's.
    only: frozenset[int] | None = None

    @property
    def log_precision(self) -> float:
        """The precision as a half-width in the log, as the terms' half-widths are."""
        return math.log1p(self.precision)

    @property
    def sizes(self) -> tuple[int, ...]:
        """The sizes tuned."""
        return tuple(d for d in range(self.min_digits, self.max_digits + 1) if self.only is None or d in self.only)


type UnsettledKind = Literal[
    "no_runs",
    "too_wide",
    "always_split",
    "too_noisy",
    "unmeasurable",
    "excluded",
    "first_run_too_long",
    "cofactors",
    "time_limit",
]


# What a reason for a size not being settled does to production's plan there: policy, factortool lacks the step's cost,
# so its built-in policy decides there (from the point the step is weighed); unchosen, a final method with no cost
# there, which factortool therefore never weighs against those it has costs for; ecm_depth, the level of ECM beyond
# those planned has no cost, so the plan stops before it; precision, the plan is from measured costs, known less closely
# than the precision asked for.
type UnsettledEffect = Literal["policy", "unchosen", "ecm_depth", "precision"]

# Why no run tuning may make narrows a step (Unsettled.detail): engines, factortool plans a level of ECM with other
# engines than tuning's runs had; model, factortool has no cost for it though tuning has an estimate; given_up, the runs
# made for it gave it no estimate, and tuning gave up on it (StallGuard).
type UnmeasurableDetail = Literal["engines", "model", "given_up"]


@dataclass(frozen=True)
class Unsettled:
    """Why a size isn't settled: the kind of reason, the step it is about, and the numbers that say how far off it is.

    The kinds are: no_runs, the step has no runs near the size; too_wide, more runs are needed, as its interval is
    half_width wide (in the log); always_split, the step's runs there find the factor, so its cost can't be measured,
    yet the model needs it; too_noisy, runs aimed at it didn't narrow it, its runs varying by spread (in the log);
    unmeasurable, no run tuning may make gives it what the model needs, for the
    reason detail gives, if any; excluded, its method isn't among those tuned; first_run_too_long, its method's first
    run, at digits, would take about seconds, the method being eligible from eligible_from; cofactors, the cofactors a
    stage may leave, up to digits, have no final method's cost, so the built-in policy decides; time_limit, tuning
    stopped at its time limit. The effect is what it does to production's plan at the size (UnsettledEffect). The report
    words them (tune.report).
    """

    kind: UnsettledKind
    step: str
    half_width: float | None = None
    spread: float | None = None
    seconds: float | None = None
    digits: int | None = None
    detail: UnmeasurableDetail | None = None
    effect: UnsettledEffect = "precision"
    eligible_from: int | None = None


# What tuning leaves unmeasured beyond the sizes' reasons (PlanNote).
type PlanNoteKind = Literal["first_run_too_long", "growth_run_too_long", "above_range"]


@dataclass(frozen=True)
class PlanNote:
    """A final method tuning leaves unmeasured, or measures only in part, and why.

    The kinds are: first_run_too_long, the method has no runs, and its first run, at digits, would take about seconds,
    too long to make, the method being eligible from eligible_from (which may be below the range); growth_run_too_long,
    it has runs only at measured digits, and the run at digits that would measure how its cost grows would take about
    seconds; above_range, it has runs only at measured digits, above the range, so how its cost grows is assumed, digits
    being those runs' size too. The report words them (tune.report).
    """

    kind: PlanNoteKind
    step: str
    digits: int
    seconds: float | None = None
    measured: int | None = None
    eligible_from: int | None = None


@dataclass(frozen=True)
class Term:
    """A step's part in the uncertainty of a size's expected cost.

    Its weight is its share of the expected cost, and its half-width that of the interval of its cost's mean, in the
    log, or MAX_HALF_WIDTH where it has no estimate. The runs of its step (for a level of ECM, of ECM near its B1)
    narrow it.
    """

    digits: int
    step: Step
    label: str
    weight: float
    half_width: float
    dof: float
    known: bool

    # The step's predicted cost at the size, in seconds of a CPU (of a final method, on the threads tuning measures it
    # on), from its estimate or a projection, or None where it has no runs at all; and what the term stands for: a step
    # the plan runs, the next level of ECM beyond those, or a final method.
    cost: float | None = None
    role: Literal["plan", "next", "final"] = "plan"

    # The runs near the size its estimate is from, as its fit takes them, those alike together (_Runs).
    window: tuple[_Runs, ...] = ()

    # The precisions of the priors of the fit's slopes in size and in the log of B1, in units of its runs' noise, and
    # that noise, in the log: the one its fit found near the size, or without an estimate there, the method's.
    slope_precision: tuple[float, float] = (1.0, 1.0)
    noise: float = 0.1

    # For a final method, the threads its cost is on, and the serial share its fit has at the size, about which the
    # fit's term for the share is taken as linear; None for a step that doesn't scale with threads.
    threads: int = 1
    serial: float | None = None

    # How far the share each run's CPU time implies strays, as its fit found (ThreadScaling.observation_sd).
    observation_sd: float = CPU_SERIAL_SD

    # Whether the model defers to the built-in policy at the size for lack of the step's cost, so that, with no
    # estimate, it keeps the size from settling however small its share (FreshPlan.lacking).
    needed: bool = False

    def matters(self, precision: float) -> bool:
        """Whether, with no estimate, the term keeps its size from settling, the precision given in the log.

        It does if the model needs its cost, or its step has no runs at all, so its share isn't known, or its share
        times MAX_HALF_WIDTH is more than NEGLIGIBLE_SHARE of the precision; a term that doesn't is counted at
        MAX_HALF_WIDTH, as if known that roughly.

        Returns:
            bool: True if it does.
        """
        return self.needed or self.cost is None or self.weight * MAX_HALF_WIDTH > NEGLIGIBLE_SHARE * precision

    @property
    def thread_slope(self) -> float:
        """How fast the log of its cost grows with the serial share on its threads, zero if it doesn't scale."""
        return 0.0 if self.serial is None else log_overhead_slope(self.serial, self.threads)

    @property
    def serial_precision(self) -> float:
        """The precision of the serial share's prior (SERIAL_PRIOR_SD), in units of its runs' noise, or zero."""
        return 0.0 if self.serial is None else (self.noise / SERIAL_PRIOR_SD) ** 2

    def run_slope(self, threads: int) -> float:
        """Give how fast the log of a run's cost on some threads grows with the term's serial share (_Run).

        Returns:
            float: The rate, zero for a step that doesn't scale with threads.
        """
        return 0.0 if self.serial is None else log_overhead_slope(self.serial, threads)

    def run_observes(self, threads: int) -> float:
        """Give the precision with which a run's CPU time on some threads observes the term's serial share (_Run).

        Runs shorter than CONTENDED_MIN_TIME don't, as costs.py takes them, which this doesn't foresee: where a final
        method's runs are that short, its job is on one thread, and the share plays no part in its term.

        Returns:
            float: The precision in units of the term's noise, zero where the run's CPU time doesn't show the share.
        """
        if self.serial is None or self.step.method not in CPU_SHARE_METHODS or threads <= 1:
            return 0.0

        return share_observation_precision(self.noise, self.observation_sd)


@dataclass(frozen=True)
class Candidate:
    """A run tuning may make, with how long it is predicted to take, in seconds, where that can be told.

    The time expected is the estimate's, and the longest the high end of a single run's interval where the estimate is
    from runs near the size, or else the estimate itself, projected there. A probe is the first run of a step with no
    runs, and a check runs a level of ECM as factortool would, to compare its cost with the estimate (_checks).
    """

    sample: Sample
    kind: Literal["probe", "run", "check"]
    wall: float | None
    longest: float | None

    # The chance the run is usable, as it doesn't find the factor and stop early (FactoringModel.usable).
    usable: float = 1.0

    # For a final method's probe, its predicted cost on one thread, in seconds of a CPU, from which its time on any
    # threads follows.
    rough: float | None = None

    # For a check, what every run but the checks predicts of it (held_out_estimate), to judge it by as it ends.
    held_out: HeldOutEstimate | None = None

    # Whether its time is projected from runs at other sizes, none being near its own, and so may be far off: from a
    # step's smallest sizes, where its startup dominates, by orders of magnitude.
    projected: bool = False

    @property
    def cost(self) -> float | None:
        """The seconds of a CPU its job is predicted to hold its CPUs for."""
        return None if self.wall is None else self.wall * self.sample.threads


@dataclass(frozen=True)
class SizeSummary:
    """What is planned for a fresh composite of a size, and how closely its expected cost is known."""

    digits: int
    pretests: tuple[str, ...]

    # The highest level of ECM the plan runs, or zero for none.
    ecm_level: int

    final_method: str

    # The threads tuning measures the final method on, and those production gives it, which may be more.
    threads: int
    production_threads: int

    # The expected cost, or None where the built-in policy decides.
    cost: float | None

    # The interval of the expected cost, as a share of it (infinite where a step has no estimate), and what keeps it
    # from the precision asked for.
    uncertainty: float
    reasons: tuple[Unsettled, ...]

    # The cost of a composite of the size whose planned steps all find nothing: each stage's and the final method's, on
    # the threads it is measured on, from its estimate, or with none near the size its projection, or with no runs at
    # all its rough cost. It is what production budgets its exploring by (explore.explorer_for), and where every part
    # of it is estimated near the size, sizes a first batch by (unsplit_cost).
    unsplit: float = 0.0

    # The levels of ECM the plan runs, in order, as it may skip some below and between them.
    ecm_levels: tuple[int, ...] = ()

    @property
    def settled(self) -> bool:
        """Whether the expected cost is known closely enough."""
        return not self.reasons


@dataclass(frozen=True)
class HeldOutEstimate:
    """What every run of ECM but the checks predicts of a check: the mean and the interval a single run's cost lies in.

    Both are in seconds of a CPU, and None where no runs but the checks are near it.
    """

    estimate: float | None = None
    interval: tuple[float, float] | None = None


@dataclass(frozen=True)
class CheckResult:
    """A check of ECM's estimate made (_checks), beside the estimate of every run but the checks (check_results).

    The estimate is held out from the checks, of every run but them (tuning's batches and any of factortool's own runs),
    so that each is judged against what those predict of a run as factortool makes it, not a fit it is part of.
    """

    b1: int
    digits: int
    curves: int

    # The check's cost, and the estimate's mean and the interval a single run's cost lies in with 95% confidence, in
    # seconds of a CPU, or None where no runs but the checks are near it.
    actual: float
    estimate: float | None
    interval: tuple[float, float] | None

    @property
    def level(self) -> int | None:
        """The level of the schedule the check's B1 is of, if any."""
        return ECM_LEVELS.get(self.b1)

    @property
    def ratio(self) -> float | None:
        """The check's cost over the estimate, if any."""
        return None if self.estimate is None else self.actual / self.estimate

    @property
    def within(self) -> bool | None:
        """Whether the check's cost lies within the interval of a run, if any."""
        return None if self.interval is None else self.interval[0] <= self.actual <= self.interval[1]


@dataclass(frozen=True)
class Assessment:
    """How far each size is from tuning's target, and the runs that may bring it closer."""

    setup: Setup
    terms: tuple[Term, ...]
    candidates: tuple[Candidate, ...]
    sizes: tuple[SizeSummary, ...]

    # The final methods tuning isn't running that are eligible in the range with no runs, or chosen at a size, which
    # leave the choice of final method unknown, and what else tuning leaves unmeasured, and why.
    unrun: tuple[str, ...] = ()
    notes: tuple[PlanNote, ...] = ()

    # The chance a run of a step that stops once it finds a factor is usable at a size, where it is below one, for the
    # runs it may make (FactoringModel.usable), and the terms no run it may make narrows, by index.
    usable: Mapping[tuple[Step, int], float] = field(default_factory=dict[tuple[Step, int], float])
    stuck: frozenset[int] = frozenset()

    @property
    def settled(self) -> bool:
        """Whether every size is settled."""
        return all(x.settled for x in self.sizes)


@dataclass(frozen=True)
class _Forecast:
    """A step's predicted cost at a size on some threads, in seconds of a CPU, and the estimate it is from if any."""

    cost: float
    longest: float
    estimate: CostEstimate | None

    # The interval of the mean cost, of the estimate or of the projection, in seconds of a CPU.
    low: float = 0.0
    high: float = math.inf

    # Whether it is projected from the runs at other sizes, none being near (Candidate.projected).
    projected: bool = False


def configured_methods(config: Config) -> tuple[TuneMethod, ...]:
    """Give the methods factortool runs with the configuration, which are tuned unless --methods says otherwise.

    Returns:
        tuple[TuneMethod, ...]: The methods.
    """
    enabled = {"nfs_yafu": config.use_nfs_yafu, "nfs_cado": config.use_nfs_cado}

    return tuple(method for method in TUNE_METHODS if enabled.get(method, True))


class _Assessor:
    """Builds an assessment from a model's fits and plans."""

    def __init__(self, model: FactoringModel, setup: Setup) -> None:
        """Gather what the assessment is built from."""
        self.model: FactoringModel = model
        self.setup: Setup = setup
        self._fits: Mapping[Step, StepFit] = model.fits

        # The fit of ECM's curves, if it has runs, and the fit of those but the checks, which judges the checks.
        self.ecm: EcmFit | None = next((fit.ecm for fit in model.fits.values() if isinstance(fit, EcmLevelFit)), None)
        self.held_out: EcmFit | None = None if self.ecm is None else held_out_fit(self.ecm)
        self._forecasts: dict[tuple[Step, int, int, int], _Forecast | None] = {}
        self._threads: dict[tuple[str, int], int] = {}

        # The sizes at which each final method may be the cheapest, and the largest whose fresh plan runs each level of
        # ECM.
        self.contenders: dict[str, set[int]] = {}
        self.planned_levels: dict[int, tuple[int, int]] = {}

        # The first run of each final method with no runs, or the second of one with runs at one size, where it is to
        # be made; where one couldn't be made, as it would take too long, its size and time; and what tuning leaves
        # unmeasured.
        self.final_probes: dict[str, Candidate] = {}
        self.too_long: dict[str, tuple[int, float, int]] = {}
        self.notes: list[PlanNote] = []

    def has_fit(self, step: Step) -> bool:
        """Whether a step has runs to estimate it from: for a level of ECM, whether ECM has any.

        Returns:
            bool: True if it has.
        """
        return self.ecm is not None if step.method == "ecm" else step in self._fits

    def ecm_sample(self, level: int, digits: int) -> Sample:
        """Give the next run of a level of ECM at a size: a large batch where its B1 has fewer near the size than small.

        Runs of the two counts tell a run's fixed cost from its curves' (ECM_LARGE_BATCH_CURVES), so each window of
        ECM's fit has as many of each as can be. Runs of more curves than a small batch, factortool's included, count as
        large, and the first run is small.

        Returns:
            Sample: The run.
        """
        b1 = ECM_CURVES[level][1]
        large = small = 0

        if self.ecm is not None:
            for runs in self.ecm.runs.values():
                for run in runs:
                    if run.step.b1 == b1 and abs(run.digits - digits) <= NEAR_DIGITS:
                        if run.units > ECM_BATCH_CURVES:
                            large += 1
                        else:
                            small += 1

        return Sample(ecm_step(level), digits, level=level, large=large < small)

    def job_threads(self, method: str, digits: int) -> int:
        """Give the threads production runs a final method on at a size, capped at tuning's CPUs.

        Returns:
            int: The threads.
        """
        key = (method, digits)

        if key not in self._threads:
            self._threads[key] = min(self.setup.cpus, self.model.job_threads([(method, digits)]))

        return self._threads[key]

    def rough_final(self, method: str, digits: int) -> float:
        """Give a final method's rough cost on one thread at a size, for one with no runs.

        Where another final method has an estimate at the size, it is scaled from that by their rough costs' ratio, as
        what differs between machines is common to both.

        Returns:
            float: The cost, in seconds of a CPU.
        """
        rough = rough_cost(Step(method), digits)

        for other in FINAL_METHODS:
            if other != method and (known := self.forecast(Step(other), digits)) is not None and known.estimate:
                return known.cost * rough / rough_cost(Step(other), digits)

        return rough

    def plan_final_probes(self) -> None:
        """Decide where each final method tuning runs is run to measure it before its costs can be compared (_probes).

        Whether a method may be the cheapest is decided only from its own runs (final_contenders), so one with no runs
        is first run wherever it is eligible: at the smallest such size in the range, where it is cheapest, if a first
        run there is short (affordable), or else at the smallest where it is. One with runs at only one size is run
        once more, NEAR_DIGITS above it or at the top of the range if nearer, or the nearest size below that where such
        a run is short, so that its growth is measured before a projection from its runs is trusted. Its threads are
        those its cost would have it run on, as tuning's CPUs allow. Where no run is short enough, a note says so, with
        the time it would take.
        """
        setup = self.setup

        for method in FINAL_METHODS:
            eligible = [d for d in setup.sizes if method in self.model.eligible_final_methods(d)]

            if method not in setup.methods or not eligible:
                continue

            name = METHOD_NAMES[method]
            fit = self._fits.get(Step(method))

            if fit is None:
                if (probe := self._first_short(method, eligible)) is not None:
                    self.final_probes[method] = probe
                    continue

                digits = eligible[0]
                wall = self._probe(method, digits, self.rough_final(method, digits)).wall or 0.0
                lowest = digits

                # Below the range, it may be eligible at smaller sizes, where its first run would be shorter.
                while lowest > 1 and method in self.model.eligible_final_methods(lowest - 1):
                    lowest -= 1

                self.too_long[method] = (digits, wall, lowest)
                self.notes.append(PlanNote("first_run_too_long", name, digits, seconds=wall, eligible_from=lowest))
            elif len(sizes := fit.sizes) == 1:
                (only,) = sizes
                top = min(max(only + NEAR_DIGITS, setup.min_digits), setup.max_digits)
                above = [d for d in reversed(eligible) if only < d <= top]

                if not above:
                    if only > setup.max_digits:
                        self.notes.append(PlanNote("above_range", name, only, measured=only))

                    continue

                if (probe := self._first_short(method, above)) is not None:
                    self.final_probes[method] = probe
                    continue

                wall = self._probe(method, above[0], fit.project(above[0]).cost).wall or 0.0
                self.notes.append(PlanNote("growth_run_too_long", name, above[0], seconds=wall, measured=only))

    def _first_short(self, method: str, sizes: Sequence[int]) -> Candidate | None:
        """Give the run of a final method at the first of some sizes where it is short enough to make, if any (_short).

        A method with no runs is costed by its rough cost (rough_final), and one with some by their projection.

        Returns:
            Candidate | None: The run, a probe.
        """
        fit = self._fits.get(Step(method))

        for digits in sizes:
            cost = self.rough_final(method, digits) if fit is None else fit.project(digits).cost
            probe = self._probe(method, digits, cost)

            if self._short(method, probe):
                return probe

        return None

    def _probe(self, method: str, digits: int, cost: float) -> Candidate:
        """Give a probe of a final method at a size, its single-threaded cost given.

        It runs on the threads its cost would have it run on, as tuning's CPUs allow, and takes at most PROBE_SAFETY
        times its predicted time.

        Returns:
            Candidate: The probe.
        """
        threads = min(self.setup.cpus, self.model.sizing.threads(cost, ThreadScaling()))
        wall = cost * ThreadScaling().wall_factor(threads)

        return Candidate(Sample(Step(method), digits, threads), "probe", wall, PROBE_SAFETY * wall, rough=cost)

    def _short(self, method: str, probe: Candidate) -> bool:
        """Whether a probe of a final method is short enough to make.

        It is if the longest it may take, PROBE_SAFETY times its predicted time, is within the job limit
        (Config.job_limit, or with none, DEFAULT_TARGET_DURATION), or its predicted cost is within SAMPLE_COST_LIMIT
        times the cheapest estimate of another final method near its size, as such a run is then cheap beside the work
        it measures, as a run of a method that may be the cheapest is (final_contenders).

        Returns:
            bool: True if it is.
        """
        digits = probe.sample.digits
        limit = self.model.sizing.job_limit or DEFAULT_TARGET_DURATION

        if probe.longest is not None and probe.longest <= limit:
            return True

        others = [
            forecast.cost
            for other in self.model.eligible_final_methods(digits)
            if other != method
            and (forecast := self.forecast(Step(other), digits, self.job_threads(other, digits))) is not None
            and forecast.estimate is not None
        ]

        return bool(others) and (probe.cost or 0.0) <= SAMPLE_COST_LIMIT * min(others)

    def forecast(self, step: Step, digits: int, threads: int = 1, curves: int = 1) -> _Forecast | None:
        """Predict a step's cost at a size, on some threads, and for ECM, of a run of some curves.

        The estimate is from runs near the size where there are any, and otherwise projected from the nearest size with
        some (CostFit.project, EcmFit.project). A level of ECM with no runs near its B1 at any size takes the cost of a
        curve at the nearest B1 with some, scaled by the B1, as a curve's cost grows about as its B1 does.

        Returns:
            _Forecast | None: The prediction, or None where the step has no runs at all.
        """
        key = (step, digits, threads, curves)

        if key not in self._forecasts:
            self._forecasts[key] = (
                self._ecm_forecast(step.b1 or 0, digits, curves)
                if step.method == "ecm"
                else self._step_forecast(step, digits, threads)
            )

        return self._forecasts[key]

    def _step_forecast(self, step: Step, digits: int, threads: int) -> _Forecast | None:
        """Predict a step's cost other than ECM's curves at a size on some threads (forecast).

        Returns:
            _Forecast | None: The prediction, or None where the step has no runs at all.
        """
        if not isinstance(fit := self._fits.get(step), CostFit):
            return None

        if fit.reaches(digits) and (estimate := fit.estimate(digits, threads=threads)) is not None:
            longest = estimate.cost

            if not estimate.extrapolated and estimate.run_range is not None:
                longest = max(longest, estimate.run_range[1])

            return _Forecast(estimate.cost, longest, estimate, estimate.low, estimate.high)

        projected = fit.project(digits, threads=threads)

        return _Forecast(projected.cost, projected.cost, None, projected.low, projected.high, projected=True)

    def _ecm_forecast(self, b1: int, digits: int, curves: int) -> _Forecast | None:
        """Predict the cost of a run of some curves of ECM with a B1 at a size, its fixed cost included (forecast).

        Returns:
            _Forecast | None: The prediction, or None where ECM has no runs at all.
        """
        if (ecm := self.ecm) is None:
            return None

        if (estimate := ecm.estimate(b1, curves, digits)) is not None:
            total = estimate.total
            longest = total.cost

            if not total.extrapolated and total.run_interval is not None:
                longest = max(longest, math.exp(total.run_interval[1]))

            return _Forecast(total.cost, longest, total, total.low, total.high)

        if ecm.sizes(b1):
            projected = ecm.project(b1, curves, digits)

            total = projected.total

            return _Forecast(total.cost, total.cost, None, total.low, total.high, projected=True)

        # The nearest B1 with runs, by its log, of the schedule's.
        nearest = min(
            (level_b1 for _, level_b1 in ECM_CURVES.values() if ecm.sizes(level_b1)),
            key=lambda x: (abs(math.log(x / b1)), x),
        )
        reference = ecm.project(nearest, ECM_BATCH_CURVES, digits)
        at_once = ecm_at_once(reference.engines[0])
        curve = max(reference.total.cost - reference.startup, 0.0) / ecm_run_curves(ECM_BATCH_CURVES, at_once)
        cost = reference.startup + ecm_run_curves(curves, at_once) * curve * b1 / nearest

        return _Forecast(cost, cost, None)

    def window(
        self,
        step: Step,
        digits: int,
        noise: float,
        serial: float | None = None,
        observation_sd: float = CPU_SERIAL_SD,
    ) -> list[_Runs]:
        """Give the runs a step's estimate at a size is from, as its fit takes them, those alike together (_Runs).

        The runs of each row a fit takes for several (CostFit.groups_near, EcmFit.groups) are alike, as they share a
        size, threads, and for ECM a B1, but for those of them whose CPU time observes the serial share.

        Args:
            step: The step.
            digits: The size.
            noise: The noise of the runs near the size, in the log, which a run's observation of the serial share is
                measured in.
            serial: The serial share the fit has at the size, for a step that scales with threads.
            observation_sd: How far the share each run's CPU time implies strays (ThreadScaling.observation_sd).

        Returns:
            list[_Runs]: The runs.
        """
        if step.method == "ecm" and self.ecm is not None and step.b1 is not None:
            if (engines := self.ecm.engines_near(step.b1, digits)) is None:
                return []

            runs = self.ecm.groups[engines]
            index, weights = runs.near(math.log(step.b1), digits, NEAR_DIGITS)
            log_b1s = cast("list[float]", runs.log_b1.tolist())
            counts = cast("list[float]", runs.count.tolist())

            return [
                ((weight, runs.digits[i] - digits, log_b1s[i] - math.log(step.b1), 0.0, 0.0), counts[i])
                for i, weight in zip(
                    cast("list[int]", index.tolist()), cast("list[float]", weights.tolist()), strict=True
                )
            ]

        if not isinstance(fit := self._fits.get(step), CostFit):
            return []

        precision = (
            share_observation_precision(noise, observation_sd)
            if serial is not None and step.method in CPU_SHARE_METHODS
            else 0.0
        )
        window: list[_Runs] = []

        for group in fit.groups_near(digits):
            if (weight := _size_weight(group.digits, digits)) <= 0:
                continue

            slope = 0.0 if serial is None else log_overhead_slope(serial, group.threads)
            observed = group.observed if precision > 0 and group.threads > 1 else 0.0

            if observed > 0:
                window.append(((weight, group.digits - digits, 0.0, slope, precision), observed))

            if group.runs > observed:
                window.append(((weight, group.digits - digits, 0.0, slope, 0.0), group.runs - observed))

        return window

    def slope_prior(self, step: Step, digits: int, fitted: float | None = None) -> tuple[tuple[float, float], float]:
        """Give the precisions of the priors of a step's slopes at a size, in units of its runs' noise, and that noise.

        The slopes are in size and, for ECM, in the log of B1 (costs.ECM_B1_EXPONENT_SD); other steps have no B1. The
        noise is the one the step's fit found near the size, if given, as the fit weighs its priors against it, and
        otherwise the method's (noise_sd).

        Returns:
            tuple[tuple[float, float], float]: The precisions and the noise.
        """
        if step.method == "ecm":
            law = law_slope("ecm", (digits - 0.5) * math.log(10))
            precisions = (
                (ECM_NOISE_SHARE / slope_sd("ecm", law, law)) ** 2,
                (ECM_NOISE_SHARE / ECM_B1_EXPONENT_SD) ** 2,
            )

            return precisions, ECM_NOISE_SHARE

        noise = noise_sd(step.method) if fitted is None else fitted

        if isinstance(fit := self._fits.get(step), CostFit):
            deviation = fit.slope_prior(digits)[1]
        else:
            law = law_slope(step.method, (digits - 0.5) * math.log(10))
            deviation = slope_sd(step.method, law, law)

        return ((noise / deviation) ** 2, 1.0), noise

    def unsplit(self, plan: FreshPlan, digits: int) -> tuple[float, bool]:
        """Give the cost of a fresh composite of a size whose planned steps all find nothing (SizeSummary.unsplit).

        It is each planned stage's cost and the final method's, on the threads production runs it on, each from its
        estimate, or with none near the size its projection, or with no runs at all its rough cost.

        Returns:
            tuple[float, bool]: The cost, in seconds of a CPU, and whether each part of it is from an estimate near the
                size.
        """
        cost, near = 0.0, True

        for planned in plan.stages:
            stage = STAGES[planned.stage]
            curves = 1 if stage.level is None else planned.curves or self.model.planned_work(stage.level, digits).curves
            forecast = self.forecast(stage.step, digits, curves=curves)
            cost += rough_cost(stage.step, digits, curves) if forecast is None else forecast.cost
            near = near and forecast is not None and forecast.estimate is not None

        final = plan.final_method
        forecast = self.forecast(Step(final), digits, self.job_threads(final, digits))
        cost += rough_cost(Step(final), digits) if forecast is None else forecast.cost

        return cost, near and forecast is not None and forecast.estimate is not None

    def term(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (The step, its share and what it is)
        self,
        digits: int,
        step: Step,
        label: str,
        weight: float,
        forecast: _Forecast | None,
        role: Literal["plan", "next", "final"] = "plan",
        threads: int = 1,
    ) -> Term:
        """Give a step's term at a size, narrowed by the runs of the step given, its cost on some threads.

        A final method's term has the serial share its fit has at the size, or with no estimate there the default, so
        that runs on the term's threads narrow what the share leaves unknown of its cost there, as they do in the fit.

        Returns:
            Term: The term.
        """
        estimate = None if forecast is None else forecast.estimate
        precision, noise = self.slope_prior(step, digits, None if estimate is None else estimate.noise)
        cost = None if forecast is None else forecast.cost
        serial: float | None = None
        observation_sd = CPU_SERIAL_SD

        if step.method in SCALED_METHODS:
            scaling = None if estimate is None else estimate.scaling
            serial = DEFAULT_SERIAL_FRACTION if scaling is None else scaling.serial
            observation_sd = CPU_SERIAL_SD if scaling is None else scaling.observation_sd

        if estimate is None:
            return Term(
                digits,
                step,
                label,
                weight,
                MAX_HALF_WIDTH,
                1.0,
                known=False,
                cost=cost,
                role=role,
                slope_precision=precision,
                noise=noise,
                threads=threads,
                serial=serial,
                observation_sd=observation_sd,
            )

        return Term(
            digits,
            step,
            label,
            weight,
            min(estimate.half_width, MAX_HALF_WIDTH),
            estimate.dof,
            known=True,
            cost=cost,
            role=role,
            window=tuple(self.window(step, digits, noise, serial, observation_sd)),
            slope_precision=precision,
            noise=noise,
            threads=threads,
            serial=serial,
            observation_sd=observation_sd,
        )

    def final_contenders(self, digits: int, chosen: str | None = None) -> dict[str, _Forecast]:
        """Find the final methods that may be the cheapest at a size, with their costs on production's threads.

        A method with runs near the size is one if its estimate is within SAMPLE_COST_LIMIT times the cheapest such
        estimate and may be cheaper than that one (_may_be_cheaper). A method projected from runs further away is one
        only on evidence that it may be the cheapest, as its projection's interval is wide however far off it is: where
        its projection is within SAMPLE_COST_LIMIT times the cheapest of the estimates near the size and the built-in
        policy's choice there (default_final), its projection or, with no runs at all, its rough cost, and may be
        cheaper than the cheapest near the size; so the policy's choice is one unless a method measured near the size is
        far cheaper, and is run there, which is never where it is predicted to cost more. A method with no runs at all
        has no cost to compare. The method the model chooses is one wherever it has runs, as its cost is the plan's,
        though the cheapest on tuning's threads may be another. Each is costed on the threads tuning runs it on
        (job_threads), which its target is measured on, as how it scales on more can't be measured.

        Returns:
            dict[str, _Forecast]: The methods' predicted costs.
        """
        forecasts: dict[str, _Forecast] = {}

        for method in self.model.eligible_final_methods(digits):
            threads = self.job_threads(method, digits)

            if (forecast := self.forecast(Step(method), digits, threads)) is not None:
                forecasts[method] = forecast

        if not forecasts:
            return {}

        near = {method: x for method, x in forecasts.items() if x.estimate is not None}
        cheapest = min(near.values(), key=lambda x: x.cost) if near else None
        policy = self.model.default_final(digits)

        if (policy_forecast := forecasts.get(policy)) is not None:
            policy_cost = policy_forecast.cost
        else:
            threads = self.job_threads(policy, digits)
            policy_cost = self.rough_final(policy, digits) * ThreadScaling().overhead(threads)

        near_limit = math.inf if cheapest is None else SAMPLE_COST_LIMIT * cheapest.cost
        far_limit = min(near_limit, SAMPLE_COST_LIMIT * policy_cost)

        def contends(method: str, forecast: _Forecast) -> bool:
            if method == chosen:
                return True

            limit = near_limit if forecast.estimate is not None else far_limit
            return forecast.cost <= limit and (cheapest is None or _may_be_cheaper(forecast, cheapest))

        contenders = {method: x for method, x in forecasts.items() if contends(method, x)}

        for method in contenders:
            self.contenders.setdefault(method, set()).add(digits)

        return contenders


def made_checks(ecm: EcmFit | None, setup: Setup) -> list[CostRun]:
    """Give the checks of ECM's estimates in a fit of ECM (CostRun.ecm_check) made at the sizes a setup tunes.

    Returns:
        list[CostRun]: The runs.
    """
    if ecm is None:
        return []

    sizes = set(setup.sizes)

    return [run for runs in ecm.runs.values() for run in runs if run.ecm_check and run.digits in sizes]


def held_out_fit(ecm: EcmFit) -> EcmFit | None:
    """Fit ECM from every run of a fit but the checks, so that a check is judged by what the other runs predict.

    Returns:
        EcmFit | None: The fit, or None if there are no runs but the checks.
    """
    return EcmFit.fit([run for runs in ecm.runs.values() for run in runs if not run.ecm_check])


def held_out_estimate(  # ruff: ignore[too-many-arguments] (The fit, and the check's run)
    held_out: EcmFit | None,
    b1: int,
    curves: int,
    digits: int,
    *,
    engines: Engines | None = None,
    log_n: float | None = None,
) -> HeldOutEstimate:
    """Give what the runs but the checks (held_out_fit) predict of a check's run.

    Returns:
        HeldOutEstimate: The prediction, empty where no runs but the checks are near the check.
    """
    estimate = None if held_out is None else held_out.estimate(b1, curves, digits, engines, log_n=log_n)

    if estimate is None:
        return HeldOutEstimate()

    return HeldOutEstimate(estimate.total.cost, estimate.total.run_range)


def check_results(runs: Iterable[CostRun], setup: Setup) -> tuple[CheckResult, ...]:
    """Compare each check of ECM's estimates made at the sizes tuned with the estimate of every run but the checks.

    The estimate is of the check's own curves, B1, engines and number, from a fit of ECM (EcmFit) of the runs given,
    those the model is fitted from, the checks left out, so that it is what the other runs (tuning's batches and any of
    factortool's own) predict. Tuning logs each check as it ends by the same rule, from the runs made before it
    (Candidate.held_out), and reports them all by it as it ends, from every run made by then.

    Returns:
        tuple[CheckResult, ...]: The checks, the highest B1 first, then the smallest size.
    """
    usable = usable_runs(runs)
    ecm = EcmFit.fit(usable)

    if not (made := made_checks(ecm, setup)) or ecm is None:
        return ()

    held_out = held_out_fit(ecm)
    results: list[CheckResult] = []

    for run in sorted(made, key=lambda x: (-(x.step.b1 or 0), x.digits)):
        b1 = run.step.b1 or 0
        predicted = held_out_estimate(held_out, b1, run.units, run.digits, engines=run.engines, log_n=run.log_n)
        results.append(CheckResult(b1, run.digits, run.units, run.cost, predicted.estimate, predicted.interval))

    return tuple(results)


def _may_be_cheaper(forecast: _Forecast, cheapest: _Forecast) -> bool:
    """Whether a method's mean cost may be below the cheapest's, by the interval of the ratio of their means.

    The two estimates are from different runs, so the interval of the log of their ratio has a half-width of the root
    sum of squares of theirs, of the method's below its cost and the cheapest's above. Their intervals merely
    overlapping is a far looser test, as it counts both estimates being off by their whole half-widths at once, which is
    far rarer than either, and would have a method measured where it is plainly dearer.

    Returns:
        bool: True if the interval of the ratio reaches one.
    """

    def log_width(low: float, high: float) -> float:
        return math.log(high / low) if 0.0 < low <= high < math.inf else math.inf

    if forecast.cost <= cheapest.cost:
        return True

    below = log_width(forecast.low, forecast.cost)
    above = log_width(cheapest.cost, cheapest.high)

    return math.log(forecast.cost / cheapest.cost) <= math.hypot(below, above)


def _stage_label(stage: int) -> str:
    """Name a stage of the plan.

    Returns:
        str: The name.
    """
    return step_name(STAGES[stage].step)


def _size_terms(  # ruff: ignore[too-many-locals] (The plan's parts, and the term of each)
    assessor: _Assessor, digits: int
) -> tuple[list[Term], SizeSummary]:
    """Give the terms of a size's uncertainty, and what is planned there.

    Each stage the plan runs weighs the chance a composite reaches it, its earlier stages finding nothing, times its
    cost, over the sum of these and the final method's. That leaves out the cofactors a stage's factor leaves, most of
    the expected cost, as trial factoring finds a factor of most composites, but those are composites a little smaller,
    which run the same steps in much the same shares, so the shares of the composite's own steps stand for the whole.
    The next level of ECM, and each final method that may be the cheapest, weigh what they would if they were run
    instead of finishing, or instead of the final method. A step that tuning doesn't run, or that is out of reach at the
    size, is left out, as no run can narrow it. A step whose lack of a cost has the model defer to the built-in policy
    is needed (_needed).

    Returns:
        tuple[list[Term], SizeSummary]: The terms, and the summary.
    """
    model, setup = assessor.model, assessor.setup
    plan: FreshPlan = model.fresh_plan(digits)
    methods = setup.methods
    reached = 1.0
    parts: list[tuple[Step, str, float, _Forecast | None]] = []
    last_ecm = ECM_MIN_LEVEL - 1
    ecm_levels: list[int] = []

    for planned in plan.stages:
        stage = STAGES[planned.stage]
        step = stage.step

        curves = 1 if stage.level is None else planned.curves or model.planned_work(stage.level, digits).curves

        if stage.level is not None:
            last_ecm = max(last_ecm, stage.level)
            ecm_levels.append(stage.level)
            assessor.planned_levels[stage.level] = max(
                assessor.planned_levels.get(stage.level, (0, 0)), (digits, curves)
            )

        forecast = assessor.forecast(step, digits, curves=curves)
        parts.append((step, _stage_label(planned.stage), reached, forecast))

        reached *= 1 - planned.chance

    final = plan.final_method
    contenders = assessor.final_contenders(digits, final)
    final_threads = assessor.job_threads(final, digits)
    final_forecast = contenders.get(final) or assessor.forecast(Step(final), digits, final_threads)
    planned_total = sum(share * forecast.cost for _, _, share, forecast in parts if forecast is not None)
    total = planned_total + (0.0 if final_forecast is None else reached * final_forecast.cost)
    unsplit, _ = assessor.unsplit(plan, digits)
    total = total if total > 0 else 1.0
    terms: list[Term] = []

    for step, label, share, forecast in parts:
        if step.method not in methods or digits <= model.reach(step):
            continue

        weight = 0.0 if forecast is None else share * forecast.cost / total
        terms.append(assessor.term(digits, step, label, weight, forecast))

    # The next level is the first the plan's work leaves short of its t-level, as its rounded curves may reach past
    # the last it runs.
    next_level = max(last_ecm, ecm_level_reached(plan.ecm_work)) + 1

    if (
        "ecm" in methods
        and ECM_MIN_LEVEL <= next_level <= ecm_max_level(digits)
        and digits > model.reach(step := ecm_step(next_level))
    ):
        curves = model.planned_work(next_level, digits, model.curves_after(plan, next_level, digits)).curves
        forecast = assessor.forecast(step, digits, curves=curves)
        weight = 0.0 if forecast is None else reached * forecast.cost / total
        terms.append(assessor.term(digits, step, f"{step_name(step)} (the next level)", weight, forecast, "next"))

    final_weight = 0.0 if final_forecast is None else reached * final_forecast.cost / total
    terms.extend(_final_terms(assessor, digits, final, contenders, (reached / total, final_weight)))

    # The final method chosen, which tuning doesn't run, leaves the size unknown, and if the model lacks its cost, has
    # the built-in policy decide there.
    effect: UnsettledEffect = "policy" if Step(final) in plan.lacking else "precision"
    reasons = [Unsettled("excluded", METHOD_NAMES[final], effect=effect)] if final not in methods else []
    reasons.extend(x for x in _needed(assessor, plan, digits, terms) if x not in reasons)

    pretests = tuple(METHOD_NAMES[STAGES[x.stage].method] for x in plan.stages if x.stage < FIRST_ECM_STAGE)
    level = last_ecm if last_ecm >= ECM_MIN_LEVEL else 0
    production = model.job_threads([(final, digits)])
    outline = SizeSummary(
        digits,
        pretests,
        level,
        final,
        final_threads,
        production,
        plan.cost,
        0.0,
        tuple(reasons),
        unsplit,
        tuple(ecm_levels),
    )

    return terms, _summary(setup, terms, outline)


def _needed(assessor: _Assessor, plan: FreshPlan, digits: int, terms: list[Term]) -> list[Unsettled]:
    """Mark the terms of the steps whose lack of a cost has the model defer to the built-in policy at a size as needed.

    Such a term keeps the size from settling until the step has a cost there, as the model's own decisions are what
    tuning measures, and as one with no estimate weighs at least the precision (PlanState), runs are chosen for it. A
    term tuning has an estimate for though the model lacks a cost, as the model plans a level of ECM with engines
    tuning's runs didn't have, isn't needed, as runs won't give it one, which is then why the size can't settle. A step
    with no term is added as one, unless its method isn't tuned, or it is out of reach at the size, or a final method
    whose first run would take too long, which is then why. Where the model decides by the built-in policy as cofactors
    have no final method's cost, as below the sizes measured, that is why, and no run in the range is made for it.

    Returns:
        list[Unsettled]: Why the size can't settle, beyond its terms.
    """
    setup = assessor.setup
    reasons: list[Unsettled] = []
    excluded: list[str] = []

    for step in plan.lacking:
        name = step_name(step)
        final = step.method in FINAL_METHODS
        matched = [i for i, x in enumerate(terms) if x.label == name and x.role != "next"]

        if final and step.method in assessor.too_long and step.method in setup.methods:
            first, seconds, lowest = assessor.too_long[step.method]
            reasons.append(
                Unsettled(
                    "first_run_too_long", name, seconds=seconds, digits=first, effect="policy", eligible_from=lowest
                )
            )

        if any(terms[i].known for i in matched):
            detail: UnmeasurableDetail = "engines" if step.method == "ecm" else "model"
            reasons.append(Unsettled("unmeasurable", name, detail=detail, effect="policy"))
        elif matched:
            # A step the model lacks a cost for, whose terms have no estimate, needs runs to have one.
            for i in matched:
                terms[i] = dataclasses.replace(
                    terms[i], needed=True, known=False, half_width=MAX_HALF_WIDTH, dof=1.0, window=()
                )
        elif step.method not in setup.methods:
            excluded.append(name)
        elif not final and digits <= assessor.model.reach(step):
            reasons.append(Unsettled("always_split", name, effect="policy"))
        elif not (final and step.method in assessor.too_long):
            role: Literal["plan", "final"] = "final" if final else "plan"
            threads = assessor.job_threads(step.method, digits) if final else 1
            terms.append(dataclasses.replace(assessor.term(digits, step, name, 0.0, None, role, threads), needed=True))

    if plan.cofactors:
        reasons.append(Unsettled("cofactors", "Cofactors", digits=plan.cofactors, effect="policy"))

    return [*(Unsettled("excluded", x, effect="policy") for x in collapse_levels(excluded)), *reasons]


def _final_terms(
    assessor: _Assessor,
    digits: int,
    final: str,
    contenders: Mapping[str, _Forecast],
    shares: tuple[float, float],
) -> list[Term]:
    """Give the final methods' terms at a size.

    Each that may be the cheapest weighs what it would in place of the one chosen (shares: the chance of reaching the
    final method over the plan's cost), but no more than that one does (shares: its weight), as it matters only as much
    as the choice it could change. One with no runs is a term with no estimate where it is chosen, or is to be probed.

    Returns:
        list[Term]: The terms.
    """
    model, setup = assessor.model, assessor.setup
    scale, final_weight = shares
    terms: list[Term] = []

    for method in FINAL_METHODS:
        if method not in setup.methods or method not in model.eligible_final_methods(digits):
            continue

        threads = assessor.job_threads(method, digits)

        if method in contenders:
            forecast = contenders[method]
            weight = scale * forecast.cost
            weight = weight if method == final else min(weight, final_weight)
            terms.append(assessor.term(digits, Step(method), METHOD_NAMES[method], weight, forecast, "final", threads))
        elif not assessor.has_fit(Step(method)) and (method == final or method in assessor.final_probes):
            terms.append(assessor.term(digits, Step(method), METHOD_NAMES[method], 0.0, None, "final", threads))

    return terms


def _summary(setup: Setup, terms: Sequence[Term], planned: SizeSummary) -> SizeSummary:
    """Summarize a size: what is planned, how closely its expected cost is known, and what keeps it from settling.

    A term with no estimate keeps it from settling if it matters (Term.matters), and otherwise counts at
    MAX_HALF_WIDTH, as if known that roughly.

    Returns:
        SizeSummary: The summary.
    """
    named = {x.step for x in planned.reasons}
    unknown, wide, spread = blocking_terms(terms, setup.log_precision)
    unknown = [term for term in unknown if term.label not in named]
    reasons = list(planned.reasons)
    effects: dict[UnsettledEffect, None] = {_term_effect(term, planned.final_method): None for term in unknown}

    for effect in effects:
        labels = [term.label for term in unknown if _term_effect(term, planned.final_method) == effect]
        reasons.extend(Unsettled("no_runs", label, effect=effect) for label in collapse_levels(labels))

    reasons.extend(Unsettled("too_wide", term.label, term.half_width) for term in wide)

    return dataclasses.replace(
        planned,
        uncertainty=math.inf if unknown or planned.reasons else math.expm1(spread),
        reasons=tuple(reasons),
    )


def blocking_terms(terms: Iterable[Term], precision: float) -> tuple[list[Term], list[Term], float]:
    """Give which of a size's terms keep it from settling, the precision given in the log.

    A term with no estimate does if it matters (Term.matters). The others are counted, one with no estimate at
    MAX_HALF_WIDTH, as if known that roughly, and where the root sum of squares of their parts (weight times
    half-width), the spread, is beyond the precision, each whose part is over NEGLIGIBLE_SHARE of the precision does.

    Returns:
        tuple[list[Term], list[Term], float]: The terms with no estimate that matter, the counted terms that take the
            spread beyond the precision, the largest part first, and the spread.
    """
    terms = list(terms)
    unknown = [x for x in terms if not x.known and x.matters(precision)]
    counted = [x for x in terms if x.known or not x.matters(precision)]
    spread = math.sqrt(sum((x.weight * x.half_width) ** 2 for x in counted))
    wide = (
        sorted(
            (x for x in counted if x.weight * x.half_width > NEGLIGIBLE_SHARE * precision),
            key=lambda x: -x.weight * x.half_width,
        )
        if spread > precision
        else []
    )

    return unknown, wide, spread


def _term_effect(term: Term, final: str) -> UnsettledEffect:
    """Give what a term with no estimate near its size does to production's plan there (UnsettledEffect).

    A step the plan runs, or the final method chosen, has the built-in policy decide (FreshPlan.lacking), the next
    level of ECM stops the plan before it, and another final method is never weighed against those with costs.

    Returns:
        UnsettledEffect: The effect.
    """
    if term.needed or term.role == "plan" or (term.role == "final" and term.step == Step(final)):
        return "policy"

    return "ecm_depth" if term.role == "next" else "unchosen"


def collapse_levels(labels: Iterable[str]) -> list[str]:
    """Join the labels of consecutive levels of ECM into one, "ECM t2-t36", keeping the others as they are.

    Returns:
        list[str]: The labels.
    """
    joined: list[str] = []
    run: list[int] = []

    def flush() -> None:
        if run:
            joined.append(f"ECM t{run[0]}" if len(run) == 1 else f"ECM t{run[0]}\u2013t{run[-1]}")
            run.clear()

    for label in labels:
        level = int(label[5:]) if label.startswith("ECM t") and label[5:].isdigit() else None

        if level is not None and (not run or level == run[-1] + 1):
            run.append(level)
            continue

        flush()

        if level is not None:
            run.append(level)
        else:
            joined.append(label)

    flush()

    return joined


def _probes(assessor: _Assessor) -> list[Candidate]:
    """Give the first run of each step tuning runs that has no runs at all, where it is cheapest.

    A pretest and ECM are probed at the smallest size within reach, ECM at the level the built-in
    policy runs to there, and a final method as _Assessor.plan_final_probes decides. Each is predicted to take its
    rough cost (ROUGH_COSTS), and at most PROBE_SAFETY times that.

    Returns:
        list[Candidate]: The probes, in the order factortool runs the steps.
    """
    setup = assessor.setup
    probes: list[Sample] = []
    methods = setup.methods

    def first(step: Step) -> int | None:
        return next((d for d in setup.sizes if d > assessor.model.reach(step)), None)

    steps = [Step(x) for x in PRETESTS if x in methods]

    probes.extend(
        Sample(step, digits) for step in steps if not assessor.has_fit(step) and (digits := first(step)) is not None
    )

    if "ecm" in methods and not assessor.has_fit(Step("ecm")):
        level = max(ECM_MIN_LEVEL, default_ecm_level(setup.min_digits))

        if (digits := first(ecm_step(level))) is not None:
            probes.append(Sample(ecm_step(level), digits, level=level))

    rough = [(sample, rough_cost(sample.step, sample.digits, sample.curves)) for sample in probes]

    return [
        *(
            Candidate(sample, "probe", wall, PROBE_SAFETY * wall, assessor.model.usable(sample.step, sample.digits))
            for sample, wall in rough
        ),
        *assessor.final_probes.values(),
    ]


def check_curves(model: FactoringModel, level: int, digits: int, curves: int | None = None) -> int | None:
    """Give the curves a check of a level of ECM at a size asks for, if factortool's run there is larger than a batch.

    factortool runs a fresh composite's level as the curves its plan runs there, those left to reach the level's
    t-level, whole, or where the model divides them into chunks, as those (FactoringModel.ecm_chunks), the first of
    which a check runs. It is larger than tuning's small batch (ecm_batches) if it runs more curves, as YAFU rounds both
    for the engine planned there (ecm_at_once).

    Args:
        model: The model.
        level: The level.
        digits: The size.
        curves: The curves factortool's plan runs at the level, or by default the level's own.

    Returns:
        int | None: The curves, as factortool asks for them, or None if its run is no larger than a small batch.
    """
    curves = model.ecm_chunks(level, digits, ECM_CURVES[level][0] if curves is None else curves)[0]
    at_once = ecm_at_once(model.planned_work(level, digits).stage1_engine)

    return curves if ecm_run_curves(curves, at_once) > ecm_run_curves(ecm_batches(level)[0], at_once) else None


def _checks(assessor: _Assessor) -> list[Candidate]:
    """Give the checks of ECM's estimates due: a run of a level as factortool makes it, to compare with its estimate.

    A level's estimate is from tuning's batches of a few curves near its B1 (ECM_B1_WINDOW), so one check a window
    tests what they predict of factortool's far larger runs there. The levels checked are among those the fresh plans
    of the sizes tuned run, where factortool's run is larger than a batch (check_curves) and, by theory's chance for
    its curves (FactoringModel.ecm_found_chance), no more likely than not to find the factor, as FactoringModel.reach
    has it, so that a check that finds it, and is made again, isn't made without end; each at the largest size whose
    plan runs it: those with a check made already at a size tuned, and then, from the highest down, each not within
    ECM_B1_WINDOW of another. A check is due once its level has an estimate at its size, and once made, isn't due
    again unless the check finds the factor, which leaves its cost unmeasured. Checks narrow the terms as runs do, but
    no term needs them, so none settles or unsettles a size.

    Returns:
        list[Candidate]: The checks due, the highest level first.
    """
    model, setup = assessor.model, assessor.setup

    if "ecm" not in setup.methods:
        return []

    chosen = [math.log(run.step.b1 or 1) for run in made_checks(assessor.ecm, setup)]
    checks: list[Candidate] = []

    for level, (digits, planned) in sorted(assessor.planned_levels.items(), reverse=True):
        step = ecm_step(level)
        log_b1 = math.log(ECM_CURVES[level][1])

        if (
            (curves := check_curves(model, level, digits, planned)) is None
            or 2 * (usable := 1 - model.ecm_found_chance(level, digits, curves)) < 1
            or any(abs(log_b1 - x) < ECM_B1_WINDOW for x in chosen)
        ):
            continue

        chosen.append(log_b1)
        forecast = assessor.forecast(step, digits, curves=curves)

        if forecast is None or forecast.estimate is None:
            continue

        sample = Sample(step, digits, level=level, check_curves=curves)
        held_out = held_out_estimate(assessor.held_out, ECM_CURVES[level][1], curves, digits)
        checks.append(Candidate(sample, "check", forecast.cost, forecast.longest, usable, held_out=held_out))

    return checks


def _runs(assessor: _Assessor, terms: Sequence[Term]) -> list[Candidate]:
    """Give the runs that may narrow a term: of each step a term is narrowed by, at each size it may be run at.

    A final method is run only where it may be the cheapest, on the threads production gives it there, as tuning's CPUs
    allow, and a level of ECM runs a small or a large batch of its curves (_Assessor.ecm_sample).

    Returns:
        list[Candidate]: The runs.
    """
    model, setup = assessor.model, assessor.setup
    candidates: list[Candidate] = []

    for step in dict.fromkeys(term.step for term in terms):
        method = step.method

        if method in FINAL_METHODS:
            sizes = sorted(assessor.contenders.get(method, set()))
        else:
            sizes = [d for d in setup.sizes if d > model.reach(step)]

        for digits in sizes:
            sample: Sample

            if method in FINAL_METHODS:
                if method not in model.eligible_final_methods(digits):
                    continue

                sample = Sample(step, digits, assessor.job_threads(method, digits))
            elif step.b1 is not None:
                level = ECM_LEVELS[step.b1]

                if level > ecm_max_level(digits):
                    continue

                sample = assessor.ecm_sample(level, digits)
            else:
                sample = Sample(step, digits)

            if (forecast := assessor.forecast(step, digits, sample.threads, sample.curves)) is not None:
                threads = sample.threads
                usable = model.usable(step, digits)
                candidates.append(
                    Candidate(
                        sample,
                        "run",
                        forecast.cost / threads,
                        forecast.longest / threads,
                        usable,
                        projected=forecast.projected,
                    )
                )

    return candidates


def unsplit_cost(model: FactoringModel, digits: int, cpus: int) -> float | None:
    """Give the cost of a fresh composite of a size whose planned steps all find nothing, if it is known near the size.

    It is what SizeSummary.unsplit gives, what factoring a composite is expected to cost at most, but only where each of
    its parts is from an estimate near the size.

    Args:
        model: The model, built from the costs fitted so far.
        digits: The size.
        cpus: The most CPUs a final method's job may hold.

    Returns:
        float | None: The cost, in seconds of a CPU, or None where any part of it has no estimate near the size.
    """
    assessor = _Assessor(model, Setup(digits, digits, frozenset(), cpus))
    cost, near = assessor.unsplit(model.fresh_plan(digits), digits)

    return cost if near else None


def assess(model: FactoringModel, setup: Setup) -> Assessment:
    """Assess how far each size tuned is from tuning's target, and the runs that may bring it closer.

    Args:
        model: The model, built from the costs fitted so far, with the configuration production runs with, which
            decides the threads a final method's run has.
        setup: What tuning measures.

    Returns:
        Assessment: The assessment.
    """
    assessor = _Assessor(model, setup)
    assessor.plan_final_probes()
    terms: list[Term] = []
    sizes: list[SizeSummary] = []

    for digits in setup.sizes:
        size_terms, summary = _size_terms(assessor, digits)
        terms.extend(size_terms)
        sizes.append(summary)

    candidates = [
        *_probes(assessor),
        *_runs(assessor, terms),
        # Production assesses only its batch's sizes (Setup.only), and never makes a check.
        *(_checks(assessor) if setup.only is None else []),
    ]
    unrun = sorted(
        {
            method
            for digits in setup.sizes
            for method in model.eligible_final_methods(digits)
            if method not in setup.methods and not assessor.has_fit(Step(method))
        }
        | {x.final_method for x in sizes if x.final_method not in setup.methods}
    )
    usable = {(x.sample.step, x.sample.digits): x.usable for x in candidates if x.usable < 1 and x.kind != "check"}
    # A check is made once, for its own sake, so it isn't counted on to narrow a term.
    stuck = _stuck(terms, [x for x in candidates if x.kind != "check"])

    return Assessment(
        setup,
        tuple(terms),
        tuple(candidates),
        tuple(_unmeasurable(setup, terms, sizes, stuck)),
        tuple(unrun),
        tuple(assessor.notes),
        usable,
        stuck,
    )


def unsettled_reasons(
    assessment: Assessment, blocked: Collection[tuple[int, str]] = (), *, timed_out: bool = False
) -> dict[int, tuple[Unsettled, ...]]:
    """Give why each size isn't settled, as the assessment says, with the terms given up on and the time limit.

    A term given up on (StallGuard), by size and label, is why its size isn't settled where, but for being given up on,
    it would keep it from settling (_given_up); one given up on at a settled size, or that doesn't matter, is no reason.
    Tuning that stopped at its time limit leaves each size it didn't settle for want of runs (no_runs, too_wide) for
    that reason too.

    Returns:
        dict[int, tuple[Unsettled, ...]]: The reasons, by size, for each size that isn't settled.
    """
    given_up = _given_up(assessment, blocked)
    reasons: dict[int, tuple[Unsettled, ...]] = {}

    for summary in assessment.sizes:
        labels = {x.step for x in given_up[summary.digits]}
        own = [x for x in summary.reasons if x.step not in labels]
        unsettled = [*given_up[summary.digits], *own]

        if unsettled and timed_out and any(x.kind in {"no_runs", "too_wide"} for x in own):
            unsettled.append(Unsettled("time_limit", ""))

        if unsettled:
            reasons[summary.digits] = tuple(unsettled)

    return reasons


def _given_up(assessment: Assessment, blocked: Collection[tuple[int, str]]) -> defaultdict[int, list[Unsettled]]:
    """Give why each size isn't settled for the terms given up on (StallGuard), by size and label.

    A term given up on keeps its size from settling where the size isn't settled and the term is among those that do
    (blocking_terms), as _summary names them: one with no estimate is unmeasurable, and one with an estimate too noisy.

    Returns:
        defaultdict[int, list[Unsettled]]: The reasons, by size.
    """
    precision = assessment.setup.log_precision
    given_up: defaultdict[int, list[Unsettled]] = defaultdict(list)
    by_size: defaultdict[int, list[Term]] = defaultdict(list)
    finals = {x.digits: x.final_method for x in assessment.sizes if not x.settled}

    for term in assessment.terms:
        by_size[term.digits].append(term)

    for digits, terms in by_size.items():
        if digits not in finals or not any((digits, x.label) in blocked for x in terms):
            continue

        unknown, wide, _ = blocking_terms(terms, precision)

        for term in terms:
            if (term.digits, term.label) not in blocked:
                continue

            if term.known and term in wide:
                given_up[digits].append(Unsettled("too_noisy", term.label, term.half_width, spread=term.noise))
            elif term in unknown:
                effect = _term_effect(term, finals[digits])
                given_up[digits].append(Unsettled("unmeasurable", term.label, detail="given_up", effect=effect))

    return given_up


def _stuck(terms: Sequence[Term], candidates: Iterable[Candidate]) -> frozenset[int]:
    """Find the terms no run tuning may make narrows: none of their step within NEAR_DIGITS, or for ECM, near its B1.

    A step to be probed isn't stuck anywhere, as its probe gives it a projection at every size.

    Returns:
        frozenset[int]: The terms, by index.
    """
    near: defaultdict[Step, set[int]] = defaultdict(set)
    ecm: defaultdict[int, set[float]] = defaultdict(set)
    probed: set[Step] = set()

    for candidate in candidates:
        sample = candidate.sample

        if candidate.kind == "probe":
            probed.add(sample.step)

        if sample.step.method == "ecm" and sample.step.b1 is not None:
            ecm[sample.digits].add(math.log(sample.step.b1))
        else:
            near[sample.step].add(sample.digits)

    def informed(term: Term) -> bool:
        if term.step in probed:
            return True

        sizes = range(term.digits - NEAR_DIGITS, term.digits + NEAR_DIGITS + 1)

        if term.step.method == "ecm" and term.step.b1 is not None:
            log_b1 = math.log(term.step.b1)
            return any(abs(x - log_b1) < ECM_B1_WINDOW for d in sizes for x in ecm.get(d, ()))

        return any(d in near[term.step] for d in sizes)

    return frozenset(i for i, term in enumerate(terms) if not informed(term))


def _unmeasurable(
    setup: Setup, terms: Sequence[Term], sizes: Iterable[SizeSummary], stuck: Collection[int]
) -> list[SizeSummary]:
    """Say, of each size, which of the terms that keep it from settling (blocking_terms) no run tuning may make narrows.

    Returns:
        list[SizeSummary]: The summaries.
    """
    by_size: defaultdict[int, list[Term]] = defaultdict(list)

    for term in terms:
        by_size[term.digits].append(term)

    stuck_terms = {terms[i] for i in stuck}
    summaries: list[SizeSummary] = []

    for summary in sizes:
        unknown, wide, _ = (
            ([], [], 0.0) if summary.settled else blocking_terms(by_size[summary.digits], setup.log_precision)
        )

        if not (blocking := [x for x in (*unknown, *wide) if x in stuck_terms]):
            summaries.append(summary)
            continue

        labels = {x.label for x in blocking}
        reasons = [x for x in summary.reasons if x.step not in labels or x.kind not in {"no_runs", "too_wide"}]
        effects: dict[str, UnsettledEffect] = {
            x.label: "precision" if x.known else _term_effect(x, summary.final_method) for x in blocking
        }
        reasons.extend(Unsettled("unmeasurable", label, effect=effects[label]) for label in sorted(labels))
        summaries.append(dataclasses.replace(summary, reasons=tuple(reasons)))

    return summaries


class _Moments:
    """A local fit's runs as tuning models them: the log of a cost linear in the distance from the size and B1.

    For a final method, it is linear too in the serial share, about the fit's. Its intercept is the estimate, and its
    variance is that of the fit's, the runs' weights not being precisions: A^-1 B A^-1 at the point estimated, A summing
    w v v' over the runs, B w^2 v v', for v = (1, x, z, g) of a run x digits and z in the log of B1 away, on threads
    whose overhead grows as g with the serial share (_Run), each plus the priors of the slopes and of the share, in
    units of the runs' noise. A run whose CPU time observes the share with precision h adds w h to A's and w^2 h to
    B's entry for the share, as a run of its own would whose cost only the share decides. The point is (1, 0, 0, g)
    for the term's own threads. So it shows how a run would narrow an estimate: runs at the size and B1 narrow it most,
    and runs on one side, as at the end of a range, least; and runs on the term's threads narrow most what the share
    leaves unknown of its cost there where its runs near the size were on others, as the first runs there pin the
    share down, the more so where their CPU time shows it.
    """

    def __init__(
        self,
        window: Iterable[_Runs],
        precisions: tuple[float, float],
        point: float = 0.0,
        serial_precision: float = 0.0,
    ) -> None:
        """Sum a window's runs, the point's thread slope and the share's prior given for a final method."""
        # The sums' entries 00, 01, 02, 03, 11, 12, 13, 22, 23, 33 of the symmetric matrices A and B.
        self.a: list[float] = [0.0, 0.0, 0.0, 0.0, precisions[0], 0.0, 0.0, precisions[1], 0.0, serial_precision]
        self.b: list[float] = list(self.a)
        self.point: float = point

        for run, count in window:
            self.add(run, count)

    def copy(self) -> _Moments:
        """Copy the sums.

        Returns:
            _Moments: The copy.
        """
        other = _Moments((), (0.0, 0.0), self.point)
        other.a, other.b = list(self.a), list(self.b)

        return other

    def add(self, run: _Run, count: float = 1.0) -> None:
        """Add a run, or a share of one, as a run made with that chance of being usable counts in expectation."""
        weight, x, z, g, h = run
        terms = (1.0, x, z, g, x * x, x * z, x * g, z * z, z * g, g * g + h)

        for i, term in enumerate(terms):
            self.a[i] += count * weight * term
            self.b[i] += count * weight * weight * term

    def variance(self) -> float:
        """Give the variance of the estimate at the point, in units of the runs' noise.

        Returns:
            float: The variance, infinite with no runs.
        """
        a = self.a

        if self.point == 0 and a[3] == 0 and a[6] == 0 and a[8] == 0:
            return self._variance3()

        return self._variance4()

    def _variance3(self) -> float:
        """Give the intercept's variance where the serial share plays no part: no run nor the point is on its terms.

        Returns:
            float: The variance, infinite with no runs.
        """
        a = self.a
        a00, a01, a02, a11, a12, a22 = a[0], a[1], a[2], a[4], a[5], a[7]
        cofactors = (a11 * a22 - a12 * a12, a02 * a12 - a01 * a22, a01 * a12 - a02 * a11)
        determinant = a00 * cofactors[0] + a01 * cofactors[1] + a02 * cofactors[2]

        if not determinant > 0 or a00 <= 0:
            return math.inf

        # The first column of A's inverse, from its cofactors, and B's quadratic form in it.
        u = [x / determinant for x in cofactors]
        b = self.b

        return (
            u[0] * u[0] * b[0]
            + u[1] * u[1] * b[4]
            + u[2] * u[2] * b[7]
            + 2 * (u[0] * u[1] * b[1] + u[0] * u[2] * b[2] + u[1] * u[2] * b[5])
        )

    def _variance4(self) -> float:
        """Give the variance at the point with the serial share, solving A u = (1, 0, 0, g) by Cholesky's method.

        Returns:
            float: The variance, infinite with no runs.
        """
        if not self.a[0] > 0:
            return math.inf

        a, b = _square(self.a), _square(self.b)
        lower = [[0.0] * 4 for _ in range(4)]

        for i in range(4):
            for j in range(i + 1):
                total = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))

                if i == j:
                    if not total > 0:
                        return math.inf

                    lower[i][i] = math.sqrt(total)
                else:
                    lower[i][j] = total / lower[j][j]

        # Forward and back substitution for u = A^-1 p, then B's quadratic form in it.
        point = (1.0, 0.0, 0.0, self.point)
        y = [0.0] * 4

        for i in range(4):
            y[i] = (point[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]

        u = [0.0] * 4

        for i in reversed(range(4)):
            u[i] = (y[i] - sum(lower[k][i] * u[k] for k in range(i + 1, 4))) / lower[i][i]

        return sum(u[i] * b[i][j] * u[j] for i in range(4) for j in range(4))


def _square(entries: Sequence[float]) -> list[list[float]]:
    """Give the symmetric 4 by 4 matrix whose upper triangle's entries are given row by row (_Moments).

    Returns:
        list[list[float]]: The matrix.
    """
    rows = [[0.0] * 4 for _ in range(4)]
    index = 0

    for i in range(4):
        for j in range(i, 4):
            rows[i][j] = rows[j][i] = entries[index]
            index += 1

    return rows


class PlanState:
    """The terms of an assessment as runs being made, or about to be, would leave them.

    A run narrows a term it informs as adding it to the term's fit would (_Moments), the half-width scaling with the
    square root of the variance and with the t quantile of the degrees of freedom the run adds, and a run that may find
    the factor, and so not be usable, counts as that share of a run. A term with no estimate takes the half-width of a
    fit of its prior noise once runs inform it, and one with an estimate but no runs near it in its fit adds that fit to
    what its estimate knows. A term with no estimate that doesn't matter (Term.matters) counts at MAX_HALF_WIDTH, as if
    known that roughly, and one that does at least the precision, so that a run for it is chosen if any narrows it; a
    run that may not be usable gives it an estimate only with that chance, its part the expected one (found). A term
    given up on (StallGuard), and one no run tuning may make narrows (Assessment.stuck), counts for nothing, so that its
    size's other terms are narrowed only to the precision, and no run is chosen for it in vain.
    """

    def __init__(self, assessment: Assessment, blocked: Collection[int] = ()) -> None:
        """Take the terms as the assessment gives them, but those given up on."""
        terms = assessment.terms
        self._terms: tuple[Term, ...] = terms
        self._blocked: frozenset[int] = frozenset(blocked) | assessment.stuck
        self._precision: float = assessment.setup.log_precision**2
        self.half_width: list[float] = [x.half_width for x in terms]
        self.dof: list[float] = [x.dof for x in terms]
        self.known: list[bool] = [x.known for x in terms]

        # The chance each term has an estimate once the runs counted end, one for a term counted as known, and the part
        # one with none counts for until it has: at least the precision.
        precision = assessment.setup.log_precision
        self.found: list[float] = [1.0 if x.known or not x.matters(precision) else 0.0 for x in terms]
        self._missing: list[float] = [max((x.weight * MAX_HALF_WIDTH) ** 2, self._precision) for x in terms]
        self.moments: list[_Moments] = [
            _Moments(x.window, x.slope_precision, x.thread_slope, x.serial_precision) for x in terms
        ]
        self._variance: list[float] = [x.variance() for x in self.moments]

        # For a term with an estimate but no runs in its fit, the variance its estimate has, in units of its noise.
        self._prior: list[float | None] = [
            (x.half_width / (_t(x.dof) * x.noise)) ** 2 if x.known and not math.isfinite(v) else None
            for x, v in zip(terms, self._variance, strict=True)
        ]
        self._unknown: dict[int, float] = {}
        self._spread: dict[int, float] = {}

        # The terms runs have narrowed, in the order they were, each once a run, so that a gain worked out before can
        # be known to still hold (Planner): a run changes only the terms it narrows, and their sizes' sums.
        self.narrowed_terms: list[int] = []

        for i, term in enumerate(terms):
            self._add(term.digits, i, 1.0)

    def _parts(self, i: int, found: float | None = None, part: float | None = None) -> tuple[float, float]:
        """Give a term's parts in its size's sums, as it is or with the chance of an estimate and the part given.

        Returns:
            tuple[float, float]: Its part of the unknown terms', and of the spread, as expected.
        """
        if i in self._blocked:
            return 0.0, 0.0

        found = self.found[i] if found is None else found
        part = (self._terms[i].weight * self.half_width[i]) ** 2 if part is None else part

        return (1 - found) * self._missing[i], found * part

    def _add(self, digits: int, i: int, sign: float) -> None:
        """Add a term's parts to its size's sums, or with a negative sign, take them away."""
        unknown, spread = self._parts(i)
        self._unknown[digits] = self._unknown.get(digits, 0.0) + sign * unknown
        self._spread[digits] = self._spread.get(digits, 0.0) + sign * spread

    def excess(self, digits: int, unknown: float | None = None, spread: float | None = None) -> float:
        """Give how far a size is from the target: its unknown terms' parts, and its known ones' beyond the precision.

        Returns:
            float: The excess, zero once the size is settled.
        """
        unknown = self._unknown.get(digits, 0.0) if unknown is None else unknown
        spread = self._spread.get(digits, 0.0) if spread is None else spread

        return max(unknown, 0.0) + max(spread - self._precision, 0.0)

    def narrowed(self, i: int, runs: Sequence[_Run], share: float = 1.0) -> tuple[float, float, _Moments, float]:
        """Give a term as runs informing it, each a weight and a distance, would leave it, each counting as a share.

        Returns:
            tuple[float, float, _Moments, float]: Its half-width, degrees of freedom, sums and variance.
        """
        moments = self.moments[i].copy()

        for run in runs:
            moments.add(run, share)

        variance = moments.variance()
        added = share * sum(run[0] for run in runs)

        if (prior := self._prior[i]) is not None:
            # The estimate's own variance and the runs' fit's combine as independent measurements do.
            dof = self.dof[i] + added
            combined = prior if not math.isfinite(variance) else prior * variance / (prior + variance)
            half_width = _t(dof) * self._terms[i].noise * math.sqrt(combined)

            return min(half_width, MAX_HALF_WIDTH), dof, moments, variance

        if not self.known[i] or not math.isfinite(self._variance[i]):
            dof = max(NOISE_PRIOR_RUNS + moments.a[0] - 1, 1.0)
            half_width = _t(dof) * self._terms[i].noise * math.sqrt(variance)

            return min(half_width, MAX_HALF_WIDTH), dof, moments, variance

        dof = self.dof[i]
        shrink = math.sqrt(variance / self._variance[i]) if self._variance[i] > 0 else 1.0

        return self.half_width[i] * min(shrink, 1.0) * _t(dof + added) / _t(dof), dof + added, moments, variance

    def apply(self, informs: Iterable[tuple[int, _Run]], share: float = 1.0) -> None:
        """Narrow the terms a run informs, as if it had been made, as a share of a run if it may not be usable."""
        for i, runs in _group(informs).items():
            if i in self._blocked:
                continue

            digits = self._terms[i].digits
            self._add(digits, i, -1.0)
            self.half_width[i], self.dof[i], self.moments[i], self._variance[i] = self.narrowed(i, runs, share)
            self.known[i] = True
            self.found[i] = 1 - (1 - self.found[i]) * (1 - share)
            self._add(digits, i, 1.0)
            self.narrowed_terms.append(i)

    def narrowed_part(self, i: int, runs: Sequence[_Run], share: float = 1.0) -> float:
        """Give a term's weighted half-width squared as runs informing it would leave it (narrowed).

        Returns:
            float: The part.
        """
        return (self._terms[i].weight * self.narrowed(i, runs, share)[0]) ** 2

    def gain(
        self,
        informs: Iterable[tuple[int, _Run]],
        part: Callable[[int, Sequence[_Run]], float] | None = None,
        share: float = 1.0,
    ) -> float:
        """Give how much a run informing some terms would bring their sizes closer to the target.

        Args:
            informs: The terms the run informs, each with the run as its fit would take it.
            part: Gives a term's part as the run would leave it, by default narrowed_part, which a caller may have kept
                from before, the term unchanged since.
            share: The chance the run is usable, as which share of a run it counts.

        Returns:
            float: The reduction in the sizes' excess.
        """
        part = part or (lambda i, runs: self.narrowed_part(i, runs, share))
        changes: dict[int, tuple[float, float]] = {}
        excess: dict[int, float] = {}

        for i, runs in _group(informs).items():
            digits = self._terms[i].digits

            if i in self._blocked:
                continue

            if (before := excess.get(digits)) is None:
                before = excess[digits] = self.excess(digits)

            if before <= 0:
                continue

            unknown, spread = changes.get(digits, (self._unknown.get(digits, 0.0), self._spread.get(digits, 0.0)))
            old = self._parts(i)
            new = self._parts(i, 1 - (1 - self.found[i]) * (1 - share), part(i, runs))
            changes[digits] = (unknown + new[0] - old[0], spread + new[1] - old[1])

        return sum(excess[d] - self.excess(d, *after) for d, after in changes.items())


def _group(informs: Iterable[tuple[int, _Run]]) -> dict[int, list[_Run]]:
    """Group the terms a run informs, each with the weights and distances of the runs informing it.

    Returns:
        dict[int, list[_Run]]: The runs by term.
    """
    grouped: dict[int, list[_Run]] = {}

    for i, run in informs:
        grouped.setdefault(i, []).append(run)

    return grouped


class Planner:
    """Chooses the runs tuning makes from an assessment, counting those being made as if made (module docstring)."""

    def __init__(
        self, assessment: Assessment, blocked: Collection[tuple[int, str]] = (), *, forecast: bool = False
    ) -> None:
        """Index the assessment's terms by the runs that narrow them, and by size.

        Args:
            assessment: The assessment.
            blocked: The terms given up on, by size and label (StallGuard), which no run is chosen for.
            forecast: Whether the runs are a forecast with no refit to come (simulate), whose runs counted as made do
                what they are for, so that a check may follow them.
        """
        self.assessment: Assessment = assessment
        self._forecast: bool = forecast
        self._by_step: dict[Step, dict[int, list[int]]] = {}
        self._informs: dict[Sample, list[tuple[int, _Run]]] = {}
        self._blocked: list[int] = [i for i, x in enumerate(assessment.terms) if (x.digits, x.label) in blocked]

        # The terms as the runs counted so far leave them, those runs in the order they were counted, and how many of
        # the terms narrowed (PlanState.narrowed_terms) have had what is kept for them dropped, so that each call of
        # next_run narrows the terms only by the runs started since the last, rather than by every run anew (_count).
        self._state: PlanState | None = None
        self._counted: list[Sample] = []
        self._seen: int = 0

        # Each run's gain from the terms as they are, each term's part as each run would leave it (by term, then run),
        # the sizes each run informs, and the runs whose gains kept depend on each size, as a gain is kept until a run
        # narrows a term at a size it informs, and a part until a run narrows its term (_gain).
        self._gains: dict[Sample, float] = {}
        self._parts: dict[int, dict[Sample, float]] = {}
        self._sizes: dict[Sample, frozenset[int]] = {}
        self._gains_at: dict[int, set[Sample]] = {}

        # How many runs of each sample its own terms need (need), and whether the assessment itself has a run worth
        # making, once asked (_runs_left).
        self._needs: dict[Sample, int] = {}
        self._any_run: bool | None = None

        for i, term in enumerate(assessment.terms):
            # Every level of ECM is narrowed by runs of ECM near its B1, so they are indexed together.
            key = Step("ecm") if term.step.method == "ecm" else term.step
            self._by_step.setdefault(key, {}).setdefault(term.digits, []).append(i)

    def informs(self, sample: Sample) -> list[tuple[int, _Run]]:
        """Give the terms a run narrows, each with the run as its fit would take it (_Run).

        A run of ECM narrows the levels near its B1 (ECM_B1_WINDOW).

        Returns:
            list[tuple[int, _Run]]: Each term's index and the run.
        """
        if (cached := self._informs.get(sample)) is not None:
            return cached

        terms = self.assessment.terms
        step = sample.step
        ecm = step.method == "ecm" and step.b1 is not None
        by_size = self._by_step.get(Step("ecm") if ecm else step, {})
        informed: list[tuple[int, _Run]] = []

        for digits in range(sample.digits - NEAR_DIGITS, sample.digits + NEAR_DIGITS + 1):
            if (weight := _size_weight(sample.digits, digits)) <= 0:
                continue

            for i in by_size.get(digits, ()):
                term = terms[i]
                b1 = term.step.b1
                term_weight, z = weight, 0.0

                if ecm and step.b1 is not None and b1 is not None:
                    z = math.log(step.b1 / b1)
                    term_weight *= _tricube(z, ECM_B1_WINDOW)

                if term_weight > 0:
                    informed.append(
                        (
                            i,
                            (
                                term_weight,
                                sample.digits - digits,
                                z,
                                term.run_slope(sample.threads),
                                term.run_observes(sample.threads),
                            ),
                        )
                    )

        self._informs[sample] = informed

        return informed

    def usable(self, sample: Sample) -> float:
        """Give the chance a run is usable, as it doesn't find the factor and stop early (Assessment.usable).

        Returns:
            float: The chance, one for a run that never stops early, or isn't among the assessment's.
        """
        return self.assessment.usable.get((sample.step, sample.digits), 1.0)

    def need(self, sample: Sample) -> int:
        """Give how many runs of a sample its own terms need: those it weighs most in, at its size.

        It is the fewest after which each such term's part alone is within a tenth of the precision squared, as the
        terms stand in the assessment, or MAX_REPEATS if more. No more of it are chosen between two refits, however
        little each gains, as more can't be needed for its own terms, and others' are better narrowed by their own runs.

        Returns:
            int: The runs.
        """
        if (cached := self._needs.get(sample)) is not None:
            return cached

        state = PlanState(self.assessment, self._blocked)
        grouped = _group(self.informs(sample))
        heaviest = max((runs[0][0] for runs in grouped.values()), default=0.0)
        target = self.assessment.setup.log_precision**2 / 10
        share = self.usable(sample)
        need = 0

        for i, runs in grouped.items():
            if runs[0][0] < heaviest or i in self._blocked:
                continue

            low, high = 0, 1

            while high < MAX_REPEATS and state.narrowed_part(i, runs * high, share) > target:
                low, high = high, min(2 * high, MAX_REPEATS)

            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if state.narrowed_part(i, runs * middle, share) > target else (low, middle)

            need = max(need, high)

        self._needs[sample] = need

        return need

    def state(self, in_flight: Iterable[Sample] = ()) -> PlanState:
        """Give the terms as the runs being made would leave them.

        Returns:
            PlanState: The terms.
        """
        state = PlanState(self.assessment, self._blocked)

        for sample in in_flight:
            state.apply(self.informs(sample), self.usable(sample))

        return state

    def _count(self, in_flight: Sequence[Sample]) -> PlanState:
        """Give the terms as the runs being made would leave them (state), narrowing those kept by the runs not counted.

        Where the runs given begin with those counted before, in the same order, the terms kept are narrowed by the
        rest, in order, which is what narrowing them by every run in turn from the start does, to the last bit, as the
        same steps are taken on the same values. Otherwise they are worked out anew. The gains and parts kept for the
        terms the new runs narrow, or for their sizes, are dropped.

        Returns:
            PlanState: The terms.
        """
        counted = len(self._counted)
        state = self._state

        if state is None or list(in_flight[:counted]) != self._counted:
            state = self._state = PlanState(self.assessment, self._blocked)
            self._counted, self._seen, counted = [], 0, 0
            self._gains.clear()
            self._parts.clear()
            self._gains_at.clear()

        for sample in in_flight[counted:]:
            state.apply(self.informs(sample), self.usable(sample))
            self._counted.append(sample)

        terms = self.assessment.terms

        for i in state.narrowed_terms[self._seen :]:
            _ = self._parts.pop(i, None)

            for sample in self._gains_at.pop(terms[i].digits, ()):
                _ = self._gains.pop(sample, None)

        self._seen = len(state.narrowed_terms)

        return state

    def _gain(self, state: PlanState, sample: Sample) -> float:
        """Give how much a run would bring the sizes it informs closer to the target, as kept where it still holds.

        It is PlanState.gain's, worked out by the same steps from the same values, so it is the same to the last bit,
        but a run informing only settled sizes gains nothing without it, and the parts of the terms a run informs are
        kept until a run narrows them.

        Returns:
            float: The gain.
        """
        if (gain := self._gains.get(sample)) is not None:
            return gain

        informs = self.informs(sample)

        if (sizes := self._sizes.get(sample)) is None:
            sizes = self._sizes[sample] = frozenset(self.assessment.terms[i].digits for i, _ in informs)

        for digits in sizes:
            self._gains_at.setdefault(digits, set()).add(sample)

        if all(state.excess(digits) <= 0 for digits in sizes):
            gain = 0.0
        else:
            share = self.usable(sample)

            def part(i: int, runs: Sequence[_Run]) -> float:
                parts = self._parts.setdefault(i, {})

                if (kept := parts.get(sample)) is None:
                    kept = parts[sample] = state.narrowed_part(i, runs, share)

                return kept

            gain = state.gain(informs, part, share)

        self._gains[sample] = gain

        return gain

    def next_run(self, in_flight: Sequence[Sample] = (), time_left: float | None = None) -> Candidate | None:
        """Choose the next run to make, if any.

        A probe comes first, unless its step is already being run, and then the run that most reduces how far the sizes
        are from the target per second of a CPU it is predicted to hold, at least RUN_OVERHEAD, the runs being made
        counted as made, each as the share of a run it is likely to be usable (usable), but none of a sample made as
        many times as its own terms need (need) since the assessment.
        Once no such run is worth making, and the assessment itself, with no run in flight, has none either, the
        cheapest check of ECM's estimates due (_checks) that isn't being made comes last, so that it tests what the
        batches predict once the terms need no more of them, and doesn't stand in for them. No run is started that is
        predicted to take longer than the time left, at the high end of its interval where that is known, or for a
        probe, PROBE_SAFETY times its rough time.

        Args:
            in_flight: The runs being made.
            time_left: The seconds left before tuning stops starting runs, if limited.

        Returns:
            Candidate | None: The run, or None if none is worth making.
        """
        if time_left is not None and time_left <= 0:
            return None

        def fits(candidate: Candidate) -> bool:
            return time_left is None or candidate.longest is None or candidate.longest <= time_left

        # A probe of ECM is of any level, as each informs every level once ECM has a fit.
        running: set[Step] = {Step("ecm") if x.step.method == "ecm" else x.step for x in in_flight}
        candidates = self.assessment.candidates

        for candidate in candidates:
            step = candidate.sample.step

            if (
                candidate.kind == "probe"
                and (Step("ecm") if step.method == "ecm" else step) not in running
                and fits(candidate)
            ):
                return candidate

        made = Counter(in_flight)

        if (best := self._best_run(self._count(in_flight), made, fits)) is not None:
            return best

        # Runs in flight may do what the assessment asks for before the refit after them, which may ask for more, so a
        # check waits until the assessment itself has no run worth making.
        if not any(x.kind == "check" for x in candidates) or (not self._forecast and self._runs_left()):
            return None

        checks = [x for x in candidates if x.kind == "check" and x.sample not in made and fits(x)]

        return min(checks, key=lambda x: (x.cost or 0.0, -x.sample.digits)) if checks else None

    def _runs_left(self) -> bool:
        """Whether the assessment itself, with no run in flight, has a run worth making, whatever the time left.

        Returns:
            bool: True if it has.
        """
        if self._any_run is None:
            state = PlanState(self.assessment, self._blocked)
            self._any_run = any(
                state.gain(self.informs(x.sample), share=self.usable(x.sample)) > _MIN_GAIN
                for x in self.assessment.candidates
                if x.kind == "run" and x.cost is not None
            )

        return self._any_run

    def _best_run(self, state: PlanState, made: Counter[Sample], fits: Callable[[Candidate], bool]) -> Candidate | None:
        """Give the run that most reduces how far the sizes are from the target per second of a CPU (next_run).

        Returns:
            Candidate | None: The run, or None if none is worth making.
        """
        best: tuple[float, Candidate] | None = None

        for candidate in self.assessment.candidates:
            if candidate.kind != "run" or (cost := candidate.cost) is None or not fits(candidate):
                continue

            if (gain := self._gain(state, candidate.sample)) <= _MIN_GAIN:
                continue

            value = gain / max(cost, RUN_OVERHEAD)

            if (best is None or value > best[0]) and (
                candidate.sample not in made or made[candidate.sample] < self.need(candidate.sample)
            ):
                best = (value, candidate)

        return None if best is None else best[1]


class StallGuard:
    """Gives up on a term that runs aimed at it don't narrow, so that tuning doesn't make them for ever.

    A run is aimed at the terms it weighs at least STALL_AIM in, near its size (and for ECM, its level). Once
    STALL_REFITS refits in a row after such runs have left a term no narrower than the narrowest it has been, by
    STALL_NARROWING, more runs aren't taken to settle it, and it is given up on: no run is chosen for it, and the
    report says so. A refit counts here if any run aimed at the term ended since the one before; tuning refits once
    the planner has nothing to run, or after a bounded number of runs or CPU time (Tuner._refit_due), so each such
    refit may follow one run or several.
    """

    def __init__(self) -> None:
        """Start with no term given up on."""
        self._stalls: dict[tuple[int, str], int] = {}
        self._narrowest: dict[tuple[int, str], float] = {}
        self.blocked: set[tuple[int, str]] = set()

    def observe(self, before: Assessment, after: Assessment, finished: Iterable[Sample]) -> None:
        """Note how the terms runs were aimed at changed between two assessments, the runs made between them."""
        planner = Planner(before)
        aimed: dict[tuple[int, str], Term] = {}

        # A check is made for its own sake, not aimed at a term (_checks), so it doesn't count toward giving one up.
        for sample in (x for x in finished if x.check_curves is None):
            for i, (weight, *_) in planner.informs(sample):
                if weight >= STALL_AIM:
                    term = before.terms[i]
                    aimed[term.digits, term.label] = term

        now = {(x.digits, x.label): x for x in after.terms}

        for key, term in aimed.items():
            narrowest = self._narrowest.get(key, term.half_width if term.known else math.inf)

            if (later := now.get(key)) is None or (
                later.known and later.half_width < narrowest * (1 - STALL_NARROWING)
            ):
                _ = self._stalls.pop(key, None)
                self._narrowest[key] = math.inf if later is None else later.half_width
                continue

            self._narrowest[key] = narrowest
            self._stalls[key] = self._stalls.get(key, 0) + 1

            if self._stalls[key] >= STALL_REFITS:
                self.blocked.add(key)


@dataclass(frozen=True)
class PlanOutcome:
    """Where planning ended: the terms given up on (StallGuard), by size and label, and whether a run would follow."""

    blocked: frozenset[tuple[int, str]]
    more: bool


class PlanSession:
    """Chooses tuning's runs from each assessment in turn, the stall guard comparing each with the one before."""

    def __init__(self, guard: StallGuard | None = None, *, forecast: bool = False) -> None:
        """Start with no assessment, and the given stall guard or a new one, for a forecast if so (Planner)."""
        self.guard: StallGuard = guard or StallGuard()
        self._forecast: bool = forecast
        self.assessment: Assessment | None = None
        self._planner: Planner | None = None

    def adopt(self, assessment: Assessment, finished: Iterable[Sample] = ()) -> None:
        """Choose from a new assessment, once the stall guard has compared it with the last, given the runs between."""
        if self.assessment is not None:
            self.guard.observe(self.assessment, assessment, finished)

        self.assessment = assessment
        self._planner = Planner(assessment, self.guard.blocked, forecast=self._forecast)

    def next_run(self, in_flight: Sequence[Sample] = (), time_left: float | None = None) -> Candidate | None:
        """Choose the next run to make, if any, as Planner.next_run, the planner kept until the next assessment.

        Returns:
            Candidate | None: The run, or None if none is worth making or there is no assessment yet.
        """
        return None if self._planner is None else self._planner.next_run(in_flight, time_left)

    def outcome(self) -> PlanOutcome:
        """Give the terms given up on, and whether a run would still be chosen with none being made.

        Returns:
            PlanOutcome: The outcome.
        """
        assessment = self.assessment
        more = assessment is not None and Planner(assessment, self.guard.blocked).next_run() is not None

        return PlanOutcome(frozenset(self.guard.blocked), more)


@dataclass(frozen=True)
class Scheduled:
    """A run as a schedule makes it: when it starts, in seconds from the start, and how long it takes."""

    candidate: Candidate
    start: float
    wall: float

    @property
    def end(self) -> float:
        """When the run ends."""
        return self.start + self.wall


def forecast_time(candidate: Candidate) -> float:
    """Give the time a forecast counts a run as taking: its time predicted, or none where that is projected.

    A projected time (Candidate.projected) can be off by orders of magnitude, and as a forecast doesn't learn from the
    runs it makes, it would count every such run at its size so, so a forecast leaves them out, giving the time of
    the rest, a time tuning takes at least.

    Returns:
        float: The seconds.
    """
    return 0.0 if candidate.projected else candidate.wall or 0.0


def simulate(  # ruff: ignore[too-many-arguments] (How a schedule runs, and what it learns as runs end)
    assessment: Assessment,
    *,
    cpus: int,
    time_limit: float | None = None,
    duration: Callable[[Candidate], float],
    finished: Callable[[Scheduled], Assessment | None] | None = None,
    max_runs: int = MAX_FORECAST_RUNS,
    guard: StallGuard | None = None,
) -> list[Scheduled]:
    """Make the runs the planner chooses on a number of CPUs in simulated time, as tuning makes them.

    Runs start while the planner chooses one and its CPUs are free; a run needing more CPUs than are free waits for
    them, nothing else starting meanwhile. As each run ends, finished may give a new assessment, as a refit would, which
    the stall guard compares with the last. Until it does, and with no finished at all, the runs made count as made, so
    that with none the schedule is a forecast from the costs as they are.

    Args:
        assessment: The assessment to start from.
        cpus: The CPUs.
        time_limit: The seconds after which no more runs are started, if any.
        duration: How long a run takes, in seconds.
        finished: What is learnt from a run as it ends, if anything.
        max_runs: The most runs to make.
        guard: The stall guard, by default a new one, no run being chosen for the terms it has given up on.

    Returns:
        list[Scheduled]: The runs made, in the order they started.
    """
    session = PlanSession(guard, forecast=finished is None)
    session.adopt(assessment)
    clock = 0.0
    running: list[Scheduled] = []
    made: list[Scheduled] = []
    done: list[Sample] = []

    # The runs counted as made, in the order they started: those started since the last refit, and those running then,
    # so that the planner counts each new run as it starts (Planner._count).
    counted: list[Sample] = []

    while len(made) < max_runs:
        free = cpus - sum(x.candidate.sample.threads for x in running)
        time_left = None if time_limit is None else time_limit - clock
        # With every CPU busy no run can start, so the planner isn't asked, as tuning doesn't ask it.
        choice = session.next_run(counted, time_left) if free > 0 else None

        if choice is not None and choice.sample.threads <= free:
            run = Scheduled(choice, clock, duration(choice))
            running.append(run)
            made.append(run)
            counted.append(choice.sample)
            continue

        if not running:
            break

        running.sort(key=lambda x: (x.end, x.start))
        ended = running.pop(0)
        clock = ended.end

        done.append(ended.candidate.sample)

        if finished is not None and (refitted := finished(ended)) is not None:
            session.adopt(refitted, done)
            done.clear()
            ongoing = {id(x) for x in running}
            counted = [x.candidate.sample for x in made if id(x) in ongoing]

    return made
