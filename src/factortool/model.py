# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Choosing each step of standard mode by the expected cost of completing a composite.

A composite's steps run in a fixed order: trial factoring, rho, P-1, each level of ECM, and a final method that finishes
it. From a composite's state, its size and the work run on it, each step can be run or skipped for good, and a final
method can finish it at any point. A step costs its fitted cost, and if it finds a factor, the cost of completing the
cofactor it leaves, which inherits its work, and otherwise the cost of going on from the state it leaves. Its chance of
finding a factor comes from what is known of the composite's factors (pretesting.FactorPosterior). The step chosen is
the first of the plan with the lowest expected cost: the remaining pretests, each run or skipped, then ECM level by
level, from the next level or any above it, until a final method is cheaper. Deciding again after a step may skip
further levels. Trial factoring is never skipped: a composite not yet trial factored runs it first (tf_due).

Costs come from the runs near a size, tuning and production runs alike (costs.CostFit), and for a level of ECM, from the
runs of ECM near its B1 and the size (costs.EcmFit). A step that stops once it finds a factor, where tuning's runs show
it out of reach, is costed there as at the smallest size its runs went in full, as its cost there can't be measured
(FactoringModel.reach, _clamp). Where a step has no cost near a size, the built-in policy decides: every
pretest, ECM up to a third of the composite's digits, and NFS above DEFAULT_NFS_DIGITS. Production may explore, running
another final method or a further level of ECM than the one chosen where its costs are uncertain (explore.Explorer,
attached by explore_with).

A final method's job runs on the fewest threads on which it is estimated to take no longer than the job limit
(Config.job_limit, scaling.JobSizing), and wherever final methods' costs are compared, each is costed on those threads
(final_estimate). A job with a deadline needs the CPUs on which its runs still end before it (job_threads).
"""

from __future__ import annotations

import itertools
import math
import threading

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import numpy as np
import numpy.typing as npt

from factortool.chances import (
    MAX_FACTOR_DIGITS,
    SERIAL_PRETESTS,
    FloatArray,
    YafuPretests,
    ecm_chance,
    miss_chance,
    pretest_chance,
    stored_pretests,
)
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import (
    ECM_BATCH_CURVES,
    ECM_LARGE_BATCH_CURVES,
    NEAR_DIGITS,
    SLOPE_WINDOW,
    STOPS_ON_FACTOR,
    CostEstimate,
    CostFit,
    CostRun,
    Engines,
    Step,
    StepFit,
    Versions,
    ecm_at_once,
    ecm_level_fit,
    ecm_run_curves,
    fit_costs,
    load_cost_runs,
)
from factortool.efficiency import EcmEfficiency, fit_ecm_efficiency, load_ecm_trials
from factortool.jobs import Duration
from factortool.pretesting import (
    DEPTHS,
    ChainPoints,
    FactorPosterior,
    chain_points,
    factor_bins,
    fit_depth_weights,
    load_outcomes,
    reported_miss,
    theoretical_weights,
)
from factortool.progress import CompositeProgress, EcmWork, level_curves, level_curves_left
from factortool.runaway import cpu_limit
from factortool.scaling import JobSizing, ThreadScaling

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from factortool.chances import PretestMethod
    from factortool.config import Config
    from factortool.database import StateDatabase

# A run that split a composite, as split_weights takes it: a pretest, curves of ECM, or a final method.
type SplitRun = PretestMethod | EcmWork | Literal["final"]

# The explorations a decision may make: a level of ECM ("stage"), another final method ("final"), or either (None).
type ExploreKind = Literal["stage", "final"] | None

StageMethod = Literal["tf", "rho", "pm1", "ecm"]


@dataclass(frozen=True)
class Stage:
    """A step run before the final method: a pretest, or a level of ECM."""

    method: StageMethod
    level: int | None = None

    @property
    def step(self) -> Step:
        """The step whose cost is fitted for the stage."""
        return Step(self.method, None if self.level is None else ECM_CURVES[self.level][1])


STAGES: tuple[Stage, ...] = (
    Stage("tf"),
    Stage("rho"),
    Stage("pm1"),
    *(Stage("ecm", level) for level in sorted(ECM_CURVES)),
)

FIRST_ECM_STAGE = 3

# The sets of pretests a composite may have run, as pretests_run numbers them.
PRETEST_SETS = 2**FIRST_ECM_STAGE


def pretests_run(stages: Iterable[int]) -> int:
    """Number the set of pretests among some stages, by the bits of their indices into STAGES.

    Returns:
        int: The number, below PRETEST_SETS.
    """
    return sum(1 << stage for stage in set(stages) if stage < FIRST_ECM_STAGE)


_STAGE_INDEX: dict[Stage, int] = {stage: i for i, stage in enumerate(STAGES)}

# A final method that fails falls back only to one estimated to cost at most this multiple of it, and one is neither
# explored by production nor measured by tuning where estimated to cost more than this multiple of the cheapest.
SAMPLE_COST_LIMIT = 2.0

# Above this size, the built-in policy finishes a composite with NFS if a method of it is enabled.
DEFAULT_NFS_DIGITS = 95

# How many times its rough cost the first run of a step with no runs is taken to take at most, against a deadline.
PROBE_SAFETY = 3.0

# How many times its estimate a run is taken to take at most, where the interval a run lies in can't be trusted
# (FactoringModel._run_spread), when judging whether a job ends before another could start (stage_duration).
ESTIMATE_SAFETY = 2.0

# The fewest runs near a size from which a final method may be judged sure to outlast an assignment, so that a number's
# assignment is never given up on the strength of one or two runs (FactoringModel.cannot_finish).
MIN_SKIP_RUNS = 3

# A step is run only if the plan it begins is cheaper than finishing the composite by at least this share.
_RUN_MARGIN = 1e-9

# The most plans valued at once (FactoringModel._chain_values), whose arrays then fit in a CPU's cache, as more are
# slower.
_PLAN_BATCH = 4

# How long, in seconds of a CPU, a chunk of a level of ECM is sized to take (FactoringModel.ecm_chunks). A minute keeps
# the fixed cost each chunk pays again, which the level's cost counts once, small beside its curves.
ECM_CHUNK_SECONDS = 60.0


# The runs a step that stops once it finds a factor needs at and near a size (_NEIGHBOURS) before it can be found out of
# reach there, as a run there is more likely than not to find the factor (FactoringModel.usable). Its cost there can't
# be measured, as too few of its runs go in full, and the composite's factor is within its reach there, so its cost run
# in full doesn't matter.
REACH_RUNS = 3

# How much a run of such a step at a size one or two digits away counts beside one at the size, in the chance that a
# run there is usable: its chance of finding a balanced semiprime's factor falls fast as the factors grow.
_NEIGHBOURS: dict[int, float] = {0: 1.0, 1: 0.5, 2: 0.25}

# The runs that theory's chance of such a step finding a balanced semiprime's factor counts as, beside those made, so
# that a size not yet tried takes theory's, and a few runs override it, as theory may be far off for a tool's settings.
USABLE_PRIOR_RUNS = 1.0

# How far in digits above the largest size where a step is out of reach its smallest runs that went in full may be,
# for a composite at or below that size to be costed as at that smallest size (FactoringModel._found): as far as their
# slope's prior reaches, so that a size the step could be measured at isn't passed over.
FOUND_CLAMP_DIGITS = SLOPE_WINDOW * NEAR_DIGITS


def _balanced_chance(chance: FloatArray, digits: int) -> float:
    """Give the chance a step finds either factor of a balanced semiprime of a size, its chance by factor size given.

    Its two factors have about half the size's digits each.

    Returns:
        float: The chance.
    """
    chances = cast("list[float]", chance.tolist())
    small = min(max(digits // 2, 1), len(chances))
    large = min(max(digits - digits // 2, 1), len(chances))

    return 1 - (1 - chances[small - 1]) * (1 - chances[large - 1])


def stops_on_factor(step: Step) -> bool:
    """Whether a step's runs stop once they find a factor, as rho's, P-1's and ECM's do.

    Returns:
        bool: True if they do.
    """
    return step.method in STOPS_ON_FACTOR


def ecm_batches(level: int) -> tuple[int, int]:
    """Give the curves a tuning run of a level of ECM asks for: the level's, up to each batch's.

    Returns:
        tuple[int, int]: The curves of a small batch (ECM_BATCH_CURVES) and of a large one (ECM_LARGE_BATCH_CURVES).
    """
    curves = ECM_CURVES[level][0]

    return min(curves, ECM_BATCH_CURVES), min(curves, ECM_LARGE_BATCH_CURVES)


def ecm_max_level(digits: int) -> int:
    """Give the highest level of ECM worth considering at a size.

    A composite's smallest factor has at most half its digits, and a few levels beyond that are allowed, as ECM may
    miss a factor.

    Returns:
        int: The level.
    """
    return min(digits // 2 + 10, max(ECM_CURVES))


def default_ecm_level(digits: int) -> int:
    """Give the level the built-in policy runs ECM to: a third of the digits, or none below the first level.

    Returns:
        int: The level, or 0 for none.
    """
    return digits // 3 if digits // 3 >= ECM_MIN_LEVEL else 0


def _fresh_progress(digits: int, reported_t_level: float | None = None) -> CompositeProgress:
    """Give the work of a fresh composite of a size, which is none but any the backend reported.

    Returns:
        CompositeProgress: The work.
    """
    return CompositeProgress(
        n=int("1" + "0" * (digits - 2) + "1") if digits > 1 else 2, reported_t_level=reported_t_level
    )


def tf_due(progress: CompositeProgress) -> bool:
    """Whether a composite is still to be trial factored, which runs before any other step, whatever it costs.

    It costs milliseconds, and a composite made of small primes can stall a tool: SIQS has been seen to loop forever on
    a product of primes below SMALL_PRIME_LIMIT that trial factoring splits at once. A composite inherits its work, so
    the factors of one trial factored have no small factor to find.

    Returns:
        bool: True if it is.
    """
    return "tf" not in progress.completed


def stage_position(progress: CompositeProgress) -> int:
    """Give the first stage a composite may still run: the one after the last it has run.

    A composite with ECM run on it, or reported to a t-level that reaches a level, may run only the levels above the
    t-level that reaches (CompositeProgress.ecm_level). A reported t-level that reaches none leaves the pretests to run.

    Returns:
        int: The stage's index into STAGES.
    """
    position = max((i + 1 for i, x in enumerate(STAGES[:FIRST_ECM_STAGE]) if x.method in progress.completed), default=0)

    if progress.ecm_work or progress.ecm_level >= ECM_MIN_LEVEL:
        level = max(ECM_MIN_LEVEL, progress.ecm_level + 1)
        position = max(position, FIRST_ECM_STAGE + level - ECM_MIN_LEVEL)

    return position


@dataclass(frozen=True)
class Decision:
    """What a composite should run next: a stage, or a final method, either possibly to explore its cost."""

    stage: int | None = None
    final_method: str | None = None
    explore: bool = False

    @property
    def is_final(self) -> bool:
        """Whether the composite should be finished now."""
        return self.stage is None


class Explorer(Protocol):
    """What production explores in place of the decision the model makes (explore.Explorer)."""

    def explore(  # ruff: ignore[too-many-parameters] (The composite, its decision, and how it may explore)
        self,
        progress: CompositeProgress,
        digits: int,
        decision: Decision,
        *,
        claim: bool,
        time_left: float | None,
        only: ExploreKind,
        job: tuple[int, str | None] | None,
    ) -> Decision | None:
        """Give what a composite is to run instead of the model's decision to explore a cost, if anything.

        Args:
            progress: The composite's work.
            digits: Its size.
            decision: The model's decision for it.
            claim: Whether to claim the exploration, as the composite is about to run it.
            time_left: The seconds left before the composite's job would be abandoned, if it has a deadline.
            only: The kind of exploration that may be made, if not either.
            job: The CPUs the composite's job holds and the final method it was sized for, once it runs, as a final
                method needing more CPUs than that, unless the job was sized for it, isn't explored.

        Returns:
            Decision | None: The decision, or None to keep the model's.
        """
        ...

    def rough_cost(self, method: str, digits: int) -> float | None:
        """Give the rough single-threaded cost of a final method with no runs that may be explored at a size.

        Returns:
            float | None: The cost, in seconds of a CPU, or None if it isn't to be explored there.
        """
        ...

    def finished(self, decision: Decision, digits: int, *, succeeded: bool) -> None:
        """Note that an exploration claimed ended, and whether it succeeded, so counting as a measurement."""
        ...


@dataclass(frozen=True)
class CostSource:
    """The costs to estimate steps from: the fit of each step's runs, tuning and production alike.

    Of the tuning runs of each step that stops once it finds a factor, made counts
    those at each size, and split those that found the factor, which show where the step is out of reach
    (FactoringModel.reach); checks of ECM (CostRun.ecm_check), which aren't batches, are left out however they
    ended.
    """

    fits: Mapping[Step, StepFit]
    made: Mapping[Step, Mapping[int, int]] = field(default_factory=dict[Step, "Mapping[int, int]"])
    split: Mapping[Step, Mapping[int, int]] = field(default_factory=dict[Step, "Mapping[int, int]"])

    @classmethod
    def from_runs(cls, runs: Sequence[CostRun]) -> CostSource:
        """Fit the costs of runs.

        Returns:
            CostSource: The costs.
        """
        made: dict[Step, Counter[int]] = {}
        split: dict[Step, Counter[int]] = {}

        for run in runs:
            # A check of ECM's estimate runs a whole level, or a chunk, not a batch, which theory's chance is of.
            if run.tuning and stops_on_factor(run.step) and not run.ecm_check:
                made.setdefault(run.step, Counter())[run.digits] += 1

                if run.stopped:
                    split.setdefault(run.step, Counter())[run.digits] += 1

        return cls(fit_costs(runs), made, split)


@dataclass(frozen=True)
class EcmBound:
    """The B2 and engines a run of ECM with a B1 had on a composite of a size."""

    digits: int
    b2: int
    engines: Engines


def load_ecm_bounds(database: StateDatabase, versions: Versions) -> dict[int, list[EcmBound]]:
    """Read the B2 and engines runs of ECM had on the given CPU with the given YAFU, the latest at each B1 and size.

    YAFU's AVX-ECM chooses its own B2, which differs from GMP-ECM's default and with the size of the composite.

    Returns:
        dict[int, list[EcmBound]]: The bounds, by B1.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        rows = cast(
            "list[tuple[int, int, int, str | None, str | None]]",
            db.execute(
                "SELECT runs.ecm_b1, runs.digits, runs.ecm_b2, runs.ecm_stage1_engine, runs.ecm_stage2_engine "
                "FROM runs JOIN sessions ON sessions.id = runs.session_id WHERE runs.method = 'ecm' "
                "AND runs.ecm_b1 IS NOT NULL AND runs.ecm_b2 IS NOT NULL AND sessions.cpu_model IS ? "
                "AND sessions.yafu_version IS ? ORDER BY runs.id",
                (versions.cpu_model, versions.yafu),
            ).fetchall(),
        )

    latest = {(b1, digits): EcmBound(digits, b2, (stage1, stage2)) for b1, digits, b2, stage1, stage2 in rows}
    bounds: dict[int, list[EcmBound]] = {}

    # By size, so that a size as near two as each takes the smaller's, however many runs of each were kept.
    for (b1, _), bound in sorted(latest.items()):
        bounds.setdefault(b1, []).append(bound)

    return bounds


def latest_pretests(database: StateDatabase, versions: Versions) -> YafuPretests:
    """Read how rho and P-1 run as the latest sessions on the given CPU with the given YAFU that found each reported.

    Builds of YAFU that report the same version may differ, so the latest session's is taken as the build's now.

    Returns:
        YafuPretests: The pretests, with serial rho's polynomials or GMP-ECM's P-1 where no session found them.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    key = (versions.cpu_model, versions.yafu)

    with database.transaction(write=False) as db:
        rho = cast(
            "tuple[int] | None",
            db.execute(
                "SELECT rho_polynomials FROM sessions WHERE cpu_model IS ? AND yafu_version IS ? "
                "AND rho_polynomials IS NOT NULL ORDER BY id DESC LIMIT 1",
                key,
            ).fetchone(),
        )
        pm1 = cast(
            "tuple[int, int, int] | None",
            db.execute(
                "SELECT pm1_vector_bases, pm1_stage2_bases, pm1_b2 FROM sessions WHERE cpu_model IS ? "
                "AND yafu_version IS ? AND pm1_vector_bases IS NOT NULL ORDER BY id DESC LIMIT 1",
                key,
            ).fetchone(),
        )

    return stored_pretests(None if rho is None else rho[0], *(pm1 or (None, None, None)))


def _clamp(fits: Mapping[Step, StepFit], steps: Sequence[Step], digits: int) -> int:
    """Give the size to estimate steps' costs at: the given one, or the smallest any of them has runs at, if larger.

    A fit extrapolated below its runs, as for a small cofactor, rests on its slope's prior, and a smaller composite
    costs no more than a larger one, so the cost there is taken as at the smallest size run.

    Returns:
        int: The size.
    """
    return max([digits, *(fit.sizes[0] for step in steps if (fit := fits.get(step)) is not None)])


@dataclass(frozen=True)
class _Sizing:
    """A final method's single-threaded estimate at a size to size a job by, and what it is from.

    The spread is the interval a run lies in, as multiples of the estimate, where it can be trusted
    (FactoringModel._run_spread). The fit and size are those the estimate is from, which the estimate on other threads
    is taken from too.
    """

    estimate: CostEstimate
    spread: tuple[float, float] | None
    fit: StepFit
    size: int


@dataclass(frozen=True)
class StageReport:
    """A stage as the analyzer reports it: its cost, its chance of finding a factor, and whether it is run.

    A level of ECM is reported as it would run there, its curves those left to reach its t-level.
    """

    stage: int
    estimate: Estimate | None
    chance: float
    run: bool

    # The curves a level of ECM runs, as YAFU rounds them, or None for a pretest.
    curves: int | None = None


@dataclass(frozen=True)
class Report:
    """What is decided for a fresh composite of a size whose steps all find nothing, as the analyzer reports it."""

    stages: tuple[StageReport, ...]
    final: Decision

    # The expected cost of completing such a composite, or None where the built-in policy decides: where a step it runs
    # or its final method has no cost near the size, or a cofactor a step may leave has no final method's cost.
    cost: float | None


@dataclass(frozen=True)
class PlannedStage:
    """A stage a fresh composite runs while its steps find nothing, and its chance of finding a factor there."""

    stage: int
    chance: float

    # The curves a level of ECM runs there, those left to reach its t-level, as YAFU rounds them, or None for a pretest.
    curves: int | None = None


@dataclass(frozen=True)
class FreshPlan:
    """The steps a fresh composite of a size runs while they find nothing, as tuning weighs them (fresh_plan)."""

    stages: tuple[PlannedStage, ...]
    final_method: str

    # The expected cost of completing such a composite, or None where the built-in policy makes the first decision.
    cost: float | None

    # The steps whose lack of a cost near the size has the built-in policy decide at any point of the plan, in the
    # order the plan meets them (FactoringModel._lacking), and where it decides as a cofactor a stage may leave has no
    # final method's cost, the largest such cofactor's size (FactoringModel.cofactor_gap), or zero.
    lacking: tuple[Step, ...] = ()
    cofactors: int = 0

    # The curves of ECM the plan runs, as production would record them.
    ecm_work: tuple[EcmWork, ...] = ()


@dataclass(frozen=True)
class Estimate:
    """A step's estimated cost at a size, in seconds of a CPU, and how many runs near the size it is from.

    The range a single run's cost lies in is given where the fit gives it. A final method's is its cost on the threads
    the job limit has it run on (FactoringModel.final_estimate).
    """

    cost: float
    runs: int = 0
    run_range: tuple[float, float] | None = None
    threads: int = 1

    @property
    def wall_time(self) -> float:
        """How long a run takes, in seconds: its cost spread over its threads."""
        return self.cost / self.threads


class FactoringModel:  # ruff: ignore[too-many-public-methods] (Each answers a question from the same fits and caches)
    """Decides each composite's next step from its costs and chances, shared by every number of a batch."""

    def __init__(  # ruff: ignore[too-many-parameters] (What the model is built from, all optional but the configuration)
        self,
        config: Config,
        costs: CostSource | None = None,
        efficiency: EcmEfficiency | None = None,
        weights: FloatArray | None = None,
        ecm_bounds: Mapping[int, Sequence[EcmBound]] | None = None,
        *,
        job_limit: float | None = None,
        pretests: YafuPretests = SERIAL_PRETESTS,
    ) -> None:
        """Initialize the model.

        Args:
            config: The configuration, which decides the eligible final methods.
            costs: The costs, or none for the built-in policy everywhere.
            efficiency: The efficiency of ECM's engines, or theory's.
            weights: The weights of the depths of pretesting the backend's composites may have had, or theory's.
            ecm_bounds: The B2 and engines runs of ECM had, by B1, which planned ECM is taken to have too.
            job_limit: How long in seconds a final method's job may take before it is given more CPUs, or None for no
                limit, which leaves each on one.
            pretests: How YAFU runs rho and P-1.
        """
        self._config: Config = config
        self._pretests: YafuPretests = pretests
        self._costs: CostSource = costs or CostSource({})
        self._sizing: JobSizing = JobSizing(config.max_threads, job_limit)
        self._efficiency: EcmEfficiency = efficiency or EcmEfficiency()
        self._weights: FloatArray = theoretical_weights() if weights is None else weights
        self._ecm_bounds: Mapping[int, Sequence[EcmBound]] = ecm_bounds or {}
        self._lock: threading.Lock = threading.Lock()
        self._explorer: Explorer | None = None
        self._children: dict[int, FloatArray] = {}
        self._cofactor_costs: dict[int, tuple[FloatArray, npt.NDArray[np.intp]]] = {}
        self._spreads: dict[tuple[Step, int], tuple[float, float] | None] = {}
        self._decisions: dict[tuple[object, ...], Decision] = {}
        self._stage_estimates: dict[tuple[int, int, bool], Estimate | None] = {}
        self._detects: dict[tuple[int, int, bool], FloatArray] = {}
        self._following: dict[tuple[int, int, bool], float] = {}
        self._ladders: dict[int, dict[int, EcmWork | None]] = {}
        self._usable: dict[tuple[Step, int], float] = {}
        self._reach: dict[Step, int] = {}

    @classmethod
    def load(  # ruff: ignore[too-many-parameters] (What the model is fitted from, and what it fits)
        cls,
        config: Config,
        database: StateDatabase,
        versions: Versions,
        backend: str | None = None,
        *,
        job_limit: float | None = None,
        chances: bool = True,
    ) -> FactoringModel:
        """Build the model from the runs in the state database made on the given CPU with the given YAFU.

        Args:
            config: The configuration.
            database: The state database.
            versions: The CPU and YAFU whose runs are fitted.
            backend: The backend whose composites' pretesting is fitted, or by default the configured one.
            job_limit: How long in seconds a final method's job may take before it is given more CPUs, if limited.
            chances: Whether to fit the chances, ECM's efficiency and the pretesting elsewhere, rather than take
                theory's, as only choosing the steps needs them.

        Returns:
            FactoringModel: The model.

        Raises:
            DatabaseError: If the database cannot be read.
        """
        costs = CostSource.from_runs(load_cost_runs(database, versions))
        bounds = load_ecm_bounds(database, versions)
        pretests = latest_pretests(database, versions)

        if config.theoretical_chances or not chances:
            return cls(config, costs, ecm_bounds=bounds, job_limit=job_limit, pretests=pretests)

        efficiency = fit_ecm_efficiency(load_ecm_trials(database, versions))
        weights = fit_depth_weights(load_outcomes(database, backend or config.backend, efficiency))

        return cls(config, costs, efficiency, weights, bounds, job_limit=job_limit, pretests=pretests)

    @override
    def __getstate__(self) -> dict[str, object]:
        """Give the model's state to pickle, as a process refitting it hands it back, without its lock or explorer.

        Returns:
            dict[str, object]: The state.
        """
        state = self.__dict__.copy()
        del state["_lock"]
        state["_explorer"] = None

        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled model, with a lock of its own and no explorer."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def weights(self) -> FloatArray:
        """The weights of the depths of pretesting the backend's composites may have had."""
        return self._weights

    @property
    def efficiency(self) -> EcmEfficiency:
        """The efficiency of ECM's engines."""
        return self._efficiency

    @property
    def sizing(self) -> JobSizing:
        """How many threads a final method's job runs on, by the job limit."""
        return self._sizing

    @property
    def fits(self) -> Mapping[Step, StepFit]:
        """The fit of each step with runs, which the costs are estimated from."""
        return self._costs.fits

    def explore_with(self, explorer: Explorer | None) -> None:
        """Have decisions explore costs as an explorer says, or with None, not at all (decide)."""
        self._explorer = explorer

    #
    # Costs
    #

    def stage_estimate(self, stage: Stage, digits: int, *, strict: bool = True) -> Estimate | None:
        """Estimate a stage's cost at a size.

        A level of ECM costs a run of the curves planned_work gives, from the runs of ECM of their engines near its B1
        and the size (costs.EcmFit), a cofactor's clamped to those runs' sizes.

        Args:
            stage: The stage.
            digits: The size.
            strict: Whether the size is a composite's own, whose cost is estimated only from runs near it, rather than
                a cofactor's, which may lie below every size run, where it is taken at the smallest (_clamp).

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        key = (_STAGE_INDEX[stage], digits, strict)

        with self._lock:
            if key in self._stage_estimates:
                return self._stage_estimates[key]

        estimate = self._stage_estimate(stage, digits, strict=strict)

        with self._lock:
            self._stage_estimates[key] = estimate

        return estimate

    def _stage_estimate(self, stage: Stage, digits: int, *, strict: bool) -> Estimate | None:
        """Estimate a stage's cost at a size, as stage_estimate does, without the cache.

        A stage out of reach at the size (_found) is estimated as a cofactor's, as its cost there can't be measured,
        and is at most that at the smallest size its runs went in full.

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        strict = strict and not self._found(stage, digits)

        if stage.level is not None:
            return self._work_estimate(self.planned_work(stage.level, digits), digits, strict=strict)

        return self.step_estimate(stage.step, digits, strict=strict)

    def _work_estimate(self, work: EcmWork, digits: int, *, strict: bool) -> Estimate | None:
        """Estimate the cost of a run of curves of ECM planned at a size, as _stage_estimate does a level's.

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        b1 = work.b1

        if (fit := ecm_level_fit(self._costs.fits, b1)) is None:
            return None

        engines = (work.stage1_engine, work.stage2_engine)

        # The runs of the pair the level is planned with decide whether it has a cost, and where a cofactor's is.
        if strict and not fit.ecm.reaches(b1, digits, engines):
            return None

        size = max(digits, next(iter(fit.ecm.sizes(b1, engines)), digits))

        if (estimate := fit.ecm.estimate(b1, work.curves, size, engines)) is None:
            return None

        return Estimate(estimate.total.cost, estimate.total.runs, estimate.total.run_range)

    def _found(self, stage: Stage, digits: int) -> bool:
        """Whether a stage is out of reach at a size (reach), with runs that went in full near enough to cost it from.

        Those runs, for a level of ECM those of the pair of engines it is planned with, must start within
        FOUND_CLAMP_DIGITS of the largest size it is out of reach at, so that it is costed as at the smallest of them
        only where no size between could be measured.

        Returns:
            bool: True if it is.
        """
        if digits > (reach := self.reach(stage.step)):
            return False

        sizes: Sequence[int] = ()

        if stage.level is not None:
            work = self.planned_work(stage.level, digits)

            if (level_fit := ecm_level_fit(self._costs.fits, work.b1)) is not None:
                sizes = level_fit.ecm.sizes(work.b1, (work.stage1_engine, work.stage2_engine))
        elif (fit := self._costs.fits.get(stage.step)) is not None:
            sizes = fit.sizes

        return bool(sizes) and sizes[0] - reach <= FOUND_CLAMP_DIGITS

    def usable(self, step: Step, digits: int) -> float:
        """Give the chance that a tuning run of a step at a size is usable, not finding the factor and stopping early.

        A step that doesn't stop once it finds a factor always is. For one that does, it is the share of its tuning
        runs, on balanced semiprimes, at and near the size (_NEIGHBOURS) that went in full, with theory's chance
        (_found_chance) counting as USABLE_PRIOR_RUNS more, so that a size not yet tried takes theory's, and a few
        runs override it.

        Returns:
            float: The chance.
        """
        if not stops_on_factor(step):
            return 1.0

        with self._lock:
            cached = self._usable.get((step, digits))

        if cached is None:
            runs, unsplit = self._runs_near(step, digits)
            prior = 1 - self._found_chance(step, digits)
            cached = (unsplit + USABLE_PRIOR_RUNS * prior) / (runs + USABLE_PRIOR_RUNS)

            with self._lock:
                self._usable[step, digits] = cached

        return cached

    def reach(self, step: Step) -> int:
        """Give the largest size at which a step that stops once it finds a factor is out of reach, or 0 if none.

        It is out of reach at a size once it has REACH_RUNS tuning runs at and near it (_NEIGHBOURS) and a run there is
        more likely than not to find the factor (usable), and so at any size below, whose factors are smaller still. A
        level of ECM is out of reach wherever a lower level is, as its curves find a factor at least as readily. Tuning
        measures it nowhere it is out of reach, and the model costs it there as at the smallest size it went in full
        (_found).

        Returns:
            int: The size.
        """
        if not stops_on_factor(step):
            return 0

        with self._lock:
            cached = self._reach.get(step)

        if cached is None:
            steps = [step]

            if step.method == "ecm" and step.b1 is not None:
                steps = [Step("ecm", b1) for _, b1 in ECM_CURVES.values() if b1 <= step.b1]

            cached = max((self._own_reach(x) for x in steps), default=0)

            with self._lock:
                self._reach[step] = cached

        return cached

    def _own_reach(self, step: Step) -> int:
        """Give the largest size at which a step's own tuning runs put it out of reach (reach), or 0 if none.

        Returns:
            int: The size.
        """
        if not (made := self._costs.made.get(step)):
            return 0

        sizes = range(min(made) - max(_NEIGHBOURS), max(made) + max(_NEIGHBOURS) + 1)

        return max(
            (d for d in sizes if self._runs_near(step, d)[0] >= REACH_RUNS and 2 * self.usable(step, d) < 1),
            default=0,
        )

    def _runs_near(self, step: Step, digits: int) -> tuple[float, float]:
        """Count a step's tuning runs at and near a size, by distance (_NEIGHBOURS), and those that went in full.

        Returns:
            tuple[float, float]: The runs, and the runs that didn't find the factor.
        """
        made = self._costs.made.get(step, {})
        split = self._costs.split.get(step, {})
        runs = unsplit = 0.0

        for distance, weight in _NEIGHBOURS.items():
            for size in {digits - distance, digits + distance}:
                runs += weight * made.get(size, 0)
                unsplit += weight * (made.get(size, 0) - split.get(size, 0))

        return runs, unsplit

    def _found_chance(self, step: Step, digits: int) -> float:
        """Give theory's chance that a tuning run of a step finds a factor of a balanced semiprime of a size.

        A level of ECM runs a small or a large batch of its curves (ecm_batches), as many of each, with the bounds and
        engines planned there. Its two factors have about half the size's digits each.

        Returns:
            float: The chance, zero for a step that doesn't stop once it finds a factor.
        """
        levels = {b1: level for level, (_, b1) in ECM_CURVES.items()}

        if step.method == "ecm" and step.b1 in levels:
            level = levels[step.b1]

            return sum(self.ecm_found_chance(level, digits, curves) for curves in ecm_batches(level)) / 2
        if step.method in {"rho", "pm1"}:
            chance = pretest_chance(cast("PretestMethod", step.method), self._pretests)
        else:
            return 0.0

        return _balanced_chance(chance, digits)

    def ecm_found_chance(self, level: int, digits: int, curves: int) -> float:
        """Give theory's chance that a run of some curves of a level of ECM finds a balanced semiprime's factor.

        The curves run with the bounds and engines planned at the size (planned_work), as YAFU rounds them.

        Returns:
            float: The chance.
        """
        return _balanced_chance(self._work_chance(self.planned_work(level, digits, curves)), digits)

    def _work_chance(self, work: EcmWork) -> FloatArray:
        """Give the chance curves of ECM find a factor of each size, by their engines' efficiency.

        Returns:
            FloatArray: The chance for each size of factor.
        """
        return ecm_chance(work.b1, work.b2, work.curves, self._efficiency.of((work.stage1_engine, work.stage2_engine)))

    def _partial_stages(
        self, progress: CompositeProgress, digits: int, position: int
    ) -> dict[int, tuple[float, FloatArray]]:
        """Give the cost and chances of each level of ECM from a composite's position that its work has gone partway to.

        The ECM run on a composite, and any a backend reported, take it part of the way to the t-level of each level
        above, so a level a plan starts at runs only the curves that bring it the rest of the way
        (curves_left), and that is what it costs and what its chances are of, the work already run being
        in the composite's posterior. A level that follows another in a plan is costed instead as the levels below it
        leave it (_plan_steps).

        Returns:
            dict[int, tuple[float, FloatArray]]: The cost (infinite if it has none) and chance of finding a factor of
                each size bin, of each stage that is a level of ECM run in part.
        """
        partial: dict[int, tuple[float, FloatArray]] = {}

        if not progress.ecm_work and progress.reported_t_level is None:
            return partial

        for stage in range(max(position, FIRST_ECM_STAGE), len(STAGES)):
            level = cast("int", STAGES[stage].level)

            if (left := self.curves_left(progress, level, digits)) == level_curves(
                level, self.planned_work(level, digits).b2
            ):
                continue

            work = self.planned_work(level, digits, left)
            estimate = self._work_estimate(work, digits, strict=not self._found(STAGES[stage], digits))
            partial[stage] = (math.inf if estimate is None else estimate.cost, self._work_chance(work))

        return partial

    def step_estimate(self, step: Step, digits: int, *, strict: bool = True, threads: int = 1) -> Estimate | None:
        """Estimate a pretest's or a final method's cost at a size, by default on one thread.

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        return self._estimate(self._costs.fits, step, digits, strict=strict, threads=threads)

    @staticmethod
    def _estimate(
        fits: Mapping[Step, StepFit], step: Step, digits: int, *, strict: bool, threads: int = 1
    ) -> Estimate | None:
        """Estimate a step's cost at a size from its fit, as stage_estimate does.

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        if (estimate := FactoringModel._cost_estimate(fits, step, digits, strict=strict, threads=threads)) is None:
            return None

        return Estimate(estimate.cost, estimate.runs, estimate.run_range, threads)

    @staticmethod
    def _cost_estimate(
        fits: Mapping[Step, StepFit], step: Step, digits: int, *, strict: bool, threads: int = 1
    ) -> CostEstimate | None:
        """Estimate a step's cost at a size from its fit, a cofactor's clamped to the sizes run (_clamp).

        Returns:
            CostEstimate | None: The estimate, or None if there is none.
        """
        if (fit := fits.get(step)) is None or (strict and not fit.reaches(digits)):
            return None

        return fit.estimate(_clamp(fits, (step,), digits), threads=threads)

    def stage_duration(self, stage: Stage, digits: int, progress: CompositeProgress | None = None) -> Duration | None:
        """Estimate how long a run of a stage on a composite of a size takes, on one CPU.

        It likely takes the low end of the interval a run lies in, from the stage's estimate (stage_estimate) and its
        spread (_run_spread), and at the longest the high end, where that can be trusted, and otherwise the estimate
        and ESTIMATE_SAFETY times it. A level of ECM on a composite with the given progress runs only the curves left
        to reach its t-level (curves_left).

        Returns:
            Duration | None: The duration, or None if the stage has no estimate at the size.
        """
        if progress is not None and stage.level is not None:
            work = self.planned_work(stage.level, digits, self.curves_left(progress, stage.level, digits))
            estimate = self._work_estimate(work, digits, strict=not self._found(stage, digits))
        else:
            estimate = self.stage_estimate(stage, digits)

        if estimate is None:
            return None

        low, high = self._run_bounds(self._costs.fits.get(stage.step), digits)

        return Duration(estimate.cost * low, estimate.cost * high)

    def ecm_chunks_duration(self, level: int, digits: int, chunks: Sequence[int]) -> Duration | None:
        """Estimate how long chunks of a level of ECM on a composite of a size take, one after another, on one CPU.

        Each chunk's estimate is a run's fixed cost and its curves' (_ecm_curve_cost), taken to the ends of the interval
        a run of the level lies in where that can be trusted, as stage_duration does.

        Args:
            level: The level.
            digits: The composite's size.
            chunks: The curves of each chunk.

        Returns:
            Duration | None: The duration, or None if the level has no estimate at the size.
        """
        if (cost := self._ecm_curve_cost(level, digits, self.planned_work(level, digits))) is None:
            return None

        startup, curve = cost
        total = sum(startup + curves * curve for curves in chunks)
        low, high = self._run_bounds(ecm_level_fit(self._costs.fits, ECM_CURVES[level][1]), digits)

        return Duration(total * low, total * high)

    def _run_bounds(self, fit: StepFit | None, digits: int) -> tuple[float, float]:
        """Give how many times its estimate a run of a step at a size likely takes at least, and at most.

        Returns:
            tuple[float, float]: The ends of the run's interval as multiples of the estimate (_run_spread), or one and
                ESTIMATE_SAFETY where it can't be trusted.
        """
        spread = None if fit is None else self._run_spread(fit, digits)

        return (1.0, ESTIMATE_SAFETY) if spread is None else spread

    def has_costs(self, digits: int) -> bool:
        """Whether any step has a cost near a size.

        Returns:
            bool: True if one has.
        """
        return any(self.stage_estimate(stage, digits) is not None for stage in STAGES) or any(
            estimate is not None for estimate in self.final_estimates(digits).values()
        )

    #
    # Final methods
    #

    def eligible_final_methods(self, digits: int) -> tuple[str, ...]:
        """Give the final methods eligible at a size.

        Returns:
            tuple[str, ...]: The methods.
        """
        return self._config.final_methods.for_digits(digits)

    def final_estimates(self, digits: int) -> dict[str, Estimate | None]:
        """Estimate each eligible final method's cost at a size, on the threads the job limit has it run on.

        Returns:
            dict[str, Estimate | None]: The estimates, None for a method with no cost near the size.
        """
        return {method: self.final_estimate(method, digits) for method in self.eligible_final_methods(digits)}

    def final_estimate(self, method: str, digits: int, *, strict: bool = True) -> Estimate | None:
        """Estimate a final method's cost at a size, on the threads the job limit has it run on (JobSizing.threads).

        The threads are the fewest on which its estimated time, its cost on them spread over them, is within the job
        limit, as it scales at the size (CostEstimate.scaling). A run on several threads costs more than one on one, so
        its estimate is from the fit at those threads, which where the runs near the size had them is from those runs
        directly, whatever the serial share.

        Args:
            method: The method, or "yafu" for YAFU's factor() in yafu mode.
            digits: The size.
            strict: Whether the size is a composite's own, whose cost is estimated only from runs near it, rather than
                a cofactor's, which may lie below every size run, where it is taken at the smallest (_clamp).

        Returns:
            Estimate | None: The estimate, or None if there is none.
        """
        step = Step(method)

        if (single := self._cost_estimate(self._costs.fits, step, digits, strict=strict)) is None:
            return None

        threads = self._sizing.threads(single.cost, single.scaling or ThreadScaling())

        return self._estimate(self._costs.fits, step, digits, strict=strict, threads=threads)

    def _sizing_estimate(self, method: str, digits: int) -> _Sizing | None:
        """Estimate a final method's single-threaded run at a size to size its job by, with how far one may stray.

        The estimate is from runs near the size, a composite below the sizes run taken at the smallest (_clamp), or
        failing those, projected there from the nearest size with runs (CostFit.project), as one explored there may
        be, so that it is sized from what is known rather than not at all. How far a run may stray is given only for
        one from runs near the size (_run_spread).

        Returns:
            _Sizing | None: The estimate, or None if the method has no runs at all.
        """
        fits = self._costs.fits
        step = Step(method)

        if (fit := fits.get(step)) is None:
            return None

        size = _clamp(fits, (step,), digits)

        if (estimate := fit.estimate(size)) is None:
            return _Sizing(fit.project(digits), None, fit, size)

        return _Sizing(estimate, self._run_spread(fit, size), fit, size)

    @staticmethod
    def _longest(sized: _Sizing, threads: int, untrusted: float = 1.0) -> float:
        """Give the longest a run is likely to take on some threads, in seconds, for sizing a job against its deadline.

        It is the high end of its interval (_run_spread) on one thread spread over the threads as the method scales,
        where that can be trusted, and otherwise the estimate itself, times a factor if given. Where the serial share
        was measured near the size, its uncertainty counts too: the fit's own interval at the threads is taken if it
        reaches higher. Where it wasn't, that interval rests on the share's prior alone and soon covers every time, so
        it isn't.

        Args:
            sized: The run's estimate.
            threads: The threads.
            untrusted: The factor the estimate is taken at where its interval can't be trusted.

        Returns:
            float: The time.
        """
        estimate, spread = sized.estimate, sized.spread
        scaling = estimate.scaling or ThreadScaling()
        longest = estimate.cost * (untrusted if spread is None else spread[1]) * scaling.wall_factor(threads)

        if spread is not None and scaling.measured:
            at = sized.fit.estimate(sized.size, threads=threads)

            if at is not None and at.run_range is not None:
                longest = max(longest, at.run_range[1] / threads)

        return longest

    def _run_spread(self, fit: StepFit, digits: int) -> tuple[float, float] | None:
        """Give the interval a single run's cost at a size lies in, as multiples of its estimate, if it can be trusted.

        It is trusted only within the sizes the runs near it cover: beyond them, it rests on the slope's prior, and soon
        covers every time. Of its intervals on one thread and on the threads the runs near the size had, the narrowest
        is taken, so that it holds how runs vary and how well their mean is known, but not how uncertain a serial share
        that wasn't measured is, whose default is cautiously high.

        Returns:
            tuple[float, float] | None: The low and high ends, or None if they can't be trusted.
        """
        key = (fit.step, digits)

        with self._lock:
            if key in self._spreads:
                return self._spreads[key]

        candidates = {1}

        if isinstance(fit, CostFit):
            candidates.update(fit.threads_near(digits))

        best: tuple[float, float] | None = None

        for threads in sorted(candidates):
            estimate = fit.estimate(digits, threads=threads)

            if estimate is None or estimate.extrapolated or estimate.run_range is None:
                best = None
                break

            low, high = (x / estimate.cost for x in estimate.run_range)

            if best is None or high / low < best[1] / best[0]:
                best = (low, high)

        with self._lock:
            self._spreads[key] = best

        return best

    def job_threads(self, runs: Sequence[tuple[str, int]], time_left: float | None = None) -> int:
        """Give the CPUs a job running final methods on composites, one after another, needs.

        They are the fewest on which each run's estimated time is within the job limit (JobSizing.threads), and on
        which the runs' longest likely times together are within the time left before the job's deadline, if any, up
        to max_threads. A run's estimate is from runs near its size, or failing those, from any fit (_sizing_estimate).
        Its longest likely time (_longest) is the high end of its interval where that can be trusted, and otherwise the
        estimate itself, rather than demand every CPU for an uninformed bound. A run with no estimate is taken to take
        no time, and needs every CPU above DEFAULT_NFS_DIGITS, where the built-in policy turns to NFS, which on one
        would take hours, or else one, unless the explorer may explore it, when it is sized by its rough cost, and
        taken to take at most PROBE_SAFETY times that.

        Args:
            runs: Each run's method, "yafu" for YAFU's factor() in yafu mode, and its composite's size.
            time_left: The seconds left before the job would be abandoned, if it has a deadline.

        Returns:
            int: The CPUs, at least one.
        """
        estimated, rough, unsized = self._sized_runs(runs)
        threads = max(
            [
                1,
                *(self._sizing.threads(x.estimate.cost, x.estimate.scaling or ThreadScaling()) for x in estimated),
                *(self._sizing.threads(cost, ThreadScaling()) for cost in rough),
                *(self._config.max_threads if digits > DEFAULT_NFS_DIGITS else 1 for digits in unsized),
            ]
        )

        if time_left is not None:
            while threads < self._config.max_threads and self._longest_job(estimated, rough, threads) > time_left:
                threads += 1

        return threads

    def _sized_runs(self, runs: Sequence[tuple[str, int]]) -> tuple[list[_Sizing], list[float], list[int]]:
        """Sort a job's runs by what sizes them: an estimate (_sizing_estimate), a rough cost (_rough_cost), or neither.

        Returns:
            tuple[list[_Sizing], list[float], list[int]]: The estimates, the rough costs, and the sizes of the runs with
                neither.
        """
        estimated: list[_Sizing] = []
        rough: list[float] = []
        unsized: list[int] = []

        for method, digits in runs:
            if (sized := self._sizing_estimate(method, digits)) is not None:
                estimated.append(sized)
            elif (cost := self._rough_cost(method, digits)) is not None:
                rough.append(cost)
            else:
                unsized.append(digits)

        return estimated, rough, unsized

    def _longest_job(
        self, estimated: Sequence[_Sizing], rough: Sequence[float], threads: int, untrusted: float = 1.0
    ) -> float:
        """Give the longest a job's runs are likely to take, one after another, on some threads, in seconds.

        Args:
            estimated: The runs with estimates (_longest, with the factor for an estimate whose interval is untrusted).
            rough: The rough costs of the runs with none, each taken to take at most PROBE_SAFETY times it.
            threads: The threads.
            untrusted: The factor an estimate whose interval can't be trusted is taken at.

        Returns:
            float: The time.
        """
        factor = ThreadScaling().wall_factor(threads)

        return sum(self._longest(x, threads, untrusted) for x in estimated) + sum(
            PROBE_SAFETY * x * factor for x in rough
        )

    def job_duration(self, runs: Sequence[tuple[str, int]], threads: int) -> Duration | None:
        """Estimate how long a job running final methods on composites, one after another, takes on some threads.

        At the longest, it is as job_threads and may_outlast take it (_longest_job), but an estimate whose interval
        can't be trusted is taken at ESTIMATE_SAFETY times itself, as stage_duration does. It likely takes each run's
        estimate at the low end of its interval where that can be trusted, spread over the threads as the method scales,
        and a run with only a rough cost that cost.

        Args:
            runs: Each run's method, "yafu" for YAFU's factor() in yafu mode, and its composite's size.
            threads: The threads the job holds.

        Returns:
            Duration | None: The duration, or None if a run has neither an estimate nor a rough cost.
        """
        estimated, rough, unsized = self._sized_runs(runs)

        if unsized:
            return None

        likely = sum(
            x.estimate.cost
            * (1.0 if x.spread is None else x.spread[0])
            * (x.estimate.scaling or ThreadScaling()).wall_factor(threads)
            for x in estimated
        ) + sum(x * ThreadScaling().wall_factor(threads) for x in rough)

        return Duration(likely, self._longest_job(estimated, rough, threads, ESTIMATE_SAFETY))

    def longest_cpu_time(self, method: str, digits: int, threads: int = 1) -> float | None:
        """Give the longest CPU time a final method's run on a composite of a size on some threads is likely to use.

        It is the high end of the interval a run lies in where that can be trusted (_run_spread), and otherwise
        ESTIMATE_SAFETY times the estimate, as for job_duration, but only from runs near the size: a cost projected
        from runs far from it, or a rough cost, may be off by orders of magnitude, which a run's limit
        (runaway.cpu_limit) can't be set from. A size below the smallest run is taken at it (_clamp).

        It is in the model's unit of cost, a run's wall time times its threads, which is no less than the CPU time of
        a run that keeps to its threads, and often more, as threads wait. That errs on the side of a looser limit,
        which is what is meant: don't change it to fit CPU time.

        Args:
            method: The method, or "yafu" for YAFU's factor().
            digits: The composite's size.
            threads: The threads the run has.

        Returns:
            float | None: The CPU time, in seconds, or None if no runs are near the size.
        """
        step = Step(method)
        fits = self._costs.fits

        if (fit := fits.get(step)) is None or (
            estimate := self._cost_estimate(fits, step, digits, strict=True, threads=threads)
        ) is None:
            return None

        return estimate.cost * self._run_bounds(fit, _clamp(fits, (step,), digits))[1]

    def stage_cpu_limit(self, stage: Stage, digits: int, progress: CompositeProgress | None = None) -> float | None:
        """Give the CPU time a stage's run on a composite of a size may use before it runs away (runaway.cpu_limit).

        It is from the longest the run is likely to take (stage_duration), a level of ECM running the curves left to
        reach its t-level given the composite's progress, or failing that, from the curves it runs. A stage's job holds
        one CPU, so the run is taken to have one thread.

        Returns:
            float | None: The CPU time, in seconds, or None for trial factoring, which runs no tool.
        """
        if stage.method == "tf":
            return None

        duration = self.stage_duration(stage, digits, progress)

        if stage.level is None:
            return cpu_limit(stage.method, digits, None if duration is None else duration.longest)

        curves = ECM_CURVES[stage.level][0] if progress is None else self.curves_left(progress, stage.level, digits)

        return self._ecm_cpu_limit(stage.level, digits, curves, duration)

    def chunk_cpu_limit(self, level: int, digits: int, curves: int) -> float:
        """Give the CPU time a chunk of curves of a level of ECM may use before it runs away (runaway.cpu_limit).

        It is from the longest the chunk is likely to take (ecm_chunks_duration), or failing that, from its curves.

        Returns:
            float: The CPU time, in seconds.
        """
        return self._ecm_cpu_limit(level, digits, curves, self.ecm_chunks_duration(level, digits, [curves]))

    @staticmethod
    def _ecm_cpu_limit(level: int, digits: int, curves: int, duration: Duration | None) -> float:
        """Give the CPU time a run of curves of a level of ECM may use, from its duration if it has one.

        Returns:
            float: The CPU time, in seconds.
        """
        longest = None if duration is None else duration.longest

        return cpu_limit("ecm", digits, longest, b1=ECM_CURVES[level][1], curves=curves, threads=1)

    def final_cpu_limit(self, method: str, digits: int, threads: int) -> float:
        """Give the CPU time a final method's run may use before it runs away (runaway.cpu_limit).

        Args:
            method: The method, or "yafu" for YAFU's factor().
            digits: The composite's size.
            threads: The threads the run has.

        Returns:
            float: The CPU time, in seconds.
        """
        return cpu_limit(method, digits, self.longest_cpu_time(method, digits, threads), threads=threads)

    def cannot_finish(self, method: str, digits: int, time_left: float) -> bool:
        """Whether a final method's run on a composite of a size is sure to take longer than the time left on any CPUs.

        It is only where its estimate is from at least MIN_SKIP_RUNS runs near the size, within the sizes they cover,
        and even the shortest a single run is likely to take, the low end of its interval, is longer than the time left
        when spread perfectly over max_threads, which no run can beat. A run's single-threaded cost is at least the low
        end on each number of threads the runs near the size had, divided by those threads, as its cost on t threads is
        at most t times it; the largest of these is taken. So neither an assumed nor a weakly fitted serial share counts
        against it, and a number that may yet finish never loses its assignment.

        Args:
            method: The method, or "yafu" for YAFU's factor() in yafu mode.
            digits: The composite's size.
            time_left: The seconds left before the run would be abandoned.

        Returns:
            bool: True if it is.
        """
        if not isinstance(fit := self._costs.fits.get(Step(method)), CostFit):
            return False

        if (estimate := fit.estimate(digits)) is None or estimate.extrapolated or estimate.runs < MIN_SKIP_RUNS:
            return False

        shortest = 0.0

        for threads in fit.threads_near(digits):
            if (at := fit.estimate(digits, threads=threads)) is not None and at.run_range is not None:
                shortest = max(shortest, at.run_range[0] / threads)

        return shortest / self._config.max_threads > time_left

    def may_outlast(self, method: str, digits: int, time_left: float) -> bool | None:
        """Whether a final method's run on a composite of a size may take longer than the time left, on its job's CPUs.

        Unlike cannot_finish, it is cautious: the run is taken to take the longest it is likely to (_longest) on the
        CPUs its job would be given before the deadline (job_threads), and may outlast it if that is longer.

        A method with no runs that the explorer may explore is taken to take PROBE_SAFETY times its rough cost.

        Returns:
            bool | None: True if it may, or None if the method has no runs at all to tell from.
        """
        estimated, rough, unsized = self._sized_runs([(method, digits)])

        if unsized:
            return None

        return self._longest_job(estimated, rough, self.job_threads([(method, digits)], time_left)) > time_left

    def final_order(self, digits: int) -> list[str]:
        """Order the eligible final methods for a size, cheapest first, then those with no cost by the built-in policy.

        Returns:
            list[str]: The methods.
        """
        estimates = self.final_estimates(digits)
        default = self.default_final(digits)

        return sorted(
            estimates,
            key=lambda method: (
                (0, estimate.cost, "")
                if (estimate := estimates[method]) is not None
                else (1, 0.0 if method == default else 1.0, method)
            ),
        )

    def fallbacks(self, digits: int, failed: str, *, explored: bool = False) -> list[str]:
        """Give the final methods to try, cheapest first, after one fails on a composite of a size.

        A method with a cost near the size is tried if it is estimated to cost at most SAMPLE_COST_LIMIT times the one
        that failed, or for one run to explore its cost, the cheapest known, which it stood in for. A method with none
        is tried only if the built-in policy would choose it. So a failed NFS run on a large composite doesn't fall back
        to SIQS, far dearer there, and the number is set aside instead.

        Returns:
            list[str]: The methods.
        """
        estimates = self.final_estimates(digits)
        known = [x.cost for x in estimates.values() if x is not None]
        reference = estimates.get(failed)
        limit = (
            SAMPLE_COST_LIMIT * reference.cost
            if reference is not None
            else (SAMPLE_COST_LIMIT * min(known) if explored and known else None)
        )
        default = self.default_final(digits)

        def allowed(method: str) -> bool:
            if (estimate := estimates[method]) is None:
                return method == default

            return limit is not None and estimate.cost <= limit

        return [method for method in self.final_order(digits) if method != failed and allowed(method)]

    def default_final(self, digits: int) -> str:
        """Give the final method the built-in policy runs at a size: NFS above DEFAULT_NFS_DIGITS, CADO-NFS first.

        Returns:
            str: The method.
        """
        eligible = self.eligible_final_methods(digits)

        if digits > DEFAULT_NFS_DIGITS:
            for method in ("nfs_cado", "nfs_yafu"):
                if method in eligible:
                    return method

        return "siqs" if "siqs" in eligible else eligible[0]

    def decide(
        self,
        progress: CompositeProgress,
        *,
        claim: bool = False,
        time_left: float | None = None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision:
        """Decide what a composite should run next.

        Once a composite is to be finished, the explorer, if any (explore_with), may have it run another final method,
        or a further level of ECM, to explore its cost instead.

        Args:
            progress: The composite's work.
            claim: Whether to claim an exploration, as the composite is about to run it.
            time_left: The seconds left before the composite's job would be abandoned, if it has a deadline, which an
                exploration must not outlast.
            only: The kind of exploration that may be made, if not either: a level of ECM as the stage step decides,
                or a final method as the final step does.
            job: The CPUs the composite's job holds and the final method it was sized for, once it runs (Explorer).

        Returns:
            Decision: The decision.
        """
        digits = len(str(progress.n))
        decision = self._cached_decision(progress, digits)

        if decision.is_final and (explorer := self._explorer) is not None:
            explored = explorer.explore(
                progress, digits, decision, claim=claim, time_left=time_left, only=only, job=job
            )
            return decision if explored is None else explored

        return decision

    def planned(self, progress: CompositeProgress) -> Decision:
        """Decide what a composite should run next, without exploring.

        Returns:
            Decision: The decision.
        """
        return self._cached_decision(progress, len(str(progress.n)))

    def explored(self, decision: Decision, digits: int, *, succeeded: bool) -> None:
        """Tell the explorer, if any, that an exploration claimed ended, and whether it succeeded."""
        if (explorer := self._explorer) is not None:
            explorer.finished(decision, digits, succeeded=succeeded)

    def _rough_cost(self, method: str, digits: int) -> float | None:
        """Give the rough cost the explorer, if any, sizes a final method with no runs by, where it may explore it.

        Returns:
            float | None: The single-threaded cost, in seconds of a CPU, or None if there is none.
        """
        return None if (explorer := self._explorer) is None else explorer.rough_cost(method, digits)

    def _cached_decision(self, progress: CompositeProgress, digits: int) -> Decision:
        """Decide what a composite should run next, apart from exploring, from the cache if it has been decided before.

        Returns:
            Decision: The decision.
        """
        position = stage_position(progress)
        key = (
            digits,
            position,
            progress.completed,
            progress.ecm_work,
            progress.depth_weights,
            progress.reported_t_level,
        )

        with self._lock:
            cached = self._decisions.get(key)

        if cached is None:
            cached = self._best_plan(progress, digits, position)[0]

            with self._lock:
                self._decisions[key] = cached

        return cached

    def _best_plan(
        self, progress: CompositeProgress, digits: int, position: int
    ) -> tuple[Decision, float | None, list[int] | None]:
        """Decide what a composite should run next, apart from exploring, with the stages of the plan it begins.

        Returns:
            tuple[Decision, float | None, list[int] | None]: The decision, the expected cost of completing the
                composite by the plan it begins, and the stages that plan runs while they find nothing, before its
                final method, or None for both where the built-in policy decides.
        """
        final = self.final_order(digits)[0]
        final_cost = self.final_estimate(final, digits)
        due = tf_due(progress)
        default = self._default_decision(digits, position, final, tf_due=due)

        # Without a final cost, or where the built-in policy runs the next stage and it has no cost, the built-in
        # policy decides, as nothing can be compared with it.
        if final_cost is None or self._lacking(digits, position, tf_due=due) is not None:
            return default, None, None

        posterior = self.posterior(progress, digits)
        ran = pretests_run(_STAGE_INDEX[Stage(method)] for method in progress.completed)

        # Where trial factoring is due, every plan begins with it, run whatever finishing the composite would cost.
        best_cost, best_plan = (math.inf if due else final_cost.cost), list[int]()
        limit = final_cost.cost * (1 - _RUN_MARGIN)

        partial = self._partial_stages(progress, digits, position)

        plans = self._plans(digits, position, final_cost.cost, partial, tf_due=due)

        for start in range(0, len(plans), _PLAN_BATCH):
            batch = plans[start : start + _PLAN_BATCH]
            chains = self._chain_values(
                posterior, batch, final_cost.cost, digits, strict=True, partial=partial, ran=ran, forced=due
            )

            # A cofactor a stage of a plan may leave has no final method's cost near its size, so finding a factor
            # can't be valued, and rather than take it as free, the built-in policy decides.
            if bool(np.isnan(chains[:, 0]).any()):
                return default, None, None

            for plan, values in zip(batch, cast("list[list[float]]", chains.tolist()), strict=True):
                if (cost := values[0]) < best_cost * (1 - _RUN_MARGIN):
                    # Each point of the plan runs its stage while that costs less than finishing the composite there,
                    # but for trial factoring, run first in any case.
                    best_cost = cost
                    best_plan = plan[
                        : next((i for i in range(int(due), len(plan)) if not values[i] < limit), len(plan))
                    ]

        # Trial factoring due runs whatever the plans cost, so that it doesn't rest on one being chosen, as none is
        # where every plan costs too much to value.
        if due and not best_plan:
            return default, None, None

        stage = best_plan[0] if best_plan else None

        return Decision(stage=stage, final_method=None if stage is not None else final), best_cost, best_plan

    def fresh_plan(self, digits: int) -> FreshPlan:
        """Give the steps a fresh composite of a size runs while they find nothing, as decide would choose them.

        A stage is taken at a time, deciding again after each, as the plan chosen at a point needn't be the best from
        its later points, where a plan may skip levels of ECM. Each stage's chance is that of finding a factor where it
        runs, the stages before it having found none, a level of ECM's of the curves it runs there, those left to reach
        its t-level. This is what report gives.

        Returns:
            FreshPlan: The plan.
        """
        progress = _fresh_progress(digits)
        stages: list[PlannedStage] = []
        first_cost: float | None = None
        first = True
        lacking: list[Step] = []
        cofactors = 0

        while True:
            position = stage_position(progress)
            decision, cost, plan = self._best_plan(progress, digits, position)

            if first:
                first_cost, first = cost, False

            if plan is None:
                plan = [] if decision.stage is None else [decision.stage]

                if (step := self._lacking(digits, position, tf_due=tf_due(progress))) is None:
                    cofactors = max(cofactors, self.cofactor_gap(digits))
                elif step not in lacking:
                    lacking.append(step)

            if not plan:
                final = decision.final_method or self.final_order(digits)[0]
                return FreshPlan(tuple(stages), final, first_cost, tuple(lacking), cofactors, progress.ecm_work)

            stage = plan[0]
            posterior = self.posterior(progress, digits)
            work = self._stage_work(progress, stage, digits)
            detect = self._detect(stage, digits) if work is None else self._work_chance(work)
            stages.append(PlannedStage(stage, posterior.split_chance(detect), None if work is None else work.curves))
            progress = self._after_stage(progress, stage, digits)

    def report(self, digits: int, reported_t_level: float | None = None) -> Report:
        """Describe what is decided for a fresh composite of a size whose steps all find nothing, for the analyzer.

        Each stage is reported, with its cost and its chance of finding a factor at that point, up to the first that
        isn't run after the last that is, from the first a t-level of ECM the backend reported leaves. The steps are
        those the model decides, without exploring. The expected cost leaves out the stages the built-in policy runs
        with no cost near the size, which are reported with no estimate.

        Args:
            digits: The composite's size.
            reported_t_level: The t-level of ECM the backend reported had been run on the composite, if any.

        Returns:
            Report: The report.
        """
        progress = _fresh_progress(digits, reported_t_level)
        cost = self._best_plan(progress, digits, stage_position(progress))[1]
        stages: list[StageReport] = []

        while True:
            decision = self._cached_decision(progress, digits)
            position = stage_position(progress)
            posterior = self.posterior(progress, digits)
            end = len(STAGES) if decision.stage is None else decision.stage
            skipped = range(position, min(end, FIRST_ECM_STAGE + ecm_max_level(digits) - ECM_MIN_LEVEL + 1))

            for stage in skipped:
                stages.append(self._stage_report(progress, stage, digits, posterior, run=False))

                if decision.stage is None and STAGES[stage].level is not None:
                    break

            if decision.stage is None:
                return Report(tuple(stages), decision, cost)

            stages.append(self._stage_report(progress, decision.stage, digits, posterior, run=True))
            progress = self._after_stage(progress, decision.stage, digits)

    def _after_stage(self, progress: CompositeProgress, stage: int, digits: int) -> CompositeProgress:
        """Give a composite's work once a stage has run on it and found nothing, a level of ECM as planned_work runs it.

        The curves are those production would record, so that the steps after follow as they would there.

        Returns:
            CompositeProgress: The work.
        """
        if (work := self._stage_work(progress, stage, digits)) is None:
            return progress.after(cast("PretestMethod", STAGES[stage].method))

        return progress.after_ecm(work)

    def _stage_work(self, progress: CompositeProgress, stage: int, digits: int) -> EcmWork | None:
        """Give the curves a stage that is a level of ECM runs on a composite: those left to reach its t-level.

        They are as production would record them (planned_work).

        Returns:
            EcmWork | None: The curves, or None for a pretest.
        """
        if (level := STAGES[stage].level) is None:
            return None

        return self.planned_work(level, digits, self.curves_left(progress, level, digits))

    def _stage_report(
        self, progress: CompositeProgress, stage: int, digits: int, posterior: FactorPosterior, *, run: bool
    ) -> StageReport:
        """Describe a stage of a report, a level of ECM as it runs on a composite with the given progress.

        Returns:
            StageReport: The description.
        """
        if (work := self._stage_work(progress, stage, digits)) is None:
            estimate = self.stage_estimate(STAGES[stage], digits)
            detect = self._detect(stage, digits)
        else:
            estimate = self._work_estimate(work, digits, strict=not self._found(STAGES[stage], digits))
            detect = self._work_chance(work)

        return StageReport(stage, estimate, posterior.split_chance(detect), run, None if work is None else work.curves)

    def _lacking(self, digits: int, position: int, *, tf_due: bool) -> Step | None:
        """Give the step whose lack of a cost has the built-in policy decide for a composite of a size at a position.

        It is the final method, where none has a cost near the size, or else the stage the policy runs next, where that
        has none (_best_plan). Where neither lacks one, the policy may still decide for a cofactor's sake
        (cofactor_gap).

        Returns:
            Step | None: The step, or None if neither lacks a cost.
        """
        final = self.final_order(digits)[0]

        if self.final_estimate(final, digits) is None:
            return Step(final)

        default = self._default_decision(digits, position, final, tf_due=tf_due)

        if default.stage is not None and self.stage_estimate(STAGES[default.stage], digits) is None:
            return STAGES[default.stage].step

        return None

    def cofactor_gap(self, digits: int) -> int:
        """Give the largest size below a size whose cofactors have no final method's cost (children_values).

        Returns:
            int: The size, or zero if every smaller size has one.
        """
        for size in range(digits - 1, 1, -1):
            if math.isnan(cast("list[list[float]]", self.children_values(size).tolist())[0][-1]):
                return size

        return 0

    @staticmethod
    def _default_decision(digits: int, position: int, final: str, *, tf_due: bool) -> Decision:
        """Decide by the built-in policy: every pretest, then ECM up to default_ecm_level, then the final method.

        Trial factoring, where due (tf_due), comes first wherever the composite stands.

        Returns:
            Decision: The decision.
        """
        if tf_due:
            return Decision(stage=0)

        if position < FIRST_ECM_STAGE:
            return Decision(stage=position)

        level = ECM_MIN_LEVEL + position - FIRST_ECM_STAGE

        if level <= default_ecm_level(digits) and position < len(STAGES):
            return Decision(stage=position)

        return Decision(final_method=final)

    def posterior(self, progress: CompositeProgress, digits: int | None = None) -> FactorPosterior:
        """Describe what is known of a composite's factors from its work.

        A composite that inherited its work from one factortool split takes the depth weights kept with it, which the
        factor found reweighted (split_weights), or failing those, the backend's. A t-level of ECM the backend reported
        counts as work run on it.

        Returns:
            FactorPosterior: The posterior.
        """
        digits = len(str(progress.n)) if digits is None else digits
        weights = self._depth_weights(progress)
        miss = miss_chance(progress.completed, self._pretests)

        if progress.reported_t_level is not None:
            miss *= reported_miss(progress.reported_t_level)

        for work in progress.ecm_work:
            miss *= 1 - self._work_chance(work)

        return FactorPosterior.fresh(digits, weights).after_miss(miss)

    def split_weights(self, before: CompositeProgress, found_digits: int, run: SplitRun) -> tuple[float, ...]:
        """Give the depth weights of the factors of a composite a run split, reweighted by the factor it found.

        The factor found must have escaped the work run before, and been found by the run: each depth's weight is taken
        times the chance of that, 1 - exp(-E q r) for the factors E expected of its size, the chance q the work before
        missed them, and the chance r the run found them. The rest of the work bears on the factors that are left,
        which their own posterior takes into account.

        Args:
            before: The composite's progress before the run.
            found_digits: The size of the smallest factor the run found.
            run: The run: a pretest, curves of ECM, or a final method, which finds every factor.

        Returns:
            tuple[float, ...]: The weights, by depth.
        """
        digits = len(str(before.n))
        prior = self._depth_weights(before)
        earlier = self.posterior(before.model_copy(update={"depth_weights": None}), digits).expected
        found_bin = np.zeros(factor_bins(digits), dtype=np.float64)
        found_bin[min(found_digits, len(found_bin)) - 1] = 1.0
        weights = prior * -np.expm1(-(earlier @ (found_bin * self._run_detect(run)[: len(found_bin)])))
        values = cast("list[float]", weights.tolist())

        if not sum(values) > 0:
            values = cast("list[float]", prior.tolist())

        return tuple(x / sum(values) for x in values)

    def _depth_weights(self, progress: CompositeProgress) -> FloatArray:
        """Give the depth weights kept with a composite's progress, or the backend's if there are none.

        Weights kept for other depths than DEPTHS, as by a version with another set of them, are ignored.

        Returns:
            FloatArray: The weights.
        """
        if progress.depth_weights is None or len(progress.depth_weights) != len(DEPTHS):
            return self._weights

        return np.array(progress.depth_weights, dtype=np.float64)

    def _run_detect(self, run: SplitRun) -> FloatArray:
        """Give the chance a run finds a factor of each size bin.

        Returns:
            FloatArray: The chances.
        """
        if run == "final":
            return np.ones(MAX_FACTOR_DIGITS, dtype=np.float64)

        if isinstance(run, EcmWork):
            return self._work_chance(run)

        return pretest_chance(run, self._pretests)

    def _plans(
        self,
        digits: int,
        position: int,
        final_cost: float,
        partial: Mapping[int, tuple[float, FloatArray]],
        *,
        tf_due: bool,
    ) -> list[list[int]]:
        """List the plans from a position: each subset of the remaining pretests, then ECM from the next level or above.

        Where trial factoring is due (tf_due), every plan begins with it, and the subsets are of the other pretests.

        A plan may skip the levels of ECM below the one it starts at, which pretesting elsewhere may have made worth
        less than they cost, to run those above. Only stages with a cost near the size are planned, as one without can't
        be valued: the pretests without are left out, and ECM runs up to the highest level worth considering, stopping
        at the first level without. A plan's ECM stops too before the first level costing at least the final method, the
        level the plan starts at costing the curves left on the composite (partial), and each after it the curves left
        once the levels below have run in turn (_stage_cost), as running it costs at least as much as finishing the
        composite, so that it is never run, and the levels above it are never reached from below.

        Returns:
            list[list[int]]: The plans, each a list of stages.
        """
        first = [0] if tf_due else []
        pretests = [
            x
            for x in range(max(position, len(first)), FIRST_ECM_STAGE)
            if self.stage_estimate(STAGES[x], digits) is not None
        ]
        ecm: list[int] = []
        dear: list[bool] = []
        dear_following: list[bool] = []

        for stage in range(max(position, FIRST_ECM_STAGE), FIRST_ECM_STAGE + ecm_max_level(digits) - ECM_MIN_LEVEL + 1):
            if (estimate := self.stage_estimate(STAGES[stage], digits)) is None:
                break

            ecm.append(stage)
            dear.append((partial[stage][0] if stage in partial else estimate.cost) >= final_cost)
            dear_following.append(self._stage_cost(stage, digits, strict=True, following=True) >= final_cost)

        # Each start's levels, up to the first too dear to run, as levels above one too dear may not be.
        runs: list[list[int]] = [] if ecm else [[]]

        for start in range(len(ecm)):
            if not dear[start]:
                end = next((i for i in range(start + 1, len(ecm)) if dear_following[i]), len(ecm))
                runs.append(ecm[start:end])

        plans = [
            [*first, *subset, *levels]
            for count in range(len(pretests), -1, -1)
            for subset in itertools.combinations(pretests, count)
            for levels in runs or [[]]
        ]

        return [plan for plan in plans if plan]

    def _stage_cost(self, stage: int, digits: int, *, strict: bool, following: bool = False) -> float:
        """Give a stage's cost at a size, or infinity if it has none, so that it is never run.

        A level of ECM that follows the level below it runs only the curves left once the levels below have run in turn
        (_ladder), nothing if they have reached it already, and otherwise its own.

        Returns:
            float: The cost, in seconds of a CPU.
        """
        level = STAGES[stage].level

        if not following or level is None:
            estimate = self.stage_estimate(STAGES[stage], digits, strict=strict)

            return math.inf if estimate is None else estimate.cost

        key = (stage, digits, strict)

        with self._lock:
            cached = self._following.get(key)

        if cached is not None:
            return cached

        if (work := self._ladder(digits)[level]) is None:
            cost = 0.0
        else:
            estimate = self._work_estimate(work, digits, strict=strict and not self._found(STAGES[stage], digits))
            cost = math.inf if estimate is None else estimate.cost

        with self._lock:
            self._following[key] = cost

        return cost

    def _detect(self, stage: int, digits: int, *, following: bool = False) -> FloatArray:
        """Give the chance a stage finds a factor of each size bin of a composite of a size.

        A level of ECM is taken to run the curves planned_work gives, its own, or where it follows the level below it,
        those left once the levels below have run in turn (_ladder), none if they have reached it already.

        Returns:
            FloatArray: The chances.
        """
        stage_info = STAGES[stage]
        following = following and stage_info.level is not None

        with self._lock:
            cached = self._detects.get((stage, digits, following))

        if cached is not None:
            return cached

        if stage_info.level is None:
            detect = pretest_chance(cast("PretestMethod", stage_info.method), self._pretests)
        elif not following:
            detect = self._work_chance(self.planned_work(stage_info.level, digits))
        elif (work := self._ladder(digits)[stage_info.level]) is None:
            detect = np.zeros(MAX_FACTOR_DIGITS, dtype=np.float64)
        else:
            detect = self._work_chance(work)

        with self._lock:
            self._detects[stage, digits, following] = detect

        return detect

    def _ladder(self, digits: int) -> dict[int, EcmWork | None]:
        """Give the curves each level of ECM runs on a fresh composite of a size that runs every level in turn.

        Each runs the curves left to reach its t-level (curves_left), as YAFU rounds them (planned_work), so that a
        level the rounded curves below it have reached already runs none.

        Returns:
            dict[int, EcmWork | None]: The curves of each level, or None for one that runs none.
        """
        with self._lock:
            cached = self._ladders.get(digits)

        if cached is not None:
            return cached

        progress = _fresh_progress(digits)
        ladder: dict[int, EcmWork | None] = {}

        for level in ECM_CURVES:
            if progress.ecm_level >= level:
                ladder[level] = None
            else:
                work = ladder[level] = self.planned_work(level, digits, self.curves_left(progress, level, digits))
                progress = progress.after_ecm(work)

        with self._lock:
            self._ladders[digits] = ladder

        return ladder

    def following_estimate(self, level: int, digits: int) -> Estimate | None:
        """Estimate the cost of a level of ECM on a composite of a size that ran each level below it in turn (_ladder).

        Returns:
            Estimate | None: The estimate, zero for a level the levels below have reached already, or None if there is
                none.
        """
        if (work := self._ladder(digits)[level]) is None:
            return Estimate(0.0)

        return self._work_estimate(work, digits, strict=not self._found(Stage("ecm", level), digits))

    def curves_after(self, plan: FreshPlan, level: int, digits: int) -> int:
        """Give the curves of a level of ECM left to reach its t-level once a fresh composite's plan has run.

        Returns:
            int: The curves (curves_left).
        """
        return self.curves_left(_fresh_progress(digits).model_copy(update={"ecm_work": plan.ecm_work}), level, digits)

    def curves_left(self, progress: CompositeProgress, level: int, digits: int) -> int:
        """Give the curves of a level of ECM that bring a composite's work up to the level's t-level.

        They run with the B2 the composite's last run of the level's B1 had, as YAFU chooses the same again, or failing
        one, the B2 planned at the size (planned_work), so that a level whose runs fell short of it on a smaller B2 than
        planned runs the rest in one go.

        Returns:
            int: The curves, or those that alone reach the level if the composite has already reached it.
        """
        b1 = ECM_CURVES[level][1]
        b2 = next(
            (work.b2 for work in reversed(progress.ecm_work) if work.b1 == b1 and work.b2 is not None),
            self.planned_work(level, digits).b2,
        )

        return level_curves_left(progress, level, b2)

    def planned_work(self, level: int, digits: int, curves: int | None = None) -> EcmWork:
        """Give the curves a level of ECM is taken to run on a composite of a size, as production would record them.

        They are those given, or by default those that alone reach the level's t-level with the B2 planned
        (progress.level_curves), as YAFU rounds them for its engine of stage 1 (costs.ecm_at_once), with the B2 and
        engines the runs of its B1 nearest the size had. Failing any, they have GMP-ECM's default B2 and the engines of
        the runs of ECM nearest the B1 and size (costs.EcmFit.engines_near), or with none near either, unknown engines,
        whose efficiency is that of every engine.

        Returns:
            EcmWork: The curves.
        """
        b1 = ECM_CURVES[level][1]
        engines: Engines = (None, None)
        b2: int | None = None

        if bounds := self._ecm_bounds.get(b1):
            bound = min(bounds, key=lambda x: abs(x.digits - digits))
            b2, engines = bound.b2, bound.engines
        elif (fit := ecm_level_fit(self._costs.fits, b1)) is not None:
            engines = fit.ecm.engines_near(b1, digits) or engines

        curves = level_curves(level, b2) if curves is None else curves

        return EcmWork(
            b1=b1,
            curves=ecm_run_curves(curves, ecm_at_once(engines[0])),
            b2=b2,
            stage1_engine=engines[0],
            stage2_engine=engines[1],
        )

    def ecm_chunks(self, level: int, digits: int, curves: int) -> tuple[int, ...]:
        """Divide curves of a level of ECM on a composite of a size into chunks, each to run as a single-threaded job.

        A level is divided only where an estimate at the size says its curves take longer than ECM_CHUNK_SECONDS in all,
        fixed cost included, as without one, the engine and so the curves YAFU rounds a chunk up to aren't known either.
        A chunk is then a whole number of the curves YAFU runs at once (costs.ecm_at_once) for the engine planned_work
        gives, sized to take about ECM_CHUNK_SECONDS by the estimate of a curve's cost, and the chunks are as even as
        can be, and as few as that allows. Curves not divided, as are those that would make only one chunk, are one, of
        the curves as given, which YAFU rounds itself. Several chunks' curves add up to the curves as YAFU would round
        them.

        Each chunk pays a run's fixed cost, where the level's cost (stage_estimate) counts it once, which is negligible
        beside a minute of curves, and the cost model is left to count it once.

        Args:
            level: The level.
            digits: The composite's size.
            curves: The curves to run.

        Returns:
            tuple[int, ...]: The curves of each chunk.
        """
        work = self.planned_work(level, digits)
        at_once = ecm_at_once(work.stage1_engine)
        units = -(-curves // at_once)
        cost = self._ecm_curve_cost(level, digits, work)

        if cost is None or (curve := cost[1]) <= 0 or cost[0] + units * at_once * curve <= ECM_CHUNK_SECONDS:
            return (curves,)

        per_chunk = max(1, round(ECM_CHUNK_SECONDS / (at_once * curve)))

        if (count := -(-units // per_chunk)) <= 1:
            return (curves,)

        base, extra = divmod(units, count)

        return tuple((base + (index < extra)) * at_once for index in range(count))

    def _ecm_curve_cost(self, level: int, digits: int, work: EcmWork) -> tuple[float, float] | None:
        """Estimate a run's fixed cost and a curve's in a run of a level of ECM on a composite of a size.

        It is the estimate stage_estimate takes a level's cost from, for the curves planned_work gives.

        Returns:
            tuple[float, float] | None: The fixed cost and a curve's, in seconds of a CPU, or None if there is no
                estimate at the size.
        """
        b1 = ECM_CURVES[level][1]
        engines = (work.stage1_engine, work.stage2_engine)

        if (
            (fit := ecm_level_fit(self._costs.fits, b1)) is None
            or not fit.ecm.reaches(b1, digits, engines)
            or (estimate := fit.ecm.estimate(b1, work.curves, digits, engines)) is None
        ):
            return None

        return estimate.startup, max(0.0, estimate.total.cost - estimate.startup) / work.curves

    def _chain_values(  # ruff: ignore[too-many-parameters] (The plans and where they start from)
        self,
        posterior: FactorPosterior,
        plans: Sequence[Sequence[int]],
        final_cost: float,
        digits: int,
        *,
        strict: bool,
        partial: Mapping[int, tuple[float, FloatArray]] | None = None,
        ran: int = 0,
        forced: bool = False,
    ) -> FloatArray:
        """Give the expected cost of completing a composite from each point of each of some plans.

        The costs are found by backward induction.

        At each point, the composite either runs the plan's next stage, or is finished, whichever is cheaper, or where
        strict is unset, as for a cofactor's chain, which has no plans to choose among, skips a level of ECM, taken as
        costing what going on from the next point does. A stage that finds a factor leaves a cofactor to complete, from
        the stage after it (_child_costs). Where that cofactor's cost isn't known, a cofactor's chain skips a level of
        ECM, and otherwise the cost from that point on isn't known either.

        The points after a skipped level count it as run, which a later level, finding much of what it would have,
        mostly makes good. A pretest finds factors the levels of ECM don't all find, so a cofactor's chain doesn't skip
        one, and runs instead each subset of its pretests (children_values).

        The first level of ECM a plan runs takes its cost and chances from partial where it has them, as a level the
        composite's work has gone partway to does (_partial_stages), and each level after it from the curves left once
        the levels below have run in turn (_plan_steps). The cofactors a plan's steps leave have run the pretests the
        composite ran before the plans (ran, as pretests_run gives it) as well as the plan's.

        The plans are valued together, each shorter one padded at its end with points that cost nothing and find
        nothing, which leave the final method's cost there as it is. With forced, each plan's first stage runs whatever
        finishing the composite would cost, as trial factoring does where it is due.

        Returns:
            FloatArray: The cost from each point of each plan, the last of a plan's being the final method's, the same
                past its end, and NaN where it isn't known.
        """
        length = max((len(plan) for plan in plans), default=0)
        values = np.full((len(plans), length + 1), final_cost, dtype=np.float64)

        if not length:
            return values

        costs, detects, pretests, next_stages = self._plan_steps(
            plans, length, digits, strict=strict, partial=partial, ran=ran
        )
        points = chain_points(posterior, detects)
        children = self._child_costs(points, pretests, next_stages, digits)

        with np.errstate(invalid="ignore"):
            for i in range(length - 1, -1, -1):
                after = values[:, i + 1]
                run = costs[:, i] + children[:, i] + (1 - points.splits[:, i]) * after
                unknown = np.isnan(run)
                known = np.minimum(final_cost, run)

                if forced and i == 0:
                    values[:, i] = run
                elif strict:
                    values[:, i] = np.where(unknown, math.nan, known)
                else:
                    skips = next_stages[:, i] > FIRST_ECM_STAGE
                    skipped = np.minimum(final_cost, after)
                    values[:, i] = np.where(skips, np.where(unknown, skipped, np.minimum(known, after)), known)

        return values

    def _plan_steps(  # ruff: ignore[too-many-parameters] (The plans, how their steps are costed and what came before)
        self,
        plans: Sequence[Sequence[int]],
        length: int,
        digits: int,
        *,
        strict: bool,
        partial: Mapping[int, tuple[float, FloatArray]] | None,
        ran: int,
    ) -> tuple[FloatArray, FloatArray, npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """Lay out the steps of some plans for _chain_values, each padded to a length with steps that do nothing.

        The pretests run by each step count those the composite ran before the plans (ran, as pretests_run gives it). A
        level of ECM that follows another in its plan runs the curves left once the levels below have run in turn, and
        the first runs its curves left on the composite (partial), or its own.

        Returns:
            tuple[FloatArray, FloatArray, npt.NDArray[np.intp], npt.NDArray[np.intp]]: By plan and step, the cost, the
                chance of finding a factor of each size bin, the pretests run by then (pretests_run), and the next
                stage.
        """
        partial = partial or {}
        detects = np.zeros((len(plans), length, factor_bins(digits)), dtype=np.float64)
        costs = np.zeros((len(plans), length), dtype=np.float64)
        pretests = np.full((len(plans), length), ran, dtype=np.intp)
        next_stages = np.full((len(plans), length), len(STAGES), dtype=np.intp)

        for p, plan in enumerate(plans):
            for i, stage in enumerate(plan):
                following = i > 0 and plan[i - 1] >= FIRST_ECM_STAGE

                if stage in partial and not following:
                    costs[p, i], detect = partial[stage]
                else:
                    costs[p, i] = self._stage_cost(stage, digits, strict=strict, following=following)
                    detect = self._detect(stage, digits, following=following)

                detects[p, i] = detect[: detects.shape[-1]]
                pretests[p, i] = ran | pretests_run(plan[: i + 1])
                next_stages[p, i] = stage + 1

        return costs, detects, pretests, next_stages

    def _child_costs(
        self, points: ChainPoints, pretests: npt.NDArray[np.intp], next_stages: npt.NDArray[np.intp], digits: int
    ) -> FloatArray:
        """Give the expected cost of completing what each step of a chain leaves, times the chance it finds a factor.

        A factor found is taken as prime, and the cofactor is composite unless none of the factors still expected lie
        below half its size. A composite cofactor costs what one of its size does from the stage after the one that
        found the factor, having run the pretests the composite has (children_values).

        Args:
            points: The chain's points.
            pretests: The pretests run by each step, as pretests_run gives them, by chain and step.
            next_stages: The stage after each step's, by chain and step.
            digits: The composite's size.

        Returns:
            FloatArray: The cost of each step, by chain and step, in seconds of a CPU, NaN where a cofactor it may leave
                has no cost.
        """
        cofactor_values, cofactor_bins = self._cofactors(digits)
        values = np.moveaxis(cofactor_values[:, pretests, next_stages], 0, -1)[..., np.newaxis, :]
        weights = points.found * -np.expm1(-points.left[..., cofactor_bins])
        unknown = np.isnan(values)
        costs = np.sum(weights * np.where(unknown, 0.0, values), axis=(-2, -1))

        return np.where(np.any((weights > 0) & unknown, axis=(-2, -1)), math.nan, costs)

    def _cofactors(self, digits: int) -> tuple[FloatArray, npt.NDArray[np.intp]]:
        """Give the cofactors a factor of each size bin leaves a composite of a size: their costs and bins.

        Returns:
            tuple[FloatArray, npt.NDArray[np.intp]]: The cost of completing each cofactor from each stage, having run
                each set of pretests (children_values), by the found factor's size bin, and the index of the last size
                bin of factor each cofactor may have, below which a factor left makes it composite.
        """
        with self._lock:
            cached = self._cofactor_costs.get(digits)

        if cached is not None:
            return cached

        cofactor_digits = [max(1, digits - s) for s in range(1, factor_bins(digits) + 1)]
        values = np.stack([self.children_values(d) for d in cofactor_digits])
        bins = np.array([min(factor_bins(digits), factor_bins(d)) for d in cofactor_digits], dtype=np.intp) - 1
        cached = (values, bins)

        with self._lock:
            self._cofactor_costs[digits] = cached

        return cached

    def children_values(self, digits: int) -> FloatArray:
        """Give the expected cost of completing a composite cofactor of a size from each stage, after some pretests.

        It is taken to have had no pretesting elsewhere and every level of ECM before, to run the subset of its
        remaining pretests that costs least, then to skip any level of ECM not worth running (_chain_values), and a cost
        below every size a step has runs at is taken at the smallest, as a cofactor may be smaller than any size run
        (_clamp). A stage with no cost isn't run (_stage_cost). Its final method's cost is bounded by that of a larger
        size where none is near its own (_cofactor_final_cost), and with none there either, the cofactor's cost isn't
        known: it is never taken as free, which would make finding a factor seem to finish the composite.

        Returns:
            FloatArray: The cost by the pretests run, as pretests_run gives them, of which only those before the stage
                count, and from each stage, by index into STAGES, and from past them all, NaN where unknown.
        """
        with self._lock:
            cached = self._children.get(digits)

        if cached is not None:
            return cached

        values = np.zeros((PRETEST_SETS, len(STAGES) + 1), dtype=np.float64)

        if digits >= 2:  # ruff: ignore[magic-value-comparison] (The smallest composite has a digit)
            for smaller in range(2, digits):
                _ = self.children_values(smaller)

            final_cost = self._cofactor_final_cost(digits)

            if math.isnan(final_cost):
                values[:] = math.nan
            else:
                values[:] = self._cofactor_chains(digits, final_cost)

        values.flags.writeable = False

        with self._lock:
            self._children[digits] = values

        return values

    def _cofactor_chains(self, digits: int, final_cost: float) -> FloatArray:
        """Value a cofactor's chains, each running a set of pretests and then ECM, for children_values.

        From a pretest, the cofactor runs the cheapest subset of those from it, and from a level of ECM, it goes on,
        having run those its set did.

        Returns:
            FloatArray: The costs, as children_values gives them.
        """
        ecm = range(FIRST_ECM_STAGE, FIRST_ECM_STAGE + ecm_max_level(digits) - ECM_MIN_LEVEL + 1)
        sets = [
            subset
            for count in range(FIRST_ECM_STAGE + 1)
            for subset in itertools.combinations(range(FIRST_ECM_STAGE), count)
        ]
        posterior = FactorPosterior.fresh(digits, theoretical_weights())
        chains = cast(
            "list[list[float]]",
            self._chain_values(posterior, [[*x, *ecm] for x in sets], final_cost, digits, strict=False).tolist(),
        )
        values = np.full((PRETEST_SETS, len(STAGES) + 1), final_cost, dtype=np.float64)

        for chain, pretests in zip(chains, sets, strict=True):
            levels = chain[len(pretests) : len(pretests) + len(ecm)]
            values[pretests_run(pretests), FIRST_ECM_STAGE : FIRST_ECM_STAGE + len(ecm)] = levels

        for run in range(PRETEST_SETS):
            for stage in range(FIRST_ECM_STAGE):
                before = tuple(x for x in range(stage) if run >> x & 1)
                starts = [
                    chain[len(before)]
                    for chain, pretests in zip(chains, sets, strict=True)
                    if pretests[: len(before)] == before and all(x >= stage for x in pretests[len(before) :])
                ]
                # Where every subset's cost is unknown, so is the cost.
                values[run, stage] = min((x for x in starts if not math.isnan(x)), default=math.nan)

        return values

    def _cofactor_final_cost(self, digits: int) -> float:
        """Give the cost of finishing a cofactor of a size with the cheapest final method eligible at it.

        Where none has a cost near the size, as between runs far apart, it is bounded from above by their cheapest at
        the nearest larger size where one has, as a smaller composite costs no more.

        Returns:
            float: The cost, in seconds of a CPU, or NaN if no larger size has one either.
        """
        methods = self.eligible_final_methods(digits)
        fits = [fit for method in methods if (fit := self._costs.fits.get(Step(method))) is not None]
        top = max((fit.sizes[-1] + NEAR_DIGITS for fit in fits), default=digits)

        for size in range(digits, top + 1):
            costs = [
                estimate.cost
                for method in methods
                if (estimate := self.final_estimate(method, size, strict=False)) is not None
            ]

            if costs:
                return min(costs)

        return math.nan
