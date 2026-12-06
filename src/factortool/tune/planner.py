# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Deciding which run tuning makes next, from the costs fitted so far."""

from __future__ import annotations

import dataclasses
import math

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args, override

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from factortool.config import FinalMethods
    from factortool.costs import CostEstimate, StepFit

from factortool.constants import ECM_CURVES, FINAL_METHOD_NAMES
from factortool.costs import ECM_BATCH_CURVES, ECM_STARTUP, NEAR_DIGITS, Step, ecm_estimate
from factortool.model import SAMPLE_COST_LIMIT, ecm_max_level
from factortool.util import format_count

TuneMethod = Literal["tf", "rho", "pm1", "ecm", "siqs", "nfs_yafu", "nfs_cado"]

TUNE_METHODS: tuple[TuneMethod, ...] = get_args(TuneMethod)

PRETESTS: tuple[TuneMethod, ...] = ("tf", "rho", "pm1")

METHOD_NAMES: dict[str, str] = {
    "tf": "TF",
    "rho": "Rho",
    "pm1": "P-1",
    "ecm_startup": "ECM start-up",
    "ecm": "ECM",
    **FINAL_METHOD_NAMES,
}

# How close an estimate must be to the cost it is for, as a share of it, for its interval to be narrow enough, unless
# tuning is asked for another precision. SIQS and NFS take 10-20% more or less on one number than on another of
# the same size, as their time depends on the number, so knowing their means more closely chooses little better.
DEFAULT_PRECISION = 0.1

# The fewest effective degrees of freedom a fit near a size may have for its estimate there to count as known closely,
# its noise prior's included. With fewer, a few runs that happen to agree give a residual variance too small, and so an
# interval too narrow, to rely on.
MIN_SETTLED_DOF = 10

# A level of ECM costing more than this multiple of the cheapest final method at a size is never worth running there,
# as finishing the composite outright costs less, so it isn't tuned there.
ECM_FINAL_MARGIN = 1.25

# The sizes a step is first run at, spread across the sizes it is needed at, before it can be fitted.
FIRST_SIZES = 3

# The share of the sizes a step is needed at between the sizes it is first run at.
FIRST_SIZE_SPACING = 0.1

# The most a provisional run may be estimated to cost, as a multiple of the dearest run needed whose cost is known, so
# that it doesn't hold a CPU much longer than the runs needed do.
PROVISIONAL_COST_LIMIT = 2.0

# The runs a step that stops once it finds a factor needs at a size before it can be found out of reach there, as more
# than half of them found one. Its cost there can't be measured, as too few of its runs go in full, and the composite's
# factor is within its reach there, so its cost run in full doesn't matter.
REACH_RUNS = 8


@dataclass(frozen=True)
class Sample:
    """A run for tuning to make: a step at a size, and for ECM, the level whose curves it runs."""

    step: Step
    digits: int
    level: int | None = None

    @override
    def __str__(self) -> str:
        """Describe the sample for the log.

        Returns:
            str: The description.
        """
        name = METHOD_NAMES[self.step.method]

        if self.level is not None:
            b1 = ECM_CURVES[self.level][1]
            name = f"{name} t{self.level} ({format_count(ecm_batch(self.level), 'curve')} of B1 = {b1})"

        return f"{name} at {self.digits} digits"


@dataclass(frozen=True)
class Need:
    """A run tuning still needs, and how soon: the cheapest first, and before them, those of steps not yet fitted.

    A fitted step may need several more runs, which can be made at once, on different composites.
    """

    sample: Sample
    priority: float

    # How many runs of the step may be made at once: about as many as it still needs.
    count: int = 1

    # The run's estimated cost, in seconds of a CPU, if its step is fitted.
    cost: float | None = None

    # Whether the run may be needed only once the runs being made end, and is made on a CPU those leave idle.
    provisional: bool = False


def ecm_step(level: int) -> Step:
    """Give the step of a level of ECM, whose curves' cost depends only on their B1.

    Returns:
        Step: The step.
    """
    return Step("ecm", ECM_CURVES[level][1])


def ecm_batch(level: int) -> int:
    """Give the curves a tuning run of a level of ECM asks for: the level's, up to ECM_BATCH_CURVES.

    Returns:
        int: The curves.
    """
    return min(ECM_CURVES[level][0], ECM_BATCH_CURVES)


def ecm_level_estimate(fits: Mapping[Step, StepFit], level: int, digits: int) -> CostEstimate | None:
    """Estimate the cost of a level of ECM run in full at a size, as factortool runs it, YAFU's start-up included.

    Where the level has no runs of ECM near its B1 and the size, its estimate is projected there (EcmFit.project).

    Returns:
        CostEstimate | None: The estimate, or None if the level isn't fitted, having no runs of ECM near its B1.
    """
    curves, b1 = ECM_CURVES[level]
    estimate = ecm_estimate(fits, b1, curves, digits, extrapolate=True)

    return None if estimate is None else estimate.total


class Planner:
    """Decides which runs tuning still needs, until every cost that decides how numbers are factored is known.

    The pretests are needed across the sizes tuned. A size is settled for the final methods once every one that may be
    the cheapest there is known closely, the cheapest included, as its cost also decides ECM's levels: a method
    clearly dearer than the cheapest needn't be. ECM's levels are needed at each size from the lowest up to the first
    that costs more than the cheapest final method there, or that has no runs near the size, once the size is settled
    for the final methods, so they come first. ECM's runs are batches of a few curves, so that few find the composite's
    factor, and every level's cost is from one fit of the runs of ECM near its B1 (costs.EcmFit), which takes YAFU's
    start-up from its own runs, so the start-up comes before them. Where the start-up's error is most of a level's, it
    is run rather than the level.
    A step that stops once it finds a factor is fitted only from runs that didn't, and isn't needed at a size, or any
    below, once it is out of reach there (REACH_RUNS). A cost is known closely once the interval for its mean is
    within the precision asked for, from a fit with at least MIN_SETTLED_DOF degrees of freedom. A step goes no more
    than NEAR_DIGITS beyond its runs at a time, and once every run needed is being made, the CPUs left over make runs
    that may be needed once those end (next_need). A step's cost at a size with no runs near it, which the model leaves
    unknown, is projected there from the nearest that has (CostFit.project), to decide where its runs go next.
    """

    def __init__(
        self,
        min_digits: int,
        max_digits: int,
        methods: Collection[str],
        final_methods: FinalMethods,
        precision: float = DEFAULT_PRECISION,
    ) -> None:
        """Initialize the planner for the sizes and methods to tune.

        Args:
            min_digits: The smallest size to tune.
            max_digits: The largest size to tune.
            methods: The methods to run, which may be fewer than those whose costs decide the others' sizes.
            final_methods: The final methods eligible at each size.
            precision: How close each estimate must be to its cost, as a share of it.
        """
        self._precision: float = precision
        self._sizes: range = range(min_digits, max_digits + 1)
        self._methods: frozenset[str] = frozenset(methods)
        self._final_methods: FinalMethods = final_methods

    def needs(
        self,
        fits: Mapping[Step, StepFit],
        sampled: Mapping[Step, Collection[int]],
        split: Mapping[Step, Collection[int]] | None = None,
        *,
        reached: Mapping[Step, Collection[int]] | None = None,
        unsettled_ecm: bool = False,
    ) -> list[Need]:
        """List the runs still needed, one or two for each step that needs any, soonest first.

        Args:
            fits: The fit of each step that has one.
            sampled: The sizes each step has been run at, or is being run at, with repeats.
            split: The sizes at which each step's runs found a factor and stopped early, with repeats.
            reached: Further sizes to take each step as having runs at, when it is needed beyond its runs, as those
                of runs being made.
            unsettled_ecm: Whether ECM's levels are needed at sizes whose final methods aren't known closely too
                (_ecm_limits).

        Returns:
            list[Need]: The runs.
        """
        needs: list[Need] = []
        split = split or {}
        reached = reached or {}

        every_size = list(self._sizes)

        for pretest in PRETESTS:
            if pretest in self._methods:
                sizes = self._within_reach(Step(pretest), every_size, sampled, split)
                needs.extend(self._step_need(Step(pretest), sizes, sizes, fits, sampled, reached=reached))

        for final, sizes in self._final_sizes(fits).items():
            if final in self._methods:
                usable = [d for d in self._sizes if final in self.eligible_final_methods(d)]
                needs.extend(self._step_need(Step(final), sizes, usable, fits, sampled, reached=reached))

        if "ecm" in self._methods:
            levels, startup_sizes = self._ecm_walk(fits, sampled, split, unsettled=unsettled_ecm)
            usable = self._within_reach(ECM_STARTUP, every_size, sampled, split)
            needs.extend(self._step_need(ECM_STARTUP, startup_sizes, usable, fits, sampled, reached=reached))
            reach = self._ecm_reach(sampled, split)

            for level, sizes in levels.items():
                usable = [d for d in self._sizes if ecm_max_level(d) >= level and d > reach[level]]
                needs.extend(
                    self._step_need(ecm_step(level), sizes, usable, fits, sampled, level=level, reached=reached)
                )

        return sorted(needs, key=lambda need: (need.priority, need.sample.digits, str(need.sample)))

    def next_need(
        self,
        fits: Mapping[Step, StepFit],
        sampled: Mapping[Step, Collection[int]],
        running: Collection[Sample],
        split: Mapping[Step, Collection[int]] | None = None,
        provisional: Collection[Sample] = (),
    ) -> Need | None:
        """Choose the next run to make: the soonest needed that isn't already running as often as it is needed.

        A step's runs aren't started beyond the number it still needs, counting its provisional runs only where they
        are at the size it is needed at, so that they never take a CPU from a run needed (_running_short).

        Once every run needed is being made, a run that may be needed once they end is made provisionally, the soonest
        first, rather than leave a CPU idle, so that a series of runs each needed only once the one before it ends
        isn't made one at a time: a step needed beyond its runs is run beyond its run needed there too, but no further,
        as each run further is estimated from a fit further from its runs, and ECM is run where the final methods
        aren't yet known closely. It mustn't be estimated to cost more than PROVISIONAL_COST_LIMIT times the dearest
        run needed whose cost is known, so that it doesn't hold a CPU long after those end, and a run whose cost isn't
        known, of a step not yet fitted, isn't made provisionally. Nothing is made once no run is needed.

        Args:
            fits: The fit of each step that has one.
            sampled: The sizes each step has been run at, or is being run at, with repeats.
            running: The runs being made.
            split: The sizes at which each step's runs found a factor and stopped early, with repeats.
            provisional: Those of the runs being made that were made provisionally, with repeats.

        Returns:
            Need | None: The run, or None if none is to be made.
        """
        needs = self.needs(fits, sampled, split)
        need = next((x for x in needs if self._running_short(x, fits, running, provisional)), None)

        if need is not None or not (costs := [x.cost for x in needs if x.cost is not None]):
            return need

        limit = PROVISIONAL_COST_LIMIT * max(costs)
        needed = {x.sample for x in needs}
        reached: dict[Step, list[int]] = {}

        for x in needs:
            reached.setdefault(x.sample.step, []).append(x.sample.digits)

        return next(
            (
                dataclasses.replace(x, provisional=True)
                for x in self.needs(fits, sampled, split, reached=reached, unsettled_ecm=True)
                if x.sample not in needed
                and x.cost is not None
                and x.cost <= limit
                and sum(r == x.sample for r in running) < x.count
            ),
            None,
        )

    @staticmethod
    def _running_short(
        need: Need, fits: Mapping[Step, StepFit], running: Collection[Sample], provisional: Collection[Sample] = ()
    ) -> bool:
        """Whether a run needed isn't being made as often as its step needs.

        A fitted step's runs being made beyond the sizes it has runs at count towards its need beyond them, which is
        made once at a time wherever it moves to, and those within them towards its need within them, which is made at
        a size it moves to at once. All of a step's runs count towards the need of a step not yet fitted. A provisional
        run counts only if it is of the run needed itself.

        Returns:
            bool: True if it isn't.
        """
        sample = need.sample
        counted = Counter(running)
        counted.subtract(r for r in provisional if r != sample)
        running = list(counted.elements())

        if (fit := fits.get(sample.step)) is None:
            return sample not in running or sum(r.step == sample.step for r in running) < need.count

        def within(digits: int) -> bool:
            return fit.sizes[0] <= digits <= fit.sizes[-1]

        made = sum(r.step == sample.step and within(r.digits) == within(sample.digits) for r in running)

        return made < need.count if not within(sample.digits) else sample not in running or made < need.count

    def unrun_dependencies(self, fits: Mapping[Step, StepFit]) -> list[str]:
        """Find the final methods with no fit that aren't being run, which leave the steps depending on them unknown.

        Returns:
            list[str]: The methods, which the final methods' choice and ECM's levels need at some size tuned.
        """
        return sorted(
            {
                method
                for digits in self._sizes
                for method in self.eligible_final_methods(digits)
                if Step(method) not in fits and method not in self._methods
            }
        )

    def eligible_final_methods(self, digits: int) -> tuple[str, ...]:
        """Give the final methods eligible at a size.

        Returns:
            tuple[str, ...]: The methods.
        """
        return self._final_methods.for_digits(digits)

    def cheapest_final(self, fits: Mapping[Step, StepFit], digits: int) -> tuple[str, CostEstimate] | None:
        """Find the final method estimated to be cheapest at a size, of those with runs near it if any (_cheapest).

        Returns:
            tuple[str, CostEstimate] | None: The method and its estimate, or None if an eligible method has no fit.
        """
        estimates = self._final_estimates(fits, digits)

        return None if estimates is None else self._cheapest(fits, digits, estimates)

    @staticmethod
    def _near_estimates(
        fits: Mapping[Step, StepFit], digits: int, estimates: Mapping[str, CostEstimate]
    ) -> dict[str, CostEstimate]:
        """Give the final methods' estimates at a size from fits with runs near it, which the model uses.

        Returns:
            dict[str, CostEstimate]: The estimates.
        """
        return {method: x for method, x in estimates.items() if fits[Step(method)].reaches(digits)}

    def _cheapest(
        self, fits: Mapping[Step, StepFit], digits: int, estimates: Mapping[str, CostEstimate]
    ) -> tuple[str, CostEstimate]:
        """Find the final method estimated to be cheapest at a size, of those with runs near it if any are.

        The model takes the cheapest so, as an estimate further from a method's runs may be far too low.

        Returns:
            tuple[str, CostEstimate]: The method and its estimate.
        """
        candidates = self._near_estimates(fits, digits, estimates) or estimates

        return min(candidates.items(), key=lambda x: x[1].log_cost)

    def _final_estimates(self, fits: Mapping[Step, StepFit], digits: int) -> dict[str, CostEstimate] | None:
        """Estimate each eligible final method's cost at a size, projected there if it has no runs near it.

        Returns:
            dict[str, CostEstimate] | None: The estimates, or None if an eligible method has no fit.
        """
        estimates: dict[str, CostEstimate] = {}

        for method in self.eligible_final_methods(digits):
            if (fit := fits.get(Step(method))) is None:
                return None

            estimates[method] = fit.project(digits)

        return estimates

    def _final_sizes(self, fits: Mapping[Step, StepFit]) -> dict[str, list[int]]:
        """Find the sizes each final method is needed at.

        A method not yet fitted is needed wherever it is eligible. Otherwise, it is needed where it may be the
        cheapest, as the only eligible method, the cheapest, or one whose estimate overlaps the cheapest's, and isn't
        yet known closely.

        Returns:
            dict[str, list[int]]: The sizes of each method needed at any.
        """
        needed: dict[str, list[int]] = {}

        for digits in self._sizes:
            eligible = self.eligible_final_methods(digits)

            for method in eligible:
                if Step(method) not in fits:
                    needed.setdefault(method, []).append(digits)

            if (estimates := self._final_estimates(fits, digits)) is None:
                continue

            for method in self._unsettled_final_methods(fits, digits, estimates):
                needed.setdefault(method, []).append(digits)

        return needed

    def _unsettled_final_methods(
        self, fits: Mapping[Step, StepFit], digits: int, estimates: Mapping[str, CostEstimate]
    ) -> list[str]:
        """Give the final methods at a size that may be the cheapest but aren't yet known closely.

        A method is one if its interval reaches that of the cheapest with runs near the size (_cheapest), unless it is
        estimated to cost more than SAMPLE_COST_LIMIT times what another method surely costs at most: the cheapest's
        estimate, or for a method without runs near the size, whose estimate may be far too low, the top of its
        interval. Where it is extrapolated far from its runs, a method's interval can be wide enough to reach the
        cheapest, and a run there could take far longer than any other. Where no method has runs near the size, each is
        one unless the limit rules it out, and _extension takes it there a few digits at a time.

        Returns:
            list[str]: The methods, none if the size is settled.
        """
        near = self._near_estimates(fits, digits, estimates)
        cheapest = self._cheapest(fits, digits, estimates)[1] if near else None
        tops = [x.high for method, x in estimates.items() if method not in near]
        limit = SAMPLE_COST_LIMIT * min([*(x.cost for x in near.values()), *tops])
        contenders = [
            method
            for method, estimate in estimates.items()
            if estimate.cost <= limit and (cheapest is None or estimate.low <= cheapest.high)
        ]

        return [method for method in contenders if not self._settled(estimates[method])]

    def _ecm_limits(self, fits: Mapping[Step, StepFit], *, unsettled: bool = False) -> dict[int, float]:
        """Find the most a level of ECM may cost at each size where it may be worth running.

        Those are the sizes whose final methods are settled, every one that may be the cheapest known closely, and a
        level may cost the cheapest final method's cost there by ECM_FINAL_MARGIN, at the high end of its estimate.
        Until a size is settled, the cheapest's interval may be so wide that its high end calls for levels costing far
        more than the method does. With unsettled, the sizes not yet settled are given too, where a level may cost the
        cheapest's estimate itself by the margin (_cheapest).

        Returns:
            dict[int, float]: The most a level may cost, in seconds of a CPU, by size.
        """
        limits: dict[int, float] = {}

        for digits in self._sizes:
            if (estimates := self._final_estimates(fits, digits)) is None:
                continue

            if not self._unsettled_final_methods(fits, digits, estimates):
                limits[digits] = ECM_FINAL_MARGIN * self._cheapest(fits, digits, estimates)[1].high
            elif unsettled:
                limits[digits] = ECM_FINAL_MARGIN * self._cheapest(fits, digits, estimates)[1].cost

        return limits

    def ecm_sizes(
        self,
        fits: Mapping[Step, StepFit],
        sampled: Mapping[Step, Collection[int]] | None = None,
        split: Mapping[Step, Collection[int]] | None = None,
    ) -> dict[int, list[int]]:
        """Find the sizes each level of ECM is needed at.

        Returns:
            dict[int, list[int]]: The sizes of each level needed at any.
        """
        return self._ecm_walk(fits, sampled or {}, split or {})[0]

    def _ecm_walk(
        self,
        fits: Mapping[Step, StepFit],
        sampled: Mapping[Step, Collection[int]],
        split: Mapping[Step, Collection[int]],
        *,
        unsettled: bool = False,
    ) -> tuple[dict[int, list[int]], list[int]]:
        """Find the sizes each level of ECM is needed at, and those YAFU's start-up is needed at.

        At each size whose final methods are settled, the start-up is needed, and once it is fitted there, the levels
        in turn from the lowest, up to and including the first not yet fitted there, and otherwise until one run in
        full costs more than the cheapest final method by ECM_FINAL_MARGIN even at the low end of its estimate, or one
        is out of reach (_ecm_reach). A step counts as fitted at a size only if it has runs near it, as the model costs
        a level there only then: a projection further can be far out, and stop the levels at one the model, with no
        cost for it, leaves to the built-in policy, which runs it. With unsettled, the sizes
        whose final methods aren't settled are walked too (_ecm_limits).

        Returns:
            tuple[dict[int, list[int]], list[int]]: The sizes of each level needed at any, and the start-up's sizes.
        """
        needed: dict[int, list[int]] = {}
        startup_sizes: list[int] = []
        reach = self._ecm_reach(sampled, split)

        for digits, limit in self._ecm_limits(fits, unsettled=unsettled).items():
            if digits in self._within_reach(ECM_STARTUP, [digits], sampled, split):
                startup_sizes.append(digits)

            if ECM_STARTUP not in fits or not fits[ECM_STARTUP].reaches(digits):
                continue

            for level in range(min(ECM_CURVES), ecm_max_level(digits) + 1):
                if digits <= reach[level]:
                    break

                if (
                    (estimate := ecm_level_estimate(fits, level, digits)) is None
                    or (fit := fits.get(ecm_step(level))) is None
                    or not fit.reaches(digits)
                ):
                    needed.setdefault(level, []).append(digits)
                    break

                if estimate.low > limit:
                    break

                needed.setdefault(level, []).append(digits)

        return needed, startup_sizes

    @staticmethod
    def _out_of_reach(
        step: Step, sampled: Mapping[Step, Collection[int]], split: Mapping[Step, Collection[int]]
    ) -> int:
        """Find the largest size at which a step that stops once it finds a factor is out of reach.

        It is at a size once it has REACH_RUNS runs there, more than half of which found a factor, and so at any size
        below, whose factors are smaller still.

        Returns:
            int: The size, or 0 if there is none.
        """
        runs = Counter(sampled.get(step, ()))
        found = Counter(split.get(step, ()))

        return max((d for d, count in runs.items() if count >= REACH_RUNS and 2 * found[d] > count), default=0)

    def _within_reach(
        self,
        step: Step,
        sizes: Collection[int],
        sampled: Mapping[Step, Collection[int]],
        split: Mapping[Step, Collection[int]],
    ) -> list[int]:
        """Give the sizes at which a step that stops once it finds a factor isn't out of reach.

        Returns:
            list[int]: The sizes.
        """
        reach = self._out_of_reach(step, sampled, split)

        return [d for d in sizes if d > reach]

    def _ecm_reach(
        self, sampled: Mapping[Step, Collection[int]], split: Mapping[Step, Collection[int]]
    ) -> dict[int, int]:
        """Find the largest size at which each level of ECM is out of reach.

        A level is out of reach wherever a lower level is, as its curves find a factor at least as readily.

        Returns:
            dict[int, int]: The size for each level, or 0 where there is none.
        """
        reach: dict[int, int] = {}
        largest = 0

        for level in sorted(ECM_CURVES):
            largest = max(largest, self._out_of_reach(ecm_step(level), sampled, split))
            reach[level] = largest

        return reach

    def _step_need(  # ruff: ignore[too-many-arguments] (The step, where it is needed, and what is known of it)
        self,
        step: Step,
        sizes: list[int],
        usable: list[int],
        fits: Mapping[Step, StepFit],
        sampled: Mapping[Step, Collection[int]],
        *,
        level: int | None = None,
        reached: Mapping[Step, Collection[int]] | None = None,
    ) -> list[Need]:
        """Find the run a step needs next, if any, at the sizes it is needed at.

        A step not yet fitted is first run at FIRST_SIZES sizes from the smallest it is needed at, spread apart, and
        then at the sizes it can be run at nearest the smallest it has run at, and once there are none, again at that
        smallest, until it has runs enough to be fitted. A step that can be run at only one size isn't run. A fitted
        step is run where its estimate is widest among the sizes within those it has runs at whose estimates are too
        wide, as many times at once as it is estimated to need, and, needed beyond them, once at a time no more than
        NEAR_DIGITS beyond them too (_extension), so that it needs up to two runs (_fitted_need).

        Args:
            step: The step.
            sizes: The sizes it is needed at.
            usable: The sizes it can be run at, which include those it is needed at.
            fits: The fit of each step that has one.
            sampled: The sizes each step has been run at, or is being run at, with repeats.
            level: The level of ECM the step runs, for ECM, whose cost run in full must be known closely, and whose
                runs are of ecm_batch(level) curves.
            reached: Further sizes to take each step as having runs at, when it is needed beyond its runs.

        Returns:
            list[Need]: The runs needed, if any.
        """
        if not sizes:
            return []

        if (fit := fits.get(step)) is None:
            span = sorted(sizes)
            spacing = max(1, round((span[-1] - span[0]) * FIRST_SIZE_SPACING))
            done = {d for d in sampled.get(step, ()) if d in usable}
            first_sizes = [next((d for d in span if d >= span[0] + i * spacing), span[-1]) for i in range(FIRST_SIZES)]
            digits = next((d for d in first_sizes if d not in done), None)

            if digits is None and (others := [d for d in usable if d not in done]):
                # The sizes run so far may each have used a parameter set of its own, which leaves the shape of the cost
                # within a set unknown, so the step goes on to the sizes nearest the smallest it has run at.
                digits = min(others, key=lambda d: (abs(d - min(done)), d))

            if digits is None:
                if len(done) < 2:  # ruff: ignore[magic-value-comparison] (A fit needs two sizes)
                    # The step can be run at only one size here, so it can't be fitted.
                    return []

                digits = min(done)

            return [Need(Sample(step, digits, level), 0.0)]

        estimates = {digits: self._estimate(fits, fit, digits, level) for digits in sizes}
        unsettled = {digits: estimate for digits, estimate in estimates.items() if not self._settled(estimate)}

        if not unsettled:
            return []

        needs: list[Need] = []

        # Sizes beyond those the step has runs at are reached a few digits at a time, while those between them, even
        # with runs near them on one side only, are run where they are least known.
        if beyond := [d for d in unsettled if not fit.sizes[0] <= d <= fit.sizes[-1]]:
            digits = self._extension(fit, beyond, unsettled, usable, (reached or {}).get(step, ()))
            needs.append(self._fitted_need(fits, step, digits, level))

        if inside := [d for d in unsettled if fit.sizes[0] <= d <= fit.sizes[-1]]:
            digits = max(inside, key=lambda d: (unsettled[d].relative_width, -d))
            needs.append(self._fitted_need(fits, step, digits, level))

        return needs

    def _fitted_need(self, fits: Mapping[Step, StepFit], step: Step, digits: int, level: int | None) -> Need:
        """Give the run a fitted step needs at a size, as many times at once as it is estimated to need there.

        A level of ECM whose interval there is more the start-up's than its curves' needs a run of the start-up
        instead, as runs of the level can't narrow that part. Its runs are of ecm_batch(level) curves.

        Returns:
            Need: The run.
        """
        fit = fits[step]
        cost = fit.project(digits).cost

        if level is not None:
            curves, b1 = ECM_CURVES[level]
            level_estimate = ecm_estimate(fits, b1, curves, digits, extrapolate=True)

            if level_estimate is not None and level_estimate.startup_dominates:
                return Need(Sample(ECM_STARTUP, digits), level_estimate.startup, cost=level_estimate.startup)

            if (batch := ecm_estimate(fits, b1, ecm_batch(level), digits, extrapolate=True)) is not None:
                cost = batch.total.cost

        estimate = self._estimate(fits, fit, digits, level)

        return Need(Sample(step, digits, level), cost, self._runs_needed(estimate), cost=cost)

    @staticmethod
    def _extension(
        fit: StepFit,
        beyond: Collection[int],
        unsettled: Mapping[int, CostEstimate],
        usable: list[int],
        reached: Collection[int] = (),
    ) -> int:
        """Choose the size a fitted step needed beyond the sizes it has runs at is run at next.

        It is run where its estimate is widest among the sizes it is needed at within NEAR_DIGITS of its runs, where
        the model trusts its fit. With none, it is run as near NEAR_DIGITS beyond its runs as it can be, towards the
        nearest size it is needed at, so that its cost far beyond them, which an extrapolated fit can't tell, is
        reached a few digits at a time rather than in a single run that may take hours longer than expected.

        Args:
            fit: The step's fit.
            beyond: The sizes beyond its runs it is needed at, at least one.
            unsettled: The estimate at each size it is needed at, those included.
            usable: The sizes it can be run at, which include those.
            reached: Further sizes to take it as having runs at.

        Returns:
            int: The size.
        """
        low = min([fit.sizes[0], *reached])
        high = max([fit.sizes[-1], *reached])

        if near := [d for d in beyond if low - NEAR_DIGITS <= d <= high + NEAR_DIGITS]:
            return max(near, key=lambda d: (unsettled[d].relative_width, -d))

        target = min(beyond, key=lambda d: (min(abs(d - low), abs(d - high)), d))
        edge = high + NEAR_DIGITS if target > high else low - NEAR_DIGITS

        first, last = (high + 1, target) if target > high else (target, low - 1)

        return min((d for d in usable if first <= d <= last), key=lambda d: (abs(d - edge), d))

    @staticmethod
    def _estimate(fits: Mapping[Step, StepFit], fit: StepFit, digits: int, level: int | None) -> CostEstimate:
        """Estimate a fitted step's cost at a size, projected there if it has no runs near it: for ECM, of a level.

        Args:
            fits: The fit of each step that has one.
            fit: The step's fit.
            digits: The size.
            level: The level of ECM the step runs, for ECM.

        Returns:
            CostEstimate: The estimate.
        """
        if level is None:
            return fit.project(digits)

        # A level is fitted only with runs of ECM near its B1, so it can always be estimated.
        estimate = ecm_level_estimate(fits, level, digits)

        return fit.project(digits) if estimate is None else estimate

    def _runs_needed(self, estimate: CostEstimate) -> int:
        """Estimate how many more runs a fitted step needs for an estimate to be known closely.

        An interval narrows with the square root of the runs near the size, taken as the estimate's effective degrees
        of freedom, and the fit there needs MIN_SETTLED_DOF of them. An estimate beyond the sizes the step has runs at
        needs one run there first, which changes what is known.

        Returns:
            int: The runs, at least one.
        """
        if estimate.extrapolated:
            return 1

        target = math.log1p(self._precision)
        narrowing = estimate.dof * ((estimate.half_width / target) ** 2 - 1)

        if not math.isfinite(narrowing):
            return 1

        return max(1, math.ceil(narrowing), math.ceil(MIN_SETTLED_DOF - estimate.dof))

    def _settled(self, estimate: CostEstimate) -> bool:
        """Whether an estimate is known closely.

        It is once its interval is within the precision, from a fit with MIN_SETTLED_DOF effective degrees of freedom
        or more, at a size within those the step has runs at near it.

        Returns:
            bool: True if it is.
        """
        return (
            not estimate.extrapolated and estimate.dof >= MIN_SETTLED_DOF and estimate.relative_width <= self._precision
        )
