# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Exploring, as real work, the costs a batch's sizes are still uncertain of.

At the start of a batch, the sizes of its composites are assessed as tuning assesses its range (tune.planner.assess),
at tuning's default precision. Of the runs that would bring them closer to that target, production can make two kinds as
real work, which may still find factors: a final method that may be the cheapest at a size, run on a composite of that
size in place of the method chosen, and the next level of ECM beyond those the plan for a fresh composite of the size
runs, run on a composite that has had them and is to be finished. What real work can't measure, such as a run of
ECM's fixed cost, the efficiency of ECM's curves, how a final method scales with threads, and sizes outside the batch,
is left to tune.

Each exploration is valued as tuning values a run: by how much it brings the batch's sizes closer to the target, by the
assessment's own model of how a run narrows an estimate (tune.planner.PlanState), per second of its surplus, the CPU
time it costs beyond the work chosen: a final method's estimated cost less the chosen method's; for one with no estimate
near the size, the most it plausibly costs, its projection times e to its half-width, as its projection may be far too
low; for one with no runs at all (a probe), its rough cost on the CPUs its job will have, likewise, a probe being made
only where its first run is short, as tune's first run of a method is (tune.planner._Assessor.plan_final_probes); and a
level of ECM's estimated cost. A composite to be finished explores the most valuable it can, a probe first: a level of
ECM as it reaches the stage step of that level, if that is the most valuable, and a final method as it reaches the final
step, if its job, sized for it or with CPUs enough, can run it.

Budget: the surplus is at most Config.explore_share of the cost of the batch's composites were their planned steps all
to find nothing (SizeSummary.unsplit), on average across batches. Within a batch, a measurement whose surplus is more
than the budget left is made with a chance of the budget left over its surplus, by one uniform draw per batch seeded by
its session (only the first such measurement a composite would make is tried), so that small batches still explore in
proportion. A final method with no estimate near the composite's size may also go over the budget once per batch, its
first exploration in the batch (cold start), so that production can bootstrap a method's costs, unless its recent
production runs near the size failed or were contended (load_troubled), which a cold start would only repeat. No final
method is explored where it is estimated to cost more than SAMPLE_COST_LIMIT times the chosen one, nor where it may
outlast the job's deadline (FactoringModel.cannot_finish, may_outlast).

Repeats: each exploration claimed counts as made while it runs, and for the rest of the batch once it succeeds,
narrowing the terms it informs as the assessment's model says it would, so the same measurement is valued less each
time, and not at all once its sizes are settled. One that fails spends its surplus, isn't counted, and its method isn't
explored again in the batch. A probe, and a final method with no estimate near a size, is made once a size. The costs
themselves aren't refitted until the next batch.
"""

from __future__ import annotations

import math
import random
import threading

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from factortool.constants import ECM_MIN_LEVEL, FINAL_METHOD_NAMES
from factortool.costs import NEAR_DIGITS, Step, contended
from factortool.model import (
    FIRST_ECM_STAGE,
    PROBE_SAFETY,
    SAMPLE_COST_LIMIT,
    STAGES,
    Decision,
    ExploreKind,
    ecm_max_level,
    stage_position,
)
from factortool.scaling import ThreadScaling
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    MAX_HALF_WIDTH,
    MIN_TUNE_DIGITS,
    RUN_OVERHEAD,
    Planner,
    Sample,
    Setup,
    assess,
    blocking_terms,
    collapse_levels,
    configured_methods,
    ecm_step,
    rough_cost,
    step_name,
)
from factortool.util import format_count

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from factortool.config import Config
    from factortool.costs import Versions
    from factortool.database import StateDatabase
    from factortool.model import FactoringModel
    from factortool.progress import CompositeProgress
    from factortool.tune.planner import Assessment, Candidate, PlanState, SizeSummary, Term

# The least reduction of the target an exploration must bring to be made, below which it is rounding.
MIN_GAIN = 1e-12

# The runs of each final method, the latest, that show whether it has recently failed or been contended near a size.
TROUBLE_RUNS = 20


@dataclass(frozen=True)
class Exploration:
    """A measurement production may make as real work, and what it costs beyond the work chosen.

    A final method's is run in place of the one chosen, and a level of ECM's before the composite is finished.
    """

    sample: Sample

    # The CPU time it costs beyond the work chosen, in seconds.
    surplus: float

    # The longest it is likely to take, in seconds, where only this tells: a level of ECM's, or a final method's with no
    # runs at all.
    longest: float

    # How much it brings the batch's sizes closer to the target per second of surplus, infinite for a probe.
    value: float

    # Why it is explored, for the log and the analyzer.
    reason: str

    # Whether it is of a final method with no estimate near the size, which a batch may explore once over its budget.
    first: bool = False

    # Whether it is the first run of a final method with no runs at all.
    probe: bool = False

    @property
    def method(self) -> str:
        """The method run: a final method's key, or "ecm"."""
        return self.sample.step.method

    @property
    def name(self) -> str:
        """The method's name, for a level of ECM with its level."""
        return step_name(self.sample.step)

    def decision(self) -> Decision:
        """Give the decision that runs it.

        Returns:
            Decision: The decision.
        """
        if self.sample.level is not None:
            return Decision(stage=FIRST_ECM_STAGE + self.sample.level - ECM_MIN_LEVEL, explore=True)

        return Decision(final_method=self.method, explore=True)


def _status(term: Term) -> str:
    """Describe how closely a term's cost is known.

    Returns:
        str: The description.
    """
    return f"±{math.expm1(term.half_width):.0%}" if term.known else "no runs near this size"


class Explorer:
    """Chooses what a batch explores on its composites, within its budget (module docstring).

    It is shared by the batch's jobs, so a choice is made, claimed and finished under a lock.
    """

    def __init__(
        self,
        model: FactoringModel,
        assessment: Assessment,
        budget: float,
        *,
        draw: float = 1.0,
        troubled: Mapping[str, Collection[int]] | None = None,
    ) -> None:
        """Index the assessment by size.

        Args:
            model: The model, which decides what is chosen and the CPUs a job gets.
            assessment: The assessment of the batch's sizes.
            budget: The surplus CPU time to explore with, in seconds.
            draw: The uniform draw in [0, 1) that decides whether a measurement beyond the budget left is made, by
                default one that never does.
            troubled: The sizes of each final method's recent production runs that failed or were contended
                (load_troubled), near which it gets no cold start.
        """
        self._model: FactoringModel = model
        self.assessment: Assessment = assessment
        self.budget: float = budget
        self.draw: float = draw
        self.spent: float = 0.0
        self._troubled: Mapping[str, Collection[int]] = troubled or {}
        self._planner: Planner = Planner(assessment)
        self._state: PlanState = self._planner.state()
        self._lock: threading.Lock = threading.Lock()
        self._sizes: dict[int, SizeSummary] = {x.digits: x for x in assessment.sizes}
        self._terms: dict[int, list[Term]] = {}
        self._options: dict[tuple[int, str, int | None], list[Exploration]] = {}

        # The final methods explored in this batch, those probed, the methods ("ecm" for a level of ECM) whose
        # exploration failed, and the final methods with no estimate near a size explored there.
        self._explored: set[str] = set()
        self._probed: set[str] = set()
        self._failed: set[str] = set()
        self._unknown: set[tuple[str, int]] = set()

        # The explorer this one was handed over to (carry_over), if any, which it passes on what it is asked.
        self._successor: Explorer | None = None

        # Each exploration claimed, in order, those still running, and the runs counted as made: those that succeeded
        # or are still running.
        self.made: list[Exploration] = []
        self._running: list[Exploration] = []
        self._counted: list[Sample] = []

        for term in assessment.terms:
            self._terms.setdefault(term.digits, []).append(term)

        # The first run of each final method with no runs at all, by size, each with its rough single-threaded cost.
        self._probes: dict[int, list[tuple[Candidate, float]]] = {}

        # A method with runs at one size, which tuning runs once more to measure its growth, is explored as any other.
        for candidate in assessment.candidates:
            sample = candidate.sample

            if (
                candidate.kind == "probe"
                and sample.step.method in FINAL_METHOD_NAMES
                and candidate.rough is not None
                and sample.step not in model.fits
            ):
                self._probes.setdefault(sample.digits, []).append((candidate, candidate.rough))

    def carry_over(self, previous: Explorer) -> None:
        """Take over what an explorer of the same model has done, as a continuous run's refill replaces it.

        Its budget is added to this one's, and what it spent, the explorations it made and has running, so that they are
        finished here, and the methods that failed, which aren't explored again, are kept.
        """
        with previous._lock:
            # From now on, what the previous one is asked is passed on here, so that nothing claimed or finished on it
            # before the model takes this one up is lost.
            previous._successor = self
            budget, spent = previous.budget, previous.spent
            made, running, counted = list(previous.made), list(previous._running), list(previous._counted)
            explored, probed = set(previous._explored), set(previous._probed)
            failed, unknown = set(previous._failed), set(previous._unknown)

        with self._lock:
            self.budget += budget
            self.spent += spent
            self.made[:0] = made
            self._running[:0] = running
            self._counted[:0] = counted
            self._explored |= explored
            self._probed |= probed
            self._failed |= failed
            self._unknown |= unknown
            self._options.clear()
            self._state = self._planner.state(self._counted)

    def next_level(self, digits: int) -> int | None:
        """Give the level of ECM explored at a size: the next beyond those a fresh composite's plan runs, if any.

        Returns:
            int | None: The level, or None if the size isn't assessed or has no such level.
        """
        if (summary := self._sizes.get(digits)) is None:
            return None

        level = max(summary.ecm_level + 1, ECM_MIN_LEVEL)

        return level if level <= ecm_max_level(digits) else None

    def rough_cost(self, method: str, digits: int) -> float | None:
        """Give the rough single-threaded cost of a final method with no runs that may be probed at a size (model).

        Returns:
            float | None: The cost, in seconds of a CPU, or None if it isn't to be probed there.
        """
        return next((rough for x, rough in self._probes.get(digits, []) if x.sample.step.method == method), None)

    def options(self, digits: int, chosen: str, level: int | None) -> list[Exploration]:
        """Give what may be explored at a size, most valuable first, ignoring the budget and deadlines.

        Args:
            digits: The size.
            chosen: The final method chosen.
            level: The level of ECM a composite may run beyond those chosen, if any.

        Returns:
            list[Exploration]: The explorations.
        """
        key = (digits, chosen, level)

        if (cached := self._options.get(key)) is None:
            cached = self._options[key] = sorted(self._options_at(digits, chosen, level), key=lambda x: -x.value)

        return cached

    def _options_at(self, digits: int, chosen: str, level: int | None) -> Iterable[Exploration]:
        """Give what may be explored at a size, unordered (options).

        Yields:
            Exploration: Each exploration.
        """
        terms = self._terms.get(digits, [])
        finals = {term.step.method: term for term in terms if term.role == "final"}
        chosen_term = finals.get(chosen)
        chosen_cost = (
            chosen_term.cost
            if chosen_term is not None and chosen_term.cost is not None
            else rough_cost(Step(chosen), digits)
        )
        eligible = [x for x in self._model.eligible_final_methods(digits) if x != chosen and x not in self._failed]

        for candidate, rough in self._probes.get(digits, []):
            method = candidate.sample.step.method

            if method in eligible and method not in self._probed:
                yield self._probe(candidate, rough, digits)

        for method, term in finals.items():
            if method not in eligible or term.cost is None or term.cost > SAMPLE_COST_LIMIT * chosen_cost:
                continue

            if not term.known and (method, digits) in self._unknown:
                continue

            # It runs on the threads its job is given, which its term is costed on.
            sample = Sample(Step(method), digits, term.threads)

            # A cost not known near the size may be far above its projection, so the most it plausibly costs is
            # charged, rather than what it may save.
            surplus = max(term.cost - chosen_cost, 0.0) if term.known else term.cost * math.exp(term.half_width)

            if (value := self._value(sample, surplus)) is not None:
                reason = f"may be the cheapest, {_status(term)}"
                yield Exploration(sample, surplus, term.cost, value, reason, first=not term.known)

        if (
            level is not None
            and "ecm" not in self._failed
            and (exploration := self._ecm_option(digits, level, terms)) is not None
        ):
            yield exploration

    def _probe(self, candidate: Candidate, rough: float, digits: int) -> Exploration:
        """Give the probe of a final method with no runs at all, on the CPUs its job will have, at its plausible top.

        Args:
            candidate: Tuning's probe of the method.
            rough: Its rough single-threaded cost (Candidate.rough).
            digits: The size.

        Returns:
            Exploration: The exploration.
        """
        method = candidate.sample.step.method
        threads = self._model.job_threads([(method, digits)])
        scaling = ThreadScaling()
        cost = rough * scaling.wall_factor(threads) * threads
        sample = Sample(Step(method), digits, threads)

        return Exploration(
            sample,
            cost * math.exp(MAX_HALF_WIDTH),
            PROBE_SAFETY * rough * scaling.wall_factor(threads),
            math.inf,
            "no runs at all",
            first=True,
            probe=True,
        )

    def _ecm_option(self, digits: int, level: int, terms: Iterable[Term]) -> Exploration | None:
        """Give the exploration of a level of ECM at a size, if it can be costed and would narrow anything.

        The level is the next beyond those the plan runs, so above the first it runs only the curves the levels below
        it leave (FactoringModel.following_estimate).

        Returns:
            Exploration | None: The exploration.
        """
        step = ecm_step(level)
        term = next((x for x in terms if x.step == step and x.cost is not None), None)
        estimate = self._model.following_estimate(level, digits) if level > ECM_MIN_LEVEL else None

        if estimate is None or estimate.cost <= 0:
            estimate = self._model.stage_estimate(STAGES[FIRST_ECM_STAGE + level - ECM_MIN_LEVEL], digits)

        if term is not None and term.cost is not None:
            cost = term.cost
        elif estimate is not None:
            cost = estimate.cost
        else:
            return None

        longest = estimate.run_range[1] if estimate is not None and estimate.run_range is not None else cost
        sample = Sample(step, digits, level=level)

        if (value := self._value(sample, cost)) is None:
            return None

        reason = "the next level beyond those chosen" + ("" if term is None else f", {_status(term)}")

        return Exploration(sample, cost, max(longest, PROBE_SAFETY * cost), value, reason)

    def _value(self, sample: Sample, surplus: float) -> float | None:
        """Give how much a run brings the sizes closer to the target per second of surplus, with those counted made.

        Returns:
            float | None: The value, or None if it brings them no closer.
        """
        if (gain := self._state.gain(self._planner.informs(sample))) <= MIN_GAIN:
            return None

        return gain / max(surplus, RUN_OVERHEAD)

    def _cold_start(self, exploration: Exploration) -> bool:
        """Whether an exploration may be made over the budget, as a final method's first with no estimate near the size.

        It isn't for a method explored already in the batch, nor for one whose recent production runs near the size
        failed or were contended (load_troubled), which a cold start would only repeat.

        Returns:
            bool: True if it may.
        """
        method, digits = exploration.method, exploration.sample.digits

        return (
            exploration.first
            and method not in self._explored
            and not any(abs(d - digits) <= NEAR_DIGITS for d in self._troubled.get(method, ()))
        )

    def _in_time(self, exploration: Exploration, digits: int, time_left: float | None) -> bool:
        """Whether an exploration is sure enough to end before the composite's deadline, if it has one.

        A final method is judged on the CPUs its job would be given (FactoringModel.may_outlast), a probe by its rough
        cost (rough_cost).

        Returns:
            bool: True if it is.
        """
        if time_left is None:
            return True

        if exploration.sample.level is not None:
            return exploration.longest <= time_left

        method = exploration.method

        if self._model.cannot_finish(method, digits, time_left):
            return False

        if (outlasts := self._model.may_outlast(method, digits, time_left)) is None:
            return exploration.longest <= time_left

        return not outlasts

    def _fits_job(
        self, exploration: Exploration, digits: int, time_left: float | None, job: tuple[int, str | None] | None
    ) -> bool:
        """Whether a final method may run in a job: the one it was sized for, or one needing no more CPUs than it has.

        Returns:
            bool: True if it may.
        """
        if job is None or exploration.sample.level is not None:
            return True

        cpus, sized = job

        return exploration.method == sized or self._model.job_threads([(exploration.method, digits)], time_left) <= cpus

    def explore(  # ruff: ignore[too-many-parameters] (The composite, its decision, and how it may explore)
        self,
        progress: CompositeProgress,
        digits: int,
        decision: Decision,
        *,
        claim: bool,
        time_left: float | None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision | None:
        """Give what a composite to be finished explores instead, if anything (model.Explorer).

        It is the most valuable exploration the budget, the composite's deadline and its job allow. A level of ECM is
        explored only on a composite whose next stage it is, and asked for a stage's, only if it is the most valuable;
        asked for a final method's, the most valuable final method is. Beyond the budget left, the first measurement
        that would otherwise be made is made with a chance of the budget left over its surplus (draw).

        Args:
            progress: The composite's work.
            digits: Its size.
            decision: The model's decision for it.
            claim: Whether to claim the exploration, as the composite is about to run it.
            time_left: The seconds left before the composite's job would be abandoned, if it has a deadline.
            only: The kind of exploration that may be made, if not either.
            job: The CPUs the composite's job holds and the final method it was sized for, once it runs.

        Returns:
            Decision | None: The decision, or None to keep the model's.
        """
        if (chosen := decision.final_method) is None or digits not in self._sizes:
            return None

        position = stage_position(progress)
        level = self.next_level(digits)
        level = level if level is not None and position == FIRST_ECM_STAGE + level - ECM_MIN_LEVEL else None

        with self._lock:
            if (successor := self._successor) is None:
                return self._choose(digits, chosen, level, claim=claim, time_left=time_left, only=only, job=job)

        # Handed over (carry_over) since the model gave out this explorer, so that the claim counts in the new one.
        return successor.explore(progress, digits, decision, claim=claim, time_left=time_left, only=only, job=job)

    def _choose(  # ruff: ignore[too-many-parameters] (The composite's size, its method and level, and how it may explore)
        self,
        digits: int,
        chosen: str,
        level: int | None,
        *,
        claim: bool,
        time_left: float | None,
        only: ExploreKind,
        job: tuple[int, str | None] | None,
    ) -> Decision | None:
        """Choose what a composite explores, under the lock, as explore describes.

        Returns:
            Decision | None: The decision, or None to keep the model's.
        """
        drawn = False

        for exploration in self.options(digits, chosen, level):
            stage = exploration.sample.level is not None

            if (only == "final" and stage) or not (
                self._in_time(exploration, digits, time_left) and self._fits_job(exploration, digits, time_left, job)
            ):
                continue

            left = self.budget - self.spent

            if exploration.surplus > left and not self._cold_start(exploration):
                if drawn:
                    continue

                drawn = True

                if not self.draw < left / exploration.surplus:
                    continue

            if only == "stage" and not stage:
                return None

            if claim:
                self._claim(exploration)

            return exploration.decision()

        return None

    def _claim(self, exploration: Exploration) -> None:
        """Spend an exploration's surplus and count it as made while it runs, under the lock."""
        self.spent += exploration.surplus
        self.made.append(exploration)
        self._running.append(exploration)
        self._options.clear()

        if exploration.sample.level is None:
            self._explored.add(exploration.method)

            if exploration.first:
                self._unknown.add((exploration.method, exploration.sample.digits))

        if exploration.probe:
            self._probed.add(exploration.method)
        else:
            self._counted.append(exploration.sample)
            self._state.apply(self._planner.informs(exploration.sample))

    def finished(self, decision: Decision, digits: int, *, succeeded: bool) -> None:
        """Note that an exploration claimed ended (model.Explorer).

        One that failed spends its surplus all the same, but isn't counted as made, and its method isn't explored again
        in the batch.
        """
        level = None if decision.stage is None else STAGES[decision.stage].level

        def matches(exploration: Exploration) -> bool:
            sample = exploration.sample

            return sample.digits == digits and (
                sample.level == level if level is not None else exploration.method == decision.final_method
            )

        with self._lock:
            if (successor := self._successor) is None:
                self._finish(matches, succeeded=succeeded)
                return

        # Handed over (carry_over), with the explorations running.
        successor.finished(decision, digits, succeeded=succeeded)

    def _finish(self, matches: Callable[[Exploration], bool], *, succeeded: bool) -> None:
        """Note that the running exploration that matches ended, if any, under the lock, as finished describes."""
        if (exploration := next((x for x in self._running if matches(x)), None)) is None:
            return

        self._running.remove(exploration)
        sample = exploration.sample

        if succeeded:
            return

        self._failed.add(exploration.method)
        self._options.clear()

        if sample in self._counted:
            self._counted.remove(sample)
            self._state = self._planner.state(self._counted)

    def explain(self, digits: int) -> Exploration | None:
        """Give what a fresh composite of a size would explore first, its steps having found nothing, budget aside.

        Returns:
            Exploration | None: The exploration, or None if nothing is.
        """
        if (summary := self._sizes.get(digits)) is None:
            return None

        return next(iter(self.options(digits, summary.final_method, self.next_level(digits))), None)

    def lacking(self) -> tuple[list[int], list[str]]:
        """Give the sizes that aren't settled, and the steps that keep them from it, each named once.

        Returns:
            tuple[list[int], list[str]]: The sizes, and the steps.
        """
        unsettled = [x for x in self.assessment.sizes if not x.settled]
        labels: set[str] = set()

        # As the report names them (tune.planner._summary, SizeSummary.reasons): the terms that keep the size from
        # settling (blocking_terms), and the steps of the size's other reasons.
        for summary in unsettled:
            unknown, wide, _ = blocking_terms(self._terms.get(summary.digits, []), self.assessment.setup.log_precision)
            labels.update(term.label.removesuffix(" (the next level)") for term in (*unknown, *wide))

            labels.update(
                x.step.removesuffix(" (the next level)")
                for x in summary.reasons
                if x.kind not in {"no_runs", "too_wide", "cofactors"}
            )

        return [x.digits for x in unsettled], collapse_levels(sorted(labels, key=_label_order))


def _label_order(label: str) -> tuple[int, int, str]:
    """Order steps' labels as the steps run: the pretests, ECM by level, then the final methods.

    Returns:
        tuple[int, int, str]: The key.
    """
    order = {"TF": 0, "Rho": 1, "P-1": 2}

    if label in order:
        return (0, order[label], label)

    if label.startswith("ECM t") and (level := label[5:].split("\u2013", maxsplit=1)[0]).isdigit():
        return (1, int(level), label)

    return (2, 0, label)


def load_troubled(database: StateDatabase, versions: Versions) -> dict[str, list[int]]:
    """Read the sizes at which each final method's recent production runs on the CPU failed or were contended.

    The runs are each method's latest TROUBLE_RUNS, a failed one being one whose tool failed or ran away (an abandoned
    one may only have run out of time), and a contended one one that costs.contended leaves out of the costs.

    Returns:
        dict[str, list[int]]: The sizes, by method.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        rows = cast(
            "list[tuple[str, int, float, float | None, int, str]]",
            db.execute(
                "SELECT runs.method, runs.digits, runs.wall_time, runs.cpu_time, runs.threads, runs.outcome FROM runs "
                "JOIN sessions ON sessions.id = runs.session_id WHERE runs.tuning = 0 AND sessions.cpu_model IS ? "
                "AND runs.method IN ('siqs', 'nfs_yafu', 'nfs_cado') ORDER BY runs.id DESC",
                (versions.cpu_model,),
            ).fetchall(),
        )

    seen: Counter[str] = Counter()
    troubled: dict[str, list[int]] = {}

    for method, digits, wall_time, cpu_time, threads, outcome in rows:
        if seen[method] >= TROUBLE_RUNS:
            continue

        seen[method] += 1

        if outcome in {"tool_failure", "runaway"} or (
            outcome in {"split", "no_factor"} and contended(method, wall_time, cpu_time, threads)
        ):
            troubled.setdefault(method, []).append(digits)

    return troubled


def assess_sizes(model: FactoringModel, config: Config, sizes: Collection[int]) -> Assessment | None:
    """Assess the sizes of a batch's composites, as what the batch explores is valued from (explorer_from).

    Nothing is explored in yafu mode, which chooses nothing, or with explore_share zero, so nothing is assessed.

    Args:
        model: The model, built from the costs fitted so far.
        config: The configuration.
        sizes: The size of each of the batch's composites, with repeats.

    Returns:
        Assessment | None: The assessment, or None if nothing is explored.
    """
    if config.factoring_mode != "standard" or config.explore_share <= 0 or not sizes:
        return None

    setup = Setup(
        min(sizes),
        max(sizes),
        frozenset(configured_methods(config)),
        config.max_threads,
        DEFAULT_PRECISION,
        frozenset(sizes),
    )

    return assess(model, setup)


def explorer_from(  # ruff: ignore[too-many-parameters] (The batch, its assessment, and how it explores)
    model: FactoringModel,
    config: Config,
    sizes: Collection[int],
    assessment: Assessment | None,
    *,
    troubled: Mapping[str, Collection[int]] | None = None,
    seed: int | str | None = None,
    previous: Explorer | None = None,
) -> Explorer | None:
    """Build what a batch explores from the assessment of its sizes (assess_sizes), and attach it to the model.

    The budget is explore_share of the cost of the batch's composites if their planned steps all find nothing
    (SizeSummary.unsplit), what factoring them is expected to cost at most, less the cofactors' smaller costs. Without
    an assessment, nothing is explored, and the model is left exploring nothing.

    Args:
        model: The model, built from the costs fitted so far.
        config: The configuration.
        sizes: The size of each of the batch's composites, with repeats.
        assessment: The assessment of the sizes, or None if nothing is explored.
        troubled: The sizes of each final method's recent production runs that failed or were contended.
        seed: What the explorer's one draw is seeded by, the session's id (and for a continuous run, its refill), or
            None for a draw that never makes a measurement beyond the budget left.
        previous: The explorer this one replaces, as a continuous run's refill does, which it takes over
            (Explorer.carry_over), the sizes then being only those the refill adds to the budget, while the
            assessment covers every size the model decides for.

    Returns:
        Explorer | None: The explorer, or None if nothing is explored.
    """
    if assessment is None:
        model.explore_with(None)
        return None

    summaries = {x.digits: x for x in assessment.sizes}
    budget = config.explore_share * sum(summaries[d].unsplit for d in sizes)
    # ruff: ignore[suspicious-non-cryptographic-random-usage] (A repeatable draw, not a secret)
    draw = 1.0 if seed is None else random.Random(f"explore:{seed}").random()
    explorer = Explorer(model, assessment, budget, draw=draw, troubled=troubled)

    if previous is not None:
        explorer.carry_over(previous)

    model.explore_with(explorer)

    return explorer


def explorer_for(
    model: FactoringModel,
    config: Config,
    sizes: Collection[int],
    *,
    troubled: Mapping[str, Collection[int]] | None = None,
    seed: int | str | None = None,
) -> Explorer | None:
    """Build what a batch explores, from the sizes of its composites, one for each, and attach it to the model.

    The sizes are assessed (assess_sizes) and the explorer built from the assessment (explorer_from).

    Args:
        model: The model, built from the costs fitted so far.
        config: The configuration.
        sizes: The size of each of the batch's composites, with repeats.
        troubled: The sizes of each final method's recent production runs that failed or were contended.
        seed: What the explorer's one draw is seeded by, the session's id, or None for a draw that never makes a
            measurement beyond the budget left.

    Returns:
        Explorer | None: The explorer, or None if nothing is explored.
    """
    assessment = assess_sizes(model, config, sizes)

    return explorer_from(model, config, sizes, assessment, troubled=troubled, seed=seed)


def notice(explorer: Explorer) -> str | None:
    """Describe the batch's sizes that aren't settled, what they lack, and the tune command that would measure them.

    The time tune would take isn't given: its forecast (tune.planner.simulate) takes seconds where much is lacking, and
    needs an assessment of the whole range besides the batch's sizes, which a batch shouldn't wait for, so the
    command's --plan is named instead.

    Returns:
        str | None: The description, or None if every size is settled.
    """
    sizes, labels = explorer.lacking()

    if not sizes:
        return None

    low, high = min(sizes), max(sizes)
    where = f"{low} digits" if low == high else f"{low}\u2013{high} digits"
    count = format_count(len(sizes), "size")
    lacking = (
        f"The costs at {count} of this batch ({where}) are still uncertain, as {', '.join(labels)} "
        f"{'is' if len(labels) == 1 else 'are'} measured too thinly. Production explores what it can within "
        "explore_share"
    )

    # Tune measures no size below MIN_TUNE_DIGITS, and starts there unless told otherwise.
    if high < MIN_TUNE_DIGITS:
        return lacking

    start = f"--min-digits {low} " if low > MIN_TUNE_DIGITS else ""
    measured = "them all" if low >= MIN_TUNE_DIGITS else f"those from {MIN_TUNE_DIGITS} digits"

    return (
        f"{lacking}; `tune {start}--max-digits {high}` would measure {measured} (add --plan to see how long it would "
        "take)"
    )
