# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""A deterministic simulation of standard mode's jobs in a CpuPool, on a clock of its own.

It drives the pool's own scheduling (jobs._RunState) with simulated jobs in place of threads, so that how the pool
starts, shares and backfills jobs is the real code's. What it models is the engine's side: each number's chain of
one-CPU steps, a level of ECM divided into chunks whose first runs the others still to start in turn while the rest wait
their turn (FactorEngine._run_chunk), and a final method needing several CPUs and sharing any spare ones, whose time on
the CPUs it holds follows Amdahl's law. Every step finds nothing, and no number has a deadline.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import math
import random

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pytest

from factortool.constants import ECM_MIN_LEVEL
from factortool.engine import FINAL_STEP, STEPS, PendingStep
from factortool.jobs import (
    Duration,
    Several,
    Successors,
    _RunState,  # ruff: ignore[import-private-name] (The simulation runs the pool's own scheduling)
)
from factortool.model import FIRST_ECM_STAGE, STAGES

from .helpers import fake_time

if TYPE_CHECKING:
    from factortool.number import EcmChunk, Number

# The CPUs of the simulated machine, and the job limit a final method's CPUs are chosen by (Config.job_limit).
CPUS = 16
JOB_LIMIT = 600.0

# The longest a chunk of a level of ECM takes (model.ECM_CHUNK_SECONDS).
CHUNK_SECONDS = 60.0

# The spread of a job's time about its estimate, as the standard deviation of its log, where estimates are noisy.
NOISE = 0.3


@dataclass(eq=False)
class SimChunk:
    """A chunk of a level of ECM, standing in for an EcmChunk: its part, and whether a job has started or claimed it."""

    level: SimLevel
    part: int
    started: bool = False
    ended: bool = False


@dataclass(eq=False)
class SimLevel:
    """A level of ECM run as chunks, each of the same estimate and its own time."""

    estimate: float
    times: tuple[float, ...]
    chunks: list[SimChunk] = field(default_factory=list["SimChunk"])


@dataclass(frozen=True)
class SimStep:
    """One of a number's steps before its final method, a single job or, with chunks, a level of ECM divided."""

    step: int
    estimate: float
    time: float
    chunks: int = 1


@dataclass(eq=False)
class SimNumber:
    """A number, standing in for a Number: its size, its steps, and its final method's work."""

    composite_factors: list[int]
    steps: dict[int, SimStep]

    # The final method's CPU time on one thread, as estimated and as it turns out, and the share of it on one thread.
    final_estimate: float
    final_time: float
    serial: float

    @property
    def n(self) -> int:
        """The number, which is its one composite, as every step finds nothing."""
        return self.composite_factors[0]

    @property
    def needs(self) -> int:
        """The CPUs the final method needs to take no longer than the job limit, or all of them (Number.final_cpus)."""
        return next((k for k in range(1, CPUS + 1) if self.final_wall(k, self.final_estimate) <= JOB_LIMIT), CPUS)

    def final_wall(self, cpus: int, work: float) -> float:
        """Give how long the final method takes on some CPUs, for some work on one.

        Returns:
            float: The seconds.
        """
        return work * (self.serial + (1 - self.serial) / cpus)


class Metrics(NamedTuple):
    """What a simulated batch shows."""

    makespan: float

    # The CPU-seconds no job held, while the batch ran.
    idle: float

    # When the numbers were finished, on average and at the latest.
    mean_completion: float
    worst_completion: float

    # How long final methods needing several CPUs waited from being queued to starting, on average and at most.
    mean_wait: float
    worst_wait: float


type Priority = Callable[[PendingStep], tuple[int, ...]]


def pending_step(number: SimNumber, step: int, chunk: SimChunk | None = None) -> PendingStep:
    """Give the engine's item for a simulated number's step.

    Returns:
        PendingStep: The item.
    """
    return PendingStep(cast("Number", cast("object", number)), step, cast("EcmChunk | None", cast("object", chunk)))


def sim_number(pending: PendingStep) -> SimNumber:
    """Give the simulated number of an item.

    Returns:
        SimNumber: The number.
    """
    return cast("SimNumber", cast("object", pending.number))


def sim_chunk(pending: PendingStep) -> SimChunk | None:
    """Give the simulated chunk of an item, if it is one.

    Returns:
        SimChunk | None: The chunk.
    """
    return cast("SimChunk | None", cast("object", pending.chunk))


class Simulation:
    """A batch of numbers run through a CpuPool's scheduling on a simulated clock."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, numbers: Sequence[SimNumber], *, noise: float = 0.0, cpus: int = CPUS
    ) -> None:
        """Initialize the simulation, with the pool's clock at zero.

        Args:
            monkeypatch: Replaces the pool's clock with the simulation's.
            numbers: The batch.
            noise: The spread of the jobs' times about their estimates, which the estimates allow for.
            cpus: The pool's CPUs.
        """
        self.now: float = 0.0
        self.numbers: Sequence[SimNumber] = numbers
        self.noise: float = noise
        self.cpus: int = cpus

        # The items in the order their jobs started, and each chunk a level's first went on with, as its own item.
        self.started: list[PendingStep] = []
        monkeypatch.setattr("factortool.jobs.time", fake_time(monotonic=lambda: self.now), raising=True)

    def _duration(self, estimate: float) -> Duration:
        """Give a job's estimated duration, allowing for the noise.

        Returns:
            Duration: The duration.
        """
        return Duration(estimate, estimate * math.exp(2 * self.noise))

    @staticmethod
    def _next(number: SimNumber, after: int) -> PendingStep:
        """Give a number's step after the given one, or its final step.

        Returns:
            PendingStep: The item.
        """
        return pending_step(number, next((x for x in sorted(number.steps) if x > after), FINAL_STEP))

    @classmethod
    def first(cls, number: SimNumber) -> PendingStep:
        """Give a number's first step.

        Returns:
            PendingStep: The item.
        """
        return cls._next(number, -1)

    @staticmethod
    def last(pending: PendingStep) -> bool:
        """Whether an item is its number's final step, the last of its chain.

        Returns:
            bool: True if it is.
        """
        return pending.step == FINAL_STEP

    @staticmethod
    def needs(pending: PendingStep) -> int:
        """Give the CPUs an item needs: one, or for a final step, what its final method needs.

        Returns:
            int: The CPUs.
        """
        return sim_number(pending).needs if pending.step == FINAL_STEP else 1

    @staticmethod
    def filler(pending: PendingStep) -> bool:
        """Whether an item is a chunk of a level of ECM but its first (FactorEngine._is_filler).

        Returns:
            bool: True if it is.
        """
        return (chunk := sim_chunk(pending)) is not None and chunk.part > 0

    @staticmethod
    def skip(pending: PendingStep) -> bool:
        """Skip a chunk already started by its level's first (Number.chunk_pending).

        Returns:
            bool: True if it is skipped.
        """
        return (chunk := sim_chunk(pending)) is not None and chunk.started

    def duration(self, pending: PendingStep) -> Duration:
        """Estimate an item's job (FactorEngine._pending_duration).

        Returns:
            Duration: The estimate.
        """
        number = sim_number(pending)

        if (chunk := sim_chunk(pending)) is not None:
            return self._duration(chunk.level.estimate)

        if pending.step == FINAL_STEP:
            return self._duration(number.final_wall(number.needs, number.final_estimate))

        step = number.steps[pending.step]

        return self._duration(0.0 if step.chunks > 1 else step.estimate)

    @staticmethod
    def begin(pending: PendingStep, cpus: int) -> float:
        """Start an item's job, on some CPUs.

        Returns:
            float: How long it runs, until it ends or its chunk does.
        """
        number = sim_number(pending)

        if (chunk := sim_chunk(pending)) is not None:
            chunk.started = True
            return chunk.level.times[chunk.part]

        if pending.step == FINAL_STEP:
            return number.final_wall(cpus, number.final_time)

        step = number.steps[pending.step]

        return 0.0 if step.chunks > 1 else step.time

    def end(self, pending: PendingStep, chunk: SimChunk | None) -> tuple[Successors[PendingStep], SimChunk | None]:
        """End an item's job, or the chunk it is running, which for a level's first may go on with one not yet started.

        Returns:
            tuple[Successors[PendingStep], SimChunk | None]: What follows the job, and any chunk it goes on with.
        """
        number = sim_number(pending)

        if chunk is not None:
            chunk.ended = True
            level = chunk.level

            if all(x.ended for x in level.chunks):
                return self._next(number, pending.step), None

            following = (
                next((x for x in level.chunks if not x.started), None)
                if sim_chunk(pending) is level.chunks[0]
                else None
            )

            if following is not None:
                following.started = True

            return None, following

        if pending.step == FINAL_STEP:
            return None, None

        step = number.steps[pending.step]

        if step.chunks > 1:
            level = SimLevel(step.estimate / step.chunks, tuple(step.time / step.chunks for _ in range(step.chunks)))
            level.chunks = [SimChunk(level, part) for part in range(step.chunks)]

            return Several(pending_step(number, pending.step, chunk) for chunk in level.chunks), None

        return self._next(number, pending.step), None

    def run(self, priority: Priority, *, backfill: bool = True) -> Metrics:  # ruff: ignore[complex-structure] (A loop of the simulated clock, as CpuPool.run's)
        """Run the batch to its end, starting items in the order given.

        Returns:
            Metrics: What the batch shows.
        """
        state: _RunState[PendingStep] = _RunState(
            self.cpus,
            self.skip,
            priority,
            self.last,
            self.needs,
            None,
            self.filler,
            self.duration if backfill else None,
        )
        order = itertools.count()
        # Each running job's end, the order it started or went on in, its item and CPUs, and the chunk it runs, if any.
        ends: dict[
            concurrent.futures.Future[Successors[PendingStep]], tuple[float, int, PendingStep, int, SimChunk | None]
        ] = {}
        queued: dict[int, float] = {}
        waits: list[float] = []
        finished: list[float] = []
        held = 0.0

        def enqueue(successors: Successors[PendingStep]) -> None:
            items = successors if isinstance(successors, Several) else (successors,)

            for item in items:
                if item is not None:
                    queued[id(item)] = self.now
                    state.enqueue(item)

        for number in self.numbers:
            enqueue(self.first(number))

        while True:
            while (started := state.start_next()) is not None:
                pending, job = started
                future: concurrent.futures.Future[Successors[PendingStep]] = concurrent.futures.Future()
                state.running[future] = job
                wall = self.begin(pending, job.cpus)
                self.started.append(pending)
                held += wall * job.cpus
                ends[future] = (self.now + wall, next(order), pending, job.cpus, sim_chunk(pending))

                if pending.step == FINAL_STEP and sim_number(pending).needs > 1:
                    waits.append(self.now - queued[id(pending)])

            if not state.running:
                break

            self.now = min(end for end, *_ in ends.values())

            for future, (end, _, pending, cpus, chunk) in sorted(ends.items(), key=lambda x: x[1][1]):
                if end > self.now:
                    continue

                successors, following = self.end(pending, chunk)

                if following is not None:
                    wall = following.level.times[following.part]
                    self.started.append(pending_step(sim_number(pending), pending.step, following))
                    held += wall * cpus
                    ends[future] = (self.now + wall, next(order), pending, cpus, following)
                    continue

                del ends[future]
                future.set_result(None)
                state.finish(future)
                enqueue(successors)

                if pending.step == FINAL_STEP:
                    finished.append(self.now)

        assert len(finished) == len(self.numbers), "Every number is finished"

        return Metrics(
            makespan=self.now,
            idle=self.cpus * self.now - held,
            mean_completion=sum(finished) / len(finished),
            worst_completion=max(finished),
            mean_wait=sum(waits) / len(waits) if waits else 0.0,
            worst_wait=max(waits, default=0.0),
        )


def lower_bound(numbers: Sequence[SimNumber], cpus: int = CPUS) -> float:
    """Give the least time a batch could take: its CPU time on one thread each, over the CPUs, or its longest number.

    A number takes at least its steps one after another, each level of ECM over as many CPUs as it has chunks, and its
    final method on every CPU.

    Returns:
        float: The seconds.
    """
    work = sum(sum(x.time for x in number.steps.values()) + number.final_time for number in numbers)
    longest = max(
        sum(x.time / min(x.chunks, cpus) for x in number.steps.values()) + number.final_wall(cpus, number.final_time)
        for number in numbers
    )

    return max(work / cpus, longest)


def _ecm_step(level: int) -> int:
    """Give the step running a level of ECM.

    Returns:
        int: The index into STEPS.
    """
    step = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL - 1
    assert STAGES[step + 1].level == level
    assert STEPS[step].stage == step + 1

    return step


def make_number(
    rng: random.Random, digits: int, final: float, serial: float, *, ecm_share: float, noise: float
) -> SimNumber:
    """Make a number of a size: rho, P-1 and ECM level by level, then a final method, each step finding nothing.

    ECM takes ecm_share of the final method's CPU time, over digits / 4 - 1 levels from the schedule's first, each 1.3
    times as long as the one before, and a level longer than CHUNK_SECONDS is divided into chunks of no more than that.
    Each job's time is its estimate times a lognormal factor of the noise.

    Returns:
        SimNumber: The number.
    """

    def actual(estimate: float) -> float:
        return estimate * math.exp(rng.gauss(0.0, noise)) if noise else estimate

    levels = max(1, digits // 4 - 1)
    ratio = 1.3
    first = ecm_share * final * (ratio - 1) / (ratio**levels - 1)
    steps = {
        0: SimStep(0, rho := max(0.05, 0.002 * final), actual(rho)),
        1: SimStep(1, pm1 := 0.01 * final, actual(pm1)),
    }

    for level in range(ECM_MIN_LEVEL, ECM_MIN_LEVEL + levels):
        estimate = first * ratio ** (level - ECM_MIN_LEVEL)
        step = _ecm_step(level)
        steps[step] = SimStep(step, estimate, actual(estimate), max(1, math.ceil(estimate / CHUNK_SECONDS)))

    # A size of its own, so that numbers of the same size are ordered as the engine would order distinct numbers.
    return SimNumber([digits * 10**6 + rng.randrange(10**6)], steps, final, actual(final), serial)


def siqs_time(digits: int) -> float:
    """Give a rough CPU time of SIQS at a size.

    Returns:
        float: The seconds.
    """
    return 20.0 * math.exp(0.13 * (digits - 65))


def nfs_time(digits: int) -> float:
    """Give a rough CPU time of NFS at a size.

    Returns:
        float: The seconds.
    """
    return 3500.0 * math.exp(0.115 * (digits - 105))


def scenario(name: str, *, noise: float = 0.0, seed: int = 0) -> list[SimNumber]:
    """Make the batch of a scenario.

    - small: 160 numbers of 60-70 digits, whose final methods take one CPU.
    - mid: 40 numbers of 95-99 digits, whose final methods need 2-4 CPUs.
    - large: 4 numbers of 105-120 digits, whose final methods need 8 CPUs or more, after long chunked ECM.
    - mixed: 100 small, 16 mid and 2 large numbers.
    - one: a single large number.

    Returns:
        list[SimNumber]: The batch.
    """
    # ruff: ignore[suspicious-non-cryptographic-random-usage] (A repeatable batch, not a secret)
    rng = random.Random(f"{name}:{seed}")

    def small() -> SimNumber:
        digits = rng.randint(60, 70)
        return make_number(rng, digits, siqs_time(digits), 0.1, ecm_share=0.25, noise=noise)

    def mid() -> SimNumber:
        digits = rng.randint(95, 99)
        return make_number(rng, digits, siqs_time(digits), 0.1, ecm_share=0.25, noise=noise)

    def large() -> SimNumber:
        digits = rng.randint(105, 120)
        return make_number(rng, digits, nfs_time(digits), 0.05, ecm_share=0.3, noise=noise)

    makers: dict[str, list[tuple[int, Callable[[], SimNumber]]]] = {
        "small": [(160, small)],
        "mid": [(40, mid)],
        "large": [(4, large)],
        "mixed": [(100, small), (16, mid), (2, large)],
        "one": [(1, large)],
    }

    return [make() for count, make in makers[name] for _ in range(count)]


SCENARIOS = ("small", "mid", "large", "mixed", "one")


def largest_first(pending: PendingStep) -> tuple[int, ...]:
    """Order items by their number's size, largest first, then by step, with the chunks but the first after all others.

    Returns:
        tuple[int, ...]: The priority.
    """
    filler = (chunk := pending.chunk) is not None and chunk.part > 0

    return (int(filler), -max(pending.number.composite_factors), pending.step)


def earliest_step_first(pending: PendingStep) -> tuple[int, ...]:
    """Order items by their step, then by their number's size, largest first, with the chunks but the first last.

    The numbers are all of one refill, the first, as a batch's are (FactorEngine._priority).

    Returns:
        tuple[int, ...]: The priority.
    """
    filler = (chunk := pending.chunk) is not None and chunk.part > 0
    step = len(STEPS) if filler else pending.step

    return (int(filler), 0, step, -max(pending.number.composite_factors))
