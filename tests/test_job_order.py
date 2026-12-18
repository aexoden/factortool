# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests of the order standard mode starts its jobs in, by simulating batches through the pool's scheduling."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factortool.engine import PendingStep

import pytest

from factortool.engine import FactorEngine
from factortool.interrupt import InterruptState
from factortool.jobs import CpuPool, Successors

from .helpers import make_config
from .simulation import (
    CPUS,
    NOISE,
    Metrics,
    Priority,
    Simulation,
    earliest_step_first,
    largest_first,
    lower_bound,
    pending_step,
    scenario,
    sim_chunk,
    sim_number,
)

# For each scenario, the most its makespan may be as a multiple of the least it could be (lower_bound), and the most
# of its CPU time that may be idle, in the order the engine starts its jobs. Neither bound is tight: final methods on
# several CPUs cost more CPU time than lower_bound counts, and a batch of a few numbers has long stretches with too
# little to run on every CPU, such as each number's early levels of ECM.
BOUNDS: dict[str, tuple[float, float]] = {
    "small": (1.05, 0.05),
    "mid": (1.45, 0.15),
    "large": (2.2, 0.26),
    "mixed": (1.65, 0.22),
    "one": (1.05, 0.40),
}


def simulate(monkeypatch: pytest.MonkeyPatch, name: str, priority: Priority, *, noise: float, seed: int) -> Metrics:
    """Simulate a scenario's batch, starting items in an order.

    Returns:
        Metrics: What the batch shows.
    """
    return Simulation(monkeypatch, scenario(name, noise=noise, seed=seed), noise=noise).run(priority)


def described(items: list[PendingStep], numbers: list[object]) -> list[tuple[int, int, int | None]]:
    """Describe items by their number's place in its batch, their step and their chunk's part, to compare runs.

    Returns:
        list[tuple[int, int, int | None]]: The descriptions.
    """
    return [(numbers.index(x.number), x.step, None if x.chunk is None else x.chunk.part) for x in items]


def test_the_simulation_starts_jobs_in_the_order_the_pool_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the simulation runs the pool's scheduling as CpuPool.run does, on one CPU, where its order is fixed.

    The same numbers, with levels of ECM run as chunks, are run through the real pool, each job doing what the
    simulation's does, but at once.
    """
    simulated = Simulation(monkeypatch, scenario("mid")[:3], cpus=1)
    _ = simulated.run(earliest_step_first, backfill=False)

    real = Simulation(monkeypatch, scenario("mid")[:3], cpus=1)
    started: list[PendingStep] = []

    def work(pending: PendingStep) -> Successors[PendingStep]:
        started.append(pending)
        _ = real.begin(pending, 1)
        chunk = sim_chunk(pending)

        while True:
            successors, following = real.end(pending, chunk)

            if following is None:
                return successors

            started.append(pending_step(sim_number(pending), pending.step, following))
            chunk = following

    CpuPool(1).run(
        [real.first(number) for number in real.numbers],
        work,
        skip=real.skip,
        priority=earliest_step_first,
        last=real.last,
        needs=real.needs,
        filler=real.filler,
    )

    assert len(started) > 3 * 20
    assert described(started, list(real.numbers)) == described(simulated.started, list(simulated.numbers))


def test_the_engine_starts_the_earliest_step_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the engine orders its items as the simulation's earliest_step_first does, kept over largest_first."""
    engine = FactorEngine(make_config(max_threads=CPUS), InterruptState())
    simulation = Simulation(monkeypatch, scenario("mixed")[::10])
    _ = simulation.run(earliest_step_first)

    assert any(x.chunk is not None and x.chunk.part > 0 for x in simulation.started)
    assert [engine._priority(x) for x in simulation.started] == [earliest_step_first(x) for x in simulation.started]


@pytest.mark.parametrize(("noise", "seed"), [(0.0, 0), (NOISE, 0), (NOISE, 1), (NOISE, 2)])
@pytest.mark.parametrize("name", list(BOUNDS))
def test_a_batch_keeps_the_cpus_busy(monkeypatch: pytest.MonkeyPatch, name: str, noise: float, seed: int) -> None:
    """Test that each scenario's batch, in the engine's order, ends near the least time it could, with few CPUs idle."""
    numbers = scenario(name, noise=noise, seed=seed)
    metrics = Simulation(monkeypatch, numbers, noise=noise).run(earliest_step_first)
    makespan, idle = BOUNDS[name]

    assert metrics.makespan <= makespan * lower_bound(numbers)
    assert metrics.idle <= idle * CPUS * metrics.makespan
    assert metrics.worst_completion == metrics.makespan


@pytest.mark.parametrize("name", ["large", "one"])
def test_the_order_does_not_matter_with_fewer_numbers_than_cpus(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Test that a batch whose numbers all start at once runs the same in either order, exactly estimated."""
    earliest = simulate(monkeypatch, name, earliest_step_first, noise=0.0, seed=0)
    largest = simulate(monkeypatch, name, largest_first, noise=0.0, seed=0)

    assert earliest == largest


def test_largest_number_first_would_delay_the_small_numbers_of_a_mixed_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the trade-off that keeps the earliest step first, in place of each number's next step by size.

    Taking the largest number's next step first starts each final method needing several CPUs sooner, so that in a
    batch of mid-size numbers they wait less, fewer CPUs are left idle and the numbers finish sooner, the more so on
    fewer CPUs. But in a batch of mixed sizes it holds the smaller numbers back behind every step of the larger ones,
    finishing numbers 6-24% later on average on 16 CPUs, and far later on 8, which matters as assignments expire, so it
    is rejected.
    """
    seeds = range(3)

    def total(name: str, priority: Priority) -> Metrics:
        runs = [simulate(monkeypatch, name, priority, noise=0.0, seed=seed) for seed in seeds]
        return Metrics(*(sum(x) for x in zip(*runs, strict=True)))

    mid, mid_largest = total("mid", earliest_step_first), total("mid", largest_first)
    mixed, mixed_largest = total("mixed", earliest_step_first), total("mixed", largest_first)

    assert mid_largest.idle < 0.8 * mid.idle
    assert mid_largest.mean_wait < 0.5 * mid.mean_wait
    assert mid_largest.mean_completion < mid.mean_completion
    assert mixed_largest.mean_completion > 1.15 * mixed.mean_completion


def run_order(monkeypatch: pytest.MonkeyPatch, name: str, order: str, *, noise: float, seed: int) -> Metrics:
    """Simulate a scenario's batch in the order the engine starts its jobs in with a job order.

    Returns:
        Metrics: What the batch shows.
    """
    engine = FactorEngine(make_config(max_threads=CPUS, job_order=order), InterruptState())

    return simulate(monkeypatch, name, engine._priority, noise=noise, seed=seed)


@pytest.mark.parametrize("order", ["smallest", "depth"])
@pytest.mark.parametrize("name", list(BOUNDS))
def test_every_job_order_keeps_the_cpus_busy(monkeypatch: pytest.MonkeyPatch, name: str, order: str) -> None:
    """Test that each job order but the default finishes each scenario's batch near the least time, few CPUs idle.

    The bounds are the default order's (test_a_batch_keeps_the_cpus_busy), loosened, as smallest and depth leave more
    CPUs idle at the end of a batch of small numbers, whose last jobs aren't the shortest.
    """
    numbers = scenario(name, noise=NOISE)
    metrics = run_order(monkeypatch, name, order, noise=NOISE, seed=0)
    makespan, idle = BOUNDS[name]

    assert metrics.makespan <= 1.1 * makespan * lower_bound(numbers)
    assert metrics.idle <= (idle + 0.07) * CPUS * metrics.makespan


@pytest.mark.parametrize("name", ["small", "mid", "mixed"])
def test_the_depth_order_finishes_numbers_sooner(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Test that depth order finishes a batch's numbers sooner on average than smallest does, and than largest."""

    def mean_completion(order: str) -> float:
        return sum(run_order(monkeypatch, name, order, noise=0.0, seed=seed).mean_completion for seed in range(3))

    depth = mean_completion("depth")

    assert depth < 0.9 * mean_completion("smallest")
    assert depth < 0.8 * mean_completion("largest")
