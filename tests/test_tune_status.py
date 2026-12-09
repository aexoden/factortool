# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for how far tuning has come: its sizes' progress and the forecast of the time left."""

from __future__ import annotations

import math

import pytest

from factortool.costs import NEAR_DIGITS
from factortool.tune.planner import forecast_time, simulate
from factortool.tune.status import (
    Forecast,
    Progress,
    RefitEnded,
    RefitStarted,
    RunEnded,
    RunStarted,
    SizeProgress,
    TuneStatus,
    Waiting,
    forecast,
    forecast_left,
    format_cpus,
    progress,
)

from .test_tune import simulation


def test_a_forecast_gives_the_runs_and_time_the_forecast_of_plan_gives() -> None:
    """Test that a forecast counts the runs --plan would list, and the time until the last ends."""
    sim = simulation()
    assessment = sim.assessment(sim.setup(60, 62, ["siqs"]))
    runs = simulate(assessment, cpus=sim.cpus, duration=forecast_time)
    made = forecast(assessment)

    assert runs
    assert (made.runs, made.wall, made.capped) == (len(runs), max(x.end for x in runs), False)
    assert made.probes == sum(x.candidate.kind == "probe" for x in runs)
    assert made.cpu_time >= 0


def test_a_forecast_stopped_at_its_most_runs_gives_the_time_as_at_least_theirs() -> None:
    """Test that a forecast reaching its most runs says so, giving the time of the runs it scheduled."""
    sim = simulation()
    assessment = sim.assessment(sim.setup(60, 64, ["tf", "rho", "pm1", "ecm", "siqs"]))
    made = forecast(assessment, max_runs=2)

    assert (made.runs, made.capped) == (2, True)
    assert forecast_left(made, 0.0).startswith("at least ")


def test_a_forecast_leaves_out_the_time_of_runs_projected_to_sizes_with_none_near() -> None:
    """Test that runs at sizes a step has no runs near are counted, but their projected time isn't."""
    sim = simulation()
    _ = sim.tune(sim.setup(40, 40, ["siqs"]))
    assessment = sim.assessment(sim.setup(40, 60, ["siqs"]))
    runs = simulate(assessment, cpus=sim.cpus, duration=lambda x: x.wall or 0.0)
    projected = [x for x in runs if x.candidate.projected]
    made = forecast(assessment)

    assert projected
    assert all(x.candidate.sample.digits > 40 + NEAR_DIGITS for x in projected)
    assert made.projected == len(projected)
    assert made.wall < max(x.end for x in runs)
    assert forecast_left(made, 0.0).startswith(("at least ", "unknown"))


def test_a_forecast_with_nothing_to_run_takes_no_time() -> None:
    """Test that a forecast from an assessment needing no runs gives none."""
    sim = simulation()
    setup = sim.setup(60, 62, ["siqs"])
    _ = sim.tune(setup)
    made = forecast(sim.assessment(setup))

    assert (made.runs, made.wall, made.capped) == (0, 0.0, False)


@pytest.mark.parametrize(
    ("made", "elapsed", "expected"),
    [
        (Forecast(10, 9600.0, capped=False, probes=0, projected=0, cpu_time=1.0), 0.0, "about 2h 40m"),
        (Forecast(10, 9600.0, capped=False, probes=0, projected=0, cpu_time=1.0), 600.0, "about 2h 30m"),
        (Forecast(10, 9600.0, capped=False, probes=0, projected=0, cpu_time=1.0), 9600.0, "little"),
        (Forecast(300, 9600.0, capped=True, probes=0, projected=0, cpu_time=1.0), 0.0, "at least 2h 40m"),
        (Forecast(10, 9600.0, capped=False, probes=1, projected=0, cpu_time=1.0), 0.0, "at least 2h 40m"),
        (Forecast(2, 0.01, capped=False, probes=2, projected=0, cpu_time=1.0), 0.0, "unknown"),
        (Forecast(10, 9600.0, capped=False, probes=0, projected=3, cpu_time=1.0), 0.0, "at least 2h 40m"),
        (Forecast(3, 0.0, capped=False, probes=0, projected=3, cpu_time=1.0), 0.0, "unknown"),
    ],
    ids=["new", "aged", "passed", "capped", "probes", "only-probes", "projected", "only-projected"],
)
def test_the_time_left_counts_down_from_the_forecast(made: Forecast, elapsed: float, expected: str) -> None:
    """Test that the time left is the forecast's less the time since, never below none."""
    assert forecast_left(made, elapsed) == expected


def test_progress_gives_each_sizes_settlement_and_uncertainty() -> None:
    """Test that progress gives the sizes settled, but for the steps --methods leaves out, and how closely each is.

    Only SIQS is tuned, so the pretests are left out, and the sizes settle as the report counts them, but for those.
    """
    sim = simulation()
    setup = sim.setup(60, 62, ["siqs"])
    before = progress(sim.assessment(setup))
    _ = sim.tune(setup)
    assessment = sim.assessment(setup)
    after = progress(assessment)

    assert [x.digits for x in before.sizes] == [60, 61, 62]
    assert before.settled == frozenset()
    assert all(math.isinf(x.uncertainty) for x in before.sizes)
    assert not assessment.settled
    assert after.settled == frozenset({60, 61, 62})
    assert [x.uncertainty for x in after.sizes] == [x.uncertainty for x in assessment.sizes]


def test_each_job_takes_the_lowest_cpus_free_and_gives_them_up_as_it_ends() -> None:
    """Test that runs and refits take the lowest CPUs free, and the free CPUs are those no job holds."""
    status = TuneStatus(4, 1000.0)
    status.apply(RunStarted(0, "SIQS at 92 digits", 1, 245.0, 1000.0))
    status.apply(RunStarted(1, "NFS at 99 digits on 2 threads", 2, 1320.0, 1010.0))
    status.apply(RefitStarted(1020.0))

    assert [(x.label, x.cpus) for x in status.held()] == [
        ("SIQS at 92 digits", (0,)),
        ("NFS at 99 digits on 2 threads", (1, 2)),
        ("refitting the costs", (3,)),
    ]
    assert status.free() == []

    status.apply(RunEnded(0, "made"))
    status.apply(RunStarted(2, "TF at 30 digits", 1, None, 1030.0))

    assert status.jobs[2].cpus == (0,)

    status.apply(RunEnded(1, "failed"))
    status.apply(RunEnded(1, "failed"))
    status.apply(RunStarted(3, "SIQS at 40 digits", 1, None, 1040.0))
    status.apply(RunEnded(3, "abandoned"))

    assert status.free() == [1, 2]
    assert (status.made, status.failed) == (1, 1)


def test_the_status_says_what_each_cpu_is_doing_and_how_far_tuning_has_come() -> None:
    """Test that the status sums up the sizes settled, runs made and time left, and gives each CPU's job and time."""
    status = TuneStatus(4, 1000.0, time_limit=7200.0)
    status.apply(RunStarted(0, "SIQS at 92 digits", 1, 245.0, 1000.0))
    status.apply(RunStarted(1, "NFS at 99 digits on 2 threads", 2, None, 1010.0))
    status.apply(RunStarted(2, "TF at 30 digits", 1, 0.01, 1010.0))
    status.apply(RunEnded(2, "made"))
    status.apply(Waiting("until the refit running ends"))
    status.apply(RefitStarted(1100.0))
    made = Forecast(40, 9600.0, capped=False, probes=0, projected=0, cpu_time=1.0)
    sizes = (SizeProgress(30, settled=True, uncertainty=0.05), SizeProgress(31, settled=False, uncertainty=0.2))
    status.apply(RefitEnded(Progress(sizes, made)))

    assert status.forecast == (made, 1100.0)
    assert status.summary(1700.0) == (
        "Tuning for 12m, 1 of 2 sizes settled, 1 run made, time left about 2h 30m by the forecast, "
        "1h 48m to the time limit"
    )
    assert status.job_lines(1190.0) == [
        "CPU 1: SIQS at 92 digits, 3m of about 4m",
        "CPUs 2\u20133: NFS at 99 digits on 2 threads, 3m",
        "CPU 4: free, until the refit running ends",
    ]


def test_a_status_before_any_refit_or_run_says_only_how_long_tuning_has_run() -> None:
    """Test that a status with nothing known yet gives only the time tuning has run and the runs made, none."""
    status = TuneStatus(2, 1000.0)

    assert status.summary(1030.0) == "Tuning for 30s, 0 runs made"
    assert status.job_lines(1030.0) == ["CPUs 1\u20132: free"]


@pytest.mark.parametrize(
    ("cpus", "expected"),
    [((2,), "CPU 3"), ((2, 3), "CPUs 3\u20134"), ((0, 2), "CPUs 1, 3"), ((), "no CPU")],
    ids=["one", "range", "apart", "none"],
)
def test_cpus_are_named_by_their_place_from_one(cpus: tuple[int, ...], expected: str) -> None:
    """Test that CPUs are named from one, consecutive ones as a range."""
    assert format_cpus(cpus) == expected
