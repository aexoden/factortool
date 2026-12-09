# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for how far tuning has come: its sizes' progress and the forecast of the time left."""

from __future__ import annotations

import math

import pytest

from factortool.tune.planner import simulate
from factortool.tune.status import Forecast, forecast, forecast_left, progress

from .test_tune import simulation


def test_a_forecast_gives_the_runs_and_time_the_forecast_of_plan_gives() -> None:
    """Test that a forecast counts the runs --plan would list, and the time until the last ends."""
    sim = simulation()
    assessment = sim.assessment(sim.setup(60, 62, ["siqs"]))
    runs = simulate(assessment, cpus=sim.cpus, duration=lambda x: x.wall or 0.0)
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
        (Forecast(10, 9600.0, capped=False, probes=0, cpu_time=1.0), 0.0, "about 2h 40m"),
        (Forecast(10, 9600.0, capped=False, probes=0, cpu_time=1.0), 600.0, "about 2h 30m"),
        (Forecast(10, 9600.0, capped=False, probes=0, cpu_time=1.0), 9600.0, "little"),
        (Forecast(300, 9600.0, capped=True, probes=0, cpu_time=1.0), 0.0, "at least 2h 40m"),
        (Forecast(10, 9600.0, capped=False, probes=1, cpu_time=1.0), 0.0, "at least 2h 40m"),
        (Forecast(2, 0.01, capped=False, probes=2, cpu_time=1.0), 0.0, "unknown"),
    ],
    ids=["new", "aged", "passed", "capped", "probes", "only-probes"],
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
