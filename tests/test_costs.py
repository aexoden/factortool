# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the fitted cost of each factoring step."""

from __future__ import annotations

import math
import random

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factortool.database import StateDatabase

import pytest

from factortool.costs import (
    COST_FEATURES,
    CostEstimate,
    CostFit,
    CostRun,
    Step,
    Versions,
    fit_costs,
    latest_cado_nfs_version,
    load_tuning_runs,
)

SIQS = Step("siqs")
CADO = Step("nfs_cado")


def log_n(digits: int) -> float:
    """Give the log of a number in the middle of a size.

    Returns:
        float: The log.
    """
    return (digits - 0.5) * math.log(10)


def siqs_cost(digits: int) -> float:
    """Give the true cost of SIQS at a size, in the form the fit assumes.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    return math.exp(-20.0 + 0.9 * COST_FEATURES["siqs"](log_n(digits)))


def siqs_runs(sizes: list[int], noise: float, seed: int = 0) -> list[CostRun]:
    """Make runs of SIQS whose costs scatter around the true cost by the given share.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)

    return [CostRun(SIQS, d, log_n(d), None, siqs_cost(d) * math.exp(rng.gauss(0, noise))) for d in sizes]


def test_a_fit_recovers_the_cost_it_was_made_from() -> None:
    """Test that the fit's estimate and interval hold the true cost, both within the runs and a little beyond."""
    fit = CostFit.fit(SIQS, siqs_runs([50, 55, 60, 65, 70] * 4, noise=0.05))

    assert fit is not None

    for digits in (50, 62, 70, 75):
        estimate = fit.estimate(digits)
        assert estimate.low < siqs_cost(digits) < estimate.high
        assert estimate.cost == pytest.approx(siqs_cost(digits), rel=0.1)


def test_more_runs_narrow_the_interval_of_the_mean() -> None:
    """Test that more runs pin the mean cost down, though runs vary as much as ever."""
    few = CostFit.fit(SIQS, siqs_runs([50, 60, 70], noise=0.1))
    many = CostFit.fit(SIQS, siqs_runs([50, 60, 70] * 30, noise=0.1))

    assert few is not None
    assert many is not None
    assert many.estimate(60).relative_width < few.estimate(60).relative_width / 3
    assert many.estimate(60).relative_width < 0.05


def test_a_fixed_cost_that_dominates_small_sizes_is_fitted_once_runs_cover_three_sizes() -> None:
    """Test that the fit bends to follow a cost the feature alone can't, such as a tool's start-up cost."""

    def cost(digits: int) -> float:
        return 0.02 + siqs_cost(digits)

    sizes = [30, 40, 50, 60, 70]
    fit = CostFit.fit(SIQS, [CostRun(SIQS, d, log_n(d), None, cost(d)) for d in sizes * 2])

    assert fit is not None
    assert fit.curvature

    for digits in sizes:
        assert fit.estimate(digits).cost == pytest.approx(cost(digits), rel=0.25)


def test_runs_at_two_sizes_are_fitted_without_curvature() -> None:
    """Test that the curvature isn't fitted until runs cover three sizes, as two can't show it."""
    fit = CostFit.fit(SIQS, siqs_runs([50, 70] * 3, noise=0.05))

    assert fit is not None
    assert not fit.curvature
    assert fit.dof == fit.estimate(60).dof == 4


@pytest.mark.parametrize(
    "sizes", [[], [60], [60, 70], [60, 60, 60, 60]], ids=["none", "one", "no-spare-run", "one-size"]
)
def test_a_step_needs_runs_at_two_sizes_and_one_spare_to_be_fitted(sizes: list[int]) -> None:
    """Test that the fit needs more runs than coefficients, at more than one size, to give an interval."""
    assert CostFit.fit(SIQS, siqs_runs(sizes, noise=0.05)) is None


def test_runs_at_one_size_arent_fitted_however_their_numbers_differ() -> None:
    """Test that runs at one digit count aren't fitted, as a slope between their slightly different numbers is noise."""
    runs = [CostRun(SIQS, 60, log_n(60) + i * 0.1, None, siqs_cost(60) * (1 + i / 100)) for i in range(6)]

    assert CostFit.fit(SIQS, runs) is None


def test_an_estimate_too_large_to_represent_is_infinite() -> None:
    """Test that an estimate whose cost or interval is too large for a float, as far beyond a fit's runs, is inf."""
    estimate = CostEstimate(800.0, 800.0, 1)

    assert estimate.cost == estimate.high == estimate.relative_width == math.inf
    assert estimate.low == pytest.approx(1.0)


def cado_runs() -> list[CostRun]:
    """Make runs of CADO-NFS whose costs step up by half between its c60 and c65 parameter files.

    Returns:
        list[CostRun]: The runs.
    """
    feature = COST_FEATURES["nfs_cado"]
    runs: list[CostRun] = []

    for digits, parameter_set, noise in [(58, "c60", 1.01), (60, "c60", 0.99), (62, "c60", 1.0), (63, "c65", 1.0)]:
        step = 1.5 if parameter_set == "c65" else 1.0
        cost = math.exp(-10.0 + 0.8 * feature(log_n(digits))) * step * noise
        runs.append(CostRun(CADO, digits, log_n(digits), parameter_set, cost))

    runs.append(CostRun(CADO, 67, log_n(67), "c65", math.exp(-10.0 + 0.8 * feature(log_n(67))) * 1.5))

    return runs


def test_each_parameter_set_has_its_own_level_with_a_shared_slope() -> None:
    """Test that the cost steps where the parameter set changes, a set with few runs borrowing the others' slope."""
    fit = CostFit.fit(CADO, cado_runs())

    assert fit is not None
    assert fit.sets_at(61) == ("c60",)
    assert fit.sets_at(66) == ("c65",)
    assert fit.sets_at(70) == ("c65",)
    growth = math.exp(0.8 * (COST_FEATURES["nfs_cado"](log_n(63)) - COST_FEATURES["nfs_cado"](log_n(62))))
    assert fit.estimate(63).cost / fit.estimate(62).cost == pytest.approx(1.5 * growth, rel=0.05)


def test_a_size_between_two_parameter_sets_could_be_either() -> None:
    """Test that a size between runs of different sets is estimated to cover both, as the switch is unknown."""
    runs = [run for run in cado_runs() if run.digits != 63]
    fit = CostFit.fit(CADO, runs)

    assert fit is not None
    assert fit.sets_at(64) == ("c60", "c65")

    estimate = fit.estimate(64)
    in_c60 = fit._estimate_in_set(log_n(64), "c60")
    in_c65 = fit._estimate_in_set(log_n(64), "c65")

    assert estimate.low == pytest.approx(min(in_c60.low, in_c65.low))
    assert estimate.high == pytest.approx(max(in_c60.high, in_c65.high))


def test_every_step_with_enough_runs_is_fitted() -> None:
    """Test that each step is fitted from its own runs, and a step with too few is left out."""
    ecm = Step("ecm", 11000)
    runs = [*siqs_runs([50, 60, 70], noise=0.05), CostRun(ecm, 60, log_n(60), None, 0.01)]

    assert list(fit_costs(runs)) == [SIQS]


def add_session(database: StateDatabase, cpu_model: str | None, yafu: str | None, cado_nfs: str | None) -> int:
    """Record a session that ran on the given CPU with the given tools.

    Returns:
        int: The session's id.
    """
    with database.transaction() as db:
        cursor = db.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode, cpu_model, yafu_version, cado_nfs_version) "
            "VALUES (0, 'tune', 'standard', ?, ?, ?)",
            (cpu_model, yafu, cado_nfs),
        )

    assert cursor.lastrowid is not None

    return cursor.lastrowid


def add_run(
    database: StateDatabase,
    session_id: int,
    method: str,
    wall_time: float | None,
    *,
    cpus: int | None = 1,
    tuning: bool = True,
    outcome: str = "no_factor",
    b1: int | None = None,
    curves: int | None = None,
) -> None:
    """Record a single-threaded run of a 60-digit composite, whose CPU time is unknown."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, cpus, tuning, outcome, "
            "ecm_b1, ecm_curves) VALUES (?, ?, ?, 60, 0, ?, 1, ?, ?, ?, ?, ?)",
            (session_id, method, str(10**59 + 1), wall_time, cpus, int(tuning), outcome, b1, curves),
        )


def test_only_finished_tuning_runs_on_this_machine_and_these_tools_are_costed(database: StateDatabase) -> None:
    """Test that the costs come from tuning runs alone, made on the same CPU with the same tools, that finished.

    A run's cost is its wall time times the CPUs its job held, or its threads where those weren't recorded. ECM's
    runs count only if they found no factor, as one that stopped early still paid YAFU's start-up.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    current = add_session(database, "CPU", "3.1.9", None)
    earlier_cado = add_session(database, "CPU", "3.1.9", "abc")
    other_yafu = add_session(database, "CPU", "2.0", "abc")
    other_cpu = add_session(database, "Other", "3.1.9", "abc")
    unknown = add_session(database, "CPU", None, None)

    add_run(database, current, "siqs", 2.0)
    add_run(database, current, "siqs", 1.5, cpus=2)
    add_run(database, current, "siqs", 1.25, cpus=None)
    add_run(database, current, "siqs", 3.0, tuning=False)
    add_run(database, current, "siqs", 4.0, outcome="tool_failure")
    add_run(database, current, "siqs", None)
    add_run(database, current, "ecm", 8.0, b1=11000, curves=16)
    add_run(database, current, "ecm", 2.0, outcome="split", b1=11000, curves=2)
    add_run(database, current, "nfs_cado", 5.0)
    add_run(database, earlier_cado, "nfs_cado", 6.0)
    add_run(database, earlier_cado, "tf", 0.5)
    add_run(database, other_yafu, "siqs", 7.0)
    add_run(database, other_yafu, "tf", 0.25)
    add_run(database, other_cpu, "tf", 0.125)
    add_run(database, unknown, "siqs", 9.0)
    add_run(database, unknown, "nfs_cado", 9.0)

    costs = [(run.step, run.cost) for run in load_tuning_runs(database, versions)]

    assert costs == [
        (SIQS, 2.0),
        (SIQS, 3.0),
        (SIQS, 1.25),
        (Step("ecm", 11000), 0.5),
        (CADO, 6.0),
        (Step("tf"), 0.5),
        (Step("tf"), 0.25),
    ]


def test_the_latest_cado_nfs_version_is_the_last_one_recorded(database: StateDatabase) -> None:
    """Test that the CADO-NFS version in use is taken as the last one a session recorded."""
    assert latest_cado_nfs_version(database) is None

    _ = add_session(database, None, None, "old")
    _ = add_session(database, None, None, "new")
    _ = add_session(database, None, None, None)

    assert latest_cado_nfs_version(database) == "new"


def test_runs_whose_sets_hide_the_curvature_are_fitted_without_it() -> None:
    """Test that a step falls back to a straight fit where its sets leave too few sizes each to show curvature."""
    feature = COST_FEATURES["nfs_cado"]
    runs = [
        CostRun(CADO, digits, log_n(digits), parameter_set, math.exp(0.8 * feature(log_n(digits))) * noise)
        for digits, parameter_set, noise in [(58, "c60", 1.0), (60, "c60", 1.01), (60, "c60", 0.99), (63, "c65", 1.0)]
    ]
    runs.append(CostRun(CADO, 63, log_n(63), "c65", runs[-1].cost * 1.02))

    fit = CostFit.fit(CADO, runs)

    assert fit is not None
    assert not fit.curvature


def test_the_set_of_a_size_between_doesnt_depend_on_the_order_runs_came_in() -> None:
    """Test that where one size has runs in two sets, the sets of the sizes around it are always chosen alike."""
    feature = COST_FEATURES["nfs_cado"]

    def run(digits: int, parameter_set: str) -> CostRun:
        return CostRun(CADO, digits, log_n(digits), parameter_set, math.exp(0.8 * feature(log_n(digits))))

    runs = [run(50, "a"), run(55, "a"), run(60, "a"), run(60, "b"), run(65, "b"), run(70, "b")]
    forward = CostFit.fit(CADO, runs)
    backward = CostFit.fit(CADO, runs[::-1])

    assert forward is not None
    assert backward is not None
    assert forward.sets_at(62) == backward.sets_at(62) == ("b",)
    assert forward.sets_at(58) == ("a",)


def test_estimates_beyond_the_sizes_run_are_marked_as_extrapolated() -> None:
    """Test that a size outside those a step has runs at is marked, as the fit's shape may not hold there."""
    fit = CostFit.fit(SIQS, siqs_runs([50, 55, 60], noise=0.05))

    assert fit is not None
    assert not fit.estimate(55).extrapolated
    assert fit.estimate(49).extrapolated
    assert fit.estimate(61).extrapolated


def test_the_estimate_is_of_the_mean_cost_rather_than_the_median() -> None:
    """Test that the estimate allows for runs' spread, as the mean of lognormal costs is above their median."""
    sizes = [50, 60, 70] * 400
    fit = CostFit.fit(SIQS, siqs_runs(sizes, noise=0.5))

    assert fit is not None
    assert fit.estimate(60).cost == pytest.approx(siqs_cost(60) * math.exp(0.5**2 / 2), rel=0.05)
