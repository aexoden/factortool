# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the fitted cost of each factoring step."""

from __future__ import annotations

import dataclasses
import math
import random

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factortool.database import StateDatabase

import pytest

from factortool.constants import ECM_CURVES
from factortool.costs import (
    CONTENDED_MIN_TIME,
    COST_FEATURES,
    ECM_BATCH_CURVES,
    ECM_STARTUP,
    ECM_STARTUP_B1,
    CostEstimate,
    CostFit,
    CostRun,
    EcmParts,
    Step,
    Versions,
    ecm_estimate,
    ecm_run_curves,
    fit_costs,
    latest_cado_nfs_version,
    latest_versions,
    load_production_runs,
    load_tuning_runs,
    usable_runs,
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
    cpu_time: float | None = None,
) -> None:
    """Record a single-threaded run of a 60-digit composite, whose CPU time is unknown unless given."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, cpu_time, threads, cpus, tuning, "
            "outcome, ecm_b1, ecm_curves) VALUES (?, ?, ?, 60, 0, ?, ?, 1, ?, ?, ?, ?, ?)",
            (session_id, method, str(10**59 + 1), wall_time, cpu_time, cpus, int(tuning), outcome, b1, curves),
        )


def test_only_finished_tuning_runs_on_this_machine_and_these_tools_are_costed(database: StateDatabase) -> None:
    """Test that the costs come from tuning runs alone, made on the same CPU with the same tools, that finished.

    A run's cost is its wall time times the CPUs its job held, or its threads where those weren't recorded. A run of
    rho, P-1 or ECM that found a factor is marked as having stopped early, as it ran only in part, and ECM's runs at
    ECM_STARTUP_B1 measure YAFU's start-up.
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
    add_run(database, current, "ecm", 0.25, b1=ECM_STARTUP_B1, curves=8)
    add_run(database, current, "rho", 0.125, outcome="split")
    add_run(database, current, "nfs_cado", 5.0)
    add_run(database, earlier_cado, "nfs_cado", 6.0)
    add_run(database, earlier_cado, "tf", 0.5)
    add_run(database, other_yafu, "siqs", 7.0)
    add_run(database, other_yafu, "tf", 0.25)
    add_run(database, other_cpu, "tf", 0.125)
    add_run(database, unknown, "siqs", 9.0)
    add_run(database, unknown, "nfs_cado", 9.0)

    costs = [(run.step, run.cost, run.units, run.stopped) for run in load_tuning_runs(database, versions)]

    assert costs == [
        (SIQS, 2.0, 1, False),
        (SIQS, 3.0, 1, False),
        (SIQS, 1.25, 1, False),
        (Step("ecm", 11000), 8.0, 16, False),
        (Step("ecm", 11000), 2.0, 2, True),
        (ECM_STARTUP, 0.25, 8, False),
        (Step("rho"), 0.125, 1, True),
        (CADO, 6.0, 1, False),
        (Step("tf"), 0.5, 1, False),
        (Step("tf"), 0.25, 1, False),
    ]


def test_runs_that_stopped_early_arent_fitted() -> None:
    """Test that a run that found a factor and stopped early is left out of the fit, as it cost only part of a run."""
    runs = siqs_runs([50, 60, 70] * 2, noise=0.1)
    stopped = dataclasses.replace(runs[0], step=SIQS, cost=runs[0].cost / 10, stopped=True)

    assert usable_runs([*runs, stopped]) == runs
    assert fit_costs([*runs, stopped])[SIQS].dof == fit_costs(runs)[SIQS].dof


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


def ecm_runs(startup: float, curve: float, at_once: int, sizes: list[int], b1: int = 11100) -> list[CostRun]:
    """Make runs of ECM's start-up, and of a batch of a B1's curves, as YAFU runs them some number at once.

    Each costs exactly its true cost.

    Returns:
        list[CostRun]: The runs.
    """
    level_curves = next(curves for curves, level_b1 in ECM_CURVES.values() if level_b1 == b1)
    batch = ecm_run_curves(min(level_curves, ECM_BATCH_CURVES), at_once)

    return [
        *(CostRun(ECM_STARTUP, d, log_n(d), None, startup, at_once) for d in sizes),
        *(CostRun(Step("ecm", b1), d, log_n(d), None, startup + batch * curve, batch) for d in sizes),
    ]


def test_a_b1_of_ecm_is_fitted_by_the_cost_of_a_batch_once_the_start_up_has_runs() -> None:
    """Test that a B1 is fitted by its runs' whole cost, once a run of the start-up shows how YAFU runs curves."""
    sizes = [60, 65, 70] * 2
    runs = ecm_runs(0.02, 0.01, 8, sizes)

    assert fit_costs(runs)[Step("ecm", 11100)].estimate(65).cost == pytest.approx(0.02 + 8 * 0.01)
    assert Step("ecm", 11100) not in fit_costs(runs[len(sizes) :])


def test_runs_of_a_batch_the_schedule_no_longer_gives_are_left_out() -> None:
    """Test that a run of a B1 with other curves than its batch now runs, as under an earlier schedule, isn't fitted."""
    runs = ecm_runs(0.02, 0.01, 8, [60, 65, 70] * 2)
    earlier = CostRun(Step("ecm", 11100), 65, log_n(65), None, 0.5, 16)

    assert fit_costs([*runs, earlier])[Step("ecm", 11100)].dof == fit_costs(runs)[Step("ecm", 11100)].dof


@pytest.mark.parametrize(("at_once", "curves", "expected"), [(8, 10, 0.02 + 16 * 0.01), (1, 10, 0.02 + 10 * 0.01)])
def test_a_level_costs_its_batches_paying_the_start_up_once(at_once: int, curves: int, expected: float) -> None:
    """Test that curves run as batches, rounded up to those YAFU runs at once, less the start-up paid by all but one."""
    fits = fit_costs(ecm_runs(0.02, 0.01, at_once, [60, 65, 70] * 2, b1=23500))
    estimate = ecm_estimate(fits, 23500, curves, 65)

    assert ECM_CURVES[19] == (curves, 23500)
    assert estimate is not None
    assert estimate.cost == pytest.approx(expected)
    assert ecm_estimate(fits, 30200, curves, 65) is None


def test_a_level_of_no_more_curves_than_a_batch_costs_a_run_of_it() -> None:
    """Test that a level of no more curves than a batch, which runs in full, costs what its runs do."""
    curves, b1 = ECM_CURVES[2]
    fits = fit_costs(ecm_runs(0.02, 0.001, 8, [60, 65, 70] * 2, b1=b1))
    estimate = ecm_estimate(fits, b1, curves, 65)

    assert curves <= ECM_BATCH_CURVES
    assert estimate is not None
    assert estimate.cost == pytest.approx(0.02 + 8 * 0.001)


def test_a_levels_interval_comes_from_its_batches_and_the_start_up() -> None:
    """Test that each part's error adds in quadrature, weighted by the times it is paid, the start-up's negatively."""
    batch = CostEstimate(math.log(1.0), 0.1, 20)
    parts = EcmParts(batch, CostEstimate(math.log(0.5), 0.2, 5, extrapolated=True), 3)
    total = parts.total()

    assert total.cost == pytest.approx(3 * 1.0 - 2 * 0.5)
    assert total.half_width == pytest.approx(math.hypot(3 * 1.0 * 0.1, 2 * 0.5 * 0.2) / 2)
    assert total.dof == 5
    assert total.extrapolated
    assert not parts.startup_dominates
    assert EcmParts(batch, CostEstimate(math.log(0.5), 0.4, 5), 3).startup_dominates


def test_a_level_costs_no_less_than_a_batch_where_the_start_up_is_estimated_dearer() -> None:
    """Test that where the start-up's estimate is a batch's or more, its curves are taken to cost nothing more."""
    batch = CostEstimate(math.log(1.0), 0.1, 20)

    assert EcmParts(batch, CostEstimate(math.log(1.5), 0.1, 20), 3).total() == batch
    assert EcmParts(batch, CostEstimate(math.log(0.5), 0.1, 20), 1).total() == batch
    assert math.isinf(EcmParts(CostEstimate(math.inf, 0.1, 5), batch, 3).total().cost)


def test_production_runs_are_costed_unless_contended(database: StateDatabase) -> None:
    """Test that production runs are costed apart from tuning runs, leaving out those that were contended.

    A single-threaded run that spent too little of its wall time on its CPU was contended, CADO-NFS's included. One
    given spare CPUs, or whose CPU time isn't known, can't be checked. A run of ECM is costed as the whole level it
    ran, so one that ran fewer curves is left out.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    session = add_session(database, "CPU", "3.1.9", "abc")
    curves, b1 = ECM_CURVES[20]

    add_run(database, session, "siqs", 9.0)
    add_run(database, session, "siqs", 2.0, tuning=False, cpu_time=1.9)
    add_run(database, session, "siqs", 3.0, tuning=False, cpu_time=1.0)
    add_run(database, session, "siqs", 1.0, tuning=False)
    add_run(database, session, "siqs", 1.5, tuning=False, cpus=2, cpu_time=0.5)
    add_run(database, session, "nfs_cado", 5.0, tuning=False, cpu_time=4.9)
    add_run(database, session, "nfs_cado", 6.0, tuning=False, cpu_time=0.5)
    add_run(database, session, "nfs_cado", 7.0, tuning=False)
    add_run(database, session, "ecm", 4.0, tuning=False, b1=b1, curves=curves, cpu_time=4.0)
    add_run(database, session, "ecm", 1.0, tuning=False, b1=b1, curves=curves - 1, cpu_time=1.0)
    add_run(database, session, "ecm", 0.5, tuning=False, outcome="split", b1=b1, curves=1, cpu_time=0.5)

    costs = [(run.step, run.cost, run.stopped) for run in load_production_runs(database, versions)]

    assert costs == [
        (SIQS, 2.0, False),
        (SIQS, 1.0, False),
        (SIQS, 3.0, False),
        (CADO, 5.0, False),
        (CADO, 7.0, False),
        (Step("ecm", b1), 4.0, False),
        (Step("ecm", b1), 0.5, True),
    ]


def test_production_fits_take_whole_levels_of_ecm() -> None:
    """Test that production runs of ECM are fitted by B1 whatever their curves, leaving out only those that stopped."""
    step = Step("ecm", ECM_CURVES[10][1])
    runs = [CostRun(step, d, log_n(d), None, 0.1 * d, units=ECM_CURVES[10][0]) for d in (40, 50, 60, 70)]
    stopped = dataclasses.replace(runs[0], cost=0.01, stopped=True)

    assert step not in fit_costs([*runs, stopped])
    assert fit_costs([*runs, stopped], tuning=False)[step].dof == fit_costs(runs, tuning=False)[step].dof


def test_runs_too_short_to_tell_are_kept_as_uncontended(database: StateDatabase) -> None:
    """Test that a run shorter than CONTENDED_MIN_TIME, or of trial factoring, can't be found contended."""
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    add_run(database, session, "rho", CONTENDED_MIN_TIME / 2, tuning=False, cpu_time=0.0)
    add_run(database, session, "tf", 2.0, tuning=False, cpu_time=0.0)
    add_run(database, session, "rho", 2 * CONTENDED_MIN_TIME, tuning=False, cpu_time=0.0)

    assert [(run.step, run.cost) for run in load_production_runs(database, versions)] == [
        (Step("rho"), CONTENDED_MIN_TIME / 2),
        (Step("tf"), 2.0),
    ]


def test_production_ecm_counts_only_whole_levels_of_the_current_schedule(database: StateDatabase) -> None:
    """Test that a production run of ECM counts if it ran its level, rounded up as AVX-ECM does, but not more."""
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    curves, b1 = ECM_CURVES[10]
    add_run(database, session, "ecm", 1.0, tuning=False, b1=b1, curves=8)
    add_run(database, session, "ecm", 2.0, tuning=False, b1=b1, curves=9)
    add_run(database, session, "ecm", 3.0, tuning=False, b1=12345, curves=8)

    assert curves == 1
    assert [run.cost for run in load_production_runs(database, versions)] == [1.0]


def test_the_latest_versions_are_those_of_the_last_session_on_the_cpu(database: StateDatabase) -> None:
    """Test that the YAFU taken is the latest a session on this CPU recorded, and none if there is none."""
    _ = add_session(database, "CPU", "1", None)
    _ = add_session(database, "CPU", "2", "abc")
    _ = add_session(database, "CPU", None, None)
    _ = add_session(database, "Other", "3", None)

    assert latest_versions(database, "CPU") == Versions(cpu_model="CPU", yafu="2", cado_nfs="abc")
    assert latest_versions(database, "None") == Versions(cpu_model="None", yafu=None, cado_nfs="abc")


def test_a_single_runs_interval_holds_most_runs() -> None:
    """Test that the interval for a single run holds about the share of runs it should, and is wider than the mean's.

    The share is averaged over fits from several sets of runs, as any one fit's interval varies.
    """
    shares: list[float] = []

    for seed in range(8):
        fit = CostFit.fit(SIQS, siqs_runs([50, 55, 60, 65, 70] * 8, noise=0.2, seed=seed))
        fresh = siqs_runs([60] * 400, noise=0.2, seed=100 + seed)

        assert fit is not None

        estimate = fit.estimate(60)

        assert estimate.run_range is not None

        low, high = estimate.run_range
        shares.append(sum(low <= run.cost <= high for run in fresh) / len(fresh))

        assert low < estimate.low < estimate.high < high

    assert sum(shares) / len(shares) == pytest.approx(0.95, abs=0.02)


def test_a_single_runs_interval_is_about_the_median() -> None:
    """Test that a single run's interval is centred on the median, and as wide as runs vary plus the fit's error."""
    fit = CostFit.fit(SIQS, siqs_runs([50, 55, 60, 65, 70] * 4, noise=0.2))

    assert fit is not None

    estimate = fit.estimate(60)
    leverage = (estimate.half_width / fit.t) ** 2 / fit.residual_variance

    assert estimate.run_interval is not None

    low, high = estimate.run_interval

    assert (low + high) / 2 == pytest.approx(estimate.log_cost - fit.residual_variance / 2)
    assert (high - low) / 2 == pytest.approx(fit.t * math.sqrt(fit.residual_variance * (1 + leverage)))


def test_combined_estimates_cover_both_single_run_intervals() -> None:
    """Test that combining estimates keeps a single run's interval reaching the ends of both."""
    a = CostEstimate(1.0, 0.1, 10, run_interval=(0.5, 1.5))
    b = CostEstimate(2.0, 0.1, 10, run_interval=(1.5, 2.5))

    assert a.combined(b).run_interval == (0.5, 2.5)
    assert a.combined(CostEstimate(2.0, 0.1, 10)).run_interval is None
