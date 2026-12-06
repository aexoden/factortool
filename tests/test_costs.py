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
    NEAR_DIGITS,
    SLOPE_WINDOW,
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
    law_slope,
    load_cost_runs,
    load_tuning_runs,
    sets_at,
    usable_runs,
)
from factortool.scaling import DEFAULT_SERIAL_FRACTION, ThreadScaling

SIQS = Step("siqs")
CADO = Step("nfs_cado")


def log_n(digits: int) -> float:
    """Give the log of a number in the middle of a size.

    Returns:
        float: The log.
    """
    return (digits - 0.5) * math.log(10)


def siqs_cost(digits: int) -> float:
    """Give the true cost of SIQS at a size.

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


def fitted(step: Step, runs: list[CostRun]) -> CostFit:
    """Fit a step's runs, which must have some.

    Returns:
        CostFit: The fit.
    """
    fit = CostFit.fit(step, runs)

    assert fit is not None

    return fit


def estimate_at(fit: CostFit, digits: int, threads: int = 1) -> CostEstimate:
    """Estimate a fit's cost at a size with runs near it.

    Returns:
        CostEstimate: The estimate.
    """
    estimate = fit.estimate(digits, threads=threads)

    assert estimate is not None

    return estimate


def test_a_fit_recovers_the_cost_it_was_made_from() -> None:
    """Test that the estimate and its interval hold the true cost, both within the runs and a little beyond."""
    fit = fitted(SIQS, siqs_runs([50, 55, 60, 65, 70] * 4, noise=0.05))

    for digits in (50, 62, 70, 75):
        estimate = estimate_at(fit, digits)
        assert estimate.low < siqs_cost(digits) < estimate.high
        assert estimate.cost == pytest.approx(siqs_cost(digits), rel=0.1)


def test_more_runs_narrow_the_interval_of_the_mean() -> None:
    """Test that more runs pin the mean cost down, though runs vary as much as ever."""
    few = fitted(SIQS, siqs_runs([50, 60, 70], noise=0.1))
    many = fitted(SIQS, siqs_runs([50, 60, 70] * 30, noise=0.1))

    assert estimate_at(many, 60).relative_width < estimate_at(few, 60).relative_width / 3
    assert estimate_at(many, 60).relative_width < 0.05


def test_one_sizes_runs_give_estimates_there_and_near_it() -> None:
    """Test that runs at a single size are enough for an estimate there, and a wider one at the sizes within reach."""
    fit = fitted(SIQS, siqs_runs([60] * 5, noise=0.1))
    widths = [estimate_at(fit, d).relative_width for d in range(60, 60 + NEAR_DIGITS + 1)]

    assert estimate_at(fit, 60).cost == pytest.approx(siqs_cost(60), rel=0.15)
    assert widths == sorted(widths)
    assert (
        estimate_at(fit, 60 - NEAR_DIGITS).low < siqs_cost(60 - NEAR_DIGITS) < estimate_at(fit, 60 - NEAR_DIGITS).high
    )
    assert not estimate_at(fit, 60).extrapolated
    assert estimate_at(fit, 61).extrapolated
    assert fit.estimate(60 + NEAR_DIGITS + 1) is None
    assert fit.estimate(60 - NEAR_DIGITS - 1) is None


def test_a_step_without_runs_has_no_fit() -> None:
    """Test that a step needs a run to be fitted at all."""
    assert CostFit.fit(SIQS, []) is None
    assert CostFit.fit(SIQS, [CostRun(CADO, 60, log_n(60), None, 1.0)]) is None


def test_a_slope_without_runs_at_two_sizes_follows_the_methods_law() -> None:
    """Test that a fit's slope is drawn toward its asymptotic cost where runs can't show one, and theirs otherwise."""
    one = fitted(SIQS, siqs_runs([60] * 4, noise=0.05))
    many = fitted(SIQS, siqs_runs([50, 55, 60, 65, 70] * 4, noise=0.02))
    true_slope = math.log(siqs_cost(61) / siqs_cost(59)) / 2

    assert one.slope_centre(60) == law_slope("siqs", log_n(60))
    assert many.slope_centre(60) == pytest.approx(true_slope, rel=0.1)
    assert law_slope("siqs", log_n(60)) != pytest.approx(true_slope, rel=0.1)


@pytest.mark.parametrize("seed", range(4))
def test_runs_change_only_the_estimates_near_them(seed: int) -> None:
    """Test that runs added in a range leave every estimate beyond SLOPE_WINDOW times NEAR_DIGITS of it unchanged.

    Between NEAR_DIGITS and that, they change an estimate only through the slope its fit is drawn toward.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    switch = rng.randint(40, 100)

    def varied(runs: list[CostRun]) -> list[CostRun]:
        # Runs on different threads, and in two parameter sets either side of a size, as CADO-NFS switches.
        threads = [rng.choice((1, 2, 4)) for _ in runs]

        return [
            dataclasses.replace(
                run, cost=run.cost * (1 + 0.2 * (t - 1)), threads=t, parameter_set="a" if run.digits < switch else "b"
            )
            for run, t in zip(runs, threads, strict=True)
        ]

    runs = varied(siqs_runs([rng.randint(30, 110) for _ in range(60)], noise=0.1, seed=seed))
    low = rng.randint(50, 80)
    high = low + rng.randint(0, 5)
    added = varied(siqs_runs([rng.randint(low, high) for _ in range(8)], noise=0.3, seed=seed + 100))
    before, after = fitted(SIQS, runs), fitted(SIQS, [*runs, *added])
    reach = SLOPE_WINDOW * NEAR_DIGITS

    for digits in range(25, 116):
        distance = max(low - digits, digits - high)

        if distance > reach:
            assert after.estimate(digits) == before.estimate(digits)
            assert after.estimate(digits, threads=4) == before.estimate(digits, threads=4)
        elif distance > NEAR_DIGITS and (old := before.estimate(digits)) is not None:
            window = after._window(digits, log_n(digits), NEAR_DIGITS)

            assert window is not None
            assert after._estimate_with(window, digits, 1, before.slope_prior(digits)) == old


def test_a_slope_that_runs_close_together_show_falling_doesnt_pin_the_estimate() -> None:
    """Test that noise making runs at two adjacent sizes look cheaper at the larger leaves the truth within reach.

    The slope's prior is never narrower than the share of the asymptotic cost's slope, whatever the runs near suggest.
    """
    noise = {60: (1.15, 1.15, 1.0), 61: (0.85, 0.85, 1.0)}
    runs = [CostRun(SIQS, d, log_n(d), None, siqs_cost(d) * f) for d, factors in noise.items() for f in factors]
    estimate = estimate_at(fitted(SIQS, runs), 65)

    assert estimate.run_range is not None
    assert estimate.run_range[0] < siqs_cost(65) < estimate.run_range[1]


def test_an_estimate_too_large_to_represent_is_infinite() -> None:
    """Test that an estimate whose cost or interval is too large for a float is infinite."""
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
    """Test that the cost steps where the parameter set changes, though one size of each set is near a size."""
    fit = fitted(CADO, cado_runs())

    assert fit.sets_at(61) == ("c60",)
    assert fit.sets_at(66) == ("c65",)
    assert fit.sets_at(70) == ("c65",)
    assert fit.sets_at(80) == ()
    assert sets_at([], 60) == ()
    growth = math.exp(0.8 * (COST_FEATURES["nfs_cado"](log_n(63)) - COST_FEATURES["nfs_cado"](log_n(62))))
    assert 1.3 * growth < estimate_at(fit, 63).cost / estimate_at(fit, 62).cost < 1.6 * growth


def test_a_size_between_two_parameter_sets_could_be_either() -> None:
    """Test that a size between runs of different sets is estimated to cover both, as the switch is unknown."""
    fit = fitted(CADO, [run for run in cado_runs() if run.digits != 63])

    assert fit.sets_at(64) == ("c60", "c65")
    assert estimate_at(fit, 64).relative_width > estimate_at(fit, 61).relative_width


def test_the_set_of_a_size_between_doesnt_depend_on_the_order_runs_came_in() -> None:
    """Test that where one size has runs in two sets, the sets of the sizes around it are always chosen alike."""
    feature = COST_FEATURES["nfs_cado"]

    def run(digits: int, parameter_set: str) -> CostRun:
        return CostRun(CADO, digits, log_n(digits), parameter_set, math.exp(0.8 * feature(log_n(digits))))

    runs = [run(50, "a"), run(55, "a"), run(60, "a"), run(60, "b"), run(65, "b"), run(70, "b")]
    forward, backward = fitted(CADO, runs), fitted(CADO, runs[::-1])

    assert forward.sets_at(62) == backward.sets_at(62) == ("b",)
    assert forward.sets_at(58) == ("a",)
    assert estimate_at(forward, 62) == estimate_at(backward, 62)


def test_every_step_with_usable_runs_is_fitted() -> None:
    """Test that each step is fitted from its own runs, and a B1 of ECM only once the start-up has runs."""
    ecm = Step("ecm", 11000)
    runs = [*siqs_runs([50, 60, 70], noise=0.05), CostRun(ecm, 60, log_n(60), None, 0.01)]

    assert list(fit_costs(runs)) == [SIQS]


def test_a_projection_follows_the_slope_beyond_the_runs() -> None:
    """Test that tuning's projection to a size with no runs near it follows the slope, more loosely the further."""
    fit = fitted(SIQS, siqs_runs([50, 55, 60] * 4, noise=0.05))
    edge = estimate_at(fit, 60 + NEAR_DIGITS)
    near, far = fit.project(70), fit.project(80)

    assert fit.project(55) == estimate_at(fit, 55)
    assert near.extrapolated
    assert near.log_cost == pytest.approx(edge.log_cost + (70 - 60 - NEAR_DIGITS) * fit.slope_centre(60 + NEAR_DIGITS))
    assert edge.relative_width < near.relative_width < far.relative_width
    assert far.low < siqs_cost(80) < far.high


def test_a_serial_share_is_fitted_from_runs_on_different_threads() -> None:
    """Test that runs on one and four threads show how the method scales, and so its cost on either."""
    rng = random.Random(3)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    serial = 0.25
    runs = [
        CostRun(
            SIQS, d, log_n(d), None, siqs_cost(d) * (1 + serial * (t - 1)) * math.exp(rng.gauss(0, 0.03)), threads=t
        )
        for d in range(80, 91)
        for t in (1, 4, 4)
    ]
    fit = fitted(SIQS, runs)
    single, four = estimate_at(fit, 85), estimate_at(fit, 85, threads=4)

    assert single.scaling is not None
    assert single.scaling.measured
    assert single.scaling.serial == pytest.approx(serial, abs=0.05)
    assert single.cost == pytest.approx(siqs_cost(85), rel=0.05)
    assert four.cost == pytest.approx(siqs_cost(85) * ThreadScaling(serial).overhead(4), rel=0.05)


def test_an_estimate_on_the_threads_every_run_had_doesnt_depend_on_the_serial_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that where every run near a size had the same threads, an estimate on those is the runs' alone.

    The share isn't fitted there, so it is the default, and changing that changes only an estimate on other threads.
    """
    runs = [dataclasses.replace(run, threads=4) for run in siqs_runs([80, 82, 84] * 3, noise=0.1)]
    fit = fitted(SIQS, runs)
    four, single = estimate_at(fit, 82, threads=4), estimate_at(fit, 82)

    monkeypatch.setattr("factortool.costs.DEFAULT_SERIAL_FRACTION", 0.5)
    other = fitted(SIQS, runs)

    assert single.scaling == ThreadScaling(DEFAULT_SERIAL_FRACTION)
    assert estimate_at(other, 82, threads=4).log_cost == pytest.approx(four.log_cost, abs=1e-9)
    assert estimate_at(other, 82, threads=4).half_width == pytest.approx(four.half_width, rel=1e-6)
    assert estimate_at(other, 82).cost < single.cost
    assert single.relative_width > four.relative_width


def test_only_runs_of_one_method_scale_with_threads() -> None:
    """Test that a step that always runs on one thread has no serial share."""
    fit = fitted(Step("rho"), [CostRun(Step("rho"), 60, log_n(60), None, 0.1)])

    assert estimate_at(fit, 60).scaling is None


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
    threads: int = 1,
    cpus: int | None = 1,
    tuning: bool = True,
    outcome: str = "no_factor",
    b1: int | None = None,
    curves: int | None = None,
    cpu_time: float | None = None,
) -> None:
    """Record a run of a 60-digit composite, single-threaded and of unknown CPU time unless given."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, cpu_time, threads, cpus, tuning, "
            "outcome, ecm_b1, ecm_curves) VALUES (?, ?, ?, 60, 0, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, method, str(10**59 + 1), wall_time, cpu_time, threads, cpus, int(tuning), outcome, b1, curves),
        )


def test_only_finished_tuning_runs_on_this_machine_and_these_tools_are_tuning_costs(database: StateDatabase) -> None:
    """Test that tuning's costs come from tuning runs alone, made on the same CPU with the same tools, that finished.

    A run's cost is its wall time times its threads, whatever CPUs its job held. A run of rho, P-1 or ECM that found a
    factor is marked as having stopped early, as it ran only in part, and ECM's runs at ECM_STARTUP_B1 measure YAFU's
    start-up.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    current = add_session(database, "CPU", "3.1.9", None)
    earlier_cado = add_session(database, "CPU", "3.1.9", "abc")
    other_yafu = add_session(database, "CPU", "2.0", "abc")
    other_cpu = add_session(database, "Other", "3.1.9", "abc")
    unknown = add_session(database, "CPU", None, None)

    add_run(database, current, "siqs", 2.0)
    add_run(database, current, "siqs", 1.5, cpus=2)
    add_run(database, current, "siqs", 1.25, threads=2, cpus=None)
    add_run(database, current, "siqs", 3.0, tuning=False)
    add_run(database, current, "siqs", 4.0, outcome="tool_failure")
    add_run(database, current, "siqs", None)
    add_run(database, current, "ecm", 8.0, b1=11000, curves=16)
    add_run(database, current, "ecm", 2.0, outcome="split", b1=11000, curves=2)
    add_run(database, current, "ecm", 0.25, b1=ECM_STARTUP_B1, curves=8)
    add_run(database, current, "ecm", 0.5, curves=8)
    add_run(database, current, "rho", 0.125, outcome="split")
    add_run(database, current, "nfs_cado", 5.0)
    add_run(database, earlier_cado, "nfs_cado", 6.0)
    add_run(database, earlier_cado, "tf", 0.5)
    add_run(database, other_yafu, "siqs", 7.0)
    add_run(database, other_yafu, "tf", 0.25)
    add_run(database, other_cpu, "tf", 0.125)
    add_run(database, unknown, "siqs", 9.0)
    add_run(database, unknown, "nfs_cado", 9.0)

    costs = [(run.step, run.cost, run.units, run.stopped, run.threads) for run in load_tuning_runs(database, versions)]

    assert costs == [
        (SIQS, 2.0, 1, False, 1),
        (SIQS, 1.5, 1, False, 1),
        (SIQS, 2.5, 1, False, 2),
        (Step("ecm", 11000), 8.0, 16, False, 1),
        (Step("ecm", 11000), 2.0, 2, True, 1),
        (ECM_STARTUP, 0.25, 8, False, 1),
        (Step("rho"), 0.125, 1, True, 1),
        (CADO, 6.0, 1, False, 1),
        (Step("tf"), 0.5, 1, False, 1),
        (Step("tf"), 0.25, 1, False, 1),
    ]


def test_runs_that_stopped_early_arent_fitted() -> None:
    """Test that a run that found a factor and stopped early is left out of the fit, as it cost only part of a run."""
    runs = siqs_runs([50, 60, 70] * 2, noise=0.1)
    stopped = dataclasses.replace(runs[0], step=SIQS, cost=runs[0].cost / 10, stopped=True)

    assert usable_runs([*runs, stopped]) == runs
    assert fit_costs([*runs, stopped])[SIQS].runs == fit_costs(runs)[SIQS].runs


def test_the_latest_cado_nfs_version_is_the_last_one_recorded(database: StateDatabase) -> None:
    """Test that the CADO-NFS version in use is taken as the last one a session recorded."""
    assert latest_cado_nfs_version(database) is None

    _ = add_session(database, None, None, "old")
    _ = add_session(database, None, None, "new")
    _ = add_session(database, None, None, None)

    assert latest_cado_nfs_version(database) == "new"


def test_the_estimate_is_of_the_mean_cost_rather_than_the_median() -> None:
    """Test that the estimate allows for runs' spread, as the mean of lognormal costs is above their median."""
    fit = fitted(SIQS, siqs_runs([50, 60, 70] * 400, noise=0.5))

    assert estimate_at(fit, 60).cost == pytest.approx(siqs_cost(60) * math.exp(0.5**2 / 2), rel=0.05)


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
    estimate = fit_costs(runs)[Step("ecm", 11100)].estimate(65)

    assert estimate is not None
    assert estimate.cost == pytest.approx(0.02 + 8 * 0.01, rel=0.01)
    assert Step("ecm", 11100) not in fit_costs(runs[len(sizes) :])


def test_runs_of_a_batch_the_schedule_no_longer_gives_are_left_out() -> None:
    """Test that a run of a B1 with other curves than its batch now runs, as under an earlier schedule, isn't fitted."""
    runs = ecm_runs(0.02, 0.01, 8, [60, 65, 70] * 2)
    earlier = CostRun(Step("ecm", 11100), 65, log_n(65), None, 0.5, 16)

    assert fit_costs([*runs, earlier])[Step("ecm", 11100)].runs == fit_costs(runs)[Step("ecm", 11100)].runs


@pytest.mark.parametrize(("at_once", "curves", "expected"), [(8, 10, 0.02 + 16 * 0.01), (1, 10, 0.02 + 10 * 0.01)])
def test_a_level_costs_its_batches_paying_the_start_up_once(at_once: int, curves: int, expected: float) -> None:
    """Test that curves run as batches, rounded up to those YAFU runs at once, less the start-up paid by all but one."""
    fits = fit_costs(ecm_runs(0.02, 0.01, at_once, [60, 65, 70] * 2, b1=23500))
    estimate = ecm_estimate(fits, 23500, curves, 65)

    assert ECM_CURVES[19] == (curves, 23500)
    assert estimate is not None
    assert estimate.cost == pytest.approx(expected, rel=0.01)
    assert ecm_estimate(fits, 30200, curves, 65) is None
    assert ecm_estimate(fits, 23500, curves, 90) is None
    assert ecm_estimate(fits, 23500, curves, 90, extrapolate=True) is not None


def test_a_level_of_no_more_curves_than_a_batch_costs_a_run_of_it() -> None:
    """Test that a level of no more curves than a batch, which runs in full, costs what its runs do."""
    curves, b1 = ECM_CURVES[2]
    fits = fit_costs(ecm_runs(0.02, 0.001, 8, [60, 65, 70] * 2, b1=b1))
    estimate = ecm_estimate(fits, b1, curves, 65)

    assert curves <= ECM_BATCH_CURVES
    assert estimate is not None
    assert estimate.cost == pytest.approx(0.02 + 8 * 0.001, rel=0.01)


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


def test_tuning_and_production_runs_are_costed_alike_unless_contended(database: StateDatabase) -> None:
    """Test that tuning and production runs are costed together, leaving out those that were contended.

    A run that spent too little of its wall time on the CPUs its threads could use was contended, a tuning run's,
    CADO-NFS's and one on several threads included. One whose CPU time isn't known can't be checked. A production run
    of ECM is costed as the whole level it ran, so one that ran fewer curves is left out.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    session = add_session(database, "CPU", "3.1.9", "abc")
    curves, b1 = ECM_CURVES[20]

    add_run(database, session, "siqs", 9.0)
    add_run(database, session, "siqs", 8.0, cpu_time=1.0)
    add_run(database, session, "siqs", 2.0, tuning=False, cpu_time=1.9)
    add_run(database, session, "siqs", 3.0, tuning=False, cpu_time=1.0)
    add_run(database, session, "siqs", 1.0, tuning=False)
    add_run(database, session, "siqs", 1.5, tuning=False, threads=2, cpu_time=2.5)
    add_run(database, session, "siqs", 1.25, tuning=False, threads=2, cpu_time=0.5)
    add_run(database, session, "nfs_cado", 5.0, tuning=False, cpu_time=4.9)
    add_run(database, session, "nfs_cado", 6.0, tuning=False, cpu_time=0.5)
    add_run(database, session, "nfs_cado", 7.0, tuning=False)
    add_run(database, session, "ecm", 4.0, tuning=False, b1=b1, curves=curves, cpu_time=4.0)
    add_run(database, session, "ecm", 1.0, tuning=False, b1=b1, curves=curves - 1, cpu_time=1.0)
    add_run(database, session, "ecm", 0.5, tuning=False, outcome="split", b1=b1, curves=1, cpu_time=0.5)

    costs = [(run.step, run.cost, run.stopped, run.level) for run in load_cost_runs(database, versions)]

    assert costs == [
        (SIQS, 9.0, False, False),
        (SIQS, 2.0, False, False),
        (SIQS, 1.0, False, False),
        (SIQS, 3.0, False, False),
        (CADO, 5.0, False, False),
        (CADO, 7.0, False, False),
        (Step("ecm", b1), 4.0, False, True),
        (Step("ecm", b1), 0.5, True, True),
    ]


def test_production_runs_of_whole_levels_of_ecm_are_fitted_apart() -> None:
    """Test that production runs of ECM are fitted by B1 whatever their curves, leaving out only those that stopped."""
    step = Step("ecm", ECM_CURVES[10][1])
    runs = [CostRun(step, d, log_n(d), None, 0.1 * d, units=ECM_CURVES[10][0], level=True) for d in (40, 50, 60, 70)]
    stopped = dataclasses.replace(runs[0], cost=0.01, stopped=True)

    assert fit_costs([*runs, stopped])[step].runs == fit_costs(runs)[step].runs
    assert step not in fit_costs([dataclasses.replace(run, level=False) for run in runs])


def test_a_run_on_several_threads_is_contended_only_beyond_its_serial_phases(database: StateDatabase) -> None:
    """Test that a run on eight threads idling in serial phases is kept, and one starved of CPU time is left out."""
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    honest = 8 / (1 + 0.1 * 7)
    add_run(database, session, "siqs", 10.0, threads=8, cpu_time=10.0 * honest, tuning=False)
    add_run(database, session, "siqs", 20.0, threads=8, cpu_time=20.0 * 0.8, tuning=False)

    assert [run.cost for run in load_cost_runs(database, versions)] == [80.0]


def test_runs_too_short_to_tell_are_kept_as_uncontended(database: StateDatabase) -> None:
    """Test that a run shorter than CONTENDED_MIN_TIME, or of trial factoring, can't be found contended."""
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    add_run(database, session, "rho", CONTENDED_MIN_TIME / 2, tuning=False, cpu_time=0.0)
    add_run(database, session, "tf", 2.0, tuning=False, cpu_time=0.0)
    add_run(database, session, "rho", 2 * CONTENDED_MIN_TIME, tuning=False, cpu_time=0.0)

    assert [(run.step, run.cost) for run in load_cost_runs(database, versions)] == [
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
    assert [run.cost for run in load_cost_runs(database, versions)] == [1.0]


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
        fit = fitted(SIQS, siqs_runs([50, 55, 60, 65, 70] * 8, noise=0.2, seed=seed))
        fresh = siqs_runs([60] * 400, noise=0.2, seed=100 + seed)
        estimate = estimate_at(fit, 60)

        assert estimate.run_range is not None

        low, high = estimate.run_range
        shares.append(sum(low <= run.cost <= high for run in fresh) / len(fresh))

        assert low < estimate.low < estimate.high < high

    assert sum(shares) / len(shares) == pytest.approx(0.95, abs=0.03)


def test_a_single_runs_interval_is_about_the_median() -> None:
    """Test that a single run's interval is centred on the median, below the mean, and wider than the mean's."""
    estimate = estimate_at(fitted(SIQS, siqs_runs([50, 55, 60, 65, 70] * 4, noise=0.2)), 60)

    assert estimate.run_interval is not None

    low, high = estimate.run_interval

    assert (low + high) / 2 < estimate.log_cost
    assert (high - low) / 2 > estimate.half_width


def test_combined_estimates_cover_both_single_run_intervals() -> None:
    """Test that combining estimates keeps a single run's interval reaching the ends of both."""
    a = CostEstimate(1.0, 0.1, 10, run_interval=(0.5, 1.5))
    b = CostEstimate(2.0, 0.1, 10, run_interval=(1.5, 2.5))

    assert a.combined(b).run_interval == (0.5, 2.5)
    assert a.combined(CostEstimate(2.0, 0.1, 10)).run_interval is None
