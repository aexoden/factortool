# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the fitted cost of each factoring step."""

from __future__ import annotations

import dataclasses
import math
import random

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from factortool.costs import FloatArray, StepFit
    from factortool.database import StateDatabase

import numpy as np
import pytest

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import (
    CONTENDED_MIN_TIME,
    COST_FEATURES,
    ECM_B1_WINDOW,
    ECM_NOISE_SECONDS,
    ECM_NOISE_SHARE,
    LEGACY_ECM_STARTUP_B1,
    NEAR_DIGITS,
    SLOPE_WINDOW,
    CostEstimate,
    CostFit,
    CostRun,
    EcmEstimate,
    EcmFit,
    EcmLevelFit,
    Engines,
    Step,
    Versions,
    ecm_at_once,
    ecm_level_fit,
    ecm_run_curves,
    fit_costs,
    latest_cado_nfs_version,
    latest_versions,
    law_slope,
    load_cost_runs,
    sets_at,
    usable_runs,
)
from factortool.scaling import (
    CPU_SERIAL_SD,
    DEFAULT_SERIAL_FRACTION,
    DEFAULT_SERVER_SHARE,
    ThreadScaling,
    cpu_serial_share,
)

SIQS = Step("siqs")
CADO = Step("nfs_cado")
AVX: Engines = ("avx-ecm", "avx-ecm")
GMP: Engines = ("gmp-ecm", "gmp-ecm")


def relative_width(estimate: CostEstimate) -> float:
    """Give how far above an estimate its interval reaches, as a share of it: 0.05 is within 5%.

    Returns:
        float: The share.
    """
    return math.expm1(estimate.half_width)


def ecm_estimate(
    fits: Mapping[Step, StepFit], b1: int, curves: int, digits: int, *, extrapolate: bool = False
) -> EcmEstimate | None:
    """Estimate a run of curves of ECM from the one fit of ECM, projected beyond its runs if asked.

    Returns:
        EcmEstimate | None: The estimate, or None if no runs of ECM are within reach of the B1 and size.
    """
    if (fit := ecm_level_fit(fits, b1)) is None:
        return None

    return fit.ecm.project(b1, curves, digits) if extrapolate else fit.ecm.estimate(b1, curves, digits)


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

    assert relative_width(estimate_at(many, 60)) < relative_width(estimate_at(few, 60)) / 3
    assert relative_width(estimate_at(many, 60)) < 0.05


def test_one_sizes_runs_give_estimates_there_and_near_it() -> None:
    """Test that runs at a single size are enough for an estimate there, and a wider one at the sizes within reach."""
    fit = fitted(SIQS, siqs_runs([60] * 5, noise=0.1))
    widths = [relative_width(estimate_at(fit, d)) for d in range(60, 60 + NEAR_DIGITS + 1)]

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

    assert one.slope_prior(60)[0] == law_slope("siqs", log_n(60))
    assert many.slope_prior(60)[0] == pytest.approx(true_slope, rel=0.1)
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

    assert estimate.cost == estimate.high == math.inf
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
    assert relative_width(estimate_at(fit, 64)) > relative_width(estimate_at(fit, 61))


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


def test_a_projection_follows_the_slope_beyond_the_runs() -> None:
    """Test that tuning's projection to a size with no runs near it follows the slope, more loosely the further."""
    fit = fitted(SIQS, siqs_runs([50, 55, 60] * 4, noise=0.05))
    edge = estimate_at(fit, 60 + NEAR_DIGITS)
    near, far = fit.project(70), fit.project(80)

    assert fit.project(55) == estimate_at(fit, 55)
    assert near.extrapolated
    assert near.log_cost == pytest.approx(
        edge.log_cost + (70 - 60 - NEAR_DIGITS) * fit.slope_prior(60 + NEAR_DIGITS)[0]
    )
    assert relative_width(edge) < relative_width(near) < relative_width(far)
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
    assert relative_width(single) > relative_width(four)


def test_a_serial_share_is_fitted_from_the_cpu_time_of_runs_on_the_same_threads() -> None:
    """Test that runs all on four threads whose CPU time shows the share fit it, and so the cost on other threads.

    Their wall times can't tell the share from the cost, so without their CPU time it stays at the default.
    """
    rng = random.Random(5)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    serial = 0.01
    runs = [
        CostRun(
            SIQS,
            d,
            log_n(d),
            None,
            siqs_cost(d) * (1 + serial * 3) * math.exp(rng.gauss(0, 0.05)),
            threads=4,
            cpu_use=1 / (1 + min(max(rng.gauss(serial, 0.005), 0.0), 1.0) * 3),
        )
        for d in range(80, 91)
        for _ in range(2)
    ]
    fit = fitted(SIQS, runs)
    blind = fitted(SIQS, [dataclasses.replace(run, cpu_use=None) for run in runs])
    sixteen = estimate_at(fit, 85, threads=16)

    assert sixteen.scaling is not None
    assert sixteen.scaling.measured
    assert sixteen.scaling.serial == pytest.approx(serial, abs=0.01)
    assert sixteen.cost == pytest.approx(siqs_cost(85) * ThreadScaling(serial).overhead(16), rel=0.1)
    assert estimate_at(blind, 85, threads=16).scaling == ThreadScaling(DEFAULT_SERIAL_FRACTION)
    assert estimate_at(blind, 85, threads=16).cost > 1.5 * sixteen.cost
    assert relative_width(sixteen) < relative_width(estimate_at(blind, 85, threads=16)) / 2


def test_the_cpu_time_of_a_method_that_doesnt_scale_is_ignored() -> None:
    """Test that the CPU use of a step that always runs on one thread plays no part in its fit, whatever it shows."""
    rho = Step("rho")
    runs = [CostRun(rho, 60, log_n(60), None, 0.1 * (1 + i / 10)) for i in range(4)]
    fit = fitted(rho, runs)
    observed = fitted(rho, [dataclasses.replace(run, threads=2, cpu_use=0.5) for run in runs])

    assert estimate_at(observed, 60) == estimate_at(fit, 60)


def test_cado_nfs_s_server_is_taken_off_the_cpu_time_of_its_runs_on_several_threads() -> None:
    """Test that the CPU time CADO-NFS's runs on one thread use beyond their wall time is taken off those on four.

    Its server's work beside its clients would otherwise make the share seem smaller than it is. With no runs on one
    thread, DEFAULT_SERVER_SHARE is taken off.
    """
    cado, serial, server = Step("nfs_cado"), 0.05, 0.1
    four = 1 / (1 + serial * 3) + server / 4
    runs = [
        CostRun(cado, d, log_n(d), None, 100.0 * (1 + serial * (t - 1)), threads=t, cpu_use=four if t > 1 else 1.1)
        for d in range(95, 106)
        for t in (1, 4)
        for _ in range(10)
    ]
    fit = fitted(cado, runs)
    alone = fitted(cado, [run for run in runs if run.threads > 1])
    scaling, assumed = estimate_at(fit, 100, threads=4).scaling, estimate_at(alone, 100, threads=4).scaling

    assert scaling is not None
    assert assumed is not None
    assert scaling.serial == pytest.approx(serial, abs=0.005)
    assert assumed.serial == pytest.approx(cpu_serial_share(four, 4, DEFAULT_SERVER_SHARE), abs=0.005)
    assert assumed.serial < scaling.serial


def test_scattered_shares_count_for_less() -> None:
    """Test that the spread of the shares runs' CPU time implies is fitted, so that scattered ones narrow less."""
    rng = random.Random(7)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)

    def runs(spread: float) -> list[CostRun]:
        return [
            CostRun(
                SIQS,
                d,
                log_n(d),
                None,
                siqs_cost(d) * 1.03 * math.exp(rng.gauss(0, 0.05)),
                threads=4,
                cpu_use=1 / (1 + min(max(rng.gauss(0.2, spread), 0.0), 1.0) * 3),
            )
            for d in range(80, 91)
            for _ in range(10)
        ]

    tight, scattered = estimate_at(fitted(SIQS, runs(0.005)), 85, 16), estimate_at(fitted(SIQS, runs(0.15)), 85, 16)

    assert tight.scaling is not None
    assert scattered.scaling is not None
    assert tight.scaling.observation_sd < CPU_SERIAL_SD < scattered.scaling.observation_sd
    assert relative_width(scattered) > 2 * relative_width(tight)


@pytest.mark.parametrize("step", [SIQS, CADO, Step("rho")])
def test_a_fit_of_grouped_runs_is_that_of_the_runs(step: Step) -> None:
    """Test that a step's cost fitted from grouped runs is that fitted from each run, intervals, shares and count too.

    The runs repeat sizes, on different threads and in two parameter sets, with CPU times that show the serial share,
    and one size has many runs of one number. The threads the runs near a size had are those of the runs.
    """
    rng = random.Random(11)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    runs: list[CostRun] = []

    for d in range(70, 91, 2):
        for _ in range(rng.randint(1, 6)):
            t = rng.choice((1, 4, 8))
            runs.append(
                CostRun(
                    step,
                    d,
                    log_n(d) + rng.uniform(-1, 1),
                    "a" if d < 80 else "b",
                    siqs_cost(d) * (1 + 0.1 * (t - 1)) * math.exp(rng.gauss(0, 0.1)),
                    threads=t,
                    cpu_use=None if rng.random() < 0.2 else 1 / (1 + rng.uniform(0.05, 0.15) * (t - 1)) + 0.02,
                )
            )

    # Many runs at one size, all of one number, as production repeats a size.
    runs.extend(
        CostRun(
            step,
            84,
            log_n(84),
            "b",
            siqs_cost(84) * 1.3 * math.exp(rng.gauss(0, 0.1)),
            threads=4,
            cpu_use=1 / (1 + rng.uniform(0.05, 0.15) * 3) + 0.02,
        )
        for _ in range(200)
    )
    grouped, each = fitted(step, runs), CostFit.fit(step, runs, grouped=False)

    assert each is not None

    if step != CADO:
        assert len(grouped._digits) < len(each._digits)

    for digits in range(66, 96, 3):
        for threads in (1, 4, 16):
            mine, single = estimate_at(grouped, digits, threads), estimate_at(each, digits, threads)

            assert mine.log_cost == pytest.approx(single.log_cost, abs=1e-9)
            assert mine.half_width == pytest.approx(single.half_width, rel=1e-6)
            assert mine.dof == pytest.approx(single.dof, rel=1e-9)
            assert mine.run_interval == pytest.approx(single.run_interval, abs=1e-9)
            assert mine.noise == pytest.approx(single.noise, rel=1e-9)
            assert mine.runs == single.runs

            if single.scaling is not None:
                assert mine.scaling is not None
                assert mine.scaling.serial == pytest.approx(single.scaling.serial, abs=1e-6)
                assert mine.scaling.observation_sd == pytest.approx(single.scaling.observation_sd, rel=1e-6)

            assert grouped.slope_prior(digits) == pytest.approx(each.slope_prior(digits), abs=1e-9)
        assert grouped.threads_near(digits) == {run.threads for run in runs if abs(run.digits - digits) <= NEAR_DIGITS}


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
    tuning: bool = True,
    outcome: str = "no_factor",
    b1: int | None = None,
    curves: int | None = None,
    cpu_time: float | None = None,
    engines: Engines = (None, None),
    rescue: bool = False,
) -> None:
    """Record a run of a 60-digit composite, single-threaded and of unknown CPU time unless given."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, cpu_time, threads, tuning, "
            "outcome, ecm_b1, ecm_curves, ecm_stage1_engine, ecm_stage2_engine, rescue) "
            "VALUES (?, ?, ?, 60, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                method,
                str(10**59 + 1),
                wall_time,
                cpu_time,
                threads,
                int(tuning),
                outcome,
                b1,
                curves,
                *engines,
                int(rescue),
            ),
        )


def test_only_finished_runs_on_this_machine_and_these_tools_are_costs(database: StateDatabase) -> None:
    """Test that the costs come from tuning and production runs alike that finished, on this CPU with these tools.

    A run's cost is its wall time times its threads, whatever CPUs its job held. A run of rho, P-1 or ECM that found a
    factor is marked as having stopped early, as it ran only in part, and ECM's runs at LEGACY_ECM_STARTUP_B1, earlier
    versions' runs of YAFU's start-up, are left out, as are its runs of no curves that found nothing, and runs of a
    method that has no cost. A B1 recorded on another method's run plays no part in its step. Standard mode's runs of
    YAFU's factor() on a composite another tool ran away on are left out, unlike yafu mode's.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    current = add_session(database, "CPU", "3.1.9", None)
    earlier_cado = add_session(database, "CPU", "3.1.9", "abc")
    other_yafu = add_session(database, "CPU", "2.0", "abc")
    other_cpu = add_session(database, "Other", "3.1.9", "abc")
    unknown = add_session(database, "CPU", None, None)

    add_run(database, current, "siqs", 2.0)
    add_run(database, current, "siqs", 1.5)
    add_run(database, current, "siqs", 1.25, threads=2)
    add_run(database, current, "siqs", 3.0, tuning=False)
    add_run(database, current, "siqs", 4.0, outcome="tool_failure")
    add_run(database, current, "siqs", None)
    add_run(database, current, "ecm", 8.0, b1=11000, curves=16)
    add_run(database, current, "ecm", 2.0, outcome="split", b1=11000, curves=2)
    add_run(database, current, "ecm", 0.25, b1=LEGACY_ECM_STARTUP_B1, curves=8)
    add_run(database, current, "ecm", 0.5, curves=8)
    add_run(database, current, "ecm", 0.5, b1=11000, curves=0)
    add_run(database, current, "ecm", 1.0, outcome="split", b1=11000)
    add_run(database, current, "rho", 0.125, outcome="split", b1=11000)
    add_run(database, current, "prp", 0.5)
    add_run(database, current, "nfs_cado", 5.0)
    add_run(database, current, "yafu", 0.75, tuning=False)
    add_run(database, current, "yafu", 0.875, tuning=False, rescue=True)
    add_run(database, earlier_cado, "nfs_cado", 6.0)
    add_run(database, earlier_cado, "tf", 0.5)
    add_run(database, other_yafu, "siqs", 7.0)
    add_run(database, other_yafu, "tf", 0.25)
    add_run(database, other_cpu, "tf", 0.125)
    add_run(database, unknown, "siqs", 9.0)
    add_run(database, unknown, "nfs_cado", 9.0)

    costs = [
        (run.step, run.cost, run.units, run.stopped, run.threads, run.tuning)
        for run in load_cost_runs(database, versions)
    ]

    assert costs == [
        (SIQS, 2.0, 1, False, 1, True),
        (SIQS, 1.5, 1, False, 1, True),
        (SIQS, 2.5, 1, False, 2, True),
        (SIQS, 3.0, 1, False, 1, False),
        (Step("ecm", 11000), 8.0, 16, False, 1, True),
        (Step("ecm", 11000), 2.0, 2, True, 1, True),
        (Step("ecm", 11000), 1.0, 0, True, 1, True),
        (Step("rho"), 0.125, 1, True, 1, True),
        (Step("yafu"), 0.75, 1, False, 1, False),
        (CADO, 6.0, 1, False, 1, True),
        (Step("tf"), 0.5, 1, False, 1, True),
        (Step("tf"), 0.25, 1, False, 1, True),
    ]


def test_runs_that_stopped_early_arent_fitted() -> None:
    """Test that a run that found a factor and stopped early is left out of the fit, as it cost only part of a run."""
    runs = siqs_runs([50, 60, 70] * 2, noise=0.1)
    stopped = dataclasses.replace(runs[0], step=SIQS, cost=runs[0].cost / 10, stopped=True)

    assert usable_runs([*runs, stopped]) == runs
    with_stopped, without = fit_costs([*runs, stopped])[SIQS], fit_costs(runs)[SIQS]

    assert isinstance(with_stopped, CostFit)
    assert isinstance(without, CostFit)
    assert with_stopped.runs == without.runs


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


def test_tuning_and_production_runs_are_costed_alike_unless_contended(database: StateDatabase) -> None:
    """Test that tuning and production runs are costed together, leaving out those that were contended.

    A run that spent too little of its wall time on the CPUs its threads could use was contended, a tuning run's,
    CADO-NFS's and one on several threads included. One whose CPU time isn't known can't be checked. A production run
    of ECM is costed as the curves it ran, whatever its level asks for, with the engines that ran them.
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
    add_run(database, session, "ecm", 4.0, tuning=False, b1=b1, curves=curves, cpu_time=4.0, engines=AVX)
    add_run(database, session, "ecm", 1.0, tuning=False, b1=b1, curves=curves - 1, cpu_time=1.0, engines=GMP)
    add_run(database, session, "ecm", 0.5, tuning=False, outcome="split", b1=b1, curves=1, cpu_time=0.5)
    add_run(database, session, "ecm", 2.0, tuning=False, b1=b1, curves=curves, cpu_time=0.5)

    costs = [(run.step, run.cost, run.units, run.stopped, run.engines) for run in load_cost_runs(database, versions)]

    assert costs == [
        (SIQS, 9.0, 1, False, (None, None)),
        (SIQS, 2.0, 1, False, (None, None)),
        (SIQS, 1.0, 1, False, (None, None)),
        (SIQS, 3.0, 1, False, (None, None)),
        (CADO, 5.0, 1, False, (None, None)),
        (CADO, 7.0, 1, False, (None, None)),
        (Step("ecm", b1), 4.0, curves, False, AVX),
        (Step("ecm", b1), 1.0, curves - 1, False, GMP),
        (Step("ecm", b1), 0.5, 1, True, (None, None)),
    ]


def test_a_run_on_several_threads_is_contended_only_beyond_its_serial_phases(database: StateDatabase) -> None:
    """Test that a run on eight threads idling in serial phases is kept, and one starved of CPU time is left out."""
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    honest = 8 / (1 + 0.1 * 7)
    add_run(database, session, "siqs", 10.0, threads=8, cpu_time=10.0 * honest, tuning=False)
    add_run(database, session, "siqs", 20.0, threads=8, cpu_time=20.0 * 0.8, tuning=False)

    assert [run.cost for run in load_cost_runs(database, versions)] == [80.0]


def test_a_runs_cpu_use_is_kept_where_it_shows_how_the_method_scales(database: StateDatabase) -> None:
    """Test that a run of a final method long enough to tell keeps its CPU time over its wall time times its threads.

    A run whose CPU time isn't known keeps none, nor one too short to tell its serial phases from its start-up, nor a
    run of a step that always runs on one thread.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs="abc")
    session = add_session(database, "CPU", "3.1.9", "abc")
    add_run(database, session, "siqs", 10.0, threads=4, cpu_time=38.0)
    add_run(database, session, "nfs_yafu", 10.0, threads=2, cpu_time=18.0)
    add_run(database, session, "yafu", 10.0, threads=4, cpu_time=40.0)
    add_run(database, session, "nfs_cado", 10.0, threads=1, cpu_time=10.4)
    add_run(database, session, "siqs", 10.0, threads=4)
    add_run(database, session, "siqs", CONTENDED_MIN_TIME / 2, threads=4, cpu_time=CONTENDED_MIN_TIME)
    add_run(database, session, "rho", 10.0, cpu_time=9.0)

    uses = [run.cpu_use for run in load_cost_runs(database, versions)]

    assert uses == [pytest.approx(0.95), pytest.approx(0.9), 1.0, pytest.approx(1.04), None, None, None]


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


def test_a_short_run_of_ecm_is_kept_however_little_of_its_time_it_spent_on_a_cpu(database: StateDatabase) -> None:
    """Test that a run of ECM of a few hundredths of a second is kept, whatever its CPU time, and a long one checked.

    A short run's time off the CPU is mostly its start-up and the tuner's own work, no sign of contention.
    """
    versions = Versions(cpu_model="CPU", yafu="3.1.9", cado_nfs=None)
    session = add_session(database, "CPU", "3.1.9", None)
    _, b1 = ECM_CURVES[ECM_MIN_LEVEL]
    add_run(database, session, "ecm", 0.03, b1=b1, curves=8, cpu_time=0.029, engines=AVX)
    add_run(database, session, "ecm", 0.09, b1=b1, curves=8, cpu_time=0.03, engines=AVX)
    add_run(database, session, "ecm", 0.025, b1=b1, curves=8, cpu_time=0.01, engines=AVX)
    add_run(database, session, "ecm", 2.0, b1=b1, curves=8, cpu_time=1.0, engines=AVX)

    assert CONTENDED_MIN_TIME > 0.09
    assert [(run.step, run.cost) for run in load_cost_runs(database, versions)] == [
        (Step("ecm", b1), 0.03),
        (Step("ecm", b1), 0.09),
        (Step("ecm", b1), 0.025),
    ]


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


#
# ECM
#

# The true cost of the synthetic runs of ECM: YAFU's start-up, and a curve's at B1 = 10^5 and 60 digits, growing as the
# power of B1 and the slope in digits given.
ECM_TRUE_STARTUP = 0.03
ECM_TRUE_CURVE = 0.01
ECM_TRUE_EXPONENT = 1.08
ECM_TRUE_SLOPE = 0.03


def ecm_curve_cost(b1: int, digits: int, scale: float = 1.0) -> float:
    """Give a curve's true cost at a B1 and size, the curves of pairs of engines other than AVX-ECM's scaled.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    return scale * ECM_TRUE_CURVE * math.exp(ECM_TRUE_EXPONENT * math.log(b1 / 1e5) + ECM_TRUE_SLOPE * (digits - 60))


def ecm_true_cost(b1: int, curves: int, digits: int, scale: float = 1.0) -> float:
    """Give a run's true median cost: the start-up, and the curves.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    return ECM_TRUE_STARTUP + curves * ecm_curve_cost(b1, digits, scale)


def ecm_true_mean(b1: int, curves: int, digits: int) -> float:
    """Give a run's true mean cost, above its median by half its variance in the log, as its costs are lognormal.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    cost = ecm_true_cost(b1, curves, digits)

    return cost * math.exp((ECM_NOISE_SHARE**2 + (ECM_NOISE_SECONDS / cost) ** 2) / 2)


def noisy(cost: float, rng: random.Random) -> float:
    """Scatter a cost as runs of ECM of its length scatter: more, the shorter they are.

    Returns:
        float: The cost.
    """
    return cost * math.exp(rng.gauss(0, math.hypot(ECM_NOISE_SHARE, ECM_NOISE_SECONDS / cost)))


def ecm_law_runs(
    levels: range,
    sizes: range,
    curves: Callable[[int], list[int]],
    *,
    engines: Engines = AVX,
    scale: float = 1.0,
    seed: int = 0,
) -> list[CostRun]:
    """Make runs of the given levels' B1s at the given sizes, of some curves each, around the true cost.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)

    return [
        CostRun(
            Step("ecm", b1),
            d,
            log_n(d),
            None,
            noisy(ecm_true_cost(b1, count, d, scale), rng),
            count,
            engines=engines,
        )
        for level in levels
        for d in sizes
        for b1 in (ECM_CURVES[level][1],)
        for count in curves(level)
    ]


def level_curves(level: int) -> list[int]:
    """Give the curves tuning and production run of a level: a batch of up to eight, and the level in full.

    Returns:
        list[int]: The curves of each run.
    """
    curves = ecm_run_curves(ECM_CURVES[level][0], AVX_ECM_CURVES_PER_THREAD)

    return sorted({min(curves, AVX_ECM_CURVES_PER_THREAD), curves})


def ecm_fit(runs: list[CostRun]) -> EcmFit:
    """Fit the cost of ECM's runs, which must include some of its B1s.

    Returns:
        EcmFit: The fit.
    """
    return next(x for x in fit_costs(runs).values() if isinstance(x, EcmLevelFit)).ecm


def ecm_at(fit: EcmFit, b1: int, curves: int, digits: int, engines: Engines | None = None) -> EcmEstimate:
    """Estimate a run of ECM with runs near it.

    Returns:
        EcmEstimate: The estimate.
    """
    estimate = fit.estimate(b1, curves, digits, engines)

    assert estimate is not None

    return estimate


def test_ecm_is_fitted_as_one_law_of_a_runs_fixed_cost_and_the_curves() -> None:
    """Test that a run's fixed cost, a curve's growth with B1 and size, and the noise of short runs are recovered.

    A level's estimate rests on the runs of every B1 near its own, of any curves, so that a B1 with no runs of its own
    between two that have is estimated too.
    """
    sizes = range(50, 81, 3)
    fit = ecm_fit(ecm_law_runs(range(ECM_MIN_LEVEL, 40, 2), sizes, level_curves))

    for level in (ECM_MIN_LEVEL, 19, 23, 27, 33, 37):
        curves, b1 = ECM_CURVES[level]
        rounded = ecm_run_curves(curves, AVX_ECM_CURVES_PER_THREAD)

        for digits in (53, 65, 77):
            estimate = ecm_at(fit, b1, curves, digits)
            truth = ecm_true_cost(b1, rounded, digits)

            assert estimate.total.run_range is not None
            assert estimate.total.run_range[0] < truth < estimate.total.run_range[1]
            # A short run's cost is mostly the start-up's, and varies by far more.
            precision = 0.1 if level < 20 else 0.05
            assert estimate.total.cost == pytest.approx(ecm_true_mean(b1, rounded, digits), rel=precision)
            # The fixed cost is told from the curves' where it is a large share of a run's, as at the low levels.
            if level < 20:
                assert estimate.startup == pytest.approx(ECM_TRUE_STARTUP, rel=0.1)
            assert not estimate.total.extrapolated
            assert estimate.engines == AVX


def test_runs_of_any_curves_are_pooled() -> None:
    """Test that tuning's batches, an earlier schedule's and production's whole levels are all fitted together."""
    sizes = range(58, 63)
    curves, b1 = ECM_CURVES[30]
    batches = ecm_law_runs(range(30, 31), sizes, lambda _: [8, 8], seed=1)
    rounded = ecm_run_curves(curves, AVX_ECM_CURVES_PER_THREAD)
    others = ecm_law_runs(range(30, 31), sizes, lambda _: [16, 40, rounded], seed=2)
    fit = ecm_fit([*batches, *others])
    estimate = ecm_at(fit, b1, curves, 60)

    assert estimate.total.runs == len(batches) + len(others)
    assert estimate.total.cost == pytest.approx(ecm_true_cost(b1, rounded, 60), rel=0.03)
    assert ecm_at(fit, b1, 8, 60).total.cost == pytest.approx(ecm_true_cost(b1, 8, 60), rel=0.03)


def test_the_curves_of_each_pair_of_engines_are_fitted_apart() -> None:
    """Test that runs of two pairs of engines, whose curves cost many times more or less, are never pooled.

    Each pair's level is costed from its own runs and with the curves it rounds them to, and without a pair given, from
    the pair of the nearest runs.
    """
    sizes = range(55, 66, 2)
    curves, b1 = ECM_CURVES[25]
    avx = ecm_law_runs(range(23, 28), sizes, lambda _: [8])
    gmp = ecm_law_runs(range(23, 28), range(60, 70, 2), lambda _: [1, 4], engines=GMP, scale=15.0, seed=1)
    fit = ecm_fit([*avx, *gmp])

    assert ecm_at_once(AVX[0]) == AVX_ECM_CURVES_PER_THREAD
    assert ecm_at_once(GMP[0]) == ecm_at_once(None) == 1
    assert ecm_at(fit, b1, 10, 57, AVX).total.cost == pytest.approx(ecm_true_cost(b1, 16, 57), rel=0.05)
    assert ecm_at(fit, b1, 10, 62, GMP).total.cost == pytest.approx(ecm_true_cost(b1, 10, 62, 15.0), rel=0.05)
    assert ecm_at(fit, b1, curves, 56).engines == AVX
    assert ecm_at(fit, b1, curves, 68).engines == GMP
    assert fit.engines_near(b1, 56) == AVX
    assert fit.estimate(b1, curves, 52, GMP) is None
    assert fit.estimate(b1, curves, 60, ("other", None)) is None


def test_runs_that_are_almost_all_start_up_dont_skew_the_curves() -> None:
    """Test that many short runs, whose cost is almost all YAFU's start-up, leave a curve's cost to the longer runs.

    Their cost hardly changes with a curve's, and varies far more, so they weigh little in it, though they decide the
    fixed cost.
    """
    sizes = range(56, 65)
    curves, b1 = ECM_CURVES[23]
    long = ecm_law_runs(range(22, 25), sizes, lambda _: [16])
    short = ecm_law_runs(range(18, 22), sizes, lambda _: [1] * 6, seed=1)
    alone, with_short = ecm_fit(long), ecm_fit([*long, *short])
    truth = ecm_true_mean(b1, ecm_run_curves(curves, AVX_ECM_CURVES_PER_THREAD), 60)

    assert ecm_curve_cost(ECM_CURVES[18][1], 60) < 0.2 * ECM_TRUE_STARTUP
    assert ecm_at(with_short, b1, curves, 60).total.cost == pytest.approx(truth, rel=0.03)
    assert ecm_at(with_short, b1, 16, 60).total.cost == pytest.approx(ecm_at(alone, b1, 16, 60).total.cost, rel=0.02)
    assert ecm_at(with_short, b1, 1, 60).startup == pytest.approx(ECM_TRUE_STARTUP, rel=0.1)


def test_a_short_runs_interval_is_wider_than_a_long_ones() -> None:
    """Test that a run's spread grows as it shortens, its timing's share of its cost growing."""
    sizes = range(55, 66)
    fit = ecm_fit(ecm_law_runs(range(ECM_MIN_LEVEL, 32), sizes, level_curves))

    def spread(level: int, curves: int) -> float:
        interval = ecm_at(fit, ECM_CURVES[level][1], curves, 60).total.run_interval

        assert interval is not None

        return interval[1] - interval[0]

    assert spread(ECM_MIN_LEVEL, AVX_ECM_CURVES_PER_THREAD) > 2 * spread(30, ECM_CURVES[30][0])


def test_ecm_has_no_estimate_beyond_the_reach_of_its_runs() -> None:
    """Test that a B1 and size have an estimate only with runs within NEAR_DIGITS and ECM_B1_WINDOW of both."""
    curves, b1 = ECM_CURVES[20]
    fit = ecm_fit(ecm_law_runs(range(20, 21), range(60, 61), lambda _: [8, 16]))
    near_b1 = next(x for _, x in ECM_CURVES.values() if math.log(x / b1) > 0.5)
    far_b1 = next(x for _, x in ECM_CURVES.values() if math.log(x / b1) >= ECM_B1_WINDOW)

    assert fit.estimate(b1, curves, 60 + NEAR_DIGITS) is not None
    assert fit.estimate(b1, curves, 60 + NEAR_DIGITS + 1) is None
    assert fit.estimate(near_b1, curves, 60) is not None
    assert fit.estimate(far_b1, curves, 60) is None
    assert fit.reaches(near_b1, 60)
    assert not fit.reaches(far_b1, 60)
    assert ecm_at(fit, near_b1, curves, 60).total.extrapolated
    assert not ecm_at(fit, b1, curves, 60).total.extrapolated
    assert fit.sizes(far_b1) == ()
    assert fit.engines_near(far_b1, 60) is None
    assert math.isinf(fit.project(far_b1, curves, 60).total.half_width)


def test_each_level_near_runs_of_ecm_is_a_step() -> None:
    """Test that each level whose B1 has runs of ECM near it is fitted as a step costing a run of its curves."""
    curves, b1 = ECM_CURVES[16]
    runs = [*siqs_runs([50, 60, 70], noise=0.05), *ecm_law_runs(range(16, 17), range(60, 61), lambda _: [8])]
    fits = fit_costs(runs)
    levels = [x for x in fits.values() if isinstance(x, EcmLevelFit)]
    fit = fits[Step("ecm", b1)]

    assert {x.b1 for x in levels} == {x for _, x in ECM_CURVES.values() if abs(math.log(x / b1)) < ECM_B1_WINDOW}
    assert isinstance(fit, EcmLevelFit)
    assert fit.sizes == (60,)
    assert fit.reaches(60)
    assert fit.estimate(60) == ecm_at(fit.ecm, b1, curves, 60).total
    assert fit.estimate(70) is None
    assert fit.project(60) == fit.estimate(60)
    assert list(fit_costs(siqs_runs([50, 60, 70], noise=0.05))) == [SIQS]
    assert ecm_estimate(fits, b1, curves, 70) is None
    assert ecm_estimate(fits, ECM_CURVES[40][1], curves, 60) is None


def test_a_projection_of_ecm_follows_the_slope_beyond_the_runs() -> None:
    """Test that tuning's projection of ECM to a size with no runs near it follows the curves' slope, more loosely."""
    curves, b1 = ECM_CURVES[30]
    fits = fit_costs(ecm_law_runs(range(28, 33), range(55, 61), lambda _: [8, 16]))
    edge = ecm_estimate(fits, b1, curves, 60 + NEAR_DIGITS)
    near = ecm_estimate(fits, b1, curves, 70, extrapolate=True)
    far = ecm_estimate(fits, b1, curves, 80, extrapolate=True)

    assert edge is not None
    assert near is not None
    assert far is not None
    assert near.total.extrapolated
    assert near.total.runs == 0
    assert edge.total.cost < near.total.cost < far.total.cost
    assert relative_width(edge.total) < relative_width(near.total) < relative_width(far.total)
    assert far.total.low < ecm_true_cost(b1, curves, 80) < far.total.high
    assert ecm_estimate(fits, b1, curves, 58, extrapolate=True) == ecm_estimate(fits, b1, curves, 58)


def test_batches_of_two_counts_tell_a_runs_fixed_cost_from_its_curves() -> None:
    """Test that a level of many curves is known closely from batches of two counts, but not of one.

    Batches all of the same curves can't tell a run's fixed cost from their curves', which a level of many more
    multiplies, so its estimate rests on the fixed cost's weak prior; batches of two counts tell them apart.
    """
    curves, b1 = ECM_CURVES[30]
    sizes = range(58, 63)
    one = ecm_fit(ecm_law_runs(range(29, 32), sizes, lambda _: [8, 8]))
    two = ecm_fit(ecm_law_runs(range(29, 32), sizes, lambda _: [8, 32]))
    truth = ecm_true_mean(b1, ecm_run_curves(curves, AVX_ECM_CURVES_PER_THREAD), 60)

    assert ecm_run_curves(curves, AVX_ECM_CURVES_PER_THREAD) > 32
    assert relative_width(ecm_at(two, b1, curves, 60).total) < relative_width(ecm_at(one, b1, curves, 60).total) / 2
    assert ecm_at(two, b1, curves, 60).total.cost == pytest.approx(truth, rel=0.05)
    assert ecm_at(two, b1, curves, 60).startup == pytest.approx(ECM_TRUE_STARTUP, rel=0.25)


def spread_ecm_runs(sizes: range, levels: range, copies: int, seed: int = 0) -> list[CostRun]:
    """Make several runs of each size, level and curves, on numbers spread across the size, their cost following each.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    runs: list[CostRun] = []

    for run in ecm_law_runs(levels, sizes, level_curves, seed=seed):
        for _ in range(copies):
            shift = rng.random()
            cost = noisy(ecm_true_cost(run.step.b1 or 0, run.units, run.digits) * math.pow(1.05, shift), rng)
            runs.append(dataclasses.replace(run, log_n=run.log_n + shift * math.log(10), cost=cost))

    return runs


def moments(weights: FloatArray, x: FloatArray, y: FloatArray) -> tuple[float, ...]:
    """Give the total weight, the weighted means of x and y, and their weighted second moments about them.

    Returns:
        tuple[float, ...]: The weight, the means, and the moments of x by x, x by y, and y by y.
    """
    n = float(weights @ np.ones_like(weights))
    dx, dy = x - float(weights @ x) / n, y - float(weights @ y) / n

    return (
        n,
        float(weights @ x) / n,
        float(weights @ y) / n,
        *(float(weights @ (a * b)) for a, b in ((dx, dx), (dx, dy), (dy, dy))),
    )


def test_grouped_runs_of_ecm_keep_their_moments() -> None:
    """Test that the rows a fit takes for each size, B1 and curves' runs keep the moments a linear fit takes of them.

    Their counts, means, and second moments of the logs of the number and of the cost are the runs', the part of the
    cost's that the rows' line doesn't carry kept apart.
    """
    runs = spread_ecm_runs(range(60, 61), range(25, 26), 7)
    rows = ecm_fit(runs).groups[AVX]
    by_curves = {run.units for run in runs}

    assert len(rows.digits) == 2 * len(by_curves)

    for curves in by_curves:
        mine = [run for run in runs if run.units == curves]
        x = np.array([run.log_n for run in mine])
        y = np.array([math.log(run.cost) for run in mine])
        row = np.equal(rows.curves, curves)
        *kept, yy = moments(rows.count[row], rows.log_n[row], rows.log_cost[row])
        residual = float(rows.residual[row] @ np.ones_like(rows.residual[row]))

        assert (*kept, yy + residual) == pytest.approx(moments(np.ones_like(x), x, y))


def test_a_fit_of_grouped_runs_of_ecm_is_that_of_the_runs() -> None:
    """Test that ECM's cost fitted from grouped runs is all but that fitted from each run, interval and count too."""
    fit = ecm_fit(spread_ecm_runs(range(55, 66, 2), range(20, 31), 5, seed=3))
    each = EcmFit(groups=fit.pairs, runs=fit.runs)

    for level in (21, 25, 29):
        curves, b1 = ECM_CURVES[level]

        for digits in (56, 60, 64):
            grouped, single = ecm_at(fit, b1, curves, digits).total, ecm_at(each, b1, curves, digits).total

            assert grouped.cost == pytest.approx(single.cost, rel=1e-3)
            assert grouped.half_width == pytest.approx(single.half_width, rel=1e-2)
            assert grouped.runs == single.runs


@pytest.mark.parametrize("seed", range(3))
def test_ecm_runs_change_only_the_estimates_near_them(seed: int) -> None:
    """Test that runs of ECM added in a range leave every estimate beyond SLOPE_WINDOW times NEAR_DIGITS unchanged."""
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    levels = sorted(ECM_CURVES)[8:40]

    def some_runs(sizes: Callable[[], int], count: int) -> list[CostRun]:
        runs: list[CostRun] = []

        for _ in range(count):
            level, digits = rng.choice(levels), sizes()
            pick = ecm_law_runs(range(level, level + 1), range(digits, digits + 1), lambda _: [rng.choice((1, 8, 64))])
            engines = GMP if rng.random() < 0.2 else AVX
            runs.extend(dataclasses.replace(x, engines=engines) for x in pick)

        return runs

    runs = some_runs(lambda: rng.randint(30, 110), 150)
    low = rng.randint(50, 80)
    high = low + rng.randint(0, 5)
    added = some_runs(lambda: rng.randint(low, high), 12)
    before, after = fit_costs(runs), fit_costs([*runs, *added])
    reach = SLOPE_WINDOW * NEAR_DIGITS

    for digits in range(25, 116, 3):
        if max(low - digits, digits - high) <= reach:
            continue

        for level in levels[::3]:
            curves, b1 = ECM_CURVES[level]

            assert ecm_estimate(after, b1, curves, digits) == ecm_estimate(before, b1, curves, digits)
