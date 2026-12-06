# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the tune command and how it plans its runs."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import math
import random
import signal
import threading
import time

from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable

    from factortool.database import StateDatabase

from pathlib import Path

import pytest

from factortool.config import FinalMethods
from factortool.constants import ECM_CURVES
from factortool.costs import (
    COST_FEATURES,
    ECM_BATCH_CURVES,
    ECM_STARTUP,
    ECM_STARTUP_B1,
    NEAR_DIGITS,
    CostEstimate,
    CostRun,
    Step,
    StepFit,
    Versions,
    ecm_estimate,
    fit_costs,
)
from factortool.database import DatabaseError
from factortool.exit_status import ExitStatus
from factortool.interrupt import FINISH_BATCH, InterruptState
from factortool.jobs import job_cpus
from factortool.model import SAMPLE_COST_LIMIT
from factortool.number import MethodRun
from factortool.progress import EcmWork
from factortool.runs import RunLog, SessionInfo, cpu_model, logged_run, start_session
from factortool.tools import ToolFailure, YafuError
from factortool.tune import main as tune_main
from factortool.tune import planner as planner_module
from factortool.tune.main import (
    Arguments,
    Tuner,
    cost_table,
    format_cost,
    format_table,
    report,
    report_sizes,
    validate_arguments,
)
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    ECM_FINAL_MARGIN,
    MIN_SETTLED_DOF,
    PROVISIONAL_COST_LIMIT,
    REACH_RUNS,
    Need,
    Planner,
    Sample,
    TuneMethod,
    ecm_level_estimate,
    ecm_step,
)

from .helpers import make_config

SIQS_ONLY = FinalMethods(use_nfs_cado=False, use_nfs_yafu=False)
WITH_CADO = FinalMethods(use_nfs_cado=True, use_nfs_yafu=False)

# The true cost of each method in the tests, as the log of its cost against the feature of ln N it is fitted in.
TRUE_COSTS: dict[str, tuple[float, float]] = {
    "tf": (-9.0, 0.5),
    "rho": (-4.0, 0.8),
    "pm1": (-5.0, 0.8),
    "ecm": (-8.0, 1.0),
    "siqs": (-22.0, 1.0),
    "nfs_cado": (-6.0, 0.6),
}


def log_n(digits: int) -> float:
    """Give the log of a number in the middle of a size.

    Returns:
        float: The log.
    """
    return (digits - 0.5) * math.log(10)


def true_cost(step: Step, digits: int) -> float:
    """Give a step's true cost at a size, for ECM per curve, scaled up with B1.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    intercept, slope = TRUE_COSTS[step.method]
    scale = 1.0 if step.b1 is None else step.b1 / 1000

    return scale * math.exp(intercept + slope * COST_FEATURES[step.method](log_n(digits)))


def make_runs(step: Step, sizes: list[int], noise: float = 0.0, seed: int = 0) -> list[CostRun]:
    """Make runs of a step whose costs scatter around its true cost by the given share.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)

    return [CostRun(step, d, log_n(d), None, true_cost(step, d) * math.exp(rng.gauss(0, noise))) for d in sizes]


# YAFU's start-up for ECM in the tests, in seconds of a CPU.
ECM_STARTUP_COST = 0.02


def ecm_startup_runs(sizes: list[int]) -> list[CostRun]:
    """Make runs of ECM's start-up, each running a batch of curves for the one asked for, as AVX-ECM does.

    Returns:
        list[CostRun]: The runs.
    """
    return [CostRun(ECM_STARTUP, d, log_n(d), None, ECM_STARTUP_COST, ECM_BATCH_CURVES) for d in sizes]


def ecm_batch_runs(level: int, sizes: list[int]) -> list[CostRun]:
    """Make runs of a batch of a level's curves, each costing the start-up and its curves.

    Returns:
        list[CostRun]: The runs.
    """
    step = ecm_step(level)

    return [
        CostRun(step, d, log_n(d), None, ECM_STARTUP_COST + ECM_BATCH_CURVES * true_cost(step, d), ECM_BATCH_CURVES)
        for d in sizes
    ]


def fitted(*runs: list[CostRun]) -> dict[Step, StepFit]:
    """Fit the costs of the given runs.

    Returns:
        dict[Step, StepFit]: The fits.
    """
    return fit_costs([run for group in runs for run in group])


def next_sample(
    planner: Planner,
    fits: dict[Step, StepFit],
    sampled: dict[Step, list[int]],
    running: list[Sample],
    split: dict[Step, list[int]] | None = None,
) -> Sample | None:
    """Give the run the planner chooses next.

    Returns:
        Sample | None: The run, or None if none is to be made.
    """
    need = planner.next_need(fits, sampled, running, split)

    return None if need is None else need.sample


def fill_cpus(planner: Planner, fits: dict[Step, StepFit], sizes: dict[Step, list[int]], cpus: int) -> list[Need]:
    """Start runs on free CPUs as tuning does, given the sizes each step has runs at.

    Returns:
        list[Need]: The runs started, in turn.
    """
    started: list[Need] = []

    while len(started) < cpus:
        running = [x.sample for x in started]
        sampled = {step: list(digits) for step, digits in sizes.items()}

        for sample in running:
            sampled.setdefault(sample.step, []).append(sample.digits)

        if (need := planner.next_need(fits, sampled, running)) is None:
            break

        started.append(need)

    return started


def test_a_step_not_yet_fitted_is_first_run_at_spread_sizes_from_the_smallest() -> None:
    """Test that a new step is run at three sizes a tenth of the range apart, then at those nearest the smallest."""
    planner = Planner(60, 80, ["rho"], SIQS_ONLY)
    rho = Step("rho")
    chosen: list[int] = []

    for _ in range(5):
        sample = next_sample(planner, {}, {rho: chosen}, [])
        assert sample is not None
        chosen.append(sample.digits)

    assert chosen == [60, 62, 64, 61, 63]


def test_a_step_needed_at_one_size_is_run_at_the_nearest_other() -> None:
    """Test that a step needed at a single size is also run at the nearest size it can run at, so it can be fitted."""
    planner = Planner(60, 61, ["rho"], SIQS_ONLY)

    assert next_sample(planner, {}, {Step("rho"): [60, 60, 60]}, []) == Sample(Step("rho"), 61)


def test_a_step_that_can_run_at_one_size_is_not_run() -> None:
    """Test that a final method eligible at only one size of the range isn't run, as it couldn't be fitted."""
    planner = Planner(56, 57, ["nfs_cado"], WITH_CADO)

    assert planner.needs({}, {Step("nfs_cado"): [57]}) == []


def test_a_fitted_step_is_run_where_its_estimate_is_widest_until_it_is_close_enough() -> None:
    """Test that a fitted step is run at the size with the widest interval, and no more once every size is close."""
    rho = Step("rho")
    planner = Planner(60, 80, ["rho"], SIQS_ONLY)
    few = fitted(make_runs(rho, [60, 70, 70, 80], noise=0.05))
    many = fitted(make_runs(rho, [60, 64, 68, 72, 76, 80] * 15, noise=0.02))

    widest = max(range(60, 81), key=lambda d: few[rho].project(d).relative_width)

    assert next_sample(planner, few, {}, []) == Sample(rho, widest)
    assert planner.needs(many, {}) == []


def test_a_fitted_step_is_run_a_few_digits_beyond_its_runs_at_a_time() -> None:
    """Test that a step needed far beyond its runs is run no more than NEAR_DIGITS beyond them, where most uncertain."""
    rho = Step("rho")
    planner = Planner(60, 100, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, [60, 62, 65] * 3, noise=0.05))
    widest = max(range(66, 66 + NEAR_DIGITS), key=lambda d: fits[rho].project(d).relative_width)

    assert fits[rho].project(100).relative_width > fits[rho].project(widest).relative_width
    assert [x.sample for x in planner.needs(fits, {}) if x.sample.digits > 65] == [Sample(rho, widest)]


def test_a_fitted_step_is_run_a_few_digits_below_its_runs_at_a_time() -> None:
    """Test that a step needed far below its runs is run no more than NEAR_DIGITS below them, where most uncertain."""
    rho = Step("rho")
    planner = Planner(60, 100, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, [95, 97, 100] * 3, noise=0.05))
    widest = max(range(95 - NEAR_DIGITS, 95), key=lambda d: fits[rho].project(d).relative_width)

    assert [x.sample for x in planner.needs(fits, {}) if x.sample.digits < 95] == [Sample(rho, widest)]


def test_a_step_needed_on_both_sides_of_its_runs_is_run_beyond_them_once_at_a_time() -> None:
    """Test that a step needed both below and above its runs is run beyond them on one side at a time."""
    rho = Step("rho")
    planner = Planner(60, 90, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, [70, 72, 75] * 3, noise=0.05))
    beyond = [x.sample.digits for x in planner.needs(fits, {}) if not 70 <= x.sample.digits <= 75]

    assert len(beyond) == 1
    assert 70 - NEAR_DIGITS <= beyond[0] <= 75 + NEAR_DIGITS


def test_a_steps_runs_count_towards_its_need_on_their_side_of_its_runs() -> None:
    """Test that runs beyond a step's runs count only towards its need beyond them, wherever that has moved to."""
    rho = Step("rho")
    planner = Planner(60, 70, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, [60, 62, 65] * 3, noise=0.05))
    beyond, within = Need(Sample(rho, 69), 1.0), Need(Sample(rho, 62), 1.0, count=2)
    running = [Sample(rho, 70), Sample(rho, 62)]

    assert not planner._running_short(beyond, fits, running)
    assert planner._running_short(within, fits, running)
    assert not planner._running_short(within, fits, [*running, Sample(rho, 63)])


def test_a_step_needed_beyond_its_runs_and_within_them_is_run_at_both() -> None:
    """Test that a step needed both beyond its runs and within them is run beyond them once, and within on the rest."""
    rho = Step("rho")
    planner = Planner(60, 70, ["rho"], SIQS_ONLY)
    sizes = [60, 62, 65] * 2
    fits = fitted(make_runs(rho, sizes, noise=0.3))
    running: list[Sample] = []

    while (sample := next_sample(planner, fits, {rho: [*sizes, *(x.digits for x in running)]}, running)) is not None:
        running.append(sample)
        assert len(running) <= 100

    beyond = [x.digits for x in running if x.digits > 65]
    within = [x.digits for x in running if x.digits <= 65]

    assert len(beyond) == 1
    assert len(within) > 1


def test_a_step_needed_only_far_beyond_its_runs_is_run_towards_the_sizes() -> None:
    """Test that a step needed only far beyond its runs is run NEAR_DIGITS beyond them, towards the nearest needed."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 100, ["nfs_cado"], WITH_CADO)

    # CADO-NFS costs four times SIQS at 60 digits, and half as much more with each 10 digits, so it may be the cheapest
    # only well beyond its runs, where its fit is so uncertain that it may cost next to nothing.
    cado_runs = [
        CostRun(cado, d, log_n(d), None, 4 * true_cost(siqs, d) * 2 ** (-(d - 60) / 10) * f)
        for d, f in [(60, 0.9), (62, 1.1), (65, 1.0), (60, 1.1), (62, 0.9), (65, 1.05)]
    ]
    fits = fitted(make_runs(siqs, list(range(60, 101)) * 3, noise=0.001), cado_runs)

    assert min(planner._final_sizes(fits)["nfs_cado"]) > 65 + NEAR_DIGITS
    assert next_sample(planner, fits, {}, []) == Sample(cado, 65 + NEAR_DIGITS)


def gently_rising_rho() -> tuple[dict[Step, StepFit], dict[Step, list[int]]]:
    """Fit rho closely from runs at 60-65 digits costing a tenth more with each digit.

    A run NEAR_DIGITS further costs less than twice as much as one at the size before, and none is needed within them.

    Returns:
        tuple[dict[Step, StepFit], dict[Step, list[int]]]: The fits, and the sizes of the runs.
    """
    rho = Step("rho")
    sizes = list(range(60, 66)) * 4
    runs = [CostRun(rho, d, log_n(d), None, 1.1 ** (d - 60) * (1 + 0.01 * (i % 3 - 1))) for i, d in enumerate(sizes)]

    return fitted(runs), {rho: sizes}


def test_spare_cpus_run_a_step_one_step_beyond_its_run_needed_beyond_its_runs() -> None:
    """Test that spare CPUs run a step provisionally beyond its run needed beyond its runs, but no further."""
    rho = Step("rho")
    planner = Planner(60, 100, ["rho"], SIQS_ONLY)
    fits, sizes = gently_rising_rho()
    started = fill_cpus(planner, fits, sizes, 8)

    assert [(x.sample, x.provisional) for x in started] == [
        (Sample(rho, 65 + NEAR_DIGITS), False),
        (Sample(rho, 65 + 2 * NEAR_DIGITS), True),
    ]
    assert started[1].cost is not None
    assert started[0].cost is not None
    assert started[1].cost <= PROVISIONAL_COST_LIMIT * started[0].cost


def test_nothing_is_run_provisionally_once_nothing_is_needed() -> None:
    """Test that spare CPUs are left idle once no run is needed."""
    rho = Step("rho")
    planner = Planner(60, 65, ["rho"], SIQS_ONLY)
    fits, sizes = gently_rising_rho()

    assert planner.needs(fits, sizes) == []
    assert fill_cpus(planner, fits, sizes, 8) == []
    assert rho in fits


def test_a_provisional_run_costing_far_more_than_those_needed_is_not_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that no provisional run is made that is estimated to cost more than the dearest run needed by the limit."""
    planner = Planner(60, 100, ["rho"], SIQS_ONLY)
    fits, sizes = gently_rising_rho()

    monkeypatch.setattr(planner_module, "PROVISIONAL_COST_LIMIT", 1.0)

    assert [x.provisional for x in fill_cpus(planner, fits, sizes, 8)] == [False]


def test_ecm_is_run_provisionally_while_the_final_methods_are_being_run() -> None:
    """Test that ECM is run at sizes whose final methods aren't known closely once every run needed is running."""
    siqs, level = Step("siqs"), min(ECM_CURVES)
    planner = Planner(60, 70, ["siqs", "ecm"], SIQS_ONLY)
    siqs_sizes = list(range(60, 69)) * 3
    fits = fitted(
        make_runs(siqs, siqs_sizes, noise=0.01),
        ecm_startup_runs(list(range(60, 71)) * 4),
        ecm_batch_runs(level, [60, 62, 64] * 2),
    )
    started = fill_cpus(planner, fits, {siqs: siqs_sizes}, 64)
    provisional = [x for x in started if x.provisional]

    assert set(planner.ecm_sizes(fits)[level]) <= set(range(60, 69))
    assert provisional
    # The levels whose B1 is near the one measured are fitted from its runs, and are run where the walk over sizes not
    # yet settled reaches them.
    allowed = planner._ecm_walk(fits, {}, {}, unsettled=True)[0]

    for x in provisional:
        assert x.cost is not None
        assert x.sample.level is not None
        assert x.sample.step == ecm_step(x.sample.level)
        assert x.sample.digits in allowed.get(x.sample.level, [])
        assert x.sample.digits > 68


def test_a_provisional_run_takes_no_cpu_from_a_run_needed() -> None:
    """Test that a step's provisional run elsewhere doesn't count towards its runs needed, but one there does."""
    rho = Step("rho")
    fits, _ = gently_rising_rho()
    within = Need(Sample(rho, 62), 1.0, count=2)
    elsewhere = Sample(rho, 63)

    assert Planner._running_short(within, fits, [Sample(rho, 62), elsewhere], [elsewhere])
    assert not Planner._running_short(within, fits, [Sample(rho, 62), elsewhere])
    assert not Planner._running_short(within, fits, [Sample(rho, 62)] * 2, [Sample(rho, 62)])


def test_the_provisional_cost_limit_is_from_the_dearest_run_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a provisional run may cost up to the limit times the dearest run needed, not the cheapest."""
    monkeypatch.setattr(planner_module, "PROVISIONAL_COST_LIMIT", 1.5)
    rho = Step("rho")
    planner = Planner(60, 100, ["rho"], SIQS_ONLY)
    sizes = [60, 62, 65] * 2
    runs = [CostRun(rho, d, log_n(d), None, 1.1 ** (d - 60) * (1 + 0.05 * (i % 3 - 1))) for i, d in enumerate(sizes)]
    started = fill_cpus(planner, fitted(runs), {rho: sizes}, 1000)
    needed = [x.cost for x in started if not x.provisional and x.cost is not None]
    provisional = [x.cost for x in started if x.provisional and x.cost is not None]

    assert [x.sample for x in started if x.provisional] == [Sample(rho, 65 + 2 * NEAR_DIGITS)]
    assert 1.5 * min(needed) < provisional[0] <= 1.5 * max(needed)


def test_a_step_not_yet_fitted_is_not_run_provisionally() -> None:
    """Test that a spare CPU isn't given a run whose cost is unknown, as it could take far longer than those needed."""
    siqs = Step("siqs")
    planner = Planner(60, 70, ["siqs", "ecm"], SIQS_ONLY)
    fits = fitted(make_runs(siqs, [60, 65, 68], noise=0.2))
    started = fill_cpus(planner, fits, {siqs: [60, 65, 68]}, 64)

    assert any(x.sample.step == ECM_STARTUP for x in planner.needs(fits, {}, unsettled_ecm=True))
    assert started
    assert not any(x.provisional for x in started)


def test_tuning_logs_the_runs_it_makes_provisionally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning starts a provisional run on a CPU the runs needed leave free, and logs it as provisional."""
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(min_digits=60, max_digits=100, methods=("rho",)))
    tuner.fits, tuner.sizes = gently_rising_rho()

    def make_no_run(sample: Sample, n: int) -> None:
        """Stand in for a run, making none."""
        del sample, n

    monkeypatch.setattr(tuner, "_run", make_no_run)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        tuner._start_runs(executor)

    assert [call.args for call in info.call_args_list] == [
        ("Running {}{}", Sample(Step("rho"), 65 + NEAR_DIGITS), ""),
        ("Running {}{}", Sample(Step("rho"), 65 + 2 * NEAR_DIGITS), ", provisionally"),
    ]
    assert sorted(x.sample.digits for x in tuner._running.values()) == [65 + NEAR_DIGITS, 65 + 2 * NEAR_DIGITS]


def test_a_run_already_being_made_is_not_started_again() -> None:
    """Test that a run already being made is passed over for the next needed, leaving a CPU idle if none is left."""
    planner = Planner(60, 80, ["tf", "rho"], SIQS_ONLY)
    first = next_sample(planner, {}, {}, [])

    assert first is not None
    assert next_sample(planner, {}, {}, [first]) not in {first, None}
    assert next_sample(planner, {}, {}, [x.sample for x in planner.needs({}, {})]) is None


def test_a_close_fit_from_few_runs_is_not_settled() -> None:
    """Test that a fit few runs near a size leave few degrees of freedom isn't settled, however narrow its interval."""
    rho = Step("rho")
    planner = Planner(60, 80, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, list(range(60, 81)), noise=0.001))
    (need,) = planner.needs(fits, {})
    estimate = fits[rho].project(need.sample.digits)

    assert all(fits[rho].project(d).relative_width < DEFAULT_PRECISION for d in range(62, 79))
    assert need.sample.step == rho
    assert need.count == math.ceil(MIN_SETTLED_DOF - estimate.dof)


def test_an_estimate_with_no_bound_needs_one_run_at_a_time() -> None:
    """Test that an estimate whose interval has no bound, as from runs that hardly tell it, needs one run to start."""
    planner = Planner(60, 80, ["rho"], SIQS_ONLY)

    assert planner._runs_needed(CostEstimate(0.0, math.inf, 5.0)) == 1


def test_a_looser_precision_settles_with_fewer_runs() -> None:
    """Test that the precision asked for decides how closely a cost must be known."""
    rho = Step("rho")
    fits = fitted(make_runs(rho, [60, 64, 68, 72, 76, 80] * 10, noise=0.1))

    assert Planner(60, 80, ["rho"], SIQS_ONLY, precision=0.02).needs(fits, {}) != []
    assert Planner(60, 80, ["rho"], SIQS_ONLY, precision=0.5).needs(fits, {}) == []


def test_a_step_needing_many_more_runs_makes_them_at_once() -> None:
    """Test that a fitted step is run on as many CPUs at once as it is estimated to need more runs, and no more."""
    rho = Step("rho")
    planner = Planner(60, 80, ["rho"], SIQS_ONLY)
    fits = fitted(make_runs(rho, [60, 64, 68, 72, 76, 80] * 3, noise=0.3))
    (need,) = planner.needs(fits, {})

    assert need.count > 1
    assert next_sample(planner, fits, {}, [need.sample] * (need.count - 1)) == need.sample
    assert next_sample(planner, fits, {}, [need.sample] * need.count) is None


def test_the_cheapest_runs_come_first_once_every_step_is_fitted() -> None:
    """Test that among fitted steps, the one whose next run costs least is made first."""
    tf, rho = Step("tf"), Step("rho")
    planner = Planner(60, 80, ["tf", "rho"], SIQS_ONLY)
    fits = fitted(make_runs(tf, [60, 70, 80], noise=0.2), make_runs(rho, [60, 70, 80], noise=0.2, seed=1))
    sample = next_sample(planner, fits, {}, [])

    assert sample is not None
    assert sample.step == tf


def test_a_size_with_a_clearly_cheapest_final_method_is_settled() -> None:
    """Test that a final method clearly more expensive than another isn't run there, however wide its estimate."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 70, ["siqs", "nfs_cado"], WITH_CADO)
    fits = fitted(
        make_runs(siqs, [60, 65, 70] * 20, noise=0.01),
        [
            CostRun(cado, d, log_n(d), None, 1000 * true_cost(siqs, d) * f)
            for d, f in [(60, 1), (65, 2), (70, 0.5), (60, 0.5), (65, 1), (70, 2)]
        ],
    )

    assert fits[cado].project(65).relative_width > DEFAULT_PRECISION
    assert planner.needs(fits, {}) == []


def test_final_methods_that_may_be_cheapest_are_run_until_close_enough() -> None:
    """Test that where the final methods' estimates overlap, the wide ones are run, until all are close enough."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 70, ["siqs", "nfs_cado"], WITH_CADO)
    siqs_runs = make_runs(siqs, [60, 65, 70] * 20, noise=0.01)
    close = [CostRun(cado, run.digits, run.log_n, None, run.cost * 1.01) for run in siqs_runs]
    wide = [
        CostRun(cado, d, log_n(d), None, true_cost(siqs, d) * f)
        for d, f in [(60, 0.7), (65, 1.4), (70, 1.0), (60, 1.4), (65, 0.7), (70, 1.2)]
    ]

    assert {x.sample.step for x in planner.needs(fitted(siqs_runs, wide), {})} == {cado}
    assert planner.needs(fitted(siqs_runs, close), {}) == []


def cheap_cado_fits(siqs_sizes: list[int], siqs_noise: float, *, wide: bool) -> dict[Step, StepFit]:
    """Fit SIQS at the given sizes, and CADO-NFS from runs at 60-65 digits, costing far less than SIQS.

    CADO-NFS costs a fiftieth of SIQS at 60 digits, and less still beyond, as SIQS grows faster. A few noisy runs of it
    leave its estimate beyond them wide, and many close ones narrower.

    Returns:
        dict[Step, StepFit]: The fits.
    """
    siqs, cado = Step("siqs"), Step("nfs_cado")
    sizes, noise = ([60, 65] * 3, 0.5) if wide else (list(range(60, 66)) * 10, 0.02)
    runs = [
        CostRun(cado, run.digits, run.log_n, None, run.cost / 50 * 2 ** (-(run.digits - 60) / 10))
        for run in make_runs(siqs, sizes, noise=noise, seed=1)
    ]

    return fitted(make_runs(siqs, siqs_sizes, noise=siqs_noise), runs)


def test_a_final_method_is_ruled_out_only_by_the_top_of_an_extrapolated_estimate() -> None:
    """Test that where no method has runs near a size, one is ruled out only by the top of a cheaper's interval."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 95, ["siqs", "nfs_cado"], WITH_CADO)
    far = range(80 + NEAR_DIGITS + 1, 96)
    wide = cheap_cado_fits(list(range(60, 81)) * 3, 0.05, wide=True)
    narrow = cheap_cado_fits(list(range(60, 81)) * 3, 0.05, wide=False)

    assert all(SAMPLE_COST_LIMIT * wide[cado].project(d).cost < wide[siqs].project(d).cost for d in far)
    assert set(far) <= set(planner._final_sizes(wide)["siqs"])
    assert all(SAMPLE_COST_LIMIT * narrow[cado].project(d).high < narrow[siqs].project(d).cost for d in far)
    assert not set(far) & set(planner._final_sizes(narrow).get("siqs", []))


def test_a_final_method_with_runs_near_a_size_is_ruled_out_by_the_top_of_an_extrapolated_estimate() -> None:
    """Test that a method with runs near a size is ruled out there if it costs far more than another's interval top."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 95, ["siqs", "nfs_cado"], WITH_CADO)
    fits = cheap_cado_fits(list(range(60, 81)) * 3, 0.05, wide=False)
    near = range(81, 81 + NEAR_DIGITS)

    assert all(fits[siqs].project(d).extrapolated for d in near)
    assert all(SAMPLE_COST_LIMIT * fits[cado].project(d).high < fits[siqs].project(d).cost for d in near)
    assert not set(near) & set(planner._final_sizes(fits).get("siqs", []))


def test_the_cheapest_final_method_is_of_those_with_runs_near_the_size() -> None:
    """Test that the cheapest final method reported is one with runs near the size, if any is, as the model takes it."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 95, ["siqs", "nfs_cado"], WITH_CADO)
    fits = cheap_cado_fits(list(range(60, 81)) * 3, 0.05, wide=False)
    far = 65 + NEAR_DIGITS + 1

    assert fits[cado].project(far).cost < fits[siqs].project(far).cost
    assert planner.cheapest_final(fits, far) == ("siqs", fits[siqs].project(far))
    assert planner.cheapest_final(fits, 60) == ("nfs_cado", fits[cado].project(60))


def test_a_final_method_is_weighed_against_the_cheapest_with_runs_near_the_size() -> None:
    """Test that near a method's runs, an extrapolated method estimated to cost far less doesn't rule it out."""
    siqs, cado = Step("siqs"), Step("nfs_cado")
    planner = Planner(60, 80, ["siqs", "nfs_cado"], WITH_CADO)
    fits = cheap_cado_fits([60, 70, 80] * 2, 0.2, wide=True)
    sizes = [
        d
        for d in range(65 + NEAR_DIGITS + 1, 81)
        if SAMPLE_COST_LIMIT * fits[cado].project(d).cost < fits[siqs].project(d).cost
    ]

    assert sizes
    assert set(sizes) <= set(planner._final_sizes(fits)["siqs"])


def test_a_final_method_alone_at_a_size_is_run_until_close_enough() -> None:
    """Test that the only final method eligible at a size is run until its cost there is known closely."""
    siqs = Step("siqs")
    planner = Planner(60, 70, ["siqs"], SIQS_ONLY)

    assert [x.sample.step for x in planner.needs(fitted(make_runs(siqs, [60, 65, 70], noise=0.2)), {})] == [siqs]


def test_ecm_waits_for_the_final_methods() -> None:
    """Test that ECM isn't run at a size until every final method eligible there has been fitted."""
    planner = Planner(60, 70, ["ecm"], SIQS_ONLY)

    assert planner.needs({}, {}) == []


def test_ecm_waits_until_the_final_methods_are_known_closely() -> None:
    """Test that ECM isn't run at a size whose cheapest final method has a wide estimate, only where it is close."""
    siqs = Step("siqs")
    planner = Planner(60, 70, ["siqs", "ecm"], SIQS_ONLY)
    few = fitted(make_runs(siqs, [60, 65, 68], noise=0.2))
    many = fitted(make_runs(siqs, [60, 62, 64] * 20, noise=0.01))

    assert planner.ecm_sizes(few) == {}
    assert {x.sample.step for x in planner.needs(few, {})} == {siqs}
    assert planner._ecm_walk(many, {}, {}) == ({}, [60, 61, 62, 63, 64])

    many = fitted(make_runs(siqs, [60, 62, 64] * 20, noise=0.01), ecm_startup_runs([60, 64, 62]))

    assert planner.ecm_sizes(many) == {min(ECM_CURVES): [60, 61, 62, 63, 64]}


def test_ecm_levels_are_needed_up_to_the_first_costing_more_than_finishing_outright() -> None:
    """Test that the levels of ECM run at a size stop at the first whose full run costs more than the final method."""
    siqs = Step("siqs")
    planner = Planner(60, 61, ["ecm"], SIQS_ONLY)
    final = make_runs(siqs, [60, 61] * 20, noise=0.001)
    ecm_runs = [run for level in range(min(ECM_CURVES), 40) for run in ecm_batch_runs(level, [60, 61, 60])]
    fits = fitted(final, ecm_startup_runs([60, 61, 60]), ecm_runs)
    limit = 1.25 * fits[siqs].project(60).high
    levels = planner.ecm_sizes(fits)

    in_use = [level for level in levels if 60 in levels[level]]
    last = max(in_use)
    below, beyond = ecm_level_estimate(fits, last, 60), ecm_level_estimate(fits, last + 1, 60)
    assert below is not None
    assert beyond is not None
    assert in_use == list(range(min(ECM_CURVES), last + 1))
    assert below.low <= limit < beyond.low


def test_the_first_level_of_ecm_not_yet_fitted_is_needed_and_the_rest_wait() -> None:
    """Test that a level not yet fitted is the last needed at a size, as the cost of those above it can't be judged."""
    planner = Planner(60, 61, ["ecm"], SIQS_ONLY)
    fits = fitted(make_runs(Step("siqs"), [60, 61] * 20, noise=0.001), ecm_startup_runs([60, 61, 60]))

    assert sorted(planner.ecm_sizes(fits)) == [min(ECM_CURVES)]


def test_a_level_of_ecm_far_from_its_runs_is_needed_however_its_fit_extrapolates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a level's projection far from its runs doesn't stop the levels, as the model doesn't cost it there."""
    # The slope is left free to follow the runs, rather than be drawn toward a nearly flat one.
    monkeypatch.setattr("factortool.costs.MIN_SLOPE_SD", 1.0)
    siqs = Step("siqs")
    level = min(ECM_CURVES)
    planner = Planner(60, 70, ["ecm"], SIQS_ONLY)
    startup = ecm_startup_runs([60, 65, 70] * 4)

    # The level's runs, at three sizes, cost ten times more at each, so its cost projected beyond them soars.
    steep = [
        CostRun(ecm_step(level), d, log_n(d), None, ECM_STARTUP_COST + cost, ECM_BATCH_CURVES)
        for d, cost in [(60, 0.01), (61, 0.1), (62, 1.0)] * 4
    ]
    fits = fitted(make_runs(siqs, list(range(60, 71)) * 4, noise=0.001), startup, steep)
    far = ecm_level_estimate(fits, level, 70)
    assert far is not None
    assert far.cost > ECM_FINAL_MARGIN * fits[siqs].project(70).high

    sizes = planner.ecm_sizes(fits)[level]

    assert set(range(62 + NEAR_DIGITS + 1, 71)) <= set(sizes)
    near = [d for d in sizes if 62 < d <= 62 + NEAR_DIGITS]
    widest = max(near, key=lambda d: cast("CostEstimate", ecm_level_estimate(fits, level, d)).relative_width)

    assert widest in [x.sample.digits for x in planner.needs(fits, {}) if x.sample.step == ecm_step(level)]


def test_the_levels_of_ecm_wait_for_the_start_up_near_the_size() -> None:
    """Test that no level is needed at a size far from the start-up's runs, which is needed there first."""
    planner = Planner(60, 70, ["ecm"], SIQS_ONLY)
    level = min(ECM_CURVES)
    fits = fitted(
        make_runs(Step("siqs"), list(range(60, 71)) * 4, noise=0.001),
        ecm_startup_runs([60, 61, 62] * 4),
        ecm_batch_runs(level, [60, 65, 70] * 4),
    )
    levels, startup_sizes = planner._ecm_walk(fits, {}, {})

    assert all(d <= 62 + NEAR_DIGITS for sizes in levels.values() for d in sizes)
    assert 70 in startup_sizes


def test_the_levels_of_ecm_wait_for_the_start_up_and_run_in_batches() -> None:
    """Test that no level is needed until YAFU's start-up is fitted, and that a level runs in batches of its curves."""
    planner = Planner(60, 61, ["ecm"], SIQS_ONLY)
    final = make_runs(Step("siqs"), [60, 61] * 20, noise=0.001)
    batched = next(level for level in sorted(ECM_CURVES) if ECM_CURVES[level][0] > ECM_BATCH_CURVES)
    levels = [run for level in range(min(ECM_CURVES), batched) for run in ecm_batch_runs(level, [60, 61, 60])]

    assert {x.sample.step for x in planner.needs(fitted(final, levels), {})} == {ECM_STARTUP}

    needs = {x.sample.step: x.sample for x in planner.needs(fitted(final, levels, ecm_startup_runs([60, 61, 60])), {})}
    curves, b1 = ECM_CURVES[batched]

    assert str(needs[ecm_step(batched)]) in {
        f"ECM t{batched} ({ECM_BATCH_CURVES} curves of B1 = {b1}) at {d} digits" for d in (60, 61)
    }
    assert (
        str(Sample(ecm_step(2), 60, 2)) == f"ECM t2 ({ECM_CURVES[2][0]} curves of B1 = {ECM_CURVES[2][1]}) at 60 digits"
    )
    assert curves > ECM_BATCH_CURVES


def test_a_level_whose_interval_is_mostly_the_start_ups_runs_the_start_up() -> None:
    """Test that a level whose start-up error outweighs its batches' needs a run of the start-up, which narrows it."""
    planner = Planner(60, 61, ["ecm"], SIQS_ONLY)
    final = make_runs(Step("siqs"), [60, 61] * 20, noise=0.001)
    level = next(level for level in sorted(ECM_CURVES) if ECM_CURVES[level][0] > 4 * ECM_BATCH_CURVES)
    # The level's curves cost little, so its batches cost little more than the start-up, which varies widely.
    batches = [
        CostRun(ecm_step(level), d, log_n(d), None, ECM_STARTUP_COST * 1.5, ECM_BATCH_CURVES) for d in [60, 61] * 30
    ]
    startup = [
        dataclasses.replace(run, cost=run.cost * (1.5 if i % 2 else 0.6))
        for i, run in enumerate(ecm_startup_runs([60, 60, 61, 61]))
    ]
    fits = fitted(final, batches, startup)
    curves, b1 = ECM_CURVES[level]
    estimate = ecm_estimate(fits, b1, curves, 60)

    assert estimate is not None
    assert estimate.startup_dominates
    assert planner._step_need(ecm_step(level), [60], [60, 61], fits, {}, level=level) == [
        Need(Sample(ECM_STARTUP, 60), estimate.startup, cost=estimate.startup)
    ]


def test_a_step_whose_runs_mostly_find_the_factor_is_out_of_reach_there_and_below() -> None:
    """Test that a step stops being needed at a size once most of enough runs there found a factor, and below it."""
    planner = Planner(20, 30, ["rho"], SIQS_ONLY)
    rho = Step("rho")
    split = {rho: [22] * (REACH_RUNS // 2 + 1)}

    assert planner._within_reach(rho, range(20, 31), {rho: [22] * REACH_RUNS}, split) == list(range(23, 31))
    assert planner._within_reach(rho, range(20, 31), {rho: [22] * (REACH_RUNS - 1)}, split) == list(range(20, 31))
    assert planner._within_reach(rho, range(20, 31), {rho: [22] * (REACH_RUNS + 2)}, split) == list(range(20, 31))

    sampled = {rho: [22] * REACH_RUNS}
    needs = planner.needs({}, sampled, split)

    assert [x.sample for x in needs] == [Sample(rho, 23)]


def test_a_level_of_ecm_is_out_of_reach_wherever_a_lower_level_is() -> None:
    """Test that the levels above one out of reach at a size are too, and that the walk stops there."""
    planner = Planner(60, 61, ["ecm"], SIQS_ONLY)
    final = make_runs(Step("siqs"), [60, 61] * 20, noise=0.001)
    ecm_runs = [run for level in range(min(ECM_CURVES), 40) for run in ecm_batch_runs(level, [60, 61, 60])]
    fits = fitted(final, ecm_startup_runs([60, 61, 60]), ecm_runs)
    low = min(ECM_CURVES) + 1
    sampled = {ecm_step(low): [61] * REACH_RUNS}
    split = {ecm_step(low): [61] * REACH_RUNS}
    reach = planner._ecm_reach(sampled, split)

    assert reach[low - 1] == 0
    assert all(reach[level] == 61 for level in ECM_CURVES if level >= low)
    assert planner.ecm_sizes(fits, sampled, split) == {low - 1: [60, 61]}


def test_a_step_whose_first_sizes_each_use_a_set_of_their_own_is_fitted() -> None:
    """Test that a step whose parameter set changes every five digits, as CADO-NFS's does, is fitted in the end."""
    cado = Step("nfs_cado")
    planner = Planner(60, 100, ["nfs_cado"], FinalMethods(use_nfs_cado=True, use_nfs_yafu=False))
    runs: list[CostRun] = []

    for _ in range(12):
        if (fits := fitted(runs)).get(cado) is not None:
            break

        sample = next_sample(planner, fits, {cado: [run.digits for run in runs]}, [])
        assert sample is not None
        digits = sample.digits
        runs.append(CostRun(cado, digits, log_n(digits), f"c{5 * round(digits / 5)}", true_cost(cado, digits)))

    assert fitted(runs).get(cado) is not None


def test_methods_not_being_run_that_others_depend_on_are_named() -> None:
    """Test that a final method with no fit that isn't being run is named, as the choice depends on its cost."""
    planner = Planner(60, 70, ["siqs"], WITH_CADO)

    assert planner.unrun_dependencies({}) == ["nfs_cado"]
    assert Planner(60, 70, ["siqs", "nfs_cado"], WITH_CADO).unrun_dependencies({}) == []


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (CostEstimate(math.log(0.5), math.log(1.05), 10), "0.5s ±5%"),
        (CostEstimate(math.log(0.5), math.log(10.98), 10), "0.5s ±998%"),
        (CostEstimate(math.log(0.5), 50.0, 10), "0.5s ±>999%"),
        (CostEstimate(math.log(0.5), math.log(1.05), 10, extrapolated=True), "?"),
    ],
)
def test_a_cost_is_given_with_its_interval_unless_extrapolated(estimate: CostEstimate, expected: str) -> None:
    """Test that a cost is formatted with its interval, capped where it is too wide to say much, or as unknown."""
    assert format_cost(estimate) == expected


def test_a_tables_columns_are_as_wide_as_their_contents() -> None:
    """Test that a table's columns fit their widest cell and stay apart, however wide a cell is."""
    lines = format_table([["Step", "Runs", "50 digits"], ["ECM t21", "4", "0.0333s ±>999%"], ["SIQS", "190", "-"]])

    assert lines == [
        "  Step     Runs       50 digits",
        "  ECM t21     4  0.0333s ±>999%",
        "  SIQS      190               -",
    ]


def test_the_report_gives_each_level_of_ecm_run_in_full_where_it_is_in_use(
    tmp_path: Path, database: StateDatabase
) -> None:
    """Test that the report gives a level of ECM's cost as factortool runs it, with YAFU's start-up, and its own row."""
    tuner = make_tuner(tmp_path, database, arguments(min_digits=60, max_digits=61))
    costs = [
        *make_runs(Step("siqs"), [60, 61] * 20, noise=0.001),
        *ecm_startup_runs([60, 61, 60]),
        *ecm_batch_runs(min(ECM_CURVES), [60, 61, 60]),
    ]
    tuner.fits = fit_costs(costs)
    tuner.sizes = {step: [run.digits for run in costs if run.step == step] for step in tuner.fits}
    rows = {row[0]: row[1:] for row in cost_table(tuner, [60, 61])}
    levels = [ecm_level_estimate(tuner.fits, min(ECM_CURVES), d) for d in (60, 61)]

    assert rows["ECM start-up"][0] == "3"
    assert rows[f"ECM t{min(ECM_CURVES)}"] == ["3", *(format_cost(x) for x in levels if x is not None)]


def test_report_sizes_are_the_ends_and_the_tens_between() -> None:
    """Test that the report gives costs at the ends of the range and each multiple of ten within it."""
    assert report_sizes(55, 82) == [55, 60, 70, 80, 82]
    assert report_sizes(60, 70) == [60, 70]


def arguments(
    *,
    min_digits: int = 30,
    max_digits: int = 32,
    methods: tuple[TuneMethod, ...] = ("tf", "siqs"),
    time_limit: float | None = None,
    precision: float = DEFAULT_PRECISION * 100,
) -> Arguments:
    """Build the tune command's arguments.

    Returns:
        Arguments: The arguments.
    """
    return Arguments(
        config_path=Path("config.json"),
        log_level=None,
        max_threads=None,
        min_digits=min_digits,
        max_digits=max_digits,
        methods=methods,
        time_limit=time_limit,
        precision=precision,
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (arguments(min_digits=40, max_digits=40), "must be above"),
        (arguments(methods=("nfs_cado",)), "must be enabled"),
    ],
    ids=["one-size", "disabled-method"],
)
def test_invalid_arguments_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: Arguments, message: str
) -> None:
    """Test that a range of one size, or a method the configuration doesn't enable, is refused."""
    error = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.error", error, raising=True)

    with pytest.raises(SystemExit) as raised:
        validate_arguments(args, make_config(work_path=tmp_path))

    assert raised.value.code == ExitStatus.INVALID_INPUT
    assert message in cast("str", error.call_args.args[0])


def fake_method(method: str, failures: list[Exception] | None = None) -> Callable[..., MethodRun]:
    """Build a stand-in for a run function that records a run of the method taking its true cost in wall time.

    Returns:
        Callable[..., MethodRun]: The stand-in, which raises the given failures first, one a call.
    """
    pending = list(failures or [])

    def run(n: int, *args: object) -> MethodRun:
        runs = cast("RunLog", args[-1])

        with logged_run(runs, method, n, job_cpus()) as entry:
            if pending:
                raise pending.pop(0)

            factors = [n] if method == "tf" else [3, n // 3]
            cost = true_cost(Step(method), len(str(n))) * random.uniform(0.99, 1.01)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Test noise)
            entry.finish(factors, cost, cost)

        return MethodRun(factors, cost, 1)

    return run


def make_tuner(
    tmp_path: Path, database: StateDatabase, args: Arguments, interrupts: InterruptState | None = None
) -> Tuner:
    """Build a tuner for a session in the database, on two CPUs.

    Returns:
        Tuner: The tuner.
    """
    config = make_config(work_path=tmp_path, max_threads=2)
    session_id = start_session(database, SessionInfo(backend="tune", factoring_mode="standard", yafu_version="1"))
    runs = RunLog(database, session_id, tuning=True)

    return Tuner(
        args,
        config,
        database=database,
        runs=runs,
        versions=Versions(cpu_model=cpu_model(), yafu="1", cado_nfs=None),
        interrupts=interrupts or InterruptState(),
    )


def test_the_report_counts_the_steps_still_needing_runs(
    tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that the report counts a step needing runs both beyond its runs and within them once."""
    rho = Step("rho")
    tuner = make_tuner(tmp_path, database, arguments(min_digits=60, max_digits=70, methods=("rho",)))
    tuner.fits = fitted(make_runs(rho, [60, 62, 65] * 2, noise=0.3))
    assert len(tuner.planner.needs(tuner.fits, {})) == 2

    report(tuner, 60, 70)

    assert "1 step still needs runs." in capsys.readouterr().out


def test_tuning_runs_until_every_cost_is_known_closely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that tuning makes runs, recorded as tuning runs of single-threaded jobs, until none is needed."""
    monkeypatch.setattr("factortool.tune.main.run_tf", fake_method("tf"), raising=True)
    siqs = fake_method("siqs")

    def run_yafu_method(n: int, _method: str, *args: object) -> MethodRun:
        return siqs(n, *args)

    monkeypatch.setattr("factortool.tune.main.run_yafu_method", run_yafu_method, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())

    assert tuner.run() == ExitStatus.SUCCESS
    assert tuner.planner.needs(tuner.fits, tuner.sampled([])) == []

    with database.transaction() as db:
        rows = cast(
            "list[tuple[str, int, int, int]]", db.execute("SELECT method, tuning, threads, cpus FROM runs").fetchall()
        )

    assert {method for method, *_ in rows} == {"tf", "siqs"}
    assert {(tuning, threads, cpus) for _, tuning, threads, cpus in rows} == {(1, 1, 1)}

    report(tuner, 30, 32)
    output = capsys.readouterr().out

    assert "SIQS" in output
    assert "30-32 digits: SIQS" in output
    assert "Every cost is known closely enough." in output


def test_a_failed_run_is_made_again_on_another_composite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run whose tool fails once is logged, and tuning carries on with other composites."""
    monkeypatch.setattr("factortool.tune.main.run_tf", fake_method("tf", [ToolFailure("broken")]), raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)))

    assert tuner.run() == ExitStatus.SUCCESS

    with database.transaction() as db:
        outcomes = [row[0] for row in db.execute("SELECT outcome FROM runs ORDER BY id").fetchall()]  # pyright: ignore[reportAny]

    assert outcomes.count("tool_failure") == 1
    assert "no_factor" in outcomes


def test_a_tool_failing_repeatedly_ends_tuning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a tool failing too many times in a row ends tuning once the runs started have ended."""
    failures: list[Exception] = [YafuError("broken")] * 100
    monkeypatch.setattr("factortool.tune.main.run_tf", fake_method("tf", failures), raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)))

    with pytest.raises(YafuError):
        _ = tuner.run()


def test_an_error_abandons_the_runs_still_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that an error ending tuning kills the tools still running rather than waiting for them to end."""
    abandoned = threading.Event()
    started: list[int] = []
    run_tf = fake_method("tf")

    def run(n: int, *args: object) -> MethodRun:
        started.append(n)

        if len(started) > 1:
            _ = abandoned.wait(10)

        return run_tf(n, *args)

    monkeypatch.setattr("factortool.tune.main.run_tf", run, raising=True)
    monkeypatch.setattr("factortool.tune.main.abandon_tools", abandoned.set, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)))
    refreshes = 0

    def refresh() -> None:
        nonlocal refreshes
        refreshes += 1

        if refreshes > 1:
            msg = "unreadable"
            raise DatabaseError(msg)

    monkeypatch.setattr(tuner, "refresh", refresh, raising=True)

    with pytest.raises(DatabaseError):
        _ = tuner.run()

    assert abandoned.is_set()


def test_an_interrupt_stops_new_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase) -> None:
    """Test that once interrupted, tuning starts no runs and ends as interrupted."""
    run_tf = Mock()
    monkeypatch.setattr("factortool.tune.main.run_tf", run_tf, raising=True)
    interrupts = InterruptState()
    interrupts._level = FINISH_BATCH
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)), interrupts)

    assert tuner.run() == ExitStatus.INTERRUPTED
    run_tf.assert_not_called()


def test_the_time_limit_stops_new_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that once the time limit has passed, no more runs are started, and tuning ends normally."""
    run_tf = Mock()
    monkeypatch.setattr("factortool.tune.main.run_tf", run_tf, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",), time_limit=1.0))
    tuner._start = time.monotonic() - 2.0

    assert tuner.run() == ExitStatus.SUCCESS
    run_tf.assert_not_called()


def test_runs_without_their_cpu_time_are_costed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that runs whose CPU time is unknown are costed by their wall time, so tuning finishes."""

    def run_tf(n: int, runs: RunLog) -> MethodRun:
        cost = true_cost(Step("tf"), len(str(n))) * random.uniform(0.99, 1.01)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Test noise)

        with logged_run(runs, "tf", n, 1) as entry:
            entry.finish([n], cost, None)

        return MethodRun([n], cost, 1)

    monkeypatch.setattr("factortool.tune.main.run_tf", run_tf, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)))

    assert tuner.run() == ExitStatus.SUCCESS


def test_a_run_that_cannot_be_recorded_ends_tuning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning stops once a run can't be recorded, rather than making runs whose costs are lost."""
    monkeypatch.setattr("factortool.tune.main.run_tf", fake_method("tf"), raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",)))
    tuner._runs._failed = True

    with pytest.raises(DatabaseError):
        _ = tuner.run()


def test_a_contended_run_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a single-threaded run that spent much of its time off the CPU is warned about.

    Those whose CPU time isn't known aren't, but contended runs of CADO-NFS are. A short run is warned about only as the
    first of its method, and the rest are counted once tuning ends.
    """
    warning = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.warning", warning, raising=True)
    monkeypatch.setattr(Tuner, "_make_runs", Mock(), raising=True)
    tuner = make_tuner(tmp_path, database, arguments())

    with logged_run(tuner._runs, "siqs", 10**29 + 1, 1) as entry:
        entry.finish([3, 10**29 + 1], 10.0, 5.0)

    with logged_run(tuner._runs, "ecm", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.0625, 0.015625)

    with logged_run(tuner._runs, "ecm", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.05, 0.049)

    with logged_run(tuner._runs, "nfs_cado", 10**29 + 1, 1) as entry:
        entry.finish([3, 10**29 + 1], 10.0, 2.0)

    with logged_run(tuner._runs, "nfs_cado", 10**29 + 1, 1) as entry:
        entry.finish([3, 10**29 + 1], 10.0, None)

    tuner._check_runs()
    tuner._check_runs()

    with logged_run(tuner._runs, "ecm", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.04, 0.01)

    with logged_run(tuner._runs, "ecm", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.04, 0.01)

    tuner._check_runs()

    assert [call.args[1:] for call in warning.call_args_list] == [
        ("SIQS", 30, 0.5),
        ("ECM", 30, 0.25),
        ("CADO-NFS", 30, 0.2),
    ]

    warning.reset_mock()
    _ = tuner.run()

    assert warning.call_args_list[0].args[1:] == ("3 short runs", "ECM")


def test_tuning_needs_yafus_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase) -> None:
    """Test that tuning refuses to start without YAFU's version, as its runs couldn't be told apart by it."""
    monkeypatch.setattr("factortool.tune.main.yafu_version", Mock(return_value=None), raising=True)
    config = make_config(work_path=tmp_path)

    assert tune_main.tune(arguments(), config, database, InterruptState()) == ExitStatus.INVALID_INPUT

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_composites_carry_on_from_those_already_run(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a new session runs composites of a size no earlier tuning run has used."""
    tuner = make_tuner(tmp_path, database, arguments())

    with logged_run(tuner._runs, "tf", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.1, 0.1)

    assert tuner._composite(30) == tune_main.composite(30, 1)
    assert tuner._composite(30) == tune_main.composite(30, 2)
    assert tuner._composite(31) == tune_main.composite(31, 0)


def test_each_method_is_run_with_one_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that each method is run through its own run function, as a job holding one CPU."""
    calls: list[tuple[str, int]] = []
    ecm_calls: list[tuple[object, ...]] = []

    def record(name: str) -> Callable[..., object]:
        def run(*args: object) -> object:
            calls.append((name, job_cpus()))

            if name == "ecm":
                ecm_calls.append(args[1:3])

            return (MethodRun([1], 0.0, 1), EcmWork(b1=11000, curves=8)) if name == "ecm" else MethodRun([1], 0.0, 1)

        return run

    for name in ("tf", "ecm", "nfs_cado", "yafu_method"):
        monkeypatch.setattr(f"factortool.tune.main.run_{name}", record(name), raising=True)

    tuner = make_tuner(tmp_path, database, arguments())
    tuner._config = make_config(
        work_path=tmp_path, max_threads=2, cado_nfs_path=tmp_path / "cado-nfs.py", use_nfs_cado=True
    )

    for sample in (
        Sample(Step("tf"), 30),
        Sample(ECM_STARTUP, 30),
        Sample(ecm_step(15), 30, 15),
        Sample(ecm_step(19), 30, 19),
        Sample(Step("nfs_cado"), 60),
        Sample(Step("siqs"), 30),
    ):
        tuner._run(sample, 15)

    assert calls == [("tf", 1), ("ecm", 1), ("ecm", 1), ("ecm", 1), ("nfs_cado", 1), ("yafu_method", 1)]
    assert ecm_calls == [(1, ECM_STARTUP_B1), (ECM_CURVES[15][0], ECM_CURVES[15][1]), (ECM_BATCH_CURVES, 23500)]


def test_a_refit_counts_runs_that_stopped_early_without_fitting_them(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a run that found a factor and stopped early counts as run at its size, but isn't fitted."""
    tuner = make_tuner(tmp_path, database, arguments())
    n = 10**29 + 1

    with logged_run(tuner._runs, "rho", n, 1) as entry:
        entry.finish([3, n // 3], 0.5, 0.5)

    with logged_run(tuner._runs, "rho", n, 1) as entry:
        entry.finish([n], 0.5, 0.5)

    result = tune_main.refit(database.path, tuner._versions)

    assert result.sizes == {Step("rho"): [30, 30]}
    assert result.split == {Step("rho"): [30]}


def test_tuning_stops_if_the_refitting_process_cant_be_used(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a failed refitting process ends tuning, rather than refitting here, which would skew the timings."""
    tuner = make_tuner(tmp_path, database, arguments())
    shutdown = Mock()
    pool = Mock(spec=["submit", "shutdown"])
    pool.submit = Mock(side_effect=BrokenProcessPool)
    pool.shutdown = shutdown

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "factortool.tune.main.concurrent.futures.ProcessPoolExecutor", Mock(return_value=pool), raising=True
        )

        with pytest.raises(tune_main.RefitError, match="BrokenProcessPool"):
            tuner.refresh()

    tuner.close()
    shutdown.assert_called_once()


def test_the_refitting_process_leaves_terminal_signals_to_tuning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the refitting process ignores an interrupt typed at the terminal, which tuning handles."""
    ignored: list[int] = []

    def ignore(signum: int, handler: object) -> None:
        assert handler is signal.SIG_IGN
        ignored.append(signum)

    monkeypatch.setattr("factortool.tune.main.signal.signal", ignore, raising=True)
    tune_main._leave_signals_to_parent()

    assert signal.SIGINT in ignored
