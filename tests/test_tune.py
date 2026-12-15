# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the tune command and how it plans its runs."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import itertools
import math
import os
import pickle  # ruff: ignore[suspicious-pickle-import] (As tuning's processes exchange assessments)
import random
import sys
import threading
import time

from collections import Counter
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from factortool.config import Config
    from factortool.database import StateDatabase

from pathlib import Path

import pytest

from factortool import processes, tools
from factortool.chances import GMP_ECM_PM1
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL, MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.costs import (
    CONTENDED_MIN_TIME,
    ECM_B1_WINDOW,
    ECM_BATCH_CURVES,
    ECM_LARGE_BATCH_CURVES,
    NEAR_DIGITS,
    CostEstimate,
    CostFit,
    CostRun,
    EcmLevelFit,
    Step,
    Versions,
    load_cost_runs,
    noise_sd,
)
from factortool.database import DatabaseError
from factortool.exit_status import ExitStatus
from factortool.interrupt import FINISH_BATCH, Interrupted, InterruptState
from factortool.jobs import CpuPool, job_cpus
from factortool.model import (
    FIRST_ECM_STAGE,
    PROBE_SAFETY,
    REACH_RUNS,
    SAMPLE_COST_LIMIT,
    STAGES,
    CostSource,
    FactoringModel,
    FreshPlan,
    PlannedStage,
    ecm_batches,
)
from factortool.number import EcmSmooth, MethodRun
from factortool.progress import EcmWork, ecm_level_reached
from factortool.runaway import RUNAWAY_MULTIPLE, cpu_limit
from factortool.runs import RunLog, SessionInfo, cpu_model, logged_run, start_session
from factortool.scaling import (
    CPU_SERIAL_SD,
    CPU_SHARE_METHODS,
    DEFAULT_SERVER_SHARE,
    SERVER_METHODS,
    log_overhead_slope,
    share_observation_precision,
)
from factortool.tools import CadoNfsError, CompletedTool, ToolError, ToolFailure, ToolRunaway, YafuBuild, YafuError
from factortool.tune import main as tune_main
from factortool.tune import report as tune_report
from factortool.tune.main import (
    Arguments,
    Tuner,
    parse_arguments,
    validate_arguments,
)
from factortool.tune.planner import (
    DEFAULT_PRECISION,
    MAX_HALF_WIDTH,
    MIN_TUNE_DIGITS,
    NEGLIGIBLE_SHARE,
    STALL_REFITS,
    Assessment,
    Candidate,
    CheckResult,
    HeldOutEstimate,
    Planner,
    PlanOutcome,
    PlanSession,
    PlanState,
    Sample,
    Scheduled,
    Setup,
    SizeSummary,
    StallGuard,
    Term,
    TuneMethod,
    Unsettled,
    _Assessor,  # ruff: ignore[import-private-name] (Tested directly)
    _checks,  # ruff: ignore[import-private-name] (Tested directly)
    _Forecast,  # ruff: ignore[import-private-name] (Tested directly)
    _may_be_cheaper,  # ruff: ignore[import-private-name] (Tested directly)
    _Moments,  # ruff: ignore[import-private-name] (Tested directly)
    _needed,  # ruff: ignore[import-private-name] (Tested directly)
    _stuck,  # ruff: ignore[import-private-name] (Tested directly)
    _summary,  # ruff: ignore[import-private-name] (Tested directly)
    _tricube,  # ruff: ignore[import-private-name] (Tested directly)
    _unmeasurable,  # ruff: ignore[import-private-name] (Tested directly)
    assess,
    check_curves,
    check_results,
    collapse_levels,
    ecm_step,
    forecast_time,
    simulate,
)
from factortool.tune.report import (
    explain_checks,
    format_table,
    print_checks,
    print_forecast,
    report,
    short_reasons,
)
from factortool.tune.status import Forecast, Progress, RunStarted, SizeProgress, StatusEvent
from factortool.util import format_duration

from .helpers import fake_time, flat, make_config
from .test_model import AVX, log_n, realistic_runs

#
# A synthetic cost law, and tuning simulated against it
#

# The serial share of a final method's runs on several threads, by Amdahl's law.
SERIAL_SHARE = 0.05

# How much runs of each method vary, as a standard deviation in the log.
NOISE: dict[str, float] = {"siqs": 0.12, "nfs_cado": 0.12, "ecm": 0.03}


def simulated_cpu_use(rng: random.Random, step: Step, threads: int) -> float:
    """Give a run's CPU time over its wall time times its threads, its serial share SERIAL_SHARE as it shows it.

    The share it implies strays by CPU_SERIAL_SD, and a method that works beside its threads uses DEFAULT_SERVER_SHARE
    of a CPU more.

    Returns:
        float: The CPU use.
    """
    server = DEFAULT_SERVER_SHARE if step.method in SERVER_METHODS else 0.0
    serial = min(max(rng.gauss(SERIAL_SHARE, CPU_SERIAL_SD), 0.0), 1.0) if threads > 1 else 0.0

    return 1 / (1 + serial * (threads - 1)) + server / threads


def true_cost(step: Step, digits: int, curves: int = 1) -> float:
    """Give a step's cost on one thread at a size, by a law like that measured: for ECM, of a run of some curves.

    SIQS takes 2 s at 60 digits, growing 17% a digit, and CADO-NFS 24 s at 57, growing 9% a digit, so that CADO-NFS is
    cheaper from 99 digits, and more than twice as dear below 89.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    costs = {"tf": 0.005, "rho": 0.2, "pm1": 0.045}

    if step.method in costs:
        return costs[step.method]

    if step.method == "ecm":
        return 0.035 + curves * 1.3e-6 * (step.b1 or 0) * (1 + (digits - 60) / 100)

    if step.method == "siqs":
        return 2 * math.exp(0.16 * (digits - 60))

    return 24 * math.exp(0.088 * (digits - 57))


# The assessments simulations have made, by what decides them (Simulation.assessment).
ASSESSMENTS: dict[tuple[object, ...], Assessment] = {}


class Simulation:
    """Tuning simulated against the synthetic cost law: runs take their true cost, with noise, in simulated time.

    The real planner chooses the runs, and the real model and assessment are refitted from them as each ends, as tuning
    does in a process of its own, but without the database.
    """

    def __init__(
        self, config: Config, cpus: int = 4, seed: int = 0, found: Callable[[Step, int], float] | None = None
    ) -> None:
        """Start with no runs, on some CPUs, with the noise seeded, and the chance a step finds the factor, if any."""
        self.config: Config = config
        self.cpus: int = cpus
        self.runs: list[CostRun] = []
        self.found: Callable[[Step, int], float] | None = found
        self._random: random.Random = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
        self._walls: dict[int, list[float]] = {}
        self.guard: StallGuard = StallGuard()

    def assessment(self, setup: Setup) -> Assessment:
        """Assess the runs made so far, as a refit would, or give the assessment of the very same runs made before.

        An assessment is decided by the runs, the setup and the configuration, so the tests' simulations, which make
        the same runs from the same seed, share theirs (ASSESSMENTS), as making one takes most of a simulation's time.

        Returns:
            Assessment: The assessment.
        """
        key = (self.config.model_dump_json(), setup, tuple(self.runs))

        if (assessment := ASSESSMENTS.get(key)) is None:
            assessment = ASSESSMENTS[key] = assess(self.model(), setup)

        return assessment

    def model(self) -> FactoringModel:
        """Build the model from the runs made so far, as a refit does.

        Returns:
            FactoringModel: The model.
        """
        return FactoringModel(self.config, CostSource.from_runs(self.runs), job_limit=self.config.job_limit)

    def setup(self, min_digits: int, max_digits: int, methods: Sequence[str], precision: float = 0.1) -> Setup:
        """Give a setup on the simulation's CPUs.

        Returns:
            Setup: The setup.
        """
        return Setup(min_digits, max_digits, frozenset(methods), self.cpus, precision)

    def _duration(self, candidate: Candidate) -> float:
        """Draw how long a run of a candidate takes, keeping the time for when it ends.

        Returns:
            float: The seconds the run takes.
        """
        sample = candidate.sample
        threads = sample.threads
        noise = math.exp(self._random.gauss(0, NOISE.get(sample.step.method, 0.08)))
        cost = true_cost(sample.step, sample.digits, sample.curves) * noise * (1 + SERIAL_SHARE * (threads - 1))
        self._walls.setdefault(id(candidate), []).append(cost / threads)

        return cost / threads

    def _finished(self, setup: Setup, run: Scheduled, *, refit: bool) -> Assessment | None:
        """Record a run that ended, and if asked, refit.

        Returns:
            Assessment | None: The new assessment, if refitted.
        """
        sample = run.candidate.sample
        log_n = (sample.digits - 0.5) * math.log(10)
        units = sample.curves if sample.step.method == "ecm" else 1
        wall = self._walls[id(run.candidate)].pop(0)

        # A run that finds the factor stops early, so its cost is only part of the step's.
        stopped = self.found is not None and self._random.random() < self.found(sample.step, sample.digits)
        cpu_use = None

        if sample.step.method in CPU_SHARE_METHODS and wall >= CONTENDED_MIN_TIME:
            cpu_use = simulated_cpu_use(self._random, sample.step, sample.threads)

        self.runs.append(
            CostRun(
                sample.step,
                sample.digits,
                log_n,
                None,
                wall * sample.threads,
                units,
                stopped,
                sample.threads,
                tuning=True,
                ecm_check=sample.check_curves is not None,
                cpu_use=cpu_use,
            )
        )

        return self.assessment(setup) if refit else None

    def tune(
        self, setup: Setup, time_limit: float | None = None, refit_every: int = 1
    ) -> tuple[list[Scheduled], Assessment]:
        """Tune a setup to the end, or the time limit, refitting after every run, or every few to save time.

        Returns:
            tuple[list[Scheduled], Assessment]: The runs made, and the last assessment, refitted after the last run.
        """
        runs: list[Scheduled] = []
        ended = 0

        def finished(run: Scheduled) -> Assessment | None:
            nonlocal ended
            ended += 1
            return self._finished(setup, run, refit=ended % refit_every == 0)

        while True:
            made = simulate(
                self.assessment(setup),
                cpus=self.cpus,
                time_limit=time_limit,
                duration=self._duration,
                finished=finished,
                max_runs=2000,
                guard=self.guard,
            )
            runs.extend(made)

            # Without a refit after every run, the runs ended since the last can leave more needed.
            if not made or refit_every == 1 or time_limit is not None:
                return runs, self.assessment(setup)


def simulation(*, cado: bool = False, job_limit: float | None = None, threads: int = 8) -> Simulation:
    """Build a simulation of tuning for a production configuration.

    Returns:
        Simulation: The simulation.
    """
    cado_settings: dict[str, object] = {"use_nfs_cado": True, "cado_nfs_path": "cado-nfs.py"} if cado else {}

    return Simulation(make_config(max_threads=threads, max_job_duration=job_limit, **cado_settings))


def of(runs: Sequence[Scheduled], method: str, kind: str | None = None) -> list[Scheduled]:
    """Give the runs of a method, and of a kind if given.

    Returns:
        list[Scheduled]: The runs.
    """
    return [x for x in runs if x.candidate.sample.step.method == method and kind in {None, x.candidate.kind}]


def settled(assessment: Assessment) -> bool:
    """Whether every size is settled, but for the steps the methods tuned leave out, which the built-in policy decides.

    Returns:
        bool: True if it is.
    """
    return all(all(x.kind == "excluded" for x in size.reasons) for size in assessment.sizes)


def test_simulated_tuning_settles_every_size_sweeping_upward_and_checks_ecm() -> None:
    """Test that tuning reaches the target at every size, measuring the smallest sizes first, and flat steps little.

    The model then decides every step at those sizes itself. Tuning also makes the checks of ECM due, each once,
    records them as checks, and ends with none due. Each is then compared with the batches' estimate, which holds. A
    check that found the factor stopped early and checks nothing, so only those that went in full are compared.

    One simulation serves both, as it is slow.
    """
    sim = simulation()
    setup = sim.setup(60, 64, ["tf", "rho", "pm1", "ecm", "siqs"])
    runs, assessment = sim.tune(setup, refit_every=6)

    assert assessment.settled
    assert all(x.uncertainty <= setup.precision for x in assessment.sizes)
    assert len(runs) < 100

    sizes = [x.candidate.sample.digits for x in of(runs, "siqs")]

    assert min(sizes[:3]) == min(setup.sizes)
    assert sizes.index(max(sizes)) > sizes.index(min(sizes))

    # Rho costs the same at every size, and little of a composite's expected cost, so it needs fewer runs than the
    # final method, and trial factoring, whose runs take milliseconds, isn't chosen for its cheapness alone
    # (RUN_OVERHEAD).
    assert len(of(runs, "rho")) < len(of(runs, "siqs"))
    assert len(of(runs, "tf")) < len(runs) / 4

    # The model's plan for a fresh composite of each size is then its own: no step of it, nor its final method, is
    # decided by the built-in policy for lack of a cost, as the analyzer shows.
    model = sim.model()

    for digits in setup.sizes:
        assert model.fresh_plan(digits).lacking == ()
        assert model.report(digits).cost is not None
        assert all(x.estimate is not None for x in model.report(digits).stages if x.run)

    made = of(runs, "ecm", "check")

    assert made
    assert len({x.candidate.sample for x in made}) == len(made)
    assert all(x.candidate.held_out is not None and x.candidate.held_out.estimate is not None for x in made)
    assert all(x.candidate.sample.curves > ECM_BATCH_CURVES for x in made)
    assert [x.step.b1 for x in sim.runs if x.ecm_check] == [x.candidate.sample.step.b1 for x in made]
    assert not checks(assessment)

    recorded = [x for x in sim.runs if x.ecm_check]
    sim.runs.extend(dataclasses.replace(x, cost=x.cost / 2, stopped=True) for x in recorded)
    results = check_results(sim.runs, setup)

    assert sorted((x.b1, x.digits, x.curves, x.actual) for x in results) == sorted(
        (x.step.b1, x.digits, x.units, x.cost) for x in recorded
    )
    assert all(x.within for x in results)


def test_no_run_starts_that_is_expected_to_end_after_the_time_limit() -> None:
    """Test that a run starts only before the time limit, and only if its predicted time ends before it."""
    sim = simulation()
    limit = 10.0
    runs, assessment = sim.tune(sim.setup(60, 65, ["siqs"]), time_limit=limit)

    assert runs
    assert not assessment.settled
    assert all(x.start < limit for x in runs)
    assert all(x.start + x.candidate.longest <= limit for x in runs if x.candidate.longest is not None)


def test_a_challenger_is_probed_a_few_times_and_measured_only_where_it_may_be_the_cheapest() -> None:
    """Test that a final method far dearer where it is first run is measured only near where it is the cheapest.

    CADO-NFS is first run where its first run is short, twice, and its projection from those decides where it may be the
    cheapest.
    """
    sim = simulation(cado=True)
    first, _ = sim.tune(sim.setup(57, 62, ["siqs", "nfs_cado"]), refit_every=4)
    runs, assessment = sim.tune(sim.setup(90, 100, ["siqs", "nfs_cado"]), refit_every=8)

    assert [x.candidate.sample.digits for x in of(first, "nfs_cado")] == [57, 62]

    def ratio(run: Scheduled) -> float:
        digits = run.candidate.sample.digits
        return true_cost(Step("nfs_cado"), digits) / true_cost(Step("siqs"), digits)

    cado = of(runs, "nfs_cado")

    assert settled(assessment)
    assert not of(runs, "nfs_cado", "probe")
    # The limit is on its predicted cost, which a few noisy runs leave out by a fraction.
    assert all(ratio(x) <= SAMPLE_COST_LIMIT * 1.3 for x in cado)
    assert sum(ratio(x) > SAMPLE_COST_LIMIT for x in cado) <= 1
    assert cado
    assert {x.digits: x.final_method for x in assessment.sizes}[90] == "siqs"
    assert {x.digits: x.final_method for x in assessment.sizes}[100] == "nfs_cado"

    # The method not chosen weighs no more than the one chosen.
    for digits in range(90, 101):
        weights = {
            x.label: x.weight for x in assessment.terms if x.digits == digits and x.label in {"SIQS", "CADO-NFS"}
        }
        chosen = {x.digits: x.final_method for x in assessment.sizes}[digits]
        assert max(weights.values()) == pytest.approx(weights["SIQS" if chosen == "siqs" else "CADO-NFS"])


def test_a_challenger_dearer_everywhere_is_measured_twice_and_no_more() -> None:
    """Test that a final method that costs more than twice as much across the range is run only to measure it.

    Its two first runs, at the smallest size and five digits above, are short, and show it is far dearer, so it isn't
    run again, whatever its rough cost says.
    """
    sim = simulation(cado=True)
    runs, assessment = sim.tune(sim.setup(60, 66, ["siqs", "nfs_cado"]))

    assert settled(assessment)
    assert [(x.candidate.kind, x.candidate.sample.digits) for x in of(runs, "nfs_cado")] == [
        ("probe", 60),
        ("probe", 65),
    ]


def test_a_challenger_is_first_run_at_its_smallest_size_where_a_run_is_short() -> None:
    """Test that a final method with no runs is first run at the smallest size it is eligible at, whatever its cost.

    Where a first run would be too long there, it is first run at the smallest size where it isn't, and with none, it
    isn't run, and a note says so and how long it would take.
    """
    sim = simulation(cado=True)
    assessment = sim.assessment(sim.setup(60, 100, ["siqs", "nfs_cado"]))
    probes = {x.sample.step.method: x.sample.digits for x in assessment.candidates if x.kind == "probe"}

    assert probes == {"siqs": 60, "nfs_cado": 60}

    assessment = sim.assessment(sim.setup(120, 130, ["siqs", "nfs_cado"]))

    assert not [x for x in assessment.candidates if x.kind == "probe" and x.sample.step.method != "tf"]
    assert any(
        x.kind == "first_run_too_long"
        and (x.step, x.digits) == ("CADO-NFS", 120)
        and format_duration(x.seconds or 0.0) == "36m"
        for x in assessment.notes
    )
    assert any(
        x.kind == "first_run_too_long" and x.step == "CADO-NFS" for size in assessment.sizes for x in size.reasons
    )


def test_a_projected_challenger_contends_within_twice_the_cheapest() -> None:
    """Test that a method projected from runs elsewhere is run where it is projected within twice the cheapest."""
    sim = simulation(cado=True)
    _ = sim.tune(sim.setup(85, 85, ["siqs", "nfs_cado"]))
    assessment = sim.assessment(sim.setup(86, 96, ["siqs", "nfs_cado"]))
    cado = {x.sample.digits for x in assessment.candidates if x.sample.step == Step("nfs_cado")}

    assert {92, 96} <= cado
    assert all(x.digits in cado for x in assessment.terms if x.label == "CADO-NFS")


def test_a_dearer_method_contends_only_where_the_interval_of_the_ratio_reaches_the_cheapest() -> None:
    """Test that a method may be the cheapest only where its cost's ratio to the cheapest's may be below one.

    SIQS and YAFU NFS at 103 digits on one machine: their intervals overlap, but SIQS's estimate is 44% above YAFU
    NFS's, beyond the interval of their ratio, so the data doesn't suggest it may be the cheapest. With wider intervals
    it may be.
    """
    nfs = _Forecast(2230.0, 2230.0, None, 1868.0, 2661.0)
    siqs = _Forecast(3214.0, 3214.0, None, 2558.0, 4038.0)

    assert siqs.low <= nfs.high
    assert not _may_be_cheaper(siqs, nfs)
    assert _may_be_cheaper(nfs, siqs)
    assert _may_be_cheaper(nfs, nfs)
    assert _may_be_cheaper(dataclasses.replace(siqs, low=1980.0, high=5217.0), nfs)
    assert _may_be_cheaper(dataclasses.replace(siqs, low=0.0), nfs)
    assert _may_be_cheaper(siqs, dataclasses.replace(nfs, high=math.inf))


def test_the_contenders_are_those_that_may_be_cheaper_and_the_method_chosen() -> None:
    """Test that the final methods that contend at a size are those that may be cheaper than the cheapest, by the ratio.

    With the costs of SIQS and YAFU NFS at 103 digits on one machine, SIQS, though its interval overlaps YAFU NFS's,
    isn't one, unless the model chooses it, as tuning's cheapest on its threads may not be what production chooses.
    """
    sim = Simulation(make_config(max_threads=4, use_nfs_yafu=True))
    rng = random.Random(1)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    sim.runs = [noisy_run(rng, Step(method), 103) for method in ("siqs", "nfs_yafu") for _ in range(3)]
    model = sim.model()
    assessor = _Assessor(model, sim.setup(103, 103, ["siqs", "nfs_yafu"]))
    forecasts = {
        "nfs_yafu": _Forecast(2230.0, 2230.0, None, 1868.0, 2661.0),
        "siqs": _Forecast(3214.0, 3214.0, None, 2558.0, 4038.0),
    }

    assert set(model.eligible_final_methods(103)) >= set(forecasts)

    for method, forecast in forecasts.items():
        estimate = CostEstimate(math.log(forecast.cost), math.log(forecast.high / forecast.cost), 10.0)
        key = (Step(method), 103, assessor.job_threads(method, 103), 1)
        assessor._forecasts[key] = dataclasses.replace(forecast, estimate=estimate)

    assert set(assessor.final_contenders(103)) == {"nfs_yafu"}
    assert set(assessor.final_contenders(103, "siqs")) == {"nfs_yafu", "siqs"}


def test_a_method_projected_from_far_off_contends_only_on_evidence() -> None:
    """Test that a final method whose runs are far below the range isn't measured where the built-in policy turns away.

    SIQS has runs up to 100 digits and CADO-NFS two at 97, so at 130-133 both are projected from 30 digits away, with
    intervals wide enough to reach anything. SIQS isn't run there, as its projection is far above CADO-NFS's, the
    policy's choice, and the forecast is CADO-NFS's, a few runs a size.
    """
    sim = Simulation(make_config(max_threads=4, use_nfs_cado=True, cado_nfs_path="cado-nfs.py"))
    rng = random.Random(1)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    sim.runs = [
        *(noisy_run(rng, Step("siqs"), d) for d in range(95, 101) for _ in range(3)),
        *(noisy_run(rng, Step("nfs_cado"), 97) for _ in range(2)),
    ]
    assessment = sim.assessment(sim.setup(130, 133, ["siqs", "nfs_cado"]))
    forecast = simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0)
    finals = Counter(x.candidate.sample for x in forecast if x.candidate.sample.step.method in {"siqs", "nfs_cado"})
    cado = sum(x.candidate.cost or 0.0 for x in of(forecast, "nfs_cado"))

    assert all(x.sample.step != Step("siqs") for x in assessment.candidates)
    assert all(x.label != "SIQS" for x in assessment.terms)
    assert {x.step for x in finals} == {Step("nfs_cado")}
    assert max(finals.values()) <= 12
    assert cado > 0.9 * sum(x.candidate.cost or 0.0 for x in forecast)

    # With no runs of CADO-NFS at all, SIQS is weighed against its rough cost, and CADO-NFS's first run would be too
    # long to make there.
    sim.runs = sim.runs[:-2]
    assessment = sim.assessment(sim.setup(130, 133, ["siqs", "nfs_cado"]))

    assert all(x.sample.step != Step("siqs") for x in assessment.candidates)
    assert not any(x.kind == "probe" and x.sample.step == Step("nfs_cado") for x in assessment.candidates)
    assert any((x.kind, x.step, x.digits) == ("first_run_too_long", "CADO-NFS", 130) for x in assessment.notes)


def test_a_method_tuning_doesnt_run_blocks_nothing() -> None:
    """Test that an eligible final method left out of the methods doesn't keep the sizes from settling, but is named."""
    sim = simulation(cado=True)
    runs, assessment = sim.tune(sim.setup(60, 64, ["siqs"]))

    assert settled(assessment)
    assert not of(runs, "nfs_cado")
    assert assessment.unrun == ("nfs_cado",)
    assert all(x.step != "CADO-NFS" for size in assessment.sizes for x in size.reasons)


def test_a_single_size_settles_from_runs_at_it() -> None:
    """Test that a range of one size is tuned by runs at that size alone."""
    sim = simulation()
    runs, assessment = sim.tune(sim.setup(65, 65, ["tf", "siqs"]), refit_every=3)

    assert settled(assessment)
    assert [x.digits for x in assessment.sizes] == [65]
    assert {x.candidate.sample.digits for x in runs} == {65}


def test_a_wider_range_reuses_the_runs_of_a_narrower_one() -> None:
    """Test that tuning a range around one already tuned adds runs mostly outside it."""
    sim = simulation()
    first, _ = sim.tune(sim.setup(64, 68, ["siqs"]), refit_every=2)
    second, assessment = sim.tune(sim.setup(60, 72, ["siqs"]), refit_every=2)
    inside = [x for x in second if 64 <= x.candidate.sample.digits <= 68]

    assert settled(assessment)
    assert len(inside) < len(first) / 2
    assert len(second) - len(inside) > len(inside)


def test_a_narrower_range_after_a_wider_one_leaves_the_rest_settled() -> None:
    """Test that tuning a range within one already tuned makes no runs, and leaves the wider range settled."""
    sim = simulation()
    _, wide = sim.tune(sim.setup(60, 70, ["siqs"]), refit_every=2)
    runs, narrow = sim.tune(sim.setup(64, 66, ["siqs"]))

    assert settled(wide)
    assert settled(narrow)
    assert runs == []
    assert settled(sim.assessment(sim.setup(60, 70, ["siqs"])))


def test_a_final_method_runs_on_the_threads_production_gives_it_at_each_size() -> None:
    """Test that a final method is measured on the threads production would give it, which change across the range."""
    sim = simulation(job_limit=7.0, threads=4)
    runs, assessment = sim.tune(sim.setup(60, 72, ["siqs"]), refit_every=2)
    threads = {x.digits: x.threads for x in assessment.sizes}

    assert settled(assessment)
    assert len(set(threads.values())) > 1
    assert {x.candidate.sample.threads for x in of(runs, "siqs", "run")} == set(threads.values())


def test_a_final_method_is_measured_on_the_threads_tuning_has(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a final method production gives more threads than tuning has settles, measured on tuning's.

    The report says that how it scales beyond them is taken from how it scales on them.
    """
    sim = simulation(threads=16, job_limit=5.0)
    sim.cpus = 2
    _ = sim.tune(sim.setup(50, 51, ["siqs"]))
    runs, assessment = sim.tune(sim.setup(70, 74, ["siqs"]))

    assert settled(assessment)
    assert {x.candidate.sample.threads for x in runs} <= {1, 2}
    assert any(x.production_threads > x.threads == 2 for x in assessment.sizes)

    report(assessment)

    assert "taken to scale as it does on them, which isn't measured" in flat(capsys.readouterr().out)


def test_terms_runs_dont_narrow_are_given_up_on() -> None:
    """Test that tuning stops making runs for terms that refits show they don't narrow, and the report says so."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 61, ["siqs"]))
    stuck = sim.assessment(sim.setup(60, 66, ["siqs"]))
    guard = StallGuard()
    runs = simulate(stuck, cpus=2, duration=lambda _: 1.0, finished=lambda _: stuck, max_runs=500, guard=guard)

    assert len(runs) < 100
    assert guard.blocked
    assert Planner(stuck, guard.blocked).next_run() is None


#
# The planner
#


def test_steps_with_no_runs_are_probed_first_in_the_order_they_run() -> None:
    """Test that each step with no runs is run once before anything else, cheapest first, one at a time."""
    sim = simulation(cado=True)
    planner = Planner(sim.assessment(sim.setup(60, 70, ["tf", "ecm", "siqs", "nfs_cado"])))
    started: list[Sample] = []

    while (choice := planner.next_run(started)) is not None and choice.kind == "probe":
        started.append(choice.sample)

    # Each final method's first run is short at the smallest size, so each is probed there, however dear.
    assert started == [
        Sample(Step("tf"), 60),
        Sample(ecm_step(20), 60, level=20),
        Sample(Step("siqs"), 60),
        Sample(Step("nfs_cado"), 60),
    ]


def test_a_first_run_of_a_final_method_is_bounded_by_its_rough_time() -> None:
    """Test that a final method's first run takes at most PROBE_SAFETY times its rough time, and only starts in time."""
    sim = simulation(cado=True)
    assessment = sim.assessment(sim.setup(60, 70, ["siqs", "nfs_cado"]))
    probes = {x.sample.step.method: x for x in assessment.candidates if x.kind == "probe"}
    cado = probes["nfs_cado"]

    assert cado.sample == Sample(Step("nfs_cado"), 60)
    assert cado.longest == pytest.approx(PROBE_SAFETY * cast("float", cado.wall))

    planner = Planner(assessment)
    started: list[Sample] = []
    time_left = 0.9 * cast("float", cado.longest)

    while (choice := planner.next_run(started, time_left=time_left)) is not None and choice.kind == "probe":
        started.append(choice.sample)

    assert Sample(Step("siqs"), 60) in started
    assert cado.sample not in started


def test_a_run_being_made_counts_as_made() -> None:
    """Test that a second run of the same thing is worth less while the first is being made."""
    sim = simulation()
    setup = sim.setup(60, 64, ["siqs"])
    _ = sim.tune(sim.setup(60, 60, ["siqs"]))
    planner = Planner(sim.assessment(setup))
    first = planner.next_run()

    assert first is not None

    informs = planner.informs(first.sample)

    assert planner.state([first.sample]).gain(informs) < planner.state().gain(informs)


def anew(chosen: Callable[..., Candidate | None]) -> Callable[..., Candidate | None]:
    """Make a planner's next_run choose as one working everything out anew, keeping nothing between calls.

    Returns:
        Callable[..., Candidate | None]: The next_run.
    """

    def next_run(self: Planner, in_flight: Sequence[Sample] = (), time_left: float | None = None) -> Candidate | None:
        fresh = Planner(self.assessment)
        fresh._blocked = self._blocked
        return chosen(fresh, in_flight, time_left)

    return next_run


def test_the_planner_chooses_the_runs_working_everything_out_anew_would(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the terms and gains the planner keeps between calls give the very runs it would choose without them.

    At every call, its terms are those the runs being made leave, worked out anew, to the last bit, and each gain it
    kept is the one worked out from them, and the whole schedule, refits included, is the same.
    """
    chosen = Planner.next_run
    checked = 0

    def checking(self: Planner, in_flight: Sequence[Sample] = (), time_left: float | None = None) -> Candidate | None:
        nonlocal checked
        choice = chosen(self, in_flight, time_left)

        assert choice == anew(chosen)(self, in_flight, time_left)

        if (kept := self._state) is not None and self._counted == list(in_flight):
            state = self.state(in_flight)

            assert (kept.half_width, kept.dof, kept.known) == (state.half_width, state.dof, state.known)
            assert (kept._unknown, kept._spread) == (state._unknown, state._spread)

            for sample, gain in self._gains.items():
                assert gain == state.gain(self.informs(sample), share=self.usable(sample))
                checked += 1

        return choice

    def tune(next_run: Callable[..., Candidate | None]) -> list[Scheduled]:
        with monkeypatch.context() as patch:
            patch.setattr(Planner, "next_run", next_run)
            sim = simulation()
            _ = sim.tune(sim.setup(60, 61, ["tf", "ecm", "siqs"]), refit_every=4)
            runs, _ = sim.tune(sim.setup(60, 62, ["tf", "rho", "ecm", "siqs"], 0.05), refit_every=3)

        return runs

    runs = tune(checking)

    assert checked > 500
    assert len(runs) > 5
    assert runs == tune(anew(chosen))


def test_a_forecast_is_the_schedule_working_everything_out_anew_gives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a forecast, with no refit, makes the very runs a planner keeping nothing between calls would."""
    sim = simulation(cado=True)
    _ = sim.tune(sim.setup(60, 62, ["tf", "ecm", "siqs"]), refit_every=4)
    assessment = sim.assessment(sim.setup(60, 68, ["tf", "rho", "pm1", "ecm", "siqs"]))
    forecast = simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0)

    monkeypatch.setattr(Planner, "next_run", anew(Planner.next_run))

    assert len(forecast) > 10
    assert simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0) == forecast


def test_a_forecast_of_final_methods_on_several_threads_is_the_schedule_working_everything_out_anew_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a forecast whose final method runs on several threads, its serial share in its terms, is the same."""
    sim = simulation(job_limit=7.0, threads=4)
    _ = sim.tune(sim.setup(60, 62, ["siqs"]))
    assessment = sim.assessment(sim.setup(60, 70, ["siqs"]))
    variance4 = _Moments._variance4
    shared: list[float] = []

    def counting(self: _Moments) -> float:
        shared.append(self.point)
        return variance4(self)

    monkeypatch.setattr(_Moments, "_variance4", counting)
    forecast = simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0)

    assert any(x.threads > 1 for x in assessment.terms)
    assert any(x.candidate.sample.threads > 1 for x in forecast)
    assert any(x != 0 for x in shared)

    monkeypatch.setattr(Planner, "next_run", anew(Planner.next_run))

    assert len(forecast) > 10
    assert simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0) == forecast


def test_a_planner_given_other_runs_works_its_terms_out_anew() -> None:
    """Test that runs given in another order, or fewer, than before give the terms those runs leave, not those kept."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 61, ["ecm", "siqs"]), refit_every=4)
    assessment = sim.assessment(sim.setup(60, 64, ["ecm", "siqs"]))
    planner = Planner(assessment)
    started: list[Sample] = []

    while len(started) < 6 and (choice := planner.next_run(started)) is not None:
        started.append(choice.sample)

    for in_flight in (started[::-1], started[2:], started[:3], started):
        assert planner.next_run(in_flight) == Planner(assessment).next_run(in_flight)
        assert cast("PlanState", planner._state).half_width == planner.state(in_flight).half_width


def noisy_run(rng: random.Random, step: Step, digits: int, threads: int = 1, scale: float = 1.0) -> CostRun:
    """Make a run of a final method at a size on some threads, its cost the true cost's with a multiple of its noise.

    Returns:
        CostRun: The run.
    """
    noise = math.exp(rng.gauss(0, scale * noise_sd(step.method)))
    cost = true_cost(step, digits) * (1 + SERIAL_SHARE * (threads - 1)) * noise

    return CostRun(step, digits, (digits - 0.5) * math.log(10), None, cost, threads=threads)


@pytest.mark.parametrize(
    ("runs", "scale", "tolerance"), [(1, 1.0, 0.1), (2, 1.0, 0.1), (5, 1.0, 0.1), (2, 1 / 3, 0.15), (2, 2.0, 0.15)]
)
def test_runs_on_a_final_methods_threads_narrow_it_as_a_refit_does(runs: int, scale: float, tolerance: float) -> None:
    """Test that runs on the threads a final method is costed on narrow its term as refitting with them does.

    Its runs near the size were on one thread, so its cost on four is uncertain mostly by its serial share, which the
    first runs on four pin down by their wall times, their CPU time unknown. The half-width predicted is within 10% of
    the mean of refits on noisy runs, and within 15% where the runs are three times quieter or twice as noisy as the
    method's runs are taken to be, which the fit weighs the share's prior against.
    """
    step = Step("nfs_cado")
    config = make_config(max_threads=4, max_job_duration=300.0, use_nfs_cado=True, cado_nfs_path="cado-nfs.py")
    predicted: list[float] = []
    refitted: list[float] = []

    for seed in range(5):
        rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
        before = [noisy_run(rng, step, d, scale=scale) for d in range(95, 106) for _ in range(2)]
        model = FactoringModel(config, CostSource.from_runs(before), job_limit=config.job_limit)
        assessment = assess(model, Setup(100, 100, frozenset({step.method}), 4))
        i, term = next((i, x) for i, x in enumerate(assessment.terms) if x.step == step)
        informs = [(*x[:4], 0.0) for j, x in Planner(assessment).informs(Sample(step, 100, 4)) if j == i]
        predicted.append(PlanState(assessment).narrowed(i, informs * runs)[0])
        fit = CostFit.fit(step, [*before, *(noisy_run(rng, step, 100, 4, scale) for _ in range(runs))])
        estimate = None if fit is None else fit.estimate(100, threads=4)

        assert estimate is not None
        assert term.threads == 4
        assert term.half_width > 1.5 * predicted[-1]

        refitted.append(estimate.half_width)

    assert sum(predicted) == pytest.approx(sum(refitted), rel=tolerance)


@pytest.mark.parametrize("before_threads", [1, 2])
@pytest.mark.parametrize("runs", [1, 2, 5])
def test_runs_whose_cpu_time_shows_the_serial_share_narrow_a_term_as_a_refit_does(
    runs: int, before_threads: int
) -> None:
    """Test that runs of SIQS on its job's threads, whose CPU time shows the share, narrow its term as refitting does.

    Each observes the share as well as its cost, so the first pins it down further than it would by its wall time
    alone. The runs before may be on one thread, or half of them on two, whose CPU time has already shown the share.
    The half-width predicted is within 10% of the mean of refits on noisy runs.
    """
    step = Step("siqs")
    config = make_config(max_threads=4, max_job_duration=15.0)
    predicted: list[float] = []
    blind: list[float] = []
    refitted: list[float] = []

    for seed in range(5):
        rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
        before = [
            dataclasses.replace(noisy_run(rng, step, d, t), cpu_use=simulated_cpu_use(rng, step, t) if t > 1 else None)
            for d in range(75, 86)
            for t in (1, before_threads)
        ]
        model = FactoringModel(config, CostSource.from_runs(before), job_limit=config.job_limit)
        assessment = assess(model, Setup(80, 80, frozenset({step.method}), 4))
        i, term = next((i, x) for i, x in enumerate(assessment.terms) if x.step == step)
        informs = [x for j, x in Planner(assessment).informs(Sample(step, 80, 4)) if j == i]
        predicted.append(PlanState(assessment).narrowed(i, informs * runs)[0])
        blind.append(PlanState(assessment).narrowed(i, [(*x[:4], 0.0) for x in informs] * runs)[0])
        made = [
            dataclasses.replace(noisy_run(rng, step, 80, 4), cpu_use=simulated_cpu_use(rng, step, 4))
            for _ in range(runs)
        ]
        fit = CostFit.fit(step, [*before, *made])
        estimate = None if fit is None else fit.estimate(80, threads=4)

        assert estimate is not None
        assert term.threads == 4
        assert all(x[4] > 0 for x in informs)
        assert any(run[4] > 0 for run, _ in term.window) == (before_threads > 1)

        refitted.append(estimate.half_width)

    assert sum(predicted) == pytest.approx(sum(refitted), rel=0.1)
    assert sum(predicted) < (0.8 if before_threads == 1 else 1.0) * sum(blind)


def test_the_serial_share_plays_no_part_where_no_run_nor_the_estimate_is_on_several_threads() -> None:
    """Test that a fit's variance with the serial share is the one without it where every run is on one thread.

    Where runs on one thread count alone can't tell the share from the cost, its prior decides, and with none, nothing
    does, so the variance is infinite.
    """
    window = [((1.0, -1.0, 0.0, 0.0, 0.0), 1.0), ((0.5, 2.0, 0.0, 0.0, 0.0), 1.0), ((1.0, 0.0, 0.0, 0.0, 0.0), 1.0)]
    moments = _Moments(window, (0.5, 1.0), serial_precision=2.0)

    assert moments._variance4() == pytest.approx(moments._variance3())
    assert moments.variance() == moments._variance3()
    assert _Moments([((1.0, 0.0, 0.0, 1.0, 0.0), 1.0)], (0.0, 0.0), point=1.0).variance() == math.inf
    assert (
        _Moments([((1.0, 0.0, 0.0, 1.0, 0.0), 1.0)], (1.0, 1.0), point=1.0, serial_precision=1.0).variance() < math.inf
    )
    assert _Moments((), (1.0, 1.0), point=1.0, serial_precision=1.0).variance() == math.inf


def test_a_terms_window_takes_runs_alike_together_as_each_run() -> None:
    """Test that a term's window, with the runs of one size, B1 and threads together, sums as one of each run does.

    Its runs whose CPU time observes the serial share are kept apart from those whose doesn't.
    """
    rng = random.Random(4)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    siqs = Step("siqs")
    made = [
        dataclasses.replace(
            noisy_run(rng, siqs, d, t),
            cpu_use=simulated_cpu_use(rng, siqs, t) if t > 1 and rng.random() < 0.7 else None,
        )
        for d in range(76, 85)
        for t in (1, 4, 4, 4)
    ]
    model = FactoringModel(make_config(max_threads=8), CostSource.from_runs([*realistic_runs() * 3, *made]))
    assessor = _Assessor(model, realistic_setup(60, 80))
    siqs_fit = model.fits[siqs]
    ecm = assessor.ecm

    assert isinstance(siqs_fit, CostFit)
    assert ecm is not None

    def each(
        step: Step, digits: int, serial: float, noise: float
    ) -> list[tuple[tuple[float, float, float, float, float], float]]:
        if step.method == "ecm" and step.b1 is not None:
            engines = ecm.engines_near(step.b1, digits)

            assert engines is not None

            runs = ecm.pairs[engines]
            index, weights = runs.near(math.log(step.b1), digits, NEAR_DIGITS)
            log_b1s = cast("list[float]", runs.log_b1.tolist())

            return [
                ((w, runs.digits[i] - digits, log_b1s[i] - math.log(step.b1), 0.0, 0.0), 1.0)
                for i, w in zip(cast("list[int]", index.tolist()), cast("list[float]", weights.tolist()), strict=True)
            ]

        precision = share_observation_precision(noise, CPU_SERIAL_SD)

        return [
            (
                (
                    _tricube(run.digits - digits, NEAR_DIGITS + 1),
                    run.digits - digits,
                    0.0,
                    log_overhead_slope(serial, run.threads),
                    precision if run.threads > 1 and run.cpu_use is not None else 0.0,
                ),
                1.0,
            )
            for run in siqs_fit.runs
            if abs(run.digits - digits) <= NEAR_DIGITS
        ]

    for step, digits in ((siqs, 80), (siqs, 78), (ecm_step(ECM_MIN_LEVEL), 60), (ecm_step(20), 70)):
        window = assessor.window(step, digits, 0.1, 0.05)
        single = each(step, digits, 0.05, 0.1)
        grouped, alone = _Moments(window, (1.0, 1.0)), _Moments(single, (1.0, 1.0))

        assert len(window) < len(single)
        assert sum(count for _, count in window) == pytest.approx(len(single))
        assert grouped.a == pytest.approx(alone.a, rel=1e-9, abs=1e-12)
        assert grouped.b == pytest.approx(alone.b, rel=1e-9, abs=1e-12)


def stopped_run(step: Step, digits: int) -> CostRun:
    """Make a tuning run of a step at a size that found the factor and stopped early.

    Returns:
        CostRun: The run.
    """
    units = ECM_CURVES[15][0] if step.method == "ecm" else 1

    return CostRun(step, digits, (digits - 0.5) * math.log(10), None, 0.01, units, stopped=True, tuning=True)


def test_a_step_whose_runs_mostly_find_the_factor_is_out_of_reach_there_and_below() -> None:
    """Test that a pretest isn't run at or below a size where most of its runs found the factor."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 62, ["siqs"]), refit_every=6)
    sim.runs += [dataclasses.replace(stopped_run(Step("rho"), 60), stopped=False)]
    sim.runs += [stopped_run(Step("rho"), 62)] * REACH_RUNS
    assessment = sim.assessment(sim.setup(60, 66, ["rho", "siqs"]))
    rho = [x.sample.digits for x in assessment.candidates if x.sample.step == Step("rho")]

    assert rho
    assert min(rho) == 63
    assert all(x.digits > 62 for x in assessment.terms if x.step == Step("rho"))


def test_a_level_of_ecm_is_out_of_reach_wherever_a_lower_level_is() -> None:
    """Test that once a level of ECM mostly finds the factor at a size, no higher level is run there or below."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 61, ["ecm", "siqs"]), refit_every=4)
    sim.runs += [stopped_run(ecm_step(15), 62)] * REACH_RUNS
    assessment = sim.assessment(sim.setup(60, 64, ["ecm", "siqs"]))
    levels = [x for x in assessment.candidates if x.sample.level is not None and x.sample.level >= 15]

    assert levels
    assert all(x.sample.digits > 62 for x in levels)


def rho_finds_the_factor_up_to_63_digits(step: Step, digits: int) -> float:
    """Give the chance a run finds a balanced semiprime's factor: rho's at 63 digits or below, every time.

    Returns:
        float: The chance.
    """
    return 1.0 if step == Step("rho") and digits <= 63 else 0.0


def test_a_run_likely_to_find_the_factor_counts_as_the_share_of_a_run_it_is_usable() -> None:
    """Test that a run of a step whose runs there found the factor is worth only the chance it goes in full.

    Theory gives rho next to no chance of finding a factor of 30 digits, but its two tuning runs at 60 digits each
    found one, so a run there is usable with a chance of about a third, one a digit away with more, and SIQS's always
    are; production's runs, on composites that aren't balanced, don't count. A run chosen or being made narrows its
    terms as that share of a run.
    """
    sim = simulation()
    _ = sim.tune(sim.setup(60, 62, ["siqs"]), refit_every=6)
    setup = sim.setup(60, 64, ["rho", "siqs"])
    production = dataclasses.replace(stopped_run(Step("rho"), 61), tuning=False)
    sim.runs += [stopped_run(Step("rho"), 60)] * 2 + [production] * 5
    model = sim.model()

    assert model.usable(Step("rho"), 60) == pytest.approx(1 / 3, rel=1e-3)
    assert model.usable(Step("rho"), 60) < model.usable(Step("rho"), 61) < model.usable(Step("rho"), 63)
    assert model.usable(Step("siqs"), 60) == pytest.approx(1.0)

    assessment = sim.assessment(setup)
    sample = Sample(Step("siqs"), 63)
    planner = Planner(dataclasses.replace(assessment, usable={(sample.step, sample.digits): 1 / 3}))
    i, run = next((i, run) for i, run in planner.informs(sample) if run[1] == 0)
    state = planner.state()

    assert state.narrowed(i, [run], 1 / 3)[0] > state.narrowed(i, [run])[0]
    assert planner.state([sample]).half_width[i] == state.narrowed(i, [run], 1 / 3)[0]
    assert state.gain(planner.informs(sample), share=1 / 3) < state.gain(planner.informs(sample))


def test_a_step_that_finds_the_factor_is_seldom_run_where_it_does_and_needs_no_cost_there() -> None:
    """Test that runs that would find the factor are seldom made, and the sizes where they do settle without them.

    Rho finds the factor at 63 digits and below, so its cost can't be measured there, and its runs there are made only
    until they show it, a few: its terms there go, and the model costs it as at the smallest size it has usable runs
    at, rather than defer to the built-in policy. Widening the range downward then makes no run of it below, the model
    sharing that rule.
    """
    sim = Simulation(make_config(max_threads=8), found=rho_finds_the_factor_up_to_63_digits)
    methods = ["tf", "rho", "pm1", "ecm", "siqs"]
    runs, assessment = sim.tune(sim.setup(60, 66, methods), refit_every=6)
    model = sim.model()
    below = [x for x in of(runs, "rho") if x.candidate.sample.digits <= 63]

    assert assessment.settled
    assert len(below) <= 3 * REACH_RUNS
    assert len(of(runs, "rho")) > len(below)
    assert not any(x.step == Step("rho") and x.digits <= 61 for x in assessment.terms)

    for digits in range(60, 67):
        assert model.fresh_plan(digits).lacking == ()
        assert model.stage_estimate(STAGES[1], digits) is not None

    runs, assessment = sim.tune(sim.setup(56, 66, methods), refit_every=6)
    model = sim.model()

    assert assessment.settled
    assert not of(runs, "rho")
    assert all(model.fresh_plan(digits).lacking == () for digits in range(56, 67))


def test_a_negligible_term_with_no_estimate_settles_and_a_needed_one_doesnt() -> None:
    """Test that a term with no estimate keeps its size from settling only if it may matter or the model needs it.

    One whose share times MAX_HALF_WIDTH is within a tenth of the precision counts at MAX_HALF_WIDTH, as if known that
    roughly; one the model needs counts at least the precision, so that a run for it is chosen.
    """
    setup = Setup(60, 60, frozenset({"tf", "ecm"}), 4)
    known = Term(60, Step("tf"), "TF", 0.9, 0.01, 10.0, known=True, cost=1.0, window=(((1.0, 0, 0.0, 0.0, 0.0), 10.0),))
    step = ecm_step(ECM_MIN_LEVEL)
    tiny = Term(60, step, f"ECM t{ECM_MIN_LEVEL} (the next level)", 1e-7, MAX_HALF_WIDTH, 1.0, known=False, cost=0.1)
    outline = SizeSummary(60, ("TF",), 0, "siqs", 1, 1, 1.0, 0.0, ())
    candidates = (Candidate(Sample(step, 60, level=ECM_MIN_LEVEL), "run", 0.1, 0.1),)

    for needed in (False, True):
        terms = (known, dataclasses.replace(tiny, needed=needed))
        summary = _summary(setup, terms, outline)
        assessment = Assessment(setup, terms, candidates, (summary,))

        assert summary.settled != needed
        assert (PlanState(assessment).excess(60) > 0) == needed
        assert (Planner(assessment).next_run() is not None) == needed


def test_a_known_estimate_with_no_runs_near_is_narrowed_by_a_run_not_widened() -> None:
    """Test that a run informing a term whose estimate has no runs near in its fit narrows it rather than widens it.

    Such was a level of ECM whose cost was mostly YAFU's start-up's, when that was a step of its own with no runs near:
    a first run of it there added to what the estimate knew. Taken as the only thing known, it made the term wider, so
    that no run was ever chosen for it, and the size, never settling, drew cheap runs of other steps without end.
    """
    setup = Setup(60, 60, frozenset({"ecm"}), 4)
    term = Term(60, ecm_step(15), "ECM t15", 0.5, 0.2, 5.0, known=True, cost=1.0, noise=0.05)
    assessment = Assessment(setup, (term,), (), ())
    state = PlanState(assessment)
    narrowed = [state.narrowed(0, [(1.0, 0, 0.0, 0.0, 0.0)] * n)[0] for n in (1, 2, 8)]

    assert narrowed[0] < 0.2
    assert narrowed[0] > narrowed[1] > narrowed[2]


def test_a_term_no_run_narrows_counts_for_nothing_in_choosing_runs_but_keeps_its_size_unsettled() -> None:
    """Test that a term no run tuning may make narrows neither draws runs for its size's other terms nor stops them.

    A cheap run of trial factoring would narrow its own term a little, for ever, but never settle the size, which the
    term no run narrows keeps beyond the precision alone: it is run only while its own term is beyond the precision, as
    runs of a size's other terms may yet end what keeps that term from being measured, and the size is reported as kept
    by that term.
    """
    setup = Setup(60, 60, frozenset({"tf", "siqs"}), 4)
    siqs = Term(60, Step("siqs"), "SIQS", 0.5, 0.5, 5.0, known=True, cost=1.0, role="final")
    candidates = (Candidate(Sample(Step("tf"), 60), "run", 0.01, 0.01),)
    outline = SizeSummary(60, ("TF",), 0, "siqs", 1, 1, 1.0, 0.0, ())

    for half_width, chosen in ((0.05, False), (0.4, True)):
        window = (((1.0, 0, 0.0, 0.0, 0.0), 5.0),)
        tf = Term(60, Step("tf"), "TF", 0.5, half_width, 5.0, known=True, cost=0.01, window=window)
        terms = (tf, siqs)
        stuck = _stuck(terms, candidates)
        (blocked,) = _unmeasurable(setup, terms, [_summary(setup, terms, outline)], stuck)

        assert stuck == {1}
        assert (Planner(Assessment(setup, terms, candidates, (blocked,), stuck=stuck)).next_run() is not None) == chosen
        assert Unsettled("unmeasurable", "SIQS") in blocked.reasons
        assert "SIQS can't be measured" in {short_reasons(x)[0] for x in blocked.reasons}


def test_a_known_term_no_run_narrows_is_no_reason_where_it_keeps_its_size_within_the_precision() -> None:
    """Test that a known term no run narrows isn't named as unmeasurable at a size it doesn't keep from settling.

    The size is unsettled by SIQS, which has no estimate, while trial factoring's part, though over NEGLIGIBLE_SHARE of
    the precision, leaves the spread within it.
    """
    setup = Setup(60, 60, frozenset({"tf", "siqs"}), 4)
    window = (((1.0, 0, 0.0, 0.0, 0.0), 5.0),)
    tf = Term(60, Step("tf"), "TF", 0.5, 0.05, 5.0, known=True, cost=0.01, window=window)
    siqs = Term(60, Step("siqs"), "SIQS", 0.5, MAX_HALF_WIDTH, 1.0, known=False, role="final")
    terms = (tf, siqs)
    outline = SizeSummary(60, ("TF",), 0, "siqs", 1, 1, 1.0, 0.0, ())
    stuck = _stuck(terms, ())
    (blocked,) = _unmeasurable(setup, terms, [_summary(setup, terms, outline)], stuck)

    assert stuck == {0, 1}
    assert NEGLIGIBLE_SHARE * setup.log_precision < tf.weight * tf.half_width < setup.log_precision
    assert not blocked.settled
    assert [x.step for x in blocked.reasons if x.kind == "unmeasurable"] == ["SIQS"]
    assert all(x.step != "TF" for x in blocked.reasons)


def test_a_sample_is_chosen_no_more_often_than_its_terms_need_before_a_refit() -> None:
    """Test that a forecast, with no refit, makes no run more often than its own terms are found to need."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 61, ["tf", "siqs"]), refit_every=4)
    assessment = sim.assessment(sim.setup(60, 66, ["tf", "siqs"], precision=0.02))
    planner = Planner(assessment)
    counts = Counter(x.candidate.sample for x in simulate(assessment, cpus=4, duration=lambda x: x.wall or 1.0))

    assert max(counts.values()) > 1
    assert all(count <= max(planner.need(sample), 1) for sample, count in counts.items())


def test_a_size_whose_cofactors_have_no_final_cost_says_so_and_draws_no_runs_for_it() -> None:
    """Test that where the model defers to the built-in policy as cofactors have no final cost, that is the reason.

    SIQS has runs only up to 30 digits and CADO-NFS at 85-100, so a 90-digit composite's cofactors up to 56 digits have
    no final method's cost. CADO-NFS, which has its estimate at 90 digits, isn't taken as lacking, and no run of it is
    made for what only runs of smaller sizes can measure.
    """
    runs = [run for run in realistic_runs() if run.step != Step("siqs") or run.digits <= 30]
    runs += [
        CostRun(Step("nfs_cado"), d, (d - 0.5) * math.log(10), None, 60 * math.exp(0.09 * (d - 90)))
        for d in range(85, 101)
        for _ in range(3)
    ]
    config = make_config(use_nfs_cado=True, cado_nfs_path="cado-nfs.py")
    model = FactoringModel(config, CostSource.from_runs(runs), job_limit=config.job_limit)
    fresh = model.fresh_plan(90)
    setup = Setup(90, 92, frozenset({"tf", "rho", "pm1", "ecm", "siqs", "nfs_cado"}), 8)
    assessment = assess(model, setup)
    planner = Planner(assessment)
    started: list[Sample] = []

    while len(started) < 12 and (choice := planner.next_run(started)) is not None:
        started.append(choice.sample)

    assert fresh.lacking == ()
    assert fresh.cofactors == model.cofactor_gap(90) == 56
    assert all(Unsettled("cofactors", "Cofactors", digits=56, effect="policy") in x.reasons for x in assessment.sizes)
    assert not any(x.needed for x in assessment.terms)
    assert all(x.step != Step("nfs_cado") for x in started)


def test_the_next_level_is_the_first_the_plans_rounded_curves_leave_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the next level of ECM is past any the plan's curves reach, as rounding may take them past its last."""
    model = FactoringModel(make_config(max_threads=8), CostSource.from_runs(realistic_runs()))
    level = ECM_MIN_LEVEL
    work = (EcmWork(b1=ECM_CURVES[level][1], curves=8 * math.ceil(ECM_CURVES[level][0] / 8) * 2),)
    plan = FreshPlan((PlannedStage(FIRST_ECM_STAGE, 0.0, work[0].curves),), "siqs", 1.0, ecm_work=work)
    monkeypatch.setattr(model, "fresh_plan", Mock(return_value=plan), raising=True)

    assessment = assess(model, Setup(60, 60, frozenset({"tf", "rho", "pm1", "ecm", "siqs"}), 8))

    assert ecm_level_reached(work) > level
    assert [x.label for x in assessment.terms if "next level" in x.label] == [
        f"ECM t{ecm_level_reached(work) + 1} (the next level)"
    ]


def test_a_run_that_may_not_be_usable_gives_a_term_with_no_estimate_one_only_with_that_chance() -> None:
    """Test that a run likely to find the factor gains a term with no estimate only its chance of giving it one."""
    setup = Setup(60, 60, frozenset({"rho", "siqs"}), 4)
    run = (1.0, 0, 0.0, 0.0, 0.0)

    for weight, needed in ((0.3, False), (0.01, True)):
        term = Term(60, Step("rho"), "Rho", weight, MAX_HALF_WIDTH, 1.0, known=False, cost=0.2, needed=needed)
        state = PlanState(Assessment(setup, (term,), (), ()))
        gains = [state.gain([(0, run)], share=share) for share in (1.0, 0.1, 0.001)]

        assert gains[0] > gains[1] > gains[2] > 0
        assert gains[2] < gains[0] / 100

        state.apply([(0, run)], share=0.5)

        assert state.found[0] == pytest.approx(0.5)
        assert state.excess(60) > 0


def test_a_step_tuning_has_an_estimate_for_but_the_model_lacks_is_unmeasurable_not_needed() -> None:
    """Test that a step the model lacks a cost for, though tuning has an estimate, gets a reason, not runs.

    So it is for a level of ECM the model plans with engines tuning's runs didn't have: more runs of tuning's own
    engines wouldn't give the model its cost.
    """
    sim = simulation()
    _ = sim.tune(sim.setup(60, 61, ["tf", "ecm", "siqs"]), refit_every=4)
    model = sim.model()
    setup = sim.setup(60, 61, ["tf", "ecm", "siqs"])
    assessor = _Assessor(model, setup)
    step = ecm_step(ECM_MIN_LEVEL)
    term = Term(
        60, step, f"ECM t{ECM_MIN_LEVEL}", 0.1, 0.2, 5.0, known=True, cost=0.1, window=(((1.0, 0, 0.0, 0.0, 0.0), 5.0),)
    )
    terms = [term]
    plan = dataclasses.replace(model.fresh_plan(60), lacking=(step,))
    reasons = _needed(assessor, plan, 60, terms)

    assert terms == [term]
    assert [x.kind for x in reasons] == ["unmeasurable"]
    assert (reasons[0].detail, reasons[0].effect) == ("engines", "policy")


def test_a_level_of_ecm_runs_a_batch_of_its_curves() -> None:
    """Test that a run of a level of ECM asks for its curves, up to a small or large batch, and another step for one."""
    level = ECM_MIN_LEVEL
    assert Sample(ecm_step(level), 60, level=level).curves == ECM_BATCH_CURVES
    assert Sample(ecm_step(level), 60, level=level, large=True).curves == ECM_CURVES[level][0] < ECM_LARGE_BATCH_CURVES
    assert Sample(ecm_step(30), 60, level=30).curves == ecm_batches(30)[0] == ECM_BATCH_CURVES
    assert Sample(ecm_step(30), 60, level=30, large=True).curves == ecm_batches(30)[1] == ECM_LARGE_BATCH_CURVES
    assert ECM_CURVES[30][0] > ECM_LARGE_BATCH_CURVES
    assert Sample(Step("rho"), 60).curves == 1


def test_a_level_of_ecm_balances_its_small_and_large_batches_near_a_size() -> None:
    """Test that a level's next run is a large batch only where its B1 has fewer of them near the size than small.

    Runs of more curves than a small batch count as large, and runs farther than NEAR_DIGITS, or of another B1, not at
    all.
    """
    curves, b1 = ECM_CURVES[30]
    base = [x for x in realistic_runs() if x.step.b1 != b1]
    config = make_config(max_threads=8)

    def large(*runs: tuple[int, int]) -> bool:
        made = [
            CostRun(Step("ecm", b1), digits, log_n(digits), None, 1.0, units, engines=AVX) for digits, units in runs
        ]
        model = FactoringModel(config, CostSource.from_runs([*base, *made]), job_limit=config.job_limit)

        return _Assessor(model, realistic_setup(80, 80)).ecm_sample(30, 80).large

    assert not large()
    assert large((80, ECM_BATCH_CURVES))
    assert not large((80, ECM_BATCH_CURVES), (82, ECM_LARGE_BATCH_CURVES))
    assert not large((80, ECM_BATCH_CURVES), (76, curves))
    assert large((80, ECM_BATCH_CURVES), (80 + NEAR_DIGITS + 1, ECM_LARGE_BATCH_CURVES))


def test_samples_describe_their_runs() -> None:
    """Test that a run is described with its level of ECM, and its threads where there are several."""
    assert str(Sample(Step("siqs"), 90, 4)) == "SIQS at 90 digits on 4 threads"
    assert str(Sample(ecm_step(25), 70, level=25)) == f"ECM t25 (8 curves of B1 = {ECM_CURVES[25][1]}) at 70 digits"
    assert (
        str(Sample(ecm_step(25), 70, level=25, check_curves=43))
        == f"ECM t25 check (43 curves of B1 = {ECM_CURVES[25][1]}) at 70 digits"
    )


#
# Checks of ECM's estimates
#


@functools.cache
def realistic_model(*, up_to: int | None = None) -> FactoringModel:
    """Build production's model from realistic runs of every step (test_model.realistic_runs), on eight CPUs.

    Args:
        up_to: The largest size whose runs of ECM's curves are kept, if not all.

    Returns:
        FactoringModel: The model.
    """
    runs = [x for x in realistic_runs() if up_to is None or x.step.b1 is None or x.digits <= up_to]
    config = make_config(max_threads=8)

    return FactoringModel(config, CostSource.from_runs(runs), job_limit=config.job_limit)


def realistic_setup(
    min_digits: int, max_digits: int, methods: Sequence[str] = ("tf", "rho", "pm1", "ecm", "siqs")
) -> Setup:
    """Give a setup on eight CPUs.

    Returns:
        Setup: The setup.
    """
    return Setup(min_digits, max_digits, frozenset(methods), 8)


def checks(assessment: Assessment) -> list[Candidate]:
    """Give the checks of ECM's estimates an assessment has due.

    Returns:
        list[Candidate]: The checks.
    """
    return [x for x in assessment.candidates if x.kind == "check"]


def test_ecm_is_checked_once_a_b1_window_at_the_largest_size_whose_plan_runs_the_level() -> None:
    """Test that the levels checked are a window of B1 apart, from the highest planned down, at their largest sizes.

    A level whose run in production is no larger than a batch isn't checked, nor does it take a window, though at these
    sizes every level planned runs more than a batch.
    """
    model = realistic_model()
    setup = realistic_setup(90, 95)
    due = checks(assess(model, setup))
    planned: dict[int, tuple[int, int]] = {}

    for digits in setup.sizes:
        for stage in model.fresh_plan(digits).stages:
            if (level := STAGES[stage.stage].level) is not None:
                planned[level] = max(planned.get(level, (0, 0)), (digits, cast("int", stage.curves)))

    larger = [x for x in planned if check_curves(model, x, *planned[x]) is not None]
    levels = [cast("int", x.sample.level) for x in due]
    log_b1s = [math.log(ECM_CURVES[x][1]) for x in levels]

    assert len(levels) >= 2
    assert levels == sorted(levels, reverse=True)
    assert levels[0] == max(larger)
    assert all(abs(a - b) >= ECM_B1_WINDOW for a, b in itertools.combinations(log_b1s, 2))
    assert all(any(abs(math.log(ECM_CURVES[x][1]) - y) < ECM_B1_WINDOW for y in log_b1s) for x in larger)
    assert all(x.sample.digits == planned[cast("int", x.sample.level)][0] for x in due)
    assert all(
        x.sample.curves == check_curves(model, cast("int", x.sample.level), *planned[cast("int", x.sample.level)])
        for x in due
    )
    assert all(x.wall is not None for x in due)

    # --methods without ECM makes none.
    assert not checks(assess(model, realistic_setup(90, 95, ("tf", "rho", "pm1", "siqs"))))


def test_a_check_runs_a_whole_level_or_its_first_chunk_where_larger_than_a_batch() -> None:
    """Test that a check asks for the curves factortool would, only where more than a batch, as YAFU rounds both.

    Even the first level runs more curves than a batch, and a level divided into chunks runs its first, which may be
    a batch's curves where a curve takes long enough, and is then no larger.
    """
    model = realistic_model()

    assert check_curves(model, ECM_MIN_LEVEL, 80) == ECM_CURVES[ECM_MIN_LEVEL][0]
    assert check_curves(model, 20, 80) == ECM_CURVES[20][0]
    assert model.ecm_chunks(20, 80, ECM_CURVES[20][0]) == (ECM_CURVES[20][0],)
    assert (chunks := model.ecm_chunks(30, 80, ECM_CURVES[30][0]))[0] < ECM_CURVES[30][0]
    assert check_curves(model, 30, 80) == chunks[0]
    assert model.ecm_chunks(35, 80, ECM_CURVES[35][0])[0] == ecm_batches(35)[0]
    assert check_curves(model, 35, 80) is None


def test_a_check_is_due_once_its_level_has_an_estimate_and_until_one_is_made() -> None:
    """Test that a level with no estimate at its size isn't checked yet, though it keeps its window, until it has one.

    A check made at a size tuned keeps its window from being checked again.
    """
    model = realistic_model(up_to=80)
    setup = realistic_setup(70, 100)

    def due(planned: dict[int, int], model: FactoringModel = model) -> list[Sample]:
        assessor = _Assessor(model, setup)
        assessor.planned_levels = {level: (digits, ECM_CURVES[level][0]) for level, digits in planned.items()}
        return [x.sample for x in _checks(assessor)]

    assert due({30: 100}) == []
    assert due({30: 100, 28: 80}) == []
    assert [x.level for x in due({30: 80, 28: 80})] == [30]

    # With a check of the level made, the next level down a window of B1 away is checked.
    b1 = ECM_CURVES[30][1]
    made = CostRun(Step("ecm", b1), 80, log_n(80), None, 10.0, 40, threads=1, engines=AVX, tuning=True, ecm_check=True)
    checked = FactoringModel(make_config(max_threads=8), CostSource.from_runs([*realistic_runs(), made]))

    assert made.ecm_check
    assert [x.level for x in due({30: 80, 28: 80, 25: 80}, checked)] == [25]


def test_a_check_is_made_once_no_other_run_is_worth_making() -> None:
    """Test that a check is chosen last, once, while it fits the time left, and not again while it is being made."""
    setup = realistic_setup(60, 60, ("siqs", "ecm"))
    sample = Sample(ecm_step(25), 60, level=25, check_curves=43)
    check = Candidate(sample, "check", 10.0, 12.0)
    siqs = Term(
        60,
        Step("siqs"),
        "SIQS",
        1.0,
        0.5,
        5.0,
        known=True,
        cost=1.0,
        role="final",
        window=(((1.0, 0, 0, 0, 0.0), 1.0),),
    )
    run = Candidate(Sample(Step("siqs"), 60), "run", 1.0, 1.2)
    assessment = Assessment(setup, (siqs,), (check, run), ())

    assert Planner(assessment).next_run() == run
    assert Planner(dataclasses.replace(assessment, terms=())).next_run() == check
    assert Planner(dataclasses.replace(assessment, terms=())).next_run([sample]) is None
    assert Planner(dataclasses.replace(assessment, terms=())).next_run(time_left=11.0) is None


def test_no_check_is_made_while_the_runs_in_flight_have_only_used_up_the_assessment() -> None:
    """Test that a check waits while the assessment, with no runs in flight, still has a run worth making.

    The runs being made may do all it asks for, but the refit after them may ask for more, so until then nothing is
    chosen rather than the check.
    """
    setup = realistic_setup(60, 60, ("siqs", "ecm"))
    sample = Sample(ecm_step(25), 60, level=25, check_curves=43)
    check = Candidate(sample, "check", 10.0, 12.0)
    siqs = Term(
        60,
        Step("siqs"),
        "SIQS",
        1.0,
        0.5,
        5.0,
        known=True,
        cost=1.0,
        role="final",
        window=(((1.0, 0, 0, 0, 0.0), 1.0),),
    )
    run = Candidate(Sample(Step("siqs"), 60), "run", 1.0, 1.2)
    planner = Planner(Assessment(setup, (siqs,), (check, run), ()))
    in_flight = [run.sample] * planner.need(run.sample)

    assert planner._best_run(planner._count(in_flight), Counter(in_flight), lambda _: True) is None
    assert planner.next_run(in_flight) is None

    # A forecast, with no refit to come, counts the runs it lists as doing what they are for, and lists the check after.
    assert simulate(Assessment(setup, (siqs,), (check, run), ()), cpus=1, duration=lambda _: 1.0)[-1].candidate == check


def test_a_check_counts_toward_giving_up_on_no_term() -> None:
    """Test that the stall guard doesn't count a check as a run aimed at the terms it narrows, as it does a batch."""
    term = Term(60, ecm_step(25), "ECM t25", 1.0, 0.5, 5.0, known=True, cost=1.0)
    assessment = Assessment(realistic_setup(60, 60, ("ecm",)), (term,), (), ())
    guard = StallGuard()

    for _ in range(STALL_REFITS):
        guard.observe(assessment, assessment, [Sample(ecm_step(25), 60, level=25, check_curves=43)])

    assert not guard.blocked

    for _ in range(STALL_REFITS):
        guard.observe(assessment, assessment, [Sample(ecm_step(25), 60, level=25)])

    assert guard.blocked == {(60, "ECM t25")}


def test_a_check_likely_to_find_the_factor_is_not_made() -> None:
    """Test that a level isn't checked where its check is more likely than not to find the factor, by its own curves.

    A check's chance of being usable is that of its own curves, below a batch's.
    """
    model = realistic_model()
    setup = realistic_setup(50, 100)

    def due(planned: dict[int, int]) -> list[Candidate]:
        assessor = _Assessor(model, setup)
        assessor.planned_levels = {level: (digits, ECM_CURVES[level][0]) for level, digits in planned.items()}
        return _checks(assessor)

    assert 2 * model.ecm_found_chance(25, 50, ECM_CURVES[25][0]) > 1
    assert due({25: 50}) == []
    assert [x.sample.digits for x in due({25: 56})] == [56]
    assert (check := due({25: 56})[0]).usable == 1 - model.ecm_found_chance(25, 56, ECM_CURVES[25][0])
    assert check.usable < model.usable(ecm_step(25), 56)


def test_production_assessing_its_batch_makes_no_checks() -> None:
    """Test that production's assessment of its batch's sizes has no checks, which only tune makes."""
    setup = dataclasses.replace(realistic_setup(90, 95), only=frozenset({90, 95}))

    assert checks(assess(realistic_model(), realistic_setup(90, 95)))
    assert not checks(assess(realistic_model(), setup))


def test_a_check_is_not_counted_where_a_batch_finds_the_factor() -> None:
    """Test that a check isn't counted among the runs that show where ECM finds the factor, which are of batches.

    That holds however it ended, even having stopped after a batch's curves, and only runs marked as checks are.
    """
    b1 = ECM_CURVES[30][1]
    batch = CostRun(Step("ecm", b1), 80, log_n(80), None, 1.0, 8, stopped=True, engines=AVX, tuning=True)
    checks = [
        dataclasses.replace(batch, units=40, stopped=False, ecm_check=True),
        dataclasses.replace(batch, ecm_check=True),
    ]
    source = CostSource.from_runs([batch, *checks])

    assert source.made[Step("ecm", b1)] == {80: 1}
    assert source.split[Step("ecm", b1)] == {80: 1}
    assert not dataclasses.replace(batch, units=40, stopped=False).ecm_check


def test_tunes_checks_are_recorded_as_such(database: StateDatabase) -> None:
    """Test that a check of ECM is recorded as one, and read back so, and a run of the same curves that isn't isn't."""
    info = SessionInfo(backend="tune", factoring_mode="standard", yafu_version="1")
    runs = RunLog(database, start_session(database, info), tuning=True)
    b1 = ECM_CURVES[30][1]
    n = 10**79 + 1

    for check in (True, False):
        with logged_run(runs, "ecm", n, 1) as entry:
            entry.ecm_check = check
            entry.finish([n], 10.0, 10.0, EcmWork(b1=b1, curves=40))

    loaded = [x for x in load_cost_runs(database, Versions(cpu_model(), "1", None)) if x.tuning]

    assert [x.ecm_check for x in loaded] == [True, False]


def test_a_forecast_lists_the_checks_tuning_would_make(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that --plan lists the checks of ECM's estimates, and says what they are."""
    assessment = assess(realistic_model(), realistic_setup(70, 80))
    print_forecast(assessment, 8, None)
    output = flat(capsys.readouterr().out)

    assert all(str(x.sample) in output for x in checks(assessment))
    assert "check: a run of a level of ECM as factortool makes it" in output


def test_a_check_is_judged_against_the_estimate_of_the_runs_but_the_checks() -> None:
    """Test that each check made at a size tuned is compared with what the other runs predict of its run.

    The estimate leaves the checks out, so it is the batches' alone, and a check within its run interval is judged so,
    and one outside it not.
    """
    runs = realistic_runs()
    batches = cast("EcmLevelFit", realistic_model().fits[ecm_step(30)]).ecm
    made: list[CostRun] = []

    for level, digits, scale in ((30, 80, 1.0), (25, 75, 1.5), (25, 110, 1.0)):
        curves, b1 = ECM_CURVES[level]
        estimate = batches.estimate(b1, curves, digits, AVX, log_n=log_n(digits))
        assert estimate is not None
        cost = estimate.total.cost * scale
        made.append(
            CostRun(
                Step("ecm", b1), digits, log_n(digits), None, cost, curves, engines=AVX, tuning=True, ecm_check=True
            )
        )

    results = check_results([*runs, *made], realistic_setup(70, 90))

    assert [(x.level, x.digits) for x in results] == [(30, 80), (25, 75)]
    assert [x.within for x in results] == [True, False]
    assert [x.ratio for x in results] == pytest.approx([1.0, 1.5], rel=1e-9)
    assert all(x.curves == ECM_CURVES[cast("int", x.level)][0] for x in results)
    assert not check_results(runs, realistic_setup(70, 90))


def check_result(level: int, actual: float, estimate: float | None = 10.0, b1: int | None = None) -> CheckResult:
    """Build a check of a level at 80 digits, with a run interval of 20% either side of its estimate.

    Returns:
        CheckResult: The check.
    """
    interval = None if estimate is None else (estimate / 1.2, estimate * 1.2)

    return CheckResult(b1 or ECM_CURVES[level][1], 80, ECM_CURVES[level][0], actual, estimate, interval)


def test_the_report_compares_each_check_with_its_estimate(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the report lists each check beside its estimate and interval, and says what a miss means."""
    print_checks((check_result(30, 10.5), check_result(25, 15.0)), width=200)
    output = flat(capsys.readouterr().out)

    assert "Checks of ECM" in output
    assert "Level B1 Digits Curves Estimate Interval Actual Ratio Within" in output
    assert f"t30 {ECM_CURVES[30][1]} 80 {ECM_CURVES[30][0]} 10.0 8.33\u201312.0 10.5 1.05 yes" in output
    assert "t25" in output
    assert "1.50 no" in output
    assert "The check of t25 lies outside its interval" in output

    print_checks((check_result(30, 10.5),), width=200)
    output = flat(capsys.readouterr().out)

    assert "Every check lies within its interval" in output

    print_checks((check_result(30, 10.5, None), check_result(25, 15.0)), width=200)
    output = flat(capsys.readouterr().out)

    assert f"t30 {ECM_CURVES[30][1]} 80 {ECM_CURVES[30][0]} - - 10.5 - -" in output
    assert "A check with no estimate (-)" in output

    print_checks(())

    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    ("actuals", "expected"),
    [
        ((15.0,), "The check of t25 lies outside its interval. About 1 check in 20 does by chance, so this may mean"),
        ((15.0, 15.0), "The checks of t30, t25 lie outside their intervals, all above their estimates."),
        ((5.0, 5.0), "all below their estimates. About 1 check in 20 does by chance, but several on the same side"),
        ((15.0, 5.0), "The checks of t30, t25 lie outside their intervals, some above their estimates and some below."),
    ],
)
def test_the_report_says_what_checks_outside_their_intervals_may_mean(
    actuals: tuple[float, ...], expected: str
) -> None:
    """Test that a miss may be chance, as 1 in 20 is, and several on one side more likely mean the costs are off."""
    levels = (25,) if len(actuals) == 1 else (30, 25)
    text = explain_checks(list(map(check_result, levels, actuals, strict=True)))

    assert expected in text
    assert "About 1 check in 20" in text
    assert ("too low" in text) == (actuals == (15.0, 15.0))
    assert ("too high" in text) == (actuals == (5.0, 5.0))


def test_a_check_off_the_schedule_is_named_by_its_b1(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a check whose B1 is no level of the schedule, as an older schedule's, is named by its B1."""
    check = check_result(30, 15.0, b1=12345)
    print_checks((check,), width=200)
    output = flat(capsys.readouterr().out)

    assert check.level is None
    assert f"- 12345 80 {ECM_CURVES[30][0]} 10.0 8.33\u201312.0 15.0 1.50 no" in output
    assert "The check of B1 = 12345 lies outside its interval" in output


@pytest.mark.parametrize(
    ("actual", "estimate", "level", "message"),
    [
        (10.5, 10.0, "info", "within the 95% interval"),
        (15.0, 10.0, "warning", "outside the 95% interval"),
        (10.5, None, "info", "no other runs are near it"),
    ],
    ids=["within", "outside", "no estimate"],
)
def test_a_check_is_logged_beside_its_estimate(
    monkeypatch: pytest.MonkeyPatch, actual: float, estimate: float | None, level: str, message: str
) -> None:
    """Test that a check is logged as it ends beside its held-out estimate, warned of outside its interval."""
    logged = {"info": Mock(), "warning": Mock()}

    for name, mock in logged.items():
        monkeypatch.setattr(f"factortool.tune.main.logger.{name}", mock, raising=True)

    expected = check_result(25, actual, estimate)
    sample = Sample(ecm_step(25), 80, level=25, check_curves=ECM_CURVES[25][0])
    held_out = HeldOutEstimate(expected.estimate, expected.interval)
    tune_main.log_check(Candidate(sample, "check", 10.0, 12.0, held_out=held_out), MethodRun([10**79 + 1], actual, 1))
    call = logged[level].call_args

    assert message in cast("str", call.args[0])
    assert call.args[1] == f"ECM t25 ({ECM_CURVES[25][0]} curves) at 80 digits"

    if estimate is not None:
        assert call.args[3] == pytest.approx(actual / estimate)


@pytest.mark.parametrize(
    ("step", "wall", "factors", "message"),
    [
        (Step("siqs"), 38.0, [3, 10**79 // 3], "Finished SIQS at 80 digits in 41s (expected 38s)"),
        (Step("siqs"), None, [3, 10**79 // 3], "Finished SIQS at 80 digits in 41s"),
        (Step("rho"), 38.0, [10**79 + 1], "Finished Rho at 80 digits in 41s (expected 38s)"),
        (Step("rho"), 38.0, [3, 10**79 // 3], "Finished Rho at 80 digits in 41s (expected 38s), finding the factor"),
    ],
    ids=["final-method", "unpredicted", "stopping-step", "found"],
)
def test_a_finished_run_is_logged_with_its_time_beside_the_time_expected(
    monkeypatch: pytest.MonkeyPatch, step: Step, wall: float | None, factors: list[int], message: str
) -> None:
    """Test that a run that ends is logged with how long it took, the time expected of it, and whether it stopped early.

    A final method always finds the factor, so only a step that stops once it finds one is said to have.
    """
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)

    tune_main.log_finished(Candidate(Sample(step, 80), "run", wall, None), MethodRun(factors, 41.0, 1))

    assert logged(info) == [message]


def test_a_forecast_lists_the_runs_it_expects_and_their_time(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the forecast lists runs in order with their predicted times and the total."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 62, ["siqs"]))
    print_forecast(sim.assessment(sim.setup(60, 70, ["siqs"])), 2, None)
    output = flat(capsys.readouterr().out)

    assert "forecast" in output
    assert "SIQS at 70 digits" in output
    assert "of CPU time" in output


def test_a_forecast_leaves_out_the_time_of_runs_at_sizes_with_none_near(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the forecast marks runs whose time is projected from other sizes, giving its total as at least."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 60, ["siqs"]))
    assessment = sim.assessment(sim.setup(60, 80, ["siqs"]))
    print_forecast(assessment, 2, None, width=200)
    output = flat(capsys.readouterr().out)
    runs = simulate(assessment, cpus=2, duration=forecast_time)
    seen = [x for x in runs if not x.candidate.projected]
    cpu_time = sum(x.wall * x.candidate.sample.threads for x in seen)

    assert all(x.wall == 0 for x in runs if x.candidate.projected)
    assert f"at least {format_duration(max(x.end for x in runs))} on 2 CPUs ({format_duration(cpu_time)}" in output
    assert " ? SIQS at 80 digits" in output
    assert ", at least " in output
    assert "?: a run at a size its step has no runs near" in output


def test_a_forecast_with_nothing_to_run_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the forecast says when no run is needed."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 62, ["siqs"]))
    print_forecast(sim.assessment(sim.setup(60, 62, ["siqs"])), 2, None)

    assert "No runs are needed." in flat(capsys.readouterr().out)


def test_a_forecast_of_steps_with_no_runs_marks_their_time_rough(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the forecast marks the time of a step's first run as a rough guess."""
    sim = simulation()
    print_forecast(sim.assessment(sim.setup(60, 62, ["tf", "siqs"])), 2, None)

    assert "only a rough guess" in flat(capsys.readouterr().out)


def test_consecutive_levels_of_ecm_are_named_together() -> None:
    """Test that the report names a run of consecutive levels of ECM as one."""
    assert collapse_levels(["TF", "ECM t2", "ECM t3", "ECM t4", "ECM t6", "SIQS"]) == [
        "TF",
        "ECM t2\u2013t4",
        "ECM t6",
        "SIQS",
    ]


#
# The report
#


def test_the_report_gives_each_sizes_plan_and_what_keeps_it_from_settling(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the report gives each size's final method, cost and uncertainty, and why it isn't settled."""
    sim = simulation(cado=True)
    _ = sim.tune(sim.setup(60, 60, ["siqs"]))
    report(sim.assessment(sim.setup(60, 62, ["tf", "siqs", "nfs_cado"])), {(61, "SIQS")}, width=200)
    output = flat(capsys.readouterr().out)

    assert "Rho not tuned (+5)" in output
    assert "TF has no measured cost there, so factortool's built-in policy" in output
    assert "61 digits: the runs tuning made for SIQS didn't narrow its cost below" in output
    assert "--methods leaves out Rho, P-1 and ECM" in output
    assert "3 sizes aren't settled (60\u201362 digits)." in output


def test_a_final_method_chosen_but_not_tuned_leaves_its_sizes_unsettled() -> None:
    """Test that a size whose chosen final method --methods leaves out isn't settled, and the method is named."""
    sim = simulation()
    _ = sim.tune(sim.setup(60, 60, ["siqs"]))
    assessment = sim.assessment(sim.setup(60, 61, ["tf"]))

    assert not any(x.settled for x in assessment.sizes)
    assert "siqs" in assessment.unrun


def test_the_report_says_when_every_size_is_settled(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a settled range is reported as such, naming a method left out that others depend on."""
    sim = simulation(cado=True)
    _, assessment = sim.tune(sim.setup(60, 62, ["siqs"]))
    report(assessment)
    output = flat(capsys.readouterr().out)

    assert "Every size is settled, but for the steps --methods leaves out" in output
    assert "CADO-NFS has no runs and --methods leaves it out" in output

    _, assessment = sim.tune(sim.setup(60, 62, ["tf", "rho", "pm1", "ecm", "siqs"]), refit_every=4)
    report(assessment)
    output = flat(capsys.readouterr().out)

    assert "Every size is settled." in output
    assert "Not settled" not in output
    assert "built-in" not in output


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0.0123, "0.0123s"), (42.0, "42s"), (99.5, "99.5s"), (150.0, "2m"), (7500.0, "2h 05m")]
)
def test_durations_are_given_to_a_sensible_precision(seconds: float, expected: str) -> None:
    """Test that a time is given in seconds while short, then in minutes, then in hours and minutes."""
    assert format_duration(seconds) == expected


def test_a_tables_columns_are_as_wide_as_their_contents() -> None:
    """Test that a table's columns are aligned, all but the last to the right."""
    assert format_table([["a", "bb", "c"], ["ccc", "d", "ee"]]) == ["    a  bb  c", "  ccc   d  ee"]


#
# The tune command
#


def arguments(
    *,
    min_digits: int = 30,
    max_digits: int = 32,
    methods: tuple[TuneMethod, ...] = ("tf", "siqs"),
    time_limit: float | None = None,
    precision: float = DEFAULT_PRECISION * 100,
    plan: bool = False,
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
        plan=plan,
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (arguments(min_digits=40, max_digits=39), "must not be below"),
        (arguments(methods=("nfs_cado",)), "must be enabled"),
    ],
    ids=["reversed", "disabled-method"],
)
def test_invalid_arguments_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: Arguments, message: str
) -> None:
    """Test that a range whose end is below its start, or a method the configuration doesn't enable, is refused."""
    error = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.error", error, raising=True)

    with pytest.raises(SystemExit) as raised:
        validate_arguments(args, make_config(work_path=tmp_path))

    assert raised.value.code == ExitStatus.INVALID_INPUT
    assert message in cast("str", error.call_args.args[0])


def test_the_range_starts_at_the_smallest_size_by_default() -> None:
    """Test that without --min-digits the range starts at the smallest size tune measures, and that it may be given."""
    assert parse_arguments(["--max-digits", "90"]).min_digits == MIN_TUNE_DIGITS
    assert parse_arguments(["--min-digits", "60", "--max-digits", "90"]).min_digits == 60


def test_a_range_of_one_size_is_accepted(tmp_path: Path) -> None:
    """Test that the smallest and largest sizes may be the same."""
    validate_arguments(arguments(min_digits=40, max_digits=40), make_config(work_path=tmp_path))


def logged(log: Mock) -> list[str]:
    """Give the messages a stand-in for a logging function was called with, formatted as the logger formats them.

    Returns:
        list[str]: The messages.
    """
    calls = cast("list[tuple[str, ...]]", [x.args for x in log.call_args_list])

    return [template.format(*values) for template, *values in calls]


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


class SharedFitter:
    """Stands in for a tuner's refitting or choosing process, submitting to the module's one, left running on shutdown.

    Starting a process imports factortool afresh, which takes longer than most tests' tuning, so the tests share one,
    for refits and choices alike. Shutting down cancels the calls submitted that haven't started, as shutting down a
    tuner's own process does.
    """

    def __init__(self, pool: concurrent.futures.ProcessPoolExecutor) -> None:
        """Submit to a pool."""
        self._pool: concurrent.futures.ProcessPoolExecutor = pool
        self._futures: list[concurrent.futures.Future[object]] = []

    def submit[T](self, function: Callable[..., T], /, *args: object) -> concurrent.futures.Future[T]:
        """Submit a call to the pool.

        Returns:
            Future[T]: What it returns, once it has.
        """
        future = self._pool.submit(function, *args)
        self._futures.append(cast("concurrent.futures.Future[object]", future))

        return future

    def shutdown(self, *, cancel_futures: bool = False) -> None:
        """Cancel the refits not yet started if asked, leaving the pool running."""
        if cancel_futures:
            for future in self._futures:
                _ = future.cancel()


@pytest.fixture(scope="module")
def refit_process() -> Generator[concurrent.futures.ProcessPoolExecutor]:
    """Provide the one process the module's tuners share for refits and choices, started on their first refit.

    Yields:
        ProcessPoolExecutor: The process.
    """
    pool = concurrent.futures.ProcessPoolExecutor(1, initializer=processes.start_worker)

    try:
        yield pool
    finally:
        pool.shutdown(cancel_futures=True)


@pytest.fixture(autouse=True)  # ruff: ignore[pytest-fixture-autouse] (Every tuner a test builds refits)
def _shared_refit_process(
    monkeypatch: pytest.MonkeyPatch, refit_process: concurrent.futures.ProcessPoolExecutor
) -> None:
    """Have the tuners a test builds refit and choose in the module's one process (SharedFitter)."""

    def shared(*_args: object, **_kwargs: object) -> SharedFitter:
        return SharedFitter(refit_process)

    monkeypatch.setattr("factortool.tune.main.concurrent.futures.ProcessPoolExecutor", shared, raising=True)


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


def fake_yafu_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the run functions of trial factoring and YAFU's methods with stand-ins taking their true cost."""
    monkeypatch.setattr("factortool.tune.main.run_tf", fake_method("tf"), raising=True)
    siqs = fake_method("siqs")

    def run_yafu_method(n: int, _method: str, *args: object) -> MethodRun:
        return siqs(n, *args)

    monkeypatch.setattr("factortool.tune.main.run_yafu_method", run_yafu_method, raising=True)


def test_tuning_runs_until_every_size_is_settled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that tuning makes runs, recorded as tuning runs of single-threaded jobs, until every size is settled."""
    fake_yafu_methods(monkeypatch)
    tuner = make_tuner(tmp_path, database, arguments())

    assert tuner.run() == ExitStatus.SUCCESS
    assert tuner.assessment is not None
    assert settled(tuner.assessment)

    with database.transaction() as db:
        rows = cast("list[tuple[str, int, int]]", db.execute("SELECT method, tuning, threads FROM runs").fetchall())

    assert {method for method, *_ in rows} == {"tf", "siqs"}
    assert {(tuning, threads) for _, tuning, threads in rows} == {(1, 1)}

    report(tuner.assessment)

    assert "Every size is settled, but for the steps --methods leaves out" in flat(capsys.readouterr().out)


def test_tuning_logs_where_it_starts_and_the_sizes_each_refit_settles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning logs the sizes settled and the forecast as it starts, and then the sizes each refit settles."""
    fake_yafu_methods(monkeypatch)
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())

    assert tuner.run() == ExitStatus.SUCCESS

    lines = logged(info)
    settled = [x for x in lines if x.startswith("Settled ")]

    assert lines[0] == "Starting with 0 of 3 sizes settled"
    assert settled
    assert settled[-1].endswith("so 3 of 3 sizes are settled")


def test_the_sizes_a_refit_settles_or_unsettles_are_logged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that each refit's progress is compared with the last, the sizes settled and unsettled since logged."""
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())

    def at(*settled: int) -> Progress:
        return Progress(tuple(SizeProgress(d, d in settled, 0.05 if d in settled else 0.5) for d in (30, 31, 32)))

    for progress in (at(), at(30, 31), at(30, 31), at(32)):
        tuner._note_progress(progress)

    assert logged(info) == [
        "Starting with 0 of 3 sizes settled",
        "Settled 30\u201331 digits, so 2 of 3 sizes are settled",
        "Settled 32 digits, so 1 of 3 sizes are settled",
        "30\u201331 digits no longer settled, so 1 of 3 sizes are settled",
    ]
    assert tuner.status.progress == at(32)


def test_tuning_logs_its_status_every_interval_and_keeps_it_from_its_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning logs its status once STATUS_INTERVAL passes, which it keeps from the events it gives.

    With the interval zero, it logs it as each wait for a run or refit ends, and at its end, every run has ended.
    """
    fake_yafu_methods(monkeypatch)
    monkeypatch.setattr(tune_main, "STATUS_INTERVAL", 0.0, raising=True)
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    events: list[StatusEvent] = []
    tuner.listen(events.append)

    assert tuner.run() == ExitStatus.SUCCESS

    statuses = [x for x in logged(info) if x.startswith("Tuning for ")]

    with database.transaction() as db:
        (runs,) = cast("tuple[int]", db.execute("SELECT COUNT(*) FROM runs").fetchone())

    assert statuses
    assert all("\n  CPU" in x for x in statuses)
    assert (tuner.status.made, tuner.status.failed, tuner.status.jobs) == (runs, 0, {})
    assert sum(isinstance(x, RunStarted) for x in events) == runs
    assert tuner.status.refit is None
    assert tuner.status.progress is not None


def test_tuning_logs_its_status_while_a_long_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that the status is logged every STATUS_INTERVAL even as no run or refit ends, giving the run going on."""
    fake_yafu_methods(monkeypatch)
    run_tf = fake_method("tf")
    statuses: list[str] = []

    def slow(n: int, *args: object) -> MethodRun:
        if not statuses:
            time.sleep(0.5)

        return run_tf(n, *args)

    def info(template: str, *values: object) -> None:
        if (message := template.format(*values)).startswith("Tuning for "):
            statuses.append(message)

    monkeypatch.setattr("factortool.tune.main.run_tf", slow, raising=True)
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    monkeypatch.setattr(tune_main, "STATUS_INTERVAL", 0.2, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(min_digits=30, max_digits=30, methods=("tf",)))

    assert tuner.run() == ExitStatus.SUCCESS
    assert statuses
    assert "TF at 30 digits" in statuses[0]


def test_tunings_first_refit_forecasts_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that the refit made before any run, which every CPU waits for, makes no forecast."""
    fake_yafu_methods(monkeypatch)
    tuner = make_tuner(tmp_path, database, arguments())
    tuner.refresh()
    tuner.close()

    assert tuner.status.progress is not None
    assert tuner.status.progress.forecast is None
    assert tuner.status.forecast is None


@pytest.mark.parametrize(
    ("runs", "exhausted", "forecasts"),
    [((1,), False, True), ((), False, False), ((1,), True, False)],
    ids=["runs-go-on", "nothing-running", "nothing-to-run"],
)
def test_a_refit_forecasts_only_while_runs_go_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: StateDatabase,
    runs: tuple[int, ...],
    exhausted: bool,
    forecasts: bool,
) -> None:
    """Test that a refit due forecasts only while the planner has runs going, which the forecast then doesn't hold up.

    A refit made as nothing is running or the planner has nothing to run is waited for by the free CPUs.
    """
    tuner = make_tuner(tmp_path, database, arguments())
    asked: list[bool] = []

    def submit(*, forecasting: bool) -> concurrent.futures.Future[tune_main.Refit]:
        asked.append(forecasting)
        return concurrent.futures.Future()

    monkeypatch.setattr(tuner, "_submit_refit", submit, raising=True)
    running(tuner, *runs)
    tuner._exhausted = exhausted
    tuner._unassessed = [(0, Sample(Step("tf"), 30), 0.001)] * tune_main.REFIT_MIN_RUNS
    tuner._start_refit()

    assert asked == [forecasts]


def test_a_refit_forecasts_once_the_interval_since_the_last_forecast_has_passed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a refit allowed to forecast does once FORECAST_INTERVAL has passed since the last, and not before."""
    now = [1000.0]
    monkeypatch.setattr("factortool.tune.main.time", fake_time(monotonic=lambda: now[0]), raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    asked: list[bool] = []

    for elapsed in (0.0, 1.0, tune_main.FORECAST_INTERVAL + 1):
        now[0] = 1000.0 + elapsed
        _ = tuner._submit_refit(forecasting=True)
        asked.append(tuner._forecast_asked is not None)

    tuner.close()

    assert asked == [True, False, True]


@pytest.mark.parametrize(
    ("cpu_time", "spacing"),
    [
        (1.0, tune_main.FORECAST_INTERVAL),
        (10.0, 10.0 / tune_main.FORECAST_SHARE),
        (100.0, tune_main.FORECAST_MAX_INTERVAL),
    ],
    ids=["quick", "slow", "capped"],
)
def test_a_forecast_taking_long_spaces_the_next_further(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, cpu_time: float, spacing: float
) -> None:
    """Test that the next forecast waits until the last took no more than FORECAST_SHARE of the time since it.

    The wait is never less than FORECAST_INTERVAL, nor more than FORECAST_MAX_INTERVAL.
    """
    assert tune_main.FORECAST_INTERVAL < 10.0 / tune_main.FORECAST_SHARE < tune_main.FORECAST_MAX_INTERVAL
    assert 100.0 / tune_main.FORECAST_SHARE > tune_main.FORECAST_MAX_INTERVAL

    now = [1000.0]
    monkeypatch.setattr("factortool.tune.main.time", fake_time(monotonic=lambda: now[0]), raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    monkeypatch.setattr(tuner, "_note_progress", Mock(), raising=True)
    monkeypatch.setattr(tuner, "_plan", Mock(), raising=True)
    made = Forecast(1, 1.0, capped=False, probes=0, projected=0, cpu_time=cpu_time)
    asked: list[bool] = []

    _ = tuner._submit_refit(forecasting=True)
    future: concurrent.futures.Future[tune_main.Refit] = concurrent.futures.Future()
    future.set_result(tune_main.Refit(b"", 0.1, Progress((), made)))
    tuner._take_refit(future)

    for elapsed in (spacing - 1, spacing + 1):
        now[0] = 1000.0 + elapsed
        _ = tuner._submit_refit(forecasting=True)
        asked.append(tuner._forecast_asked is not None)

    tuner.close()

    assert asked == [False, True]


def test_tuning_counts_each_run_once_until_the_next_refit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning gives its planner the runs being made as they started, so it counts each only once.

    The process choosing the runs keeps each assessment's planner, which works out its terms once, and every later call
    narrows them by the runs started since: the same calls made of a planner here rebuild its terms only once, and
    choose the same runs.
    """
    fake_yafu_methods(monkeypatch)
    tuner = make_tuner(tmp_path, database, arguments())
    choose = tuner._choose
    calls: list[tuple[Assessment, list[Sample], float | None, Candidate | None]] = []

    def recording(in_flight: Sequence[Sample], time_left: float | None) -> Candidate | None:
        assert tuner.assessment is not None
        choice = choose(in_flight, time_left)
        calls.append((tuner.assessment, list(in_flight), time_left, choice))

        return choice

    monkeypatch.setattr(tuner, "_choose", recording)

    assert tuner.run() == ExitStatus.SUCCESS
    assert not tuner.blocked

    count = Planner._count
    rebuilt: Counter[Planner] = Counter()

    def counting(self: Planner, in_flight: Sequence[Sample]) -> PlanState:
        kept = self._state
        state = count(self, in_flight)
        rebuilt[self] += state is not kept

        return state

    monkeypatch.setattr(Planner, "_count", counting)
    planners: dict[int, Planner] = {}

    for assessment, in_flight, time_left, choice in calls:
        planner = planners.setdefault(id(assessment), Planner(assessment))

        assert planner.next_run(in_flight, time_left) == choice

    assert len(calls) > 2 * len(planners)
    assert set(rebuilt.values()) == {1}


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
    tuner = make_tuner(tmp_path, database, arguments(min_digits=30, max_digits=40, methods=("tf",)))
    take = tuner._take_refit
    refits = 0

    def take_refit(future: concurrent.futures.Future[tune_main.Refit]) -> None:
        nonlocal refits
        refits += 1

        if refits > 1:
            msg = "unreadable"
            raise DatabaseError(msg)

        take(future)

    monkeypatch.setattr(tuner, "_take_refit", take_refit, raising=True)

    def choose(in_flight: Sequence[Sample], _time_left: float | None = None) -> Candidate | None:
        if len(in_flight) >= tuner.setup.cpus:
            return None

        return Candidate(Sample(Step("tf"), 30 + len(in_flight)), "run", 0.01, 0.01)

    # Both CPUs must be busy, so that the second run is still running when the refit fails.
    monkeypatch.setattr(tuner, "_choose", choose, raising=True)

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
    clock = itertools.count(0.0, 2.0)
    monkeypatch.setattr("factortool.tune.main.time", fake_time(monotonic=lambda: next(clock)), raising=True)
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("tf",), time_limit=1.0))

    assert tuner.run() == ExitStatus.SUCCESS
    run_tf.assert_not_called()
    assert any("time limit" in cast("str", call.args[0]) for call in info.call_args_list)


def test_a_long_run_is_logged_with_its_expected_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run expected to take minutes is logged with its estimate before it starts."""
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    monkeypatch.setattr("factortool.tune.main.run_yafu_method", Mock(), raising=True)
    tuner = make_tuner(tmp_path, database, arguments(methods=("siqs",)))
    choice = Candidate(Sample(Step("siqs"), 30, 2), "run", 600.0, 700.0)
    tuner._assessment_data = pickle.dumps(Assessment(tuner.setup, (), (), ()))
    monkeypatch.setattr(tuner, "_choose", Mock(side_effect=[choice, None]), raising=True)

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        tuner._start_runs(executor)

    assert info.call_args.args[1:] == (choice.sample, "10m")


def test_a_run_needing_more_cpus_than_are_free_waits_for_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run needing more CPUs than are free isn't started, and nothing else is in its place."""
    tuner = make_tuner(tmp_path, database, arguments(methods=("siqs",)))
    tuner._assessment_data = pickle.dumps(Assessment(tuner.setup, (), (), ()))
    tuner._running[concurrent.futures.Future()] = Candidate(Sample(Step("tf"), 30), "run", 1.0, 1.0)
    choice = Candidate(Sample(Step("siqs"), 30, 2), "run", 60.0, 70.0)
    choose = Mock(return_value=choice)
    monkeypatch.setattr(tuner, "_choose", choose, raising=True)

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        tuner._start_runs(executor)

    assert len(tuner._running) == 1
    choose.assert_called_once()

    # With every CPU busy, the planner isn't asked at all, as no run could start.
    tuner._running[concurrent.futures.Future()] = Candidate(Sample(Step("tf"), 30), "run", 1.0, 1.0)

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        tuner._start_runs(executor)

    choose.assert_called_once()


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
    assert tuner.assessment is not None
    # SIQS, chosen but not tuned, keeps the sizes from settling, but trial factoring's costs are known.
    assert all(not any(x.step.startswith("TF") for x in size.reasons) for size in tuner.assessment.sizes)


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
    """Test that a run of at least a second that spent much of its time off the CPU is warned about, each such run.

    Those whose CPU time isn't known aren't, but contended runs of CADO-NFS are. A shorter run isn't, however little of
    its time it spent on a CPU, as it can't show contention (CONTENDED_MIN_TIME).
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
        entry.finish([10**29 + 1], 2.0, 0.5)

    with logged_run(tuner._runs, "nfs_cado", 10**29 + 1, 1) as entry:
        entry.finish([3, 10**29 + 1], 10.0, 2.0)

    with logged_run(tuner._runs, "nfs_cado", 10**29 + 1, 1) as entry:
        entry.finish([3, 10**29 + 1], 10.0, None)

    tuner._check_runs()
    tuner._check_runs()

    with logged_run(tuner._runs, "rho", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.5, 0.01)

    with logged_run(tuner._runs, "ecm", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 1.0, 0.25)

    tuner._check_runs()

    assert [call.args[1:] for call in warning.call_args_list] == [
        ("SIQS", 30, 0.5),
        ("ECM", 30, 0.25),
        ("CADO-NFS", 30, 0.2),
        ("ECM", 30, 0.25),
    ]

    warning.reset_mock()
    _ = tuner.run()

    warning.assert_not_called()


def test_tuning_needs_yafus_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase) -> None:
    """Test that tuning refuses to start without YAFU's version, as its runs couldn't be told apart by it."""
    monkeypatch.setattr("factortool.tune.main.probe_yafu", Mock(return_value=YafuBuild()), raising=True)
    config = make_config(work_path=tmp_path)

    assert tune_main.tune(arguments(), config, database, InterruptState()) == ExitStatus.INVALID_INPUT

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_the_plan_option_forecasts_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that --plan prints a forecast of the runs, and makes none, nor records a session."""
    monkeypatch.setattr("factortool.tune.main.probe_yafu", Mock(return_value=YafuBuild("1")), raising=True)
    run_functions = {name: Mock() for name in ("run_tf", "run_ecm", "run_yafu_method", "run_nfs_cado")}

    for name, mock in run_functions.items():
        monkeypatch.setattr(f"factortool.tune.main.{name}", mock, raising=True)

    config = make_config(work_path=tmp_path, state_path=database.path.parent)

    assert tune_main.tune(arguments(plan=True), config, database, InterruptState()) == ExitStatus.SUCCESS
    assert "forecast" in flat(capsys.readouterr().out)
    assert all(not mock.called for mock in run_functions.values())
    assert database.path not in tune_main._refit_databases

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_a_tuning_session_is_recorded_run_and_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that tune records a session, makes its runs, and reports each size, then the checks made at its sizes.

    The checks are reported as tuning ends, against the estimate of the other runs of ECM recorded.
    """
    monkeypatch.setattr(
        "factortool.tune.main.probe_yafu", Mock(return_value=YafuBuild("1", 8, GMP_ECM_PM1)), raising=True
    )
    fake_yafu_methods(monkeypatch)
    print_checks = Mock(wraps=tune_report.print_checks)
    monkeypatch.setattr("factortool.tune.main.print_checks", print_checks, raising=True)
    config = make_config(work_path=tmp_path, state_path=database.path.parent, max_threads=2)
    info = SessionInfo(backend="tune", factoring_mode="standard", yafu_version="1")
    earlier = RunLog(database, start_session(database, info), tuning=True)
    curves, b1 = ECM_CURVES[20]

    for digits in range(28, 35):
        n = int(f"1{'0' * (digits - 2)}1")

        for _ in range(3):
            with logged_run(earlier, "ecm", n, 1) as entry:
                entry.finish([n], 8.0, 8.0, EcmWork(b1=b1, curves=8))

    with logged_run(earlier, "ecm", 10**30 + 1, 1) as entry:
        entry.ecm_check = True
        entry.finish([10**30 + 1], curves, curves, EcmWork(b1=b1, curves=curves))

    assert tune_main.tune(arguments(), config, database, InterruptState()) == ExitStatus.SUCCESS

    output = flat(capsys.readouterr().out)
    results = cast("tuple[CheckResult, ...]", print_checks.call_args.args[0])

    assert "Every size is settled, but for the steps" in output
    assert "Checks of ECM" in output
    assert [(x.b1, x.digits, x.curves) for x in results] == [(b1, 31, curves)]
    assert results[0].estimate is not None

    with database.transaction() as db:
        sessions = db.execute("SELECT yafu_version, rho_polynomials, pm1_vector_bases FROM sessions").fetchall()

    assert sessions == [("1", None, None), ("1", 8, 0)]


def test_checks_that_cant_be_judged_leave_the_report_printed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that a database error judging the checks as tuning ends comes after the report, and is reported."""
    monkeypatch.setattr("factortool.tune.main.probe_yafu", Mock(return_value=YafuBuild("1")), raising=True)
    fake_yafu_methods(monkeypatch)
    load_cost_runs = Mock(side_effect=DatabaseError("disk I/O error"))
    monkeypatch.setattr("factortool.tune.main.load_cost_runs", load_cost_runs, raising=True)
    config = make_config(work_path=tmp_path, state_path=database.path.parent, max_threads=2)
    error = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.error", error, raising=True)

    assert tune_main.run_session(arguments(), config) == ExitStatus.CLEANUP_FAILED
    load_cost_runs.assert_called_once()
    assert "Every size is settled" in flat(capsys.readouterr().out)
    error.assert_called_once()
    assert "disk I/O error" in str(cast("object", error.call_args.args[-1]))


def test_composites_carry_on_from_those_already_run(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a new session runs composites of a size no earlier tuning run has used."""
    tuner = make_tuner(tmp_path, database, arguments())

    with logged_run(tuner._runs, "tf", 10**29 + 1, 1) as entry:
        entry.finish([10**29 + 1], 0.1, 0.1)

    assert tuner._composite(30) == tune_main.composite(30, 1)
    assert tuner._composite(30) == tune_main.composite(30, 2)
    assert tuner._composite(31) == tune_main.composite(31, 0)


def test_each_method_is_run_with_its_cpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that each method is run through its own run function, on its threads.

    A check of ECM asks for its curves, rather than a batch's.
    """
    calls: list[tuple[str, int, int]] = []
    ecm_calls: list[tuple[object, ...]] = []

    def record(name: str) -> Callable[..., object]:
        def run(n: int, *args: object, check: bool = False) -> object:
            calls.append((name, n, job_cpus()))

            if name == "ecm":
                ecm_calls.append((*args[:2], check))

            return (
                (MethodRun([1], 0.0, 1), EcmWork(b1=11000, curves=8), None, False)
                if name == "ecm"
                else MethodRun([1], 0.0, 1)
            )

        return run

    for name in ("tf", "ecm", "nfs_cado", "yafu_method"):
        monkeypatch.setattr(f"factortool.tune.main.run_{name}", record(name), raising=True)

    tuner = make_tuner(tmp_path, database, arguments())
    tuner._config = make_config(
        work_path=tmp_path, max_threads=4, cado_nfs_path=tmp_path / "cado-nfs.py", use_nfs_cado=True
    )
    tuner._pool = CpuPool(4)

    for i, sample in enumerate(
        (
            Sample(Step("tf"), 30),
            Sample(ecm_step(15), 30, level=15),
            Sample(ecm_step(30), 30, level=30),
            Sample(ecm_step(30), 30, level=30, large=True),
            Sample(ecm_step(30), 30, level=30, check_curves=40),
            Sample(Step("nfs_cado"), 60, 2),
            Sample(Step("siqs"), 30, 3),
        )
    ):
        _ = tuner._run(sample, i)

    assert calls == [
        ("tf", 0, 1),
        ("ecm", 1, 1),
        ("ecm", 2, 1),
        ("ecm", 3, 1),
        ("ecm", 4, 1),
        ("nfs_cado", 5, 2),
        ("yafu_method", 6, 3),
    ]
    assert ecm_calls == [
        (ecm_batches(15)[0], ECM_CURVES[15][1], False),
        (ecm_batches(30)[0], ECM_CURVES[30][1], False),
        (ecm_batches(30)[1], ECM_CURVES[30][1], False),
        (40, ECM_CURVES[30][1], True),
    ]


def test_tuning_runs_record_where_steps_found_the_factor(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a run that found a factor counts as made, and as having split the composite."""
    tuner = make_tuner(tmp_path, database, arguments())
    n = 10**29 + 1

    with logged_run(tuner._runs, "rho", n, 1) as entry:
        entry.finish([3, n // 3], 0.5, 0.5)

    with logged_run(tuner._runs, "rho", n, 1) as entry:
        entry.finish([n], 0.5, 0.5)

    costs = CostSource.from_runs([x for x in load_cost_runs(database, tuner._versions) if x.tuning])

    assert costs.made == {Step("rho"): {30: 2}}
    assert costs.split == {Step("rho"): {30: 1}}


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


@pytest.mark.parametrize("error", [BrokenProcessPool("gone"), ValueError("gone")], ids=["process", "fit"])
def test_a_refit_that_fails_in_its_process_ends_tuning(
    tmp_path: Path, database: StateDatabase, error: Exception
) -> None:
    """Test that a refit whose process dies, or that fails in it, is reported as the refit failing."""
    tuner = make_tuner(tmp_path, database, arguments())
    future: concurrent.futures.Future[tune_main.Refit] = concurrent.futures.Future()
    future.set_exception(error)

    with pytest.raises(tune_main.RefitError, match="gone"):
        tuner._take_refit(future)


@pytest.mark.parametrize(
    ("error", "status"),
    [(YafuError("broken"), ExitStatus.TOOL_FAILURE), (tune_main.RefitError("broken"), ExitStatus.INTERNAL_ERROR)],
    ids=["tool", "refit"],
)
def test_a_session_ending_in_an_error_reports_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, error: Exception, status: ExitStatus
) -> None:
    """Test that a tool failing repeatedly, or a failed refit, ends tuning with its status rather than a traceback."""
    monkeypatch.setattr("factortool.tune.main.probe_yafu", Mock(return_value=YafuBuild("1")), raising=True)
    monkeypatch.setattr(Tuner, "run", Mock(side_effect=error), raising=True)
    config = make_config(work_path=tmp_path, state_path=database.path.parent)

    assert tune_main.tune(arguments(), config, database, InterruptState()) == status


def test_an_interrupted_run_ends_tuning_as_interrupted(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a run abandoned by an interrupt is noted, so that tuning ends as interrupted."""
    tuner = make_tuner(tmp_path, database, arguments())
    future: concurrent.futures.Future[MethodRun] = concurrent.futures.Future()
    future.set_exception(Interrupted())
    tuner._running[future] = Candidate(Sample(Step("tf"), 30), "run", 0.01, 0.01)
    tuner._finish_run(future)

    assert tuner._interrupted


def finish_with(tuner: Tuner, choice: Candidate, outcome: MethodRun | BaseException) -> None:
    """End a run of a choice as given, as the tuner would once its future is done."""
    future: concurrent.futures.Future[MethodRun] = concurrent.futures.Future()

    if isinstance(outcome, BaseException):
        future.set_exception(outcome)
    else:
        future.set_result(outcome)

    tuner._running[future] = choice
    tuner._finish_run(future)


SIQS_CHOICE = Candidate(Sample(Step("siqs"), 60), "run", 10.0, 12.0)


def tool_error(tuner: Tuner) -> ToolError | None:
    """Give the error that is to end tuning, read anew rather than narrowed by an earlier check.

    Returns:
        ToolError | None: The error, if any.
    """
    return tuner._tool_error


def test_a_run_that_ran_away_is_logged_and_counted_as_measuring_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run killed for running away ends as failed, with a warning, counted as made until the next refit.

    Its run records no timing, so the refit is given nothing by it, and the stall guard sees the term it was aimed at
    narrowed no more than by a run that measured nothing.
    """
    warning = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.warning", warning, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    finish_with(tuner, SIQS_CHOICE, ToolRunaway("yafu", "SIQS on 15", 120.0, 100.0))

    assert [sample for _, sample, _ in tuner._unassessed] == [SIQS_CHOICE.sample]
    assert not tuner._interrupted
    assert tuner._tool_error is None
    assert "ran away" in str(cast("tuple[object, ...]", warning.call_args.args)[1])


# A semiprime of two 10-digit primes, both of which one curve of ECM may find at once.
SMOOTH_SEMIPRIME = 1000000007 * 1000000009


def test_a_tuning_run_of_ecm_finding_its_semiprime_smooth_measures_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run of ECM on which AVX-ECM finds both factors of its semiprime at once is no timing.

    It is recorded as having found the composite smooth, which the costs don't read, and counts as made until the next
    refit, as a run that ran away does, ending neither tuning nor a run of runaways' count as a failure would.
    """
    curves, b1 = ECM_CURVES[20]
    digits = len(str(SMOOTH_SEMIPRIME))
    output = (
        f"ecm: {curves}/{curves} curves on C{digits} @ B1={b1}, B2={100 * b1}\n"
        "something failed: tid = 0, vec = 1 has zero result\n"
        f"***factors found***\nC{digits} = {SMOOTH_SEMIPRIME}\n"
    )
    monkeypatch.setattr(
        "factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "", 0.5)), raising=True
    )
    tuner = make_tuner(tmp_path, database, arguments())
    choice = Candidate(Sample(ecm_step(20), digits, level=20), "run", 1.0, 1.2)

    with pytest.raises(EcmSmooth):
        _ = tuner._run_method(choice.sample, SMOOTH_SEMIPRIME)

    with database.transaction() as db:
        assert db.execute("SELECT method, outcome, tuning FROM runs").fetchall() == [("ecm", "smooth", 1)]

    assert load_cost_runs(database, Versions(cpu_model=cpu_model(), yafu="1", cado_nfs=None)) == []

    tuner._runaways["ecm"] = 1
    finish_with(tuner, choice, EcmSmooth(SMOOTH_SEMIPRIME))

    assert tuner._unassessed == [(-1, choice.sample, None)]
    assert "ecm" not in tuner._runaways
    assert tuner._tool_error is None
    assert not tuner._interrupted


def test_a_method_running_away_again_and_again_ends_tuning_as_a_tool_failing_does(
    tmp_path: Path, database: StateDatabase
) -> None:
    """Test that runs of a method running away MAX_CONSECUTIVE_TOOL_FAILURES times in a row end tuning with an error.

    A run of the method that doesn't run away, or that fails, begins the count anew, and another method's runs don't
    count toward it. The error names the method and the size.
    """
    tuner = make_tuner(tmp_path, database, arguments())
    runaway = ToolRunaway("yafu", "SIQS on 15", 120.0, 100.0)
    made = MethodRun([3, 5], 1.0, 1)
    ecm = Candidate(Sample(ecm_step(25), 60, level=25), "run", 10.0, 12.0)

    for outcome in (runaway, runaway, made, runaway, ToolFailure("failed"), runaway, runaway):
        finish_with(tuner, SIQS_CHOICE, outcome)

    finish_with(tuner, ecm, runaway)
    assert tool_error(tuner) is None

    finish_with(tuner, SIQS_CHOICE, runaway)
    error = tool_error(tuner)
    assert isinstance(error, YafuError)
    assert f"siqs has run away {MAX_CONSECUTIVE_TOOL_FAILURES} times in a row, at last at 60 digits" in str(error)
    assert tuner.failure == str(error)

    cado = make_tuner(tmp_path, database, arguments())

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES):
        finish_with(cado, Candidate(Sample(Step("nfs_cado"), 90, 4), "run", 10.0, 12.0), runaway)

    assert isinstance(tool_error(cado), CadoNfsError)


def test_a_tuning_run_is_made_under_its_cpu_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a run tuning makes runs its tool under the CPU limit given, and no other run does."""
    tuner = make_tuner(tmp_path, database, arguments())
    limits: list[float | None] = []

    def run_method(_sample: Sample, n: int) -> MethodRun:
        limits.append(tools._cpu_limit.get())
        return MethodRun([n], 1.0, 1)

    monkeypatch.setattr(tuner, "_run_method", run_method, raising=True)
    _ = tuner._run(SIQS_CHOICE.sample, 15, 123.0)
    _ = tuner._run(SIQS_CHOICE.sample, 15)

    assert limits == [123.0, None]


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (Candidate(Sample(Step("siqs"), 60, 4), "run", 10.0, 12.0), RUNAWAY_MULTIPLE * 12.0 * 4),
        (Candidate(Sample(Step("siqs"), 60, 4), "run", 10.0, 12.0, projected=True), None),
        (Candidate(Sample(Step("siqs"), 60), "probe", None, None), None),
        (Candidate(Sample(ecm_step(25), 60, level=25), "run", None, None), None),
    ],
    ids=["near", "projected", "probe", "ecm"],
)
def test_a_tuning_run_is_limited_from_its_longest_time_only_where_runs_are_near(
    candidate: Candidate, expected: float | None
) -> None:
    """Test that a run's CPU limit is from its longest time on its threads only where runs are near its size.

    Otherwise it is from the built-in curve of its step, and trial factoring, which runs no tool, has none.
    """
    sample = candidate.sample
    fallback = cpu_limit(sample.step.method, sample.digits, None, b1=sample.step.b1, curves=sample.curves)

    assert tune_main.run_cpu_limit(candidate) == pytest.approx(fallback if expected is None else expected)
    assert tune_main.run_cpu_limit(Candidate(Sample(Step("tf"), 60), "run", 1.0, 1.0)) is None


def test_a_check_that_finds_the_factor_is_logged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a check is logged as it ends, as checking nothing if it found the factor, and a batch as finished."""
    info = Mock()
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    held_out = HeldOutEstimate(10.0, (8.0, 12.0))
    check = Candidate(Sample(ecm_step(25), 60, level=25, check_curves=43), "check", 10.0, 12.0, held_out=held_out)
    batch = Candidate(Sample(ecm_step(25), 60, level=25), "run", 1.0, 1.2)

    for candidate, factors in ((batch, [3, 10**59 + 1]), (check, [10**60 + 1]), (check, [3, 10**59 + 1])):
        future: concurrent.futures.Future[MethodRun] = concurrent.futures.Future()
        future.set_result(MethodRun(factors, 10.0, 1))
        tuner._running[future] = candidate
        tuner._finish_run(future)

    assert [cast("str", x.args[0]).split(":")[0] for x in info.call_args_list] == [
        "Finished {} in {}{}{}",
        "Checked {}",
        "{} found the factor, so it checks nothing, and another will be run in its place",
    ]


def test_sizes_no_run_would_settle_are_warned_about(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that tuning that stops with sizes unsettled, and nothing it could run, says so, and what it gave up on.

    A cost given up on is warned of only where it keeps its size from settling: not at a settled size.
    """
    warning, debug, info = Mock(), Mock(), Mock()
    monkeypatch.setattr("factortool.tune.main.logger.warning", warning, raising=True)
    monkeypatch.setattr("factortool.tune.main.logger.debug", debug, raising=True)
    monkeypatch.setattr("factortool.tune.main.logger.info", info, raising=True)
    tuner = make_tuner(tmp_path, database, arguments())
    siqs = Term(30, Step("siqs"), "SIQS", 1.0, 0.4, 5.0, known=True, cost=1.0, role="final")
    summary = SizeSummary(30, (), 0, "siqs", 1, 1, 1.0, 0.5, (Unsettled("too_wide", "SIQS", 0.4),))
    tuner._assessment = Assessment(tuner.setup, (siqs,), (), (summary,), ("nfs_cado",))
    tuner.outcome = PlanOutcome(frozenset({(30, "SIQS")}), more=False)
    tuner._log_outcome()
    messages = [cast("str", call.args[0]) for call in warning.call_args_list]

    assert any("which more runs wouldn't settle" in x for x in messages)
    assert any("Runs didn't narrow the cost of" in x for x in messages)
    assert any("among the methods tuned" in cast("str", call.args[0]) for call in info.call_args_list)

    warning.reset_mock()
    settled_summary = dataclasses.replace(summary, uncertainty=0.05, reasons=())
    tuner._assessment = Assessment(tuner.setup, (dataclasses.replace(siqs, half_width=0.05),), (), (settled_summary,))
    tuner._log_outcome()

    assert not warning.called
    assert any("none of which keeps a size from settling" in cast("str", call.args[0]) for call in debug.call_args_list)


def test_only_a_time_limit_set_and_reached_counts_as_timing_out(tmp_path: Path, database: StateDatabase) -> None:
    """Test that runs left to make count as stopping at the time limit only with one set, and never once a tool fails.

    A tool failing, or CADO-NFS's revision unread, stops tuning with runs left, which the report blames on the failure.
    """

    def stopped(tuner: Tuner) -> tuple[bool, str | None]:
        return tuner.timed_out, tuner.failure

    tuner = make_tuner(tmp_path, database, arguments())
    tuner.outcome = PlanOutcome(frozenset(), more=True)

    assert stopped(tuner) == (False, None)

    limited = make_tuner(tmp_path, database, arguments(time_limit=60.0))
    limited.outcome = PlanOutcome(frozenset(), more=True)

    assert stopped(limited) == (True, None)

    limited._tool_error = YafuError("YAFU has failed 3 times in a row")

    assert stopped(limited) == (False, "YAFU has failed 3 times in a row")

    limited._tool_error = None
    limited._unversioned = True

    assert stopped(limited) == (False, "CADO-NFS's revision couldn't be read")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no niceness")
def test_tunings_processes_take_the_lowest_priority_and_tuning_keeps_its_own(
    refit_process: concurrent.futures.ProcessPoolExecutor,
) -> None:
    """Test that the processes refitting the costs and choosing the runs are as nice as can be, and tuning isn't."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        niceness = os.getpriority(os.PRIO_PROCESS, 0)

        assert refit_process.submit(os.getpriority, os.PRIO_PROCESS, 0).result() == processes.LOWEST_NICENESS
        assert os.getpriority(os.PRIO_PROCESS, 0) == niceness


def test_the_choosing_process_chooses_the_runs_a_planner_here_would(
    refit_process: concurrent.futures.ProcessPoolExecutor,
) -> None:
    """Test that the runs chosen in the process choosing them, as tuning has it, are those a planner here chooses.

    The process keeps each tuner's planning apart, and its stall guard compares each assessment with the last.
    """
    sim = simulation()
    first = sim.assessment(sim.setup(60, 64, ["ecm", "siqs"]))
    planner = Planner(first)
    token = next(tune_main._tokens)
    other = next(tune_main._tokens)
    refit_process.submit(tune_main.plan_adopt, token, pickle.dumps(first), []).result()
    in_flight: list[Sample] = []

    for _ in range(6):
        choice = refit_process.submit(tune_main.plan_next_run, token, list(in_flight), None).result()

        assert choice == planner.next_run(in_flight)
        assert refit_process.submit(tune_main.plan_next_run, other, [], None).result() is None

        if choice is None:
            break

        in_flight.append(choice.sample)

    session = PlanSession()
    session.adopt(first)
    session.adopt(first, in_flight)
    refit_process.submit(tune_main.plan_adopt, token, pickle.dumps(first), in_flight).result()

    assert refit_process.submit(tune_main.plan_outcome, token).result() == session.outcome()
    assert refit_process.submit(tune_main.plan_next_run, token, [], 1.0).result() == session.next_run([], 1.0)


def running(tuner: Tuner, *cpus: int) -> None:
    """Have a tuner be making runs holding the given CPUs."""
    for count in cpus:
        tuner._running[concurrent.futures.Future()] = Candidate(Sample(Step("siqs"), 30, count), "run", 1.0, 1.0)


def test_a_refit_is_due_once_the_runs_since_the_last_have_cost_enough_or_are_many(
    tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a refit is due once nothing runs or no run is chosen, or the runs since the last cost or number enough.

    None is due while one runs.
    """
    tuner = make_tuner(tmp_path, database, arguments())
    tuner._refit_time = 1.0
    sample = Sample(Step("tf"), 30)

    assert not tuner._refit_due()

    tuner._unassessed = [(0, sample, 0.5)]

    assert tuner._refit_due()

    running(tuner, 1)

    assert not tuner._refit_due()

    tuner._exhausted = True

    assert tuner._refit_due()

    tuner._exhausted = False
    tuner._unassessed = [(0, sample, tune_main.REFIT_SPACING / 2)] * 2

    assert tuner._refit_due()

    tuner._unassessed = [(0, sample, 0.001)] * (tune_main.REFIT_MIN_RUNS - 1)

    assert not tuner._refit_due()

    tuner._unassessed.append((0, sample, 0.001))

    assert tuner._refit_due()

    tuner._pending = concurrent.futures.Future()

    assert not tuner._refit_due()


def test_runs_that_ran_away_bring_no_refit_due_however_long_they_ran(tmp_path: Path, database: StateDatabase) -> None:
    """Test that runs that ran away don't count toward a refit being due, as they give it nothing to fit.

    They still count as made until it, for the stall guard (_counted), and a refit is due once nothing else runs.
    """
    tuner = make_tuner(tmp_path, database, arguments())
    tuner._refit_time = 1.0
    running(tuner, 1)
    finish_with(tuner, SIQS_CHOICE, ToolRunaway("yafu", "SIQS on 15", 1e6, 1e5))
    tuner._unassessed.extend([(0, SIQS_CHOICE.sample, None)] * tuner._refit_runs)

    assert tuner._unassessed[0][2] is None
    assert not tuner._refit_due()
    assert tuner._counted().count(SIQS_CHOICE.sample) == tuner._refit_runs + 1

    tuner._unassessed.append((0, SIQS_CHOICE.sample, tune_main.REFIT_SPACING))

    assert tuner._refit_due()

    _ = tuner._unassessed.pop()
    tuner._running.clear()

    assert tuner._refit_due()


def test_a_refit_holds_a_cpu_that_no_run_is_chosen_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a refit due takes the next free CPU before any run, and while it works no run is chosen for that CPU.

    A refit doesn't take a CPU that a run chosen waits for.
    """
    tuner = make_tuner(tmp_path, database, arguments())
    tuner._assessment_data = pickle.dumps(Assessment(tuner.setup, (), (), ()))
    submitted: list[concurrent.futures.Future[tune_main.Refit]] = []

    def submit(*, forecasting: bool) -> concurrent.futures.Future[tune_main.Refit]:  # ruff: ignore[unused-function-parameter] (Only the call counts)
        submitted.append(concurrent.futures.Future())
        return submitted[-1]

    monkeypatch.setattr(tuner, "_submit_refit", submit, raising=True)
    choose = Mock(return_value=Candidate(Sample(Step("siqs"), 30, 2), "run", 1.0, 1.0))
    monkeypatch.setattr(tuner, "_choose", choose, raising=True)
    running(tuner, 1)
    tuner._unassessed = [(0, Sample(Step("tf"), 30), 0.001)] * tune_main.REFIT_MIN_RUNS

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        tuner._start_runs(executor)

    # The refit took the free CPU of the two, so the planner isn't asked.
    assert len(submitted) == 1
    assert tuner._held() == tuner._config.max_threads
    choose.assert_not_called()

    # Once the refit and the run have ended, the run chosen needing both CPUs waits for none.
    tuner._pending = None
    tuner._running.clear()
    tuner._unassessed = []
    running(tuner, 1)

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        tuner._start_runs(executor)

    assert tuner._waiting

    # A refit falling due then leaves the free CPU to the run waiting for it.
    tuner._unassessed = [(0, Sample(Step("tf"), 30), 0.001)] * tune_main.REFIT_MIN_RUNS
    tuner._start_refit()

    assert len(submitted) == 1


def test_tuning_ends_as_interrupted_if_its_processes_end_with_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase
) -> None:
    """Test that a process of tuning's failing once tuning is interrupted ends tuning as interrupted, not as failed."""
    interrupts = InterruptState()
    tuner = make_tuner(tmp_path, database, arguments(), interrupts)

    def broken() -> None:
        interrupts._level = FINISH_BATCH
        msg = "The process refitting the costs failed: gone"
        raise tune_main.RefitError(msg)

    monkeypatch.setattr(tuner, "_make_runs", broken, raising=True)

    assert tuner.run() == ExitStatus.INTERRUPTED


def test_tuning_stops_if_the_choosing_process_fails(tmp_path: Path, database: StateDatabase) -> None:
    """Test that a failed process choosing the runs ends tuning, rather than choosing here, which would skew timings."""
    tuner = make_tuner(tmp_path, database, arguments())
    shutdown = Mock()
    pool = Mock(spec=["submit", "shutdown"])
    pool.submit = Mock(side_effect=BrokenProcessPool("gone"))
    pool.shutdown = shutdown
    tuner._chooser = cast("concurrent.futures.ProcessPoolExecutor", pool)

    with pytest.raises(tune_main.RefitError, match="choosing the runs failed: gone"):
        _ = tuner._choose([], None)

    tuner.close()
    shutdown.assert_called_once()
