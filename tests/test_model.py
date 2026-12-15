# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for choosing each step by the expected cost of completing a composite."""

from __future__ import annotations

import math
import pickle  # ruff: ignore[suspicious-pickle-import] (The test pickles its own model)
import random

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from factortool.chances import PretestMethod
    from factortool.database import StateDatabase

import numpy as np
import pytest

from factortool.chances import GMP_ECM_PM1, FloatArray, Pm1Method, YafuPretests, ecm_chance, pretest_chance
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import (
    ECM_BATCH_CURVES,
    CostFit,
    CostRun,
    Engines,
    Step,
    Versions,
    ecm_at_once,
    ecm_run_curves,
)
from factortool.model import (
    DEFAULT_NFS_DIGITS,
    ECM_CHUNK_SECONDS,
    ESTIMATE_SAFETY,
    FIRST_ECM_STAGE,
    FOUND_CLAMP_DIGITS,
    MIN_SKIP_RUNS,
    PROBE_SAFETY,
    STAGES,
    CostSource,
    Decision,
    EcmBound,
    FactoringModel,
    Stage,
    default_ecm_level,
    ecm_batches,
    latest_pretests,
    load_ecm_bounds,
    pretests_run,
    stage_position,
    tf_due,
)
from factortool.pretesting import DEPTHS, FactorPosterior, t_level_miss, theoretical_weights
from factortool.progress import CompositeProgress, EcmWork, level_curves
from factortool.runaway import RUNAWAY_MULTIPLE, cpu_limit
from factortool.scaling import JobSizing, ThreadScaling

from .helpers import FLAT_COST_SIZES, flat_costs, ladder_curves, make_config, scaled_costs, schedule_work

PRETESTED: frozenset[PretestMethod] = frozenset({"tf", "rho", "pm1"})

# The curves YAFU runs at once in the synthetic costs, which AVX-ECM runs.
AT_ONCE = 8
AVX: Engines = ("avx-ecm", "avx-ecm")


def log_n(digits: int) -> float:
    """Give the log of a number in the middle of a size.

    Returns:
        float: The log.
    """
    return (digits - 0.5) * math.log(10)


def siqs_cost(digits: int) -> float:
    """Give SIQS's synthetic cost: 3 seconds at 60 digits, 3000 at 100.

    Returns:
        float: The cost, in seconds of a CPU.
    """
    x = log_n(digits)

    return math.exp(-18.14 + 0.741 * math.sqrt(x * math.log(x)))


# The sizes realistic_runs gives runs at.
REALISTIC_SIZES = range(40, 121, 5)


def realistic_runs() -> list[CostRun]:
    """Make tuning runs whose costs are about those of a modern CPU, for every step.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(1)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    runs: list[CostRun] = []

    for digits in REALISTIC_SIZES:
        scale = (digits / 60) ** 2

        for _ in range(4):
            jitter = math.exp(rng.gauss(0, 0.05))
            runs.extend(
                (
                    CostRun(Step("tf"), digits, log_n(digits), None, 0.002 * jitter),
                    CostRun(Step("rho"), digits, log_n(digits), None, 0.03 * scale * jitter),
                    CostRun(Step("pm1"), digits, log_n(digits), None, 0.08 * scale * jitter),
                    CostRun(Step("siqs"), digits, log_n(digits), None, siqs_cost(digits) * jitter),
                )
            )

            for level, (curves, b1) in ECM_CURVES.items():
                if level > digits // 2 + 10:
                    break

                for batch in sorted({ecm_run_curves(min(curves, x), AT_ONCE) for x in ecm_batches(level)}):
                    cost = (0.04 + batch * b1 * 2.5e-6) * scale * jitter
                    runs.append(CostRun(Step("ecm", b1), digits, log_n(digits), None, cost, batch, engines=AVX))

    return runs


@pytest.fixture(scope="module")
def costs() -> CostSource:
    """Provide realistic costs, fitted once for the module.

    Returns:
        CostSource: The costs.
    """
    return CostSource.from_runs(realistic_runs())


def plan(model: FactoringModel, digits: int, progress: CompositeProgress | None = None) -> list[str]:
    """Follow a composite's decisions through stages that never find a factor, until it is finished.

    Returns:
        list[str]: The stages run, then the final method.
    """
    progress = progress or CompositeProgress(n=int("1" + "0" * (digits - 2) + "1"))
    steps: list[str] = []

    for _ in range(len(STAGES) + 1):
        decision = model.decide(progress)

        if decision.stage is None:
            steps.append(f"final:{decision.final_method}")
            break

        stage = STAGES[decision.stage]

        if stage.level is None:
            steps.append(stage.method)
            progress = progress.after(cast("PretestMethod", stage.method))
        else:
            steps.append(f"ecm{stage.level}")
            curves, b1 = ECM_CURVES[stage.level]
            progress = progress.after_ecm(EcmWork(b1=b1, curves=ecm_run_curves(curves, AT_ONCE)))

    return steps


def runs_ecm(decision: Decision) -> bool:
    """Tell whether a decision runs a level of ECM.

    Returns:
        bool: True if it does.
    """
    return decision.stage is not None and STAGES[decision.stage].level is not None


def test_a_composites_position_follows_the_last_stage_it_ran() -> None:
    """Test that a composite may run only the stages after the last one it ran, skipped ones staying skipped."""
    n = 10**40 + 1

    assert stage_position(CompositeProgress(n=n)) == 0
    assert stage_position(CompositeProgress(n=n, completed=frozenset({"tf", "pm1"}))) == FIRST_ECM_STAGE
    assert stage_position(CompositeProgress(n=n, ecm_work=schedule_work(ECM_MIN_LEVEL + 4))) == FIRST_ECM_STAGE + 5
    assert stage_position(CompositeProgress(n=n, ecm_work=(EcmWork(b1=200, curves=1),))) == FIRST_ECM_STAGE

    # A level's own curves alone reach its t-level, the levels below it unrun.
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL + 5]
    assert stage_position(CompositeProgress(n=n, ecm_work=(EcmWork(b1=b1, curves=curves),))) == FIRST_ECM_STAGE + 6


def test_a_reported_t_level_counts_toward_the_levels_it_reaches() -> None:
    """Test that a t-level the backend reported counts as the schedule's levels it reaches, alone or with work run."""
    n = 10**40 + 1

    assert CompositeProgress(n=n, reported_t_level=40).ecm_level == 40
    assert CompositeProgress(n=n, reported_t_level=40.5).ecm_level == 40
    assert CompositeProgress(n=n, reported_t_level=ECM_MIN_LEVEL - 0.5).ecm_level == 0
    assert stage_position(CompositeProgress(n=n, reported_t_level=40)) == FIRST_ECM_STAGE + 41 - ECM_MIN_LEVEL

    # One too low to reach a level leaves the pretests to run.
    assert stage_position(CompositeProgress(n=n, reported_t_level=ECM_MIN_LEVEL - 0.5)) == 0

    # Work run and a reported t-level together reach further than either alone.
    work = schedule_work(39)
    assert CompositeProgress(n=n, ecm_work=work).ecm_level == 39
    assert CompositeProgress(n=n, ecm_work=work, reported_t_level=39).ecm_level > 39


def test_a_reported_t_level_counts_as_work_run_on_the_composite() -> None:
    """Test that the posterior takes a t-level the backend reported as work that missed every factor."""
    model = FactoringModel(make_config())
    n = 10**79 + 1
    posterior = model.posterior(CompositeProgress(n=n, reported_t_level=24.8))
    expected = FactorPosterior.fresh(80, theoretical_weights()).after_miss(t_level_miss(24.8))

    assert posterior.expected == pytest.approx(expected.expected)
    assert posterior.weights == pytest.approx(expected.weights)


def test_without_costs_the_built_in_policy_decides() -> None:
    """Test that a model with no costs runs every pretest, ECM to a third of the digits, then the built-in method."""
    model = FactoringModel(make_config(use_nfs_yafu=True))
    n = 10**99 + 1

    assert model.decide(CompositeProgress(n=n)) == Decision(stage=0)
    assert model.decide(CompositeProgress(n=n, completed=frozenset({"tf"}))) == Decision(stage=1)
    assert default_ecm_level(100) == 33
    assert model.decide(CompositeProgress(n=n, completed=PRETESTED)) == Decision(stage=FIRST_ECM_STAGE)
    assert model.decide(CompositeProgress(n=n, completed=PRETESTED, ecm_work=schedule_work(33))) == Decision(
        final_method="nfs_yafu"
    )


# Costs at which trial factoring costs far more than finishing a composite with SIQS, so that a choice would skip it.
DEAR_TF = {"tf": 5.0, "rho": 5.0, "pm1": 5.0, "siqs": 0.1}


def test_trial_factoring_runs_first_whatever_it_costs() -> None:
    """Test that a composite not yet trial factored runs it first, though finishing it would cost less.

    Rho and P-1, which cost as much, are still skipped, and once trial factoring has run, the composite is finished.
    """
    model = FactoringModel(make_config(), flat_costs(DEAR_TF))
    fresh = CompositeProgress(n=10**69 + 1)

    assert model.decide(fresh) == Decision(stage=0)
    assert model.decide(fresh.after("tf")) == Decision(final_method="siqs")
    assert [x.stage for x in model.fresh_plan(70).stages] == [0]
    assert model.report(70).stages[0].run
    assert model.report(70).cost is not None


def test_trial_factoring_comes_first_wherever_a_composite_stands() -> None:
    """Test that a composite resumed with later steps run, but not trial factoring, runs it next, by costs or policy.

    Such a composite comes from work saved before trial factoring always ran, or with a t-level its backend reported.
    """
    costed = FactoringModel(make_config(), flat_costs(DEAR_TF))
    policy = FactoringModel(make_config())
    n = 10**69 + 1
    resumed = [
        CompositeProgress(n=n, completed=frozenset({"rho", "pm1"}), ecm_work=schedule_work(20)),
        CompositeProgress(n=n, reported_t_level=25.0),
    ]

    for progress in resumed:
        assert stage_position(progress) > 0
        assert tf_due(progress)
        assert costed.decide(progress) == Decision(stage=0)
        assert policy.decide(progress) == Decision(stage=0)
        assert costed.decide(progress.after("tf")).stage != 0


def test_a_factor_of_a_trial_factored_composite_is_not_trial_factored_again() -> None:
    """Test that a composite split from one trial factored inherits it, as it has no small factor left to find."""
    progress = CompositeProgress(n=10**69 + 1).after("tf").after_ecm(schedule_work(20)[0])

    assert not tf_due(progress.for_factor(10**39 + 3))


def test_trial_factoring_is_not_explored_past() -> None:
    """Test that an explorer, which may replace a decision to finish, isn't asked while trial factoring is due."""
    model = FactoringModel(make_config(), flat_costs(DEAR_TF))
    explore = Mock(return_value=Decision(final_method="siqs", explore=True))
    model.explore_with(Mock(explore=explore))

    assert model.decide(CompositeProgress(n=10**69 + 1)) == Decision(stage=0)
    explore.assert_not_called()
    assert model.decide(CompositeProgress(n=10**69 + 1).after("tf")) == Decision(final_method="siqs", explore=True)


def test_trial_factoring_runs_first_where_no_plan_can_be_valued(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that trial factoring due runs though every plan costs too much to be chosen, rather than the final method.

    The plans that begin with it, which alone are valued with it forced, are each made to cost without end.
    """
    model = FactoringModel(make_config(), flat_costs(DEAR_TF))
    values = cast("Callable[..., FloatArray]", model._chain_values)

    def unaffordable(*args: object, **kwargs: object) -> FloatArray:
        chains = values(*args, **kwargs)

        return np.full_like(chains, math.inf) if kwargs.get("forced") else chains

    monkeypatch.setattr(model, "_chain_values", unaffordable, raising=True)
    fresh = CompositeProgress(n=10**69 + 1)

    assert model._best_plan(fresh, 70, 0) == (Decision(stage=0), None, None)
    assert model.decide(fresh) == Decision(stage=0)


def test_the_built_in_final_method_is_nfs_above_its_size() -> None:
    """Test that the built-in policy finishes with NFS above DEFAULT_NFS_DIGITS, CADO-NFS first, and SIQS below."""
    both = FactoringModel(make_config(cado_nfs_path="cado-nfs.py", use_nfs_cado=True, use_nfs_yafu=True))

    assert both.default_final(DEFAULT_NFS_DIGITS) == "siqs"
    assert both.default_final(DEFAULT_NFS_DIGITS + 1) == "nfs_cado"
    assert FactoringModel(make_config()).default_final(150) == "siqs"


def test_costs_choose_the_steps_worth_running(costs: CostSource) -> None:
    """Test that a composite runs ECM up to where finishing it costs less, more of it the larger it is."""
    model = FactoringModel(make_config(), costs)
    small, large = plan(model, 60), plan(model, 90)

    assert small[-1] == large[-1] == "final:siqs"
    assert "tf" in small
    assert 0 < sum(step.startswith("ecm") for step in small) < sum(step.startswith("ecm") for step in large)


def test_pretesting_elsewhere_makes_ecm_less_worthwhile(costs: CostSource) -> None:
    """Test that a backend whose composites are mostly pretested gets less ECM than theory gives."""
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("full")] = 0.9
    weights[DEPTHS.index("none")] = 0.1
    theory = plan(FactoringModel(make_config(), costs), 80)
    pretested = plan(FactoringModel(make_config(), costs, weights=weights), 80)

    assert sum(step.startswith("ecm") for step in pretested) < sum(step.startswith("ecm") for step in theory)


def test_pretesting_elsewhere_skips_the_levels_of_ecm_below_those_still_worth_running(costs: CostSource) -> None:
    """Test that where most composites were pretested to t20, ECM starts above theory's level, skipping those below.

    The levels pretesting has covered find too little to pay for themselves, but those above still do.
    """
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("t20")] = 0.9
    weights[DEPTHS.index("none")] = 0.1
    model = FactoringModel(make_config(), costs, weights=weights)
    theory = [int(x.removeprefix("ecm")) for x in plan(FactoringModel(make_config(), costs), 80) if x.startswith("ecm")]
    pretested = [int(x.removeprefix("ecm")) for x in plan(model, 80) if x.startswith("ecm")]
    report = model.report(80)
    first = next(x.stage for x in report.stages if STAGES[x.stage].level is not None and x.run)

    assert pretested
    assert pretested[0] > theory[0] > ECM_MIN_LEVEL
    assert [x.stage for x in report.stages if FIRST_ECM_STAGE <= x.stage < first] == list(range(FIRST_ECM_STAGE, first))
    assert not any(x.run for x in report.stages if FIRST_ECM_STAGE <= x.stage < first)


def test_a_split_reweights_the_depths_by_the_factor_found() -> None:
    """Test that a factor trial factoring found rules out every depth that had trial factoring, for the factors left."""
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("none")] = 0.5
    weights[DEPTHS.index("full")] = 0.5
    model = FactoringModel(make_config(), weights=weights)
    before = CompositeProgress(n=10**59 + 1)

    split = model.split_weights(before, 3, "tf")

    assert split[DEPTHS.index("none")] == pytest.approx(1.0)
    assert split[DEPTHS.index("full")] == pytest.approx(0.0)


def test_a_factor_found_deep_makes_deep_pretesting_no_less_likely() -> None:
    """Test that a factor ECM finds beyond a depth's reach leaves that depth in play, and one within it rules it out."""
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("none")] = 0.5
    weights[DEPTHS.index("t20")] = 0.5
    model = FactoringModel(make_config(), weights=weights)
    before = CompositeProgress(n=10**79 + 1, completed=PRETESTED)
    curves, b1 = ECM_CURVES[30]
    work = EcmWork(b1=b1, curves=curves)

    shallow = model.split_weights(before, 12, work)
    deep = model.split_weights(before, 30, work)

    assert shallow[DEPTHS.index("t20")] < 0.01
    assert deep[DEPTHS.index("t20")] == pytest.approx(0.5, abs=0.05)


def test_a_cofactor_takes_the_depth_weights_kept_with_it(costs: CostSource) -> None:
    """Test that a composite that inherited its work is decided by its own depth weights, not the backend's."""
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("full")] = 1.0
    model = FactoringModel(make_config(), costs, weights=weights)
    n = 10**79 + 1
    fresh = CompositeProgress(n=n, completed=PRETESTED)
    untouched = tuple(cast("list[float]", theoretical_weights().tolist()))

    assert model.decide(fresh).is_final
    assert runs_ecm(model.decide(fresh.for_factor(n).model_copy(update={"depth_weights": untouched})))


def test_a_step_that_costs_more_than_it_saves_is_skipped() -> None:
    """Test that a pretest costing more than it saves is skipped, while the later ones still run."""
    runs = [
        run if run.step != Step("rho") else CostRun(run.step, run.digits, run.log_n, None, 1000.0)
        for run in realistic_runs()
    ]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))

    steps = plan(model, 70)

    assert steps[:2] == ["tf", "pm1"]
    assert "rho" not in steps


def test_tuning_and_production_runs_are_one_source() -> None:
    """Test that a step's cost near a size comes from every run near it, tuning's and production's alike."""
    tuning = [CostRun(Step("siqs"), d, log_n(d), None, 2.0) for d in (100, 102) for _ in range(2)]
    production = [CostRun(Step("siqs"), d, log_n(d), None, 8.0, threads=1) for d in (101, 140) for _ in range(2)]
    model = FactoringModel(make_config(), CostSource.from_runs([*tuning, *production]))

    near_both = model.step_estimate(Step("siqs"), 101)
    near_production = model.step_estimate(Step("siqs"), 140)

    assert near_both is not None
    assert near_both.runs == len(tuning) + 2
    assert 2.0 < near_both.cost < 8.0
    assert near_production is not None
    assert near_production.runs == 2
    assert near_production.cost == pytest.approx(8.0, rel=0.05)
    assert model.step_estimate(Step("siqs"), 120) is None


def test_tuning_batches_and_production_levels_of_ecm_are_one_source() -> None:
    """Test that a level of ECM is costed from tuning's batches and production's whole levels alike, curve by curve.

    Production's runs alone cost a level where tuning has none.
    """
    curves, b1 = ECM_CURVES[30]
    level = ecm_run_curves(curves, AT_ONCE)
    batch = ecm_run_curves(min(curves, ECM_BATCH_CURVES), AT_ONCE)
    runs = [
        *(CostRun(Step("ecm", b1), d, log_n(d), None, 0.04 + batch * 0.01, batch, engines=AVX) for d in (60, 61)),
        *(CostRun(Step("ecm", b1), d, log_n(d), None, 0.04 + level * 0.01, level, engines=AVX) for d in (60, 90)),
    ]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))
    stage = STAGES[FIRST_ECM_STAGE + 30 - ECM_MIN_LEVEL]
    pooled = model.stage_estimate(stage, 60)
    production = model.stage_estimate(stage, 90)

    assert pooled is not None
    assert pooled.runs == 3
    assert pooled.cost == pytest.approx(0.04 + level * 0.01, rel=0.05)
    assert production is not None
    assert production.runs == 1
    assert production.cost == pytest.approx(0.04 + level * 0.01, rel=0.1)


def test_children_cost_more_the_larger_they_are(costs: CostSource) -> None:
    """Test that the expected cost of completing a cofactor grows with its size."""
    model = FactoringModel(make_config(), costs)

    assert model.children_values(40)[0, 0] < model.children_values(60)[0, 0] < model.children_values(80)[0, 0]
    assert model.children_values(1)[0, 0] == 0


def test_a_cofactor_counts_only_the_pretests_it_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a cofactor's cost doesn't count what a pretest it skipped would have ruled out.

    Rho priced out of running, a cofactor skips it, so its chance can't change the cost from any point.
    """
    runs = [
        run if run.step != Step("rho") else CostRun(run.step, run.digits, run.log_n, None, 1000.0)
        for run in realistic_runs()
    ]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))
    blind = FactoringModel(make_config(), CostSource.from_runs(runs))
    rho = STAGES.index(Stage("rho"))
    detect = blind._detect

    def unseeing(stage: int, digits: int, *, following: bool = False) -> FloatArray:
        return detect(stage, digits, following=following) * (stage != rho)

    monkeypatch.setattr(blind, "_detect", unseeing)
    tf = pretests_run([STAGES.index(Stage("tf"))])
    seen = cast("list[list[float]]", model.children_values(60).tolist())
    unseen = cast("list[list[float]]", blind.children_values(60).tolist())

    assert seen[0][0] == pytest.approx(unseen[0][0])
    assert seen[tf][FIRST_ECM_STAGE] == pytest.approx(unseen[tf][FIRST_ECM_STAGE])
    assert seen[tf | 1 << rho][FIRST_ECM_STAGE] != pytest.approx(unseen[tf | 1 << rho][FIRST_ECM_STAGE])


def test_a_cofactor_counts_the_pretests_its_composite_ran_before(
    costs: CostSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that the cofactors of a composite's plans count the pretests it ran before them as run."""
    model = FactoringModel(make_config(), costs)
    child_costs = Mock(wraps=model._child_costs)
    monkeypatch.setattr(model, "_child_costs", child_costs)
    tf = pretests_run([STAGES.index(Stage("tf"))])

    _ = model.decide(CompositeProgress(n=10**69 + 1).after("tf"))

    # The composite's own chains, rather than those of the cofactors valued along the way.
    calls = [x for x in child_costs.call_args_list if x.args[3] == 70]

    assert calls
    assert all(np.all(cast("npt.NDArray[np.intp]", x.args[1]) & tf) for x in calls)


def test_the_model_is_loaded_from_the_runs_recorded(database: StateDatabase) -> None:
    """Test that the model fits its costs from the database, and keeps theory alone when asked to."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model, yafu_version) "
            "VALUES (1, 0, 'tune', 'standard', 'CPU', '3')"
        )
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, tuning, outcome) "
            "VALUES (1, 'siqs', ?, ?, 0, ?, 1, 1, 'split')",
            [(str(10 ** (d - 1) + 1), d, siqs_cost(d)) for d in (50, 55, 60) for _ in range(2)],
        )

    versions = Versions(cpu_model="CPU", yafu="3", cado_nfs=None)
    model = FactoringModel.load(make_config(), database, versions)
    theory = FactoringModel.load(make_config(theoretical_chances=True), database, versions)
    estimate = model.step_estimate(Step("siqs"), 55)

    assert estimate is not None
    assert estimate.cost == pytest.approx(siqs_cost(55), rel=0.25)
    assert list(theory.weights) == [1.0] + [0.0] * (len(DEPTHS) - 1)
    assert theory.efficiency.pooled == pytest.approx(1.0)


def test_the_pretests_are_the_latest_sessions_with_the_cpu_and_yafu(database: StateDatabase) -> None:
    """Test that the model takes how rho and P-1 run from the latest sessions that found each on the CPU and YAFU."""
    vector = (8, 2, 19_460_920)
    unknown = (None, None, None)
    sessions = [
        ("CPU", "3", 3, *vector),
        ("CPU", "3", 8, 0, 0, 14_897_226),
        ("CPU", "3", None, *vector),
        ("CPU", "3", None, *unknown),
        ("CPU", "4", 3, *vector),
        ("Other", "3", 3, *unknown),
    ]

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO sessions (started_at, backend, factoring_mode, cpu_model, yafu_version, rho_polynomials, "
            "pm1_vector_bases, pm1_stage2_bases, pm1_b2) VALUES (0, 'tune', 'standard', ?, ?, ?, ?, ?, ?)",
            sessions,
        )

    versions = Versions(cpu_model="CPU", yafu="3", cado_nfs=None)
    model = FactoringModel.load(make_config(), database, versions, chances=False)
    pretests = YafuPretests(8, Pm1Method(*vector))

    assert latest_pretests(database, versions) == pretests
    assert latest_pretests(database, Versions(cpu_model="CPU", yafu="4", cado_nfs=None)) == YafuPretests(
        3, Pm1Method(*vector)
    )
    assert latest_pretests(database, Versions(cpu_model="Other", yafu="3", cado_nfs=None)) == YafuPretests(
        3, GMP_ECM_PM1
    )
    assert latest_pretests(database, Versions(cpu_model="CPU", yafu="5", cado_nfs=None)) == YafuPretests()
    assert np.array_equal(model._detect(STAGES.index(Stage("rho")), 70), pretest_chance("rho", pretests))
    assert np.array_equal(model._detect(STAGES.index(Stage("pm1")), 70), pretest_chance("pm1", pretests))


def ecm_runs_up_to(level: int) -> list[CostRun]:
    """Give the realistic runs, but ECM only up to a level, as tuning that hasn't reached the levels above has.

    Returns:
        list[CostRun]: The runs.
    """
    top = ECM_CURVES[level][1]

    return [run for run in realistic_runs() if run.step.method != "ecm" or (run.step.b1 or 0) <= top]


def test_a_stage_with_no_cost_is_never_free() -> None:
    """Test that levels of ECM with no fit at any size aren't run on a cofactor, rather than being run for nothing.

    A random 90-digit composite's second-largest factor is often within ECM's reach, which leaves its largest prime,
    but often not, so it costs a fair share of what finishing it outright does, not next to nothing.
    """
    model = FactoringModel(make_config(), CostSource.from_runs(ecm_runs_up_to(25)))
    final = model.step_estimate(Step("siqs"), 90)

    report = model.report(90)

    assert final is not None
    assert report.cost is not None
    assert 0.02 * final.cost < model.children_values(90)[0, 0] < final.cost
    assert 0.02 * final.cost < report.cost < final.cost


def test_a_cofactor_between_runs_far_apart_is_costed_as_the_next_size_with_a_cost() -> None:
    """Test that a cofactor with no final cost near its size is bounded by the nearest larger size's, never free."""
    gap = [run for run in realistic_runs() if run.step.method != "siqs" or not 50 <= run.digits <= 80]
    model = FactoringModel(make_config(), CostSource.from_runs(gap))
    bound = model.step_estimate(Step("siqs"), 80)

    assert model.step_estimate(Step("siqs"), 65) is None
    assert bound is not None
    assert model._cofactor_final_cost(65) == bound.cost
    assert not np.isnan(model.children_values(65)).any()
    assert model.report(90).cost is not None
    assert math.isnan(model._cofactor_final_cost(200))


def test_a_cofactor_with_no_final_cost_at_or_above_it_leaves_the_built_in_policy_to_decide() -> None:
    """Test that where a cofactor a step may leave has no final cost at its size or above, the policy decides.

    Finding a factor whose cofactor has no cost would otherwise be valued as finishing the composite for free.
    """
    nfs = [CostRun(Step("nfs_yafu"), d, log_n(d), None, 1000.0) for d in range(88, 101, 2) for _ in range(2)]
    runs = [*(run for run in realistic_runs() if run.step.method != "siqs"), *nfs]
    model = FactoringModel(make_config(use_nfs_yafu=True), CostSource.from_runs(runs))
    progress = CompositeProgress(n=10**94 + 1, completed=PRETESTED)

    assert model.step_estimate(Step("nfs_yafu"), 95) is not None
    assert np.isnan(model.children_values(70)).all()
    assert model.report(95).cost is None
    assert model.decide(progress) == Decision(stage=FIRST_ECM_STAGE)


def test_a_stage_with_no_cost_near_the_size_follows_the_built_in_policy() -> None:
    """Test that an untuned stage the built-in policy runs is run without being valued, and isn't planned past."""
    runs = [run for run in realistic_runs() if run.step.method != "rho"]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))
    after_tf = CompositeProgress(n=10**69 + 1, completed=frozenset({"tf"}))

    assert model.decide(after_tf) == Decision(stage=1)
    assert model.decide(after_tf.after("rho")) != Decision(stage=1)


def test_a_fresh_plan_follows_the_built_in_policy_where_it_decides_within_a_plan() -> None:
    """Test that a fresh plan, which takes a plan's stages together, decides again where the built-in policy would.

    With no cost for rho, the plan from the start skips it, but deciding again after trial factoring, as a composite
    does, the built-in policy runs it, and the plan says rho's lack of a cost is why, as the analyzer shows.
    """
    runs = [run for run in realistic_runs() if run.step.method != "rho"]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))
    fresh = model.fresh_plan(70)

    assert [x.stage for x in fresh.stages][:2] == [0, 1]
    assert fresh.lacking == (Step("rho"),)
    assert any(x.stage == 1 and x.run and x.estimate is None for x in model.report(70).stages)


@pytest.mark.parametrize(
    ("untuned", "position", "lacking"),
    [({"siqs"}, 0, Step("siqs")), ({"rho"}, 1, Step("rho"))],
    ids=["final", "stage"],
)
def test_a_fresh_plan_says_which_step_lacking_a_cost_has_the_built_in_policy_decide(
    untuned: set[str], position: int, lacking: Step
) -> None:
    """Test that a fresh plan names the step whose lack of a cost has the built-in policy decide, and only that.

    With no final method's cost near the size, the final method is named wherever the policy decides, the stages it
    runs having costs; with only rho untuned, rho is, as the stage the policy runs after trial factoring.
    """
    runs = [run for run in realistic_runs() if run.step.method not in untuned]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))

    assert model.final_order(70)[0] == "siqs"
    assert model._lacking(70, position, tf_due=position == 0) == lacking
    assert model.fresh_plan(70).lacking == (lacking,)


def test_a_stage_out_of_reach_is_costed_as_at_its_smallest_full_runs_wherever_below() -> None:
    """Test that a stage whose tuning runs mostly found the factor is costed there and below, not by the policy.

    Rho's three tuning runs at 60 digits each found the factor, so it is out of reach there and at every size below,
    whose factors are smaller still, and is costed as at 66 digits, the smallest it ran in full at, even far below. A
    level of ECM is out of reach wherever a lower level is. Production's runs that found a factor, on composites that
    aren't balanced, show nothing, and runs in full more than FOUND_CLAMP_DIGITS above leave the stage with no cost.
    """
    rho = [
        *(CostRun(Step("rho"), 60, log_n(60), None, 0.01, stopped=True, tuning=True) for _ in range(3)),
        *(CostRun(Step("rho"), d, log_n(d), None, 0.2) for d in range(66, 71) for _ in range(2)),
        *(CostRun(Step("pm1"), 60, log_n(60), None, 0.01, stopped=True) for _ in range(3)),
        *(CostRun(Step("pm1"), d, log_n(d), None, 0.05) for d in range(66, 71) for _ in range(2)),
    ]
    low_b1, b1 = ECM_CURVES[ECM_MIN_LEVEL + 1][1], ECM_CURVES[ECM_MIN_LEVEL + 5][1]
    ecm = [
        *(
            CostRun(Step("ecm", low_b1), 60, log_n(60), None, 0.01, 8, stopped=True, engines=AVX, tuning=True)
            for _ in range(3)
        ),
        *(CostRun(Step("ecm", b1), d, log_n(d), None, 0.1, 8, engines=AVX) for d in range(66, 71) for _ in range(2)),
    ]
    bounds = {b1: [EcmBound(66, 100 * b1, AVX)]}
    model = FactoringModel(make_config(), CostSource.from_runs([*rho, *ecm]), ecm_bounds=bounds)
    level = STAGES[FIRST_ECM_STAGE + 5]

    assert model.reach(Step("rho")) == 60
    assert model.stage_estimate(STAGES[1], 60) == model.stage_estimate(STAGES[1], 66)
    assert model.stage_estimate(STAGES[1], 40) == model.stage_estimate(STAGES[1], 66)
    assert model.stage_estimate(STAGES[2], 60) is None
    assert model.reach(Step("ecm", b1)) == 60
    assert model.stage_estimate(level, 60) == model.stage_estimate(level, 66)
    assert model.stage_estimate(STAGES[FIRST_ECM_STAGE], 60) is None

    far = [run for run in rho if run.step == Step("rho") and run.stopped] + [
        CostRun(Step("rho"), d, log_n(d), None, 0.2) for d in range(60 + FOUND_CLAMP_DIGITS + 1, 80)
    ]

    assert FactoringModel(make_config(), CostSource.from_runs(far)).stage_estimate(STAGES[1], 60) is None


def test_a_level_of_ecm_is_costed_from_the_runs_of_the_engines_it_is_planned_with() -> None:
    """Test that a level's reach and a cofactor's clamped size follow the runs of the pair it plans, not another's.

    A machine with runs of AVX-ECM at smaller sizes and of GMP-ECM at larger ones, now running GMP-ECM, costs a level
    only near the latter's runs, and a small cofactor's at their smallest size.
    """
    b1 = ECM_CURVES[30][1]
    curves = level_curves(30, 100 * b1)
    gmp: Engines = ("gmp-ecm", "gmp-ecm")
    runs = [
        *(CostRun(Step("ecm", b1), 48, log_n(48), None, 0.04 + 8 * 0.01, 8, engines=AVX) for _ in range(3)),
        *(CostRun(Step("ecm", b1), 60, log_n(60), None, 0.04 + 8 * 0.15, 8, engines=gmp) for _ in range(3)),
    ]
    bounds = {b1: [EcmBound(60, 100 * b1, gmp)]}
    model = FactoringModel(make_config(), CostSource.from_runs(runs), ecm_bounds=bounds)
    stage = STAGES[FIRST_ECM_STAGE + 30 - ECM_MIN_LEVEL]
    at_sixty = model.stage_estimate(stage, 60)
    cofactor = model.stage_estimate(stage, 30, strict=False)

    assert model.stage_estimate(stage, 52) is None
    assert model.stage_estimate(stage, 57) is not None
    assert at_sixty is not None
    assert cofactor == at_sixty
    assert at_sixty.cost == pytest.approx(0.04 + curves * 0.15, rel=0.1)


def test_planned_ecm_uses_the_b2_and_engines_runs_had(database: StateDatabase) -> None:
    """Test that planned curves of a B1 are taken to have the B2 and engines of its runs nearest the size.

    A level's own curves are those that alone reach its t-level with that B2.
    """
    b1 = ECM_CURVES[20][1]
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model, yafu_version) "
            "VALUES (1, 0, 'tune', 'standard', 'CPU', '3')"
        )
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, threads, tuning, outcome, ecm_b1, ecm_b2, "
            "ecm_curves, ecm_stage1_engine, ecm_stage2_engine) "
            "VALUES (1, 'ecm', '1001', ?, 0, 1, 1, 'no_factor', ?, ?, 8, 'avx-ecm', 'avx-ecm')",
            [(50, b1, 100 * b1), (90, b1, 200 * b1), (90, b1, 150 * b1)],
        )

    bounds = load_ecm_bounds(database, Versions(cpu_model="CPU", yafu="3", cado_nfs=None))
    model = FactoringModel(make_config(), ecm_bounds=bounds)
    stage = FIRST_ECM_STAGE + 20 - ECM_MIN_LEVEL

    assert sorted((x.digits, x.b2) for x in bounds[b1]) == [(50, 100 * b1), (90, 150 * b1)]
    # AVX-ECM runs no fewer than AT_ONCE curves.
    for digits, b2 in ((85, 150 * b1), (55, 100 * b1)):
        curves = ecm_run_curves(level_curves(20, b2), AT_ONCE)
        assert model._detect(stage, digits) == pytest.approx(ecm_chance(b1, b2, curves))


def test_a_size_as_near_two_with_bounds_takes_the_smallers(database: StateDatabase) -> None:
    """Test that a size midway between two with runs of a B1 takes the smaller's bounds, whichever ran first."""
    b1 = ECM_CURVES[20][1]
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model, yafu_version) "
            "VALUES (1, 0, 'tune', 'standard', 'CPU', '3')"
        )
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, threads, tuning, outcome, ecm_b1, ecm_b2, "
            "ecm_curves) VALUES (1, 'ecm', '1001', ?, 0, 1, 1, 'no_factor', ?, ?, 8)",
            [(90, b1, 200 * b1), (50, b1, 100 * b1)],
        )

    bounds = load_ecm_bounds(database, Versions(cpu_model="CPU", yafu="3", cado_nfs=None))

    assert [x.digits for x in bounds[b1]] == [50, 90]


def test_decisions_are_cached_by_the_depth_weights_too(costs: CostSource) -> None:
    """Test that two composites with the same work but different depth weights are decided apart."""
    n = 10**79 + 1
    base = CompositeProgress(n=n, completed=PRETESTED)
    untouched = base.model_copy(update={"depth_weights": tuple(float(x == "none") for x in DEPTHS)})
    pretested = base.model_copy(update={"depth_weights": tuple(float(x == "full") for x in DEPTHS)})
    model = FactoringModel(make_config(), costs)

    assert runs_ecm(model.decide(untouched))
    assert model.decide(pretested).is_final


def test_decisions_are_cached_by_the_reported_t_level_too(costs: CostSource) -> None:
    """Test that two composites at the same position but with different reported t-levels are decided apart.

    t24.3 and t24.9 both cover ECM up to level 21, but leave different chances of a factor.
    """
    n = 10**79 + 1
    base = CompositeProgress(n=n, completed=PRETESTED)
    lower, higher = (base.model_copy(update={"reported_t_level": t}) for t in (24.3, 24.9))
    model = FactoringModel(make_config(), costs)

    assert stage_position(lower) == stage_position(higher)
    assert runs_ecm(model.decide(base))
    assert model.decide(lower).is_final

    _ = model.decide(higher)

    assert len(model._decisions) == 3


def test_depth_weights_for_other_depths_are_ignored(costs: CostSource) -> None:
    """Test that weights kept for a different set of depths give way to the backend's, rather than failing."""
    model = FactoringModel(make_config(), costs)
    progress = CompositeProgress(n=10**79 + 1, completed=PRETESTED)

    assert model.decide(progress.model_copy(update={"depth_weights": (0.5, 0.5)})) == model.decide(progress)


def test_costs_below_the_runs_are_those_of_the_smallest_size_run() -> None:
    """Test that a fit isn't extrapolated below the sizes it has runs at, where it can bend either way."""
    runs = [CostRun(Step("siqs"), d, log_n(d), None, siqs_cost(d)) for d in (40, 50, 60, 70) for _ in range(2)]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))
    smallest = model.step_estimate(Step("siqs"), 40)

    assert smallest is not None
    assert model.step_estimate(Step("siqs"), 10, strict=False) == smallest


def test_the_report_follows_the_plan_through_ecm(costs: CostSource) -> None:
    """Test that a report runs the stages the plan does, ECM included, up to the first skipped after the last run.

    Every stage up to the last run is reported, those skipped included.
    """
    model = FactoringModel(make_config(), costs)
    report = model.report(70)
    run = [STAGES[x.stage] for x in report.stages if x.run]
    last_run = max(x.stage for x in report.stages if x.run)

    assert [x.method for x in run[:3]] == ["tf", "rho", "pm1"]
    assert len(run) > FIRST_ECM_STAGE
    assert [x.stage for x in report.stages] == list(range(last_run + 2))
    assert not report.stages[-1].run
    assert report.final == Decision(final_method="siqs")
    assert report.cost is not None
    assert all(0 <= x.chance <= 1 for x in report.stages)


@pytest.mark.parametrize("pretested", [False, True])
@pytest.mark.parametrize("digits", [40, 70, 80, 90, 100])
def test_the_fresh_plan_follows_the_report(costs: CostSource, digits: int, *, pretested: bool) -> None:
    """Test that a fresh composite's plan runs the stages the report does, with the same chances and final method.

    With pretesting elsewhere, the plan skips levels of ECM, and deciding again after a level may skip more.
    """
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[DEPTHS.index("t20")] = 0.9
    weights[DEPTHS.index("none")] = 0.1
    model = FactoringModel(make_config(), costs, weights=weights if pretested else None)
    report = model.report(digits)
    fresh = model.fresh_plan(digits)

    assert [(x.stage, x.chance) for x in fresh.stages] == [(x.stage, x.chance) for x in report.stages if x.run]
    assert fresh.final_method == report.final.final_method
    assert fresh.cost == report.cost


def test_the_fresh_plan_follows_the_built_in_policy_where_a_stage_has_no_cost() -> None:
    """Test that where stages have no cost, the plan of a fresh composite runs what the built-in policy does."""
    model = FactoringModel(make_config(), flat_costs({"siqs": 1.0}))
    fresh = model.fresh_plan(60)

    assert [STAGES[x.stage].method for x in fresh.stages[:FIRST_ECM_STAGE]] == ["tf", "rho", "pm1"]
    assert [STAGES[x.stage].level for x in fresh.stages[FIRST_ECM_STAGE:]] == list(range(ECM_MIN_LEVEL, 21))
    assert fresh.final_method == "siqs"
    assert fresh.cost is None


def test_the_report_starts_after_a_reported_pretest(costs: CostSource) -> None:
    """Test that a report for a composite with a reported pretest starts after the levels it covers, knowing it ran.

    Trial factoring, which the backend doesn't report, comes first all the same.
    """
    model = FactoringModel(make_config(), costs)
    pretested = model.report(70, 17.5)
    start = stage_position(CompositeProgress(n=10**69 + 1, reported_t_level=17.5))
    unknown = model.posterior(CompositeProgress(n=10**69 + 1, completed=PRETESTED), 70)
    chance = unknown.split_chance(model._detect(start, 70))

    assert start == FIRST_ECM_STAGE + 18 - ECM_MIN_LEVEL
    assert pretested.stages[0].stage == 0
    assert pretested.stages[0].run
    assert pretested.stages[1].stage == start
    assert pretested.stages[1].chance < chance
    assert pretested.cost is not None


def test_any_step_with_a_cost_near_a_size_counts_as_data() -> None:
    """Test that a model with only a level of ECM costed near a size has costs there, and one with none hasn't."""
    curves, b1 = ECM_CURVES[20]
    runs = [CostRun(Step("ecm", b1), d, log_n(d), None, 5.0, units=curves) for d in (60, 62) for _ in range(2)]
    model = FactoringModel(make_config(), CostSource.from_runs(runs))

    assert model.has_costs(61)
    assert not model.has_costs(90)


def test_the_report_follows_the_curves_production_would_record(costs: CostSource) -> None:
    """Test that the report's steps after a level of ECM follow from the curves production would record, B2 included."""
    model = FactoringModel(
        make_config(),
        costs,
        ecm_bounds={b1: [EcmBound(70, 100 * b1, ("avx-ecm", "avx-ecm"))] for _, b1 in ECM_CURVES.values()},
    )
    report = model.report(70)
    progress = CompositeProgress(n=int("1" + "0" * 68 + "1"))
    expected: list[int] = []

    for _ in range(len(STAGES)):
        decision = model.decide(progress)

        if decision.stage is None:
            break

        expected.append(decision.stage)
        level = STAGES[decision.stage].level
        progress = (
            progress.after(cast("PretestMethod", STAGES[decision.stage].method))
            if level is None
            else progress.after_ecm(model.planned_work(level, 70, model.curves_left(progress, level, 70)))
        )

    assert [x.stage for x in report.stages if x.run] == expected


def threaded_model(source: CostSource, job_limit: float | None, max_threads: int = 8) -> FactoringModel:
    """Build a model of some CPUs, eight by default, with CADO-NFS enabled and a job limit.

    Returns:
        FactoringModel: The model.
    """
    config = make_config(max_threads=max_threads, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)

    return FactoringModel(config, source, job_limit=job_limit)


def test_a_final_method_too_long_for_the_job_limit_is_costed_on_the_threads_it_needs() -> None:
    """Test that a final method runs on the fewest threads that bring it within the job limit, costing more on them.

    At the default serial share of 10%, 1000s on one thread take 325s on four and 280s on five, costing 1400s of a CPU.
    """
    model = threaded_model(flat_costs({"siqs": 1000.0}), 300.0)

    estimate = model.final_estimate("siqs", 100)

    assert estimate is not None
    assert estimate.threads == 5
    assert estimate.cost == pytest.approx(1400.0, rel=0.02)
    assert estimate.wall_time == pytest.approx(280.0, rel=0.02)
    assert estimate.run_range is not None
    assert estimate.run_range[0] < estimate.cost < estimate.run_range[1]


@pytest.mark.parametrize(("job_limit", "max_threads"), [(None, 8), (1100.0, 8), (300.0, 1)])
def test_a_final_method_runs_on_one_thread_without_a_job_limit_within_it_or_with_one_cpu(
    job_limit: float | None, max_threads: int
) -> None:
    """Test that a method within the job limit, with none, or with one CPU, runs on one thread at its single cost."""
    model = threaded_model(flat_costs({"siqs": 1000.0}), job_limit, max_threads)
    estimate = model.final_estimate("siqs", 100)

    assert estimate is not None
    assert estimate.threads == 1
    assert estimate.cost == pytest.approx(1000.0, rel=0.02)


def test_with_one_cpu_every_job_needs_one() -> None:
    """Test that with one CPU, a job needs it alone, whatever its deadline, even with no estimate above 95 digits."""
    model = threaded_model(flat_costs({"siqs": 1000.0}), 300.0, max_threads=1)

    assert model.job_threads([("siqs", 100)], time_left=1.0) == 1
    assert model.job_threads([("nfs_cado", 140)]) == 1


def test_a_final_method_beyond_the_job_limit_on_every_cpu_runs_on_them_all() -> None:
    """Test that a method that would outlast the job limit however many threads it has is given every CPU."""
    estimate = threaded_model(flat_costs({"siqs": 1000.0}), 50.0).final_estimate("siqs", 100)

    assert estimate is not None
    assert estimate.threads == 8


def test_the_method_that_scales_better_is_chosen_where_both_need_threads() -> None:
    """Test that the final methods are compared at their costs on the threads the job limit has them need.

    CADO-NFS is cheaper on one thread, but its runs on eight show half of it serial, so within 300s it costs far more.
    """
    costs = scaled_costs({"siqs": (1000.0, 0.0), "nfs_cado": (700.0, 0.5)})

    assert threaded_model(costs, None).final_order(100) == ["nfs_cado", "siqs"]
    assert threaded_model(costs, 300.0).final_order(100) == ["siqs", "nfs_cado"]
    assert threaded_model(costs, 300.0).fallbacks(100, "siqs") == []


def test_a_job_is_given_the_cpus_to_finish_before_its_deadline() -> None:
    """Test that a job with a deadline needs the threads on which a long run still ends before it, up to every CPU.

    SIQS scales perfectly here, so 1000s need four threads within the 300s job limit, and more to end, at the high
    end of a run's interval, before a nearer deadline.
    """
    model = threaded_model(scaled_costs({"siqs": (1000.0, 0.0)}), 300.0)
    estimate = model.step_estimate(Step("siqs"), 100, threads=8)
    assert estimate is not None
    assert estimate.run_range is not None
    high = estimate.run_range[1]

    assert model.job_threads([("siqs", 100)]) == 4
    assert model.job_threads([("siqs", 100)], time_left=high / 4) == 4
    assert model.job_threads([("siqs", 100)], time_left=high / 6) == 6
    assert model.job_threads([("siqs", 100)], time_left=high / 7.5) == 8
    assert model.job_threads([("siqs", 100)], time_left=1.0) == 8

    # Two runs one after another must both end before the deadline.
    assert model.job_threads([("siqs", 100), ("siqs", 90)], time_left=high / 3) == 6
    assert model.job_threads([], time_left=1.0) == 1


def test_a_job_with_no_estimate_needs_every_cpu_where_nfs_is_due_and_one_far_from_runs_is_projected() -> None:
    """Test that a method with no runs needs every CPU above 95 digits, and one with a far fit is sized by it.

    Below 95 digits, one with no runs needs one CPU. One with runs only far from the size is sized by its cost there
    projected from them.
    """
    model = threaded_model(flat_costs({"siqs": 1000.0}), 300.0)
    fit = cast("CostFit", flat_costs({"siqs": 1000.0}).fits[Step("siqs")])
    expected = JobSizing(8, 300.0).threads(fit.project(140).cost, ThreadScaling())

    assert model.job_threads([("nfs_cado", 90)]) == 1
    assert model.job_threads([("nfs_cado", DEFAULT_NFS_DIGITS)]) == 1
    assert model.job_threads([("nfs_cado", DEFAULT_NFS_DIGITS + 1)]) == 8
    assert model.job_threads([("nfs_cado", 90), ("siqs", 100)]) == 5
    assert model.job_threads([("nfs_cado", 96), ("siqs", 100)]) == 8
    assert model.job_threads([("nfs_cado", 96)], time_left=1.0) == 8
    assert model.job_threads([("yafu", 96)]) == 8
    assert model.final_estimate("siqs", 140) is None
    assert model.job_threads([("siqs", 140)]) == expected > 1


def test_a_job_cannot_finish_only_if_even_its_shortest_likely_run_on_every_cpu_is_too_long() -> None:
    """Test that a method is sure to outlast the time left only if it would on every CPU, scaling perfectly.

    Its single-threaded cost is taken as the largest lower bound its runs' threads give, the low end on each divided
    by them, even where a serial share is measured, and it is never sure to outlast it unless its estimate is from
    runs near the size and within the sizes they cover.
    """
    assumed = threaded_model(flat_costs({"siqs": 1000.0}), 300.0)
    measured = threaded_model(scaled_costs({"siqs": (1000.0, 0.5)}), 300.0)
    single = assumed.step_estimate(Step("siqs"), 100)
    one, eight = (measured.step_estimate(Step("siqs"), 100, threads=t) for t in (1, 8))
    assert single is not None
    assert single.run_range is not None
    assert one is not None
    assert one.run_range is not None
    assert eight is not None
    assert eight.run_range is not None
    bound = max(one.run_range[0], eight.run_range[0] / 8) / 8

    assert assumed.cannot_finish("siqs", 100, single.run_range[0] / 8 * 0.99)
    assert not assumed.cannot_finish("siqs", 100, single.run_range[0] / 8 * 1.01)
    assert measured.cannot_finish("siqs", 100, bound * 0.99)
    assert not measured.cannot_finish("siqs", 100, bound * 1.01)
    assert not assumed.cannot_finish("siqs", 140, 1.0)
    assert not assumed.cannot_finish("siqs", 122, 1.0)
    assert not assumed.cannot_finish("nfs_cado", 100, 1.0)


def test_an_interval_beyond_the_runs_neither_skips_a_number_nor_takes_every_cpu() -> None:
    """Test that at the edge of a method's reach, where its interval spans every time, only the estimate is used.

    SIQS has a single run, at 100 digits. At 104 its estimate rests on the slope's prior, so a deadline twice the
    estimate needs no more CPUs than the job limit gives, even though the interval reaches beyond it, and a deadline
    below even its low end doesn't make the number one that can't be finished, nor does one run at its own size.
    """
    runs = [CostRun(Step("siqs"), 100, log_n(100), None, 100.0)]
    model = threaded_model(CostSource.from_runs(runs), 300.0)
    edge = model.step_estimate(Step("siqs"), 104)
    assert edge is not None
    assert edge.run_range is not None
    assert edge.run_range[1] > 2 * edge.cost

    assert model.job_threads([("siqs", 104)], time_left=2 * edge.cost) == 1
    assert not model.cannot_finish("siqs", 104, edge.run_range[0] / 10)
    assert not model.cannot_finish("siqs", 100, 1.0)


@pytest.mark.parametrize(("count", "skips"), [(1, False), (2, False), (3, True)])
def test_a_number_is_never_skipped_on_one_or_two_runs(count: int, *, skips: bool) -> None:
    """Test that a method needs MIN_SKIP_RUNS runs near a size before a number may be judged sure to outlast it."""
    runs = [CostRun(Step("siqs"), 100, log_n(100), None, 1000.0)] * count
    model = threaded_model(CostSource.from_runs(runs), 300.0)

    assert MIN_SKIP_RUNS == 3
    assert model.cannot_finish("siqs", 100, 1.0) == skips


def weakly_scaled_runs() -> list[CostRun]:
    """Make 36 noisy runs of SIQS at 96 to 104 digits on one and two threads, 3000s a run at 100, 2% of it serial.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(5)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)

    return [
        CostRun(
            Step("siqs"),
            d,
            log_n(d),
            None,
            3000.0 * math.exp(0.08 * (d - 100)) * (1 + 0.02 * (t - 1)) * math.exp(rng.gauss(0, 0.08)),
            threads=t,
        )
        for d in range(96, 105)
        for t in (1, 2)
        for _ in range(2)
    ]


def test_a_weakly_measured_share_does_not_skip_a_number_that_could_finish() -> None:
    """Test that a serial share fitted from runs on one and two threads isn't carried to every CPU to skip a number.

    The share is fitted at about 5%, above the true 2%, which on 32 CPUs would put the run well above the 152s it
    takes. Perfect scaling bounds it from below instead, so the number isn't skipped even with the time the mean run
    would take scaling perfectly, only with far less.
    """
    model = threaded_model(CostSource.from_runs(weakly_scaled_runs()), 600.0, max_threads=32)
    true_wall = 3000.0 * (0.02 + 0.98 / 32)

    assert not model.cannot_finish("siqs", 100, true_wall)
    assert not model.cannot_finish("siqs", 100, 3000.0 / 32)
    assert model.cannot_finish("siqs", 100, true_wall / 10)


def test_a_measured_shares_uncertainty_counts_against_a_deadline() -> None:
    """Test that where the serial share is measured, a deadline is met at the high end of the fit at the threads.

    That high end, holding the share's uncertainty, reaches further than the spread of runs on one thread does at the
    share fitted, so the job needs more CPUs than that alone would give it.
    """
    model = threaded_model(CostSource.from_runs(weakly_scaled_runs()), 600.0, max_threads=32)
    sized = model._sizing_estimate("siqs", 100)
    assert sized is not None
    assert sized.spread is not None
    assert sized.estimate.scaling is not None
    at = model.step_estimate(Step("siqs"), 100, threads=16)
    assert at is not None
    assert at.run_range is not None
    spread_only = sized.estimate.cost * sized.spread[1] * sized.estimate.scaling.wall_factor(16)
    high = at.run_range[1] / 16
    assert high > spread_only

    threads = model.job_threads([("siqs", 100)], time_left=high)

    assert threads >= 16
    assert model.job_threads([("siqs", 100)], time_left=spread_only) > threads
    assert model._longest(sized, threads) <= high


def test_a_size_whose_runs_all_had_several_threads_is_costed_on_them_from_those_runs() -> None:
    """Test that where every run near a size had four threads, a method sized for four costs what those runs did.

    The serial share isn't measured, but cancels out on the threads the runs had, so the interval there is narrower
    than on one thread, inferred from them through the share's prior.
    """
    model = threaded_model(scaled_costs({"siqs": (1000.0, 0.1)}, threads=(4,)), 330.0)
    estimate = model.final_estimate("siqs", 100)
    single = model.step_estimate(Step("siqs"), 100)

    assert estimate is not None
    assert estimate.threads == 4
    assert estimate.cost == pytest.approx(1300.0, rel=0.02)
    assert estimate.run_range is not None
    assert single is not None
    assert single.run_range is not None
    assert estimate.run_range[1] / estimate.run_range[0] < single.run_range[1] / single.run_range[0]


def test_a_job_limit_above_every_cost_decides_as_without_one(costs: CostSource) -> None:
    """Test that a job limit no run comes near leaves every final method on one thread, deciding as with none.

    A short job limit does change the costs, which shows the comparison would see a difference.
    """
    unlimited = FactoringModel(make_config(max_threads=8), costs)
    generous = FactoringModel(make_config(max_threads=8), costs, job_limit=1e12)
    short = FactoringModel(make_config(max_threads=8), costs, job_limit=60.0)

    for digits in (70, 110):
        assert plan(generous, digits) == plan(unlimited, digits)
        assert generous.report(digits) == unlimited.report(digits)
        assert generous.final_order(digits) == unlimited.final_order(digits)
        assert np.array_equal(generous.children_values(digits), unlimited.children_values(digits), equal_nan=True)

    assert short.report(110).cost != unlimited.report(110).cost


def test_a_model_loaded_without_chances_fits_only_the_costs(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase
) -> None:
    """Test that a model loaded for yafu mode, which chooses no steps, takes theory's chances, fitting none."""
    monkeypatch.setattr("factortool.model.fit_ecm_efficiency", Mock(side_effect=AssertionError("fitted")))

    model = FactoringModel.load(make_config(), database, Versions(None, None, None), chances=False, job_limit=300.0)

    assert np.array_equal(model.weights, theoretical_weights())
    assert model._sizing.job_limit == pytest.approx(300.0)


def ecm_level_model(curve_cost: float, level: int = 30) -> FactoringModel:
    """Build a model whose runs of a level of ECM at 60 digits cost a start-up of 0.04 s and a cost a curve.

    Returns:
        FactoringModel: The model.
    """
    curves, b1 = ECM_CURVES[level]
    batches = [ecm_run_curves(min(curves, ECM_BATCH_CURVES), AT_ONCE), ecm_run_curves(curves, AT_ONCE)]
    runs = [
        *(
            CostRun(Step("ecm", b1), d, log_n(d), None, 0.04 + batch * curve_cost, batch, engines=AVX)
            for d in (60, 61)
            for batch in batches
        ),
    ]

    return FactoringModel(make_config(), CostSource.from_runs(runs))


def test_a_level_of_ecm_estimated_within_a_chunk_is_one_chunk_of_its_curves() -> None:
    """Test that a level estimated to take no longer than a chunk is one, of the curves as asked, which YAFU rounds."""
    curves = ECM_CURVES[30][0]

    assert ecm_level_model(0.01).ecm_chunks(30, 60, curves) == (curves,)


def test_a_long_level_of_ecm_is_divided_into_even_chunks_of_about_a_minute() -> None:
    """Test that a level estimated to take longer than a chunk is divided into as few even chunks as take a minute.

    Each chunk is a whole number of AVX-ECM's batches, and together they run the curves as YAFU would round them.
    """
    curves = ECM_CURVES[30][0]
    rounded = ecm_run_curves(curves, AT_ONCE)
    chunks = ecm_level_model(1.0).ecm_chunks(30, 60, curves)

    # A minute is 7.5 batches of 8 curves at a second each, so the 43 batches make six chunks, one of 8 and five of 7.
    assert chunks == (8 * AT_ONCE, *(7 * AT_ONCE,) * 5)
    assert sum(chunks) == rounded
    assert all(chunk * 1.0 <= ECM_CHUNK_SECONDS * 1.1 for chunk in chunks)


def test_a_level_of_ecm_with_no_estimate_is_one_chunk() -> None:
    """Test that a level with no estimate at a size isn't divided, as the curves YAFU rounds a chunk to aren't known."""
    curves = ECM_CURVES[30][0]

    assert FactoringModel(make_config()).ecm_chunks(30, 60, curves) == (curves,)
    assert ecm_level_model(1.0).ecm_chunks(30, 90, curves) == (curves,)


def partly_run(level: int, done: int, n: int) -> CompositeProgress:
    """Give a composite's progress once it has had every level of ECM below one, and some curves of that one.

    Returns:
        CompositeProgress: The progress.
    """
    work = (*schedule_work(level - 1), *([EcmWork(b1=ECM_CURVES[level][1], curves=done)] if done else []))

    return CompositeProgress(n=n, completed=frozenset({"tf", "rho", "pm1"}), ecm_work=work)


def test_a_level_of_ecm_run_in_part_costs_only_the_curves_left() -> None:
    """Test that a composite at a level of ECM it has run in part is costed for, and given the chances of, the rest."""
    model = ecm_level_model(1.0)
    stage = FIRST_ECM_STAGE + 30 - ECM_MIN_LEVEL
    n = int("1" + "0" * 58 + "1")
    progress = partly_run(30, 100, n)
    curves_left = model.curves_left(progress, 30, 60)

    partial = model._partial_stages(progress, 60, stage_position(progress))
    full = model.stage_estimate(STAGES[stage], 60)
    left = model._work_estimate(model.planned_work(30, 60, curves_left), 60, strict=True)

    # The levels below and the curves run at its B1 both go toward its t-level.
    assert curves_left < ladder_curves(30) - 100 + AT_ONCE
    assert full is not None
    assert left is not None
    assert min(partial) == stage
    assert partial[stage][0] == left.cost
    assert partial[stage][0] < full.cost / 4
    assert float(partial[stage][1].sum()) < float(model._detect(stage, 60).sum())


def test_a_level_skipped_up_to_and_run_in_part_costs_only_the_curves_left(costs: CostSource) -> None:
    """Test that a level run in part above a composite's position, as one its plan skipped up to, costs only the rest.

    Its curves count for the levels below it that need no more, and the levels between and above are run in part too.
    """
    model = FactoringModel(make_config(), costs)
    digits, level = 80, 23
    curves, b1 = ECM_CURVES[level]
    done = 15
    progress = CompositeProgress(
        n=int("1" + "0" * (digits - 2) + "1"), completed=PRETESTED, ecm_work=(EcmWork(b1=b1, curves=done),)
    )
    position = stage_position(progress)
    stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL
    curves_left = model.curves_left(progress, level, digits)
    left = model._work_estimate(model.planned_work(level, digits, curves_left), digits, strict=True)

    partial = model._partial_stages(progress, digits, position)

    assert left is not None
    assert FIRST_ECM_STAGE < position < stage
    assert curves_left < curves
    assert partial[stage][0] == left.cost
    assert set(range(position, stage + 1)) <= set(partial)


def test_a_plan_costs_its_first_level_by_the_curves_left_and_the_rest_by_the_ladder(
    monkeypatch: pytest.MonkeyPatch, costs: CostSource
) -> None:
    """Test that a plan values its first level by the curves left on the composite, and each after it by the ladder.

    A composite interrupted in a level its plan skipped up to is at a position below it, with the levels between and
    above it run in part by its curves, but a level that follows another runs only what the levels below it leave.
    """
    model = FactoringModel(make_config(), costs)
    left = FactoringModel(make_config(), costs)
    digits, level = 80, 23
    _, b1 = ECM_CURVES[level]
    progress = CompositeProgress(
        n=int("1" + "0" * (digits - 2) + "1"), completed=PRETESTED, ecm_work=(EcmWork(b1=b1, curves=15),)
    )
    position = stage_position(progress)
    plan = list(range(position, FIRST_ECM_STAGE + level - ECM_MIN_LEVEL + 3))
    posterior = model.posterior(progress, digits)
    partial = model._partial_stages(progress, digits, position)
    detect, cost = left._detect, left._stage_cost

    following_at: dict[int, bool] = {}

    def detect_left(stage: int, size: int, *, following: bool = False) -> FloatArray:
        if size == digits:
            following_at[stage] = following

        return partial[stage][1] if size == digits and not following else detect(stage, size, following=following)

    def cost_left(stage: int, size: int, *, strict: bool, following: bool = False) -> float:
        if size == digits and not following:
            return partial[stage][0]

        return cost(stage, size, strict=strict, following=following)

    monkeypatch.setattr(left, "_detect", detect_left, raising=True)
    monkeypatch.setattr(left, "_stage_cost", cost_left, raising=True)
    final = 1000.0

    assert all(x in partial for x in plan)
    assert model._chain_values(posterior, [plan], final, digits, strict=True, partial=partial).tolist() == (
        left._chain_values(posterior, [plan], final, digits, strict=True).tolist()
    )
    assert following_at == {stage: stage != plan[0] for stage in plan}


def test_a_level_following_another_is_costed_by_the_ladder(costs: CostSource) -> None:
    """Test that a level of ECM run after the one below it costs the curves the ladder leaves, fewer than its own."""
    model = FactoringModel(make_config(), costs)
    digits, level = 90, 30
    stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL
    work = model._ladder(digits)[level]
    alone = model._stage_cost(stage, digits, strict=True)
    following = model._stage_cost(stage, digits, strict=True, following=True)

    assert work is not None
    assert (ladder := model._work_estimate(work, digits, strict=True)) is not None
    assert work.curves < ECM_CURVES[level][0]
    assert following == ladder.cost
    assert following < alone
    assert float(model._detect(stage, digits, following=True).sum()) < float(model._detect(stage, digits).sum())


def test_the_ladder_runs_the_curves_left_as_yafu_rounds_them(costs: CostSource) -> None:
    """Test that the levels run in turn reach each, as YAFU rounds their curves, and a level reached costs nothing."""
    model = FactoringModel(make_config(), costs)
    digits = 90
    ladder = model._ladder(digits)
    progress = CompositeProgress(n=10**89 + 1)

    for level, work in ladder.items():
        if work is None:
            assert progress.ecm_level >= level
            stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL
            assert model._stage_cost(stage, digits, strict=True, following=True) == 0
            assert not model._detect(stage, digits, following=True).any()
        else:
            assert work.curves % ecm_at_once(work.stage1_engine) == 0
            progress = progress.after_ecm(work)
            assert progress.ecm_level >= level

    # AVX-ECM's rounding of the first level's curves reaches the next.
    assert ladder[ECM_MIN_LEVEL + 1] is None


def no_partial_stages(
    _progress: CompositeProgress, _digits: int, _position: int
) -> dict[int, tuple[float, FloatArray]]:
    """Stand in for FactoringModel._partial_stages where no level of ECM counts as run in part.

    Returns:
        dict[int, tuple[float, FloatArray]]: No stages.
    """
    return {}


def test_a_fresh_composite_is_costed_as_before(monkeypatch: pytest.MonkeyPatch, costs: CostSource) -> None:
    """Test that a fresh composite is decided as if no level ran in part."""
    model = FactoringModel(make_config(), costs)
    unchanged = FactoringModel(make_config(), costs)
    monkeypatch.setattr(unchanged, "_partial_stages", no_partial_stages, raising=True)

    for digits in (50, 70, 90):
        progress = CompositeProgress(n=int("1" + "0" * (digits - 2) + "1"))
        position = stage_position(progress)

        assert not model._partial_stages(progress, digits, position)
        assert model._best_plan(progress, digits, position) == unchanged._best_plan(progress, digits, position)


def test_a_composite_through_the_levels_below_one_starts_it_as_the_ladder_does(costs: CostSource) -> None:
    """Test that a composite that has run each level below one in turn costs it as a level following another does."""
    model = FactoringModel(make_config(), costs)
    level = ECM_MIN_LEVEL + 5
    stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL

    for digits in (50, 70, 90):
        progress = partly_run(level, 0, int("1" + "0" * (digits - 2) + "1"))
        position = stage_position(progress)
        partial = model._partial_stages(progress, digits, position)

        assert position == stage
        assert model.curves_left(progress, level, digits) == ladder_curves(level)
        assert partial[stage][0] == model._stage_cost(stage, digits, strict=True, following=True)
        assert np.array_equal(partial[stage][1], model._detect(stage, digits, following=True))


def test_a_composite_at_a_level_of_ecm_run_in_part_expects_to_cost_less(
    monkeypatch: pytest.MonkeyPatch, costs: CostSource
) -> None:
    """Test that a composite nearly through a level of ECM expects to cost less than if it were taken to run it all."""
    model = FactoringModel(make_config(), costs)
    whole = FactoringModel(make_config(), costs)
    monkeypatch.setattr(whole, "_partial_stages", no_partial_stages, raising=True)
    digits = 90
    level = 25
    progress = partly_run(level, ECM_CURVES[level][0] - 2, int("1" + "0" * (digits - 2) + "1"))
    position = stage_position(progress)

    _, cost, _ = model._best_plan(progress, digits, position)
    _, whole_cost, _ = whole._best_plan(progress, digits, position)

    assert cost is not None
    assert whole_cost is not None
    assert cost < whole_cost


def test_plans_valued_together_are_valued_as_each_alone(costs: CostSource) -> None:
    """Test that plans of different lengths valued together have each the values it has alone, the same past its end."""
    model = FactoringModel(make_config(), costs)
    digits = 80
    posterior = model.posterior(CompositeProgress(n=int("1" + "0" * (digits - 2) + "1")), digits)
    plans = [[0, 2, *range(20, 30)], [1, 25], [FIRST_ECM_STAGE + 5]]
    final = 40.0

    together = cast("list[list[float]]", model._chain_values(posterior, plans, final, digits, strict=True).tolist())

    for plan, values in zip(plans, together, strict=True):
        alone = cast("list[list[float]]", model._chain_values(posterior, [plan], final, digits, strict=True).tolist())

        assert values[: len(plan) + 1] == pytest.approx(alone[0])
        assert all(x == final for x in values[len(plan) :])


def test_a_stage_likely_takes_the_low_end_of_a_runs_interval_and_at_most_the_high_end() -> None:
    """Test that a stage's duration is the ends of a run's interval where trusted, or its estimate and twice that.

    Within the sizes run the interval is trusted, and just beyond them, where the estimate still reaches, it isn't.
    """
    model = FactoringModel(make_config(), flat_costs({"rho": 2.0}))
    fit = model.fits[STAGES[1].step]

    for digits, trusted in ((80, True), (123, False)):
        estimate = model.stage_estimate(STAGES[1], digits)
        spread = model._run_spread(fit, digits)
        assert estimate is not None
        assert (spread is not None) == trusted
        low, high = (1.0, ESTIMATE_SAFETY) if spread is None else spread
        assert model.stage_duration(STAGES[1], digits) == pytest.approx((estimate.cost * low, estimate.cost * high))

    assert model.stage_duration(STAGES[1], 200) is None
    assert FactoringModel(make_config()).stage_duration(STAGES[1], 80) is None


def test_a_level_of_ecm_on_a_composite_takes_as_long_as_its_curves_left(costs: CostSource) -> None:
    """Test that a level's duration on a composite that ran the levels below is that of its curves left."""
    model = FactoringModel(make_config(), costs)
    digits, level = 90, 30
    stage = STAGES[FIRST_ECM_STAGE + level - ECM_MIN_LEVEL]
    progress = CompositeProgress(n=10**89 + 1, ecm_work=schedule_work(level - 1))
    alone = model.stage_duration(stage, digits)
    left = model.stage_duration(stage, digits, progress)

    assert alone is not None
    assert left is not None
    assert left.likely < alone.likely / 2
    assert model.stage_duration(stage, digits, CompositeProgress(n=10**89 + 1)) == alone


def test_chunks_of_ecm_are_taken_to_last_their_start_ups_and_curves_within_a_runs_interval() -> None:
    """Test that chunks of a level of ECM run one after another take each chunk's time, at the ends of its interval."""
    model = ecm_level_model(1.0)
    startup, curve = cast("tuple[float, float]", model._ecm_curve_cost(30, 60, model.planned_work(30, 60)))
    fit = model.fits[Step("ecm", ECM_CURVES[30][1])]
    spread = model._run_spread(fit, 60)
    assert spread is not None

    one, two = startup + 56 * curve, 2 * startup + 104 * curve
    assert model.ecm_chunks_duration(30, 60, [56]) == pytest.approx((one * spread[0], one * spread[1]))
    assert model.ecm_chunks_duration(30, 60, [56, 48]) == pytest.approx((two * spread[0], two * spread[1]))
    assert model.ecm_chunks_duration(30, 90, [56]) is None


def test_a_final_job_is_taken_to_last_its_runs_times_on_its_threads() -> None:
    """Test that a final job's longest likely time is its runs', on its threads, as against a deadline.

    But an estimate whose interval isn't trusted is taken at twice itself, and a run with nothing to tell it from leaves
    the time unknown. It likely takes the low end of a trusted interval, and an untrusted estimate itself.
    """
    model = FactoringModel(make_config(max_threads=4), flat_costs({"siqs": 100.0}))
    trusted = model._sizing_estimate("siqs", 80)
    untrusted = model._sizing_estimate("siqs", 123)
    assert trusted is not None
    assert trusted.spread is not None
    assert untrusted is not None
    assert untrusted.spread is None
    wall = (trusted.estimate.scaling or ThreadScaling()).wall_factor(2)

    assert model.job_duration([("siqs", 80)], 2) == pytest.approx(
        (trusted.estimate.cost * trusted.spread[0] * wall, model._longest(trusted, 2))
    )
    both = model.job_duration([("siqs", 80), ("siqs", 123)], 1)
    assert both is not None
    assert both.likely == pytest.approx(trusted.estimate.cost * trusted.spread[0] + untrusted.estimate.cost)
    assert both.longest == pytest.approx(model._longest(trusted, 1) + ESTIMATE_SAFETY * model._longest(untrusted, 1))
    assert model.job_duration([("siqs", 80), ("nfs_cado", 80)], 1) is None


def test_a_final_job_running_a_method_explored_is_taken_to_last_a_multiple_of_its_rough_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a method with no runs that may be explored likely takes its rough cost, and PROBE_SAFETY times it."""
    model = FactoringModel(make_config(max_threads=4), flat_costs({"siqs": 100.0}))
    monkeypatch.setattr(model, "_rough_cost", Mock(return_value=50.0), raising=True)

    assert model.job_duration([("nfs_cado", 80)], 1) == pytest.approx((50.0, PROBE_SAFETY * 50.0))


def test_a_pickled_model_decides_as_the_original_without_its_explorer() -> None:
    """Test that a model pickled, as a refit in another process hands it back, decides as it did, exploring nothing."""
    config = make_config()
    costs = {"rho": 0.01, "pm1": 0.02, "ecm": 0.5, "siqs": 30.0}
    model = FactoringModel(config, flat_costs(costs))
    model.explore_with(Mock())
    progress = CompositeProgress(n=10**59 + 1)

    copy = cast("FactoringModel", pickle.loads(pickle.dumps(model)))  # ruff: ignore[suspicious-pickle-usage] (Pickled here)

    assert copy._explorer is None
    assert copy._lock is not model._lock
    assert copy.decide(progress) == FactoringModel(config, flat_costs(costs)).decide(progress)


def test_the_longest_cpu_time_of_a_run_is_only_from_runs_near_its_size() -> None:
    """Test that a run's longest likely CPU time is from runs near its size, and only from them.

    It lies above the run's estimate and grows with its threads, and is unknown where no runs are near the size,
    however its cost might be projected there, or for a method without runs.
    """
    model = threaded_model(scaled_costs({"siqs": (1000.0, 0.5)}), None)
    estimate = model.step_estimate(Step("siqs"), 100)
    assert estimate is not None

    longest = model.longest_cpu_time("siqs", 100)

    assert longest is not None
    assert longest > estimate.cost
    assert (model.longest_cpu_time("siqs", 100, threads=8) or 0.0) > longest
    assert model.longest_cpu_time("siqs", 140) is None
    assert model.longest_cpu_time("nfs_cado", 100) is None


def test_the_longest_cpu_time_of_a_run_is_the_high_end_of_its_interval_or_a_safety_multiple() -> None:
    """Test that a run's longest likely CPU time is the high end of its interval, where that can be trusted.

    Beyond the sizes run, where the interval can't be trusted, it is ESTIMATE_SAFETY times the estimate, and below
    the smallest size run, it is as at that size.
    """
    model = threaded_model(scaled_costs({"siqs": (1000.0, 0.5)}), None)
    fits = model._costs.fits
    step = Step("siqs")
    smallest = FLAT_COST_SIZES[0]
    beyond = FLAT_COST_SIZES[-1] + 3
    inside = model._cost_estimate(fits, step, 100, strict=True, threads=2)
    outside = model._cost_estimate(fits, step, beyond, strict=True)
    spread = model._run_spread(fits[step], 100)
    assert inside is not None
    assert outside is not None
    assert spread is not None
    assert model._run_spread(fits[step], beyond) is None

    assert model.longest_cpu_time("siqs", 100, threads=2) == pytest.approx(inside.cost * spread[1])
    assert model.longest_cpu_time("siqs", beyond) == pytest.approx(outside.cost * ESTIMATE_SAFETY)
    assert model.longest_cpu_time("siqs", smallest - 3) == pytest.approx(model.longest_cpu_time("siqs", smallest))


def test_a_runs_cpu_limit_is_from_its_longest_time_where_runs_are_near_and_the_curve_elsewhere() -> None:
    """Test that each kind of run is limited to a multiple of the longest it should take, from the runs near its size.

    Where none are, it is limited by the built-in curve, an ECM run's by the curves it runs and a final method's by its
    threads, and trial factoring, which runs no tool, isn't limited.
    """
    model = threaded_model(flat_costs({"rho": 10.0, "siqs": 1000.0}), None)
    rho, ecm = STAGES[1], STAGES[FIRST_ECM_STAGE]
    duration = model.stage_duration(rho, 60)
    longest = model.longest_cpu_time("siqs", 60, threads=2)
    assert duration is not None
    assert longest is not None
    level = cast("int", ecm.level)
    progress = CompositeProgress(n=10**59 + 1, ecm_work=(EcmWork(b1=ECM_CURVES[level][1], curves=5),))
    curves = model.curves_left(progress, level, 60)

    assert model.stage_cpu_limit(STAGES[0], 60) is None
    assert model.stage_cpu_limit(rho, 60) == pytest.approx(RUNAWAY_MULTIPLE * duration.longest)
    assert model.stage_cpu_limit(rho, 200) == pytest.approx(cpu_limit("rho", 200, None))
    assert model.final_cpu_limit("siqs", 60, 2) == pytest.approx(RUNAWAY_MULTIPLE * longest)
    assert model.final_cpu_limit("nfs_cado", 60, 2) == pytest.approx(cpu_limit("nfs_cado", 60, None, threads=2))
    assert model.stage_cpu_limit(ecm, 60, progress) == pytest.approx(
        cpu_limit("ecm", 60, None, b1=ECM_CURVES[level][1], curves=curves)
    )
    assert model.chunk_cpu_limit(level, 60, 7) == pytest.approx(
        cpu_limit("ecm", 60, None, b1=ECM_CURVES[level][1], curves=7)
    )
