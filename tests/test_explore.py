# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for exploring, as production's real work, the costs a batch's sizes are uncertain of."""

from __future__ import annotations

import functools
import math
import random
import threading

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from factortool.chances import PretestMethod
    from factortool.config import Config

import pytest

from loguru import logger

from factortool.cli.main import Session, start_exploring
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import NEAR_DIGITS, CostRun, Step, Versions
from factortool.explore import Explorer, assess_sizes, explorer_for, explorer_from, load_troubled, notice
from factortool.model import FIRST_ECM_STAGE, PROBE_SAFETY, STAGES, CostSource, Decision, FactoringModel
from factortool.number import EcmRun, Number
from factortool.progress import CompositeProgress, EcmWork
from factortool.scaling import ThreadScaling
from factortool.tools import ToolFailure
from factortool.tune.planner import MIN_TUNE_DIGITS, Setup, assess, configured_methods, unsplit_cost

from .helpers import ecm_run, make_config, state_database
from .test_model import log_n, realistic_runs, siqs_cost

CADO = {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True}

DIGITS = 90


def noisy_runs(method: str, cost: float, sizes: range, count: int, spread: float) -> list[CostRun]:
    """Make runs of a final method at each of some sizes, their costs varying by a share of the cost.

    Returns:
        list[CostRun]: The runs.
    """
    rng = random.Random(f"{method}:{cost}")  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Test data)

    return [
        CostRun(
            Step(method), d, log_n(d), None, cost * siqs_cost(d) / siqs_cost(DIGITS) * math.exp(rng.gauss(0, spread))
        )
        for d in sizes
        for _ in range(count)
    ]


# The models the tests build, kept for the module, as fitting their costs and filling their caches is slow.
_models: dict[tuple[object, ...], FactoringModel] = {}


@functools.cache
def realistic() -> list[CostRun]:
    """Give realistic_runs near the sizes the tests explore, made once.

    Returns:
        list[CostRun]: The runs.
    """
    return [run for run in realistic_runs() if abs(run.digits - DIGITS) <= 2 * NEAR_DIGITS]


def cached_model(
    extra: Sequence[CostRun] = (), *, job_limit: float | None = None, settings: Mapping[str, object] | None = None
) -> FactoringModel:
    """Give the model of realistic costs and some more runs, with settings, built once for the module.

    Returns:
        FactoringModel: The model, exploring nothing.
    """
    settings = settings or {}
    key = (tuple(extra), job_limit, tuple(sorted(settings.items())))

    if (model := _models.get(key)) is None:
        source = CostSource.from_runs([*realistic(), *extra])
        model = _models[key] = FactoringModel(make_config(**settings), source, job_limit=job_limit)

    model.explore_with(None)

    return model


def cado_model(ratio: float, *, cado_sizes: range | None = None, count: int = 1, spread: float = 0.4) -> FactoringModel:
    """Give a model with realistic costs, CADO-NFS run a few times, noisily, at a ratio to SIQS's cost.

    Returns:
        FactoringModel: The model.
    """
    sizes = range(DIGITS - 1, DIGITS + 2) if cado_sizes is None else cado_sizes

    return cached_model(noisy_runs("nfs_cado", ratio * siqs_cost(DIGITS), sizes, count, spread), settings=CADO)


def composite(digits: int) -> int:
    """Give a number of a size, taken as a composite.

    Returns:
        int: The number.
    """
    return int("1" + "0" * (digits - 2) + "1")


def finishing(model: FactoringModel, digits: int = DIGITS) -> CompositeProgress:
    """Give a fresh composite's progress once it has run the steps the model chooses for it, finding nothing.

    Returns:
        CompositeProgress: The progress, with the composite to be finished.
    """
    progress = CompositeProgress(n=composite(digits))

    while (stage := model._cached_decision(progress, digits).stage) is not None:
        info = STAGES[stage]

        if info.level is None:
            progress = progress.after(cast("PretestMethod", info.method))
        else:
            progress = progress.after_ecm(
                model.planned_work(info.level, digits, model.curves_left(progress, info.level, digits))
            )

    return progress


def explorer(
    model: FactoringModel,
    config: Config,
    budget: float = math.inf,
    precision: float = 0.1,
    *,
    draw: float = 1.0,
    troubled: Mapping[str, Collection[int]] | None = None,
) -> Explorer:
    """Attach an explorer of a batch at DIGITS with a budget, at a precision, to a model.

    Returns:
        Explorer: The explorer.
    """
    setup = Setup(DIGITS, DIGITS, frozenset(configured_methods(config)), config.max_threads, precision)
    result = Explorer(model, assess(model, setup), budget, draw=draw, troubled=troubled)
    model.explore_with(result)

    return result


def test_a_contender_is_explored_in_place_of_the_method_chosen_though_it_has_an_estimate() -> None:
    """Test that a final method that may be the cheapest, uncertain at the size, is run in place of the one chosen.

    It has an estimate near the size, which sampling would have left as it was.
    """
    model = cado_model(1.3)
    progress = finishing(model)
    _ = explorer(model, make_config(**CADO))

    assert model.final_estimate("nfs_cado", DIGITS) is not None
    assert model._cached_decision(progress, DIGITS) == Decision(final_method="siqs")
    assert model.decide(progress, only="final") == Decision(final_method="nfs_cado", explore=True)


def test_exploration_respects_its_budget() -> None:
    """Test that explorations are claimed only while their surplus fits within the budget."""
    model = cado_model(1.3)
    progress = finishing(model)
    surplus = explorer(model, make_config(**CADO)).options(DIGITS, "siqs", None)[0].surplus
    budgeted = explorer(model, make_config(**CADO), budget=2.5 * surplus)

    claimed = [model.decide(progress, claim=True, only="final").explore for _ in range(5)]

    assert claimed == [True, True, False, False, False]
    assert budgeted.spent <= budgeted.budget


def test_exploration_respects_its_budget_across_threads() -> None:
    """Test that concurrent claims never spend more than the budget, nor claim one exploration twice."""
    model = cado_model(1.3)
    progress = finishing(model)
    surplus = explorer(model, make_config(**CADO)).options(DIGITS, "siqs", None)[0].surplus
    budgeted = explorer(model, make_config(**CADO), budget=3.5 * surplus)
    claims: list[bool] = []
    lock = threading.Lock()

    def claim() -> None:
        for _ in range(10):
            explored = model.decide(progress, claim=True, only="final").explore

            with lock:
                claims.append(explored)

    threads = [threading.Thread(target=claim) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert sum(claims) == len(budgeted.made) == 3
    assert budgeted.spent <= budgeted.budget


def test_exploration_stops_once_the_size_is_settled() -> None:
    """Test that a method is explored again while it is uncertain, and no more once the size is settled.

    Each claim counts as a run made, narrowing its estimate as the assessment's model says it would.
    """
    model = cado_model(1.3)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))

    claims = [model.decide(progress, claim=True, only="final").explore for _ in range(400)]

    assert 1 < sum(claims) < len(claims)
    assert claims == sorted(claims, reverse=True)
    assert explored.options(DIGITS, "siqs", None) == []


def test_nothing_is_explored_at_a_settled_size() -> None:
    """Test that a size whose final methods are both well measured explores nothing."""
    model = cado_model(1.3, cado_sizes=range(80, 101), count=4, spread=0.05)
    _ = explorer(model, make_config(**CADO))

    assert model.decide(finishing(model), only="final") == Decision(final_method="siqs")


def test_a_method_over_twice_the_cost_is_never_explored() -> None:
    """Test that a final method estimated at more than SAMPLE_COST_LIMIT times the chosen one isn't explored."""
    model = cado_model(3.0)
    _ = explorer(model, make_config(**CADO), precision=0.001)

    assert model.decide(finishing(model), only="final") == Decision(final_method="siqs")


def test_a_method_that_may_outlast_the_deadline_is_not_explored() -> None:
    """Test that a final method that may take longer than the time left before the job's deadline isn't explored."""
    model = cado_model(1.3)
    progress = finishing(model)
    _ = explorer(model, make_config(**CADO))

    assert model.decide(progress, time_left=1.0, only="final") == Decision(final_method="siqs")
    assert model.decide(progress, time_left=1e9, only="final").explore


def test_the_next_level_of_ecm_is_explored_on_a_composite_that_has_had_the_levels_chosen() -> None:
    """Test that a composite to be finished runs the next level of ECM beyond those chosen, where it is uncertain."""
    model = cached_model()
    progress = finishing(model, DIGITS)
    explored = explorer(model, make_config(), precision=0.001)
    level = explored.next_level(DIGITS)

    assert level is not None
    assert level > ECM_MIN_LEVEL
    stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL
    assert model.decide(progress, only="stage") == Decision(stage=stage, explore=True)
    assert model.decide(progress, only="final") == Decision(final_method="siqs")
    assert model.decide(progress, claim=True, only="stage") == Decision(stage=stage, explore=True)
    assert explored.made[-1].sample.level == level

    # Once it has run, the composite has gone beyond the next level, and is finished.
    after = progress.after_ecm(model.planned_work(level, DIGITS))
    assert model.decide(after, only="stage") == Decision(final_method="siqs")


def test_a_level_of_ecm_is_explored_only_where_it_is_the_most_valuable() -> None:
    """Test that a composite at the next level's stage doesn't explore it while a final method is worth more."""
    model = cado_model(1.3)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))
    options = explored.options(DIGITS, "siqs", explored.next_level(DIGITS))

    assert [x.sample.level is not None for x in options] == [False, True]
    assert model.decide(progress, only="stage") == Decision(final_method="siqs")
    assert model.decide(progress, only="final") == Decision(final_method="nfs_cado", explore=True)


def test_a_method_with_no_runs_is_probed_once_even_over_the_budget() -> None:
    """Test that a final method with no runs at all is explored once at a size, though the budget is spent."""
    config = make_config(**CADO)
    model = cached_model(settings=CADO)
    progress = finishing(model)
    explored = explorer(model, config, budget=0.0)

    assert model.decide(progress, claim=True, only="final") == Decision(final_method="nfs_cado", explore=True)
    assert explored.made[0].probe
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="siqs")


@pytest.mark.parametrize(("job_limit", "probed"), [(600.0, True), (60.0, False)])
def test_a_method_with_no_runs_is_probed_only_where_its_first_run_is_short(job_limit: float, *, probed: bool) -> None:
    """Test that a cold start of a final method with no runs is made only where its first run is short, as tune's is.

    At 70 digits no final method has a cost, and CADO-NFS's rough cost, a minute or so, is short within a job limit of
    ten minutes, but not of one, so there it isn't probed, and the assessment says why.
    """
    config = make_config(**CADO)
    model = cached_model(job_limit=job_limit, settings=CADO)
    explored = explorer_for(model, config, [70])

    assert explored is not None
    assert (explored.rough_cost("nfs_cado", 70) is not None) == probed
    notes = explored.assessment.notes
    assert any((x.kind, x.step, x.digits) == ("first_run_too_long", "CADO-NFS", 70) for x in notes) != probed


def test_a_method_with_no_estimate_near_is_explored_once_over_the_budget() -> None:
    """Test that a final method with no estimate near the size is explored once over the budget, then within it."""
    model = cado_model(1.6, cado_sizes=range(84, 85), count=3, spread=0.05)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO), budget=0.0)

    assert model.final_estimate("nfs_cado", DIGITS) is None
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="nfs_cado", explore=True)
    assert explored.made[0].first
    assert explored.spent > explored.budget
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="siqs")


def test_no_share_explores_nothing_and_decides_as_without_exploring() -> None:
    """Test that explore_share zero explores nothing, and an explorer changes no decision but a final one's."""
    model = cado_model(1.3)

    assert explorer_for(model, make_config(explore_share=0.0, **CADO), [DIGITS]) is None
    assert explorer_for(model, make_config(factoring_mode="yafu", **CADO), [DIGITS]) is None

    progress = CompositeProgress(n=composite(DIGITS))
    plain: list[Decision] = []

    while (decision := model.decide(progress)).stage is not None:
        plain.append(decision)
        info = STAGES[decision.stage]

        if info.level is None:
            progress = progress.after(cast("PretestMethod", info.method))
        else:
            progress = progress.after_ecm(model.planned_work(info.level, DIGITS))

    assert model.decide(progress, claim=True) == Decision(final_method="siqs")

    _ = explorer_for(model, make_config(**CADO), [DIGITS] * 20)
    progress = CompositeProgress(n=composite(DIGITS))

    for expected in plain:
        assert model.decide(progress) == expected
        info = STAGES[cast("int", expected.stage)]

        if info.level is None:
            progress = progress.after(cast("PretestMethod", info.method))
        else:
            progress = progress.after_ecm(model.planned_work(info.level, DIGITS))

    assert model.decide(progress, only="final").explore


def test_the_budget_is_a_share_of_the_cost_of_the_batch_were_its_steps_to_find_nothing() -> None:
    """Test that the budget is explore_share of each composite's cost if its planned steps all find nothing.

    That is at least its final method's cost, far more than the expected cost of a fresh composite, which trial
    factoring mostly splits, so a batch of twenty can afford a contender whose surplus is within a twentieth of it.
    """
    model = cado_model(1.3)
    explored = explorer_for(model, make_config(explore_share=0.1, **CADO), [DIGITS, DIGITS, 89])

    assert explored is not None
    sizes = {x.digits: x for x in explored.assessment.sizes}
    assert explored.assessment.setup.sizes == (89, 90)
    assert explored.budget == pytest.approx(0.1 * (2 * sizes[90].unsplit + sizes[89].unsplit))
    assert sizes[90].unsplit > siqs_cost(DIGITS) * 0.8
    assert sizes[90].cost is not None
    assert sizes[90].cost < sizes[90].unsplit / 2

    explored = explorer_for(model, make_config(**CADO), [DIGITS] * 20)

    assert explored is not None
    surplus = explored.options(DIGITS, "siqs", None)[0].surplus
    assert 0 < surplus <= explored.budget
    assert model.decide(finishing(model), claim=True, only="final") == Decision(final_method="nfs_cado", explore=True)


def test_the_cost_of_a_number_is_that_the_budget_is_a_share_of() -> None:
    """Test that the cost a first batch is sized by is a size's cost were its steps to find nothing, as budgeted."""
    model = cado_model(1.3)
    config = make_config(**CADO)
    setup = Setup(DIGITS, DIGITS, frozenset(configured_methods(config)), config.max_threads)
    summary = assess(model, setup).sizes[0]

    assert unsplit_cost(model, DIGITS, config.max_threads) == pytest.approx(summary.unsplit)


@pytest.mark.parametrize("digits", [DIGITS - 4 * NEAR_DIGITS, DIGITS + 4 * NEAR_DIGITS])
def test_a_number_has_no_cost_where_its_steps_have_no_estimate_near_its_size(digits: int) -> None:
    """Test that no cost is given far from the runs (within 2 NEAR_DIGITS of DIGITS), where the summary projects one."""
    model = cado_model(1.3)
    summary = assess(model, Setup(digits, digits, frozenset(), 1)).sizes[0]

    assert summary.unsplit > 0
    assert unsplit_cost(model, digits, 1) is None


def test_a_number_has_no_cost_without_runs() -> None:
    """Test that a model with no runs gives no cost, where the built-in policy decides."""
    assert unsplit_cost(FactoringModel(make_config()), DIGITS, 1) is None


def test_the_notice_names_what_is_lacking_and_the_tune_command() -> None:
    """Test that the notice names the unsettled sizes, what they lack, and the tune command to measure them."""
    model = cado_model(1.3)
    explored = explorer_for(model, make_config(**CADO), [DIGITS, 88])

    assert explored is not None
    text = notice(explored)

    assert text is not None
    assert "CADO-NFS" in text
    assert "`tune --min-digits 88 --max-digits 90`" in text

    settled = cado_model(1.3, cado_sizes=range(80, 101), count=4, spread=0.05)
    explored = explorer_for(settled, make_config(**CADO), [DIGITS])

    assert explored is not None
    assert notice(explored) is None


@pytest.mark.parametrize(
    ("sizes", "command"),
    [
        ([MIN_TUNE_DIGITS, DIGITS], f"`tune --max-digits {DIGITS}` would measure them all"),
        ([15, DIGITS], f"`tune --max-digits {DIGITS}` would measure those from {MIN_TUNE_DIGITS} digits"),
        ([15, 18], None),
    ],
    ids=["from-the-default", "partly-below", "all-below"],
)
def test_the_notice_names_only_a_tune_command_tune_accepts(sizes: list[int], command: str | None) -> None:
    """Test that the notice's tune command starts where tune does by default, and names no sizes tune can't measure."""
    explored = explorer_for(cado_model(1.3), make_config(**CADO), sizes)

    assert explored is not None
    text = notice(explored)

    assert text is not None
    assert f"({min(sizes)}\u2013{max(sizes)} digits)" in text

    if command is None:
        assert "`tune" not in text
    else:
        assert command in text


def test_the_notice_names_each_step_lacking_once_in_the_order_they_run() -> None:
    """Test that with no runs at all, the notice names the steps lacking once each, in order, levels of ECM joined.

    YAFU NFS, which the built-in policy never chooses, as it chooses CADO-NFS, and whose first run would take too long
    here to explore, isn't lacking.
    """
    config = make_config(use_nfs_yafu=True, **CADO)
    explored = explorer_for(FactoringModel(config), config, list(range(40, 111)))

    assert explored is not None

    sizes, labels = explored.lacking()

    assert sizes == list(range(40, 111))
    assert labels == ["TF", "Rho", "P-1", f"ECM t{ECM_MIN_LEVEL}\u2013t37", "CADO-NFS", "SIQS"]
    assert any((x.kind, x.step, x.digits) == ("first_run_too_long", "YAFU NFS", 85) for x in explored.assessment.notes)


def test_the_notice_names_a_final_method_chosen_but_not_tuned() -> None:
    """Test that a final method chosen at a size but not among the methods measured is named as lacking."""
    model = cado_model(1.3)
    assessment = assess(model, Setup(DIGITS, DIGITS, frozenset({"nfs_cado"}), 1))

    assert all(x.label != "SIQS" for x in assessment.terms)
    assert "SIQS" in Explorer(model, assessment, 0.0).lacking()[1]


def test_a_batch_logs_the_notice_once(tmp_path: Path) -> None:
    """Test that starting a batch's exploration logs the notice once, and attaches the explorer to the model."""
    config = make_config(state_path=tmp_path, **CADO)
    model = cado_model(1.3)
    session = Session(config, model, state_database(config), Mock(), Mock())
    numbers = [Number(composite(DIGITS) + 2 * i, config, model, None) for i in range(1, 4)]
    messages: list[str] = []
    sink = logger.add(messages.append, format="{level} {message}")

    try:
        _ = start_exploring(session, numbers)
    finally:
        logger.remove(sink)

    assert sum(1 for x in messages if x.startswith("INFO") and "still uncertain" in x) == 1
    assert model._explorer is not None


def one_chunk(_level: int, _digits: int, curves: int) -> tuple[int, ...]:
    """Stand in for FactoringModel.ecm_chunks where it runs a level as one chunk.

    Returns:
        tuple[int, ...]: The curves, as one chunk.
    """
    return (curves,)


def test_a_number_runs_the_level_of_ecm_explored_in_its_stage_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number's composite runs the level of ECM explored in that level's step, claiming it as it runs."""
    config = make_config()
    model = cached_model()
    progress = finishing(model)
    explored = explorer(model, config, precision=0.001)
    level = explored.next_level(DIGITS)
    assert level is not None
    number = Number(progress.n, config, model, None)
    number._progress = {progress.n: progress}
    monkeypatch.setattr("factortool.number.is_prime", Mock(return_value=False), raising=True)
    factor_ecm = Mock(return_value=ecm_run([progress.n], level))
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    # The level is run as one chunk, as it is where it is estimated to take no more than a chunk would.
    monkeypatch.setattr(model, "ecm_chunks", one_chunk, raising=True)
    stage = FIRST_ECM_STAGE + level - ECM_MIN_LEVEL

    assert number.needs(stage)
    assert not number.needs(stage - 1)

    assert number.factor_stage(stage) is None

    factor_ecm.assert_called_once()
    assert factor_ecm.call_args.args[:2] == (progress.n, level)
    assert [x.sample.level for x in explored.made] == [level]
    assert number.needs_final()


@pytest.mark.parametrize("fails", [False, True])
def test_a_level_of_ecm_explored_as_chunks_is_claimed_and_reported_once(
    monkeypatch: pytest.MonkeyPatch, *, fails: bool
) -> None:
    """Test that a level of ECM explored and run as chunks is claimed once, and reported once, as its last ends.

    It is reported as having run only if no chunk's tool failed.
    """
    config = make_config()
    model = cached_model()
    progress = finishing(model)
    explored = explorer(model, config, precision=0.001)
    level = explored.next_level(DIGITS)
    assert level is not None
    number = Number(progress.n, config, model, None)
    number._progress = {progress.n: progress}
    monkeypatch.setattr("factortool.number.is_prime", Mock(return_value=False), raising=True)
    monkeypatch.setattr(model, "ecm_chunks", Mock(return_value=(8, 8, 8)), raising=True)
    finished = Mock(wraps=explored.finished)
    monkeypatch.setattr(explored, "finished", finished, raising=True)

    def factor_ecm(n: int, level: int, *_args: object, curves: int, part: int) -> EcmRun:
        if fails and part == 1:
            message = "YAFU failed"
            raise ToolFailure(message)

        return EcmRun([n], EcmWork(b1=ECM_CURVES[level][1], curves=curves))

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    chunked = number.factor_stage(FIRST_ECM_STAGE + level - ECM_MIN_LEVEL)
    assert chunked is not None
    assert chunked.explore is not None

    ended: list[bool] = []

    for chunk in chunked.chunks:
        number.run_ecm_chunk(chunk)
        ended.append(number.end_ecm_chunk(chunk))
        assert finished.call_count == (1 if any(ended) else 0)

    # A failure drops the chunk not yet started, so the level ends with the failed one.
    assert ended == ([False, True, False] if fails else [False, False, True])
    assert finished.call_args.kwargs["succeeded"] is not fails
    assert [x.sample.level for x in explored.made] == [level]


def test_a_batch_that_cant_be_assessed_is_factored_without_exploring(tmp_path: Path) -> None:
    """Test that a batch whose costs can't be assessed is factored as it would be without exploring."""
    config = make_config(state_path=tmp_path, **CADO)
    model = cado_model(1.3)
    database = Mock(transaction=Mock(side_effect=OSError("unreadable")))
    session = Session(config, model, database, Mock(), Mock(), session_id=1)
    numbers = [Number(composite(DIGITS) + 2 * i, config, model, None) for i in range(1, 4)]

    _ = start_exploring(session, numbers)

    assert model._explorer is None


def test_a_method_with_no_estimate_near_is_charged_its_plausible_top_and_explored_once_a_size() -> None:
    """Test that a method projected below the one chosen still costs its plausible top, and is explored once a size.

    Charged only what it may save, it would cost nothing, and be explored on every composite.
    """
    model = cado_model(0.5, cado_sizes=range(84, 85), count=3, spread=0.05)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))
    (option,) = explored.options(DIGITS, "siqs", None)

    assert option.first
    assert option.surplus == pytest.approx(option.longest * 10)
    assert model.decide(progress, claim=True, only="final").explore
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="siqs")
    assert explored.spent == pytest.approx(option.surplus)


def test_a_probe_is_sized_and_timed_on_the_cpus_its_job_will_have() -> None:
    """Test that a method with no runs that may be probed is sized by its rough cost, and timed on those CPUs."""
    model = cached_model(job_limit=60.0, settings={"max_threads": 8, **CADO})
    progress = finishing(model)

    assert model.job_threads([("nfs_cado", DIGITS)]) == 1

    explored = explorer(model, make_config(max_threads=8, **CADO))
    threads = model.job_threads([("nfs_cado", DIGITS)])
    rough = explored.rough_cost("nfs_cado", DIGITS)
    (option,) = explored.options(DIGITS, "siqs", None)

    assert rough is not None
    assert threads > 1
    assert option.sample.threads == threads
    assert option.longest == pytest.approx(PROBE_SAFETY * rough * ThreadScaling().wall_factor(threads))
    assert model.may_outlast("nfs_cado", DIGITS, option.longest * 1.01) is False
    assert model.decide(progress, time_left=option.longest * 1.01, only="final").explore
    assert model.decide(progress, time_left=1.0, only="final") == Decision(final_method="siqs")


@pytest.mark.parametrize(
    ("job", "explored"), [(None, True), ((8, "siqs"), True), ((1, "nfs_cado"), True), ((1, "siqs"), False)]
)
def test_a_final_method_is_explored_only_in_a_job_that_can_run_it(
    job: tuple[int, str] | None, *, explored: bool
) -> None:
    """Test that a job explores a method it was sized for, or one needing no more CPUs than it holds, and no other."""
    model = cached_model(job_limit=60.0, settings={"max_threads": 8, **CADO})
    _ = explorer(model, make_config(max_threads=8, **CADO))

    assert model.decide(finishing(model), claim=True, only="final", job=job).explore == explored


def test_a_failed_exploration_isnt_counted_and_its_method_isnt_explored_again() -> None:
    """Test that an exploration that fails spends its surplus but counts as no measurement, and isn't repeated."""
    model = cado_model(1.3)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))
    before = explored.options(DIGITS, "siqs", None)[0].value
    decision = model.decide(progress, claim=True, only="final")

    assert explored.options(DIGITS, "siqs", None)[0].value < before

    model.explored(decision, DIGITS, succeeded=False)

    assert explored.spent > 0
    assert explored.options(DIGITS, "siqs", None) == []
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="siqs")


def test_an_exploration_not_claimed_ending_changes_nothing() -> None:
    """Test that the end of an exploration that wasn't claimed, or was already ended, is ignored."""
    model = cado_model(1.3)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))
    options = explored.options(DIGITS, "siqs", None)

    model.explored(Decision(final_method="nfs_cado", explore=True), DIGITS, succeeded=False)

    assert explored.options(DIGITS, "siqs", None) == options
    assert model.decide(progress, only="final") == Decision(final_method="nfs_cado", explore=True)


def test_a_successful_exploration_counts_as_made() -> None:
    """Test that an exploration that succeeds stays counted as made, so the method is valued less."""
    model = cado_model(1.3)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO))
    before = explored.options(DIGITS, "siqs", None)[0].value
    model.explored(model.decide(progress, claim=True, only="final"), DIGITS, succeeded=True)

    assert explored.options(DIGITS, "siqs", None)[0].value < before
    assert model.decide(progress, only="final").explore


@pytest.mark.parametrize(("troubled", "cold"), [({"nfs_cado": [88]}, False), ({"nfs_cado": [70], "siqs": [90]}, True)])
def test_a_method_troubled_near_the_size_gets_no_cold_start(troubled: dict[str, list[int]], *, cold: bool) -> None:
    """Test that a method whose recent runs near the size failed or were contended isn't explored over the budget."""
    model = cado_model(1.6, cado_sizes=range(84, 85), count=3, spread=0.05)
    _ = explorer(model, make_config(**CADO), budget=0.0, troubled=troubled)

    assert model.decide(finishing(model), only="final").explore == cold


def test_troubled_runs_are_each_methods_recent_failed_or_contended_production_runs(tmp_path: Path) -> None:
    """Test that the troubled runs are production's failed, runaway or contended runs among each method's latest."""
    config = make_config(state_path=tmp_path)
    database = state_database(config)
    runs = [
        ("nfs_cado", 90, 100.0, 100.0, 1, "tool_failure", 0),
        ("nfs_cado", 91, 100.0, 100.0, 1, "split", 0),
        ("nfs_cado", 92, 100.0, 100.0, 1, "runaway", 0),
        ("siqs", 80, 100.0, 10.0, 1, "split", 0),
        ("siqs", 81, 100.0, 100.0, 1, "abandoned", 0),
        ("siqs", 82, 100.0, 10.0, 1, "split", 1),
        ("ecm", 83, 100.0, 10.0, 1, "no_factor", 0),
    ]

    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model) VALUES (1, 0, 'factordb', "
            "'standard', 'cpu')"
        )
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, cpu_time, threads, outcome, "
            "tuning) VALUES (1, ?, '15', ?, 0, ?, ?, ?, ?, ?)",
            runs,
        )

    assert load_troubled(database, Versions("cpu", None, None)) == {"nfs_cado": [92, 90], "siqs": [80]}
    assert load_troubled(database, Versions("other", None, None)) == {}


@pytest.mark.parametrize(("draw", "explored"), [(0.39, True), (0.41, False)])
def test_a_measurement_over_the_budget_left_is_made_with_a_chance_of_the_budget_left(
    draw: float, *, explored: bool
) -> None:
    """Test that a measurement costing more than the budget left is made if the batch's draw is below their ratio."""
    model = cado_model(1.3)
    progress = finishing(model)
    surplus = explorer(model, make_config(**CADO)).options(DIGITS, "siqs", None)[0].surplus
    budgeted = explorer(model, make_config(**CADO), budget=0.4 * surplus, draw=draw)

    assert model.decide(progress, only="final").explore == explored
    assert model.decide(progress, claim=True, only="final").explore == explored
    assert len(budgeted.made) == int(explored)
    assert model.decide(progress, claim=True, only="final") == Decision(final_method="siqs")


def test_only_the_first_measurement_over_the_budget_left_is_drawn_for() -> None:
    """Test that once a measurement over the budget left has lost the draw, none other is made over it.

    The level of ECM would win a draw of its own, but CADO-NFS, worth more, was drawn for first.
    """
    model = cado_model(1.3, count=2)
    progress = finishing(model)
    explored = explorer(model, make_config(**CADO), budget=50.0, draw=0.5)
    cado, ecm = explored.options(DIGITS, "siqs", explored.next_level(DIGITS))

    assert (cado.method, ecm.method) == ("nfs_cado", "ecm")
    assert explored.draw >= explored.budget / cado.surplus
    assert explored.budget / ecm.surplus > explored.draw
    assert ecm.surplus > explored.budget
    assert model.decide(progress, claim=True) == Decision(final_method="siqs")
    assert explored.made == []


def test_the_draw_is_seeded_by_the_session() -> None:
    """Test that a batch's draw is the same for the same session, and differs between sessions."""
    model = cado_model(1.3)
    draws = [cast("Explorer", explorer_for(model, make_config(**CADO), [DIGITS], seed=seed)).draw for seed in (1, 1, 2)]
    unseeded = explorer_for(model, make_config(**CADO), [DIGITS])

    assert draws[0] == draws[1] != draws[2]
    assert all(0 <= x < 1 for x in draws)
    assert unseeded is not None
    assert unseeded.draw == pytest.approx(1.0)


def test_an_explored_final_method_is_logged_in_place_of_the_method_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a final method explored is logged with the method the model chose, which it runs in place of."""
    model = cado_model(1.3)
    progress = finishing(model)
    _ = explorer(model, make_config(**CADO))
    number = Number(progress.n, make_config(**CADO), model, None)
    number._progress = {progress.n: progress}
    monkeypatch.setattr("factortool.number.factor_nfs_cado", Mock(return_value=[3, progress.n // 3]), raising=True)
    monkeypatch.setattr("factortool.number.is_prime", Mock(return_value=True), raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        number.factor_final()
    finally:
        logger.remove(sink)

    assert any("Running CADO-NFS on" in x and "in place of SIQS, to explore its cost" in x for x in messages)


def test_an_explorer_built_from_an_assessment_made_apart_explores_as_one_made_at_once() -> None:
    """Test that the assessment of a batch's sizes, made apart, gives the explorer explorer_for would build."""
    config = make_config(**CADO)
    sizes = [DIGITS] * 3
    model = cado_model(1.3)
    whole = explorer_for(model, config, sizes, seed=7)
    apart = explorer_from(model, config, sizes, assess_sizes(model, config, sizes), seed=7)

    assert whole is not None
    assert apart is not None
    assert (apart.budget, apart.draw) == (whole.budget, whole.draw)
    assert model._explorer is apart


def test_no_assessment_leaves_the_model_exploring_nothing() -> None:
    """Test that a batch without an assessment, as in yafu mode, detaches any explorer an earlier batch attached."""
    config = make_config(**CADO)
    model = cado_model(1.3)
    _ = explorer_for(model, config, [DIGITS])

    assert assess_sizes(model, make_config(factoring_mode="yafu", **CADO), [DIGITS]) is None
    assert explorer_from(model, config, [DIGITS], None) is None
    assert model._explorer is None


def test_an_explorer_taking_over_another_keeps_its_budget_spending_and_explorations() -> None:
    """Test that a continuous run's refill explorer adds to the last one's budget, and finishes what it has running.

    An exploration claimed before the refill that then fails is found by the new explorer, which doesn't explore its
    method again, even when the failure is reported to the old one.
    """
    model = cado_model(0.5, cado_sizes=range(84, 85), count=3, spread=0.05)
    progress = finishing(model)
    config = make_config(**CADO)
    first = explorer(model, config)
    decision = model.decide(progress, claim=True, only="final")

    assert decision.explore
    assert first.spent > 0

    second = explorer_from(model, config, [DIGITS], assess_sizes(model, config, [DIGITS]), previous=first)

    assert second is not None
    assert model._explorer is second
    assert second.budget == pytest.approx(first.budget + config.explore_share * second.assessment.sizes[0].unsplit)
    assert second.spent == pytest.approx(first.spent)

    # A job that got the first explorer before the hand-over finishes on it, which passes it on.
    first.finished(decision, DIGITS, succeeded=False)

    assert not second._running
    assert not model.decide(progress, claim=True, only="final").explore
