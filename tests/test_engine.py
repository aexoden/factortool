# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the factorization engine."""

from __future__ import annotations

import contextlib
import gc
import math
import signal
import subprocess
import threading
import time

from typing import TYPE_CHECKING, Literal, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from pathlib import Path

    from factortool.chances import PretestMethod
    from factortool.config import JobOrder
    from factortool.model import ExploreKind
    from factortool.number import ResultSink

import pytest

from loguru import logger

from factortool import engine as engine_module
from factortool import tools
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL, MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.engine import (
    FETCHING_LABEL,
    REFILL_MARGIN,
    EngineStatus,
    FactorEngine,
    PendingStep,
    Refill,
    TimeLimits,
)
from factortool.interrupt import ABORT, FINISH_BATCH, POLL_INTERVAL, STOP_SOON, Interrupted, InterruptState
from factortool.jobs import CpuHold, Duration, job_cpus, run_failed
from factortool.live import JobFeed
from factortool.model import FIRST_ECM_STAGE, STAGES, Decision, FactoringModel, stage_position
from factortool.number import ChunkedLevel, EcmChunk, EcmRun, EcmSmooth, Number, Outcome
from factortool.progress import CompositeProgress, EcmWork, level_curves_left
from factortool.tools import (
    CompletedTool,
    ToolDeadlineExceeded,
    ToolFailure,
    ToolRunaway,
    ToolStopped,
    YafuError,
    run_tool,
    tool_failures,
)

from .helpers import (
    TOOL_STOP_TIMEOUT,
    ScriptedModel,
    ecm_to,
    fake_time,
    flat_costs,
    heartbeat_stopped,
    installed_interrupts,
    ladder_curves,
    make_config,
    make_model,
    make_number,
    make_tool_with_helper,
    schedule_work,
    wait_for_heartbeat,
)

# Composite, so Number does not treat them as already factored. They are listed largest first, the order each step
# starts them in.
COMPOSITES = [104, 102, 100]

# The pretests, all run.
PRETESTED: frozenset[PretestMethod] = frozenset({"tf", "rho", "pm1"})

# Prime factors of a 41-digit composite, which is too small for CADO-NFS.
C41_FACTORS = [100000000000000000039, 300000000000000000053]


def factor_tf_finding_nothing(n: int, *_args: object) -> list[int]:
    """Stand in for trial factoring that finds no factor.

    Returns:
        list[int]: The number itself, as its only factor.
    """
    return [n]


# What each stage is called in the tests' records.
STAGE_LABELS = {0: "tf", 1: "rho", 2: "pm1"}


def stub_steps(
    monkeypatch: pytest.MonkeyPatch,
    record: Callable[[str, Number], None] | None = None,
    ecm_level: int | Callable[[int], int] = ECM_MIN_LEVEL,
) -> list[tuple[str, int]]:
    """Make every stage and final method a stand-in that records itself and marks its work done.

    The numbers run every pretest, then ECM up to a level (or the level a function gives for their digits), each level
    running the curves that bring the work up to it, and then a final method, which leaves them as they were.

    Args:
        monkeypatch: The monkeypatch fixture.
        record: Called with each step's label and its number as it runs, after it is recorded.
        ecm_level: The last level of ECM, or a function giving it from a composite's digits.

    Returns:
        list[tuple[str, int]]: The steps run, by label and number, filled in as they run.
    """
    attempted: list[tuple[str, int]] = []
    model = ecm_to(ecm_level)

    def decision(
        self: Number,
        n: int,
        *,
        claim: bool = False,
        time_left: float | None = None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision:
        return model.decide(self._progress_of(n), claim=claim, time_left=time_left, only=only, job=job)

    def run_stage(self: Number, n: int, stage: int) -> None:
        info = STAGES[stage]
        progress = self._progress_of(n)

        if info.level is None:
            self._progress[n] = progress.after(cast("PretestMethod", info.method))
        else:
            work = EcmWork(b1=ECM_CURVES[info.level][1], curves=level_curves_left(progress, info.level))
            self._progress[n] = progress.after_ecm(work)

        label = STAGE_LABELS.get(stage, "ecm")
        attempted.append((label, self.n))

        if record is not None:
            record(label, self)

    def factor_final(self: Number, _n: int, _method: str, **_kwargs: object) -> None:
        attempted.append(("final", self.n))

        if record is not None:
            record("final", self)

    monkeypatch.setattr(Number, "_decision", decision, raising=True)
    monkeypatch.setattr(Number, "_run_stage", run_stage, raising=True)
    monkeypatch.setattr(Number, "_factor_final", factor_final, raising=True)

    return attempted


def run_interrupted_on(
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["standard", "yafu"],
    count: int,
    interrupt_after: int,
    level: int = STOP_SOON,
) -> tuple[EngineStatus, int]:
    """Run the engine, raising an interrupt after a given number of factorizations.

    Returns:
        tuple[EngineStatus, int]: The status the engine reported and the number of completed factorizations.
    """
    config = make_config(factoring_mode=mode)
    interrupts = InterruptState()
    engine = FactorEngine(config, interrupts)
    numbers = [make_number(n, config) for n in COMPOSITES[:count]]
    completed = 0

    def factor(_label: str, number: Number) -> None:
        nonlocal completed
        completed += 1
        number.methods.append(mode)

        # The interrupt lands while this factorization is running; YAFU is in its own process group, so the run
        # always completes rather than being killed.
        if completed == interrupt_after:
            interrupts._level = level

    def factor_yafu_direct(self: Number) -> None:
        factor("yafu", self)

    _ = stub_steps(monkeypatch, factor)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)

    return engine.run(numbers), completed


@pytest.mark.parametrize("mode", ["yafu", "standard"])
@pytest.mark.parametrize(("count", "interrupt_after"), [(3, 1), (3, 3), (1, 1)])
def test_interrupt_is_reported_regardless_of_when_it_arrives(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], count: int, interrupt_after: int
) -> None:
    """Test that an interrupt is reported even when it arrives during the final number."""
    status, _ = run_interrupted_on(monkeypatch, mode, count, interrupt_after)

    assert status == EngineStatus.INTERRUPTED


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_uninterrupted_run_reports_success(monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]) -> None:
    """Test that an uninterrupted run reports success."""
    status, _ = run_interrupted_on(monkeypatch, mode, 3, 0)

    assert status == EngineStatus.SUCCESS


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_a_single_interrupt_finishes_the_batch(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a single interrupt lets the batch in hand run to completion."""
    _, expected = run_interrupted_on(monkeypatch, mode, 3, 0)
    status, completed = run_interrupted_on(monkeypatch, mode, 3, 1, level=FINISH_BATCH)

    assert status == EngineStatus.SUCCESS
    assert completed == expected


def test_interrupt_before_the_run_starts_no_yafu_factorization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a second interrupt arriving before the run, such as during the fetch, starts no YAFU factorization."""
    interrupts = InterruptState()
    config = make_config(factoring_mode="yafu")
    engine = FactorEngine(config, interrupts)
    factor = Mock()
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)
    interrupts._level = STOP_SOON

    assert engine.run([make_number(n, config) for n in COMPOSITES]) == EngineStatus.INTERRUPTED
    factor.assert_not_called()


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_abandoned_factorization_leaves_the_number_unfactored(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a factorization abandoned by an abort keeps its composite, so shutdown carries it over."""
    config = make_config(factoring_mode=mode)
    engine = FactorEngine(config, InterruptState())
    number = make_number(COMPOSITES[0], config)

    def abandon(*_args: object, **_kwargs: object) -> list[int]:
        raise Interrupted

    for function in ("factor_tf", "factor_yafu_direct"):
        monkeypatch.setattr(f"factortool.number.{function}", abandon, raising=True)

    assert engine.run([number]) == EngineStatus.INTERRUPTED
    assert number.composite_factors == [COMPOSITES[0]]
    assert not number.factored


def abort_once_started(heartbeat: Path, signum: int) -> threading.Thread:
    """Ask for an abort as soon as a stand-in tool's helper is running, which takes three interrupts.

    Returns:
        threading.Thread: The started thread that raises the signal.
    """

    def abort() -> None:
        wait_for_heartbeat(heartbeat)

        for _ in range(ABORT if signum == signal.SIGINT else 1):
            signal.raise_signal(signum)
            time.sleep(0.1)

    thread = threading.Thread(target=abort)
    thread.start()

    return thread


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_an_abort_kills_the_running_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: Literal["standard", "yafu"], signum: int
) -> None:
    """Test that an abort kills the tool, whether it runs in the main thread (YAFU) or a worker thread (rho)."""
    config = make_config(factoring_mode=mode)
    number = make_number(COMPOSITES[0], config)
    heartbeat = tmp_path / "heartbeat"
    finished = threading.Event()

    def factor(n: int, *_args: object, **_kwargs: object) -> list[int]:
        try:
            _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)
        finally:
            finished.set()

        return [n]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor, raising=True)

    with installed_interrupts() as interrupts:
        engine = FactorEngine(config, interrupts)
        thread = abort_once_started(heartbeat, signum)
        start = time.monotonic()
        status = engine.run([number])
        thread.join()

    assert status == EngineStatus.INTERRUPTED
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert finished.is_set()
    assert heartbeat_stopped(heartbeat)
    assert number.composite_factors == [COMPOSITES[0]]


def test_an_abort_kills_a_tool_started_after_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool is still killed when the abort arrives before the tool has been started."""
    config = make_config(factoring_mode="yafu")
    number = make_number(COMPOSITES[0], config)
    heartbeat = tmp_path / "heartbeat"

    def factor(n: int, *_args: object, **_kwargs: object) -> list[int]:
        # The signal lands after the engine has decided to factor this number, but before the tool is running.
        signal.raise_signal(signal.SIGTERM)
        time.sleep(2 * POLL_INTERVAL)
        _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)

        return [n]

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor, raising=True)

    with installed_interrupts() as interrupts:
        engine = FactorEngine(config, interrupts)
        start = time.monotonic()
        status = engine.run([number])

    assert status == EngineStatus.INTERRUPTED
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert not heartbeat.exists() or heartbeat_stopped(heartbeat)
    assert number.composite_factors == [COMPOSITES[0]]


def run_yafu_mode_with_15_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numbers: list[Number]
) -> EngineStatus:
    """Run the engine in YAFU mode with a YAFU that exits with an error for 15 and factors 21.

    Returns:
        EngineStatus: The status the engine reported.
    """

    def yafu(cmd: list[str], *_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "factor(15)":
            raise subprocess.CalledProcessError(1, cmd, "", "it broke")

        return CompletedTool(cmd, 0, "***factors found***\nP1 = 3\nP1 = 7\n", "")

    monkeypatch.setattr("factortool.tools.run_tool", yafu, raising=True)
    config = make_config(work_path=tmp_path, factoring_mode="yafu")

    for number in numbers:
        number._config = config

    return FactorEngine(config, InterruptState()).run(numbers)


def test_a_tool_failure_leaves_its_number_unfactored_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a number a tool fails on is left unfactored while the rest of the batch is still factored."""
    failing, succeeding = make_number(15), make_number(21)

    assert run_yafu_mode_with_15_failing(tmp_path, monkeypatch, [failing, succeeding]) == EngineStatus.SUCCESS
    assert failing.composite_factors == [15]
    assert sorted(succeeding.prime_factors) == [3, 7]


def test_direct_yafu_returning_a_composite_unsplit_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that direct YAFU mode treats an unchanged composite as a tool failure rather than a finished run."""
    config = make_config(work_path=tmp_path, factoring_mode="yafu")
    number = Number(15, config, make_model(), None)
    run_tool = Mock(return_value=CompletedTool([], 0, "***factors found***\nC2 = 15\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.tool_failed


def test_a_single_tool_failure_does_not_end_the_run_with_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a batch whose only tool run failed is not taken as evidence of a broken installation."""
    number = make_number(15)

    assert run_yafu_mode_with_15_failing(tmp_path, monkeypatch, [number]) == EngineStatus.SUCCESS
    assert number.tool_failed


def test_tool_failures_carry_over_from_one_run_to_the_next(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool failing in run after run is reported, even though it only fails once in each."""
    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        _ = run_yafu_mode_with_15_failing(tmp_path, monkeypatch, [make_number(15)])

    with pytest.raises(YafuError, match="has failed 3 times in a row"):
        _ = run_yafu_mode_with_15_failing(tmp_path, monkeypatch, [make_number(15)])


def test_a_number_set_aside_is_skipped_by_the_later_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number a tool failed on during rho is not attempted again by P-1, ECM or the final methods."""
    engine = FactorEngine(make_config(), InterruptState())
    failing, other = (make_number(n) for n in COMPOSITES[:2])

    def fail_rho(label: str, number: Number) -> None:
        if label == "rho" and number is failing:
            number.tool_failed = True

    steps = stub_steps(monkeypatch, fail_rho, ecm_level=0)

    assert engine.run([failing, other]) == EngineStatus.SUCCESS
    assert [step for step in steps if step[0] in {"pm1", "ecm", "final"}] == [("pm1", other.n), ("final", other.n)]


def run_acting_during(
    monkeypatch: pytest.MonkeyPatch, step: Literal["ecm", "final"], act: Callable[[FactorEngine, Number], None]
) -> tuple[EngineStatus, list[tuple[str, int]], list[str]]:
    """Run the standard mode on two numbers, acting on the second while the first is in the given step.

    Returns:
        tuple[EngineStatus, list[tuple[str, int]], list[str]]: The status the engine reported, the ECM and final
            attempts in order, and the messages logged.
    """
    engine = FactorEngine(make_config(), InterruptState())
    first, second = (make_number(n) for n in COMPOSITES[:2])

    def act_during(label: str, number: Number) -> None:
        if label == step and number is first:
            act(engine, second)

    steps = stub_steps(monkeypatch, act_during)

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        status = engine.run([first, second])
    finally:
        logger.remove(sink)

    attempted = [x for x in steps if x[0] in {"ecm", "final"}]

    return status, attempted, [message.rstrip("\n") for message in messages]


def expire(_engine: FactorEngine, number: Number) -> None:
    """Let a number's assignment expire."""
    number.expires_at = time.time()


def interrupt(engine: FactorEngine, _number: Number) -> None:
    """Interrupt the engine so that it stops starting factorizations."""
    engine._interrupts._level = STOP_SOON


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ("ecm", [("ecm", COMPOSITES[0]), ("final", COMPOSITES[0])]),
        ("final", [("ecm", COMPOSITES[0]), ("ecm", COMPOSITES[1]), ("final", COMPOSITES[0])]),
    ],
)
def test_a_number_whose_assignment_expires_during_a_step_is_skipped_for_the_rest_of_it(
    monkeypatch: pytest.MonkeyPatch, step: Literal["ecm", "final"], expected: list[tuple[str, int]]
) -> None:
    """Test that a number whose assignment expires while another is being factored is not started afterward."""
    status, attempted, messages = run_acting_during(monkeypatch, step, expire)

    assert status == EngineStatus.SUCCESS
    assert attempted == expected
    assert f"Skipping {COMPOSITES[1]} <3> as its assignment has expired" in messages


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ("ecm", [("ecm", COMPOSITES[0])]),
        ("final", [("ecm", COMPOSITES[0]), ("ecm", COMPOSITES[1]), ("final", COMPOSITES[0])]),
    ],
)
def test_an_interrupt_during_a_step_leaves_the_numbers_unfinished(
    monkeypatch: pytest.MonkeyPatch, step: Literal["ecm", "final"], expected: list[tuple[str, int]]
) -> None:
    """Test that an interrupt while a number is in ECM or its final method starts nothing else and says so."""
    status, attempted, messages = run_acting_during(monkeypatch, step, interrupt)

    assert status == EngineStatus.INTERRUPTED
    assert attempted == expected
    assert "Leaving 2 numbers unfinished due to interrupt" in messages


@pytest.mark.parametrize("error", [YafuError("YAFU failed"), RuntimeError("bug"), SystemExit(5)])
def test_worker_thread_failure_ends_the_run(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """Test that a failure in a rho worker is raised from the run and stops the numbers still queued from starting."""
    engine = FactorEngine(make_config(), InterruptState())
    attempted: list[int] = []

    def factor_yafu(n: int, *_args: object) -> list[int]:
        attempted.append(n)
        raise error

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    with pytest.raises(type(error)) as raised:
        _ = engine.run([make_number(n) for n in COMPOSITES])

    assert raised.value is error
    assert attempted == [COMPOSITES[0]]


def test_worker_thread_failure_keeps_results_already_in_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a factorization running alongside a failed one finishes and keeps its result."""
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    failing, succeeding = (make_number(n) for n in COMPOSITES[:2])
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    failure_raised = threading.Event()

    def factor_yafu(n: int, *_args: object) -> list[int]:
        _ = both_started.wait()

        if n == failing.n:
            failure_raised.set()
            message = "YAFU failed"
            raise YafuError(message)

        # Outlast the failure, so this result arrives while the run is already ending.
        _ = failure_raised.wait(TOOL_STOP_TIMEOUT)
        time.sleep(0.1)
        return [2, 3, 17]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    with pytest.raises(YafuError):
        _ = engine.run([failing, succeeding])

    assert not failing.factored
    assert sorted(succeeding.prime_factors) == [2, 3, 17]


def test_an_abort_kills_a_worker_outlasting_a_failed_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that an abort arriving while a failed run waits for its other worker kills that worker's tool."""
    failing, outlasting = (make_number(n) for n in COMPOSITES[:2])
    heartbeat = tmp_path / "heartbeat"
    finished = threading.Event()
    threads: list[threading.Thread] = []

    def factor_yafu(n: int, *_args: object) -> list[int]:
        if n == failing.n:
            # Fail only once the other worker's tool is running, so the run has something to wait for. The abort
            # is requested alongside the failure, and may arrive just before or after it.
            wait_for_heartbeat(heartbeat)
            threads.append(abort_once_started(heartbeat, signal.SIGTERM))
            message = "YAFU failed"
            raise YafuError(message)

        try:
            _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)
        finally:
            finished.set()

        return [n]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    with installed_interrupts() as interrupts:
        engine = FactorEngine(make_config(max_threads=2), interrupts)
        start = time.monotonic()

        # Whichever arrived first, the failure is what the run reports.
        with pytest.raises(YafuError):
            _ = engine.run([failing, outlasting])

        for thread in threads:
            thread.join()

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert finished.is_set()
    assert heartbeat_stopped(heartbeat)
    assert not failing.factored
    assert outlasting.composite_factors == [COMPOSITES[1]]


class FakeClock:
    """A stand-in for the engine's time module, advanced by hand."""

    def __init__(self) -> None:
        """Initialize the clock at an arbitrary time."""
        self.now: float = 1000.0

    def monotonic(self) -> float:
        """Report the current fake time.

        Returns:
            float: The current fake time in seconds.
        """
        return self.now


def run_with_clock(
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["standard", "yafu"],
    limits: TimeLimits,
    *,
    wait_before_run: float = 0.0,
    seconds_per_factorization: float = 0.0,
) -> tuple[EngineStatus, list[Number]]:
    """Run the engine against a fake clock that advances before the run and during each factorization.

    Returns:
        tuple[EngineStatus, list[Number]]: The status the engine reported and the numbers it was given.
    """
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    config = make_config(factoring_mode=mode)
    engine = FactorEngine(config, InterruptState())
    numbers = [make_number(n, config) for n in COMPOSITES]

    def factor(self: Number, *_args: object, **_kwargs: object) -> None:
        clock.now += seconds_per_factorization
        self.prime_factors = [self.n]
        self.composite_factors = []

    for method in ("factor_yafu_direct", "factor_stage"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", factor, raising=True)

    clock.now += wait_before_run

    return engine.run(numbers, limits), numbers


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_time_before_the_run_does_not_count_toward_the_time_limit(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that time passing between creating the engine and running it, such as a slow fetch, is not counted."""
    status, numbers = run_with_clock(monkeypatch, mode, TimeLimits(soft=1200.0), wait_before_run=7200.0)

    assert status == EngineStatus.SUCCESS
    assert all(x.factored for x in numbers)


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_the_time_limit_says_how_many_numbers_it_leaves_unfinished(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a run ended by the time limit logs how many numbers it leaves unfinished."""
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        _ = run_with_clock(monkeypatch, mode, TimeLimits(soft=1200.0), seconds_per_factorization=1000.0)
    finally:
        logger.remove(sink)

    assert "Leaving 1 number unfinished due to the time limit\n" in messages


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_exceeding_the_time_limit_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that the run stops starting factorizations once the time limit has passed."""
    status, numbers = run_with_clock(monkeypatch, mode, TimeLimits(soft=1200.0), seconds_per_factorization=1000.0)

    assert status == EngineStatus.TIME_LIMIT_EXCEEDED
    assert [x.factored for x in numbers] == [True, True, False]


@pytest.mark.parametrize("step", ["rho", "pm1"])
def test_exceeding_the_time_limit_stops_queued_concurrent_work(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    """Test that no more queued numbers are started once the time limit has passed."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(), InterruptState())
    attempted: list[int] = []

    def factor(label: str, number: Number) -> None:
        if label == step:
            attempted.append(number.n)
            clock.now += 1000.0

    _ = stub_steps(monkeypatch, factor)

    assert engine.run([make_number(n) for n in COMPOSITES], TimeLimits(soft=1200.0)) == EngineStatus.TIME_LIMIT_EXCEEDED
    assert attempted == COMPOSITES[:2]


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_a_run_without_a_time_limit_is_never_cut_short(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a run given no time limit finishes however long it takes."""
    status, numbers = run_with_clock(monkeypatch, mode, TimeLimits(), seconds_per_factorization=1e9)

    assert status == EngineStatus.SUCCESS
    assert all(x.factored for x in numbers)


def test_each_run_gets_a_fresh_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a second run on the same engine isn't charged for the first run's time."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    config = make_config(factoring_mode="yafu")
    engine = FactorEngine(config, InterruptState())

    def factor(self: Number) -> None:
        clock.now += 1000.0
        self.prime_factors = [self.n]
        self.composite_factors = []

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)

    assert engine.run([make_number(COMPOSITES[0], config)], TimeLimits(soft=1200.0)) == EngineStatus.SUCCESS
    assert engine.run([make_number(COMPOSITES[1], config)], TimeLimits(soft=1200.0)) == EngineStatus.SUCCESS


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_numbers_whose_assignment_has_expired_are_skipped(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that no work is started on a number whose assignment has expired, while other numbers are unaffected."""
    config = make_config(factoring_mode=mode)
    engine = FactorEngine(config, InterruptState())
    lapsed, assigned, unassigned = (make_number(n, config) for n in COMPOSITES)
    lapsed.expires_at = time.time()
    assigned.expires_at = time.time() + 3600.0
    attempted: set[int] = set()

    def factor(self: Number, *_args: object, **_kwargs: object) -> None:
        attempted.add(self.n)
        self.prime_factors = [self.n]
        self.composite_factors = []

    for method in ("factor_yafu_direct", "factor_stage"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", factor, raising=True)

    assert engine.run([lapsed, assigned, unassigned]) == EngineStatus.SUCCESS
    assert attempted == {assigned.n, unassigned.n}
    assert not lapsed.factored


def slow_tool_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: Literal["standard", "yafu"],
    finished: frozenset[int],
    max_threads: int = 1,
) -> FactorEngine:
    """Build an engine whose tools run until they are killed, apart from on the numbers given as finished.

    Returns:
        FactorEngine: The engine, in the given factoring mode.
    """

    def factor(n: int, *_args: object, **_kwargs: object) -> list[int]:
        if n not in finished:
            _ = run_tool(
                make_tool_with_helper(tmp_path / f"heartbeat-{n}"), tmp_path, 1, description=f"the tool on {n}"
            )

        return [2, n // 2]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor, raising=True)

    def is_prime(n: int) -> bool:
        return n not in COMPOSITES

    monkeypatch.setattr("factortool.number.is_prime", is_prime, raising=True)

    config = make_config(factoring_mode=mode, max_threads=max_threads)

    return FactorEngine(config, InterruptState())


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_the_hard_time_limit_kills_the_running_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a tool still running at the hard time limit is killed, without counting as a tool failure."""
    engine = slow_tool_engine(monkeypatch, tmp_path, mode, frozenset())
    numbers = [make_number(n, engine._config) for n in COMPOSITES[:2]]
    tool_failures.reset()
    start = time.monotonic()

    assert engine.run(numbers, TimeLimits(hard=1.0)) == EngineStatus.TIME_LIMIT_EXCEEDED
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(tmp_path / f"heartbeat-{COMPOSITES[0]}")
    assert [x.composite_factors for x in numbers] == [[n] for n in COMPOSITES[:2]]
    assert not any(x.tool_failed for x in numbers)
    assert not tool_failures._streaks


def test_a_hard_time_limit_below_the_soft_one_still_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that nothing is started once the hard time limit has passed, even if the soft one has not."""
    limits = TimeLimits(soft=1e9, hard=1200.0)
    status, numbers = run_with_clock(monkeypatch, "yafu", limits, seconds_per_factorization=1000.0)

    assert status == EngineStatus.TIME_LIMIT_EXCEEDED
    assert [x.factored for x in numbers] == [True, True, False]


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_a_tool_is_killed_when_its_assignment_expires(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: Literal["standard", "yafu"]
) -> None:
    """Test that an assignment's expiry ends the work on that number alone, leaving the rest of the batch to run."""
    engine = slow_tool_engine(monkeypatch, tmp_path, mode, frozenset({COMPOSITES[1]}))
    expiring, other = (make_number(n, engine._config) for n in COMPOSITES[:2])
    expiring.expires_at = time.time() + 1.0
    other.expires_at = time.time() + 3600.0
    start = time.monotonic()

    assert engine.run([expiring, other]) == EngineStatus.SUCCESS
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(tmp_path / f"heartbeat-{expiring.n}")
    assert expiring.composite_factors == [expiring.n]
    assert not expiring.tool_failed
    assert other.factored


def test_tools_running_at_once_are_each_killed_at_their_own_expiry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that one worker's deadline does not apply to a tool another worker is running at the same time."""
    sooner, later = (make_number(n) for n in COMPOSITES[:2])
    now = time.time()
    sooner.expires_at = now + 1.0
    later.expires_at = now + 3.0
    engine = slow_tool_engine(monkeypatch, tmp_path, "standard", frozenset(), max_threads=2)

    assert engine.run([sooner, later]) == EngineStatus.SUCCESS

    # Each helper stops writing its heartbeat when it is killed.
    stopped = {x.n: (tmp_path / f"heartbeat-{x.n}").stat().st_mtime for x in (sooner, later)}

    assert stopped[sooner.n] == pytest.approx(sooner.expires_at, abs=0.75)
    assert stopped[later.n] == pytest.approx(later.expires_at, abs=0.75)
    assert [x.composite_factors for x in (sooner, later)] == [[sooner.n], [later.n]]


def test_a_number_expired_in_one_run_is_not_skipped_with_a_new_assignment_in_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a reused engine forgets which numbers had expired, as equal numbers are the same to it."""
    config = make_config(factoring_mode="yafu")
    engine = FactorEngine(config, InterruptState())
    lapsed, reassigned = make_number(COMPOSITES[0], config), make_number(COMPOSITES[0], config)
    lapsed.expires_at = time.time()
    reassigned.expires_at = time.time() + 3600.0
    factor = Mock()
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)

    assert engine.run([lapsed]) == EngineStatus.SUCCESS
    factor.assert_not_called()

    assert engine.run([reassigned]) == EngineStatus.SUCCESS
    factor.assert_called_once_with(reassigned)


def test_composites_too_small_for_nfs_are_finished_with_siqs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a composite below the CADO-NFS minimum is finished with SIQS when only SIQS has a cost."""
    n = C41_FACTORS[0] * C41_FACTORS[1]
    config = make_config(work_path=tmp_path)
    number = Number(n, config, FactoringModel(config, flat_costs({"siqs": 0.001})), None)
    methods: list[str] = []

    def yafu(cmd: list[str], *_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        method = cmd[1].split("(", maxsplit=1)[0]
        methods.append(method)
        output = "".join(f"P21 = {p}\n" for p in C41_FACTORS) if method == "siqs" else f"C41 = {n}\n"
        return CompletedTool(cmd, 0, output, "")

    monkeypatch.setattr("factortool.tools.run_tool", yafu, raising=True)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert methods[-1] == "siqs"
    assert number.factored
    assert sorted(number.prime_factors) == C41_FACTORS


def test_ecm_skips_levels_a_number_has_already_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the engine keeps going through levels a pending number's composites have already reached."""
    config = make_config()
    early = Number(105, config, make_model(), None)
    ahead = Number(1001, config, make_model(), None)
    ahead._progress = {1001: CompositeProgress(n=1001, completed=PRETESTED, ecm_work=schedule_work(ECM_MIN_LEVEL + 1))}
    steps = stub_steps(monkeypatch, ecm_level=lambda digits: {3: ECM_MIN_LEVEL, 4: ECM_MIN_LEVEL + 2}[digits])

    assert FactorEngine(config, InterruptState()).run([early, ahead]) == EngineStatus.SUCCESS
    assert [x for x in steps if x[0] == "ecm"] == [("ecm", 105), ("ecm", 1001)]
    assert [x._progress_of(x.n).ecm_level for x in (early, ahead)] == [ECM_MIN_LEVEL, ECM_MIN_LEVEL + 2]


@pytest.mark.parametrize(("mode", "steps"), [("yafu", ["yafu"]), ("standard", ["ecm", "final"])])
def test_numbers_are_factored_at_once_sharing_the_cpus(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], steps: list[str]
) -> None:
    """Test that ECM, the final methods and yafu mode run every number at once, all but ECM sharing the spare CPUs."""
    config = make_config(factoring_mode=mode, max_threads=6)
    engine = FactorEngine(config, InterruptState())
    numbers = [make_number(n, config) for n in COMPOSITES]
    all_started = threading.Barrier(len(numbers), timeout=TOOL_STOP_TIMEOUT)
    held: dict[tuple[str, int], int] = {}

    def record(label: str, number: Number) -> None:
        if label in {"ecm", "final", "yafu"}:
            held[label, number.n] = job_cpus()
            _ = all_started.wait()

    def factor_yafu_direct(self: Number) -> None:
        record("yafu", self)

    _ = stub_steps(monkeypatch, record)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)

    assert engine.run(numbers) == EngineStatus.SUCCESS

    # Six CPUs among three numbers give each two, except in ECM, which always runs single-threaded.
    assert held == {(step, n): 1 if step == "ecm" else 2 for step in steps for n in COMPOSITES}


def test_each_step_says_how_many_numbers_are_left_when_it_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the first job of each step logs the step and how many numbers are left, once only."""

    def factor_during_ecm(_engine: FactorEngine, number: Number) -> None:
        number.prime_factors = [2, 3, 17]
        number.composite_factors = []

    status, attempted, messages = run_acting_during(monkeypatch, "ecm", factor_during_ecm)

    assert status == EngineStatus.SUCCESS
    assert attempted == [("ecm", COMPOSITES[0]), ("final", COMPOSITES[0])]
    assert [message for message in messages if message.startswith(("Using", "Starting"))] == [
        "Using standard factoring mode for 2 numbers",
        "Starting trial factoring (2 of 2 numbers left)",
        "Starting rho factoring (2 of 2 numbers left)",
        "Starting P-1 factoring (2 of 2 numbers left)",
        f"Starting ECM to t-level {ECM_MIN_LEVEL} with B1 = {ECM_CURVES[ECM_MIN_LEVEL][1]} (2 of 2 numbers left)",
        "Starting final factoring (1 of 2 numbers left)",
    ]


def test_a_number_starts_its_next_step_without_waiting_for_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number goes on to its final method while another is still in ECM, which waits for it to start."""
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    fast, slow = (make_number(n) for n in COMPOSITES[:2])
    fast_final_started = threading.Event()

    def wait_for_fast(label: str, number: Number) -> None:
        if label == "ecm" and number is slow:
            assert fast_final_started.wait(TOOL_STOP_TIMEOUT)

        if label == "final" and number is fast:
            fast_final_started.set()

    steps = stub_steps(monkeypatch, wait_for_fast)

    assert engine.run([fast, slow]) == EngineStatus.SUCCESS
    attempted = [x for x in steps if x[0] in {"ecm", "final"}]
    assert attempted.index(("final", fast.n)) < attempted.index(("final", slow.n))
    assert sorted(attempted) == sorted([("ecm", fast.n), ("ecm", slow.n), ("final", fast.n), ("final", slow.n)])


def test_the_earliest_step_queued_starts_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number's later step waits for every earlier step queued, and then the larger number goes first."""
    engine = FactorEngine(make_config(), InterruptState())
    numbers = [make_number(n) for n in sorted(COMPOSITES)]
    attempted = stub_steps(monkeypatch, ecm_level=0)

    assert engine.run(numbers) == EngineStatus.SUCCESS
    # Trial factoring runs on each number in turn, in the order given, before the steps run as jobs.
    assert attempted == [
        *(("tf", n) for n in sorted(COMPOSITES)),
        *((method, n) for method in ("rho", "pm1", "final") for n in COMPOSITES),
    ]


@pytest.mark.parametrize(
    ("order", "steps"),
    [
        ("smallest", [(method, n) for method in ("rho", "pm1", "final") for n in sorted(COMPOSITES)]),
        ("depth", [(method, n) for n in sorted(COMPOSITES) for method in ("rho", "pm1", "final")]),
    ],
)
def test_a_run_starts_its_steps_in_the_job_order(
    monkeypatch: pytest.MonkeyPatch, order: JobOrder, steps: list[tuple[str, int]]
) -> None:
    """Test that a run on one CPU starts the steps by step, smallest number first, or each number's in turn."""
    engine = FactorEngine(make_config(job_order=order), InterruptState())
    attempted = stub_steps(monkeypatch, ecm_level=0)

    assert engine.run([make_number(n) for n in COMPOSITES]) == EngineStatus.SUCCESS
    assert attempted[len(COMPOSITES) :] == steps


@pytest.mark.parametrize(("order", "first"), [("largest", max), ("smallest", min), ("depth", min)])
def test_a_yafu_run_starts_its_numbers_in_the_job_order(
    monkeypatch: pytest.MonkeyPatch, order: JobOrder, first: Callable[[list[int]], int]
) -> None:
    """Test that a yafu run on one CPU starts the largest number first, or the smallest."""
    engine = FactorEngine(make_config(factoring_mode="yafu", job_order=order), InterruptState())
    started: list[int] = []

    def factor_yafu_direct(self: Number) -> None:
        started.append(self.n)
        self.prime_factors = [*self.prime_factors, *self.composite_factors]
        self.composite_factors = []

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)

    assert engine.run([make_number(n) for n in COMPOSITES]) == EngineStatus.SUCCESS
    assert started[0] == first(COMPOSITES)
    assert sorted(started) == sorted(COMPOSITES)


def test_a_step_no_longer_needed_when_its_job_starts_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a step queued for a number isn't run if its model no longer chooses it when its job starts."""
    engine = FactorEngine(make_config(), InterruptState())
    first, second = (make_number(n) for n in COMPOSITES[:2])
    level = ECM_MIN_LEVEL

    def stop_ecm(label: str, _number: Number) -> None:
        nonlocal level

        # Both numbers were queued for ECM, but the second no longer needs it.
        if label == "ecm":
            level = 0

    steps = stub_steps(monkeypatch, stop_ecm, ecm_level=lambda _: level)

    assert engine.run([first, second]) == EngineStatus.SUCCESS
    assert [x for x in steps if x[0] in {"ecm", "final"}] == [("ecm", first.n), ("final", first.n), ("final", second.n)]


def test_a_composite_a_final_method_leaves_goes_through_the_steps_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite a final method leaves gets the steps its model chooses for it, then a final method."""
    number = make_number(3 * 5 * 7)
    calls: list[tuple[str, int]] = []

    def script(progress: CompositeProgress) -> Decision:
        if progress.n == 35 and "rho" not in progress.completed:
            return Decision(stage=1)

        return Decision(final_method="siqs")

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        calls.append(("final", n))
        return {105: [3, 35], 35: [5, 7]}[n]

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        calls.append((method, n))
        return [n]

    number._model = ScriptedModel(script)
    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    assert FactorEngine(make_config(), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert calls == [("final", 105), ("rho", 35), ("final", 35)]
    assert number.factored


@pytest.mark.parametrize(("mode", "step"), [("yafu", "yafu"), ("standard", "final")])
def test_a_final_job_holds_the_cpus_its_number_needs(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], step: str
) -> None:
    """Test that a number needing more CPUs than its share is given them, told the time left before its deadline."""
    config = make_config(factoring_mode=mode, max_threads=4)
    engine = FactorEngine(config, InterruptState())
    numbers = [make_number(n, config) for n in COMPOSITES]
    big = numbers[1]
    big.expires_at = time.time() + 3600.0
    held: dict[int, int] = {}
    asked: dict[int, float | None] = {}

    def record(label: str, number: Number) -> None:
        if label == step:
            held[number.n] = job_cpus()

    def final_cpus(self: Number, time_left: float | None) -> int:
        assert self._config.factoring_mode == mode
        asked[self.n] = time_left
        return 4 if self is big else 1

    def factor_yafu_direct(self: Number) -> None:
        record("yafu", self)

    _ = stub_steps(monkeypatch, record)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    monkeypatch.setattr(Number, "final_cpus", final_cpus, raising=True)

    assert engine.run(numbers) == EngineStatus.SUCCESS

    assert held[big.n] == 4
    assert asked[COMPOSITES[0]] is None
    assert asked[big.n] == pytest.approx(3600.0, abs=60.0)


@pytest.mark.parametrize(("mode", "step"), [("yafu", "yafu"), ("standard", "final")])
def test_a_number_sure_to_outlast_its_assignment_is_not_finished(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], step: str
) -> None:
    """Test that a number whose final method can't finish before its assignment expires is skipped, and says so.

    A number without an assignment is never asked, as it has no expiry to outlast.
    """
    config = make_config(factoring_mode=mode)
    engine = FactorEngine(config, InterruptState())
    doomed, assigned, unassigned = (make_number(n, config) for n in COMPOSITES)
    doomed.expires_at = assigned.expires_at = time.time() + 3600.0
    finished: list[int] = []
    asked: list[int] = []
    messages: list[str] = []

    def record(label: str, number: Number) -> None:
        if label == step:
            finished.append(number.n)

    def cannot_finish(self: Number, time_left: float) -> bool:
        assert self._config.factoring_mode == mode
        assert time_left == pytest.approx(3600.0, abs=60.0)
        asked.append(self.n)
        return self is doomed

    def factor_yafu_direct(self: Number) -> None:
        record("yafu", self)

    _ = stub_steps(monkeypatch, record)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    monkeypatch.setattr(Number, "cannot_finish", cannot_finish, raising=True)
    dropped: list[int] = []

    def drop_assignment(self: Number) -> None:
        dropped.append(self.n)

    monkeypatch.setattr(Number, "drop_assignment", drop_assignment, raising=True)
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        assert engine.run([doomed, assigned, unassigned]) == EngineStatus.SUCCESS
    finally:
        logger.remove(sink)

    assert sorted(finished) == sorted([assigned.n, unassigned.n])
    assert sorted(set(asked)) == sorted([doomed.n, assigned.n])
    assert dropped == [doomed.n]
    assert len([m for m in messages if "left on its assignment" in m]) == 1


def test_a_final_job_is_told_the_time_left_before_the_hard_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the hard time limit is a final job's deadline too, as its tool is abandoned there."""
    engine = FactorEngine(make_config(), InterruptState())
    asked: list[float | None] = []

    def final_cpus(self: Number, time_left: float | None) -> int:
        assert self._config.factoring_mode == "standard"
        asked.append(time_left)
        return 1

    _ = stub_steps(monkeypatch)
    monkeypatch.setattr(Number, "final_cpus", final_cpus, raising=True)

    assert engine.run([make_number(COMPOSITES[0])], TimeLimits(hard=1000.0)) == EngineStatus.SUCCESS
    assert asked
    assert all(x is not None and 990.0 < x <= 1000.0 for x in asked)


# The level of ECM the chunk tests run, its B1, the work its composites have had before it, and the curves of it left
# after that work.
CHUNKED_LEVEL = 30
CHUNKED_B1 = ECM_CURVES[CHUNKED_LEVEL][1]
BEFORE_CHUNKED = schedule_work(CHUNKED_LEVEL - 1)
CHUNKED_CURVES = ladder_curves(CHUNKED_LEVEL)

# Primes, and a composite to be their cofactor, as the chunk tests take them.
PRIME = 1009
CHUNKED = 10**40 + 1

# A stand-in for factor_ecm's outcome of a chunk, from its composite, curves and index.
type ChunkScript = Callable[[int, int, int], EcmRun]


def split_evenly(parts: int) -> Callable[[int, int, int], tuple[int, ...]]:
    """Give a stand-in for FactoringModel.ecm_chunks dividing curves into even chunks, or one if fewer.

    Returns:
        Callable[[int, int, int], tuple[int, ...]]: The stand-in.
    """

    def ecm_chunks(_level: int, _digits: int, curves: int) -> tuple[int, ...]:
        if curves < parts:
            return (curves,)

        base, extra = divmod(curves, parts)
        return tuple(base + (i < extra) for i in range(parts))

    return ecm_chunks


class ChunkRuns:
    """The runs of ECM and final methods made by the numbers of a chunk test, as they are made."""

    def __init__(self) -> None:
        """Initialize with no runs made."""
        self.lock: threading.Lock = threading.Lock()
        self.ecm: list[tuple[int, int | None, int]] = []
        self.finished: list[int] = []

    def parts(self, n: int) -> list[int]:
        """Give the chunks of ECM run on a composite, by index, in order.

        Returns:
            list[int]: The indexes.
        """
        with self.lock:
            return sorted(part for x, _, part in self.ecm if x == n)

    def curves(self, n: int) -> int:
        """Give the curves of ECM asked for on a composite.

        Returns:
            int: The curves.
        """
        with self.lock:
            return sum(curves or CHUNKED_CURVES for x, curves, _ in self.ecm if x == n)


def chunked_ecm(monkeypatch: pytest.MonkeyPatch, script: ChunkScript) -> ChunkRuns:
    """Make ECM a stand-in following a script, and the final methods ones that finish a composite as if it were prime.

    Of the numbers the tests use, only PRIME is taken to be prime.

    Returns:
        ChunkRuns: The runs, filled in as they are made.
    """
    runs = ChunkRuns()

    def factor_ecm(n: int, _level: int, *_args: object, curves: int | None = None, part: int = 0) -> EcmRun:
        with runs.lock:
            runs.ecm.append((n, curves, part))

        return script(n, curves or CHUNKED_CURVES, part)

    def factor_final(self: Number, n: int, _method: str, **_kwargs: object) -> None:
        with runs.lock:
            runs.finished.append(n)

        remaining = list(self.composite_factors)
        remaining.remove(n)
        self.prime_factors = [*self.prime_factors, n]
        self.composite_factors = remaining

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", frozenset({PRIME}).__contains__, raising=True)
    monkeypatch.setattr(Number, "_factor_final", factor_final, raising=True)

    return runs


def chunked_number(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    parts: int,
    *,
    model: FactoringModel | None = None,
    backend: object = None,
    progress: CompositeProgress | None = None,
) -> Number:
    """Build a number whose composite has had ECM up to the level before CHUNKED_LEVEL, which it runs in some parts.

    Returns:
        Number: The number.
    """
    model = model or ecm_to(CHUNKED_LEVEL)
    monkeypatch.setattr(model, "ecm_chunks", split_evenly(parts), raising=True)
    progress = progress or CompositeProgress(n=n, completed=PRETESTED, ecm_work=BEFORE_CHUNKED)

    return Number(n, make_config(), model, cast("ResultSink | None", backend), progress=[progress])


def chunk_work(curves: int) -> EcmWork:
    """Give the work of curves of CHUNKED_LEVEL.

    Returns:
        EcmWork: The work.
    """
    return EcmWork(b1=CHUNKED_B1, curves=curves)


def finding_nothing(n: int, curves: int, _part: int) -> EcmRun:
    """Stand in for a chunk of ECM that finds no factor.

    Returns:
        EcmRun: The outcome.
    """
    return EcmRun([n], chunk_work(curves))


def test_one_number_runs_a_level_of_ecm_on_every_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number alone in its batch runs a level of ECM as chunks on every CPU at once, each on one."""
    cpus = 4
    all_running = threading.Barrier(cpus, timeout=TOOL_STOP_TIMEOUT)
    held: list[int] = []

    def script(n: int, curves: int, part: int) -> EcmRun:
        held.append(job_cpus())
        _ = all_running.wait()
        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, cpus)

    assert FactorEngine(make_config(max_threads=cpus), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert held == [1] * cpus
    assert runs.parts(CHUNKED) == list(range(cpus))
    assert runs.curves(CHUNKED) == CHUNKED_CURVES
    assert runs.finished == [CHUNKED]
    assert number.factored


def test_a_level_stops_claiming_chunks_once_another_job_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the job of a level's first chunk runs no more of its chunks once another job has raised.

    The run is ending, so going on with the level's chunks one after another would only delay its end.
    """
    started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def script(n: int, curves: int, part: int) -> EcmRun:
        _ = started.wait()

        if part == 1:
            msg = "bug"
            raise RuntimeError(msg)

        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while not run_failed() and time.monotonic() < deadline:
            time.sleep(0.01)

        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 6)

    with pytest.raises(RuntimeError, match="bug"):
        _ = FactorEngine(make_config(max_threads=2), InterruptState()).run([number])

    assert runs.parts(CHUNKED) == [0, 1]


def test_a_level_of_ecm_of_one_chunk_runs_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level the model doesn't divide runs as one job asking for its curves left, as before chunks."""
    runs = chunked_ecm(monkeypatch, finding_nothing)
    number = chunked_number(monkeypatch, CHUNKED, 1)

    assert FactorEngine(make_config(max_threads=4), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert runs.ecm == [(CHUNKED, CHUNKED_CURVES, 0)]
    assert runs.finished == [CHUNKED]


def test_a_factor_found_mid_level_drops_the_chunks_not_started_and_replans_the_cofactor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a chunk finding a factor while another runs drops the rest, and the cofactor runs the curves left.

    The chunk running alongside finds nothing, and its curves count on the cofactor, as do the curves the chunk that
    found the factor ran.
    """
    n = PRIME * CHUNKED
    second_started = threading.Event()
    split = threading.Event()
    apply = Number._apply_ecm_chunk

    def applied(self: Number, level: ChunkedLevel, run: EcmRun) -> None:
        apply(self, level, run)

        if len(run.factors) > 1:
            split.set()

    def script(composite: int, curves: int, part: int) -> EcmRun:
        if composite != n:
            return finding_nothing(composite, curves, part)

        if part == 0:
            assert second_started.wait(TOOL_STOP_TIMEOUT)
            return EcmRun([PRIME, CHUNKED], chunk_work(9), (PRIME,))

        second_started.set()
        assert split.wait(TOOL_STOP_TIMEOUT)
        return finding_nothing(composite, curves, part)

    monkeypatch.setattr(Number, "_apply_ecm_chunk", applied, raising=True)
    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, n, 4)
    total = CHUNKED_CURVES

    assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert runs.parts(n) == [0, 1]
    assert runs.curves(CHUNKED) == total - 9 - split_evenly(4)(CHUNKED_LEVEL, 41, total)[1]
    assert runs.parts(CHUNKED) == [0, 1, 2, 3]
    assert number.prime_factors == [PRIME, CHUNKED]
    assert runs.finished == [CHUNKED]


def test_a_tool_failing_in_a_chunk_drops_the_rest_of_the_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk's tool failure sets its number aside and ends its level once the chunk alongside ends.

    The run goes on without the number, and nothing waits for the chunks not started.
    """
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    set_aside = threading.Event()
    original = Number._set_aside

    def noted(self: Number, failure: ToolFailure) -> None:
        original(self, failure)
        set_aside.set()

    def script(n: int, curves: int, part: int) -> EcmRun:
        _ = both_started.wait()

        if part == 0:
            message = "YAFU failed"
            raise ToolFailure(message)

        # It ends only once the failure has dropped the chunks not started, so that its CPU can't start one first.
        assert set_aside.wait(TOOL_STOP_TIMEOUT)
        return finding_nothing(n, curves, part)

    monkeypatch.setattr(Number, "_set_aside", noted, raising=True)
    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 4)

    assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.tool_failed
    assert runs.parts(CHUNKED) == [0, 1]
    assert runs.finished == []


def test_a_tool_failing_repeatedly_in_a_chunk_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk's repeated tool failures end the run with their error, leaving the chunks not started."""

    def script(_n: int, _curves: int, _part: int) -> EcmRun:
        message = "YAFU keeps failing"
        raise YafuError(message)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 4)

    with pytest.raises(YafuError):
        _ = FactorEngine(make_config(), InterruptState()).run([number])

    assert runs.parts(CHUNKED) == [0]
    assert runs.finished == []


def test_an_interrupted_level_resumes_with_the_curves_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the chunks of a level that ended before an interrupt are kept, and a later run runs only the rest."""
    interrupts = InterruptState()
    checkpoints: list[tuple[CompositeProgress, ...]] = []

    def script(n: int, curves: int, part: int) -> EcmRun:
        if part == 1:
            interrupts._level = STOP_SOON

        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, script)

    def checkpoint(number: Number) -> None:
        checkpoints.append(number.progress)

    backend = Mock(checkpoint=Mock(side_effect=checkpoint))
    number = chunked_number(monkeypatch, CHUNKED, 4, backend=backend)
    total = CHUNKED_CURVES

    assert FactorEngine(make_config(), interrupts).run([number]) == EngineStatus.INTERRUPTED
    assert runs.parts(CHUNKED) == [0, 1]
    first, second = split_evenly(4)(CHUNKED_LEVEL, 41, total)[:2]
    assert checkpoints[-1] == (
        CompositeProgress(
            n=CHUNKED, completed=PRETESTED, ecm_work=(*BEFORE_CHUNKED, chunk_work(first), chunk_work(second))
        ),
    )

    resumed = chunked_number(monkeypatch, CHUNKED, 4, progress=checkpoints[-1][0])
    runs.ecm.clear()

    assert FactorEngine(make_config(), InterruptState()).run([resumed]) == EngineStatus.SUCCESS
    assert runs.curves(CHUNKED) == total - first - second
    assert runs.parts(CHUNKED) == [0, 1, 2, 3]
    assert runs.finished == [CHUNKED]


def test_a_level_explored_as_chunks_is_reported_once_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level of ECM explored, run as chunks at once, tells the model once that it ran, as its last ends."""
    stage = FIRST_ECM_STAGE + CHUNKED_LEVEL - ECM_MIN_LEVEL

    def script(progress: CompositeProgress) -> Decision:
        if stage_position(progress) <= stage:
            return Decision(stage=stage, explore=True)

        return Decision(final_method="siqs")

    model = ScriptedModel(script)
    explored = Mock()
    monkeypatch.setattr(model, "explored", explored, raising=True)
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def ecm(n: int, curves: int, part: int) -> EcmRun:
        _ = both_started.wait()
        assert not explored.called
        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, ecm)
    number = chunked_number(monkeypatch, CHUNKED, 2, model=model)

    assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert runs.parts(CHUNKED) == [0, 1]
    explored.assert_called_once_with(Decision(stage=stage, explore=True), len(str(CHUNKED)), succeeded=True)
    assert runs.finished == [CHUNKED]


def test_a_number_expiring_during_a_chunk_drops_the_rest_of_its_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the chunks not started of a number whose assignment expires during one are dropped, and none waits."""

    def script(n: int, curves: int, part: int) -> EcmRun:
        number.expires_at = time.time()
        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 4)
    number.expires_at = time.time() + 3600.0

    assert FactorEngine(make_config(), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert runs.parts(CHUNKED) == [0]
    assert number.outcome == Outcome.EXPIRED
    assert runs.finished == []


def test_a_chunk_abandoned_at_the_hard_time_limit_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk whose tool is abandoned at the hard time limit leaves the rest of its level unstarted."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)

    def script(_n: int, _curves: int, _part: int) -> EcmRun:
        clock.now += 20.0
        message = "ECM"
        raise ToolDeadlineExceeded(message)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 4)

    status = FactorEngine(make_config(), InterruptState()).run([number], TimeLimits(hard=10.0))

    assert status == EngineStatus.TIME_LIMIT_EXCEEDED
    assert runs.parts(CHUNKED) == [0]
    assert not number.factored


def test_a_levels_other_chunks_wait_behind_every_other_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the chunks of a level but its first start only once no other number's step, even its final one, waits.

    The larger number runs its level's first chunk on one CPU while the other number runs rho on the other. Rho ends
    once that chunk has started, and P-1 and the final step, which come after ECM, take the CPU it frees before any of
    the level's other chunks, which then fill it. The first chunk's job goes on with the chunks still to start.
    """
    small = 10**30 + 3
    first_chunk_started = threading.Event()
    final_started = threading.Event()
    seen: dict[str, list[int]] = {}

    def script(n: int, curves: int, part: int) -> EcmRun:
        if part == 0:
            first_chunk_started.set()
            assert final_started.wait(TOOL_STOP_TIMEOUT)

        return finding_nothing(n, curves, part)

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        if method == "rho":
            assert first_chunk_started.wait(TOOL_STOP_TIMEOUT)
        else:
            seen["pm1"] = runs.parts(CHUNKED)

        return [n]

    runs = chunked_ecm(monkeypatch, script)
    factor_final = Number._factor_final

    def recording_final(self: Number, n: int, method: str, *, explored: bool = False) -> None:
        if n == small:
            seen["final"] = runs.parts(CHUNKED)
            final_started.set()

        factor_final(self, n, method, explored=explored)

    monkeypatch.setattr(Number, "_factor_final", recording_final, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    large = chunked_number(monkeypatch, CHUNKED, 4)
    other = chunked_number(
        monkeypatch,
        small,
        1,
        model=ecm_to(ECM_MIN_LEVEL - 1),
        progress=CompositeProgress(n=small, completed=frozenset({"tf"})),
    )

    assert FactorEngine(make_config(max_threads=2), InterruptState()).run([large, other]) == EngineStatus.SUCCESS
    assert seen == {"pm1": [0], "final": [0]}
    assert runs.parts(CHUNKED) == [0, 1, 2, 3]
    assert sorted(runs.finished) == sorted([CHUNKED, small])


def test_a_levels_first_chunk_runs_the_rest_on_one_cpu_while_nothing_is_spare(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level's first chunk's job runs the chunks still to start, so the level goes on as on one CPU.

    The chunks it claims aren't run again by their own jobs.
    """
    threads: dict[int, int] = {}

    def script(n: int, curves: int, part: int) -> EcmRun:
        threads[part] = threading.get_ident()
        return finding_nothing(n, curves, part)

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, 4)

    assert FactorEngine(make_config(), InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert runs.parts(CHUNKED) == [0, 1, 2, 3]
    assert len(set(threads.values())) == 1
    assert runs.curves(CHUNKED) == CHUNKED_CURVES


def test_failing_chunks_of_one_level_count_once_toward_the_tools_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that chunks of one level failing at once set their number aside, counting one failure of the tool.

    They don't end the run as repeated failures would, and the number is said to be left unfactored once.
    """
    cpus = MAX_CONSECUTIVE_TOOL_FAILURES + 1
    all_running = threading.Barrier(cpus, timeout=TOOL_STOP_TIMEOUT)

    def script(_n: int, _curves: int, _part: int) -> EcmRun:
        _ = all_running.wait()
        tool_failures.failed(YafuError, "ECM", "YAFU failed")

    runs = chunked_ecm(monkeypatch, script)
    number = chunked_number(monkeypatch, CHUNKED, cpus)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        status = FactorEngine(make_config(max_threads=cpus), InterruptState()).run([number])
    finally:
        logger.remove(sink)

    assert status == EngineStatus.SUCCESS
    assert number.tool_failed
    assert runs.parts(CHUNKED) == list(range(cpus))
    assert tool_failures._streaks == {"ECM": 1}
    assert sum(1 for x in messages if "unfactored" in x) == 1


def test_chunks_of_ecm_fill_the_cpus_a_waiting_final_job_cannot_yet_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number's chunks of ECM run on CPUs another's final job is waiting for, if they end before it starts.

    On four CPUs, a number's final job needs them all, while a third number's rho, estimated to take 1000s, holds one.
    The level of ECM the chunked number comes to, of four chunks of 10s, runs meanwhile, which rho waits for, and once
    rho ends, the final job starts ahead of every other step, though the chunked number's final step is queued by then.
    """
    monkeypatch.setattr("factortool.jobs.time", fake_time(monotonic=lambda: 0.0), raising=True)
    level_done = threading.Event()
    lock = threading.Lock()
    events: list[tuple[str, int]] = []
    held: dict[int, int] = {}

    def script(n: int, curves: int, part: int) -> EcmRun:
        run = finding_nothing(n, curves, part)

        if len(runs.parts(CHUNKED)) == 4:
            level_done.set()

        return run

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        if method == "rho":
            assert level_done.wait(TOOL_STOP_TIMEOUT)

        with lock:
            events.append((method, n))

        return [n]

    runs = chunked_ecm(monkeypatch, script)
    factor_final = Number._factor_final

    def recording_final(self: Number, n: int, method: str, *, explored: bool = False) -> None:
        with lock:
            events.append(("final", n))
            held[n] = job_cpus()

        factor_final(self, n, method, explored=explored)

    monkeypatch.setattr(Number, "_factor_final", recording_final, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    def chunks_duration(_level: int, _digits: int, chunks: Sequence[int]) -> Duration:
        return Duration(10.0 * len(chunks), 10.0 * len(chunks))

    chunked_model = ecm_to(CHUNKED_LEVEL)
    monkeypatch.setattr(chunked_model, "stage_duration", Mock(return_value=Duration(5.0, 5.0)), raising=True)
    monkeypatch.setattr(chunked_model, "ecm_chunks_duration", chunks_duration, raising=True)
    chunked = chunked_number(monkeypatch, CHUNKED, 4, model=chunked_model)

    slow_model = ecm_to(ECM_MIN_LEVEL - 1)
    monkeypatch.setattr(slow_model, "stage_duration", Mock(return_value=Duration(1000.0, 1000.0)), raising=True)
    slow_n, waiting_n = 10**30 + 3, 10**35 + 7
    slow = Number(
        slow_n, make_config(), slow_model, None, progress=[CompositeProgress(n=slow_n, completed=frozenset({"tf"}))]
    )
    waiting = Number(
        waiting_n,
        make_config(),
        ecm_to(ECM_MIN_LEVEL - 1),
        None,
        progress=[CompositeProgress(n=waiting_n, completed=PRETESTED)],
    )

    def final_cpus(self: Number, _time_left: float | None) -> int:
        assert self._config.factoring_mode == "standard"
        return 4 if self is waiting else 1

    monkeypatch.setattr(Number, "final_cpus", final_cpus, raising=True)

    engine = FactorEngine(make_config(max_threads=4), InterruptState())

    assert engine.run([chunked, slow, waiting]) == EngineStatus.SUCCESS
    assert runs.parts(CHUNKED) == [0, 1, 2, 3]
    assert events[0] == ("rho", slow_n)
    assert events[1] == ("final", waiting_n)
    assert sorted(events[2:]) == sorted([("final", CHUNKED), ("pm1", slow_n), ("final", slow_n)])
    assert held[waiting_n] == 4


class ListSource:
    """A source of numbers giving its batches in turn, then no more, counting how often it is asked."""

    def __init__(
        self, batches: list[list[Number]], *, after: Callable[[], None] | None = None, early: bool = True
    ) -> None:
        """Give the batches in turn, calling after, if given, as each is asked for, and fetch early if told to."""
        self.batches: list[list[Number]] = batches
        self.fetches_early: bool = early
        self.early_asked: list[int] = []
        self.asked: int = 0
        self.refills: list[Refill] = []
        self._after: Callable[[], None] | None = after

        # Whether a refill gives its CPU back while it gets its numbers, as a fetch does (Refill.released).
        self.gives_back: bool = False

    def more(self, refill: Refill) -> list[Number] | None:
        """Give the next batch, if any.

        Returns:
            list[Number] | None: The batch, or None once none is left.
        """
        self.asked += 1
        self.refills.append(refill)

        with refill.released() if self.gives_back else contextlib.nullcontext():
            if self._after is not None:
                self._after()

        return self.batches.pop(0) if self.batches else None

    def early(self, held: int) -> bool:
        """Tell whether a refill may be made before the CPUs run short, as told to, recording what it was asked.

        Returns:
            bool: Whether it may.
        """
        self.early_asked.append(held)
        return self.fetches_early


@pytest.mark.parametrize("gives_back", [False, True], ids=["holding", "giving-back"])
@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_a_continuous_run_factors_what_its_source_gives_until_it_has_no_more(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], *, gives_back: bool
) -> None:
    """Test that a run with a source factors the numbers it gives as those in hand end, until it gives no more.

    It does so whether or not the source gives the refill's CPU back while it gets them.
    """
    config = make_config(factoring_mode=mode, max_threads=2)
    given, *refills = (make_number(n, config) for n in COMPOSITES)
    factored: list[int] = []

    def record(_label: str, number: Number) -> None:
        if _label in {"final", "yafu"}:
            factored.append(number.n)

    def factor_yafu_direct(self: Number) -> None:
        record("yafu", self)

    _ = stub_steps(monkeypatch, record)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    source = ListSource([[refills[0]], [refills[1]]])
    source.gives_back = gives_back

    assert FactorEngine(config, InterruptState()).run([given], source=source) == EngineStatus.SUCCESS
    assert sorted(factored) == sorted(COMPOSITES)
    assert source.asked == 3


def test_a_refill_gives_its_cpu_back_to_the_run_while_its_source_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a source giving the refill's CPU back has the run count it as holding none meanwhile."""
    config = make_config(factoring_mode="yafu", max_threads=2)
    given, refill = (make_number(n, config) for n in COMPOSITES[:2])

    def factor_yafu_direct(_self: Number) -> None:
        pass

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    feed = JobFeed(2, lambda _: None)
    seen: list[bool] = []

    def given_back() -> bool:
        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while time.monotonic() < deadline:
            if any(x.label == FETCHING_LABEL and not x.cpus for x in feed.jobs().jobs):
                return True

            time.sleep(0.01)

        return False

    source = ListSource([[refill]], after=lambda: seen.append(given_back()))
    source.gives_back = True

    assert FactorEngine(config, InterruptState(), jobs=feed).run([given], source=source) == EngineStatus.SUCCESS
    assert seen
    assert all(seen)


def test_a_refills_numbers_are_trial_factored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the numbers of a refill are trial factored before their other steps, as those given to run are."""
    config = make_config(max_threads=2)
    given, refill = (make_number(n, config) for n in COMPOSITES[:2])
    attempted = stub_steps(monkeypatch)
    source = ListSource([[refill]])

    assert FactorEngine(config, InterruptState()).run([given], source=source) == EngineStatus.SUCCESS

    steps = [label for label, n in attempted if n == refill.n]
    assert steps[0] == "tf"
    assert "final" in steps


def test_a_refill_leaves_out_the_numbers_held_but_takes_back_one_given_up_on() -> None:
    """Test that a number a refill brings again is left out while held, but taken back once its assignment expired.

    The old object stays expired, so that its work still queued is skipped, while the new one is factored.
    """
    engine = FactorEngine(make_config(), InterruptState())
    going, expired, new = (make_number(n) for n in COMPOSITES)
    engine._mark_expired(expired)
    engine._numbers = (going, expired)
    reassigned = make_number(expired.n)

    added = engine.admit([make_number(going.n), reassigned, new, make_number(new.n)])

    assert {id(x) for x in added} == {id(reassigned), id(new)}
    assert len(added) == 2
    assert [id(x) for x in engine._numbers] == [id(going), *(id(x) for x in added)]
    assert engine._is_expired(expired)
    assert not engine._is_expired(reassigned)


def test_a_number_held_in_place_of_one_given_up_on_isnt_counted_as_it() -> None:
    """Test that a number taken back in place of one given up on isn't counted as still holding the old one."""
    engine = FactorEngine(make_config(), InterruptState())
    going, expired = (make_number(n) for n in COMPOSITES[:2])
    engine._numbers = (going, expired)
    engine._mark_expired(expired)

    _ = engine.admit([make_number(expired.n)])

    assert engine.holding() == 2
    assert engine.still_held([going, expired]) == 1


def test_a_number_whose_assignment_expired_is_factored_once_it_comes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a continuous run factors a number given back under a new assignment after its first one expired."""
    config = make_config(factoring_mode="yafu", max_threads=2)
    expired = make_number(COMPOSITES[0], config)
    expired.expires_at = 0.0
    reassigned = make_number(COMPOSITES[0], config)
    factored: list[int] = []

    def factor_yafu_direct(self: Number) -> None:
        factored.append(id(self))

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    source = ListSource([[reassigned]])

    assert FactorEngine(config, InterruptState()).run([expired], source=source) == EngineStatus.SUCCESS
    assert factored == [id(reassigned)]
    assert source.refills[0].held == frozenset()


def test_a_source_is_told_the_numbers_held_and_when_fetching_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a refill tells its source the numbers still factored, and the time limit."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(), InterruptState())
    engine._limits = TimeLimits(soft=50.0, hard=80.0)
    done, going, expired = (make_number(n) for n in COMPOSITES)
    done.prime_factors = [2, 2, 2, 13]
    done.composite_factors = []
    engine._mark_expired(expired)
    engine._numbers = (done, going, expired)

    assert engine.refill() == Refill(frozenset({going}), engine._start_time + 50.0, engine._abandoned)


def test_a_refill_is_due_while_the_numbers_expected_to_end_during_one_are_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that, once a refill is measured, the next is due with the CPUs and the numbers ending during one left."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    done, going, new = (make_number(n) for n in COMPOSITES)
    engine._numbers = (done, going)

    def fetch() -> None:
        clock.now += 5.0

    source = ListSource([[new], [new]], after=fetch)
    refills = engine_module._Refills(engine, source, list)

    # Until a refill is measured, one is due only once fewer chains than CPUs are left.
    assert refills.reserve == 0
    assert refills.request(2, CpuHold()) is None

    # One of the two numbers ends in 10 seconds, and the refill takes 5.
    clock.now += 10.0
    done.prime_factors = [2, 2, 2, 13]
    done.composite_factors = []

    assert list(refills._refill(CpuHold())) == [new]
    assert source.refills[0].least == 0
    assert refills.reserve == math.ceil(REFILL_MARGIN * 0.1 * 5.0)

    # Before the CPUs run short, only if the source would fetch in full then.
    source.fetches_early = False
    assert refills.request(engine.cpus, CpuHold()) is None
    assert source.early_asked == [2]
    source.fetches_early = True

    # Taking a request leaves the next refill told the least to fetch.
    future = refills.request(engine.cpus + refills.reserve - 1, CpuHold())
    assert future is not None
    _ = future.result()
    assert source.refills[1].least == 1
    assert refills.request(engine.cpus + refills.reserve, CpuHold()) is None

    refills.close()


def test_a_short_interval_between_refills_doesnt_decide_the_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number ending just after a refill counts with the time before it, rather than make the rate huge."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    numbers = [make_number(n) for n in COMPOSITES]
    engine._numbers = tuple(numbers)

    def fetch() -> None:
        clock.now += 1.0

    fresh = [make_number(n) for n in (300, 302)]
    refills = engine_module._Refills(engine, ListSource([[fresh[0]], [fresh[1]]], after=fetch), list)

    # Nothing ends in 100 seconds, then one number does just after the refill.
    clock.now += 100.0
    _ = refills._refill(CpuHold())
    numbers[0].prime_factors = [2, 2, 2, 13]
    numbers[0].composite_factors = []
    clock.now += 0.01
    _ = refills._refill(CpuHold())

    # About one number in 101 seconds: none expected to end during a one-second refill, rather than two hundred.
    assert refills.reserve == 1

    refills.close()


def finish(number: Number) -> None:
    """Have a number end, fully factored, as its run would."""
    number.prime_factors = [number.n]
    number.composite_factors = []


def test_the_reserve_is_what_ended_while_the_last_refill_was_underway(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the reserve is the numbers that ended during the last refill, if more than the rate gives.

    The last numbers of a fetch, its smallest, end much faster than the rest, which the rate over the time between
    refills doesn't show. A later refill keeps at least half the last one's, as one may start early enough that fewer
    end while it is underway.
    """
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    numbers = [make_number(n) for n in range(200, 260, 2)]
    engine._numbers = tuple(numbers)
    ending: list[Number] = []

    def fetch() -> None:
        clock.now += 1.0

        for number in ending:
            finish(number)

    source = ListSource([[make_number(n)] for n in (300, 302, 304)], after=fetch)
    refills = engine_module._Refills(engine, source, list)

    # Nothing ends in 100 seconds, then three numbers do during a one-second refill.
    clock.now += 100.0
    ending[:] = numbers[:3]
    _ = refills._refill(CpuHold())

    assert refills.reserve == REFILL_MARGIN * 3

    # None ends during the next, which keeps half.
    ending[:] = []
    clock.now += 1.0
    _ = refills._refill(CpuHold())

    assert refills.reserve == REFILL_MARGIN * 3 // 2

    # One that fetches nothing, as the run holds enough, leaves it as it was, however fast it was.
    source.batches = [[]]
    clock.now += 1.0
    _ = refills._refill(CpuHold())

    assert refills.reserve == REFILL_MARGIN * 3 // 2
    assert refills._duration == pytest.approx(1.0)

    refills.close()


def test_the_reserve_grows_faster_once_the_numbers_held_ran_short_during_a_refill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a refill during which the numbers held ran short of the CPUs counts twice those that ended.

    More would have ended had there been more, so the reserve grows faster from a refill made too late.
    """
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=4), InterruptState())
    numbers = [make_number(n) for n in range(200, 210, 2)]
    engine._numbers = tuple(numbers)

    def fetch() -> None:
        clock.now += 1.0

        # Four of the five end, leaving one, fewer than the CPUs.
        for number in numbers[:4]:
            finish(number)

    refills = engine_module._Refills(engine, ListSource([[make_number(300)]], after=fetch), list)
    clock.now += 100.0
    _ = refills._refill(CpuHold())

    assert refills.reserve == 2 * REFILL_MARGIN * 4

    refills.close()


def test_the_numbers_ending_as_a_refills_items_are_made_count_in_the_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the numbers ending while a refill's items are made, as in trial factoring, count as ending in it."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    numbers = [make_number(n) for n in range(200, 260, 2)]
    engine._numbers = tuple(numbers)

    def items(added: Collection[Number]) -> list[Number]:
        for number in numbers[:3]:
            finish(number)

        return list(added)

    refills = engine_module._Refills(engine, ListSource([[make_number(300)]]), items)
    clock.now += 100.0
    _ = refills._refill(CpuHold())

    assert refills.reserve == REFILL_MARGIN * 3

    refills.close()


def test_a_refill_tells_its_source_of_the_time_its_hold_idled_and_leaves_out_the_time_regaining_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a refill gives its source the time its CPUs idled, and its duration leaves out the wait for a CPU."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    hold = CpuHold()
    hold.note_idle(3.0)
    idled: list[float] = []

    def fetch() -> None:
        clock.now += 10.0
        hold._regaining = 4.0
        idled.append(source.refills[0].idle())

    source = ListSource([[make_number(300)]], after=fetch)
    refills = engine_module._Refills(engine, source, list)
    _ = refills._refill(hold)

    assert idled == [3.0]
    assert refills._duration == pytest.approx(6.0)

    refills.close()


def test_a_refill_that_waited_for_work_is_not_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a refill whose source waited for work leaves the reserve as it was, however long it took."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    numbers = [make_number(n) for n in range(200, 260, 2)]
    engine._numbers = tuple(numbers)

    def fetch() -> None:
        waited = source.refills[-1].waited
        assert waited is not None
        waited.set()
        clock.now += 65.0

        for number in numbers[:5]:
            finish(number)

    source = ListSource([[make_number(300)]], after=fetch)
    refills = engine_module._Refills(engine, source, list)
    clock.now += 100.0
    _ = refills._refill(CpuHold())

    assert refills.reserve == 0
    assert refills._duration is None

    refills.close()


def test_a_failed_job_abandons_the_refill_underway(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a run whose job fails has its source abandon the refill underway, rather than wait for its numbers."""
    config = make_config(factoring_mode="yafu", max_threads=2)
    given = make_number(COMPOSITES[0], config)
    asked = threading.Event()
    abandoned: list[bool] = []

    class WaitingSource:
        @staticmethod
        def early(held: int) -> bool:
            del held
            return True

        @staticmethod
        def more(refill: Refill) -> list[Number]:
            asked.set()
            abandoned.append(refill.abandoned.wait(10))
            return []

    def factor_yafu_direct(_self: Number) -> None:
        _ = asked.wait(10)
        message = "tool failed"
        raise RuntimeError(message)

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)

    with pytest.raises(RuntimeError, match="tool failed"):
        _ = FactorEngine(config, InterruptState()).run([given], source=WaitingSource())

    assert abandoned == [True]


def test_a_refills_numbers_come_after_those_in_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a step of a number in hand goes before an earlier step of a refill's, and fillers after both."""
    _ = stub_steps(monkeypatch)
    engine = FactorEngine(make_config(), InterruptState())
    old, new = make_number(COMPOSITES[2]), make_number(COMPOSITES[0])
    engine._numbers = (old,)
    _ = engine.admit([new])

    assert engine._priority(PendingStep(old, 3)) < engine._priority(PendingStep(new, 0))
    filler = PendingStep(old, 3, cast("EcmChunk", Mock(part=1)))
    assert engine._priority(PendingStep(new, len(STAGES) - 1)) < engine._priority(filler)
    assert list(engine._numbers) == [old, new]


@pytest.mark.parametrize("order", ["largest", "smallest", "depth"])
def test_each_job_order_puts_a_refills_numbers_after_those_in_hand(order: JobOrder) -> None:
    """Test that a step of a number in hand goes before any of a refill's, smaller or not, whatever the job order."""
    engine = FactorEngine(make_config(job_order=order), InterruptState())
    old, new = make_number(COMPOSITES[0]), make_number(COMPOSITES[2])
    engine._numbers = (old,)
    _ = engine.admit([new])

    assert engine._priority(PendingStep(old, len(STAGES) - 1)) < engine._priority(PendingStep(new, 0))
    # A number in hand whose final method left composites goes through the steps again ahead of the refill's.
    assert engine._priority(PendingStep(old, 0)) < engine._priority(PendingStep(new, 0))
    assert engine._number_priority(old) < engine._number_priority(new)


@pytest.mark.parametrize(
    ("order", "first"),
    [
        # The earliest step first, and at the same step, the largest number first.
        ("largest", [("large", 0), ("large", 0)]),
        # The earliest step first, and at the same step, the smallest number first.
        ("smallest", [("small", 0), ("large", 0)]),
        # The smallest number's steps first, whichever step it is at.
        ("depth", [("small", 0), ("small", 1)]),
    ],
)
def test_each_job_order_starts_a_refills_steps_in_its_order(order: JobOrder, first: list[tuple[str, int]]) -> None:
    """Test which of two numbers' steps starts first in each job order: at the same step, and with one a step ahead."""
    engine = FactorEngine(make_config(job_order=order), InterruptState())
    numbers = {"small": make_number(COMPOSITES[2]), "large": make_number(COMPOSITES[0])}

    def priority(item: tuple[str, int]) -> tuple[int, ...]:
        return engine._priority(PendingStep(numbers[item[0]], item[1]))

    pairs = [[("small", 0), ("large", 0)], [("small", 1), ("large", 0)]]

    assert [min(pair, key=priority) for pair in pairs] == first


def test_the_depth_order_takes_a_numbers_ecm_chunks_with_it() -> None:
    """Test that in depth order, a number's chunks of ECM go between its neighbours' steps.

    They go before a later number's steps, and after an earlier number's.

    In the other orders, they go after every step, as fillers of the CPUs nothing else wants.
    """
    small, large = make_number(COMPOSITES[2]), make_number(COMPOSITES[0])
    small_filler = PendingStep(small, 3, cast("EcmChunk", Mock(part=1)))
    large_filler = PendingStep(large, 3, cast("EcmChunk", Mock(part=1)))

    for order, before in (("depth", True), ("largest", False), ("smallest", False)):
        engine = FactorEngine(make_config(job_order=order), InterruptState())

        assert (engine._priority(small_filler) < engine._priority(PendingStep(large, 0))) is before
        assert engine._priority(PendingStep(small, len(STAGES) - 1)) < engine._priority(large_filler)


def test_the_depth_order_goes_by_the_number_given_not_its_composites_left() -> None:
    """Test that depth keeps a number partly factored in its place, where smallest goes by its composites left."""
    # The larger number has only a small composite left.
    split, whole = make_number(COMPOSITES[0]), make_number(COMPOSITES[2])
    split.prime_factors = [2, 2]
    split.composite_factors = [26]

    for order, first in (("depth", whole), ("smallest", split), ("largest", whole)):
        engine = FactorEngine(make_config(job_order=order), InterruptState())

        assert min((split, whole), key=lambda number: engine._priority(PendingStep(number, 1))) is first
        assert min((split, whole), key=engine._number_priority) is first


def test_a_refill_forgets_the_numbers_no_longer_active() -> None:
    """Test that the numbers that have ended are forgotten as more come, so that a long run doesn't keep them all."""
    engine = FactorEngine(make_config(), InterruptState())
    done, going, new = (make_number(n) for n in COMPOSITES)
    engine._numbers = (done, going)
    done.prime_factors = [2, 2, 2, 13]
    done.composite_factors = []

    assert engine.admit([new]) == [new]
    assert list(engine._numbers) == [going, new]


def test_an_interrupt_stops_a_continuous_run_fetching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the first interrupt stops a continuous run asking for more, and the numbers in hand are finished."""
    config = make_config(max_threads=2)
    interrupts = InterruptState()
    given, refill, later = (make_number(n, config) for n in COMPOSITES)
    attempted = stub_steps(monkeypatch)

    def interrupt() -> None:
        interrupts._level = FINISH_BATCH

    source = ListSource([[refill], [later]], after=interrupt)

    assert FactorEngine(config, interrupts).run([given], source=source) == EngineStatus.SUCCESS
    assert source.asked == 1
    assert {n for label, n in attempted if label == "final"} == {given.n, refill.n}


def test_the_time_limit_stops_a_continuous_run_fetching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a continuous run asks for no more once its time limit has passed."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    config = make_config(max_threads=2)
    given, refill, later = (make_number(n, config) for n in COMPOSITES)
    _ = stub_steps(monkeypatch)

    def advance() -> None:
        clock.now += 100.0

    source = ListSource([[refill], [later]], after=advance)

    assert FactorEngine(config, InterruptState()).run([given], TimeLimits(soft=50.0), source) == (
        EngineStatus.TIME_LIMIT_EXCEEDED
    )
    assert source.asked == 1
    assert source.refills[0].until == pytest.approx(1050.0)


def test_an_expiry_is_forgotten_once_nothing_refers_to_its_number() -> None:
    """Test that a continuous run doesn't keep every number it gave up on, once no work on one is left."""
    engine = FactorEngine(make_config(), InterruptState())
    expired = make_number(COMPOSITES[0])
    engine._mark_expired(expired)
    engine._numbers = (expired,)

    assert engine._is_expired(expired)

    _ = engine.admit([])
    del expired
    _ = gc.collect()

    assert len(engine._expired) == 0
    assert not engine._numbers


# A 72-digit product of thirteen primes below a million, on which YAFU's SIQS loops forever, and its factors.
SMALL_PRIMES_C72 = 549112852528239084894130334774549871836905356879332197976477346884148863
SMALL_PRIMES_C72_FACTORS = [
    113437,
    168713,
    198589,
    208609,
    219293,
    219937,
    285613,
    331231,
    566437,
    587033,
    647641,
    770557,
    914713,
]

# Costs at which trial factoring costs far more than finishing a composite with SIQS, so that a choice would skip it.
DEAR_TF = {"tf": 5.0, "rho": 5.0, "pm1": 5.0, "siqs": 0.1}


def test_trial_factoring_finishes_a_composite_of_small_primes_without_a_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite of small primes is trial factored in full, no tool running, though costs would skip it."""

    def run_tool(*_args: object, **_kwargs: object) -> CompletedTool:
        msg = "No tool should run"
        raise AssertionError(msg)

    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config()
    model = FactoringModel(config, flat_costs(DEAR_TF))
    number = Number(SMALL_PRIMES_C72, config, model, None)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.factored
    assert sorted(number.prime_factors) == SMALL_PRIMES_C72_FACTORS
    assert number.methods == ["TF"]


@pytest.mark.parametrize("path", ["given", "resumed", "refill"])
def test_trial_factoring_precedes_every_tool_whatever_the_costs(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Test that a number given to run, resumed with later steps run, or brought by a refill is trial factored first.

    The costs would skip trial factoring and finish each number at once with SIQS.
    """
    config = make_config(max_threads=2)
    model = FactoringModel(config, flat_costs(DEAR_TF))
    composite = math.prod(C41_FACTORS)
    progress = (
        [CompositeProgress(n=composite, completed=frozenset({"rho", "pm1"}), ecm_work=schedule_work(20))]
        if path == "resumed"
        else []
    )
    number = Number(composite, config, model, None, progress=progress)
    other = Number(math.prod(C41_FACTORS[:1]) * 400000000000000000067, config, model, None)
    order: list[tuple[str, int]] = []

    def factor_tf(n: int, _runs: object = None) -> list[int]:
        order.append(("tf", n))
        return [n]

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        order.append((method, n))
        return [n // C41_FACTORS[0], C41_FACTORS[0]] if n % C41_FACTORS[0] == 0 else [n]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    engine = FactorEngine(config, InterruptState())

    if path == "refill":
        assert engine.run([other], source=ListSource([[number]])) == EngineStatus.SUCCESS
    else:
        assert engine.run([number]) == EngineStatus.SUCCESS

    steps = [method for method, n in order if n == composite]
    assert steps == ["tf", "siqs"]
    assert number.factored


class RunawayTools:
    """Stand-ins for the tools Number runs, each recording the CPU limit it ran under, some running away.

    The methods given run away, as a stalled tool would.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, runaways: Sequence[str], on: int | None = None) -> None:
        """Make every tool a stand-in, factor() and SIQS splitting a composite of C41_FACTORS unless they run away.

        Args:
            monkeypatch: The monkeypatch fixture.
            runaways: The methods that run away: "tf", "rho", "pm1", "ecm", "siqs", "nfs_cado" or "yafu" for factor().
            on: The only composite they run away on, if not every one.
        """
        self.runaways: frozenset[str] = frozenset(runaways)
        self.on: int | None = on
        self.runs: list[tuple[str, int, float | None]] = []

        # The CPUs each method's runs had, and whether each run of factor() was a rescue.
        self.cpus: dict[str, list[int]] = {}
        self.rescues: list[bool] = []
        monkeypatch.setattr("factortool.number.factor_tf", self.factor_tf, raising=True)
        monkeypatch.setattr("factortool.number.factor_yafu", self.factor_yafu, raising=True)
        monkeypatch.setattr("factortool.number.factor_ecm", self.factor_ecm, raising=True)
        monkeypatch.setattr("factortool.number.factor_yafu_direct", self.factor_yafu_direct, raising=True)
        monkeypatch.setattr("factortool.number.factor_nfs_cado", self.factor_nfs_cado, raising=True)

    def _run(self, method: str, n: int) -> list[int]:
        limit = tools._cpu_limit.get()
        self.runs.append((method, n, limit))
        self.cpus.setdefault(method, []).append(job_cpus())

        if method in self.runaways and self.on in {None, n}:
            runaway = ToolRunaway("yafu", f"{method} on {n}", (limit or 0.0) + 1.0, limit or 0.0)
            raise runaway

        if method in {"siqs", "yafu", "nfs_cado"} and n % C41_FACTORS[0] == 0:
            return [C41_FACTORS[0], n // C41_FACTORS[0]]

        return [n]

    def factor_tf(self, n: int, _runs: object = None) -> list[int]:
        """Stand in for trial factoring, which runs no tool, so has no limit.

        Returns:
            list[int]: The factors found.
        """
        return self._run("tf", n)

    def factor_yafu(self, n: int, method: str, *_args: object) -> list[int]:
        """Stand in for a pretest or a final method run by YAFU.

        Returns:
            list[int]: The factors found.
        """
        return self._run(method, n)

    def factor_ecm(self, n: int, level: int, *_args: object, curves: int, part: int | None = None) -> EcmRun:
        """Stand in for a level of ECM, or a chunk of one.

        Returns:
            EcmRun: The factors found and the curves run.
        """
        del part
        return EcmRun(self._run("ecm", n), EcmWork(b1=ECM_CURVES[level][1], curves=curves))

    def factor_yafu_direct(self, n: int, *_args: object, work: float | None = None, rescue: bool = False) -> list[int]:
        """Stand in for YAFU's factor().

        Returns:
            list[int]: The factors found.
        """
        del work
        self.rescues.append(rescue)
        return self._run("yafu", n)

    def factor_nfs_cado(self, n: int, *_args: object) -> list[int]:
        """Stand in for CADO-NFS.

        Returns:
            list[int]: The factors found.
        """
        return self._run("nfs_cado", n)

    def methods(self, n: int) -> list[str]:
        """Give the methods run on a composite, in order.

        Returns:
            list[str]: The methods.
        """
        return [method for method, x, _ in self.runs if x == n]


# A composite of C41_FACTORS, and a number that is one of them times a prime the stand-ins never find.
RUNAWAY_COMPOSITE = math.prod(C41_FACTORS)
RUNAWAY_OTHER = C41_FACTORS[0] * 400000000000000000031


@pytest.mark.parametrize("method", ["siqs", "rho", "ecm"])
def test_a_tool_running_away_is_followed_by_factor(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """Test that a composite a pretest, a level of ECM or a final method ran away on is finished by YAFU's factor().

    Nothing else runs on it in between, and every tool runs under a CPU limit, though trial factoring has none. The
    run of factor() is recorded as a rescue.
    """
    config = make_config(max_threads=2)
    costs = DEAR_TF if method == "siqs" else {"tf": 0.001, "rho": 0.001, "siqs": 1e6}
    model = FactoringModel(config, flat_costs(costs)) if method != "ecm" else ecm_to(ECM_MIN_LEVEL)
    stand_ins = RunawayTools(monkeypatch, [method])
    number = Number(RUNAWAY_COMPOSITE, config, model, None)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.factored
    assert sorted(number.prime_factors) == C41_FACTORS

    methods = stand_ins.methods(RUNAWAY_COMPOSITE)
    assert methods[methods.index(method) :] == [method, "yafu"]
    assert all((limit is None) == (x == "tf") for x, _, limit in stand_ins.runs)
    assert stand_ins.rescues == [True]
    assert tool_failures.streaks() == {}


@pytest.mark.parametrize("mode", ["standard", "yafu"])
def test_factor_running_away_fails_its_number_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a number fails if factor() runs away, after SIQS did in standard mode, and its assignment is dropped.

    The other number of the batch is still factored. Only standard mode's run of factor() is a rescue.
    """
    config = make_config(max_threads=2, factoring_mode=mode)
    model = FactoringModel(config, flat_costs(DEAR_TF))
    stand_ins = RunawayTools(monkeypatch, ["siqs", "yafu"], on=RUNAWAY_COMPOSITE)
    drop = Mock()
    number = Number(RUNAWAY_COMPOSITE, config, model, Mock(drop=drop))
    other = Number(RUNAWAY_OTHER, config, model, None)

    assert FactorEngine(config, InterruptState()).run([number, other]) == EngineStatus.SUCCESS
    assert number.outcome is Outcome.FAILED
    assert number.composite_factors == [RUNAWAY_COMPOSITE]
    assert stand_ins.methods(RUNAWAY_COMPOSITE) == (["tf", "siqs", "yafu"] if mode == "standard" else ["yafu"])
    assert set(stand_ins.rescues) == {mode == "standard"}
    drop.assert_called_once_with(number)
    assert other.factored
    assert tool_failures.streaks() == {}


def test_factor_failing_on_a_rescue_fails_its_number_and_drops_its_assignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number fails if factor() fails on a composite SIQS ran away on, and its assignment is dropped.

    Resumed, the composite would only go straight back to factor(). The failure counts toward YAFU's streak of
    failures once, as a final method's failure does.
    """
    config = make_config(max_threads=2)
    model = FactoringModel(config, flat_costs(DEAR_TF))
    stand_ins = RunawayTools(monkeypatch, ["siqs"])

    def factor_yafu_direct(n: int, *_args: object, work: float | None = None, rescue: bool = False) -> list[int]:
        del work
        stand_ins.rescues.append(rescue)
        stand_ins.runs.append(("yafu", n, tools._cpu_limit.get()))
        tool_failures.failed(YafuError, "YAFU", "YAFU failed")

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)
    drop = Mock()
    number = Number(RUNAWAY_COMPOSITE, config, model, Mock(drop=drop))

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.outcome is Outcome.FAILED
    assert stand_ins.methods(RUNAWAY_COMPOSITE) == ["tf", "siqs", "yafu"]
    assert stand_ins.rescues == [True]
    drop.assert_called_once_with(number)
    assert tool_failures.streaks() == {"YAFU": 1}


def test_factor_after_a_final_method_ran_away_runs_on_every_cpu_of_its_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that factor() run after SIQS ran away has the CPUs SIQS's job held, and a CPU limit for them.

    SIQS's cost needs several CPUs to finish within the job limit.
    """
    config = make_config(max_threads=8)
    model = FactoringModel(config, flat_costs({**DEAR_TF, "siqs": 1000.0}), job_limit=300.0)
    stand_ins = RunawayTools(monkeypatch, ["siqs"])
    number = Number(RUNAWAY_COMPOSITE, config, model, None)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.factored
    (cpus,) = stand_ins.cpus["siqs"]
    assert cpus > 1
    assert stand_ins.cpus["yafu"] == [cpus]
    assert stand_ins.runs[-1][2] == pytest.approx(model.final_cpu_limit("yafu", len(str(RUNAWAY_COMPOSITE)), cpus))


# A 61-digit composite, at which CADO-NFS may fall back from SIQS.
NFS_SIZED = C41_FACTORS[0] * 1000000000000000000000000000000000000003


def test_a_final_method_that_ran_away_is_followed_by_factor_rather_than_its_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that SIQS running away where CADO-NFS would be its fallback, had it failed, runs factor() instead."""
    config = make_config(max_threads=2, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    model = FactoringModel(config, flat_costs({**DEAR_TF, "siqs": 10.0, "nfs_cado": 15.0}))
    digits = len(str(NFS_SIZED))
    assert model.final_order(digits)[0] == "siqs"
    assert model.fallbacks(digits, "siqs") == ["nfs_cado"]
    stand_ins = RunawayTools(monkeypatch, ["siqs"])
    number = Number(NFS_SIZED, config, model, None)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.factored
    assert stand_ins.methods(NFS_SIZED)[-2:] == ["siqs", "yafu"]
    assert "nfs_cado" not in stand_ins.cpus


def test_a_composite_a_tool_ran_away_on_is_resumed_by_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a runaway is checkpointed with the composite's progress, so that a later run goes straight to factor().

    Resumed, nothing else runs on the composite, not even trial factoring, which factor() does itself.
    """
    config = make_config(max_threads=2)
    model = FactoringModel(config, flat_costs(DEAR_TF))
    _ = RunawayTools(monkeypatch, ["siqs", "yafu"])
    saved: list[tuple[CompositeProgress, ...]] = []

    def checkpoint(number: Number) -> None:
        saved.append(number.progress)

    backend = Mock(checkpoint=checkpoint)
    number = Number(RUNAWAY_COMPOSITE, config, model, backend)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.outcome is Outcome.FAILED
    assert saved[-1] == (CompositeProgress(n=RUNAWAY_COMPOSITE, completed=frozenset({"tf"}), rescue=True),)

    resumed = RunawayTools(monkeypatch, [])
    number = Number(RUNAWAY_COMPOSITE, config, model, None, progress=saved[-1])

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.factored
    assert resumed.methods(RUNAWAY_COMPOSITE) == ["yafu"]
    assert resumed.rescues == [True]


def test_an_explored_level_of_ecm_that_ran_away_is_not_a_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level of ECM explored whose tool ran away is told to the model as not having run."""
    model = FactoringModel(make_config())
    finished = Mock()
    model.explore_with(Mock(finished=finished))
    _ = RunawayTools(monkeypatch, ["ecm"])
    progress = CompositeProgress(n=RUNAWAY_COMPOSITE, completed=PRETESTED)
    number = Number(RUNAWAY_COMPOSITE, make_config(), model, None, progress=[progress])
    decision = Decision(stage=FIRST_ECM_STAGE, explore=True)

    number._run_explored_stage(RUNAWAY_COMPOSITE, decision)

    finished.assert_called_once_with(decision, len(str(RUNAWAY_COMPOSITE)), succeeded=False)
    assert number.progress[0].rescue


# The primes of CHUNKED.
CHUNKED_PRIMES = [17, 5070721, 5882353, 19721061166646717498359681]


@pytest.mark.parametrize("smooth", [False, True], ids=["runaway", "smooth"])
def test_a_chunk_running_away_stops_its_level_and_has_its_composite_finished_by_factor(
    monkeypatch: pytest.MonkeyPatch, *, smooth: bool
) -> None:
    """Test that a chunk of ECM running away, or finding its composite smooth, stops the level's other chunks.

    Of two chunks running at once, the one still running when the other runs away is stopped, as its tool would be,
    rather than left to run its own limit out. The warning that the composite is finished by factor() is given once,
    and the composite runs factor(), on its own job, under a CPU limit, as a rescue.
    """
    assert math.prod(CHUNKED_PRIMES) == CHUNKED
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    stopped: list[bool] = []

    def factor_ecm(n: int, _level: int, *_args: object, curves: int, part: int) -> EcmRun:
        del curves
        group = tools._tool_group.get()
        assert group is not None
        _ = both_started.wait()

        if part == 0:
            raise EcmSmooth(n) if smooth else ToolRunaway("yafu", f"ECM on {n}", 2.0, 1.0)

        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while not group.stopped and time.monotonic() < deadline:
            time.sleep(0.01)

        stopped.append(group.stopped)
        stop = ToolStopped(f"ECM on {n}")
        raise stop

    stand_ins = RunawayTools(monkeypatch, [])
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    def factor_yafu_direct(n: int, *_args: object, work: float | None = None, rescue: bool = False) -> list[int]:
        del work
        stand_ins.rescues.append(rescue)
        stand_ins.runs.append(("yafu", n, tools._cpu_limit.get()))
        return CHUNKED_PRIMES

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    number = chunked_number(monkeypatch, CHUNKED, 2)

    try:
        assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    finally:
        logger.remove(sink)

    assert stopped == [True]
    assert number.factored
    assert sorted(number.prime_factors) == CHUNKED_PRIMES
    assert [(method, n) for method, n, _ in stand_ins.runs] == [("yafu", CHUNKED)]
    assert stand_ins.runs[0][2] is not None
    assert stand_ins.rescues == [True]
    assert sum("Finishing it with YAFU's factor() instead" in x for x in messages) == 1
    assert tool_failures.streaks() == {}


def test_a_chunk_running_away_after_another_split_its_composite_only_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk running away on a composite another chunk of its level split leaves the factors to their steps.

    The factors are other composites, so neither is finished by factor() for it, nor is it said that one is.
    """
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def script(n: int, curves: int, part: int) -> EcmRun:
        if n != CHUNKED:
            return finding_nothing(n, curves, part)

        _ = both_started.wait()

        if part == 0:
            return EcmRun([17, n // 17], chunk_work(curves), (17,))

        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while CHUNKED in number.composite_factors and time.monotonic() < deadline:
            time.sleep(0.01)

        runaway = ToolRunaway("yafu", f"ECM on {n}", 2.0, 1.0)
        raise runaway

    runs = chunked_ecm(monkeypatch, script)
    monkeypatch.setattr("factortool.number.is_prime", frozenset({17, PRIME}).__contains__, raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    number = chunked_number(monkeypatch, CHUNKED, 2)

    try:
        assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    finally:
        logger.remove(sink)

    assert runs.parts(CHUNKED) == [0, 1]
    assert number.factored
    assert not any("Finishing it with YAFU's factor()" in x for x in messages)
    assert any("which another chunk had already split" in x for x in messages)
    assert all(not x.rescue for x in number.progress)


@pytest.mark.parametrize("smooth", [False, True], ids=["runaway", "smooth"])
def test_a_composite_split_while_a_chunk_stops_its_level_is_warned_about_once(
    monkeypatch: pytest.MonkeyPatch, *, smooth: bool
) -> None:
    """Test that a composite another chunk splits while the first to run away stops the level's runs is warned about.

    The split lands after the chunk that ran away, or found the composite smooth, saw the composite remain, but before
    it was to be finished by factor(), so it isn't, and that is warned about once, rather than nothing being said.
    """
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    runaway_seen = threading.Event()
    stop_tools = tools.stop_tools

    def stop_once_split(group: tools.ToolGroup) -> None:
        runaway_seen.set()
        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while CHUNKED in number.composite_factors and time.monotonic() < deadline:
            time.sleep(0.01)

        stop_tools(group)

    def script(n: int, curves: int, part: int) -> EcmRun:
        if n != CHUNKED:
            return finding_nothing(n, curves, part)

        _ = both_started.wait()

        if part == 0:
            raise EcmSmooth(n) if smooth else ToolRunaway("yafu", f"ECM on {n}", 2.0, 1.0)

        _ = runaway_seen.wait(TOOL_STOP_TIMEOUT)
        return EcmRun([17, n // 17], chunk_work(curves), (17,))

    _ = chunked_ecm(monkeypatch, script)
    monkeypatch.setattr("factortool.number.stop_tools", stop_once_split, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", frozenset({17, PRIME}).__contains__, raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    number = chunked_number(monkeypatch, CHUNKED, 2)

    try:
        assert FactorEngine(make_config(max_threads=2), InterruptState()).run([number]) == EngineStatus.SUCCESS
    finally:
        logger.remove(sink)

    assert number.factored
    assert sum("which another chunk had already split" in x for x in messages) == 1
    assert not any("Finishing it with YAFU's factor()" in x for x in messages)
    assert all(not x.rescue for x in number.progress)


def test_a_composite_ecm_finds_smooth_is_finished_by_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite AVX-ECM finds smooth goes straight to YAFU's factor(), as a rescue, saying so.

    The curves that found it smooth aren't added to its progress, which is checkpointed with the mark, and the run
    isn't counted as a failure of its tool.
    """
    stand_ins = RunawayTools(monkeypatch, [])

    def factor_ecm(n: int, _level: int, *_args: object, curves: int, part: int | None = None) -> EcmRun:
        del curves, part
        stand_ins.runs.append(("ecm", n, tools._cpu_limit.get()))
        raise EcmSmooth(n)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    saved: list[tuple[CompositeProgress, ...]] = []

    def checkpoint(number: Number) -> None:
        saved.append(number.progress)

    progress = CompositeProgress(n=RUNAWAY_COMPOSITE, completed=PRETESTED)
    backend = Mock(checkpoint=checkpoint)
    number = Number(RUNAWAY_COMPOSITE, make_config(), ecm_to(ECM_MIN_LEVEL), backend, progress=[progress])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        assert FactorEngine(make_config(), InterruptState()).run([number]) == EngineStatus.SUCCESS
    finally:
        logger.remove(sink)

    assert number.factored
    assert stand_ins.methods(RUNAWAY_COMPOSITE) == ["ecm", "yafu"]
    assert stand_ins.rescues == [True]
    assert saved[0] == (progress.model_copy(update={"rescue": True}),)
    assert any("zero result" in x and "Finishing it with YAFU's factor() instead" in x for x in messages)
    assert tool_failures.streaks() == {}
