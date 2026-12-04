# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the factorization engine."""

from __future__ import annotations

import signal
import subprocess
import threading
import time

from typing import TYPE_CHECKING, Literal
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from factortool.database import StateDatabase

import pytest

from loguru import logger

from factortool.constants import ECM_MIN_LEVEL, MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.engine import EngineStatus, FactorEngine, TimeLimits
from factortool.interrupt import ABORT, FINISH_BATCH, POLL_INTERVAL, STOP_SOON, Interrupted, InterruptState
from factortool.jobs import job_cpus
from factortool.number import EcmRun, Number
from factortool.progress import CompositeProgress, schedule_work
from factortool.runs import RunLog, SessionInfo, start_session
from factortool.stats import ECMCutoffs, FactoringStats
from factortool.tools import YafuError, run_tool, tool_failures

from .helpers import (
    NO_STATS_PATH,
    TOOL_STOP_TIMEOUT,
    ecm_run,
    heartbeat_stopped,
    installed_interrupts,
    make_config,
    make_number,
    make_tool_with_helper,
    wait_for_heartbeat,
)

# Composite, so Number does not treat them as already factored. They are listed largest first, the order each step
# starts them in.
COMPOSITES = [104, 102, 100]

# Prime factors of a 41-digit composite, which is too small for CADO-NFS.
C41_FACTORS = [100000000000000000039, 300000000000000000053]


def factor_tf_finding_nothing(n: int, *_args: object) -> list[int]:
    """Stand in for trial factoring that finds no factor.

    Returns:
        list[int]: The number itself, as its only factor.
    """
    return [n]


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
    config = make_config().model_copy(update={"factoring_mode": mode})
    interrupts = InterruptState()
    engine = FactorEngine(config, interrupts)
    numbers = [make_number(n) for n in COMPOSITES[:count]]
    completed = 0

    def factor(self: Number) -> None:
        nonlocal completed
        completed += 1
        self.methods.append(mode)

        # The interrupt lands while this factorization is running; YAFU is in its own process group, so the run
        # always completes rather than being killed.
        if completed == interrupt_after:
            interrupts._level = level

    def factor_ecm(self: Number, level: int) -> None:
        factor(self)
        self._progress = {n: CompositeProgress(n=n, ecm_work=schedule_work(level)) for n in self.composite_factors}

    for method in ("factor_yafu_direct", "factor_tf", "factor_rho", "factor_pm1", "factor_final"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", factor, raising=True)

    monkeypatch.setattr("factortool.number.Number.factor_ecm", factor_ecm, raising=True)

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


def siqs_stats(get_ecm_cutoffs: Mock) -> Mock:
    """Stand in for statistics that choose SIQS as the final method, with the given ECM cutoffs.

    Returns:
        Mock: The statistics.
    """
    return Mock(
        spec_set=FactoringStats,
        get_ecm_cutoffs=get_ecm_cutoffs,
        get_final_method=Mock(return_value="siqs"),
        choose_final_method=Mock(return_value=("siqs", False)),
        claim_sample=Mock(return_value=False),
    )


def test_finished_ecm_number_does_not_resume_when_statistics_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that changing cutoffs between rounds stops ECM without later skipping ahead to resume it."""
    config = make_config()
    get_ecm_cutoffs = Mock(return_value=ECMCutoffs(2, 4))
    stats = siqs_stats(get_ecm_cutoffs)
    finished = Number(100, config, stats, None)
    continuing = Number(102, config, siqs_stats(Mock(return_value=ECMCutoffs(2, 4))), None)
    first_level = 2
    ecm_calls: list[tuple[int, int]] = []
    final_calls: list[int] = []

    def factor_ecm(n: int, level: int, *_args: object) -> EcmRun:
        ecm_calls.append((n, level))
        if n == continuing.n:
            # Lower the other number's cutoff after round 2, which it runs next, then raise it after round 3.
            # This number keeps the engine running so round 4 can expose an erroneous resume.
            get_ecm_cutoffs.return_value = ECMCutoffs(2, first_level if level == first_level else 4)
        return ecm_run([n], level)

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        assert method == "siqs"
        final_calls.append(n)
        return [2, 2, 5, 5] if n == finished.n else [2, 3, 17]

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(Number, method, Mock(), raising=True)
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    assert FactorEngine(config, InterruptState()).run([finished, continuing]) == EngineStatus.SUCCESS
    assert ecm_calls == [(102, 2), (100, 2), (102, 3), (102, 4)]
    assert final_calls == [102, 100]
    assert finished.factored
    assert continuing.factored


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
    engine = FactorEngine(make_config().model_copy(update={"factoring_mode": "yafu"}), interrupts)
    factor = Mock()
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)
    interrupts._level = STOP_SOON

    assert engine.run([make_number(n) for n in COMPOSITES]) == EngineStatus.INTERRUPTED
    factor.assert_not_called()


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_abandoned_factorization_leaves_the_number_unfactored(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that a factorization abandoned by an abort keeps its composite, so shutdown carries it over."""
    engine = FactorEngine(make_config().model_copy(update={"factoring_mode": mode}), InterruptState())
    number = make_number(COMPOSITES[0])

    def abandon(*_args: object) -> list[int]:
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
    number = make_number(COMPOSITES[0])
    heartbeat = tmp_path / "heartbeat"
    finished = threading.Event()

    def factor(n: int, *_args: object) -> list[int]:
        try:
            _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)
        finally:
            finished.set()

        return [n]

    monkeypatch.setattr("factortool.number.factor_tf", factor_tf_finding_nothing, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor, raising=True)

    with installed_interrupts() as interrupts:
        engine = FactorEngine(make_config().model_copy(update={"factoring_mode": mode}), interrupts)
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
    number = make_number(COMPOSITES[0])
    heartbeat = tmp_path / "heartbeat"

    def factor(n: int, *_args: object) -> list[int]:
        # The signal lands after the engine has decided to factor this number, but before the tool is running.
        signal.raise_signal(signal.SIGTERM)
        time.sleep(2 * POLL_INTERVAL)
        _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)

        return [n]

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor, raising=True)

    with installed_interrupts() as interrupts:
        engine = FactorEngine(make_config().model_copy(update={"factoring_mode": "yafu"}), interrupts)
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

        return subprocess.CompletedProcess(cmd, 0, "***factors found***\nP1 = 3\nP1 = 7\n", "")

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
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    number = Number(15, config, stats, None)
    run_tool = Mock(return_value=subprocess.CompletedProcess([], 0, "***factors found***\nC2 = 15\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert number.tool_failed
    assert stats.get_yafu_stats(2, 1) == (0, None)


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
    attempted: list[tuple[str, int]] = []

    def factor_rho(self: Number) -> None:
        self.tool_failed = self.n == failing.n

    def record(step: str) -> Callable[..., None]:
        def run_step(self: Number, *_args: object) -> None:
            attempted.append((step, self.n))

        return run_step

    monkeypatch.setattr("factortool.number.Number.factor_tf", Mock(), raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_rho", factor_rho, raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_pm1", record("pm1"), raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_final", record("final"), raising=True)
    monkeypatch.setattr("factortool.number.Number._ecm_cutoffs", Mock(return_value=ECMCutoffs(0, 0)), raising=True)

    assert engine.run([failing, other]) == EngineStatus.SUCCESS
    assert attempted == [("pm1", other.n), ("final", other.n)]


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
    attempted: list[tuple[str, int]] = []

    def record(method: Literal["ecm", "final"]) -> Callable[..., None]:
        def run_method(self: Number, level: int | None = None) -> None:
            attempted.append((method, self.n))

            if level is not None:
                self._progress = {
                    n: CompositeProgress(n=n, ecm_work=schedule_work(level)) for n in self.composite_factors
                }

            if method == step and self is first:
                act(engine, second)

        return run_method

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", Mock(), raising=True)

    monkeypatch.setattr("factortool.number.Number.factor_ecm", record("ecm"), raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_final", record("final"), raising=True)
    monkeypatch.setattr(
        "factortool.number.Number._ecm_cutoffs", Mock(return_value=ECMCutoffs(None, ECM_MIN_LEVEL)), raising=True
    )

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        status = engine.run([first, second])
    finally:
        logger.remove(sink)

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
    engine = FactorEngine(make_config().model_copy(update={"factoring_mode": mode}), InterruptState())
    numbers = [make_number(n) for n in COMPOSITES]

    def factor(self: Number) -> None:
        clock.now += seconds_per_factorization
        self.prime_factors = [self.n]
        self.composite_factors = []

    for method in ("factor_yafu_direct", "factor_tf"):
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


@pytest.mark.parametrize("step", ["factor_rho", "factor_pm1"])
def test_exceeding_the_time_limit_stops_queued_concurrent_work(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    """Test that no more queued numbers are started once the time limit has passed."""
    clock = FakeClock()
    monkeypatch.setattr("factortool.engine.time", clock, raising=True)
    engine = FactorEngine(make_config(), InterruptState())
    attempted: list[int] = []

    def factor(self: Number) -> None:
        attempted.append(self.n)
        clock.now += 1000.0

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", Mock(), raising=True)

    monkeypatch.setattr(f"factortool.number.Number.{step}", factor, raising=True)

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
    engine = FactorEngine(make_config().model_copy(update={"factoring_mode": "yafu"}), InterruptState())

    def factor(self: Number) -> None:
        clock.now += 1000.0
        self.prime_factors = [self.n]
        self.composite_factors = []

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)

    assert engine.run([make_number(COMPOSITES[0])], TimeLimits(soft=1200.0)) == EngineStatus.SUCCESS
    assert engine.run([make_number(COMPOSITES[1])], TimeLimits(soft=1200.0)) == EngineStatus.SUCCESS


@pytest.mark.parametrize("mode", ["yafu", "standard"])
def test_numbers_whose_assignment_has_expired_are_skipped(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"]
) -> None:
    """Test that no work is started on a number whose assignment has expired, while other numbers are unaffected."""
    config = make_config().model_copy(update={"factoring_mode": mode})
    engine = FactorEngine(config, InterruptState())
    lapsed, assigned, unassigned = (make_number(n) for n in COMPOSITES)
    lapsed.expires_at = time.time()
    assigned.expires_at = time.time() + 3600.0
    attempted: set[int] = set()

    def factor(self: Number, *_: object) -> None:
        attempted.add(self.n)
        self.prime_factors = [self.n]
        self.composite_factors = []

    for method in ("factor_yafu_direct", "factor_tf"):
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

    def factor(n: int, *_args: object) -> list[int]:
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
    numbers = [make_number(n) for n in COMPOSITES[:2]]
    engine = slow_tool_engine(monkeypatch, tmp_path, mode, frozenset())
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
    expiring, other = (make_number(n) for n in COMPOSITES[:2])
    expiring.expires_at = time.time() + 1.0
    other.expires_at = time.time() + 3600.0
    engine = slow_tool_engine(monkeypatch, tmp_path, mode, frozenset({other.n}))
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
    engine = FactorEngine(make_config(factoring_mode="yafu"), InterruptState())
    lapsed, reassigned = make_number(COMPOSITES[0]), make_number(COMPOSITES[0])
    lapsed.expires_at = time.time()
    reassigned.expires_at = time.time() + 3600.0
    factor = Mock()
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor, raising=True)

    assert engine.run([lapsed]) == EngineStatus.SUCCESS
    factor.assert_not_called()

    assert engine.run([reassigned]) == EngineStatus.SUCCESS
    factor.assert_called_once_with(reassigned)


def test_composites_too_small_for_nfs_are_finished_with_siqs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a composite below the CADO-NFS minimum is finished with SIQS when only SIQS has statistics."""
    n = C41_FACTORS[0] * C41_FACTORS[1]
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final("siqs", len(str(n)), 1, 0.001)
    config = make_config(work_path=tmp_path)
    number = Number(n, config, stats, None)
    methods: list[str] = []

    def yafu(cmd: list[str], *_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        method = cmd[1].split("(", maxsplit=1)[0]
        methods.append(method)
        output = "".join(f"P21 = {p}\n" for p in C41_FACTORS) if method == "siqs" else f"C41 = {n}\n"
        return subprocess.CompletedProcess(cmd, 0, output, "")

    monkeypatch.setattr("factortool.tools.run_tool", yafu, raising=True)

    assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
    assert methods[-1] == "siqs"
    assert number.factored
    assert sorted(number.prime_factors) == C41_FACTORS


def test_ecm_skips_levels_a_number_has_already_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the engine keeps going through levels a pending number's composites have already reached."""
    config = make_config()

    def get_ecm_cutoffs(digits: int, *_args: object) -> ECMCutoffs:
        return ECMCutoffs(None, {3: 2, 4: 4}[digits])

    stats = Mock(
        spec_set=FactoringStats,
        get_ecm_cutoffs=Mock(side_effect=get_ecm_cutoffs),
        get_final_method=Mock(return_value="siqs"),
    )
    early = Number(100, config, stats, None)
    ahead = Number(1001, config, stats, None)
    ahead._progress = {1001: CompositeProgress(n=1001, ecm_work=schedule_work(3))}
    ecm_calls: list[tuple[int, int]] = []

    def factor_ecm(n: int, level: int, *_args: object) -> EcmRun:
        ecm_calls.append((n, level))
        return ecm_run([n], level)

    for method in ("factor_tf", "factor_rho", "factor_pm1", "factor_final"):
        monkeypatch.setattr(Number, method, Mock(), raising=True)
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    assert FactorEngine(config, InterruptState()).run([early, ahead]) == EngineStatus.SUCCESS
    assert ecm_calls == [(100, 2), (1001, 4)]


@pytest.mark.parametrize(("mode", "steps"), [("yafu", ["yafu"]), ("standard", ["ecm", "final"])])
def test_numbers_are_factored_at_once_sharing_the_cpus(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["standard", "yafu"], steps: list[str]
) -> None:
    """Test that ECM, the final methods and yafu mode run every number at once, all but ECM sharing the spare CPUs."""
    engine = FactorEngine(make_config(factoring_mode=mode, max_threads=6), InterruptState())
    numbers = [make_number(n) for n in COMPOSITES]
    all_started = threading.Barrier(len(numbers), timeout=TOOL_STOP_TIMEOUT)
    held: dict[tuple[str, int], int] = {}

    def record(step: str) -> Callable[..., None]:
        def run(self: Number, level: int | None = None) -> None:
            held[step, self.n] = job_cpus()
            _ = all_started.wait()

            if level is not None:
                self._progress = {
                    n: CompositeProgress(n=n, ecm_work=schedule_work(level)) for n in self.composite_factors
                }

        return run

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", Mock(), raising=True)

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", record("yafu"), raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_ecm", record("ecm"), raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_final", record("final"), raising=True)
    monkeypatch.setattr(
        "factortool.number.Number._ecm_cutoffs", Mock(return_value=ECMCutoffs(None, ECM_MIN_LEVEL)), raising=True
    )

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
        f"Starting ECM at t-level {ECM_MIN_LEVEL} with 5 curves of B1 = 340 (2 of 2 numbers left)",
        "Starting final factoring (1 of 2 numbers left)",
    ]


def test_a_number_starts_its_next_step_without_waiting_for_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number goes on to its final method while another is still in ECM, which waits for it to start."""
    engine = FactorEngine(make_config(max_threads=2), InterruptState())
    fast, slow = (make_number(n) for n in COMPOSITES[:2])
    fast_final_started = threading.Event()
    attempted: list[tuple[str, int]] = []

    def factor_ecm(self: Number, level: int) -> None:
        attempted.append(("ecm", self.n))

        if self is slow:
            assert fast_final_started.wait(TOOL_STOP_TIMEOUT)

        self._progress = {n: CompositeProgress(n=n, ecm_work=schedule_work(level)) for n in self.composite_factors}

    def factor_final(self: Number) -> None:
        attempted.append(("final", self.n))

        if self is fast:
            fast_final_started.set()

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", Mock(), raising=True)

    monkeypatch.setattr("factortool.number.Number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_final", factor_final, raising=True)
    monkeypatch.setattr(
        "factortool.number.Number._ecm_cutoffs", Mock(return_value=ECMCutoffs(None, ECM_MIN_LEVEL)), raising=True
    )

    assert engine.run([fast, slow]) == EngineStatus.SUCCESS
    assert attempted.index(("final", fast.n)) < attempted.index(("final", slow.n))
    assert sorted(attempted) == sorted([("ecm", fast.n), ("ecm", slow.n), ("final", fast.n), ("final", slow.n)])


def test_the_earliest_step_queued_starts_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number's later step waits for every earlier step queued, and then the larger number goes first."""
    engine = FactorEngine(make_config(), InterruptState())
    numbers = [make_number(n) for n in sorted(COMPOSITES)]
    attempted: list[tuple[str, int]] = []

    def record(method: str) -> Callable[..., None]:
        def run_method(self: Number, *_args: object) -> None:
            attempted.append((method, self.n))

        return run_method

    for method in ("tf", "rho", "pm1", "final"):
        monkeypatch.setattr(f"factortool.number.Number.factor_{method}", record(method), raising=True)

    monkeypatch.setattr("factortool.number.Number._ecm_cutoffs", Mock(return_value=ECMCutoffs(0, 0)), raising=True)

    assert engine.run(numbers) == EngineStatus.SUCCESS
    # Trial factoring runs on each number in turn, in the order given, before the steps run as jobs.
    assert attempted == [
        *(("tf", n) for n in sorted(COMPOSITES)),
        *((method, n) for method in ("rho", "pm1", "final") for n in COMPOSITES),
    ]


def test_a_step_no_longer_needed_when_its_job_starts_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a step queued for a number isn't run if the statistics have since made it unneeded."""
    engine = FactorEngine(make_config(), InterruptState())
    first, second = (make_number(n) for n in COMPOSITES[:2])
    cutoffs = Mock(return_value=ECMCutoffs(None, ECM_MIN_LEVEL))
    attempted: list[tuple[str, int]] = []

    def factor_ecm(self: Number, level: int) -> None:
        attempted.append(("ecm", self.n))
        self._progress = {n: CompositeProgress(n=n, ecm_work=schedule_work(level)) for n in self.composite_factors}

        # Both numbers were queued for ECM, but the second no longer needs it.
        cutoffs.return_value = ECMCutoffs(None, 0)

    def factor_final(self: Number) -> None:
        attempted.append(("final", self.n))

    for method in ("factor_tf", "factor_rho", "factor_pm1"):
        monkeypatch.setattr(f"factortool.number.Number.{method}", Mock(), raising=True)

    monkeypatch.setattr("factortool.number.Number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.Number.factor_final", factor_final, raising=True)
    monkeypatch.setattr("factortool.number.Number._ecm_cutoffs", cutoffs, raising=True)

    assert engine.run([first, second]) == EngineStatus.SUCCESS
    assert attempted == [("ecm", first.n), ("final", first.n), ("final", second.n)]


def test_runs_record_the_layout_their_jobs_had(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that runs made by the engine's jobs record the CPUs each held and the jobs running alongside it."""
    config = make_config(factoring_mode="yafu", max_threads=4)
    run_log = RunLog(database, start_session(database, SessionInfo(backend="factordb", factoring_mode="yafu")))
    stats = FactoringStats(NO_STATS_PATH, read_only=True)
    numbers = [Number(n, config, stats, None, runs=run_log) for n in (104, 102)]
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    splits = {104: [2, 2, 2, 13], 102: [2, 3, 17]}

    def run_yafu(_name: str, n: int, *_args: object, **_kwargs: object) -> tuple[list[int], float, str]:
        _ = both_started.wait()
        return splits[n], 1.0, ""

    monkeypatch.setattr("factortool.number.run_yafu", run_yafu, raising=True)

    assert FactorEngine(config, InterruptState()).run(numbers) == EngineStatus.SUCCESS

    with database.transaction() as db:
        layouts = db.execute("SELECT n, threads, cpus, concurrent_jobs FROM runs ORDER BY n").fetchall()

    assert layouts == [("102", 2, 2, 2), ("104", 2, 2, 2)]
