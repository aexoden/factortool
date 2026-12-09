# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running a level of ECM on a number as chunks."""

from __future__ import annotations

import concurrent.futures
import math
import threading

from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from factortool.chances import PretestMethod

import pytest

from loguru import logger

from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.ecm import gmp_ecm_default_b2
from factortool.jobs import Duration
from factortool.model import FIRST_ECM_STAGE
from factortool.number import ChunkedLevel, EcmChunk, EcmRun, Number, refine_by_found
from factortool.progress import CompositeProgress, EcmWork
from factortool.tools import ToolFailure
from factortool.util import format_number

from .helpers import TOOL_STOP_TIMEOUT, ecm_to, ladder_curves, make_config, schedule_work

PRETESTED: frozenset[PretestMethod] = frozenset({"tf", "rho", "pm1"})

# The level the tests run as chunks, and its B1.
LEVEL = 30
B1 = ECM_CURVES[LEVEL][1]
STAGE = FIRST_ECM_STAGE + LEVEL - ECM_MIN_LEVEL

# The work each composite has had before the level, and the curves of the level that work leaves (ladder_curves) in
# three chunks of different sizes.
BEFORE = schedule_work(LEVEL - 1)
CHUNKS = (50, 45, 38)

# Primes, and a cofactor taken to be composite.
P, Q = 1009, 1013
COFACTOR = 10**40 + 1

# What a stand-in for factor_ecm gives for each chunk: its factors, and the factors it found apart from the cofactor.
type Script = Callable[[int, int, int], EcmRun]


def work(curves: int) -> EcmWork:
    """Give the work of curves of the level.

    Returns:
        EcmWork: The work.
    """
    return EcmWork(b1=B1, curves=curves)


def chunked_number(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    chunks: tuple[int, ...],
    script: Script,
    *,
    primes: Collection[int] = (P, Q),
    backend: Callable[[Number], object] | None = None,
) -> tuple[Number, ChunkedLevel, list[int]]:
    """Build a number whose composite is to run the level as chunks, with ECM a stand-in following a script.

    Args:
        monkeypatch: The monkeypatch fixture.
        n: The number.
        chunks: The curves of each chunk.
        script: Gives a chunk's outcome from its composite, its curves and its index.
        primes: The numbers taken to be prime.
        backend: Where the number checkpoints its progress, if anywhere.

    Returns:
        tuple[Number, ChunkedLevel, list[int]]: The number, its level, and the chunks ECM ran, filled in as they run.
    """
    model = ecm_to(LEVEL)
    monkeypatch.setattr(model, "ecm_chunks", Mock(return_value=chunks), raising=True)
    monkeypatch.setattr("factortool.number.is_prime", frozenset(primes).__contains__, raising=True)
    ran: list[int] = []
    lock = threading.Lock()

    def factor_ecm(n: int, _level: int, *_args: object, curves: int, part: int) -> EcmRun:
        with lock:
            ran.append(part)

        return script(n, curves, part)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    number = Number(n, make_config(), model, None if backend is None else Mock(checkpoint=Mock(side_effect=backend)))
    number._progress = {n: CompositeProgress(n=n, completed=PRETESTED, ecm_work=BEFORE)}
    level = number.factor_stage(STAGE)
    assert level is not None

    return number, level, ran


def nothing(n: int, curves: int, _part: int) -> EcmRun:
    """Stand in for a chunk that finds no factor.

    Returns:
        EcmRun: The outcome.
    """
    return EcmRun([n], work(curves))


def ecm_of(number: Number, n: int) -> tuple[EcmWork, ...]:
    """Give the ECM work a composite of a number has had.

    Returns:
        tuple[EcmWork, ...]: The work.
    """
    return number._progress_of(n).ecm_work


def test_a_level_divided_into_chunks_is_returned_for_its_chunks_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each chunk runs its curves, checkpointing them, and the last to end ends the level."""
    snapshots: list[int] = []
    number, level, ran = chunked_number(
        monkeypatch,
        COFACTOR,
        CHUNKS,
        nothing,
        backend=lambda number: snapshots.append(len(ecm_of(number, COFACTOR))),
    )

    assert sum(CHUNKS) == ladder_curves(LEVEL)
    assert level.curves == CHUNKS
    ended: list[bool] = []

    for chunk in level.chunks:
        number.run_ecm_chunk(chunk)
        ended.append(number.end_ecm_chunk(chunk))

    assert ran == [0, 1, 2]
    assert ended == [False, False, True]
    assert ecm_of(number, COFACTOR) == (*BEFORE, *map(work, CHUNKS))
    assert snapshots == [len(BEFORE) + 1, len(BEFORE) + 2, len(BEFORE) + 3]
    assert number._progress_of(COFACTOR).ecm_level == LEVEL
    assert number.factor_stage(STAGE) is None
    assert number.needs_final()


def test_a_level_whose_chunks_ran_short_of_their_curves_is_warned_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level whose chunks all ran, but fewer curves than asked, without a factor, says it is incomplete."""

    def short(n: int, curves: int, part: int) -> EcmRun:
        return nothing(n, curves - 10, part)

    number, level, _ = chunked_number(monkeypatch, COFACTOR, CHUNKS, short)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        for chunk in level.chunks:
            number.run_ecm_chunk(chunk)
            _ = number.end_ecm_chunk(chunk)
    finally:
        logger.remove(sink)

    assert number._progress_of(COFACTOR).ecm_level < LEVEL
    curves = sum(CHUNKS) - 10 * len(CHUNKS)
    expected = f"ECM ran only {curves} curves at level {LEVEL} on {format_number(COFACTOR)} without finding a factor"
    assert messages == [f"{expected}, so the level is left incomplete\n"]


def test_a_level_whose_chunks_fell_short_on_b2_runs_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level whose chunks ran every curve asked, short of its t-level on a smaller B2, may run the rest."""

    def small_b2(n: int, curves: int, _part: int) -> EcmRun:
        return EcmRun([n], EcmWork(b1=B1, curves=curves, b2=gmp_ecm_default_b2(B1) // 2))

    number, level, _ = chunked_number(monkeypatch, COFACTOR, CHUNKS, small_b2)

    for chunk in level.chunks:
        number.run_ecm_chunk(chunk)
        _ = number.end_ecm_chunk(chunk)

    assert number._progress_of(COFACTOR).ecm_level < LEVEL
    assert number._decision(COFACTOR).stage == STAGE
    assert not number.needs_final()


def test_a_chunk_counted_as_ended_twice_ends_the_level_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk dropped after it ended, or ended twice, doesn't end its level again."""
    number, level, _ = chunked_number(monkeypatch, COFACTOR, (60, 51), nothing)
    first, second = level.chunks

    number.run_ecm_chunk(first)
    number.run_ecm_chunk(second)

    assert not number.end_ecm_chunk(first)
    assert not number.end_ecm_chunk(first)
    assert number.end_ecm_chunk(second)
    assert not number.end_ecm_chunk(second)


def found_while_running(number: Number, level: ChunkedLevel, outcome: EcmRun, found: EcmRun) -> Script:
    """Script the second chunk to run while the first finds a factor, ending only once the first has.

    Returns:
        Script: The script, for chunked_number.
    """

    def script(_n: int, _curves: int, part: int) -> EcmRun:
        if part == 1:
            number.run_ecm_chunk(level.chunks[0])
            return outcome

        return found

    return script


def run_two_chunks_at_once(
    monkeypatch: pytest.MonkeyPatch, n: int, first: EcmRun, second: EcmRun
) -> tuple[Number, ChunkedLevel, list[int]]:
    """Run the first of four chunks of the level on a number while the second runs, and then end them.

    The first ends first, giving its outcome, and the second gives its own after, as if it had been running alongside.

    Returns:
        tuple[Number, ChunkedLevel, list[int]]: The number, its level, and the chunks ECM ran.
    """
    holder: dict[str, tuple[Number, ChunkedLevel]] = {}

    def script(n: int, curves: int, part: int) -> EcmRun:
        number, level = holder["number"]
        return found_while_running(number, level, second, first)(n, curves, part)

    number, level, ran = chunked_number(monkeypatch, n, (28, 28, 28, 27), script)
    holder["number"] = (number, level)
    zero, one, two, three = level.chunks

    number.run_ecm_chunk(one)

    assert not number.end_ecm_chunk(zero)
    assert number.end_ecm_chunk(one)

    # The chunks not yet started were dropped, so they neither run nor end the level again.
    for chunk in (two, three):
        assert not number.chunk_pending(chunk)
        number.run_ecm_chunk(chunk)
        assert not number.end_ecm_chunk(chunk)

    assert ran == [1, 0]
    assert level.split
    assert not level.incomplete

    return number, level, ran


def test_a_factor_found_drops_the_chunks_not_started_and_the_running_ones_count_on_the_cofactor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a chunk running as another finds a factor, which finds none itself, counts as work on the cofactor."""
    number, _, _ = run_two_chunks_at_once(
        monkeypatch,
        P * COFACTOR,
        EcmRun([P, COFACTOR], work(9), (P,)),
        EcmRun([P * COFACTOR], work(28)),
    )

    assert number.prime_factors == [P]
    assert number.composite_factors == [COFACTOR]
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(9), work(28))


def test_a_running_chunk_finding_the_same_factor_counts_on_the_cofactor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk finding a factor another already removed leaves the factors as they are, but adds its work.

    The factor is logged once.
    """
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        number, _, _ = run_two_chunks_at_once(
            monkeypatch,
            P * COFACTOR,
            EcmRun([P, COFACTOR], work(9), (P,)),
            EcmRun([P, COFACTOR], work(5), (P,)),
        )
    finally:
        logger.remove(sink)

    assert sum(1 for x in messages if x.startswith("ECM ->")) == 1
    assert number.prime_factors == [P]
    assert number.composite_factors == [COFACTOR]
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(9), work(5))


def test_a_running_chunk_finding_another_factor_splits_the_cofactor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk finding a factor of the composite in the cofactor another left splits that, as ECM would."""
    number, _, _ = run_two_chunks_at_once(
        monkeypatch,
        P * Q * COFACTOR,
        EcmRun([P, Q * COFACTOR], work(9), (P,)),
        EcmRun([Q, P * COFACTOR], work(5), (Q,)),
    )

    assert sorted(number.prime_factors) == [P, Q]
    assert number.composite_factors == [COFACTOR]
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(9), work(5))
    assert number.methods == ["ECM", "ECM"]


def test_a_composite_factor_found_takes_only_the_misses_of_the_chunks_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite factor a chunk found keeps the work from before it, and a running chunk's that missed."""
    found = 2**61 - 1  # Taken as composite, as only P and Q are prime here.
    number, _, _ = run_two_chunks_at_once(
        monkeypatch,
        found * COFACTOR,
        EcmRun([found, COFACTOR], work(9), (found,)),
        EcmRun([found * COFACTOR], work(28)),
    )

    assert sorted(number.composite_factors) == sorted([found, COFACTOR])
    assert ecm_of(number, found) == (*BEFORE, work(28))
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(9), work(28))


def test_a_tool_failure_in_a_chunk_sets_the_number_aside_and_drops_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a chunk whose tool fails sets its number aside, drops the chunks not started, and ends the level."""

    def script(n: int, curves: int, part: int) -> EcmRun:
        if part == 1:
            message = "YAFU failed"
            raise ToolFailure(message)

        return nothing(n, curves, part)

    number, level, ran = chunked_number(monkeypatch, COFACTOR, (28, 28, 28, 27), script)
    zero, one, two, _ = level.chunks

    number.run_ecm_chunk(zero)
    assert not number.end_ecm_chunk(zero)
    number.run_ecm_chunk(one)
    assert number.end_ecm_chunk(one)
    number.run_ecm_chunk(two)

    assert ran == [0, 1]
    assert number.tool_failed
    assert level.incomplete
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(28))


def test_a_chunk_never_started_is_counted_as_ended_when_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the level ends with the last chunk dropped without running, as when its number is skipped."""
    number, level, ran = chunked_number(monkeypatch, COFACTOR, (60, 51), nothing)
    first, second = level.chunks

    number.run_ecm_chunk(first)
    assert not number.end_ecm_chunk(first)
    assert number.end_ecm_chunk(second)

    assert ran == [0]
    assert level.incomplete
    assert ecm_of(number, COFACTOR) == (*BEFORE, work(60))


def run_at_once(number: Number, level: ChunkedLevel, started: threading.Barrier | None = None) -> list[bool]:
    """Run each chunk of a level in a thread of its own, all at once, ending each as it finishes.

    Returns:
        list[bool]: Whether each chunk ended the level.
    """

    def run(chunk: EcmChunk) -> bool:
        if started is not None:
            _ = started.wait()

        number.run_ecm_chunk(chunk)
        return number.end_ecm_chunk(chunk)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(level.curves)) as executor:
        return list(executor.map(run, level.chunks))


@pytest.mark.parametrize("_repeat", range(5))
def test_chunks_running_at_once_record_all_their_work(monkeypatch: pytest.MonkeyPatch, _repeat: int) -> None:
    """Test that chunks run at once each add their work, every checkpoint seeing more of it, and one ends the level."""
    chunks = 16
    all_running = threading.Barrier(chunks, timeout=TOOL_STOP_TIMEOUT)
    snapshots: list[int] = []

    def script(n: int, curves: int, part: int) -> EcmRun:
        _ = all_running.wait()
        return nothing(n, curves, part)

    number, level, _ = chunked_number(
        monkeypatch,
        COFACTOR,
        (7,) * chunks,
        script,
        backend=lambda number: snapshots.append(sum(x.curves for x in ecm_of(number, COFACTOR))),
    )
    before = sum(x.curves for x in BEFORE)

    ended = run_at_once(number, level)

    assert ended.count(True) == 1
    assert snapshots == [before + 7 * (i + 1) for i in range(chunks)]
    assert sum(x.curves for x in ecm_of(number, COFACTOR)) == before + 7 * chunks


@pytest.mark.parametrize("_repeat", range(5))
def test_chunks_finding_factors_at_once_leave_a_factorization(monkeypatch: pytest.MonkeyPatch, _repeat: int) -> None:
    """Test that chunks run at once, two finding different factors, leave the cofactor with every chunk's work."""
    chunks = 8
    all_running = threading.Barrier(chunks, timeout=TOOL_STOP_TIMEOUT)
    n = P * Q * COFACTOR

    def script(_n: int, curves: int, part: int) -> EcmRun:
        _ = all_running.wait()

        if part == 3:
            return EcmRun([P, Q * COFACTOR], work(curves), (P,))

        if part == 5:
            return EcmRun([Q, P * COFACTOR], work(curves), (Q,))

        return EcmRun([n], work(curves))

    number, level, ran = chunked_number(monkeypatch, n, (5,) * chunks, script)

    ended = run_at_once(number, level)

    assert sorted(ran) == list(range(chunks))
    assert ended.count(True) == 1
    assert math.prod(number.known_factors) == n
    assert sorted(number.prime_factors) == [P, Q]
    assert number.composite_factors == [COFACTOR]
    assert sum(x.curves for x in ecm_of(number, COFACTOR) if x.b1 == B1) == 5 * chunks


def test_refining_a_composite_by_factors_found_keeps_its_product() -> None:
    """Test that a composite is split into the parts made of the factors found, each apart, and the rest."""
    assert refine_by_found(P * Q * COFACTOR, (P, Q)) == ([P, Q, COFACTOR], (P, Q))
    assert refine_by_found(P * P * COFACTOR, (P,)) == ([P, P, COFACTOR], (P, P))
    assert refine_by_found(COFACTOR, (P,)) == ([COFACTOR], ())
    assert refine_by_found(P * Q, (P * Q,)) == ([P * Q], (P * Q,))
    assert refine_by_found(P * Q, (P,)) == ([P, Q], (P,))


def test_a_claimed_chunk_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the first chunk still to start is claimed, run by its claimant, and not run again by its own job."""
    number, level, ran = chunked_number(monkeypatch, COFACTOR, CHUNKS, nothing)
    first, second, third = level.chunks

    number.run_ecm_chunk(first)
    assert not number.end_ecm_chunk(first)
    claimed = number.claim_ecm_chunk(level)
    assert claimed == second
    assert not number.chunk_pending(second)

    number.run_ecm_chunk(second)
    number.drop_ecm_chunk(second)
    number.run_ecm_chunk(second, claimed=True)
    assert not number.end_ecm_chunk(second)
    assert number.claim_ecm_chunk(level) == third
    number.run_ecm_chunk(third, claimed=True)
    assert number.end_ecm_chunk(third)
    assert number.claim_ecm_chunk(level) is None

    assert ran == [0, 1, 2]
    assert not level.incomplete


def test_a_levels_first_chunk_is_estimated_to_run_the_chunks_still_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the first chunk's job is estimated to run every chunk not yet started, as it goes on with them.

    Every other chunk's job runs only its own.
    """
    number, level, _ = chunked_number(monkeypatch, COFACTOR, CHUNKS, nothing)
    first, second, third = level.chunks
    longest = Mock(return_value=Duration(1.0, 2.0))
    monkeypatch.setattr(number._model, "ecm_chunks_duration", longest, raising=True)

    assert number.chunk_duration(first) == Duration(1.0, 2.0)
    longest.assert_called_with(LEVEL, len(str(COFACTOR)), list(CHUNKS))

    number.run_ecm_chunk(first)
    assert number.claim_ecm_chunk(level) == second
    assert number.chunk_duration(first) == Duration(1.0, 2.0)
    longest.assert_called_with(LEVEL, len(str(COFACTOR)), [CHUNKS[0], CHUNKS[2]])

    assert number.chunk_duration(third) == Duration(1.0, 2.0)
    longest.assert_called_with(LEVEL, len(str(COFACTOR)), [CHUNKS[2]])


# Primes, so large that trial division wouldn't find them.
BIG_P, BIG_Q, BIG_R, BIG_S = 1000003, 1000033, 1000037, 1000039


def two_chunks_applied(number: Number, n: int, first: EcmRun, second: EcmRun) -> ChunkedLevel:
    """Apply the outcomes of two chunks of a level run at once on a composite of a number, the first ending first.

    Returns:
        ChunkedLevel: The level.
    """
    level = ChunkedLevel(n, LEVEL, (9, 28))
    level.started = {0, 1}

    with number._lock:
        number._apply_ecm_chunk(level, first)
        number._apply_ecm_chunk(level, second)

    return level


def test_a_composite_another_chunks_prime_divides_takes_none_of_its_curves() -> None:
    """Test that a composite outside a level, split by a prime one of its chunks found, gets none of its curves."""
    a, b = BIG_P * BIG_Q, BIG_P * BIG_R * BIG_S
    number = Number(a * b, make_config(), ecm_to(LEVEL), None)
    number.composite_factors = [a, b]
    number._progress = {x: CompositeProgress(n=x, completed=PRETESTED, ecm_work=BEFORE) for x in (a, b)}

    level = two_chunks_applied(number, a, EcmRun([BIG_P, BIG_Q], work(9), (BIG_P,)), EcmRun([a], work(28)))

    assert number.composite_factors == [BIG_R * BIG_S]
    assert BIG_R * BIG_S not in level.lineage
    assert ecm_of(number, BIG_R * BIG_S) == BEFORE


def test_the_root_of_a_power_a_chunk_leaves_takes_the_curves_of_the_chunks_running() -> None:
    """Test that a composite split without a method from one a chunk left takes the misses of the chunks running."""
    root = BIG_R * BIG_S
    n = BIG_P * root * root
    number = Number(n, make_config(), ecm_to(LEVEL), None)
    number._progress = {n: CompositeProgress(n=n, completed=PRETESTED, ecm_work=BEFORE)}

    level = two_chunks_applied(number, n, EcmRun([BIG_P, root * root], work(9), (BIG_P,)), EcmRun([n], work(28)))

    assert number.composite_factors == [root, root]
    assert root in level.lineage
    assert ecm_of(number, root) == (*BEFORE, work(9), work(28))
