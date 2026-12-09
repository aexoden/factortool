# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the numbers a session keeps for its dashboard, and the jobs it feeds to it."""

from __future__ import annotations

import threading

from typing import TYPE_CHECKING, cast

import pytest

from loguru import logger

from factortool import live as live_module
from factortool.constants import ECM_MIN_LEVEL
from factortool.database import DatabaseError
from factortool.engine import FINAL_STEP, EngineStatus, FactorEngine, PendingStep, describe_step, describe_yafu
from factortool.interrupt import InterruptState
from factortool.live import JobFeed, JobList, LiveState
from factortool.model import FIRST_ECM_STAGE
from factortool.number import ChunkedLevel, EcmChunk
from factortool.runs import SessionInfo, start_session
from factortool.tools import ToolFailure, YafuError, tool_failures

from .helpers import make_config, make_number
from .test_engine import stub_steps

if TYPE_CHECKING:
    from factortool.database import StateDatabase
    from factortool.number import Number


@pytest.fixture
def live(database: StateDatabase) -> LiveState:
    """Provide the live state of a recorded session on four CPUs, not writing by itself.

    Returns:
        LiveState: The live state.
    """
    session_id = start_session(database, SessionInfo(backend="factordb", factoring_mode="standard"))

    return LiveState(database, session_id)


def numbers_rows(database: StateDatabase) -> list[tuple[str, int, float | None, str | None]]:
    """Read the numbers written.

    Returns:
        list[tuple[str, int, float | None, str | None]]: Each number, its digits, when it ended and how, in order.
    """
    with database.transaction() as db:
        return db.execute("SELECT n, digits, ended_at, outcome FROM session_numbers ORDER BY id").fetchall()


def test_numbers_taken_on_are_written_in_hand(live: LiveState, database: StateDatabase) -> None:
    """Test that the numbers taken on are written at once, with no end, each once however often taken on."""
    numbers = [make_number(1001), make_number(123457)]

    live.take_on(numbers)
    live.take_on(numbers[:1])

    assert numbers_rows(database) == [("1001", 4, None, None), ("123457", 6, None, None)]


def test_a_number_factored_is_written_as_it_is_noticed(live: LiveState, database: StateDatabase) -> None:
    """Test that a number found factored is written as ended at the next write, before its run accounts for it."""
    factored, going = make_number(1001), make_number(1003)
    live.take_on([factored, going])
    factored.prime_factors, factored.composite_factors = [7, 11, 13], []

    live._flush()

    rows = numbers_rows(database)
    assert rows[0][2] is not None
    assert rows[0][3] == "factored"
    assert rows[1][2:] == (None, None)


def test_numbers_ended_are_written_with_their_outcome_and_forgotten(live: LiveState, database: StateDatabase) -> None:
    """Test that the numbers a run accounts for are written with their outcomes, a factored one's end kept as it was."""
    factored, unfinished, untouched = make_number(1001), make_number(1003), make_number(1007)
    live.take_on([factored, unfinished, untouched])
    factored.prime_factors, factored.composite_factors = [7, 11, 13], []
    unfinished.started = True
    live._flush()
    ended_at = numbers_rows(database)[0][2]

    live.end([factored, unfinished, untouched])

    rows = numbers_rows(database)
    assert [x[3] for x in rows] == ["factored", "unfinished", "not started"]
    assert rows[0][2] == ended_at
    assert not live._numbers


def test_a_number_whose_assignment_expired_is_written_as_it_is_noticed(
    live: LiveState, database: StateDatabase
) -> None:
    """Test that a number whose assignment expired is written as ended at the next write, as the engine gives it up."""
    expired = make_number(1003)
    live.take_on([expired])
    expired.expires_at = 0.0

    live._flush()

    assert numbers_rows(database)[0][3] == "expired"


def test_numbers_not_accounted_for_are_written_as_ended_on_close(live: LiveState, database: StateDatabase) -> None:
    """Test that the numbers still in hand as the session closes, as its run ended early, are written as ended."""
    live.take_on([make_number(1003)])

    live.close()

    assert [x[3] for x in numbers_rows(database)] == ["not started"]


def test_the_start_of_factoring_is_written(live: LiveState, database: StateDatabase) -> None:
    """Test that when the session's factoring started is written, as its time limits count from then."""
    live.factoring_started()

    with database.transaction() as db:
        (started,) = cast(
            "tuple[float | None]",
            db.execute("SELECT factoring_started_at FROM sessions WHERE id = ?", (live.session_id,)).fetchone(),
        )

    assert started is not None


def test_the_tools_failures_in_a_row_are_written_as_they_change(live: LiveState, database: StateDatabase) -> None:
    """Test that the tools' failures in a row are written once they change, and cleared once a tool succeeds."""

    def streaks() -> list[tuple[str, int]]:
        with database.transaction() as db:
            return db.execute("SELECT method, streak FROM tool_failure_streaks").fetchall()

    with pytest.raises(ToolFailure):
        tool_failures.failed(YafuError, "siqs", "crashed")

    live._flush()
    written = streaks()
    tool_failures.succeeded("siqs")
    live._flush()

    assert written == [("siqs", 1)]
    assert streaks() == []


def test_a_number_taken_on_again_after_it_ended_is_a_new_row(live: LiveState, database: StateDatabase) -> None:
    """Test that a number taken on again, as one fetched afresh once its assignment expired, is written anew."""
    first = make_number(1003)
    live.take_on([first])
    live.end([first])

    live.take_on([make_number(1003)])

    assert [x[3] for x in numbers_rows(database)] == ["not started", None]


def test_the_thread_writes_until_closed(
    monkeypatch: pytest.MonkeyPatch, live: LiveState, database: StateDatabase
) -> None:
    """Test that, once started, the numbers ended are written by a thread of their own, which close ends."""
    monkeypatch.setattr(live_module, "WRITE_INTERVAL", 0.01)
    number = make_number(1001)
    live.take_on([number])
    number.prime_factors, number.composite_factors = [7, 11, 13], []

    written = False
    live.start()

    try:
        for _ in range(500):
            if written := numbers_rows(database)[0][3] == "factored":
                break

            _ = live._stop.wait(0.01)
    finally:
        live.close()

    assert written
    assert live._thread is not None
    assert not live._thread.is_alive()


def test_a_failed_write_is_logged_once_and_retried(
    monkeypatch: pytest.MonkeyPatch, live: LiveState, database: StateDatabase
) -> None:
    """Test that writes that fail are logged once, without raising, and the numbers ended written once they succeed."""
    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    number = make_number(1001)
    live.take_on([number])
    number.prime_factors, number.composite_factors = [7, 11, 13], []
    real = database.transaction

    def failing() -> object:
        message = "disk I/O error"
        raise DatabaseError(message)

    monkeypatch.setattr(database, "transaction", failing)

    try:
        live._flush()
        live._flush()
    finally:
        logger.remove(handler)
        monkeypatch.setattr(database, "transaction", real)

    assert len(messages) == 1
    assert "disk I/O error" in messages[0]

    live._flush()

    assert numbers_rows(database)[0][3] == "factored"


def test_an_end_whose_write_failed_is_written_once_writes_succeed(
    monkeypatch: pytest.MonkeyPatch, live: LiveState, database: StateDatabase
) -> None:
    """Test that a number its run accounted for while writes failed is still written as ended once they succeed."""
    number = make_number(1003)
    live.take_on([number])
    real = database.transaction

    def failing() -> object:
        message = "disk I/O error"
        raise DatabaseError(message)

    monkeypatch.setattr(database, "transaction", failing)
    live.end([number])
    monkeypatch.setattr(database, "transaction", real)

    live._flush()

    assert [x[3] for x in numbers_rows(database)] == ["not started"]
    assert not live._numbers


def test_an_outcome_written_early_is_corrected_as_the_run_accounts_for_it(
    live: LiveState, database: StateDatabase
) -> None:
    """Test that a number written as expired, whose last job then factored it, is written as factored at its end."""
    number = make_number(1001)
    live.take_on([number])
    number.expires_at = 0.0
    live._flush()
    number.prime_factors, number.composite_factors = [7, 11, 13], []

    live.end([number])

    assert [x[3] for x in numbers_rows(database)] == ["factored"]


def test_jobs_are_described_by_their_method_and_composite() -> None:
    """Test that each kind of job is described by what it runs and the composite it works on."""
    n = 1_000_000_016_000_000_063
    number = make_number(n)
    level = ChunkedLevel(n, 35, (100, 100, 50))

    assert describe_step(PendingStep(number, 0)) == ("Rho", n)
    assert describe_step(PendingStep(number, FIRST_ECM_STAGE - 1)) == (f"ECM t{ECM_MIN_LEVEL}", n)
    assert describe_step(PendingStep(number, 0, EcmChunk(level, 1))) == ("ECM t35 (2/3)", n)
    assert describe_yafu(number) == ("YAFU factor()", n)


def test_a_final_step_is_described_by_the_methods_it_was_sized_for() -> None:
    """Test that a number's final step names the final methods its composites were last sized for, if any."""
    number = make_number(1_000_000_016_000_000_063)
    final = PendingStep(number, FINAL_STEP)

    assert describe_step(final) == ("final factoring", number.n)

    number._sized = {number.n: "siqs"}

    assert describe_step(final) == ("SIQS", number.n)


def test_the_engines_jobs_are_fed_while_they_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each job of an engine's run is kept in its feed while it runs, and none once it ends."""
    config = make_config(factoring_mode="yafu", max_threads=2)
    feed = JobFeed(2, lambda _: None)
    seen: list[list[tuple[str, int | None]]] = []

    def factor_yafu_direct(self: Number) -> None:
        seen.append([(x.label, x.composite) for x in feed.jobs().jobs])
        self.prime_factors, self.composite_factors = [self.n], []

    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)

    status = FactorEngine(config, InterruptState(), jobs=feed).run([make_number(1003, config)])

    assert status == EngineStatus.SUCCESS
    assert seen == [[("YAFU factor()", 1003)]]
    assert not feed.jobs().jobs


def test_the_engines_steps_are_fed_while_they_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each step of an engine's run in standard mode is kept in its feed while it runs, described."""
    config = make_config(factoring_mode="standard", max_threads=2)
    feed = JobFeed(2, lambda _: None)
    seen: list[tuple[str, list[str]]] = []

    def record(label: str, _number: Number) -> None:
        seen.append((label, [x.label for x in feed.jobs().jobs]))

    _ = stub_steps(monkeypatch, record)

    status = FactorEngine(config, InterruptState(), jobs=feed).run([make_number(104, config)])

    assert status == EngineStatus.SUCCESS
    # Trial factoring runs before the pool, so it is no job.
    assert seen == [
        ("tf", []),
        ("rho", ["Rho"]),
        ("pm1", ["P-1"]),
        ("ecm", [f"ECM t{ECM_MIN_LEVEL}"]),
        ("final", ["SIQS"]),
    ]
    assert not feed.jobs().jobs


def test_jobs_hold_the_lowest_cpus_free_as_they_start() -> None:
    """Test that each job holds the lowest CPUs free as it starts, as many as are free if fewer than it asks for."""
    feed = JobFeed(4, lambda _: None)
    first = feed.started("SIQS", 1001, 2, 120.0)
    _ = feed.started("ECM t35", 1003, 1, None)
    feed.ended(first)
    _ = feed.started("fetching more numbers", None, 1, None)
    _ = feed.started("CADO-NFS", 1007, 3, 3600.0)

    assert [(x.label, x.composite, x.cpus, x.expected) for x in feed.jobs().jobs] == [
        ("ECM t35", 1003, (2,), None),
        ("fetching more numbers", None, (0,), None),
        ("CADO-NFS", 1007, (1, 3), 3600.0),
    ]


def test_the_jobs_are_sent_once_as_they_change_however_often_they_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the jobs are sent by the feed's thread as they change, the changes made while it sends sent once.

    The jobs that start and end between two sends are never sent, and nothing is sent once nothing changes.
    """
    monkeypatch.setattr(live_module, "SEND_INTERVAL", 0.0)
    sent: list[tuple[str, list[str]]] = []
    sending, release = threading.Event(), threading.Event()

    def send(jobs: JobList) -> None:
        sent.append((threading.current_thread().name, [x.label for x in jobs.jobs]))
        sending.set()
        assert release.wait(30)

    feed = JobFeed(4, send)
    first = feed.started("first", None, 1, None)
    feed.start()

    try:
        assert sending.wait(30)
        sending.clear()
        feed.ended(first)

        for x in range(100):
            feed.ended(feed.started(f"brief {x}", None, 1, None))

        _ = feed.started("last", None, 1, None)
        release.set()

        assert sending.wait(30)

        sends = len(sent)
        _ = feed._stop.wait(0.2)
    finally:
        feed.close()

    assert sent == [("job-feed", ["first"]), ("job-feed", ["last"])]
    assert sends == len(sent)
    assert not feed._thread.is_alive()


def test_a_feed_closed_unstarted_sends_nothing() -> None:
    """Test that a feed that was never started closes at once, sending nothing."""
    sent: list[JobList] = []
    feed = JobFeed(4, sent.append)
    _ = feed.started("SIQS", 1001, 1, None)

    feed.close()

    assert not sent
