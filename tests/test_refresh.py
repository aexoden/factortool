# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for refitting the model and assessing refills in a helper process."""

from __future__ import annotations

import concurrent.futures
import os
import pickle  # ruff: ignore[suspicious-pickle-import] (Only the test's own pickles are loaded)
import signal
import sys
import time

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from factortool.config import Config

from concurrent.futures.process import BrokenProcessPool

import pytest

from loguru import logger

from factortool import refresh
from factortool.costs import Versions
from factortool.database import DatabaseError
from factortool.interrupt import Interrupted
from factortool.model import FactoringModel
from factortool.refresh import ModelRefresher

from .helpers import fake_time, make_config, state_database

VERSIONS = Versions(None, None, None)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Build a configuration whose state database exists, in standard mode, exploring.

    Returns:
        Config: The configuration.
    """
    config = make_config(state_path=str(tmp_path / "state"))
    config.state_path.mkdir()
    _ = state_database(config)

    return config


def make_refresher(config: Config, path: Path | None = None) -> ModelRefresher:
    """Make a refresher of a run's model, fitted from the configuration's database unless another is given.

    Returns:
        ModelRefresher: The refresher.
    """
    return ModelRefresher(config.database_path if path is None else path, config, VERSIONS)


def never() -> bool:
    """Never give up waiting for the helper process.

    Returns:
        bool: False.
    """
    return False


@pytest.fixture
def refresher(config: Config) -> Generator[ModelRefresher]:
    """Provide a refresher of the configuration's model, ending its process afterwards.

    Yields:
        ModelRefresher: The refresher.
    """
    refresher = make_refresher(config)

    try:
        yield refresher
    finally:
        refresher.close()


def test_a_model_is_refitted_once_its_interval_has_passed(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that the model the run started with is kept for REFIT_INTERVAL, and then refitted, and so on."""
    now = 1000.0
    monkeypatch.setattr("factortool.refresh.time", fake_time(monotonic=lambda: now))
    refresher = make_refresher(config)

    try:
        assert refresher.refit_if_due(never) is None

        now += refresh.REFIT_INTERVAL

        assert isinstance(refresher.refit_if_due(never), FactoringModel)
        assert refresher.refit_if_due(never) is None

        now += refresh.REFIT_INTERVAL

        assert isinstance(refresher.refit_if_due(never), FactoringModel)
    finally:
        refresher.close()


def test_sizes_are_assessed_once_the_process_has_the_model(refresher: ModelRefresher) -> None:
    """Test that a refill's sizes are assessed with the model in use, once the process has been given it."""
    assert refresher.assess([40, 41], never) is None

    assert refresher.refit_if_due(never) is None
    assessment = refresher.assess([40, 41, 41], never)

    assert assessment is not None
    assert {x.digits for x in assessment.sizes} == {40, 41}


def test_nothing_is_assessed_in_yafu_mode(config: Config) -> None:
    """Test that a refill of a run that explores nothing gets no assessment."""
    refresher = make_refresher(config.model_copy(update={"factoring_mode": "yafu"}))

    try:
        assert refresher.refit_if_due(never) is None
        assert refresher.assess([40], never) is None
    finally:
        refresher.close()


def test_a_failed_refit_keeps_the_model_in_use_until_the_next_is_due(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Config
) -> None:
    """Test that a refit that fails leaves the run with its model, and nothing is fitted again until the next is due."""
    now = 1000.0
    monkeypatch.setattr("factortool.refresh.time", fake_time(monotonic=lambda: now))
    garbage = tmp_path / "garbage.db"
    _ = garbage.write_bytes(b"not a database" * 100)
    refresher = make_refresher(config, garbage)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        now += refresh.REFIT_INTERVAL

        assert refresher.refit_if_due(never) is None
        assert refresher.refit_if_due(never) is None
        assert refresher.refit_if_due(never) is None
        assert refresher.assess([40], never) is None
    finally:
        logger.remove(sink)
        refresher.close()

    assert [x.split(",")[0] for x in messages] == [
        "Unable to refit the model",
        "Unable to fit the model to assess with",
    ]


def test_a_lost_process_is_started_afresh_with_the_model_in_use(refresher: ModelRefresher) -> None:
    """Test that a helper process that dies is replaced, and given the model again before it assesses."""
    _ = refresher.refit_if_due(never)

    with pytest.raises(BrokenProcessPool):
        refresher._run(never, os._exit, 1)

    assert refresher.assess([40], never) is None
    assert refresher.refit_if_due(never) is None
    assert refresher.assess([40], never) is not None


def test_giving_up_abandons_the_wait_for_the_process(refresher: ModelRefresher) -> None:
    """Test that a caller giving up, as at an interrupt or the time limit, ends the wait and the process with it."""
    start = time.monotonic()

    with pytest.raises(Interrupted):
        refresher._run(lambda: True, time.sleep, 60)

    assert time.monotonic() - start < 30
    assert refresher.assess([40], never) is None


@pytest.mark.skipif(sys.platform == "win32", reason="The test kills the helper process with SIGKILL")
def test_a_process_lost_while_idle_is_started_afresh(refresher: ModelRefresher) -> None:
    """Test that a helper process that died between calls is replaced, rather than failing every call after."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        assert refresher.refit_if_due(never) is None
        os.kill(refresher._run(never, os.getpid), signal.SIGKILL)
        deadline = time.monotonic() + 10

        while time.monotonic() < deadline and refresher.assess([40], never) is not None:
            time.sleep(0.05)

        assert refresher.refit_if_due(never) is None
        assert refresher.assess([40], never) is not None


def test_a_timeout_the_function_raises_is_not_taken_for_the_wait() -> None:
    """Test that a TimeoutError raised in the helper is the function's failure, not a wait to repeat until give_up."""
    future: concurrent.futures.Future[int] = concurrent.futures.Future()
    future.set_exception(TimeoutError("the helper's own"))

    with pytest.raises(TimeoutError, match="the helper's own"):
        _ = ModelRefresher._wait(future, lambda: False)


def add_production_runs(config: Config, count: int) -> None:
    """Record runs of trial factoring on as many composites in a production session of the configuration's database."""
    with state_database(config).transaction() as db:
        session = db.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode) VALUES (0, 'factordb', 'standard')"
        ).lastrowid
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, outcome, fresh) "
            "VALUES (?, 'tf', ?, 21, 0, 1, 1, 'no_factor', 1)",
            [(session, str(10**20 + i)) for i in range(count)],
        )


def production_runs(config: Config) -> int:
    """Count the production runs in the configuration's database.

    Returns:
        int: The runs.
    """
    with state_database(config).transaction() as db:
        (count,) = cast("tuple[int]", db.execute("SELECT COUNT(*) FROM runs WHERE tuning = 0").fetchone())

    return count


def numbers(config: Config) -> int:
    """Count the numbers recorded in the configuration's database.

    Returns:
        int: The numbers.
    """
    with state_database(config).transaction() as db:
        (count,) = cast("tuple[int]", db.execute("SELECT COUNT(*) FROM session_numbers").fetchone())

    return count


@pytest.fixture
def helper_database(config: Config) -> Generator[None]:
    """Close the database the helper process's functions open, called in the test's own process."""
    try:
        yield
    finally:
        if (database := refresh._databases.pop(config.database_path, None)) is not None:
            database.close()


@pytest.mark.usefixtures("helper_database")
def test_a_refit_deletes_the_runs_no_longer_read(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that a refit deletes the runs no longer read first, and the numbers factored over an hour ago."""
    monkeypatch.setattr("factortool.retention.KEPT_RUNS", 1)
    monkeypatch.setattr("factortool.retention.MAX_OUTCOMES", 1)
    add_production_runs(config, 3)

    with state_database(config).transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (1, '91', 2, 0, ?, 'factored')",
            [(0.0,), (0.0,), (time.time(),)],
        )

    assert isinstance(pickle.loads(refresh.refit_pickled(config.database_path, config, VERSIONS)), FactoringModel)  # ruff: ignore[suspicious-pickle-usage] (Pickled by the test itself)
    assert production_runs(config) == 1
    assert numbers(config) == 1


@pytest.mark.usefixtures("helper_database")
def test_a_refit_goes_on_if_the_numbers_factored_cant_be_deleted(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that a failure to delete the numbers factored is logged, and the model refitted all the same."""
    monkeypatch.setattr(
        "factortool.refresh.prune_factored_numbers", Mock(side_effect=DatabaseError("database is locked"))
    )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        model = cast("object", pickle.loads(refresh.refit_pickled(config.database_path, config, VERSIONS)))  # ruff: ignore[suspicious-pickle-usage] (Pickled by the test itself)
    finally:
        logger.remove(sink)

    assert isinstance(model, FactoringModel)
    assert [x.rsplit(": ", 1)[0] for x in messages] == [
        f"Unable to delete the numbers factored in {config.database_path}"
    ]


@pytest.mark.usefixtures("helper_database")
def test_a_refit_goes_on_if_the_old_runs_cant_be_deleted(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that a failure to delete the old runs is logged, and the rest of the refit goes on all the same."""
    monkeypatch.setattr("factortool.refresh.prune_runs", Mock(side_effect=DatabaseError("database is locked")))
    add_production_runs(config, 0)

    with state_database(config).transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (1, '91', 2, 0, 0, 'factored')",
            [(), ()],
        )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        model = cast("object", pickle.loads(refresh.refit_pickled(config.database_path, config, VERSIONS)))  # ruff: ignore[suspicious-pickle-usage] (Pickled by the test itself)
    finally:
        logger.remove(sink)

    assert isinstance(model, FactoringModel)
    assert [x.rsplit(": ", 1)[0] for x in messages] == [f"Unable to delete the old runs in {config.database_path}"]
    assert numbers(config) == 1
