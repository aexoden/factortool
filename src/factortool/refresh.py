# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Refitting the model and assessing the sizes of a continuous run's refills, in a helper process of their own.

A continuous run never starts afresh, as a run of one batch in a loop does, so the model it was started with would never
take in the runs recorded since, its own or tune's. It is refitted now and then, and each refill's sizes are assessed
for what the refill explores, in a process of their own, of the lowest priority (processes.start_worker): fitting and
assessing in the run's own process would hold the interpreter's lock, delaying the threads timing the runs, as tune
found. The run holds a CPU free for the process while it works, as a refill holds one (jobs.Supply).
"""

from __future__ import annotations

import concurrent.futures
import pickle  # ruff: ignore[suspicious-pickle-import] (Only the run's own helper process makes the pickles)
import time

from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from pathlib import Path

    from factortool.config import Config
    from factortool.costs import Versions
    from factortool.tune.planner import Assessment

from loguru import logger

from factortool.database import StateDatabase
from factortool.explore import assess_sizes
from factortool.interrupt import POLL_INTERVAL, Interrupted
from factortool.model import FactoringModel
from factortool.processes import helper_pool
from factortool.retention import prune_factored_numbers, prune_runs

# How long, in seconds, a continuous run keeps a model before refitting it at its next refill.
REFIT_INTERVAL = 3600.0


def fit_model(config: Config, database: StateDatabase, versions: Versions) -> FactoringModel:
    """Fit the model production decides by from the runs recorded on the given CPU with the given tools.

    It chooses each step of standard mode, and in either mode, the CPUs a job needs to take no longer than the job limit
    (Config.job_limit). In yafu mode, which chooses no steps, the chances aren't fitted.

    Returns:
        FactoringModel: The model.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    return FactoringModel.load(
        config, database, versions, job_limit=config.job_limit, chances=config.factoring_mode == "standard"
    )


# The database the helper process reads, opened once, and the model it last fitted, which assesses the refills' sizes.
_databases: dict[Path, StateDatabase] = {}
_model: FactoringModel | None = None


def fit_kept(path: Path, config: Config, versions: Versions) -> None:
    """Fit the model afresh in the helper process (fit_model), keeping it to assess with.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    global _model  # ruff: ignore[global-statement] (The helper process's one model, kept between calls)

    _model = fit_model(config, _database(path), versions)


def _database(path: Path) -> StateDatabase:
    """Give the state database the helper process reads, opening it the first time.

    Returns:
        StateDatabase: The database.

    Raises:
        UnusableDatabaseError: If the database cannot be opened or used.
    """
    if (database := _databases.get(path)) is None:
        database = _databases[path] = StateDatabase(path)

    return database


def refit_pickled(path: Path, config: Config, versions: Versions) -> bytes:
    """Fit the model afresh in the helper process, keeping it to assess with (fit_kept), and give it pickled.

    The runs no longer read, and the numbers factored that a dashboard no longer shows, are deleted first
    (retention.prune_runs, retention.prune_factored_numbers), as a continuous run may go on for days. If they can't be,
    the model is fitted all the same.

    Returns:
        bytes: The model, pickled.

    Raises:
        DatabaseError: If the runs cannot be read.
    """
    start = time.monotonic()
    database = _database(path)

    try:
        runs = prune_runs(database)
    except OSError as e:
        logger.warning("Unable to delete the old runs in {}: {}", path, e)
    else:
        logger.debug("Deleted {} old runs in {:.2f}s", runs, time.monotonic() - start)

    try:
        numbers = prune_factored_numbers(database, time.time())
    except OSError as e:
        logger.warning("Unable to delete the numbers factored in {}: {}", path, e)
    else:
        logger.debug("Deleted {} numbers factored", numbers)

    fit_kept(path, config, versions)

    return pickle.dumps(_model)


def assess_pickled(config: Config, sizes: Collection[int]) -> bytes | None:
    """Assess a refill's sizes in the helper process with the model it last fitted (explore.assess_sizes).

    Returns:
        bytes | None: The assessment, pickled, or None if nothing is explored.

    Raises:
        RuntimeError: If the process has fitted no model.
    """
    if _model is None:
        msg = "the helper process has fitted no model to assess with"
        raise RuntimeError(msg)

    assessment = assess_sizes(_model, config, sizes)

    return None if assessment is None else pickle.dumps(assessment)


class ModelRefresher:
    """Refits a continuous run's model now and then, and assesses its refills' sizes, in a helper process.

    The run keeps the model it started with until a refit is due, then takes up the one refitted (refit_if_due) before
    it fetches the numbers whose sizes are assessed. The process assesses with the model it last fitted: the one it
    fits for itself when first needed, from the runs recorded by then, much as the run's own was, until the run refits,
    so that the run's own process never pickles a model, which would hold the interpreter's lock while the model is in
    use. A failure is logged, leaving the run with the model it has, and a refit that fails is tried again only once
    the interval has passed. A wait for the process is abandoned once the caller gives up (an interrupt, the time
    limit, or a failed run), ending the process.
    """

    def __init__(self, path: Path, config: Config, versions: Versions) -> None:
        """Refit from the given state database, with the given configuration, the runs of the given CPU and tools.

        The run's own model is taken to have just been fitted.
        """
        self._path: Path = path
        self._config: Config = config
        self._versions: Versions = versions
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None
        self._refitted_at: float = time.monotonic()

        # Whether the process has fitted a model to assess with, and whether that failed since the last refit, so that
        # it isn't tried again at every refill.
        self._fitted: bool = False
        self._fit_failed: bool = False

    def refit_if_due(self, give_up: Callable[[], bool]) -> FactoringModel | None:
        """Refit the model if it hasn't been for REFIT_INTERVAL, waiting for it unless the caller gives up.

        Until then, the process fits a model of its own to assess with, if it has none.

        Returns:
            FactoringModel | None: The model refitted, or None if none was due or the refit failed.
        """
        now = time.monotonic()

        if now - self._refitted_at < REFIT_INTERVAL:
            self._fit_kept(give_up)
            return None

        self._refitted_at = now
        self._fit_failed = False

        try:
            data = self._run(give_up, refit_pickled, self._path, self._config, self._versions)
            model = cast("FactoringModel", pickle.loads(data))  # ruff: ignore[suspicious-pickle-usage] (Pickled by the run's helper process)
        except Interrupted:
            return None
        except Exception as e:  # ruff: ignore[catch-exception-or-base-exception] (Whatever fails, the run goes on with its model)
            logger.warning("Unable to refit the model, so the one in use is kept: {}", e)
            return None

        self._fitted = True
        logger.debug("Refitted the model in {:.2f}s", time.monotonic() - now)

        return model

    def _fit_kept(self, give_up: Callable[[], bool]) -> None:
        """Have the process fit a model of its own to assess with, if it has none."""
        if self._fitted or self._fit_failed:
            return

        try:
            self._run(give_up, fit_kept, self._path, self._config, self._versions)
        except Interrupted:
            return
        except Exception as e:  # ruff: ignore[catch-exception-or-base-exception] (Whatever fails, the run goes on, without exploring)
            logger.warning("Unable to fit the model to assess with, so the numbers fetched won't explore: {}", e)
            self._fit_failed = True
            return

        self._fitted = True

    def assess(self, sizes: Collection[int], give_up: Callable[[], bool]) -> Assessment | None:
        """Assess a refill's sizes with the model the process last fitted, waiting for it unless the caller gives up.

        Returns:
            Assessment | None: The assessment, or None if nothing is explored, the process has no model, or the
                assessment failed or was given up.
        """
        if not self._fitted:
            return None

        try:
            data = self._run(give_up, assess_pickled, self._config, list(sizes))
            return None if data is None else cast("Assessment", pickle.loads(data))  # ruff: ignore[suspicious-pickle-usage] (Pickled by the run's helper process)
        except Interrupted:
            return None
        except Exception as e:  # ruff: ignore[catch-exception-or-base-exception] (Whatever fails, the run goes on, without exploring)
            logger.warning("Not exploring the costs of the numbers fetched, as they couldn't be assessed: {}", e)
            return None

    def _run[**P, R](
        self, give_up: Callable[[], bool], function: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Run a function in the helper process, starting it if need be, and wait for its result.

        A process that was lost, or whose work was given up, is started afresh next time, needing a model again.

        Returns:
            R: The function's result.

        Raises:
            BrokenProcessPool: If the process was lost.
            Interrupted: If the caller gave up while it worked, ending the process.
        """
        try:
            if self._executor is None:
                self._executor = helper_pool()

            return self._wait(self._executor.submit(function, *args, **kwargs), give_up)
        except BrokenProcessPool, Interrupted:
            self._end()
            raise

    @staticmethod
    def _wait[R](future: concurrent.futures.Future[R], give_up: Callable[[], bool]) -> R:
        """Wait for the process's result, checking now and then whether the caller gives up.

        Returns:
            R: The result.

        Raises:
            Interrupted: If the caller gave up first.
        """
        # Waited for apart from its result, so that a TimeoutError the function raises isn't taken for the wait's.
        while not concurrent.futures.wait([future], timeout=POLL_INTERVAL).done:
            if give_up():
                raise Interrupted

        return future.result()

    def _end(self) -> None:
        """End the process at once, if it was started, so that the next call starts it afresh."""
        if self._executor is not None:
            self._executor.terminate_workers()
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

        self._fitted = False

    def close(self) -> None:
        """End the process, if it was started, abandoning any work it has."""
        self._end()
