# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Keeping the state database to what is read again, so that it doesn't grow without bound.

A run records every step it runs on every composite, hundreds of thousands a day on small numbers, and the model reads
them all whenever it is fitted, though it gains little from more than a few hundred runs of a step at a size. Only the
latest are kept, as the costs fitted from them then follow any change in the machine. Tuning's runs are all kept, as
they are few, made on purpose, and each measures what production may never run. The numbers a session takes on are
kept only while its dashboard may show them.

What to delete is worked out without holding the database's write lock, and deleted a few at a time, so that a
deletion, even the first after upgrading, which deletes most of the database, never holds up another writer for long:
the run's own threads, or tune running beside it, which give up on a lock held for BUSY_TIMEOUT.
"""

from __future__ import annotations

import sys
import time

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import sqlite3

    from collections.abc import Callable

    from factortool.database import StateDatabase

from loguru import logger

from factortool.constants import DASHBOARD_RECENT
from factortool.costs import (
    CONTENDED_MIN_TIME,
    CONTENDED_SERIAL_SHARE,
    CONTENDED_SHARE,
    LEGACY_ECM_STARTUP_B1,
    STOPS_ON_FACTOR,
    UNCHECKED_CPU_TIME,
    YAFU_METHODS,
)
from factortool.explore import TROUBLE_RUNS
from factortool.pretesting import MAX_OUTCOMES, OUTCOME_COMPOSITES

# The production runs kept of each step at each size, the latest, for each CPU, version of the tool the step runs,
# threads, parameters and engines, of those costed and the others apart.
KEPT_RUNS = 1000

# The seconds before the latest run after which a CPU and tool version not run since is taken to have been replaced,
# its production runs being deleted but for what the outcomes and trouble read. They are counted from the latest run
# rather than the time, so that a break from running factortool doesn't delete the runs it would go on with.
RETIRED_AFTER = 30 * 24 * 3600.0

# The runs deleted in each transaction, few enough that the lock is held for moments, even by the helper process that
# deletes them at each refit, at the lowest priority.
DELETED_AT_ONCE = 1000

# The runs to delete from which the deletion is logged as it starts, as one of a database's worth, as the first after
# upgrading is, takes long enough to explain.
MANY_RUNS = 100_000

# The share of the database's pages that are free, once what was deleted is, above which it is compacted.
COMPACT_SHARE = 0.5

# The composites in hand: the numbers the running session hasn't ended, and the composites of assignments kept to
# resume.
_IN_HAND = "SELECT n FROM session_numbers WHERE outcome IS NULL UNION SELECT n FROM composite_progress"

# Whether a run is one whose cost is fitted (costs.load_cost_runs, costs.usable_runs): one that finished without
# stopping early on a factor, wasn't contended (costs.contended) and wasn't rescued, and of ECM, one of the bounds and
# curves costed. Trial factoring's CPU time can't show contention.
_USABLE = (
    "(runs.outcome IN ('split', 'no_factor') AND runs.rescue = 0 AND runs.wall_time > 0 "
    f"AND NOT (runs.outcome = 'split' AND runs.method IN ({', '.join(repr(x) for x in sorted(STOPS_ON_FACTOR))})) "
    f"AND (runs.method != 'ecm' OR (runs.ecm_b1 IS NOT NULL AND runs.ecm_b1 != {LEGACY_ECM_STARTUP_B1!r} "
    "AND runs.ecm_curves > 0)) "
    "AND NOT (runs.cpu_time IS NOT NULL "
    f"AND runs.method NOT IN ({', '.join(repr(x) for x in sorted(UNCHECKED_CPU_TIME))}) "
    f"AND runs.wall_time >= {CONTENDED_MIN_TIME!r} "
    f"AND runs.cpu_time < {CONTENDED_SHARE!r} * runs.wall_time * runs.threads "
    f"/ (1 + {CONTENDED_SERIAL_SHARE!r} * (runs.threads - 1))))"
)

# The tool whose version a run's cost depends on: YAFU's for its methods, CADO-NFS's for its own, and none otherwise,
# a run of which is taken as current as long as its CPU is.
_TOOL_VERSION = (
    f"CASE WHEN runs.method IN ({', '.join(repr(x) for x in sorted(YAFU_METHODS))}) THEN 'yafu ' || "
    "COALESCE(sessions.yafu_version, '') WHEN runs.method = 'nfs_cado' THEN 'cado ' || "
    "COALESCE(sessions.cado_nfs_version, '') END"
)

# The composites of the latest KEPT_RUNS production runs of each step at each size on each CPU with each version of
# its tool, as prune_runs keeps them, but those of a CPU and tool not run for RETIRED_AFTER before the latest run.
_KEPT_LATEST = (
    "INSERT OR IGNORE INTO kept_composites SELECT n FROM (SELECT runs.n, runs.tuning, row_number() OVER ("  # ruff: ignore[suspicious-sql-string-construction] (Only constants are interpolated)
    f"PARTITION BY sessions.cpu_model, {_TOOL_VERSION}, runs.tuning, runs.method, runs.ecm_b1, runs.digits, "
    "runs.threads, runs.parameter_set, runs.ecm_stage1_engine, runs.ecm_stage2_engine, "
    f"{_USABLE} ORDER BY runs.id DESC) AS rank, CASE WHEN {_TOOL_VERSION} IS NULL THEN MAX(runs.started_at) OVER "
    f"(PARTITION BY sessions.cpu_model) ELSE MAX(runs.started_at) OVER (PARTITION BY sessions.cpu_model, "
    f"{_TOOL_VERSION}) END AS last_run FROM runs JOIN sessions ON sessions.id = runs.session_id) "
    "WHERE tuning = 0 AND rank <= ? AND last_run >= (SELECT MAX(started_at) FROM runs) - ?"
)

# The composites of each final method's latest production runs on each CPU, which are read for trouble
# (explore.load_troubled) whatever the tools.
_KEPT_FOR_TROUBLE = (
    "INSERT OR IGNORE INTO kept_composites SELECT n FROM (SELECT runs.n, row_number() OVER (PARTITION BY "
    "sessions.cpu_model, runs.method ORDER BY runs.id DESC) AS rank FROM runs "
    "JOIN sessions ON sessions.id = runs.session_id WHERE runs.tuning = 0 "
    "AND +runs.method IN ('siqs', 'nfs_yafu', 'nfs_cado')) WHERE rank <= ?"
)


def prune_runs(database: StateDatabase, stop: Callable[[], bool] = lambda: False) -> int:
    """Delete the production runs of every composite none of whose runs the model still reads.

    A composite's runs are kept if any of them is among the latest KEPT_RUNS production runs of its step (its method
    and ECM's B1) at its size, on its CPU with its version of the tool the step runs, threads, parameters and ECM's
    engines, of those whose costs are fitted and of the others apart, so that a stretch of failed, contended or early
    stopped runs leaves the costs their runs; if it is among each final method's latest TROUBLE_RUNS on its CPU, read
    for trouble (explore.load_troubled); if its outcome is fitted for a backend (pretesting.load_outcomes); or if it is
    still in hand. The runs of a CPU and tool version not run for RETIRED_AFTER, as once replaced, are kept only for
    the last three. A composite's runs are deleted together, so that what is read of one is all the work it had: a
    composite whose run that left it out of the outcomes was deleted could otherwise be read as an ordinary one, and
    one in hand whose first runs were deleted would be read as having had only its later ones. The latest run is never
    deleted, so that its id isn't reused, as the dashboard and tune read the runs past the last they read.

    Only the runs recorded by the time what to keep was worked out are deleted, as the composites of later ones may
    have been taken on since. A deletion stopped (stop) between transactions leaves the rest for the next. The
    pretesting a backend reported of a composite that has no runs left and isn't in hand is deleted too, as nothing
    reads it.

    Returns:
        int: The runs deleted.

    Raises:
        DatabaseError: If the database cannot be read or written.
    """
    try:
        with database.transaction(write=False) as db:
            _plan_deletion(db)
            (count,) = cast("tuple[int]", db.execute("SELECT COUNT(*) FROM temp.doomed_runs").fetchone())

        if count >= MANY_RUNS:
            logger.info("Deleting {} old runs from the state database {}", count, database.path)

        last: int | None = sys.maxsize
        deleted = 0

        while last is not None and not stop():
            last, count = _delete_before(database, last)
            deleted += count

        with database.transaction() as db:
            _ = db.execute(
                "DELETE FROM reported_pretests WHERE n NOT IN (SELECT n FROM runs) "  # ruff: ignore[suspicious-sql-string-construction] (Only a constant is interpolated)
                f"AND n NOT IN (SELECT n FROM temp.kept_composites) AND n NOT IN ({_IN_HAND})"
            )
    finally:
        with database.transaction(write=False) as db:
            _ = db.execute("DROP TABLE IF EXISTS temp.kept_composites")
            _ = db.execute("DROP TABLE IF EXISTS temp.doomed_runs")

    return deleted


def _delete_before(database: StateDatabase, last: int) -> tuple[int | None, int]:
    """Delete up to DELETED_AT_ONCE of the runs to delete (temp.doomed_runs) before the given id, in one transaction.

    The latest are deleted first, so that a deletion stopped partway leaves a composite its earliest runs, by which the
    outcomes tell it as old (pretesting.load_outcomes), rather than only its later ones.

    Returns:
        tuple[int | None, int]: The id of the earliest run deleted, or None if none were left, and the runs deleted.

    Raises:
        DatabaseError: If the database cannot be written.
    """
    with database.transaction() as db:
        (end,) = cast(
            "tuple[int | None]",
            db.execute(
                "SELECT MIN(id) FROM (SELECT id FROM temp.doomed_runs WHERE id < ? ORDER BY id DESC LIMIT ?)",
                (last, DELETED_AT_ONCE),
            ).fetchone(),
        )

        if end is None:
            return None, 0

        return end, db.execute(
            "DELETE FROM runs WHERE id IN (SELECT id FROM temp.doomed_runs WHERE id >= ? AND id < ?)", (end, last)
        ).rowcount


def _plan_deletion(db: sqlite3.Connection) -> None:
    """Note the composites kept (temp.kept_composites) and the runs to delete (temp.doomed_runs), as prune_runs gives.

    Only temporary tables are written, which takes no lock on the database itself.
    """
    _ = db.execute("DROP TABLE IF EXISTS temp.kept_composites")
    _ = db.execute("DROP TABLE IF EXISTS temp.doomed_runs")
    _ = db.execute("CREATE TEMP TABLE kept_composites (n TEXT PRIMARY KEY) WITHOUT ROWID")
    _ = db.execute(_KEPT_LATEST, (KEPT_RUNS, RETIRED_AFTER))
    _ = db.execute(_KEPT_FOR_TROUBLE, (TROUBLE_RUNS,))
    backends = cast("list[tuple[str]]", db.execute("SELECT DISTINCT backend FROM sessions").fetchall())

    for (backend,) in backends:
        _ = db.execute(
            f"{OUTCOME_COMPOSITES}INSERT OR IGNORE INTO kept_composites SELECT n FROM recent",  # ruff: ignore[suspicious-sql-string-construction] (Only a constant is interpolated)
            (backend, MAX_OUTCOMES),
        )

    _ = db.execute(f"INSERT OR IGNORE INTO kept_composites {_IN_HAND}")
    _ = db.execute("CREATE TEMP TABLE doomed_runs (id INTEGER PRIMARY KEY)")
    _ = db.execute(
        "INSERT INTO doomed_runs SELECT id FROM runs WHERE tuning = 0 "
        "AND n NOT IN (SELECT n FROM temp.kept_composites) AND id < (SELECT MAX(id) FROM runs)"
    )


def prune_session_numbers(database: StateDatabase, session_id: int) -> int:
    """Delete the numbers recorded of every session but the given one, as only a session's own dashboard reads them.

    Returns:
        int: The numbers deleted.

    Raises:
        DatabaseError: If the database cannot be read or written.
    """
    with database.transaction() as db:
        return db.execute("DELETE FROM session_numbers WHERE session_id != ?", (session_id,)).rowcount


def prune_factored_numbers(database: StateDatabase, now: float) -> int:
    """Delete the numbers factored before the time a dashboard counts recent figures from (DASHBOARD_RECENT).

    The dashboard counts the numbers factored as those taken on that are neither in hand nor ended otherwise
    (dashboard.StateReader), so only those it counts as recent need be kept. The latest number taken on is kept, so
    that the next is written with a later id, as the dashboard counts the numbers written past the last it read.

    Returns:
        int: The numbers deleted.

    Raises:
        DatabaseError: If the database cannot be read or written.
    """
    with database.transaction() as db:
        return db.execute(
            "DELETE FROM session_numbers WHERE outcome = 'factored' AND ended_at < ? "
            "AND id < (SELECT MAX(id) FROM session_numbers)",
            (now - DASHBOARD_RECENT,),
        ).rowcount


def tidy_state(database: StateDatabase, session_id: int, stop: Callable[[], bool] = lambda: False) -> None:
    """Delete what a session starting no longer needs, compacting the database if much was.

    Each step is tried even if another fails, which is logged, as the session can go on without. Once stopped (stop),
    the old runs left are left for the next session, and the database isn't compacted.
    """
    start = time.monotonic()
    runs = _attempt(database, "delete the old runs", lambda: prune_runs(database, stop))
    numbers = _attempt(
        database, "delete the numbers of ended sessions", lambda: prune_session_numbers(database, session_id)
    )
    logger.debug(
        "Deleted {} old runs and {} numbers of ended sessions in {:.2f}s", runs, numbers, time.monotonic() - start
    )

    if stop() or (free := _attempt(database, "read the free space", database.free_share)) is None:
        return

    if free <= COMPACT_SHARE:
        return

    logger.info("Compacting the state database {}", database.path)
    start = time.monotonic()

    if _attempt(database, "compact", lambda: _compact(database)):
        logger.debug("Compacted the state database in {:.2f}s", time.monotonic() - start)


def _compact(database: StateDatabase) -> bool:
    """Compact the database (StateDatabase.vacuum).

    Returns:
        bool: True, once compacted.

    Raises:
        DatabaseError: If the database cannot be compacted.
    """
    database.vacuum()

    return True


def _attempt[T](database: StateDatabase, description: str, step: Callable[[], T]) -> T | None:
    """Run a step of tidying, logging a failure.

    Returns:
        T | None: The step's result, or None if it failed.
    """
    try:
        return step()
    except OSError as e:
        logger.warning("Unable to {} in the state database {}: {}", description, database.path, e)
        return None
