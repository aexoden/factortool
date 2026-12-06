# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Persistence for composites assigned but not yet finished."""

from __future__ import annotations

import json
import threading
import time

from typing import TYPE_CHECKING, ClassVar, cast

if TYPE_CHECKING:
    from collections.abc import Iterable
    from sqlite3 import Connection

    from factortool.database import StateDatabase
    from factortool.progress import PretestMethod

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from factortool.constants import MIN_FACTORABLE
from factortool.database import decode_factors, encode_factors
from factortool.progress import CompositeProgress, EcmWork
from factortool.util import format_count


def assignment_expired(expires_at: float) -> bool:
    """Whether an assignment has expired.

    Returns:
        bool: True if the assignment has expired.
    """
    return expires_at <= time.time()


class Assignment(BaseModel):
    """An assignment of a composite number, with any factors found so far and the work done on its composites."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    n: int = Field(ge=MIN_FACTORABLE)
    expires_at: float
    factors: tuple[int, ...] = ()
    progress: tuple[CompositeProgress, ...] = ()


def insert_assignment(db: Connection, backend: str, assignment: Assignment) -> None:
    """Store an assignment for a backend with its factors and progress, replacing any stored for the same number."""
    _ = db.execute("DELETE FROM assignments WHERE backend = ? AND n = ?", (backend, str(assignment.n)))
    assignment_id = db.execute(
        "INSERT INTO assignments (backend, n, expires_at) VALUES (?, ?, ?)",
        (backend, str(assignment.n), assignment.expires_at),
    ).lastrowid
    _ = db.executemany(
        "INSERT INTO assignment_factors (assignment_id, factor, multiplicity) VALUES (?, ?, ?)",
        [(assignment_id, factor, multiplicity) for factor, multiplicity in encode_factors(assignment.factors)],
    )

    for progress in assignment.progress:
        progress_id = db.execute(
            "INSERT INTO composite_progress (assignment_id, n, depth_weights, reported_t_level) VALUES (?, ?, ?, ?)",
            (
                assignment_id,
                str(progress.n),
                None if progress.depth_weights is None else json.dumps(progress.depth_weights),
                progress.reported_t_level,
            ),
        ).lastrowid
        _ = db.executemany(
            "INSERT INTO completed_pretests (progress_id, method) VALUES (?, ?)",
            [(progress_id, method) for method in sorted(progress.completed)],
        )
        _ = db.executemany(
            "INSERT INTO ecm_work (progress_id, position, b1, b2, curves, stage1_engine, stage2_engine) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (progress_id, position, x.b1, x.b2, x.curves, x.stage1_engine, x.stage2_engine)
                for position, x in enumerate(progress.ecm_work)
            ],
        )


def _read_progress(db: Connection, assignment_id: int) -> tuple[CompositeProgress, ...]:
    """Read the progress stored for an assignment's composites.

    Returns:
        tuple[CompositeProgress, ...]: The progress of each composite with any, smallest first.
    """
    rows = cast(
        "list[tuple[int, str, str | None, float | None]]",
        db.execute(
            "SELECT id, n, depth_weights, reported_t_level FROM composite_progress WHERE assignment_id = ?",
            (assignment_id,),
        ).fetchall(),
    )
    progress: list[CompositeProgress] = []

    for progress_id, n, depth_weights, reported_t_level in rows:
        completed = cast(
            "list[tuple[PretestMethod]]",
            db.execute("SELECT method FROM completed_pretests WHERE progress_id = ?", (progress_id,)).fetchall(),
        )
        work = cast(
            "list[tuple[int, int | None, int, str | None, str | None]]",
            db.execute(
                "SELECT b1, b2, curves, stage1_engine, stage2_engine FROM ecm_work WHERE progress_id = ? "
                "ORDER BY position",
                (progress_id,),
            ).fetchall(),
        )
        progress.append(
            CompositeProgress(
                n=int(n),
                completed=frozenset(method for (method,) in completed),
                ecm_work=tuple(
                    EcmWork(b1=b1, b2=b2, curves=curves, stage1_engine=stage1, stage2_engine=stage2)
                    for b1, b2, curves, stage1, stage2 in work
                ),
                depth_weights=None if depth_weights is None else tuple(cast("list[float]", json.loads(depth_weights))),
                reported_t_level=reported_t_level,
            )
        )

    return tuple(sorted(progress, key=lambda x: x.n))


def read_assignments(db: Connection, backend: str) -> list[Assignment]:
    """Read the assignments stored for a backend.

    Returns:
        list[Assignment]: The assignments, expired ones included, smallest composite first.
    """
    rows = cast(
        "list[tuple[int, str, float]]",
        db.execute("SELECT id, n, expires_at FROM assignments WHERE backend = ?", (backend,)).fetchall(),
    )
    assignments: list[Assignment] = []

    for assignment_id, n, expires_at in rows:
        factors = cast(
            "list[tuple[str, int]]",
            db.execute(
                "SELECT factor, multiplicity FROM assignment_factors WHERE assignment_id = ?", (assignment_id,)
            ).fetchall(),
        )
        assignments.append(
            Assignment(
                n=int(n),
                expires_at=expires_at,
                factors=tuple(decode_factors(factors)),
                progress=_read_progress(db, assignment_id),
            )
        )

    return sorted(assignments, key=lambda x: x.n)


class AssignmentStore:
    """Tracks composites assigned to this client that are not yet finished.

    Every change is stored as it is made. Other backends' assignments are kept but never returned.
    """

    def __init__(self, database: StateDatabase, backend_name: str) -> None:
        """Initialize the assignment store."""
        self._database: StateDatabase = database
        self._backend_name: str = backend_name
        self._lock: threading.Lock = threading.Lock()
        self._assignments: dict[int, Assignment] = {}
        self._write_failed: bool = False

        # Whether the database may not match the tracked assignments, after a failed write.
        self._needs_rewrite: bool = False

    def load(self) -> list[Assignment]:
        """Read the assignments retained by a previous run, discarding any that have expired, and track the rest.

        Expired assignments of other backends are discarded too.

        Returns:
            list[Assignment]: The assignments retained by a previous run, smallest composite first.

        Raises:
            DatabaseError: If the assignments cannot be read.
        """
        with self._database.transaction() as db:
            assignments = read_assignments(db, self._backend_name)
            expired = [x for x in assignments if assignment_expired(x.expires_at)]

            # Every backend's expired assignments are removed, as another backend's may never be loaded again.
            _ = db.execute("DELETE FROM assignments WHERE expires_at <= ?", (time.time(),))

        if expired:
            logger.warning("Discarding {} with an expired assignment", format_count(len(expired), "composite"))

        pending = [x for x in assignments if not assignment_expired(x.expires_at)]

        with self._lock:
            self._assignments = {x.n: x for x in pending}

        return pending

    def record(self, assignments: Iterable[Assignment]) -> None:
        """Track new assignments or the latest progress on existing ones, storing those that changed."""
        with self._lock:
            changed: list[Assignment] = []

            for assignment in assignments:
                if self._assignments.get(assignment.n) != assignment:
                    self._assignments[assignment.n] = assignment
                    changed.append(assignment)

            if changed:
                self._write_logged(changed, [])

    def release(self, composites: Iterable[int]) -> None:
        """Stop tracking the given composites, removing any that were tracked."""
        with self._lock:
            released = [n for n in set(composites) if self._assignments.pop(n, None) is not None]

            if released:
                self._write_logged([], released)

    def close(self) -> None:
        """Store the assignments that have not yet expired, removing the rest.

        Raises:
            DatabaseError: If the assignments cannot be stored.
        """
        with self._lock:
            self._assignments = {n: x for n, x in self._assignments.items() if not assignment_expired(x.expires_at)}

            with self._database.transaction() as db:
                self._rewrite(db)

            self._needs_rewrite = False
            pending = len(self._assignments)

        if pending:
            logger.info("Saved {} for the next run", format_count(pending, "unfinished composite"))

    def _write_logged(self, changed: list[Assignment], released: list[int]) -> None:
        """Store changed assignments and remove released ones, logging the first failure instead of raising it.

        After a failure, the next write stores every tracked assignment instead, as does closing the store. Requires
        the lock.
        """
        try:
            with self._database.transaction() as db:
                self._write(db, changed, released)
        except OSError as e:
            self._needs_rewrite = True

            if not self._write_failed:
                logger.error("Failed to record assignments in {}: {}", self._database.path, e)
                self._write_failed = True
        else:
            self._needs_rewrite = False

    def _write(self, db: Connection, changed: list[Assignment], released: list[int]) -> None:
        """Store changed assignments and remove released ones, or all of them after a failure. Requires the lock."""
        if self._needs_rewrite:
            self._rewrite(db)
            return

        for assignment in changed:
            insert_assignment(db, self._backend_name, assignment)

        _ = db.executemany(
            "DELETE FROM assignments WHERE backend = ? AND n = ?", [(self._backend_name, str(n)) for n in released]
        )

    def _rewrite(self, db: Connection) -> None:
        """Replace the stored assignments for this backend with the ones tracked. Requires the lock."""
        _ = db.execute("DELETE FROM assignments WHERE backend = ?", (self._backend_name,))

        for assignment in self._assignments.values():
            insert_assignment(db, self._backend_name, assignment)
