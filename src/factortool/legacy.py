# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Import of the state files written before the state database, each deleted once its contents are in the database.

The statistics file is not imported, as it holds totals rather than runs, and is still read and written where it is.
"""

from __future__ import annotations

import sqlite3

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from sqlite3 import Connection

    from factortool.config import Config
    from factortool.database import StateDatabase

from loguru import logger
from pydantic import BaseModel, Field, NonNegativeInt, ValidationError

from factortool.assignments import Assignment, insert_assignment
from factortool.batch import BatchMeasurement, save_measurements
from factortool.constants import ECM_MAX_LEVEL, MIN_FACTORABLE
from factortool.progress import CompositeProgress, PretestMethod, schedule_work
from factortool.submissions import Submission, insert_submission, set_rate_limit
from factortool.util import format_count


class ToolState(BaseModel):
    """The tool failure streaks file."""

    streaks: dict[str, NonNegativeInt] = {}


class _OutdatedFileError(Exception):
    """Raised when a state file was written in a format that holds nothing worth carrying over, saying why."""


class SingleRateBatchState(BaseModel):
    """The batch state file of 0.1.0 and the development versions after it, which measured a single rate."""

    last_update: float
    items_per_second: float


class BatchState(BaseModel):
    """The batch state file."""

    measurements: list[BatchMeasurement]


class LegacyProgress(BaseModel):
    """The progress on a composite as the assignment state file recorded it, with ECM as the last level run."""

    n: int = Field(ge=MIN_FACTORABLE)
    completed: frozenset[PretestMethod] = frozenset()
    ecm_level: int = Field(default=0, ge=0, le=ECM_MAX_LEVEL)

    def migrated(self) -> CompositeProgress:
        """The progress as it is now recorded, taking each ECM level run as the current schedule's curves at its B1.

        Returns:
            CompositeProgress: The progress.
        """
        return CompositeProgress(n=self.n, completed=self.completed, ecm_work=schedule_work(self.ecm_level))


class LegacyAssignment(BaseModel):
    """An assignment as the assignment state file recorded it."""

    n: int = Field(ge=MIN_FACTORABLE)
    expires_at: float
    factors: tuple[int, ...] = ()
    progress: tuple[LegacyProgress, ...] = ()


class AssignmentState(BaseModel):
    """The assignment state file."""

    last_update: float
    backend: str
    assignments: list[LegacyAssignment] = []


def _import_assignments(db: Connection, data: bytes) -> None:
    """Import the assignments, expired ones included, which the backend discards when it loads them.

    Raises:
        ValidationError: If the file isn't valid.
    """
    state = AssignmentState.model_validate_json(data)

    for x in state.assignments:
        assignment = Assignment(
            n=x.n, expires_at=x.expires_at, factors=x.factors, progress=tuple(p.migrated() for p in x.progress)
        )
        insert_assignment(db, state.backend, assignment)


class JournalRecord(BaseModel):
    """A line of the pending submissions journal, which queues a submission, resolves one or notes a rate limit."""

    backend: str
    submission: Submission | None = None
    resolved: Submission | None = None
    rate_limited_until: float | None = None


def _import_submissions(db: Connection, data: bytes) -> None:
    """Import the pending submissions and rate limits, replaying the journal's records in order.

    A line that can't be understood, as a run killed while writing it can leave, is skipped.
    """
    pending: dict[tuple[str, int], Submission] = {}
    rate_limits: dict[str, float] = {}
    unreadable = 0

    for line in data.splitlines():
        try:
            record = JournalRecord.model_validate_json(line)
        except ValidationError:
            unreadable += 1
            continue

        if record.submission is not None:
            _ = pending.pop((record.backend, record.submission.n), None)
            pending[record.backend, record.submission.n] = record.submission

        if record.resolved is not None and pending.get((record.backend, record.resolved.n)) == record.resolved:
            del pending[record.backend, record.resolved.n]

        if record.rate_limited_until is not None:
            rate_limits[record.backend] = record.rate_limited_until

    if unreadable > 0:
        logger.warning("Ignoring {} in the pending submissions", format_count(unreadable, "unreadable line"))

    for (backend, _), submission in pending.items():
        insert_submission(db, backend, submission)

    for backend, rate_limited_until in rate_limits.items():
        set_rate_limit(db, backend, rate_limited_until)


def _import_tool_state(db: Connection, data: bytes) -> None:
    """Import the tool failure streaks.

    Raises:
        ValidationError: If the file isn't valid.
    """
    streaks = ToolState.model_validate_json(data).streaks
    _ = db.executemany(
        "INSERT OR REPLACE INTO tool_failure_streaks (method, streak) VALUES (?, ?)",
        [(method, streak) for method, streak in streaks.items() if streak > 0],
    )


def _import_batch_state(db: Connection, data: bytes) -> None:
    """Import the batch measurements.

    Raises:
        ValidationError: If the file isn't valid.
        _OutdatedFileError: If the file measured a single rate, which doesn't carry over.
    """
    try:
        measurements = BatchState.model_validate_json(data).measurements
    except ValidationError:
        try:
            _ = SingleRateBatchState.model_validate_json(data)
        except ValidationError:
            pass
        else:
            msg = (
                "it is from an earlier version that measured a single rate for every selection of work, which doesn't "
                "carry over, so batch sizes will be measured afresh"
            )
            raise _OutdatedFileError(msg) from None

        raise

    save_measurements(db, measurements)


class _UnreadableFileError(Exception):
    """Raised when a state file can't be understood, or holds state the database can't."""


def _import_file(
    database: StateDatabase, path: Path, description: str, importer: Callable[[Connection, bytes], None]
) -> None:
    """Import one state file and delete it, discarding a file that can't be understood.

    The file is deleted only once the import is committed, so that it is never lost. If deleting it fails, the next run
    imports it again, which replaces what it imported the first time. A file that can't be understood, or that breaks
    one of the database's constraints, is discarded whole with a warning, as importing it would fail on every run. A
    file in an earlier format that holds nothing worth carrying over is removed, saying why.

    Raises:
        OSError: If the file cannot be read or deleted, or the database cannot be written.
    """
    if not path.exists():
        return

    data = path.read_bytes()

    def run_importer(db: Connection) -> None:
        try:
            importer(db, data)
        except (ValidationError, sqlite3.IntegrityError) as e:
            # Raising an error that isn't the database's rolls the transaction back without reporting a failure to
            # write it.
            raise _UnreadableFileError(str(e)) from e

    try:
        with database.transaction() as db:
            run_importer(db)
    except _OutdatedFileError as e:
        path.unlink()
        logger.info("Removed the {} at {}: {}", description, path, e)
        return
    except _UnreadableFileError as e:
        logger.warning("Discarding unreadable {} at {}: {}", description, path, e)
        path.unlink()
        return

    path.unlink()

    logger.info("Moved the {} from {} into {}", description, path, database.path)


def import_legacy_state(database: StateDatabase, config: Config) -> None:
    """Import every state file a previous version left in the state directory.

    Raises:
        OSError: If a file cannot be read or deleted, or the database cannot be written.
    """
    _import_file(database, config.assignment_state_path, "assignments", _import_assignments)
    _import_file(database, config.pending_submissions_path, "pending submissions", _import_submissions)
    _import_file(database, config.tool_state_path, "tool state", _import_tool_state)
    _import_file(database, config.batch_state_path, "batch state", _import_batch_state)
