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
from pydantic import BaseModel, NonNegativeInt, ValidationError

from factortool.batch import BatchMeasurement, save_measurements


class ToolState(BaseModel):
    """The tool failure streaks file."""

    streaks: dict[str, NonNegativeInt] = {}


class BatchState(BaseModel):
    """The batch state file."""

    measurements: list[BatchMeasurement]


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
    """
    save_measurements(db, BatchState.model_validate_json(data).measurements)


class _UnreadableFileError(Exception):
    """Raised when a state file can't be understood, or holds state the database can't."""


def _import_file(
    database: StateDatabase, path: Path, description: str, importer: Callable[[Connection, bytes], None]
) -> None:
    """Import one state file and delete it, discarding a file that can't be understood.

    The file is deleted only once the import is committed, so that it is never lost. If deleting it fails, the next run
    imports it again, which replaces what it imported the first time. A file that can't be understood, or that breaks
    one of the database's constraints, is discarded whole, as importing it would fail on every run.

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
    _import_file(database, config.tool_state_path, "tool state", _import_tool_state)
    _import_file(database, config.batch_state_path, "batch state", _import_batch_state)
