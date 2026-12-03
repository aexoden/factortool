# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Adaptive batch size controller for factorization tasks."""

from __future__ import annotations

import math
import time

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable
    from sqlite3 import Connection

    from factortool.database import StateDatabase

from loguru import logger
from pydantic import BaseModel

# The fraction of the measured numbers and seconds forgotten per second, so the throughput follows changes in the work.
BATCH_DECAY_RATE = 2 / 1800

# Seconds after which a throughput that has not been updated is discarded.
BATCH_RESET_AGE = 7200

# How many times the largest batch measured so far (in numbers factored) the next batch may be. A first measurement
# can be far off (a number with a small factor finishes much faster than the rest), and too large a batch costs much
# more than too small a one, so the batch size grows step by step while the measurement improves.
BATCH_MAX_GROWTH = 2


class BatchKey(BaseModel):
    """The work selection a measured throughput applies to."""

    backend: str = "factordb"
    factoring_mode: str
    max_threads: int
    min_digits: int
    max_digits: int | None = None
    skip_count: int = 0
    sequential: bool = False


class BatchMeasurement(BaseModel):
    """The throughput measured for one work selection.

    The throughput is the ratio of the numbers factored to the seconds spent, both decayed by BATCH_DECAY_RATE, so every
    number factored counts the same, whichever batch it was in.
    """

    key: BatchKey
    last_update: float
    numbers: float
    seconds: float
    largest_batch: int

    @property
    def items_per_second(self) -> float:
        """Numbers factored per second."""
        return self.numbers / self.seconds if self.seconds > 0 else 0.0


def load_measurements(db: Connection) -> list[BatchMeasurement]:
    """Read every stored batch measurement.

    Returns:
        list[BatchMeasurement]: The measurements.
    """
    rows = cast(
        "list[tuple[str, str, int, int, int, int, int, float, float, float, int]]",
        db.execute(
            "SELECT backend, factoring_mode, max_threads, min_digits, max_digits, skip_count, sequential, "
            "last_update, numbers, seconds, largest_batch FROM batch_measurements"
        ).fetchall(),
    )

    return [
        BatchMeasurement(
            key=BatchKey(
                backend=backend,
                factoring_mode=factoring_mode,
                max_threads=max_threads,
                min_digits=min_digits,
                max_digits=max_digits or None,
                skip_count=skip_count,
                sequential=bool(sequential),
            ),
            last_update=last_update,
            numbers=numbers,
            seconds=seconds,
            largest_batch=largest_batch,
        )
        for (
            backend,
            factoring_mode,
            max_threads,
            min_digits,
            max_digits,
            skip_count,
            sequential,
            last_update,
            numbers,
            seconds,
            largest_batch,
        ) in rows
    ]


def save_measurements(db: Connection, measurements: Iterable[BatchMeasurement]) -> None:
    """Store batch measurements, replacing any for the same selection."""
    _ = db.executemany(
        "INSERT OR REPLACE INTO batch_measurements (backend, factoring_mode, "
        "max_threads, min_digits, max_digits, skip_count, sequential, last_update, numbers, seconds, largest_batch) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                m.key.backend,
                m.key.factoring_mode,
                m.key.max_threads,
                m.key.min_digits,
                m.key.max_digits or 0,
                m.key.skip_count,
                int(m.key.sequential),
                m.last_update,
                m.numbers,
                m.seconds,
                m.largest_batch,
            )
            for m in measurements
        ],
    )


class BatchController:
    """Controller for adaptive batch sizing.

    A throughput is kept for each work selection, so a run with a different selection leaves the others' throughputs
    alone. One that has not been updated for BATCH_RESET_AGE seconds is discarded.
    """

    _measurement: BatchMeasurement

    def __init__(self, target_duration: float, key: BatchKey, database: StateDatabase) -> None:
        """Initialize the batch controller.

        Raises:
            DatabaseError: If the measurements cannot be read.
        """
        self._target_duration: float = target_duration
        self._database: StateDatabase = database

        now = time.time()

        with database.transaction() as db:
            measurements = [m for m in load_measurements(db) if now - m.last_update <= BATCH_RESET_AGE]

        matching = [m for m in measurements if m.key == key]

        if matching:
            self._measurement = matching[0]
        else:
            logger.info("No recent batch measurement for this selection, so the batch size is measured afresh")
            self._measurement = BatchMeasurement(key=key, last_update=now, numbers=0, seconds=0, largest_batch=0)

    def _save_state(self) -> None:
        """Store the measurement, discarding any measurement that has gone stale."""
        with self._database.transaction() as db:
            _ = db.execute("DELETE FROM batch_measurements WHERE last_update < ?", (time.time() - BATCH_RESET_AGE,))
            save_measurements(db, [self._measurement])

    @property
    def batch_size(self) -> int:
        """Current batch size: the number expected to take the target duration, limited by BATCH_MAX_GROWTH."""
        measurement = self._measurement
        expected = int(measurement.items_per_second * self._target_duration)

        return max(1, min(expected, BATCH_MAX_GROWTH * measurement.largest_batch))

    def expected_duration(self, batch_size: int) -> float | None:
        """Estimate how long a batch of the given size takes at the measured throughput.

        Returns:
            float | None: The expected duration in seconds, or None if no throughput has been measured.
        """
        items_per_second = self._measurement.items_per_second

        return batch_size / items_per_second if items_per_second > 0 else None

    def record_batch(self, batch_size: int, duration: float) -> None:
        """Record the processing of a batch.

        Args:
            batch_size: How many numbers were factored.
            duration: How long the batch took, in seconds.

        Raises:
            DatabaseError: If the measurement cannot be stored.
        """
        measurement = self._measurement
        previous = measurement.items_per_second

        now = time.time()
        factor = math.pow(1 - BATCH_DECAY_RATE, max(0.0, now - measurement.last_update))

        measurement.numbers = measurement.numbers * factor + batch_size
        measurement.seconds = measurement.seconds * factor + max(0.0, duration)
        measurement.largest_batch = max(measurement.largest_batch, batch_size)
        measurement.last_update = now

        logger.debug(
            "Updating average items per second from {:.3f} to {:.3f} (Actual: {:.3f})",
            previous,
            measurement.items_per_second,
            batch_size / duration if duration > 0 else 0,
        )

        self._save_state()
