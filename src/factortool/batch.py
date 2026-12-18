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

from factortool.util import format_count

# The fraction of the measured numbers and seconds forgotten per second, so the throughput follows changes in the work.
BATCH_DECAY_RATE = 2 / 1800

# Seconds after which a throughput that has not been updated is discarded.
BATCH_RESET_AGE = 7200

# How many times the largest batch measured so far (in numbers factored, or held) the next batch may be. A first
# measurement can be far off (a number with a small factor finishes much faster than the rest), and too large a batch
# costs much more than too small a one, so the batch size grows step by step while the measurement improves.
BATCH_MAX_GROWTH = 2

# The most numbers a first batch sized from the model's costs may have (BatchController.seed). The model counts only
# factoring, not fetching, submitting or trial factoring, which take a larger share the smaller the numbers, where it
# would size the largest batches, and the measured rate takes over from the first batch on.
BATCH_SEED_MAX = 1000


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
    alone. One that has not been updated for BATCH_RESET_AGE seconds is discarded. Until a selection has one, its first
    batch may be sized from the model's costs (seed).
    """

    _measurement: BatchMeasurement

    # The size of the first batch, from the model's costs, while no batch of the selection is measured.
    _seed: int | None = None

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
            logger.info("No recent batch measurement for this selection, so measuring the batch size afresh")
            self._measurement = BatchMeasurement(key=key, last_update=now, numbers=0, seconds=0, largest_batch=0)

    def _save_state(self) -> None:
        """Store the measurement, discarding any measurement that has gone stale."""
        with self._database.transaction() as db:
            _ = db.execute("DELETE FROM batch_measurements WHERE last_update < ?", (time.time() - BATCH_RESET_AGE,))
            save_measurements(db, [self._measurement])

    @property
    def measured(self) -> bool:
        """Whether a batch of the selection has been measured, recently enough for its throughput to be kept."""
        return self._measurement.seconds > 0 or self._measurement.numbers > 0

    @property
    def seeded(self) -> bool:
        """Whether the batch is sized from the model's costs (seed) rather than from a measurement."""
        return self._seed is not None and not self.measured

    def seed(self, cost: float, digits: int) -> None:
        """Size the first batch of a selection not yet measured from the CPU time a number is expected to cost.

        The batch is the numbers whose cost takes the target duration on every CPU of the selection, from one to
        BATCH_SEED_MAX. Once a batch is measured, its throughput sizes the batches as before.

        Args:
            cost: The CPU time a number is expected to cost, in seconds.
            digits: The size the cost is for, to log.
        """
        if self.measured or not math.isfinite(cost) or cost <= 0:
            return

        cpus = self._measurement.key.max_threads
        self._seed = max(1, min(BATCH_SEED_MAX, int(self._target_duration * cpus / cost)))
        logger.info(
            "Sizing the first batch at {}, expecting {:.0f} CPU seconds a number at {} digits",
            format_count(self._seed, "number"),
            cost,
            digits,
        )

    @property
    def target_duration(self) -> float:
        """The seconds a batch is sized to take."""
        return self._target_duration

    @property
    def batch_size(self) -> int:
        """Current batch size: the number expected to take the target duration, limited by BATCH_MAX_GROWTH.

        A selection not yet measured has a batch of one, or the size seed gave it.
        """
        measurement = self._measurement

        if self._seed is not None and self.seeded:
            return self._seed

        expected = int(measurement.items_per_second * self._target_duration)

        return max(1, min(expected, BATCH_MAX_GROWTH * measurement.largest_batch))

    def expected_count(self, duration: float) -> int | None:
        """Estimate how many numbers are factored in a duration at the measured throughput, or the seed's.

        While the batch is seeded, they are its share of the seed, as if the seed took the target duration, so that a
        continuous run's first fetch is of a minute's work, as its later ones are, rather than the whole batch.

        Returns:
            int | None: The numbers, or None if no throughput has been measured or seeded.
        """
        if self._seed is not None and self.seeded:
            return int(self._seed * duration / self._target_duration)

        items_per_second = self._measurement.items_per_second

        return int(items_per_second * duration) if items_per_second > 0 else None

    def expected_duration(self, batch_size: int) -> float | None:
        """Estimate how long a batch of the given size takes at the measured throughput.

        Returns:
            float | None: The expected duration in seconds, or None if no throughput has been measured.
        """
        items_per_second = self._measurement.items_per_second

        return batch_size / items_per_second if items_per_second > 0 else None

    def record_batch(self, batch_size: int, duration: float, *, held: int = 0) -> None:
        """Record the processing of a batch.

        Args:
            batch_size: How many numbers were factored.
            duration: How long the batch took, in seconds.
            held: How many numbers were in hand, if more than were factored, to count as the largest batch, as for a
                continuous run's seeded batch, recorded before its first fetch is all factored, so that the batch isn't
                limited to twice the few factored by then (BATCH_MAX_GROWTH).

        Raises:
            DatabaseError: If the measurement cannot be stored.
        """
        measurement = self._measurement
        previous = measurement.items_per_second

        now = time.time()
        factor = math.pow(1 - BATCH_DECAY_RATE, max(0.0, now - measurement.last_update))

        measurement.numbers = measurement.numbers * factor + batch_size
        measurement.seconds = measurement.seconds * factor + max(0.0, duration)
        measurement.largest_batch = max(measurement.largest_batch, batch_size, held)
        measurement.last_update = now

        logger.debug(
            "Updating average items per second from {:.3f} to {:.3f} (Actual: {:.3f})",
            previous,
            measurement.items_per_second,
            batch_size / duration if duration > 0 else 0,
        )

        self._save_state()
