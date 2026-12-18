# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the adaptive batch size controller."""

from __future__ import annotations

import math
import time

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factortool.database import StateDatabase

import pytest

from factortool.batch import (
    BATCH_MAX_GROWTH,
    BATCH_RESET_AGE,
    BATCH_SEED_MAX,
    BatchController,
    BatchKey,
    BatchMeasurement,
    load_measurements,
    save_measurements,
)

KEY = BatchKey(backend="factordb", factoring_mode="standard", max_threads=2, min_digits=60)

TARGET_DURATION = 600.0

# The throughput saved by save_throughput, in numbers per second.
ITEMS_PER_SECOND = 10.0

# The largest batch saved by save_throughput, large enough not to limit the batch size.
LARGEST_BATCH = 10_000


def save_throughput(database: StateDatabase, key: BatchKey, age: float = 0.0) -> None:
    """Save a throughput of ITEMS_PER_SECOND for the given key, measured the given number of seconds ago."""
    measurement = BatchMeasurement(
        key=key,
        last_update=time.time() - age,
        numbers=ITEMS_PER_SECOND * TARGET_DURATION,
        seconds=TARGET_DURATION,
        largest_batch=LARGEST_BATCH,
    )

    with database.transaction() as db:
        save_measurements(db, [measurement])


def stored_measurements(database: StateDatabase) -> list[BatchMeasurement]:
    """Read the stored measurements.

    Returns:
        list[BatchMeasurement]: The measurements.
    """
    with database.transaction() as db:
        return load_measurements(db)


def test_the_measured_throughput_carries_over_for_the_same_selection(database: StateDatabase) -> None:
    """Test that a later run with the same selection starts from the measured throughput."""
    save_throughput(database, KEY)

    assert BatchController(TARGET_DURATION, KEY, database).batch_size == TARGET_DURATION * ITEMS_PER_SECOND


@pytest.mark.parametrize(
    "change", [{"backend": "mersenne_ca"}, {"max_threads": 8}, {"factoring_mode": "yafu"}, {"min_digits": 61}]
)
def test_a_change_of_selection_measures_afresh(database: StateDatabase, change: dict[str, object]) -> None:
    """Test that a throughput measured with a different backend, thread count, factoring mode or digits is not used."""
    save_throughput(database, KEY)

    key = KEY.model_copy(update=change)

    assert BatchController(TARGET_DURATION, key, database).batch_size == 1


def test_a_run_with_another_selection_keeps_the_measured_throughput(database: StateDatabase) -> None:
    """Test that a run with a different selection measures its own throughput and leaves the first one alone."""
    save_throughput(database, KEY)

    other_key = KEY.model_copy(update={"max_threads": 8})
    BatchController(TARGET_DURATION, other_key, database).record_batch(5, 10.0)

    assert BatchController(TARGET_DURATION, KEY, database).batch_size == TARGET_DURATION * ITEMS_PER_SECOND
    measurements = stored_measurements(database)
    assert {m.key.max_threads for m in measurements} == {KEY.max_threads, other_key.max_threads}


def test_a_run_with_the_same_selection_updates_its_measurement(database: StateDatabase) -> None:
    """Test that recording a batch replaces the selection's measurement rather than adding another."""
    save_throughput(database, KEY)

    BatchController(TARGET_DURATION, KEY, database).record_batch(5, 10.0)

    measurements = stored_measurements(database)
    assert [m.key for m in measurements] == [KEY]


def test_a_stale_throughput_is_discarded(database: StateDatabase) -> None:
    """Test that a throughput not updated for longer than the reset age is neither used nor kept."""
    save_throughput(database, KEY, age=BATCH_RESET_AGE + 1)

    assert BatchController(TARGET_DURATION, KEY, database).batch_size == 1

    other_key = KEY.model_copy(update={"min_digits": 61})
    BatchController(TARGET_DURATION, other_key, database).record_batch(5, 10.0)

    measurements = stored_measurements(database)
    assert [m.key for m in measurements] == [other_key]


def test_the_first_measurement_sets_the_throughput(database: StateDatabase) -> None:
    """Test that with nothing measured yet, the first batch's throughput is taken as it is."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(1, 10.0)

    measurement = stored_measurements(database)[0]

    assert measurement.items_per_second == pytest.approx(0.1)


@pytest.mark.parametrize(("largest_batch", "expected"), [(1, BATCH_MAX_GROWTH), (100, 200), (1000, 600)])
def test_the_batch_size_grows_at_most_by_the_growth_limit(
    database: StateDatabase, largest_batch: int, expected: int
) -> None:
    """Test that the batch size is the throughput's, but at most BATCH_MAX_GROWTH times the largest measured batch."""
    measurement = BatchMeasurement(
        key=KEY, last_update=time.time(), numbers=10.0, seconds=10.0, largest_batch=largest_batch
    )

    with database.transaction() as db:
        save_measurements(db, [measurement])

    assert BatchController(TARGET_DURATION, KEY, database).batch_size == expected


def test_a_fast_first_number_doubles_the_batch_rather_than_filling_the_target(database: StateDatabase) -> None:
    """Test that a quickly factored first number grows the next batch only by the growth limit."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(1, 0.1)

    assert BatchController(TARGET_DURATION, KEY, database).batch_size == BATCH_MAX_GROWTH


def test_a_batch_that_factored_nothing_counts_its_time(database: StateDatabase) -> None:
    """Test that a first batch that factored nothing keeps the batch at one, and its time still counts."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(0, 30.0)

    controller = BatchController(TARGET_DURATION, KEY, database)
    assert controller.batch_size == 1

    controller.record_batch(1, 10.0)

    measurement = stored_measurements(database)[0]
    assert measurement.items_per_second == pytest.approx(1 / 40, rel=1e-3)


def test_a_slow_batch_after_a_fast_first_number_stops_the_growth(database: StateDatabase) -> None:
    """Test that a batch far slower than the first number outweighs it, rather than the batch size growing anyway."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(1, 1.0)

    controller = BatchController(TARGET_DURATION, KEY, database)
    assert controller.batch_size == BATCH_MAX_GROWTH

    # The two numbers take the whole target duration, so the next batch should be about the same size.
    controller.record_batch(BATCH_MAX_GROWTH, TARGET_DURATION)

    assert BatchController(TARGET_DURATION, KEY, database).batch_size <= BATCH_MAX_GROWTH + 1


def test_a_slow_first_number_lets_the_batch_double_while_batches_stay_short(database: StateDatabase) -> None:
    """Test that batches far faster than the first number grow the batch size by the growth limit each time."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(1, 60.0)

    sizes: list[int] = []

    for _ in range(4):
        controller = BatchController(TARGET_DURATION, KEY, database)
        sizes.append(controller.batch_size)
        controller.record_batch(controller.batch_size, controller.batch_size * 1.0)

    assert sizes == [2, 4, 8, 16]


def test_the_expected_duration_follows_the_measured_throughput(database: StateDatabase) -> None:
    """Test that a batch is expected to take its size divided by the measured throughput."""
    save_throughput(database, KEY)

    controller = BatchController(TARGET_DURATION, KEY, database)

    assert controller.expected_duration(50) == pytest.approx(50 / ITEMS_PER_SECOND)


def test_no_duration_is_expected_without_a_measured_throughput(database: StateDatabase) -> None:
    """Test that a selection with no measured throughput gives no expected duration."""
    assert BatchController(TARGET_DURATION, KEY, database).expected_duration(50) is None


@pytest.mark.parametrize(
    ("cost", "expected"),
    [(120.0, 10), (100.0, 12), (1e9, 1), (TARGET_DURATION * 2 / (BATCH_SEED_MAX + 1), BATCH_SEED_MAX)],
    ids=["exact", "rounded-down", "at-least-one", "at-most-the-maximum"],
)
def test_a_first_batch_is_sized_from_the_cost_of_a_number(database: StateDatabase, cost: float, expected: int) -> None:
    """Test that a selection not yet measured has a first batch whose cost takes the target duration on every CPU."""
    controller = BatchController(TARGET_DURATION, KEY, database)
    controller.seed(cost, 60)

    assert not controller.measured
    assert controller.batch_size == expected


@pytest.mark.parametrize("cost", [0.0, -1.0, math.inf, math.nan])
def test_a_cost_that_sizes_no_batch_leaves_the_first_at_one(database: StateDatabase, cost: float) -> None:
    """Test that a cost that isn't a positive number of seconds leaves the first batch as it would be unseeded."""
    controller = BatchController(TARGET_DURATION, KEY, database)
    controller.seed(cost, 60)

    assert controller.batch_size == 1


@pytest.mark.parametrize("factored", [0, 5])
def test_a_measured_throughput_wins_over_the_cost_of_a_number(database: StateDatabase, factored: int) -> None:
    """Test that a selection with a batch measured, even one that factored nothing, is sized as before."""
    BatchController(TARGET_DURATION, KEY, database).record_batch(factored, 30.0)
    unseeded = BatchController(TARGET_DURATION, KEY, database).batch_size

    controller = BatchController(TARGET_DURATION, KEY, database)
    controller.seed(1.0, 60)

    assert controller.measured
    assert controller.batch_size == unseeded


def test_a_seeded_first_batch_is_measured_as_any_other(database: StateDatabase) -> None:
    """Test that once a seeded batch is recorded, its throughput and the growth limit size the next as before."""
    controller = BatchController(TARGET_DURATION, KEY, database)
    controller.seed(120.0, 60)
    controller.record_batch(controller.batch_size, 1.0)

    assert controller.batch_size == BATCH_MAX_GROWTH * 10
    assert BatchController(TARGET_DURATION, KEY, database).batch_size == BATCH_MAX_GROWTH * 10


def test_a_batch_recorded_with_numbers_held_counts_them_as_its_largest(database: StateDatabase) -> None:
    """Test that the numbers held, if more than those factored, limit the next batch's growth (BATCH_MAX_GROWTH)."""
    controller = BatchController(TARGET_DURATION, KEY, database)
    controller.record_batch(1, 1.0, held=50)

    assert controller.batch_size == BATCH_MAX_GROWTH * 50


def test_the_expected_count_follows_the_measured_throughput(database: StateDatabase) -> None:
    """Test that the numbers expected in a duration are the measured throughput over it, and none without one."""
    assert BatchController(TARGET_DURATION, KEY, database).expected_count(60.0) is None

    save_throughput(database, KEY)

    assert BatchController(TARGET_DURATION, KEY, database).expected_count(60.0) == int(ITEMS_PER_SECOND * 60.0)


def test_a_seeded_batch_is_expected_at_its_numbers_in_the_target_duration(database: StateDatabase) -> None:
    """Test that a seeded batch expects its numbers to take the target duration, until a batch is measured."""
    controller = BatchController(TARGET_DURATION, KEY, database)
    # A batch of 10 numbers in 600 seconds.
    controller.seed(120.0, 60)

    assert controller.expected_count(60.0) == 1
    assert controller.expected_count(TARGET_DURATION) == 10

    controller.record_batch(10, 100.0)

    assert controller.expected_count(60.0) == 6
