# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the factoring statistics."""

from __future__ import annotations

import sys
import threading

from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

import pytest

from factortool.constants import ECM_MIN_LEVEL
from factortool.stats import (
    ECMCutoffs,
    FactoringData,
    FactoringStats,
    InvalidStatsError,
    ProbabilityRunData,
    ProbabilityStats,
)

THREADS = 8
UPDATES = 100

# The digit count of the entries every thread shares.
DIGITS = 50

ECM_LEVEL = ECM_MIN_LEVEL

# Enough samples of an ECM level that no further levels are done just to collect data.
ECM_SETTLED_SAMPLES = 1024


def run_threads(workers: Sequence[Callable[[], None]], background: Sequence[Callable[[], None]] = ()) -> None:
    """Run each worker in its own thread, calling each background function repeatedly alongside them until they finish.

    Any exception raised in a thread fails the calling test.
    """
    errors: list[BaseException] = []
    done = threading.Event()

    def guard(function: Callable[[], None], *, repeat: bool) -> Callable[[], None]:
        def run() -> None:
            try:
                function()

                while repeat and not done.is_set():
                    function()
            except BaseException as e:  # ruff: ignore[blind-except] (Any error fails the test)
                errors.append(e)

        return run

    worker_threads = [threading.Thread(target=guard(worker, repeat=False)) for worker in workers]
    background_threads = [threading.Thread(target=guard(function, repeat=True)) for function in background]

    # Switch threads as often as possible, so an unguarded update is all but certain to be interrupted.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    try:
        for thread in (*worker_threads, *background_threads):
            thread.start()

        for thread in worker_threads:
            thread.join()

        done.set()

        for thread in background_threads:
            thread.join()
    finally:
        done.set()
        sys.setswitchinterval(interval)

    assert errors == []


def run_count(method_stats: ProbabilityStats | None) -> int:
    """Count the runs averaged in probabilistic method statistics.

    Returns:
        int: The number of runs, or zero if there are none.
    """
    return method_stats.run_count if method_stats is not None else 0


def make_ecm_stats(
    tmp_path: Path, final_time: float | None, levels: Sequence[tuple[float, int, int]], first_level: int = ECM_MIN_LEVEL
) -> FactoringStats:
    """Build statistics for DIGITS from a final method time and each ECM level's time, run count and success count.

    Returns:
        FactoringStats: The statistics, with the ECM levels starting from first_level.
    """
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    if final_time is not None:
        stats.update_final("siqs", DIGITS, 1, final_time)

    for level, (ecm_time, runs, successes) in enumerate(levels, first_level):
        for run in range(runs):
            stats.update_ecm(DIGITS, level, 1, ecm_time, success=run < successes)

    return stats


def test_ecm_cutoffs_use_an_initial_estimate_without_data(tmp_path: Path) -> None:
    """Test that the cutoff falls back to a third of the digit count until there is both ECM and final method data."""
    estimate = ECMCutoffs(None, DIGITS // 3)

    assert make_ecm_stats(tmp_path, None, []).get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == estimate
    assert make_ecm_stats(tmp_path, 10.0, []).get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == estimate
    assert make_ecm_stats(tmp_path, None, [(1.0, 4, 2)]).get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == estimate


@pytest.mark.parametrize(("digits", "target"), [(2, 0), (5, 0), (6, 2), (8, 2), (9, 3)])
def test_initial_ecm_estimate_below_the_first_level_is_no_ecm(tmp_path: Path, digits: int, target: int) -> None:
    """Test that an initial estimate too low to reach the first ECM level is reported as doing no ECM."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    assert stats.get_ecm_cutoffs(digits, 1, ["siqs"]) == ECMCutoffs(None, target)


def test_ecm_cutoffs_choose_the_level_with_the_lowest_average_time(tmp_path: Path) -> None:
    """Test that ECM stops at the last level that lowers the estimated average time, once the data has settled."""
    # The first two levels each save more final factoring than they cost, and the third costs more than it saves.
    levels = [
        (1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
        (1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
        (9.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
    ]
    stats = make_ecm_stats(tmp_path, 10.0, levels)

    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(ECM_MIN_LEVEL + 1, ECM_MIN_LEVEL + 1)


def test_ecm_cutoffs_choose_no_ecm_when_none_is_worthwhile(tmp_path: Path) -> None:
    """Test that no ECM at all is done when even the first level costs more than the final factoring it saves."""
    stats = make_ecm_stats(tmp_path, 1.0, [(0.9, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2)])

    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(0, 0)
    assert stats.get_ecm_average_time(DIGITS, 0, 1, ["siqs"]) == (0, 1.0)


def test_ecm_cutoffs_keep_collecting_data_when_no_ecm_is_optimal(tmp_path: Path) -> None:
    """Test that ECM continues past an optimum of none for as long as the first level has few samples."""
    stats = make_ecm_stats(tmp_path, 1.0, [(0.9, 4, 0)])

    # Four samples allow eight extra levels beyond doing no ECM.
    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(0, ECM_MIN_LEVEL + 7)


def test_ecm_cutoffs_stop_before_a_level_slower_than_the_final_method(tmp_path: Path) -> None:
    """Test that a level slower than the final method is not run to collect data, even as the very first level."""
    stats = make_ecm_stats(tmp_path, 1.0, [(2.0, 4, 2)])
    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(0, 0)

    stats = make_ecm_stats(tmp_path, 10.0, [(1.0, 4, 2), (20.0, 4, 2)])
    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(ECM_MIN_LEVEL, ECM_MIN_LEVEL)


def test_ecm_cutoffs_start_from_the_first_level_with_data(tmp_path: Path) -> None:
    """Test that a digit count only reached by cofactors, with no data for the early levels, still gets a cutoff."""
    first_level = ECM_MIN_LEVEL + 9

    # The same levels as when choosing the lowest average time, but starting where a cofactor might.
    levels = [
        (1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
        (1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
        (9.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2),
    ]
    stats = make_ecm_stats(tmp_path, 10.0, levels, first_level)

    assert stats.get_ecm_levels(DIGITS, 1) == [first_level, first_level + 1, first_level + 2]
    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(first_level + 1, first_level + 1)


def test_ecm_levels_and_cutoffs_are_separate_for_each_thread_count(tmp_path: Path) -> None:
    """Test that each thread count starts from its own first level with data, ignoring the levels of the others."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    first_levels = {1: ECM_MIN_LEVEL, 4: ECM_MIN_LEVEL + 9}

    for threads, first_level in first_levels.items():
        stats.update_final("siqs", DIGITS, threads, 10.0)

        # Two levels that each save more final factoring than they cost.
        for level in (first_level, first_level + 1):
            for run in range(ECM_SETTLED_SAMPLES):
                stats.update_ecm(DIGITS, level, threads, 1.0, success=run % 2 == 0)

    for threads, first_level in first_levels.items():
        assert stats.get_ecm_levels(DIGITS, threads) == [first_level, first_level + 1]

        # The level after the last has no samples, so it is still being done to collect data.
        assert stats.get_ecm_cutoffs(DIGITS, threads, ["siqs"]) == ECMCutoffs(first_level + 1, first_level + 11)

    assert stats.get_ecm_levels(DIGITS, 2) == []
    assert stats.get_ecm_cutoffs(DIGITS, 2, ["siqs"]) == ECMCutoffs(None, DIGITS // 3)


def test_ecm_cutoffs_stop_before_the_first_level_with_data_when_none_is_worthwhile(tmp_path: Path) -> None:
    """Test that ECM stops short of the first level with data when no measured level is worth its cost."""
    first_level = ECM_MIN_LEVEL + 9
    stats = make_ecm_stats(tmp_path, 1.0, [(0.9, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2)], first_level)

    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(first_level - 1, first_level - 1)

    # With few samples, levels beyond it are still done to collect data, counting only the levels with data.
    stats = make_ecm_stats(tmp_path, 1.0, [(0.9, 4, 0)], first_level)

    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(first_level - 1, first_level + 7)


def test_ecm_cutoffs_collect_data_for_a_gap_between_levels(tmp_path: Path) -> None:
    """Test that a level without data ends the estimate, and is then done to collect data rather than skipped over."""
    worthwhile = (1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2)
    stats = make_ecm_stats(tmp_path, 10.0, [worthwhile, (0.0, 0, 0), worthwhile])

    assert stats.get_ecm_levels(DIGITS, 1) == [ECM_MIN_LEVEL, ECM_MIN_LEVEL + 2]

    # The level beyond the gap can't be judged without the one before it, which has no samples at all.
    assert stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"]) == ECMCutoffs(ECM_MIN_LEVEL, ECM_MIN_LEVEL + 10)
    assert stats.get_ecm_average_time(DIGITS, ECM_MIN_LEVEL + 2, 1, ["siqs"]) == (0, None)


def test_average_times_start_from_the_first_level_with_data(tmp_path: Path) -> None:
    """Test that the time from ECM is measured from the first level with data, and the overall time needs them all."""
    first_level = ECM_MIN_LEVEL + 9
    stats = make_ecm_stats(tmp_path, 10.0, [(1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2)], first_level)

    for method in ("tf", "rho", "pm1"):
        stats.update_probability(DIGITS, method, 1, 1.0, success=False)

    # Half of the numbers are finished by the one level of ECM, and the rest need the final method.
    assert stats.get_ecm_average_time(DIGITS, first_level - 1, 1, ["siqs"]) == (0, 10.0)
    assert stats.get_ecm_average_time(DIGITS, first_level, 1, ["siqs"]) == (ECM_SETTLED_SAMPLES, 6.0)

    # A number starting from trial factoring would do the levels with no data, unless it does no ECM at all.
    assert stats.get_average_time(DIGITS, 0, 1, ["siqs"]) == (0, 13.0)
    assert stats.get_average_time(DIGITS, first_level, 1, ["siqs"]) == (0, None)


def test_average_time_covers_every_stage_when_ecm_starts_from_the_first_level(tmp_path: Path) -> None:
    """Test that the overall time is available once there is data for every ECM level from the first."""
    stats = make_ecm_stats(tmp_path, 10.0, [(1.0, ECM_SETTLED_SAMPLES, ECM_SETTLED_SAMPLES // 2)])

    for method in ("tf", "rho", "pm1"):
        stats.update_probability(DIGITS, method, 1, 1.0, success=False)

    assert stats.get_average_time(DIGITS, ECM_MIN_LEVEL, 1, ["siqs"]) == (ECM_SETTLED_SAMPLES, 9.0)


def test_concurrent_updates_are_all_recorded_and_saved(tmp_path: Path) -> None:
    """Test that updates from several threads are neither lost nor able to break a save happening alongside them."""
    stats = FactoringStats(tmp_path / "stats.json", min_write_interval=0.0)

    def update(thread: int) -> None:
        for i in range(UPDATES):
            # A shared entry exposes lost updates, and new entries change the data while it is being saved.
            stats.update_probability(DIGITS, "rho", 1, 1.0, success=True)
            stats.update_probability(1000 + thread * UPDATES + i, "pm1", 1, 1.0, success=False)

    run_threads([partial(update, thread) for thread in range(THREADS)])

    assert stats.get_probability_stats(DIGITS, "rho", 1) == (THREADS * UPDATES, 1.0, 1.0)

    reloaded = FactoringStats(tmp_path / "stats.json", read_only=True)
    assert reloaded.get_probability_stats(DIGITS, "rho", 1) == (THREADS * UPDATES, 1.0, 1.0)


def test_reads_and_explicit_saves_are_safe_alongside_updates(tmp_path: Path) -> None:
    """Test that reads and explicit saves racing updates of every kind see consistent data and lose none of it."""
    # Only the explicit saves write the file, as the interval never elapses after the first update.
    stats = FactoringStats(tmp_path / "stats.json", min_write_interval=3600.0)
    total = THREADS * UPDATES

    def update(thread: int) -> None:
        for i in range(UPDATES):
            unique = 1000 + thread * UPDATES + i

            # Shared entries expose lost updates, and new entries change the data while it is being read and saved.
            stats.update_probability(DIGITS, "rho", 1, 1.0, success=True)
            stats.update_final("siqs", DIGITS, 1, 1.0)
            stats.update_ecm(DIGITS, ECM_LEVEL, 1, 1.0, success=True)
            stats.update_final("siqs", unique, 1, 1.0)
            stats.update_ecm(unique, ECM_LEVEL, 1, 1.0, success=False)

    def read() -> None:
        # Every update adds one run taking one second, so an average is only ever anything else mid-update.
        previous = (0, 0, 0)

        while previous != (total, total, total):
            rho = stats.get_probability_stats(DIGITS, "rho", 1)
            final_count, final_time = stats.get_final_stats("siqs", DIGITS, 1)
            ecm = stats.get_ecm_stats(DIGITS, ECM_LEVEL, 1)
            counts = (run_count(rho), final_count, run_count(ecm))

            assert final_time in {None, 1.0}
            assert all(x is None or (x.average_time, x.p_factor) == (1.0, 1.0) for x in (rho, ecm))
            assert all(count >= earlier for count, earlier in zip(counts, previous, strict=True))
            previous = counts

            # These combine several reads, and so take the lock more than once.
            assert stats.get_final_method(DIGITS, 1, ["siqs"]) == "siqs"
            _ = stats.get_ecm_cutoffs(DIGITS, 1, ["siqs"])

    run_threads([partial(update, thread) for thread in range(THREADS)], background=[read, read, stats.save_data])

    stats.save_data()

    for source in (stats, FactoringStats(tmp_path / "stats.json", read_only=True)):
        assert source.get_probability_stats(DIGITS, "rho", 1) == (total, 1.0, 1.0)
        assert source.get_final_stats("siqs", DIGITS, 1) == (total, 1.0)
        assert source.get_ecm_stats(DIGITS, ECM_LEVEL, 1) == (total, 1.0, 1.0)
        assert source.get_final_stats("siqs", 1000 + total - 1, 1) == (1, 1.0)
        assert source.get_ecm_stats(1000 + total - 1, ECM_LEVEL, 1) == (1, 1.0, 0.0)


def test_probability_stats_are_none_without_runs(tmp_path: Path) -> None:
    """Test that there are no probabilistic or ECM statistics for a digit, level or thread count with no runs."""
    path = tmp_path / "stats.json"
    stats = FactoringStats(path)
    stats.update_probability(DIGITS, "rho", 1, 1.0, success=True)
    stats.update_ecm(DIGITS, ECM_LEVEL, 1, 1.0, success=True)
    stats.save_data()

    # A recorded entry without runs, such as one written by hand, has no averages to give.
    data = FactoringData.model_validate_json(path.read_text(encoding="utf-8"))
    data.rho[DIGITS].thread_data[2] = ProbabilityRunData()
    _ = path.write_text(data.model_dump_json(), encoding="utf-8")
    stats = FactoringStats(path, read_only=True)

    assert stats.get_probability_stats(DIGITS, "rho", 1) is not None
    assert stats.get_probability_stats(DIGITS + 1, "rho", 1) is None
    assert stats.get_probability_stats(DIGITS, "rho", 4) is None
    assert stats.get_probability_stats(DIGITS, "rho", 2) is None
    assert stats.get_ecm_stats(DIGITS, ECM_LEVEL, 1) is not None
    assert stats.get_ecm_stats(DIGITS + 1, ECM_LEVEL, 1) is None
    assert stats.get_ecm_stats(DIGITS, ECM_LEVEL + 1, 1) is None
    assert stats.get_ecm_stats(DIGITS, ECM_LEVEL, 2) is None


@pytest.mark.parametrize("method", ["tf", "rho", "pm1", "yafu"])
def test_probability_data_is_kept_for_each_method(tmp_path: Path, method: str) -> None:
    """Test that each probabilistic method's runs are recorded under that method alone."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_probability(DIGITS, method, 1, 2.0, success=True)

    assert stats.get_probability_stats(DIGITS, method, 1) == (1, 2.0, 1.0)
    assert [x for x in ("tf", "rho", "pm1", "yafu") if DIGITS in getattr(stats._data, x)] == [method]


@pytest.mark.parametrize("method", ["siqs", "nfs_cado", "nfs_yafu"])
def test_final_data_is_kept_for_each_method(tmp_path: Path, method: str) -> None:
    """Test that each final method's runs are recorded under that method alone."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final(method, DIGITS, 1, 2.0)

    assert stats.get_final_stats(method, DIGITS, 1) == (1, 2.0)
    assert [x for x in ("siqs", "nfs_cado", "nfs_yafu") if DIGITS in getattr(stats._data, x)] == [method]


@pytest.mark.parametrize("method", ["ecm", "siqs", "bogus"])
def test_unknown_probabilistic_methods_are_rejected(tmp_path: Path, method: str) -> None:
    """Test that statistics for a method that has no probabilistic data are refused rather than misfiled."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    with pytest.raises(ValueError, match="not a probabilistic factoring method"):
        stats.update_probability(DIGITS, method, 1, 2.0, success=True)

    with pytest.raises(ValueError, match="not a probabilistic factoring method"):
        _ = stats.get_probability_stats(DIGITS, method, 1)


@pytest.mark.parametrize("method", ["ecm", "tf", "bogus"])
def test_unknown_final_methods_are_rejected(tmp_path: Path, method: str) -> None:
    """Test that statistics for a method that is not a final method are refused rather than misfiled."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    with pytest.raises(ValueError, match="not a final factoring method"):
        stats.update_final(method, DIGITS, 1, 2.0)

    with pytest.raises(ValueError, match="not a final factoring method"):
        _ = stats.get_final_stats(method, DIGITS, 1)


def test_an_invalid_statistics_file_is_refused_and_left_unchanged(tmp_path: Path) -> None:
    """Test that a statistics file that can't be read as statistics raises an error, rather than being replaced."""
    path = tmp_path / "stats.json"
    _ = path.write_text('{"schema_version": "one"}', encoding="utf-8")

    with pytest.raises(InvalidStatsError, match="is invalid or incompatible"):
        _ = FactoringStats(path)

    assert path.read_text(encoding="utf-8") == '{"schema_version": "one"}'


def test_yafu_stats_average_the_runs_for_the_thread_count(tmp_path: Path) -> None:
    """Test that the direct YAFU statistics are the run count and average time for the digit and thread counts."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_probability(DIGITS, "yafu", 4, 1.0, success=True)
    stats.update_probability(DIGITS, "yafu", 4, 3.0, success=True)

    assert stats.get_yafu_stats(DIGITS, 4) == (2, 2.0)
    assert stats.get_yafu_stats(DIGITS, 1) == (0, None)
    assert stats.get_yafu_stats(DIGITS + 1, 4) == (0, None)


def test_average_times_need_final_method_data(tmp_path: Path) -> None:
    """Test that no average time is estimated without data for a final method, however much else there is."""
    stats = make_ecm_stats(tmp_path, None, [(1.0, 4, 2)])

    for method in ("tf", "rho", "pm1"):
        stats.update_probability(DIGITS, method, 1, 1.0, success=False)

    assert stats.get_ecm_average_time(DIGITS, ECM_LEVEL, 1, ["siqs"]) == (0, None)
    assert stats.get_average_time(DIGITS, 0, 1, ["siqs"]) == (0, None)
    assert stats.get_average_time(DIGITS, ECM_LEVEL, 1, ["siqs"]) == (0, None)


def test_a_sample_is_claimed_once_until_released(tmp_path: Path) -> None:
    """Test that only one job at a time collects a final method's first sample, and another may once it has run."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    assert stats.claim_sample("siqs", DIGITS, 1)
    assert not stats.claim_sample("siqs", DIGITS, 1)
    assert stats.claim_sample("siqs", DIGITS + 1, 1)
    assert stats.claim_sample("nfs_cado", DIGITS, 1)

    stats.release_sample("siqs", DIGITS, 1)

    assert stats.claim_sample("siqs", DIGITS, 1)


def test_a_method_with_data_needs_no_sample(tmp_path: Path) -> None:
    """Test that a final method with data at a size can't have a sample claimed for it."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final("siqs", DIGITS, 1, 10.0)

    assert not stats.claim_sample("siqs", DIGITS, 1)
    assert stats.claim_sample("siqs", DIGITS, 2)


def test_choosing_a_method_without_data_claims_its_sample(tmp_path: Path) -> None:
    """Test that a method without data is chosen first and claimed, and isn't chosen again while its sample runs."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final("siqs", DIGITS, 1, 10.0)
    stats.update_final("nfs_yafu", DIGITS, 1, 5.0)
    methods = ["siqs", "nfs_cado", "nfs_yafu"]

    assert stats.choose_final_method(DIGITS, 1, methods) == ("nfs_cado", True)
    assert stats.choose_final_method(DIGITS, 1, methods) == ("nfs_yafu", False)

    stats.release_sample("nfs_cado", DIGITS, 1)

    assert stats.choose_final_method(DIGITS, 1, methods) == ("nfs_cado", True)


def test_a_method_is_still_chosen_while_every_sample_is_underway(tmp_path: Path) -> None:
    """Test that a composite is still given a method when no method has data and each one's sample is running."""
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    methods = ["siqs", "nfs_cado"]

    assert stats.choose_final_method(DIGITS, 1, methods) == ("siqs", True)
    assert stats.choose_final_method(DIGITS, 1, methods) == ("nfs_cado", True)
    assert stats.choose_final_method(DIGITS, 1, methods) == ("siqs", False)
