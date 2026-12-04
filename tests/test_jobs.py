# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running jobs on a shared set of CPUs."""

from __future__ import annotations

import threading
import time

import pytest

from factortool.interrupt import Interrupted
from factortool.jobs import CpuPool, RunLayout, job_cpus, single_threaded, watch_run

from .helpers import TOOL_STOP_TIMEOUT


def never_skip(_item: int) -> bool:
    """Start every item.

    Returns:
        bool: False, always.
    """
    return False


def run_recording_cpus(pool: CpuPool, items: list[int], **kwargs: int) -> dict[int, int]:
    """Run a job for each item, recording the CPUs each held.

    Returns:
        dict[int, int]: The CPUs each item's job held.
    """
    held: dict[int, int] = {}
    lock = threading.Lock()

    def work(item: int) -> None:
        with lock:
            held[item] = job_cpus()

    pool.run(items, work, skip=never_skip, **kwargs)

    return held


def run_recording_cpus_skipping(pool: CpuPool, items: list[int], skipped: set[int]) -> dict[int, int]:
    """Run a job for each item not skipped, recording the CPUs each held.

    Returns:
        dict[int, int]: The CPUs each started item's job held.
    """
    held: dict[int, int] = {}

    def work(item: int) -> None:
        held[item] = job_cpus()

    pool.run(items, work, skip=skipped.__contains__)

    return held


def test_job_cpus_is_one_outside_a_job() -> None:
    """Test that work run outside of a job is treated as holding one CPU."""
    assert job_cpus() == 1


def test_spare_cpus_are_shared_among_the_last_jobs() -> None:
    """Test that jobs fewer than the CPUs share all of them, the earlier ones taking any remainder."""
    assert run_recording_cpus(CpuPool(8), [1, 2, 3]) == {1: 3, 2: 3, 3: 2}


def test_max_job_cpus_limits_each_job() -> None:
    """Test that a job holds no more CPUs than the limit, however many are spare."""
    assert run_recording_cpus(CpuPool(8), [1, 2], max_job_cpus=1) == {1: 1, 2: 1}


def test_jobs_beyond_the_cpus_wait_for_a_free_one() -> None:
    """Test that no more jobs run at once than there are CPUs, each holding one while others are queued."""
    pool = CpuPool(2)
    lock = threading.Lock()
    running = 0
    most = 0
    held: list[int] = []

    first_two_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def work(item: int) -> None:
        nonlocal running, most

        with lock:
            running += 1
            most = max(most, running)
            held.append(job_cpus())

        if item < 2:
            _ = first_two_started.wait()

        time.sleep(0.01)

        with lock:
            running -= 1

    pool.run(range(6), work, skip=never_skip)

    assert most == 2
    assert len(held) == 6
    assert held[:4] == [1, 1, 1, 1]


def test_items_to_be_skipped_do_not_share_the_spare_cpus() -> None:
    """Test that items that would be skipped don't take a share of the spare CPUs from the last jobs."""
    assert run_recording_cpus_skipping(CpuPool(8), [1, 2, 3], {2, 3}) == {1: 8}


def test_items_are_skipped_only_as_they_come_up() -> None:
    """Test that whether an item is skipped is decided when a CPU is free for it, not when the run starts."""
    started: list[int] = []
    stopped = False

    def work(item: int) -> None:
        nonlocal stopped
        started.append(item)
        stopped = True

    CpuPool(1).run([1, 2, 3], work, skip=lambda _item: stopped)

    assert started == [1]


def test_skipped_items_are_not_started() -> None:
    """Test that an item skip rejects is not run, and doesn't hold any CPUs."""
    started: list[int] = []

    CpuPool(1).run([1, 2, 3], started.append, skip=lambda item: item == 2)

    assert started == [1, 3]


@pytest.mark.parametrize("error", [RuntimeError("bug"), Interrupted(), SystemExit(5)])
def test_a_failed_job_ends_the_run(error: BaseException) -> None:
    """Test that a job's exception is raised from the run, and the items still queued are not started."""
    started: list[int] = []

    def work(item: int) -> None:
        started.append(item)
        raise error

    with pytest.raises(type(error)) as raised:
        CpuPool(1).run([1, 2, 3], work, skip=never_skip)

    assert raised.value is error
    assert started == [1]


def test_a_failure_is_raised_in_preference_to_an_abandoned_job() -> None:
    """Test that another job's failure is raised rather than Interrupted, even if the job was abandoned first."""
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    abandoned = threading.Event()
    failure = RuntimeError("bug")

    def work(item: int) -> None:
        _ = both_started.wait()

        if item == 1:
            abandoned.set()
            raise Interrupted

        _ = abandoned.wait(TOOL_STOP_TIMEOUT)
        time.sleep(0.05)
        raise failure

    with pytest.raises(RuntimeError) as raised:
        CpuPool(2).run([1, 2], work, skip=never_skip)

    assert raised.value is failure


def test_jobs_running_alongside_a_failed_one_finish() -> None:
    """Test that a job already running when another fails is left to finish."""
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    failed = threading.Event()
    finished: list[int] = []

    def work(item: int) -> None:
        _ = both_started.wait()

        if item == 1:
            failed.set()
            message = "failed"
            raise RuntimeError(message)

        _ = failed.wait(TOOL_STOP_TIMEOUT)
        time.sleep(0.05)
        finished.append(item)

    with pytest.raises(RuntimeError):
        CpuPool(2).run([1, 2, 3], work, skip=never_skip)

    assert finished == [2]


def described(layout: RunLayout | None) -> tuple[int, int] | None:
    """Describe a layout by its values, as layouts are compared by identity.

    Returns:
        tuple[int, int] | None: The layout's CPUs and concurrent jobs, or None if there is no layout.
    """
    return None if layout is None else (layout.cpus, layout.concurrent_jobs)


def test_a_run_outside_a_job_has_no_layout() -> None:
    """Test that the layout of a run made outside of any job isn't known."""
    with watch_run() as layout:
        assert layout is None


def test_a_run_counts_the_jobs_running_alongside_it() -> None:
    """Test that a run's layout gives its job's CPUs and every job running at once with it, its own included."""
    pool = CpuPool(4)
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    layouts: list[RunLayout | None] = []

    def work(_item: int) -> None:
        with watch_run() as layout:
            _ = both_started.wait()

        layouts.append(layout)

    pool.run([1, 2], work, skip=never_skip, max_job_cpus=1)

    assert [described(layout) for layout in layouts] == [(1, 2), (1, 2)]


def test_a_run_keeps_the_most_jobs_that_ran_alongside_it() -> None:
    """Test that a run's count of concurrent jobs keeps its peak after the other jobs end, and counts later ones."""
    pool = CpuPool(4)

    with pool.job(2), watch_run() as layout:
        assert described(layout) == (2, 1)

        with pool.job(1), pool.job(1):
            pass

        with pool.job(1):
            pass

    assert described(layout) == (2, 3)


def test_a_run_started_after_others_ended_counts_only_those_still_running() -> None:
    """Test that jobs that ended before a run started aren't counted as running alongside it."""
    pool = CpuPool(4)

    with pool.job(1):
        pass

    with pool.job(1), watch_run() as layout:
        pass

    assert described(layout) == (1, 1)


def test_single_threaded_work_keeps_its_jobs_cpus() -> None:
    """Test that work limited to one thread gets one, while its job's layout still shows the CPUs it holds."""
    with CpuPool(4).job(3), single_threaded(), watch_run() as layout:
        assert job_cpus() == 1

    assert described(layout) == (3, 1)
