# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running jobs on a shared set of CPUs."""

from __future__ import annotations

import threading
import time

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

import pytest

from factortool.interrupt import Interrupted
from factortool.jobs import CpuPool, RunLayout, Several, Successors, job_cpus, limit_threads, watch_run

from .helpers import TOOL_STOP_TIMEOUT


def never_skip(_item: object) -> bool:
    """Start every item.

    Returns:
        bool: False, always.
    """
    return False


def run_recording_cpus(pool: CpuPool, items: list[int], last: Callable[[int], bool] | None = None) -> dict[int, int]:
    """Run a job for each item, recording the CPUs each held.

    Returns:
        dict[int, int]: The CPUs each item's job held.
    """
    held: dict[int, int] = {}
    lock = threading.Lock()

    def work(item: int) -> None:
        with lock:
            held[item] = job_cpus()

    pool.run(items, work, skip=never_skip, last=last)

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


def test_jobs_before_the_last_of_their_chain_hold_one_cpu() -> None:
    """Test that a job that isn't the last of its chain holds one CPU, however many are spare."""
    assert run_recording_cpus(CpuPool(8), [1, 2], last=lambda _item: False) == {1: 1, 2: 1}


def test_items_start_in_priority_order() -> None:
    """Test that the item of lowest priority starts first, and items of equal priority in the order given."""
    started: list[int] = []

    CpuPool(1).run([3, 1, 4, 5, 9, 2], started.append, skip=never_skip, priority=lambda item: (item % 2,))

    assert started == [4, 2, 3, 1, 5, 9]


def test_jobs_queue_the_items_that_follow_them() -> None:
    """Test that the item a job returns is queued once it ends, starting by its priority among those already queued."""
    started: list[tuple[str, int]] = []

    def work(item: tuple[str, int]) -> tuple[str, int] | None:
        started.append(item)
        step, n = item
        return ("b", n) if step == "a" else None

    CpuPool(1).run([("a", 2), ("a", 1)], work, skip=lambda _item: False, priority=lambda item: (ord(item[0]), item[1]))

    assert started == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]


def test_the_last_jobs_share_the_cpus_with_the_chains_still_running() -> None:
    """Test that a chain's last job leaves a share of the spare CPUs to each chain still running an earlier job."""
    pool = CpuPool(8)
    last_started = threading.Event()
    late_last_started = threading.Event()
    held: dict[str, int] = {}

    def work(item: str) -> str | None:
        held[item] = job_cpus()

        if item == "early":
            return "early last"

        if item == "late":
            # Still running when the other chain's last job starts.
            _ = last_started.wait(TOOL_STOP_TIMEOUT)
            return "late last"

        if item == "early last":
            # Still running when the late chain's last job starts.
            last_started.set()
            _ = late_last_started.wait(TOOL_STOP_TIMEOUT)
        else:
            late_last_started.set()

        return None

    pool.run(["early", "late"], work, skip=never_skip, last=lambda item: item.endswith("last"))

    # The early chain's last job finds 7 CPUs free, one chain still running and its own: it takes 4, leaving 3 free.
    # When the late chain's ends, freeing its CPU, its last job finds those 4 free and no other chain left.
    assert held == {"early": 1, "late": 1, "early last": 4, "late last": 4}


def test_a_failed_job_queues_nothing_to_follow() -> None:
    """Test that the item returned by a job ending after another has failed is not started."""
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)
    failed = threading.Event()
    started: list[str] = []

    def work(item: str) -> str | None:
        started.append(item)

        if item in {"fails", "succeeds"}:
            _ = both_started.wait()

        if item == "fails":
            failed.set()
            message = "failed"
            raise RuntimeError(message)

        # Outlast the failure, so that the run has seen it by the time this job ends.
        _ = failed.wait(TOOL_STOP_TIMEOUT)
        time.sleep(0.05)
        return "follows" if item == "succeeds" else None

    with pytest.raises(RuntimeError):
        CpuPool(2).run(["fails", "succeeds"], work, skip=never_skip)

    assert sorted(started) == ["fails", "succeeds"]


def test_a_skipped_item_ends_its_chain() -> None:
    """Test that an item skip rejects when a job returns it is not started, and its chain goes no further."""
    started: list[str] = []

    def work(item: str) -> str | None:
        started.append(item)
        return {"first": "skipped", "skipped": "after"}.get(item)

    CpuPool(1).run(["first"], work, skip=lambda item: item == "skipped")

    assert started == ["first"]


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

    pool.run([1, 2], work, skip=never_skip, last=lambda _item: False)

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


def test_work_limited_to_some_threads_keeps_its_jobs_cpus() -> None:
    """Test that work limited to some threads gets no more, while its job's layout still shows the CPUs it holds."""
    with CpuPool(4).job(3), limit_threads(2), watch_run() as layout:
        assert job_cpus() == 2

        with limit_threads(5):
            assert job_cpus() == 2

        with limit_threads(1):
            assert job_cpus() == 1

    assert described(layout) == (3, 1)


def test_a_job_needing_more_cpus_than_are_free_waits_for_them_ahead_of_the_rest() -> None:
    """Test that an item needing several CPUs waits for them, and nothing queued after it starts meanwhile.

    Even an item a job returns, ordered ahead of the waiting one, waits behind it.
    """
    started: list[str] = []
    held: dict[str, int] = {}
    lock = threading.Lock()
    big_started = threading.Event()
    follower_queued = threading.Event()
    order = {"small": 0, "follower": 0, "big": 1, "after": 2}

    def priority(item: str) -> tuple[int]:
        # The run asks an item's priority as it queues it.
        if item == "follower":
            follower_queued.set()

        return (order[item.split(maxsplit=1)[0]],)

    def work(item: str) -> str | None:
        with lock:
            started.append(item)
            held[item] = job_cpus()

        if item == "big":
            big_started.set()
        elif item == "small 1":
            # It ends first, freeing a CPU too few for the big item, and returns one ordered ahead of it.
            return "follower"
        elif item == "small 2":
            # It ends once the follower is queued, while two CPUs are free, freeing the third the big item needs.
            _ = follower_queued.wait(TOOL_STOP_TIMEOUT)
        elif item == "small 3":
            # It holds the last CPU until the big item has started, so that a CPU comes free for the follower only
            # then, and the follower can't start first by its thread being scheduled sooner. Had the follower started
            # ahead of the big item, it would have done so long before this ends.
            _ = big_started.wait(TOOL_STOP_TIMEOUT)

        return None

    CpuPool(4).run(
        ["small 1", "small 2", "small 3", "big", "after"],
        work,
        skip=never_skip,
        priority=priority,
        last=lambda item: not item.startswith("small"),
        needs=lambda item: 3 if item == "big" else 1,
    )

    assert sorted(started[:3]) == ["small 1", "small 2", "small 3"]
    assert started[3] == "big"
    assert sorted(started[4:]) == ["after", "follower"]
    assert held["big"] == 3


def test_a_job_needs_no_more_than_the_pools_cpus() -> None:
    """Test that an item needing more CPUs than the pool has runs on them all, rather than waiting forever."""
    held: list[int] = []

    CpuPool(2).run([1], lambda _item: held.append(job_cpus()), skip=never_skip, needs=lambda _item: 5)

    assert held == [2]


def test_a_last_job_takes_its_share_of_the_spare_cpus_if_more_than_it_needs() -> None:
    """Test that the CPUs a job needs are a floor, below the share of the spare CPUs a last job takes."""
    held: dict[int, int] = {}

    def work(item: int) -> None:
        held[item] = job_cpus()

    CpuPool(8).run([1, 2, 3], work, skip=never_skip, needs=lambda item: 5 if item == 1 else 1)

    # The first needs more than its share of 3, the second takes its share of what is left, and the third the rest.
    assert held == {1: 5, 2: 2, 3: 1}


def test_a_waiting_item_is_still_skipped_once_it_comes_up_again() -> None:
    """Test that an item waiting for CPUs is checked again before it starts, and dropped if it is now to be skipped."""
    started: list[str] = []
    stopped = threading.Event()

    def work(item: str) -> None:
        started.append(item)

        if item == "small":
            time.sleep(0.05)
            stopped.set()

    CpuPool(2).run(
        ["small", "big"],
        work,
        skip=lambda item: item == "big" and stopped.is_set(),
        last=lambda item: item == "big",
        needs=lambda item: 2 if item == "big" else 1,
    )

    assert started == ["small"]


def test_a_last_job_leaves_the_cpus_the_last_items_queued_after_it_need() -> None:
    """Test that a last job's share leaves the CPUs a needier item queued after it needs, so both run at once."""
    held: dict[int, int] = {}
    both_started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def work(item: int) -> None:
        held[item] = job_cpus()
        _ = both_started.wait()

    CpuPool(8).run([1, 2], work, skip=never_skip, needs=lambda item: 6 if item == 2 else 1)

    assert held == {1: 2, 2: 6}


def test_what_a_waiting_item_needs_is_asked_again_before_it_starts() -> None:
    """Test that an item whose need grows while it waits starts only once its new need is free.

    It first needs two CPUs of three while two jobs hold one each, then three, so it waits for both to end, though two
    are free once the first does.
    """
    ended: set[str] = set()
    seen: dict[str, object] = {}
    asked = 0

    asked_again = threading.Event()

    def work(item: str) -> None:
        if item == "big":
            seen["ended"], seen["cpus"] = set(ended), job_cpus()
            return

        if item == "long":
            # It ends only once the big item has been asked again, after the short one ended, however the threads run.
            _ = asked_again.wait(TOOL_STOP_TIMEOUT)

        ended.add(item)

    def needs(item: str) -> int:
        nonlocal asked

        if item != "big":
            return 1

        asked += 1

        if asked > 1:
            asked_again.set()

        return 2 if asked == 1 else 3

    CpuPool(3).run(
        ["short", "long", "big"],
        work,
        skip=never_skip,
        last=lambda item: item == "big",
        needs=needs,
    )

    assert seen == {"ended": {"short", "long"}, "cpus": 3}
    assert asked >= 3


def test_what_queued_items_need_is_asked_only_while_spare_cpus_are_shared() -> None:
    """Test that a long queue doesn't ask every queued item what it needs whenever one starts, which takes time.

    While more chains are left than CPUs free, every share is one, and nothing is held back for them.
    """
    asked = 0

    def needs(_item: int) -> int:
        nonlocal asked
        asked += 1
        return 1

    CpuPool(4).run(range(1000), lambda _item: None, skip=never_skip, needs=needs)

    assert asked < 2 * 1000


def test_a_job_may_queue_several_items_to_follow_it() -> None:
    """Test that the items a job returns are each queued by their priority, and in the order given among equals."""
    started: list[tuple[int, str]] = []

    def work(item: tuple[int, str]) -> Successors[tuple[int, str]]:
        started.append(item)
        return Several([(1, "first"), (1, "second"), (0, "urgent")]) if item[1] == "splits" else None

    CpuPool(1).run([(0, "splits"), (1, "queued")], work, skip=never_skip, priority=lambda item: (item[0],))

    assert started == [(0, "splits"), (0, "urgent"), (1, "queued"), (1, "first"), (1, "second")]


def test_a_tuple_returned_by_a_job_is_one_item() -> None:
    """Test that a job returning a tuple, rather than Several, queues it as a single item."""
    started: list[tuple[int, ...]] = []

    def work(item: tuple[int, ...]) -> tuple[int, ...] | None:
        started.append(item)
        return (1, 2) if item == (0,) else None

    items: list[tuple[int, ...]] = [(0,)]
    CpuPool(1).run(items, work, skip=never_skip)

    assert started == [(0,), (1, 2)]


def test_the_branches_of_a_chain_run_at_once_and_the_last_to_end_joins_them() -> None:
    """Test that several items a job returns run at once on the free CPUs, each holding one, and can be joined."""
    branches = 3
    all_started = threading.Barrier(branches, timeout=TOOL_STOP_TIMEOUT)
    lock = threading.Lock()
    left = branches
    held: list[int] = []
    started: list[str] = []

    def work(item: str) -> Successors[str]:
        nonlocal left

        with lock:
            started.append(item)

        if item == "split":
            return Several(f"branch {i}" for i in range(branches))

        if item.startswith("branch"):
            held.append(job_cpus())
            _ = all_started.wait()

            with lock:
                left -= 1
                return "joined" if left == 0 else None

        return None

    CpuPool(4).run(["split"], work, skip=never_skip, last=lambda item: item == "joined")

    assert held == [1] * branches
    assert started[0] == "split"
    assert started[-1] == "joined"
    assert started.count("joined") == 1


def test_items_skip_rejects_are_dropped_once_each() -> None:
    """Test that each item skip rejects is passed to dropped once, however it comes to be rejected.

    With CPUs to spare, the items queued that skip rejects are dropped before the last job takes its share.
    """
    dropped: list[int] = []
    started: list[int] = []

    CpuPool(8).run(
        [1, 2, 3, 4],
        started.append,
        skip=lambda item: item % 2 == 0,
        dropped=dropped.append,
    )

    assert sorted(started) == [1, 3]
    assert sorted(dropped) == [2, 4]


def test_a_skipped_branch_is_dropped_and_the_rest_run() -> None:
    """Test that a branch skip rejects as it comes up is dropped, while its siblings run."""
    started: list[str] = []
    dropped: list[str] = []

    def work(item: str) -> Successors[str]:
        started.append(item)
        return Several(["a", "b", "c"]) if item == "split" else None

    CpuPool(1).run(["split"], work, skip=lambda item: item == "b", dropped=dropped.append)

    assert started == ["split", "a", "c"]
    assert dropped == ["b"]


def test_a_failed_branch_drops_the_branches_not_started() -> None:
    """Test that a branch's failure ends the run, and the items still queued are dropped rather than started."""
    started: list[str] = []
    dropped: list[str] = []

    def work(item: str) -> Successors[str]:
        started.append(item)

        if item == "split":
            return Several(["fails", "second", "third"])

        message = "failed"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError):
        CpuPool(1).run(
            ["split", "other"], work, skip=never_skip, dropped=dropped.append, priority=lambda item: (item == "other",)
        )

    assert started == ["split", "fails"]
    assert dropped == ["second", "third", "other"]


@pytest.mark.parametrize("branch_priority", [-1, 2])
def test_branches_wait_behind_an_item_waiting_for_cpus(branch_priority: int) -> None:
    """Test that branches queued while an item waits for the CPUs it needs start only after it, whatever their order.

    The item needing three CPUs of three comes up while two jobs run. One of them returns the branches as it ends,
    which wait with it until the other ends.
    """
    started: list[str] = []
    held: dict[str, int] = {}
    lock = threading.Lock()
    branches_queued = threading.Event()
    order = {"split": 0, "small": 0, "big": 1, "branch": branch_priority}

    def priority(item: str) -> tuple[int]:
        # The run asks an item's priority as it queues it.
        if item == "branch 3":
            branches_queued.set()

        return (order[item.split(maxsplit=1)[0]],)

    def work(item: str) -> Successors[str]:
        with lock:
            started.append(item)
            held[item] = job_cpus()

        if item == "split":
            return Several(f"branch {i}" for i in range(4))

        if item == "small":
            # It ends only once the branches are queued, freeing the last CPU the big item needs.
            _ = branches_queued.wait(TOOL_STOP_TIMEOUT)

        return None

    CpuPool(3).run(
        ["split", "small", "big"],
        work,
        skip=never_skip,
        priority=priority,
        last=lambda item: item == "big",
        needs=lambda item: 3 if item == "big" else 1,
    )

    assert sorted(started[:2]) == ["small", "split"]
    # The branches start together once the big item ends, so the order they are recorded in is the threads'.
    assert started[2] == "big"
    assert sorted(started[3:]) == [f"branch {i}" for i in range(4)]
    assert held["big"] == 3


def test_queued_fillers_do_not_shrink_a_last_jobs_share() -> None:
    """Test that items filler marks, queued after a last job, don't count among the chains the spare CPUs are shared by.

    They start once it ends, each on one CPU.
    """
    held: dict[str, int] = {}
    lock = threading.Lock()

    def work(item: str) -> None:
        with lock:
            held[item] = job_cpus()

    CpuPool(4).run(
        ["final", "filler 1", "filler 2"],
        work,
        skip=never_skip,
        last=lambda item: item == "final",
        filler=lambda item: item.startswith("filler"),
    )

    assert held == {"final": 4, "filler 1": 1, "filler 2": 1}


def test_a_running_filler_does_not_shrink_a_last_jobs_share() -> None:
    """Test that a filler running when a last job starts leaves it every free CPU, as it is no chain to share them."""
    held: dict[str, int] = {}
    final_started = threading.Event()

    def work(item: str) -> None:
        held[item] = job_cpus()

        if item == "filler":
            _ = final_started.wait(TOOL_STOP_TIMEOUT)
        else:
            final_started.set()

    CpuPool(4).run(
        ["filler", "final"],
        work,
        skip=never_skip,
        last=lambda item: item == "final",
        filler=lambda item: item == "filler",
    )

    assert held == {"filler": 1, "final": 3}


def test_queued_items_are_dropped_even_if_a_rule_raises() -> None:
    """Test that the items still queued are dropped when one of the run's rules raises on the scheduler's thread."""
    dropped: list[int] = []

    def skip(item: int) -> bool:
        if item == 2:
            message = "bug"
            raise RuntimeError(message)

        return False

    with pytest.raises(RuntimeError):
        CpuPool(1).run([1, 2, 3], lambda _item: None, skip=skip, dropped=dropped.append)

    assert dropped == [3]
