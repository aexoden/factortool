# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running jobs on a shared set of CPUs."""

from __future__ import annotations

import concurrent.futures
import contextlib
import threading
import time

from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

import pytest

from loguru import logger

from factortool.interrupt import Interrupted
from factortool.jobs import CpuHold, CpuPool, Duration, Several, Successors, job_cpus, limit_threads

from .helpers import TOOL_STOP_TIMEOUT, fake_time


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


def test_work_limited_to_some_threads_gets_no_more() -> None:
    """Test that work limited to some threads gets no more than them, nor more than its job's CPUs."""
    with CpuPool(4).job(3), limit_threads(2):
        assert job_cpus() == 2

        with limit_threads(5):
            assert job_cpus() == 2

        with limit_threads(1):
            assert job_cpus() == 1


def test_a_job_needing_more_cpus_than_are_free_waits_for_them_ahead_of_the_rest() -> None:
    """Test that an item needing several CPUs waits for them, and nothing queued after it starts meanwhile.

    Even an item a job returns, ordered ahead of the waiting one, waits behind it.
    """
    started: list[str] = []
    held: dict[str, int] = {}
    lock = threading.Lock()
    smalls_started = threading.Barrier(3, timeout=TOOL_STOP_TIMEOUT)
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

        if item.startswith("small"):
            # A thread may run its job well after the pool starts it, so none ends before all have been recorded.
            _ = smalls_started.wait()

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


class PastWaiting:
    """A run where an item needing every CPU, "big", waits behind others, which may start past it.

    Items are started in the order given, all on one CPU but big, the last of its chain, and any whose name starts with
    "last", the last of theirs. Each job records whether it started before big, which, as big holds every CPU, it did
    only if it started while big waited. The pool's clock stands still unless a test moves it.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cpus: int = 3) -> None:
        """Initialize the run, with the pool's clock at zero."""
        self.cpus: int = cpus
        self.now: float = 0.0
        self.lock: threading.Lock = threading.Lock()
        self.big_started: threading.Event = threading.Event()
        self.before_big: dict[str, bool] = {}
        self.held: dict[str, int] = {}
        self.dropped: list[str] = []
        self.asked: dict[str, threading.Event] = {}

        # How far the clock moves on as each duration is asked, as asking takes time.
        self.ask_takes: float = 0.0

        # The item needing every CPU that the others are recorded as starting before or after.
        self.waiting: str = "big"
        monkeypatch.setattr("factortool.jobs.time", fake_time(monotonic=lambda: self.now), raising=True)

    def asked_for(self, item: str) -> threading.Event:
        """Give the event set once an item's duration is asked.

        Returns:
            threading.Event: The event.
        """
        with self.lock:
            return self.asked.setdefault(item, threading.Event())

    def run(
        self,
        items: list[str],
        durations: dict[str, float | Duration | None] | None,
        *,
        order: list[str] | None = None,
        follows: dict[str, str] | None = None,
        skip: Callable[[str], bool] = never_skip,
        needs: Callable[[str], int] | None = None,
        hold: Callable[[str], None] | None = None,
    ) -> None:
        """Run the items, those whose name starts with "filler" as fillers.

        Args:
            items: The items.
            durations: Each item's estimate, a number for one likely to take as long at most, or None for no duration
                rule.
            order: The order the items, and those their jobs return, start in, by default as given.
            follows: The item each item's job returns, if any.
            skip: Which items to skip.
            needs: What each item needs, by default every CPU for big and one for the rest.
            hold: Called in each job before it ends.
        """
        follows = follows or {}
        ranks = order or [*items, *follows.values()]

        def work(item: str) -> str | None:
            if item == self.waiting:
                self.big_started.set()

            with self.lock:
                self.before_big[item] = not self.big_started.is_set() or item == self.waiting
                self.held[item] = job_cpus()

            if hold is not None:
                hold(item)

            return follows.get(item)

        def duration(item: str) -> Duration | None:
            self.asked_for(item).set()

            if self.ask_takes:
                self.now += self.ask_takes

            estimate = None if durations is None else durations.get(item)

            if estimate is None or isinstance(estimate, Duration):
                return estimate

            return Duration(estimate, estimate)

        CpuPool(self.cpus).run(
            items,
            work,
            skip=skip,
            priority=lambda item: (ranks.index(item),),
            last=lambda item: item == "big" or item.startswith("last"),
            needs=needs or (lambda item: self.cpus if item == "big" else 1),
            dropped=self.dropped.append,
            filler=lambda item: item.startswith("filler"),
            duration=None if durations is None else duration,
        )

    def started_past(self) -> set[str]:
        """Give the items that started while big waited.

        Returns:
            set[str]: The items, but those running before it came up.
        """
        return {
            item
            for item, before in self.before_big.items()
            if before and item not in {self.waiting, "running", "unknown"}
        }


def test_a_short_item_starts_past_a_waiting_one_which_still_starts_first_once_its_cpus_are_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that an item due to end before a waiting one could start runs meanwhile on a CPU it can't use.

    Big comes up while the running item, due to end in 100s, holds a CPU it needs. The short item, of 10s, starts on one
    of the CPUs free, holding just it, but not the item queued after it, which has no estimate, and starts only after
    big, though big still lacks CPUs once the short item ends.
    """
    run = PastWaiting(monkeypatch)
    run.run(["running", "big", "short", "after"], {"running": 100.0, "short": 10.0})

    assert run.started_past() == {"short"}
    assert run.before_big["after"] is False
    assert run.held == {"running": 1, "big": 3, "short": 1, "after": 1}


def test_nothing_starts_past_a_waiting_item_without_a_duration_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that without durations an item waiting for CPUs keeps everything queued after it waiting, as before."""
    run = PastWaiting(monkeypatch)
    run.run(["running", "big", "short"], None)

    assert run.started_past() == set()
    assert run.held == {"running": 1, "big": 3, "short": 1}


def test_an_item_too_long_to_end_before_a_waiting_one_could_start_does_not_start_past_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that an item estimated to end after a waiting one could start waits behind it, unlike a later one that fits.

    Ending exactly when the waiting item could start is soon enough.
    """
    run = PastWaiting(monkeypatch)
    run.run(["running", "big", "long", "exact"], {"running": 100.0, "long": 101.0, "exact": 100.0})

    assert run.started_past() == {"exact"}


def test_nothing_starts_past_a_waiting_item_lacking_the_cpus_of_a_job_with_no_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a waiting item lacking a CPU held by a job with no estimate isn't taken ever to start, however short.

    Big lacks two CPUs, one held by a job due to end within a second and the other by one with no estimate. Once one
    has ended, the clock has moved on, so that nothing fits before the other could end either.
    """
    run = PastWaiting(monkeypatch)
    asked = 0

    def needs(item: str) -> int:
        nonlocal asked

        if item == "big":
            asked += 1
            run.now = 0.0 if asked == 1 else 0.8

        return 3 if item == "big" else 1

    run.run(["running", "unknown", "big", "short"], {"running": 1.0, "short": 0.5}, needs=needs)

    assert run.started_past() == set()


@pytest.mark.parametrize(("estimate", "started_past"), [(5.0, set[str]()), (50.0, {"short"})])
def test_a_job_running_past_its_estimate_is_not_taken_to_end(
    monkeypatch: pytest.MonkeyPatch, estimate: float, started_past: set[str]
) -> None:
    """Test that a job still running after it was due to end may run on indefinitely, so nothing starts on its account.

    Big first lacks the CPUs of two jobs, one with no estimate. Once that one ends, 10s later, big lacks only the CPU
    of the other, which by then is past an estimate of 5s, though not one of 50s, which leaves time for the short item.
    """
    run = PastWaiting(monkeypatch)
    asked = 0
    asked_again = threading.Event()

    def needs(item: str) -> int:
        nonlocal asked

        if item != "big":
            return 1

        asked += 1

        if asked == 2:
            # Big is asked again as the job with no estimate has ended, and the clock moves on before it is decided.
            run.now = 10.0
            asked_again.set()

        return 3

    def hold(item: str) -> None:
        # It is still running when big is asked again.
        if item == "running":
            _ = asked_again.wait(TOOL_STOP_TIMEOUT)

    run.run(["running", "unknown", "big", "short"], {"running": estimate, "short": 10.0}, needs=needs, hold=hold)

    assert run.started_past() == started_past


def test_several_items_start_past_a_waiting_one_while_they_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each queued item that fits in turn starts past a waiting one, until no CPUs are free, and is logged.

    An item too long is passed over for those after it.
    """
    run = PastWaiting(monkeypatch, cpus=5)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="DEBUG")

    try:
        run.run(
            ["running", "big", "first", "long", "second", "third", "fourth", "fifth"],
            {"running": 100.0, "first": 10.0, "long": 150.0, "second": 20.0, "third": 30.0, "fourth": 40.0},
        )
    finally:
        logger.remove(sink)

    assert run.started_past() == {"first", "second", "third", "fourth"}
    assert run.held["big"] == 5
    assert any(message.startswith("Started 4 jobs past a job waiting for CPUs") for message in messages)


@pytest.mark.parametrize(("estimate", "started_past"), [(10.0, {"short", "next"}), (None, {"short"})])
def test_an_item_following_one_started_past_a_waiting_one_waits_behind_it_unless_it_fits_too(
    monkeypatch: pytest.MonkeyPatch, estimate: float | None, started_past: set[str]
) -> None:
    """Test that the item returned by a job started past a waiting one is queued as any other.

    It is ordered ahead of big, but starts before it only if it too is estimated to end before big could start. The
    running item ends only once it has been considered.
    """
    run = PastWaiting(monkeypatch)

    def hold(item: str) -> None:
        if item == "running":
            _ = run.asked_for("next").wait(TOOL_STOP_TIMEOUT)

    run.run(
        ["running", "big", "short"],
        {"running": 100.0, "short": 10.0, "next": estimate},
        order=["running", "next", "big", "short"],
        follows={"short": "next"},
        hold=hold,
    )

    assert run.started_past() == started_past


def test_an_item_skip_rejects_does_not_start_past_a_waiting_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that an item that would fit past a waiting one is still skipped if skip rejects it, and dropped once."""
    run = PastWaiting(monkeypatch)
    run.run(
        ["running", "big", "skipped", "short"],
        {"running": 100.0, "skipped": 10.0, "short": 10.0},
        skip=lambda item: item == "skipped",
    )

    assert run.started_past() == {"short"}
    assert "skipped" not in run.before_big
    assert run.dropped == ["skipped"]


def test_fillers_start_past_a_waiting_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that items filling CPUs nothing else wants start past a waiting one if they fit, each on one CPU."""
    run = PastWaiting(monkeypatch, cpus=4)
    run.run(["running", "big", "filler 1", "filler 2"], {"running": 100.0, "filler 1": 60.0, "filler 2": 60.0})

    assert run.started_past() == {"filler 1", "filler 2"}
    assert run.held["filler 1"] == run.held["filler 2"] == 1


def test_a_last_job_started_past_a_waiting_item_holds_just_what_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the last job of a chain started past a waiting item holds the CPUs it needs, not a share of the rest.

    Started otherwise, it would take every CPU free.
    """
    run = PastWaiting(monkeypatch, cpus=6)
    run.run(
        ["running", "big", "last short", "short"],
        {"running": 100.0, "last short": 10.0, "short": 10.0},
        needs=lambda item: {"big": 6, "last short": 2}.get(item, 1),
    )

    assert run.started_past() == {"last short", "short"}
    assert run.held["last short"] == 2


def test_an_item_must_end_by_the_waiting_items_start_from_when_it_would_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the time asking durations takes counts against the items started past a waiting one.

    Each ask takes 3s. The running item, asked as it starts, is due to end at 103s, when big could start. The first
    item, asked at 6s, ends by then, but the second, asked at 9s, would end a second late, though its 95s are within
    the 100s left when big came up; the third, asked at 12s, fits.
    """
    run = PastWaiting(monkeypatch)
    run.ask_takes = 3.0
    run.run(
        ["running", "big", "first", "second", "third"],
        {"running": 100.0, "first": 50.0, "second": 95.0, "third": 90.0},
    )

    assert run.started_past() == {"first", "third"}


def test_the_waiting_item_is_taken_to_start_once_the_running_jobs_likely_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the running jobs are taken to end when they likely do, not as late as they might, and others at worst.

    The running item likely takes 10s, though it may take 100s, so only an item sure to take at most 5s starts past
    big, and not one of 50s.
    """
    run = PastWaiting(monkeypatch)
    run.run(
        ["running", "big", "medium", "short"],
        {"running": Duration(10.0, 100.0), "medium": Duration(1.0, 50.0), "short": Duration(1.0, 5.0)},
    )

    assert run.started_past() == {"short"}


def test_a_job_started_past_a_waiting_item_failing_drops_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a job started past a waiting item that raises ends the run, which drops the waiting item once."""
    run = PastWaiting(monkeypatch)

    def hold(item: str) -> None:
        if item == "short":
            message = "failed"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError):
        run.run(["running", "big", "short"], {"running": 100.0, "short": 10.0}, hold=hold)

    assert run.started_past() == {"short"}
    assert run.dropped == ["big"]


def test_a_waiting_item_needing_more_once_jobs_started_past_it_waits_for_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a waiting item whose need grows after a job started past it waits for the CPUs it then needs."""
    run = PastWaiting(monkeypatch, cpus=4)
    asked = 0

    def needs(item: str) -> int:
        nonlocal asked

        if item != "big":
            return 1

        asked += 1
        return 3 if asked == 1 else 4

    run.run(["running", "unknown", "big", "short"], {"running": 100.0, "unknown": 100.0, "short": 10.0}, needs=needs)

    assert run.started_past() == {"short"}
    assert run.held["big"] == 4
    assert asked > 1


def test_the_next_item_to_wait_once_one_is_skipped_has_items_start_past_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that once a waiting item is skipped, the next to need more CPUs than are free waits in its place.

    Big is skipped once the short item started past it has run, and the second big item, coming up next, waits while
    the running item holds a CPU, and an item needing two starts past it.
    """
    run = PastWaiting(monkeypatch)
    run.waiting = "second big"
    skipped = threading.Event()

    def skip(item: str) -> bool:
        if item == "big" and "short" in run.before_big:
            skipped.set()
            return True

        return False

    def hold(item: str) -> None:
        if item == "running":
            _ = skipped.wait(TOOL_STOP_TIMEOUT)

    run.run(
        ["running", "big", "short", "second big", "pair"],
        {"running": 100.0, "short": 10.0, "pair": 10.0},
        skip=skip,
        needs=lambda item: {"big": 3, "second big": 3, "pair": 2}.get(item, 1),
        hold=hold,
    )

    assert run.dropped == ["big"]
    assert run.started_past() == {"short", "pair"}
    assert run.held["second big"] == 3


def test_a_chain_started_past_a_waiting_item_never_runs_past_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each item of a chain starts past a waiting one, round after round, only while it ends by its start.

    Each link takes 30s, and big could start at 100s, so the fourth, which would end at 120s, waits behind it.
    """
    run = PastWaiting(monkeypatch)
    starts: dict[str, float] = {}

    def hold(item: str) -> None:
        if item == "running":
            # It runs until the fourth link has been considered.
            _ = run.asked_for("link 4").wait(TOOL_STOP_TIMEOUT)
        elif item.startswith("link"):
            starts[item] = run.now
            run.now += 30.0

    run.run(
        ["running", "big", "link 1"],
        {"running": 100.0, **{f"link {i}": 30.0 for i in range(1, 5)}},
        follows={f"link {i}": f"link {i + 1}" for i in range(1, 4)},
        hold=hold,
    )

    assert run.started_past() == {"link 1", "link 2", "link 3"}
    assert all(starts[item] + 30.0 <= 100.0 for item in run.started_past())


def test_an_item_that_no_longer_fits_once_skip_is_asked_is_left_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the time skip takes counts too: an item that would no longer end in time waits behind, not dropped."""
    run = PastWaiting(monkeypatch)

    def skip(item: str) -> bool:
        if item == "short" and not run.big_started.is_set():
            run.now = 95.0

        return False

    run.run(["running", "big", "short"], {"running": 100.0, "short": 10.0}, skip=skip)

    assert run.started_past() == set()
    assert run.before_big["short"] is False
    assert run.dropped == []


class ListSupply:
    """A supply giving its batches of items in turn, one each request, then none, recording what it was told."""

    def __init__(self, batches: list[list[int]], *, wanted_below: int = 1_000_000) -> None:
        """Give the batches in turn, whenever fewer chains than wanted_below are left."""
        self.batches: list[list[int]] = batches
        self.wanted_below: int = wanted_below
        self.chains: list[int] = []
        self.asked: list[int] = []
        self.release: threading.Event = threading.Event()
        self.release.set()
        self.abandoned: bool = False

        # Whether a request gives its CPU back while it waits to be released, and what it does with the CPU again.
        self.gives_back: bool = False
        self.then: Callable[[], None] | None = None
        self.futures: list[concurrent.futures.Future[Iterable[int]]] = []
        self.holds: list[CpuHold] = []
        self._executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(1)

    @property
    def live(self) -> bool:
        """Whether a batch is left to give."""
        return bool(self.batches)

    def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[int]] | None:
        """Give the next batch once released, if any is left and few enough chains are.

        Returns:
            Future[Iterable[int]] | None: The batch, or None.
        """
        self.asked.append(chains)

        if not self.batches or chains >= self.wanted_below:
            return None

        self.chains.append(chains)
        self.holds.append(hold)
        batch = self.batches.pop(0)

        def get() -> Iterable[int]:
            with hold.released() if self.gives_back else contextlib.nullcontext():
                _ = self.release.wait(TOOL_STOP_TIMEOUT)

            if self.then is not None:
                self.then()

            return batch

        future = self._executor.submit(get)
        self.futures.append(future)

        return future

    def abandon(self) -> None:
        """Record that the request underway was abandoned, releasing it."""
        self.abandoned = True
        self.release.set()


def test_a_supply_adds_items_until_it_gives_no_more() -> None:
    """Test that the items a supply gives run with those given, and the run ends once it has nothing more to give."""
    supply = ListSupply([[3, 4], [5]])
    ran: list[int] = []
    lock = threading.Lock()

    def work(item: int) -> None:
        with lock:
            ran.append(item)

    CpuPool(2).run([1, 2], work, skip=never_skip, supply=supply)

    assert sorted(ran) == [1, 2, 3, 4, 5]
    assert not supply.live


def test_a_supply_is_told_the_chains_left() -> None:
    """Test that a supply is told the chains not yet at their last job, and so can decline while many are left."""
    supply = ListSupply([[10]], wanted_below=1)

    def work(item: int) -> Successors[int]:
        return item + 100 if item < 3 else None

    CpuPool(3).run([1], work, skip=never_skip, last=lambda item: item >= 100, supply=supply)

    # Asked first as the chain given starts, then given its items only once that chain is at its last job.
    assert supply.asked[0] == 1
    assert supply.chains == [0]
    assert not supply.live


def test_a_supply_that_gives_nothing_is_asked_again_only_once_a_job_ends() -> None:
    """Test that a request that got no items isn't repeated while the jobs running are as they were."""
    running = threading.Event()
    asked_while_running: list[int] = []

    class WatchingSupply(ListSupply):
        @override
        def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[int]] | None:
            if running.is_set():
                asked_while_running.append(chains)

            return super().request(chains, hold)

    empty: list[list[int]] = [[] for _ in range(100)]
    supply = WatchingSupply([*empty, [2]])

    def work(item: int) -> None:
        if item == 1:
            running.set()
            time.sleep(0.1)
            running.clear()

    CpuPool(2).run([1], work, skip=never_skip, supply=supply)

    # Asked at most once while the one job ran (as it started), then in turn as nothing ran, until none were left.
    assert len(asked_while_running) <= 1
    assert not supply.live


def test_a_supply_is_not_asked_while_an_item_waits_for_cpus() -> None:
    """Test that a request doesn't take the CPUs an item is waiting for."""
    started: list[int] = []
    waited: list[bool] = []

    class WatchingSupply(ListSupply):
        @override
        def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[int]] | None:
            waited.append(1 in started and 2 not in started)
            return super().request(chains, hold)

    def work(item: int) -> None:
        started.append(item)

        if item == 1:
            time.sleep(0.05)

    CpuPool(2).run(
        [1, 2], work, skip=never_skip, needs=lambda item: 2 if item == 2 else 1, supply=WatchingSupply([[3]])
    )

    assert not any(waited)
    assert sorted(started) == [1, 2, 3]


def test_a_supply_may_take_a_cpu_ahead_of_the_items_queued() -> None:
    """Test that a supply asked before the items queued start may have a CPU ahead of them, told of them as chains."""
    supply = ListSupply([[10]], wanted_below=3)
    supply.release.clear()
    ended: list[int] = []
    started_after: dict[int, list[int]] = {}

    def work(item: int) -> None:
        started_after[item] = list(ended)

        if item == 2:
            supply.release.set()

        time.sleep(0.02)
        ended.append(item)

    CpuPool(2).run([1, 2], work, skip=never_skip, supply=supply)

    # Both items were left as it took one of the two CPUs, so they ran in turn on the other, and then its item.
    assert supply.chains == [2]
    assert started_after[2] == [1]
    assert sorted(started_after) == [1, 2, 10]


def test_a_supply_may_take_the_one_cpu_free_ahead_of_an_item_queued() -> None:
    """Test that, as one job ends at a time, a supply may take the CPU it frees ahead of the items still queued."""
    supply = ListSupply([[100]], wanted_below=4)

    def work(item: int) -> None:
        time.sleep(0.005 * (item % 3 + 1))

    CpuPool(2).run(list(range(10)), work, skip=never_skip, supply=supply)

    # Asked with items still queued, once a job had ended and freed a single CPU.
    assert supply.chains
    assert 0 < supply.chains[0] < 4


def test_a_supply_is_not_asked_ahead_of_an_item_that_would_then_lack_cpus() -> None:
    """Test that a request isn't made ahead of the next item queued if that item would then have to wait for CPUs."""
    supply = ListSupply([[10]], wanted_below=3)

    def work(_item: int) -> None:
        pass

    CpuPool(2).run([1], work, skip=never_skip, needs=lambda item: 2 if item == 1 else 1, supply=supply)

    # Asked only once the item needing both CPUs had started, and one of them had come free.
    assert supply.asked[0] == 0


def test_a_request_of_a_supply_holds_a_cpu() -> None:
    """Test that a request underway holds a CPU, which no job runs on until its items are got."""
    supply = ListSupply([[10]])
    supply.release.clear()
    running = 0
    most = 0
    lock = threading.Lock()

    def work(item: int) -> Successors[int]:
        nonlocal running, most

        with lock:
            running += 1
            most = max(most, running)

        time.sleep(0.05)

        with lock:
            running -= 1

        if item == 3:
            supply.release.set()

        return Several([2, 3]) if item == 1 else None

    CpuPool(2).run([1], work, skip=never_skip, supply=supply)

    assert most == 1


def test_a_request_that_gives_its_cpu_back_lets_a_job_run_on_it() -> None:
    """Test that a request giving its CPU back while it waits lets the jobs queued run on every CPU meanwhile."""
    supply = ListSupply([[10]])
    supply.release.clear()
    supply.gives_back = True
    running = 0
    most = 0
    lock = threading.Lock()

    def work(item: int) -> Successors[int]:
        nonlocal running, most

        with lock:
            running += 1
            most = max(most, running)

        time.sleep(0.05)

        with lock:
            running -= 1

        if item == 3:
            supply.release.set()

        return Several([2, 3]) if item == 1 else None

    CpuPool(2).run([1], work, skip=never_skip, supply=supply)

    assert most == 2


def test_a_request_takes_a_cpu_back_ahead_of_the_items_queued() -> None:
    """Test that a request done waiting takes the first CPU free again, before the items queued, and holds it.

    On one CPU, the request is asked first, gives its CPU back, and 1 runs on it, ending its wait. It then wants the CPU
    again, which it gets as 1 ends, ahead of 2, which starts only once the request has ended.
    """
    supply = ListSupply([[3]])
    supply.release.clear()
    supply.gives_back = True
    events: list[str] = []
    watcher = RecordingWatcher()

    def then() -> None:
        events.append("request")
        time.sleep(0.05)

    supply.then = then

    def work(item: int) -> None:
        events.append(f"start {item}")

        if item == 1:
            supply.release.set()

            # Once the request wants its CPU back, it waits at least as long as 1 takes to end.
            while not supply.holds[0]._wanted:
                time.sleep(0.001)

            time.sleep(0.05)

        events.append(f"end {item}")

    CpuPool(1).run([1, 2], work, skip=never_skip, supply=supply, watcher=watcher)

    assert events == ["start 1", "end 1", "request", "start 2", "end 2", "start 3", "end 3"]
    assert supply.holds[0].regaining >= 0.04
    assert (None, 0, None) in watcher.jobs
    assert [cpus for item, cpus, _ in watcher.jobs if item is None] == [1, 0, 1]
    assert not watcher.running


def test_a_request_takes_a_cpu_back_ahead_of_an_item_waiting_for_cpus() -> None:
    """Test that a request done waiting takes a CPU free again even ahead of an item waiting for several.

    On two CPUs, the request takes one and 1 the other. The request gives its CPU back, which 2, needing both, waits for
    along with 1's. The request then wants it again while 1 runs, and has it at once, ahead of 2, which starts only once
    the request has ended.
    """
    supply = ListSupply([[3]])
    supply.release.clear()
    supply.gives_back = True
    events: list[str] = []
    lock = threading.Lock()

    def then() -> None:
        with lock:
            events.append("request")

    supply.then = then

    def work(item: int) -> None:
        with lock:
            events.append(f"start {item}")

        if item == 1:
            supply.release.set()

            while not supply.holds[0]._wanted:
                time.sleep(0.001)

            time.sleep(0.05)

        with lock:
            events.append(f"end {item}")

    CpuPool(2).run([1, 2], work, skip=never_skip, needs=lambda item: 2 if item == 2 else 1, supply=supply)

    assert events.index("request") < events.index("start 2")


def test_a_request_counts_the_time_no_job_runs_while_it_is_underway() -> None:
    """Test that the time a request is underway with no job running is counted as idle."""
    supply = ListSupply([[3]], wanted_below=1)

    def then() -> None:
        time.sleep(0.1)

    supply.then = then

    CpuPool(2).run([1], lambda _item: None, skip=never_skip, supply=supply)

    assert supply.holds[0].idle >= 0.05


def test_a_request_does_not_count_the_time_a_job_runs_while_it_is_underway() -> None:
    """Test that the time a request is underway while a job runs isn't counted as idle, as CPUs aren't then idle."""
    supply = ListSupply([[3]])
    supply.release.clear()

    def work(item: int) -> None:
        if item == 1:
            # The request starts with this job and ends as it ends.
            time.sleep(0.1)
            supply.release.set()

    CpuPool(2).run([1], work, skip=never_skip, supply=supply)

    assert supply.holds[0].idle < 0.05


def test_a_request_waiting_for_its_cpu_again_is_let_go_when_a_rule_raises() -> None:
    """Test that a request given its CPU back doesn't wait for one again once a rule's exception has ended the run."""
    supply = ListSupply([[3]])
    supply.release.clear()
    supply.gives_back = True

    def priority(item: int) -> tuple[int]:
        if item == 2:
            message = "rule failed"
            raise RuntimeError(message)

        return (item,)

    def work(item: int) -> Successors[int]:
        while not supply.chains:
            time.sleep(0.01)

        return 2 if item == 1 else None

    with pytest.raises(RuntimeError, match="rule failed"):
        CpuPool(1).run([1], work, skip=never_skip, priority=priority, supply=supply)

    done, _ = concurrent.futures.wait(supply.futures, timeout=TOOL_STOP_TIMEOUT)

    assert supply.abandoned
    assert len(done) == len(supply.futures) == 1


def test_a_hold_closed_before_it_is_given_back_lets_its_request_go_on() -> None:
    """Test that a request that gives its CPU back only after its run has ended goes on without waiting for one."""
    hold = CpuHold()
    hold.close()
    done = threading.Event()

    def give_back() -> None:
        with hold.released():
            pass

        done.set()

    thread = threading.Thread(target=give_back, daemon=True)
    thread.start()

    assert done.wait(TOOL_STOP_TIMEOUT)


def test_last_jobs_hold_just_what_they_need_while_a_supply_is_live() -> None:
    """Test that the spare CPUs are kept for the items to come rather than shared among the last jobs."""
    supply = ListSupply([[2]], wanted_below=0)
    held: dict[int, int] = {}

    def work(item: int) -> None:
        held[item] = job_cpus()

    CpuPool(4).run([1], work, skip=never_skip, supply=supply)

    assert held == {1: 1}

    held.clear()
    CpuPool(4).run([1], work, skip=never_skip, supply=ListSupply([]))

    assert held == {1: 4}


def test_a_failed_request_ends_the_run() -> None:
    """Test that a supply's request that raises ends the run, the jobs running finishing, and is raised."""

    class FailingSupply(ListSupply):
        @override
        def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[int]] | None:
            future: concurrent.futures.Future[Iterable[int]] = concurrent.futures.Future()
            future.set_exception(RuntimeError("fetch failed"))
            self.batches.clear()
            return future

    ran: list[int] = []
    dropped: list[int] = []

    def work(item: int) -> None:
        ran.append(item)

    def work_branching(item: int) -> Successors[int]:
        work(item)
        return Several([2, 3]) if item == 1 else None

    with pytest.raises(RuntimeError, match="fetch failed"):
        CpuPool(2).run([1], work_branching, skip=never_skip, dropped=dropped.append, supply=FailingSupply([[4]]))

    assert ran == [1]
    assert dropped == [2, 3]


def test_items_supplied_after_a_job_fails_are_dropped() -> None:
    """Test that the items of a request underway as a job fails are dropped rather than started."""
    supply = ListSupply([[3, 4]])
    supply.release.clear()
    dropped: list[int] = []

    def work(item: int) -> None:
        if item == 1:
            # The request is underway, held until abandoned.
            while not supply.chains:
                time.sleep(0.01)

            message = "tool failed"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="tool failed"):
        CpuPool(2).run([1], work, skip=never_skip, dropped=dropped.append, supply=supply)

    assert supply.abandoned
    assert sorted(dropped) == [3, 4]


def test_a_request_underway_is_abandoned_when_a_rule_raises() -> None:
    """Test that a run ended by one of its rules raising abandons the supply's request underway."""
    supply = ListSupply([[3]])
    supply.release.clear()

    def priority(item: int) -> tuple[int]:
        if item == 2:
            # The request was made as the first item started, and is held until abandoned.
            message = "rule failed"
            raise RuntimeError(message)

        return (item,)

    def work(item: int) -> Successors[int]:
        while not supply.chains:
            time.sleep(0.01)

        return 2 if item == 1 else None

    with pytest.raises(RuntimeError, match="rule failed"):
        CpuPool(2).run([1], work, skip=never_skip, priority=priority, supply=supply)

    assert supply.abandoned


class RecordingWatcher:
    """A watcher recording the jobs a run starts and ends (Watcher)."""

    def __init__(self) -> None:
        """Start with no jobs seen."""
        self.jobs: list[tuple[int | None, int, float | None]] = []
        self.running: set[int] = set()
        self.finished: list[int] = []
        self.events: list[tuple[str, int]] = []
        self.lock: threading.Lock = threading.Lock()

    def started(self, item: int | None, cpus: int, expected: float | None) -> int:
        """Record a job's start.

        Returns:
            int: Its key.
        """
        with self.lock:
            key = len(self.jobs)
            self.jobs.append((item, cpus, expected))
            self.running.add(key)
            self.events.append(("started", key))

        return key

    def ended(self, key: int) -> None:
        """Record a job's end."""
        with self.lock:
            self.running.remove(key)
            self.finished.append(key)
            self.events.append(("ended", key))


def test_a_watcher_is_told_of_each_job_with_its_cpus_and_expected_time() -> None:
    """Test that each job is told of as it starts, with its CPUs and likely duration, and as it ends."""
    watcher = RecordingWatcher()

    def duration(item: int) -> Duration:
        return Duration(float(item), 2.0 * item)

    CpuPool(4).run(
        [1, 2],
        lambda _item: None,
        skip=never_skip,
        last=lambda _item: False,
        duration=duration,
        watcher=watcher,
    )

    jobs = sorted(watcher.jobs, key=lambda x: x[0] or 0)
    assert [(item, cpus) for item, cpus, _ in jobs] == [(1, 1), (2, 1)]

    for item, _, expected in jobs:
        assert item is not None
        assert expected is not None
        assert expected == item
    assert not watcher.running
    assert sorted(watcher.finished) == [0, 1]


def test_a_watcher_is_told_of_a_request_as_a_job() -> None:
    """Test that a request of the supply is told of as a job of one CPU, with no item, until its items are got."""
    supply = ListSupply([[3]])
    watcher = RecordingWatcher()

    CpuPool(2).run([1], lambda _item: None, skip=never_skip, supply=supply, watcher=watcher)

    assert (None, 1, None) in watcher.jobs
    assert sorted(x[0] or 0 for x in watcher.jobs) == [0, 1, 3]
    assert not watcher.running


def test_a_watcher_is_told_every_job_ended_when_one_fails() -> None:
    """Test that a run ended by a job's exception tells the watcher of the end of every job it was told started."""
    watcher = RecordingWatcher()
    started = threading.Barrier(2, timeout=TOOL_STOP_TIMEOUT)

    def work(item: int) -> None:
        _ = started.wait()

        if item == 1:
            message = "tool failed"
            raise RuntimeError(message)

        time.sleep(0.05)

    with pytest.raises(RuntimeError, match="tool failed"):
        CpuPool(2).run([1, 2, 3], work, skip=never_skip, last=lambda _item: False, watcher=watcher)

    assert len(watcher.jobs) == 2
    assert not watcher.running


def test_a_watcher_is_told_a_job_ended_before_the_job_following_it_started() -> None:
    """Test that a job is told of as ended before the job taking its CPU is told of as started."""
    watcher = RecordingWatcher()

    CpuPool(1).run([1], lambda item: 2 if item == 1 else None, skip=never_skip, watcher=watcher)

    assert [item for item, _, _ in watcher.jobs] == [1, 2]
    assert watcher.events == [("started", 0), ("ended", 0), ("started", 1), ("ended", 1)]


def test_a_watcher_is_told_a_request_underway_ended_when_a_rule_raises() -> None:
    """Test that a run ended by one of its rules raising tells the watcher of the end of the request underway."""
    supply = ListSupply([[3]])
    supply.release.clear()
    watcher = RecordingWatcher()

    def priority(item: int) -> tuple[int]:
        if item == 2:
            message = "rule failed"
            raise RuntimeError(message)

        return (item,)

    def work(item: int) -> Successors[int]:
        while not supply.chains:
            time.sleep(0.01)

        return 2 if item == 1 else None

    with pytest.raises(RuntimeError, match="rule failed"):
        CpuPool(2).run([1], work, skip=never_skip, priority=priority, supply=supply, watcher=watcher)

    assert (None, 1, None) in watcher.jobs
    assert not watcher.running
