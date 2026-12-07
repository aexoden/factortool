# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Running factoring jobs at once, sharing a set of CPUs among them."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import heapq
import itertools
import math
import threading
import time

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, cast, final

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

from loguru import logger

from factortool.interrupt import Interrupted
from factortool.util import format_count


@dataclass(eq=False)
class RunLayout:
    """How a run was laid out: its job's CPUs and the most jobs running at once while it ran, its own included.

    Layouts compare by identity, as each is followed apart from any other with the same values.
    """

    cpus: int
    concurrent_jobs: int


@dataclass(frozen=True)
class _Job:
    """A job: the pool it runs in and the CPUs it holds."""

    pool: CpuPool
    cpus: int


@dataclass(frozen=True, order=True)
class _Queued[T]:
    """An item queued to run as a job, ordered by its priority and then by when it was queued."""

    priority: tuple[int, ...]
    order: int
    item: T = field(compare=False)


class Duration(NamedTuple):
    """How long a job is estimated to hold its CPUs, in seconds (CpuPool.run's duration)."""

    # How long it likely takes, at the low end of what is likely rather than above it.
    likely: float

    # The longest it is likely to take.
    longest: float


@dataclass(frozen=True)
class _Running:
    """A running job's CPUs, whether it is the last of its chain, and whether it counts as a chain short of its last.

    Where its duration is estimated, it also has the monotonic time by which it likely ends (Duration.likely).
    """

    cpus: int
    last: bool
    chain: bool
    ends: float | None = None


@final
class Several[T](tuple[T, ...]):
    """The items a job returns to follow it, where it returns more than one (CpuPool.run).

    A type of its own, so that an item that happens to be a tuple is never taken for several.
    """

    __slots__: tuple[()] = ()


# What a job returns to follow it: nothing, an item, or several.
type Successors[T] = T | Several[T] | None


# The job the current thread is running, if any.
_current_job: contextvars.ContextVar[_Job | None] = contextvars.ContextVar("job", default=None)


# The most threads the tools the current thread runs may use, whatever its job holds, if limited.
_thread_limit: contextvars.ContextVar[int | None] = contextvars.ContextVar("thread_limit", default=None)


def job_cpus() -> int:
    """The number of CPUs held by the job the current thread is running, and so the threads its tools may use.

    Returns:
        int: The job's CPUs, or one outside of a job, and no more than limit_threads allows inside it.
    """
    job = _current_job.get()

    if job is None:
        return 1

    limit = _thread_limit.get()

    return job.cpus if limit is None else max(1, min(job.cpus, limit))


@contextlib.contextmanager
def limit_threads(threads: int) -> Generator[None]:
    """Limit the tools run inside the block to some threads, while their job goes on holding all its CPUs.

    A limit inside another can only tighten it.

    Yields:
        None: Control, for the duration of the limited work.
    """
    outer = _thread_limit.get()
    token = _thread_limit.set(threads if outer is None else min(outer, threads))

    try:
        yield
    finally:
        _thread_limit.reset(token)


@contextlib.contextmanager
def watch_run() -> Generator[RunLayout | None]:
    """Follow the layout of a run made inside the block by the job the current thread is running.

    The layout's count of concurrent jobs keeps growing for as long as the block runs, so it is complete only once the
    block ends.

    Yields:
        RunLayout | None: The run's layout, or None outside of a job, where it isn't known.
    """
    job = _current_job.get()

    if job is None:
        yield None
        return

    with job.pool.watch(job.cpus) as layout:
        yield layout


class CpuPool:
    """A set of CPUs shared among the factoring jobs running at once, each holding at least one of them."""

    def __init__(self, cpus: int) -> None:
        """Initialize a pool of the given number of CPUs."""
        self.cpus: int = cpus

        self._lock: threading.Lock = threading.Lock()
        self._running: int = 0
        self._watched: list[RunLayout] = []

    @contextlib.contextmanager
    def job(self, cpus: int) -> Generator[None]:
        """Run the block as a job of this pool holding the given number of CPUs, alongside any others running.

        The CPUs aren't taken from those run shares out, so this is for work done while no run is underway.

        Yields:
            None: Control, for the duration of the job.
        """
        with self._lock:
            self._running += 1

            for layout in self._watched:
                layout.concurrent_jobs = max(layout.concurrent_jobs, self._running)

        token = _current_job.set(_Job(self, cpus))

        try:
            yield
        finally:
            _current_job.reset(token)

            with self._lock:
                self._running -= 1

    @contextlib.contextmanager
    def watch(self, cpus: int) -> Generator[RunLayout]:
        """Follow the layout of a run made inside the block by a job holding the given number of CPUs.

        Yields:
            RunLayout: The run's layout.
        """
        with self._lock:
            layout = RunLayout(cpus=cpus, concurrent_jobs=self._running)
            self._watched.append(layout)

        try:
            yield layout
        finally:
            with self._lock:
                self._watched.remove(layout)

    def _run_job[T](self, work: Callable[[T], Successors[T]], item: T, cpus: int) -> Successors[T]:
        """Run work on an item as a job holding the given number of CPUs.

        Returns:
            Successors[T]: The item or items the work returned to follow this one, if any.
        """
        with self.job(cpus):
            return work(item)

    def run[T](  # ruff: ignore[too-many-arguments] (Each of the run's rules is a function of an item, given by name)
        self,
        items: Iterable[T],
        work: Callable[[T], Successors[T]],
        *,
        skip: Callable[[T], bool],
        priority: Callable[[T], tuple[int, ...]] | None = None,
        last: Callable[[T], bool] | None = None,
        needs: Callable[[T], int] | None = None,
        dropped: Callable[[T], None] | None = None,
        filler: Callable[[T], bool] | None = None,
        duration: Callable[[T], Duration | None] | None = None,
    ) -> None:
        """Run work on each item as a job, as many at once as the CPUs allow, along with the items the jobs add.

        The work may return an item to follow its own, or several (Several), which are queued in the order given once
        its job ends, so that each item given starts a chain of jobs, which may branch. A chain that branches counts as
        one chain for each of its branches below, and joining branches again is left to the work: the job of the
        branch that ends last may return the item that follows them all. Items are started each as soon as a CPU
        is free (or the CPUs they need, below), lowest priority first, and in the order queued among those of equal
        priority, or all in the order queued if no priority is given.

        Each item that is never started, as skip rejects it or it is still queued when the run ends after a job's
        exception (below), is passed to dropped, if given, once, in the calling thread, so that work waiting on it can
        be told it won't run. dropped must not raise.

        An item filler marks (by default none) is a branch that only fills CPUs nothing else wants, as its priority
        should put it after every other item: neither it, queued or running, nor its own chain counts in R below, so
        that it doesn't shrink the last jobs' share of the spare CPUs. It is never a chain's last job.

        A job that isn't the last of its chain, as decided by last (by default every job is), holds one CPU (or what it
        needs). The last job of a chain starting with F CPUs free holds F / R of them, rounded up, where R counts the
        chains not yet at their last job, its own included: each item queued and each job running that isn't a chain's
        last. So the CPUs that would otherwise be left idle at the end go to the last jobs, the first of them taking
        any remainder. An item that skip rejects as it comes up is not started, ending its chain, and once the chains
        left are fewer than the free CPUs, the queued items it then rejects aren't counted in R. A chain counted in R
        may still end before its last job, leaving CPUs idle that the last jobs already started could have had. The
        items a job returns are queued whether or not the job was the last of its chain. Inside a job, job_cpus gives
        the CPUs it holds.

        A job holds at least the CPUs needs gives for its item, if given, up to the pool's. An item that comes up
        needing more than are free waits for them, and no other item starts until it has, so that the items queued
        after it, however they are ordered, can't keep it waiting. What it needs is asked again whenever a job ends, as
        it may change while it waits, and so is whether it is to be skipped. A last job's share is taken from the free
        CPUs less those the last items still queued need beyond one each, so that it doesn't take what they need.

        While an item waits, others may start on the CPUs free meanwhile if they are estimated to end before it could
        start, where duration, if given, estimates how long an item's job holds its CPUs (Duration), or gives None if it
        can't. It is asked as an item starts, and the job is due to end once its likely duration has passed. The waiting
        item is estimated to start once enough running jobs are due to end to free the CPUs it still lacks, and not at
        all if it lacks any held by a job with no estimate, or by one already running past its likely end. Each queued
        item, in order, then starts if it needs no more CPUs than are free and the longest it is likely to take, from
        the moment it would start, ends by then, holding just what it needs, even if it is the last of its chain,
        unless skip rejects it. The waiting item still starts before any other as soon as its CPUs are free, so it is
        delayed only where a job started past it overruns its estimate, or where the running jobs end sooner than
        likely. Without duration, or estimates, nothing starts while an item waits.

        An exception in any job ends the run: no further items are started, the jobs already running are left to finish,
        and the exception is then raised here as if it had happened in the calling thread. Any other exception is raised
        in preference to Interrupted, however the two happened to be ordered.

        Raises:
            Interrupted: If a job was abandoned, and no other job failed.
        """
        state = _RunState(self.cpus, skip, priority, last, needs, dropped, filler, duration)

        try:
            for item in items:
                state.enqueue(item)

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.cpus) as executor:
                while True:
                    while (started := state.start_next()) is not None:
                        item, job = started
                        state.running[executor.submit(self._run_job, work, item, job.cpus)] = job

                    if not state.running:
                        break

                    done, _ = concurrent.futures.wait(state.running, return_when=concurrent.futures.FIRST_COMPLETED)

                    for future in done:
                        state.finish(future)
        finally:
            # Even if one of the run's rules raised here, the items that won't start are told of.
            state.drop_queued()

        if state.errors:
            error = next((e for e in state.errors if not isinstance(e, Interrupted)), state.errors[0])
            raise error


class _RunState[T]:
    """The items queued and the jobs running in a run of a CpuPool."""

    def __init__(  # ruff: ignore[too-many-arguments, too-many-positional-arguments] (The run's rules, as CpuPool.run's)
        self,
        cpus: int,
        skip: Callable[[T], bool],
        priority: Callable[[T], tuple[int, ...]] | None,
        last: Callable[[T], bool] | None,
        needs: Callable[[T], int] | None,
        dropped: Callable[[T], None] | None = None,
        filler: Callable[[T], bool] | None = None,
        duration: Callable[[T], Duration | None] | None = None,
    ) -> None:
        """Initialize the state of a run with the given CPUs free, nothing queued, and the run's rules."""
        self.cpus: int = cpus
        self.free: int = cpus
        self.running: dict[concurrent.futures.Future[Successors[T]], _Running] = {}
        self.errors: list[BaseException] = []

        self._skip: Callable[[T], bool] = skip
        self._priority: Callable[[T], tuple[int, ...]] | None = priority
        self._last: Callable[[T], bool] | None = last
        self._needs: Callable[[T], int] | None = needs
        self._dropped: Callable[[T], None] | None = dropped
        self._filler: Callable[[T], bool] | None = filler
        self._duration: Callable[[T], Duration | None] | None = duration
        self._queue: list[_Queued[T]] = []

        # The duration estimated for each queued item asked whether it may start past a waiting one, by the order it
        # was queued in, kept until it leaves the queue, as asking takes time and it may be asked whenever a job ends
        # while an item waits. An item that starts otherwise is asked again.
        self._durations: dict[int, Duration | None] = {}

        # The items queued that filler marks.
        self._fillers_queued: int = 0

        # The item that came up needing more CPUs than were free, which starts before any other once they are.
        self._waiting: T | None = None
        self._order: itertools.count[int] = itertools.count()

        # Whether the waiting item has been found not to fit since a job last ended, so that it needn't be asked again.
        self._settled: bool = False

        # The monotonic time the waiting item is estimated to start by, as last found (infinite if never), the queued
        # items as they were then, in order, and the next of them to consider starting past it, and how many have
        # started past it since, to be logged.
        self._start: float = math.inf
        self._candidates: list[_Queued[T]] = []
        self._next: int = 0
        self._backfilled: int = 0

        # The jobs running that aren't the last of their chains, but for fillers.
        self._chains_running: int = 0

    def _is_filler(self, item: T) -> bool:
        """Whether filler marks an item.

        Returns:
            bool: True if it does.
        """
        return self._filler is not None and self._filler(item)

    def _chains(self) -> int:
        """Count the chains not yet at their last job, but for the one an item about to start belongs to (R, less one).

        Returns:
            int: The chains: each item queued and job running that isn't a chain's last, fillers left out.
        """
        return len(self._queue) - self._fillers_queued + self._chains_running

    def enqueue(self, item: T) -> None:
        """Queue an item to be started by its priority."""
        priority = () if self._priority is None else self._priority(item)
        heapq.heappush(self._queue, _Queued(priority, next(self._order), item))
        self._fillers_queued += self._is_filler(item)

    def _rejects(self, item: T) -> bool:
        """Check whether skip rejects an item, telling dropped of it if so.

        Returns:
            bool: True if the item is not to be started.
        """
        if not self._skip(item):
            return False

        if self._dropped is not None:
            self._dropped(item)

        return True

    def drop_queued(self) -> None:
        """Tell dropped of each item still queued or waiting, as none of them will start, and forget them."""
        left = [x.item for x in sorted(self._queue)]

        if self._waiting is not None:
            left.insert(0, self._waiting)

        self._queue = []
        self._durations = {}
        self._fillers_queued = 0
        self._waiting = None

        if self._dropped is not None:
            for item in left:
                self._dropped(item)

    def _needed(self, item: T) -> int:
        """Give the CPUs an item's job needs, as needs gives them, from one to the pool's.

        Returns:
            int: The CPUs.
        """
        return 1 if self._needs is None else max(1, min(self.cpus, self._needs(item)))

    def _queued_duration(self, entry: _Queued[T], duration: Callable[[T], Duration | None]) -> Duration | None:
        """Give the duration estimated for a queued item, asking the duration rule only the first time.

        Returns:
            Duration | None: The duration, or None if it isn't estimated.
        """
        if entry.order not in self._durations:
            self._durations[entry.order] = duration(entry.item)

        return self._durations[entry.order]

    def _unqueue(self, entry: _Queued[T]) -> None:
        """Take an item out of the queue, other than from its top."""
        self._queue.remove(entry)
        heapq.heapify(self._queue)
        _ = self._durations.pop(entry.order, None)
        self._fillers_queued -= self._is_filler(entry.item)

    def start_next(self) -> tuple[T, _Running] | None:
        """Take the next item to start, if a CPU is free for it and no job has failed, and count its job as running.

        While an item waits for CPUs, what it needs is asked again only once a job has ended, and in the meantime the
        items that may start past it do (_backfill).

        Returns:
            tuple[T, _Running] | None: The item and its job, or None if none is to start now.
        """
        if self._waiting is not None and self._settled:
            return self._backfill()

        while (self._waiting is not None or self._queue) and self.free > 0 and not self.errors:
            entry: _Queued[T] | None = None

            if self._waiting is not None:
                item, self._waiting = self._waiting, None
            else:
                entry = heapq.heappop(self._queue)
                item = entry.item
                self._fillers_queued -= self._is_filler(item)

            if entry is not None:
                _ = self._durations.pop(entry.order, None)

            if self._rejects(item):
                continue

            needed = self._needed(item)

            if needed > self.free:
                self._waiting = item
                self._settled = True
                self._start = self._waiting_start(needed)
                self._candidates = sorted(self._queue) if math.isfinite(self._start) else []
                self._next = 0
                return self._backfill()

            is_filler = self._is_filler(item)
            is_last = not is_filler and (self._last is None or self._last(item))

            if is_last:
                # Once the chains left might not fill the free CPUs, the items that would be skipped are dropped, so
                # that they don't count among the chains the CPUs are shared between.
                if self._chains() + 1 < self.free:
                    self._queue = [x for x in self._queue if not self._rejects(x.item)]
                    self._fillers_queued = sum(1 for x in self._queue if self._is_filler(x.item))
                    heapq.heapify(self._queue)
                    queued = {x.order for x in self._queue}
                    self._durations = {k: v for k, v in self._durations.items() if k in queued}

                # With no more CPUs free than chains to share them, each share is one, and nothing is held back, so
                # what the queued items need isn't asked, which would take time for every item queued.
                chains = self._chains() + 1
                cpus = needed if self.free <= chains else max(needed, math.ceil(self._shared() / chains))
            else:
                cpus = needed
                self._chains_running += not is_filler

            self.free -= cpus

            # Asked afresh, as what the item is to run may have changed since it was last asked.
            estimate = None if self._duration is None else self._duration(item)
            ends = None if estimate is None else time.monotonic() + estimate.likely

            return item, _Running(cpus, last=is_last, chain=not is_last and not is_filler, ends=ends)

        return None

    def _waiting_start(self, needed: int) -> float:
        """Estimate the monotonic time the waiting item could start by, as the running jobs end.

        It could start once the running jobs likely to end soonest have freed the CPUs it lacks. A job with no estimate,
        or already running past its likely end, may run on indefinitely, so it is counted as never ending.

        Args:
            needed: The CPUs the waiting item needs.

        Returns:
            float: The time, or infinity if nothing may start past it, as it may not start for as long as the jobs it
                waits for run, or nothing is estimated.
        """
        if self._duration is None:
            return math.inf

        now = time.monotonic()
        jobs = sorted(
            (math.inf if job.ends is None or job.ends <= now else job.ends, job.cpus) for job in self.running.values()
        )
        freed = itertools.accumulate(cpus for _, cpus in jobs)

        # The running jobs hold every CPU not free, so enough of them end to free what it needs.
        return next((ends for (ends, _), cpus in zip(jobs, freed, strict=True) if cpus >= needed - self.free), math.inf)

    def _backfill(self) -> tuple[T, _Running] | None:
        """Take the next queued item that may start past the waiting one, as it is due to end before that could start.

        The items are considered in the order they were queued in when the waiting item was last found not to fit,
        each once, as the CPUs free only shrink until a job ends and the time only grows. One may start if it needs no
        more CPUs than are free, the longest it is likely to take ends by the waiting item's start from the time it
        would start, and skip doesn't reject it. It holds just the CPUs it needs, and once none is left to start, those
        started are logged.

        Returns:
            tuple[T, _Running] | None: The item and its job, or None if none may start.
        """
        rule = self._duration

        while rule is not None and self._next < len(self._candidates) and self.free > 0 and not self.errors:
            entry = self._candidates[self._next]
            self._next += 1
            estimate = self._queued_duration(entry, rule)

            if (
                estimate is None
                or time.monotonic() + estimate.longest > self._start
                or (needed := self._needed(entry.item)) > self.free
            ):
                continue

            if self._rejects(entry.item):
                self._unqueue(entry)
                continue

            # Asking took time, which may leave it too long now.
            if (now := time.monotonic()) + estimate.longest > self._start:
                continue

            self._unqueue(entry)
            is_filler = self._is_filler(entry.item)
            is_last = not is_filler and (self._last is None or self._last(entry.item))
            self._chains_running += not is_last and not is_filler
            self.free -= needed
            self._backfilled += 1

            return entry.item, _Running(
                needed, last=is_last, chain=not is_last and not is_filler, ends=now + estimate.likely
            )

        if self._backfilled:
            logger.debug(
                "Started {} past a job waiting for CPUs, which is estimated to start in {:.0f}s",
                format_count(self._backfilled, "job"),
                self._start - time.monotonic(),
            )
            self._backfilled = 0

        return None

    def _shared(self) -> int:
        """Give the free CPUs a last job's share is taken from, keeping back those the queued last jobs need beyond one.

        Returns:
            int: The CPUs, at least one.
        """
        if self._needs is None:
            return self.free

        extra = sum(
            max(0, min(self.cpus, self._needs(x.item)) - 1)
            for x in self._queue
            if self._last is None or self._last(x.item)
        )

        return max(1, self.free - extra)

    def finish(self, future: concurrent.futures.Future[Successors[T]]) -> None:
        """Count a job as ended, freeing its CPUs and queueing the items it returned, or keeping its exception."""
        job = self.running.pop(future)
        self.free += job.cpus
        self._settled = False

        if job.chain:
            self._chains_running -= 1

        if (error := future.exception()) is not None:
            self.errors.append(error)
            return

        successors = future.result()

        if isinstance(successors, Several):
            for successor in cast("Several[T]", successors):
                self.enqueue(successor)
        elif successors is not None:
            self.enqueue(successors)
