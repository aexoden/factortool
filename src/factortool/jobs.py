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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

from factortool.interrupt import Interrupted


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


@dataclass(frozen=True)
class _Running:
    """A running job's CPUs, and whether it is the last of its chain."""

    cpus: int
    last: bool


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

    def _run_job[T](self, work: Callable[[T], T | None], item: T, cpus: int) -> T | None:
        """Run work on an item as a job holding the given number of CPUs.

        Returns:
            T | None: The item the work returned to follow this one, if any.
        """
        with self.job(cpus):
            return work(item)

    def run[T](  # ruff: ignore[too-many-arguments] (Each of the run's rules is a function of an item, given by name)
        self,
        items: Iterable[T],
        work: Callable[[T], T | None],
        *,
        skip: Callable[[T], bool],
        priority: Callable[[T], tuple[int, ...]] | None = None,
        last: Callable[[T], bool] | None = None,
        needs: Callable[[T], int] | None = None,
    ) -> None:
        """Run work on each item as a job, as many at once as the CPUs allow, along with the items the jobs add.

        The work may return an item to follow its own, which is queued once its job ends, so that each item given starts
        a chain of jobs. Items are started each as soon as a CPU is free (or the CPUs they need, below), lowest
        priority first, and in the order queued among those of equal priority, or all in the order queued if no
        priority is given.

        A job that isn't the last of its chain, as decided by last (by default every job is), holds one CPU (or what it
        needs). The last
        job of a chain starting with F CPUs free holds F / R of them, rounded up, where R counts the chains not yet at
        their last job, its own included: each item queued and each job running that isn't a chain's last. So the CPUs
        that would otherwise be left idle at the end go to the last jobs, the first of them taking any remainder. An
        item that skip rejects as it comes up is not started, ending its chain, and once the chains left are fewer than
        the free CPUs, the queued items it then rejects aren't counted in R. A chain counted in R may still end before
        its last job, leaving CPUs idle that the last jobs already started could have had. The item a job returns is
        queued whether or not the job was the last of its chain. Inside a job, job_cpus gives the CPUs it holds.

        A job holds at least the CPUs needs gives for its item, if given, up to the pool's. An item that comes up
        needing more than are free waits for them, and no other item starts until it has, so that the items queued
        after it, however they are ordered, can't keep it waiting. What it needs is asked again whenever a job ends, as
        it may change while it waits, and so is whether it is to be skipped. A last job's share is taken from the free
        CPUs less those the last items still queued need beyond one each, so that it doesn't take what they need.

        An exception in any job ends the run: no further items are started, the jobs already running are left to finish,
        and the exception is then raised here as if it had happened in the calling thread. Any other exception is raised
        in preference to Interrupted, however the two happened to be ordered.

        Raises:
            Interrupted: If a job was abandoned, and no other job failed.
        """
        state = _RunState(self.cpus, skip, priority, last, needs)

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

        if state.errors:
            error = next((e for e in state.errors if not isinstance(e, Interrupted)), state.errors[0])
            raise error


class _RunState[T]:
    """The items queued and the jobs running in a run of a CpuPool."""

    def __init__(
        self,
        cpus: int,
        skip: Callable[[T], bool],
        priority: Callable[[T], tuple[int, ...]] | None,
        last: Callable[[T], bool] | None,
        needs: Callable[[T], int] | None,
    ) -> None:
        """Initialize the state of a run with the given CPUs free, nothing queued, and the run's rules."""
        self.cpus: int = cpus
        self.free: int = cpus
        self.running: dict[concurrent.futures.Future[T | None], _Running] = {}
        self.errors: list[BaseException] = []

        self._skip: Callable[[T], bool] = skip
        self._priority: Callable[[T], tuple[int, ...]] | None = priority
        self._last: Callable[[T], bool] | None = last
        self._needs: Callable[[T], int] | None = needs
        self._queue: list[_Queued[T]] = []

        # The item that came up needing more CPUs than were free, which starts before any other once they are.
        self._waiting: T | None = None
        self._order: itertools.count[int] = itertools.count()

        # The jobs running that aren't the last of their chains.
        self._chains_running: int = 0

    def enqueue(self, item: T) -> None:
        """Queue an item to be started by its priority."""
        priority = () if self._priority is None else self._priority(item)
        heapq.heappush(self._queue, _Queued(priority, next(self._order), item))

    def start_next(self) -> tuple[T, _Running] | None:
        """Take the next item to start, if a CPU is free for it and no job has failed, and count its job as running.

        Returns:
            tuple[T, _Running] | None: The item and its job, or None if none is to start now.
        """
        while (self._waiting is not None or self._queue) and self.free > 0 and not self.errors:
            if self._waiting is not None:
                item, self._waiting = self._waiting, None
            else:
                item = heapq.heappop(self._queue).item

            if self._skip(item):
                continue

            needed = 1 if self._needs is None else max(1, min(self.cpus, self._needs(item)))

            if needed > self.free:
                self._waiting = item
                return None

            is_last = self._last is None or self._last(item)

            if is_last:
                # Once the chains left might not fill the free CPUs, the items that would be skipped are dropped, so
                # that they don't count among the chains the CPUs are shared between.
                if len(self._queue) + self._chains_running + 1 < self.free:
                    self._queue = [x for x in self._queue if not self._skip(x.item)]
                    heapq.heapify(self._queue)

                # With no more CPUs free than chains to share them, each share is one, and nothing is held back, so
                # what the queued items need isn't asked, which would take time for every item queued.
                chains = len(self._queue) + self._chains_running + 1
                cpus = needed if self.free <= chains else max(needed, math.ceil(self._shared() / chains))
            else:
                cpus = needed
                self._chains_running += 1

            self.free -= cpus

            return item, _Running(cpus, last=is_last)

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

    def finish(self, future: concurrent.futures.Future[T | None]) -> None:
        """Count a job as ended, freeing its CPUs and queueing the item it returned, or keeping its exception."""
        job = self.running.pop(future)
        self.free += job.cpus

        if not job.last:
            self._chains_running -= 1

        if (error := future.exception()) is not None:
            self.errors.append(error)
        elif (successor := future.result()) is not None:
            self.enqueue(successor)
