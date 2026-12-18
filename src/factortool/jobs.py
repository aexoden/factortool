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
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast, final

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

from loguru import logger

from factortool.interrupt import Interrupted
from factortool.util import format_count


@dataclass(frozen=True)
class _Job:
    """A job: the pool it runs in, the CPUs it holds, and what is set once another job of its run raises."""

    pool: CpuPool
    cpus: int
    failed: threading.Event | None = None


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

    Where its duration is estimated, it also has how long it likely takes (Duration.likely) and the monotonic time by
    which it likely ends.
    """

    cpus: int
    last: bool
    chain: bool
    expected: float | None = None
    ends: float | None = None


@final
class Several[T](tuple[T, ...]):
    """The items a job returns to follow it, where it returns more than one (CpuPool.run).

    A type of its own, so that an item that happens to be a tuple is never taken for several.
    """

    __slots__: tuple[()] = ()


# What a job returns to follow it: nothing, an item, or several.
type Successors[T] = T | Several[T] | None


@final
class CpuHold:
    """The CPU a request of a run's supply holds (Supply.request), which it may give back while it waits (released).

    Its thread gives the CPU back for the block released runs, as while it waits on a service, so that a job may run on
    it meanwhile, and once the block ends, waits until the run gives it one again, ahead of the items queued, as soon as
    one is free, or at once if the run has ended. The run settles what the thread wants in its own thread
    (settle), woken by changed.
    """

    def __init__(self) -> None:
        """Hold a CPU for a request just started."""
        self._lock: threading.Lock = threading.Lock()

        # Whether the request's thread wants the CPU, and whether the run counts it as held, which it may not yet have
        # caught up with.
        self._wanted: bool = True
        self._held: bool = True

        # Set while the thread may go on with the CPU, and a future done once it changes what it wants, until settled.
        self._granted: threading.Event = threading.Event()
        self._granted.set()
        self._changed: concurrent.futures.Future[None] = concurrent.futures.Future()

        # Set once the run has ended, after which the thread goes on without the CPU, whatever it wants.
        self._closed: bool = False

        # The seconds the request has been underway with no job of the run running, and those its thread has waited to
        # have a CPU again.
        self._idle: float = 0.0
        self._regaining: float = 0.0

    @contextlib.contextmanager
    def released(self) -> Generator[None]:
        """Give the CPU back to the run for the block, then wait for one again.

        Yields:
            None: Control, while the CPU is the run's.
        """
        self._want(wanted=False)

        try:
            yield
        finally:
            self._want(wanted=True)
            waiting_from = time.monotonic()
            _ = self._granted.wait()

            with self._lock:
                self._regaining += time.monotonic() - waiting_from

    def _want(self, *, wanted: bool) -> None:
        """Note what the request's thread wants, waking the run to settle it."""
        with self._lock:
            self._wanted = wanted

            if not wanted and not self._closed:
                self._granted.clear()

            if not self._changed.done():
                self._changed.set_result(None)

    @property
    def changed(self) -> concurrent.futures.Future[None]:
        """A future done once the request's thread has changed what it wants since the run last settled it."""
        with self._lock:
            return self._changed

    @property
    def held(self) -> bool:
        """Whether the run counts the CPU as held."""
        with self._lock:
            return self._held

    @property
    def idle(self) -> float:
        """The seconds the request has so far been underway while no job of its run ran, as its CPUs idled."""
        with self._lock:
            return self._idle

    @property
    def regaining(self) -> float:
        """The seconds the request's thread has so far waited to have a CPU again, while every CPU was busy."""
        with self._lock:
            return self._regaining

    def note_idle(self, seconds: float) -> None:
        """Count seconds the request was underway while no job of its run ran."""
        with self._lock:
            self._idle += seconds

    def settle(self, free: int) -> int:
        """Catch the run up with what the request's thread wants: give the CPU back, or take one if one is free.

        Args:
            free: The CPUs the run has free.

        Returns:
            int: The change to the CPUs free: one if given back, minus one if taken, otherwise zero.
        """
        with self._lock:
            if self._changed.done():
                self._changed = concurrent.futures.Future()

            if self._wanted == self._held:
                if self._held:
                    self._granted.set()

                return 0

            if not self._wanted:
                self._held = False
                return 1

            if free <= 0:
                return 0

            self._held = True
            self._granted.set()
            return -1

    def close(self) -> None:
        """Let the request's thread go on whatever it wants, now and later, as the run has ended."""
        with self._lock:
            self._closed = True
            self._granted.set()


class Supply[T](Protocol):
    """Where a run (CpuPool.run) gets more items while it runs, so that its CPUs needn't idle as its chains end."""

    @property
    def live(self) -> bool:
        """Whether more items may still come, so that the run isn't ending as its chains do."""
        ...

    def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[T]] | None:
        """Start getting more items in the background, if more are wanted now.

        Args:
            chains: The chains of the run not yet at their last job (CpuPool.run's R), fillers left out.
            hold: The CPU the request holds, if one is started, which it may give back while it waits (CpuHold).

        Returns:
            Future[Iterable[T]] | None: The items, once got, or None if none are wanted now.
        """
        ...

    def abandon(self) -> None:
        """Have the request underway end as soon as it can, as a job of the run has failed, its items being dropped."""
        ...


class Watcher[T](Protocol):
    """What is told of each job a run (CpuPool.run) starts and ends, as for a display of what each CPU is doing."""

    def started(self, item: T | None, cpus: int, expected: float | None) -> int:
        """Note that a job started, in the thread running the run.

        Args:
            item: The job's item, or None for a request of the run's supply (Supply), which holds a CPU while underway,
                but for while it gives it back (CpuHold), when it is told of as another job holding none.
            cpus: The CPUs the job holds.
            expected: The seconds it likely takes (Duration.likely), if estimated.

        Returns:
            int: The key to tell of its end by.
        """
        ...

    def ended(self, key: int) -> None:
        """Note that the job started under a key ended, in the thread running the run."""
        ...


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


def run_failed() -> bool:
    """Whether a job of the run the current thread's job belongs to has raised, so that the run is ending.

    Returns:
        bool: True if one has, or False outside of a run's job.
    """
    job = _current_job.get()

    return job is not None and job.failed is not None and job.failed.is_set()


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


class CpuPool:
    """A set of CPUs shared among the factoring jobs running at once, each holding at least one of them."""

    def __init__(self, cpus: int) -> None:
        """Initialize a pool of the given number of CPUs."""
        self.cpus: int = cpus

    @contextlib.contextmanager
    def job(self, cpus: int, failed: threading.Event | None = None) -> Generator[None]:
        """Run the block as a job of this pool holding the given number of CPUs, alongside any others running.

        The CPUs aren't taken from those a run shares out, so this is for work done while no run is underway, or on the
        CPU a run holds for a request of its supply (Supply).

        Args:
            cpus: The CPUs the job holds.
            failed: Where the job is a run's, the event the run sets once a job raises (run_failed).

        Yields:
            None: Control, for the duration of the job.
        """
        token = _current_job.set(_Job(self, cpus, failed))

        try:
            yield
        finally:
            _current_job.reset(token)

    def _run_job[T](
        self, work: Callable[[T], Successors[T]], item: T, cpus: int, failed: threading.Event
    ) -> Successors[T]:
        """Run work on an item as a job holding the given number of CPUs, in a run that sets failed once a job raises.

        Returns:
            Successors[T]: The item or items the work returned to follow this one, if any.
        """
        with self.job(cpus, failed):
            return work(item)

    def _submit[T](
        self,
        executor: concurrent.futures.ThreadPoolExecutor,
        work: Callable[[T], Successors[T]],
        started: tuple[T, _Running],
        failed: threading.Event,
        watching: _Watching[T],
    ) -> concurrent.futures.Future[Successors[T]]:
        """Submit a started job to run, telling the run's watcher of it.

        The watcher is told first, so that it knows of the job while it runs however soon it starts, and is told it
        ended if it couldn't be submitted.

        Returns:
            concurrent.futures.Future[Successors[T]]: The job's future.
        """
        item, job = started
        key = watching.started(item, job)

        try:
            submitted = executor.submit(self._run_job, work, item, job.cpus, failed)
        except BaseException:
            watching.cancel(key)
            raise

        watching.track(submitted, key)

        return submitted

    def run[T](  # ruff: ignore[too-many-parameters] (Each of the run's rules is a function of an item, given by name)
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
        supply: Supply[T] | None = None,
        watcher: Watcher[T] | None = None,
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

        An item filler marks (by default none) is a branch: neither it, queued or running, nor its own chain counts in R
        below, so that it doesn't shrink the last jobs' share of the spare CPUs. It is never a chain's last job. Where
        its priority puts it after every other item, it fills only the CPUs nothing else wants; where it doesn't, it may
        start ahead of a last job and take CPUs that job would have shared.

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

        A supply, if given, adds items as the run goes (Supply). Whenever a CPU is free, no item waits for CPUs and no
        request is underway, it is asked for more (though, while jobs run, not again after a request got none until one
        of them ends), given the chains left (R, less the item about to start): first before the items that may start
        take the free CPUs, so that it may have one ahead of them, unless the next of them needs several CPUs and would
        then lack some it needs, and again once they have. A request it starts holds a CPU until its items are got,
        which are then queued as the items given are. So the work of getting them, which a supply may do in a process of
        its own, has a CPU nothing else runs on, but for while the request gives it back as it waits (CpuHold), as on a
        service, so that a job may start on it. It takes one again as soon as one is free, ahead of the items queued,
        even of one waiting for CPUs, which its work, being short, delays little, while holding the request back could
        delay its items long. While it is live, a last job holds just the CPUs it needs, as the spare CPUs are kept for
        the items to come rather than shared out (a last job started then keeps only those CPUs, even once the supply is
        no longer live), and the run ends only once no job is running and no request is underway, so that, after a job
        fails, it asks the supply to abandon a request already underway (Supply.abandon) and waits for it.

        A watcher, if given, is told of each job as it starts and ends, and of each request of the supply, which holds a
        CPU while underway, as if it were a job (Watcher), though while it has given its CPU back, as one holding none.
        Each one told of as started is told of as ended, however the run ends. It must not raise.

        An exception in any job ends the run: no further items are started, the jobs already running are left to finish,
        and the exception is then raised here as if it had happened in the calling thread. A running job that does
        several pieces of work in turn can stop between them once run_failed says so. Any other exception is raised
        in preference to Interrupted, however the two happened to be ordered.

        Raises:
            Interrupted: If a job was abandoned, and no other job failed.
        """
        state = _RunState(self.cpus, skip, priority, last, needs, dropped, filler, duration, supply)
        requested: concurrent.futures.Future[Iterable[T]] | None = None

        watching = _Watching(watcher)

        try:
            for item in items:
                state.enqueue(item)

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.cpus) as executor:
                while True:
                    # A request that gives its CPU back or wants one again is caught up with first, so that it takes a
                    # CPU ahead of the items that may start.
                    _settle(state, watching, requested)

                    # The supply is asked before the items that may start take the free CPUs, so that it may have one
                    # ahead of them, and again once they have, with the chains as they then are.
                    requested = requested or _request(state, watching, ahead=True)

                    while (started := state.start_next()) is not None:
                        state.running[self._submit(executor, work, started, state.failed, watching)] = started[1]

                    requested = requested or _request(state, watching, ahead=False)

                    if not state.running and requested is None:
                        break

                    done = _wait(state, requested)
                    requested = _ended(state, watching, done, requested)
        finally:
            # Even if one of the run's rules raised here, the items that won't start are told of, and a request underway
            # is abandoned, so that the supply can end it rather than leave it running. The executor has waited for the
            # jobs still running, and the request is abandoned, so each job and request the watcher was told of has
            # ended.
            state.abandon_request()
            state.close_hold()
            state.drop_queued()

            watching.end_all()

        if state.errors:
            error = next((e for e in state.errors if not isinstance(e, Interrupted)), state.errors[0])
            raise error


def _settle[T](
    state: _RunState[T], watching: _Watching[T], requested: concurrent.futures.Future[Iterable[T]] | None
) -> None:
    """Catch up with what the request underway, if any, wants of its CPU (_RunState.settle_hold).

    The watcher is told of it as ended, and as started again holding the CPU or none, whenever that changes.
    """
    if requested is not None and state.settle_hold():
        watching.ended(requested)
        watching.track(requested, watching.started(None, None, held=state.request_held))


def _wait[T](
    state: _RunState[T], requested: concurrent.futures.Future[Iterable[T]] | None
) -> set[concurrent.futures.Future[object]]:
    """Wait for a job or the request underway to end, or the request to change what it wants of its CPU.

    The time a request is underway with no job running is added to what its hold counts (CpuHold.idle).

    Returns:
        set[Future[object]]: The futures done.
    """
    pending = cast("set[concurrent.futures.Future[object]]", set(state.running))

    if requested is not None:
        pending.add(cast("concurrent.futures.Future[object]", requested))

        if (changed := state.hold_changed) is not None:
            pending.add(cast("concurrent.futures.Future[object]", changed))

    idle_from = time.monotonic() if requested is not None and not state.running else None
    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)

    if idle_from is not None:
        state.note_idle(time.monotonic() - idle_from)

    return done


def _ended[T](
    state: _RunState[T],
    watching: _Watching[T],
    done: Iterable[concurrent.futures.Future[object]],
    requested: concurrent.futures.Future[Iterable[T]] | None,
) -> concurrent.futures.Future[Iterable[T]] | None:
    """Count the jobs and the request done as ended, telling the watcher of each.

    A future done that is neither, as the request underway changed what it wants of its CPU, is left to _settle.

    Returns:
        Future[Iterable[T]] | None: The request still underway, if any.
    """
    for future in done:
        if requested is not None and future is requested:
            watching.ended(future)
            state.supplied(requested)
            requested = None
        elif future in state.running:
            watching.ended(future)
            state.finish(cast("concurrent.futures.Future[Successors[T]]", future))

    return requested


def _request[T](
    state: _RunState[T], watching: _Watching[T], *, ahead: bool
) -> concurrent.futures.Future[Iterable[T]] | None:
    """Ask a run's supply for more items (_RunState.request), telling the watcher of a request it starts.

    Returns:
        Future[Iterable[T]] | None: The request started, or None if none was.
    """
    if (requested := state.request(ahead=ahead)) is not None:
        watching.track(requested, watching.started(None, None, held=True))

    return requested


class _Watching[T]:
    """A run's watcher, if any, and the key each job and request it was told of is to be told of as ended by."""

    def __init__(self, watcher: Watcher[T] | None) -> None:
        """Tell the given watcher, if any, of a run's jobs."""
        self._watcher: Watcher[T] | None = watcher
        self._keys: dict[object, int] = {}

    def started(self, item: T | None, job: _Running | None, *, held: bool = True) -> int | None:
        """Tell of a job, or with no item and job, a request of the supply, holding a CPU or, if not held, none.

        Returns:
            int | None: The key the watcher gave it, to track by its future, or None if there is no watcher.
        """
        if self._watcher is None:
            return None

        cpus = int(held) if job is None else job.cpus

        return self._watcher.started(item, cpus, None if job is None else job.expected)

    def track(self, future: object, key: int | None) -> None:
        """Keep the key a job or request was told of by, to tell of its end by once its future is done."""
        if key is not None:
            self._keys[future] = key

    def cancel(self, key: int | None) -> None:
        """Tell of a job told of as started, which couldn't be started, as ended."""
        if self._watcher is not None and key is not None:
            self._watcher.ended(key)

    def ended(self, future: object) -> None:
        """Tell of a job or request as ended, if it was told of as started."""
        if self._watcher is not None and (key := self._keys.pop(future, None)) is not None:
            self._watcher.ended(key)

    def end_all(self) -> None:
        """Tell of every job and request still told of as running as ended, as the run has ended."""
        for future in list(self._keys):
            self.ended(future)


class _RunState[T]:
    """The items queued and the jobs running in a run of a CpuPool."""

    def __init__(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (The run's rules, as CpuPool.run's)
        self,
        cpus: int,
        skip: Callable[[T], bool],
        priority: Callable[[T], tuple[int, ...]] | None,
        last: Callable[[T], bool] | None,
        needs: Callable[[T], int] | None,
        dropped: Callable[[T], None] | None = None,
        filler: Callable[[T], bool] | None = None,
        duration: Callable[[T], Duration | None] | None = None,
        supply: Supply[T] | None = None,
    ) -> None:
        """Initialize the state of a run with the given CPUs free, nothing queued, and the run's rules."""
        self.cpus: int = cpus
        self.free: int = cpus
        self.running: dict[concurrent.futures.Future[Successors[T]], _Running] = {}
        self.errors: list[BaseException] = []

        # Set once a job raises, for the jobs still running to see (run_failed).
        self.failed: threading.Event = threading.Event()

        self._skip: Callable[[T], bool] = skip
        self._priority: Callable[[T], tuple[int, ...]] | None = priority
        self._last: Callable[[T], bool] | None = last
        self._needs: Callable[[T], int] | None = needs
        self._dropped: Callable[[T], None] | None = dropped
        self._filler: Callable[[T], bool] | None = filler
        self._duration: Callable[[T], Duration | None] | None = duration
        self._supply: Supply[T] | None = supply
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

        # Whether the supply's last request got no items, so that it isn't asked again until a job ends, and whether a
        # request is underway that hasn't been abandoned.
        self._starved: bool = False
        self._requesting: bool = False

        # The CPU the request underway holds, if one is.
        self._hold: CpuHold | None = None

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

    def abandon_request(self) -> None:
        """Ask the supply to end a request underway soon, if there is one, as the run is ending."""
        if self._requesting and self._supply is not None:
            self._supply.abandon()
            self._requesting = False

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
                # what the queued items need isn't asked, which would take time for every item queued. While more
                # items may come, the spare CPUs are kept for them.
                chains = self._chains() + 1
                supplied = self._supply is not None and self._supply.live
                cpus = needed if supplied or self.free <= chains else max(needed, math.ceil(self._shared() / chains))
            else:
                cpus = needed
                self._chains_running += not is_filler

            self.free -= cpus

            # Asked afresh, as what the item is to run may have changed since it was last asked.
            estimate = None if self._duration is None else self._duration(item)
            expected = None if estimate is None else estimate.likely
            ends = None if expected is None else time.monotonic() + expected

            return item, _Running(cpus, last=is_last, chain=not is_last and not is_filler, expected=expected, ends=ends)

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

        # The running jobs hold every CPU not free, but for one a request of the supply may hold, so enough of them
        # likely end to free what it needs, unless that one is among them.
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
                needed,
                last=is_last,
                chain=not is_last and not is_filler,
                expected=estimate.likely,
                ends=now + estimate.likely,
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

    def request(self, *, ahead: bool = False) -> concurrent.futures.Future[Iterable[T]] | None:
        """Ask the supply for more items, if there is one, a CPU is free and no job has failed, holding a CPU for it.

        No request is made while an item waits for CPUs, as its CPU would delay that item, nor, while jobs run, after a
        request got no items until one of them ends, as the supply had nothing to give. Asked ahead of the items that
        may start, none is made if the next of them needs several CPUs and would be left needing more than are free, as
        it would then wait for the request's CPU, while one needing a single CPU just starts once one is free.

        Returns:
            Future[Iterable[T]] | None: The items, once got, or None if none were asked for, or none are wanted now.
        """
        if self._supply is None or self.free <= 0 or self.errors or self._waiting is not None:
            return None

        if self._starved and self.running:
            return None

        if ahead and self._queue and (needed := self._needed(self._queue[0].item)) > 1 and needed >= self.free:
            return None

        hold = CpuHold()

        if (requested := self._supply.request(self._chains(), hold)) is not None:
            self.free -= 1
            self._requesting = True
            self._hold = hold

        return requested

    @property
    def hold_changed(self) -> concurrent.futures.Future[None] | None:
        """A future done once the request underway changes what it wants of its CPU (CpuHold.changed), if one is."""
        return None if self._hold is None else self._hold.changed

    @property
    def request_held(self) -> bool:
        """Whether the request underway holds its CPU, as the run counts it."""
        return self._hold is not None and self._hold.held

    def note_idle(self, seconds: float) -> None:
        """Count seconds the request underway, if any, spent with no job running (CpuHold.note_idle)."""
        if self._hold is not None:
            self._hold.note_idle(seconds)

    def settle_hold(self) -> bool:
        """Catch up with what the request underway wants of its CPU (CpuHold.settle).

        Returns:
            bool: Whether the CPUs free changed.
        """
        if self._hold is None or (change := self._hold.settle(self.free)) == 0:
            return False

        self.free += change
        self._settled = False

        return True

    def close_hold(self) -> None:
        """Let a request still underway go on without waiting for a CPU, as the run has ended."""
        if self._hold is not None:
            self._hold.close()

    def supplied(self, future: concurrent.futures.Future[Iterable[T]]) -> None:
        """Count a request of the supply as ended, freeing its CPU and queueing its items, or keeping its exception."""
        self.free += int(self.request_held)
        self._settled = False
        self._requesting = False
        self._hold = None

        if (error := future.exception()) is not None:
            self.errors.append(error)
            self.failed.set()
            return

        items = list(future.result())
        self._starved = not items

        for item in items:
            self.enqueue(item)

    def finish(self, future: concurrent.futures.Future[Successors[T]]) -> None:
        """Count a job as ended, freeing its CPUs and queueing the items it returned, or keeping its exception."""
        job = self.running.pop(future)
        self.free += job.cpus
        self._settled = False
        self._starved = False

        if job.chain:
            self._chains_running -= 1

        if (error := future.exception()) is not None:
            self.errors.append(error)
            self.failed.set()

            # The run waits for a request underway, which is asked to end soon, as its items will be dropped.
            self.abandon_request()
            return

        successors = future.result()

        if isinstance(successors, Several):
            for successor in cast("Several[T]", successors):
                self.enqueue(successor)
        elif successors is not None:
            self.enqueue(successors)
