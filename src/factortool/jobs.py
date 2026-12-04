# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Running factoring jobs at once, sharing a set of CPUs among them."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import math
import threading

from collections import deque
from dataclasses import dataclass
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


# The job the current thread is running, if any.
_current_job: contextvars.ContextVar[_Job | None] = contextvars.ContextVar("job", default=None)


# Whether the tools the current thread runs are limited to one thread, whatever its job holds.
_single_threaded: contextvars.ContextVar[bool] = contextvars.ContextVar("single_threaded", default=False)


def job_cpus() -> int:
    """The number of CPUs held by the job the current thread is running, and so the threads its tools may use.

    Returns:
        int: The job's CPUs, or one outside of a job or inside single_threaded.
    """
    job = _current_job.get()

    return 1 if job is None or _single_threaded.get() else job.cpus


@contextlib.contextmanager
def single_threaded() -> Generator[None]:
    """Limit the tools run inside the block to one thread, while their job goes on holding its CPUs.

    Yields:
        None: Control, for the duration of the single-threaded work.
    """
    token = _single_threaded.set(True)

    try:
        yield
    finally:
        _single_threaded.reset(token)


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

    def _run_job[T](self, work: Callable[[T], None], item: T, cpus: int) -> None:
        """Run work on an item as a job holding the given number of CPUs."""
        with self.job(cpus):
            work(item)

    def run[T](
        self,
        items: Iterable[T],
        work: Callable[[T], None],
        *,
        skip: Callable[[T], bool],
        max_job_cpus: int | None = None,
    ) -> None:
        """Run work on each item as a job, as many at once as the CPUs allow.

        Items are started in the order given, each as soon as a CPU is free. A job starting with F CPUs free and R items
        left to start, its own included, holds F / R of them, rounded up, but at least one and at most max_job_cpus, so
        that the CPUs that would otherwise be left idle at the end go to the last jobs, the first of them taking any
        remainder. An item that skip rejects as it comes up is not started, and once the items left are fewer than the
        free CPUs, those it rejects then aren't counted in R. Inside a job, job_cpus gives the CPUs it holds.

        An exception in any job ends the run: no further items are started, the jobs already running are left to finish,
        and the exception is then raised here as if it had happened in the calling thread. Any other exception is raised
        in preference to Interrupted, however the two happened to be ordered.

        Raises:
            Interrupted: If a job was abandoned, and no other job failed.
        """
        queue: deque[T] = deque(items)
        free = self.cpus
        running: dict[concurrent.futures.Future[None], int] = {}
        errors: list[BaseException] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.cpus) as executor:
            while True:
                while queue and free > 0 and not errors:
                    item = queue.popleft()

                    if skip(item):
                        continue

                    # Once the items left might not fill the free CPUs, those that would be skipped are dropped, so
                    # that they don't count among the jobs the CPUs are shared between.
                    if len(queue) + 1 < free:
                        queue = deque(x for x in queue if not skip(x))

                    cpus = math.ceil(free / (len(queue) + 1))

                    if max_job_cpus is not None:
                        cpus = min(cpus, max_job_cpus)

                    free -= cpus
                    running[executor.submit(self._run_job, work, item, cpus)] = cpus

                if not running:
                    break

                done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)

                for future in done:
                    free += running.pop(future)

                    if (error := future.exception()) is not None:
                        errors.append(error)

        if errors:
            error = next((e for e in errors if not isinstance(e, Interrupted)), errors[0])
            raise error
