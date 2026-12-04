# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Running factoring jobs at once, sharing a set of CPUs among them."""

from __future__ import annotations

import concurrent.futures
import contextvars
import math

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

from factortool.interrupt import Interrupted

# The number of CPUs held by the job the current thread is running, if any.
_job_cpus: contextvars.ContextVar[int | None] = contextvars.ContextVar("job_cpus", default=None)


def job_cpus() -> int:
    """The number of CPUs held by the job the current thread is running, and so the threads its tools may use.

    Returns:
        int: The job's CPUs, or one outside of a job.
    """
    return _job_cpus.get() or 1


class CpuPool:
    """A set of CPUs shared among the factoring jobs running at once, each holding at least one of them."""

    def __init__(self, cpus: int) -> None:
        """Initialize a pool of the given number of CPUs."""
        self.cpus: int = cpus

    @staticmethod
    def _run_job[T](work: Callable[[T], None], item: T, cpus: int) -> None:
        """Run work on an item as a job holding the given number of CPUs."""
        token = _job_cpus.set(cpus)

        try:
            work(item)
        finally:
            _job_cpus.reset(token)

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
