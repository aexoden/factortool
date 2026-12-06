# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""How a method's runs scale with the threads they are given, by Amdahl's law."""

from __future__ import annotations

import math

from dataclasses import dataclass

# The methods whose runs may have several threads, whose cost fits have a serial share: the final methods and YAFU's
# factor() in yafu mode. Other steps always run on one thread.
SCALED_METHODS = frozenset({"siqs", "nfs_yafu", "nfs_cado", "yafu"})

# The share of a single-threaded run's time taken to stay serial on more threads where no runs on several threads
# show it, cautiously high, as a too-low share would underestimate how long a run on many threads takes.
DEFAULT_SERIAL_FRACTION = 0.1

# How far a method's serial share near a size is taken to stray from the default before runs on different threads show
# it, as a standard deviation of the share itself, whatever the runs' noise.
SERIAL_PRIOR_SD = 0.1


@dataclass(frozen=True)
class ThreadScaling:
    """How a method's runs scale with their threads at a size, by Amdahl's law.

    A run on t threads takes s + (1 - s) / t of the time it takes on one, its serial share s staying on one thread
    while the rest is spread over them all. Holding t CPUs for that long, it costs t s + 1 - s times a run on one.
    """

    serial: float = DEFAULT_SERIAL_FRACTION

    # Whether the share was fitted from runs on different numbers of threads, rather than assumed.
    measured: bool = False

    def wall_factor(self, threads: int, *, optimistic: bool = False) -> float:
        """Give the share of a single-threaded run's time that a run on some threads takes.

        Args:
            threads: The threads.
            optimistic: Whether to take a share that wasn't measured as scaling perfectly, rather than with the
                default, so as to give the shortest time a run may plausibly take.

        Returns:
            float: The share.
        """
        serial = 0.0 if optimistic and not self.measured else self.serial

        return serial + (1 - serial) / threads

    def overhead(self, threads: int) -> float:
        """Give how many times a single-threaded run's cost, in seconds of a CPU, a run on some threads costs.

        Returns:
            float: The multiple.
        """
        return threads * self.wall_factor(threads)


def log_overhead(serial: float, threads: float) -> float:
    """Give the log of how many times a single-threaded run's cost a run on some threads costs, ln(1 + s (t - 1)).

    Returns:
        float: The log.
    """
    return math.log1p(serial * (threads - 1))


def log_overhead_slope(serial: float, threads: float) -> float:
    """Give how fast log_overhead grows with the serial share, (t - 1) / (1 + s (t - 1)).

    Returns:
        float: The rate.
    """
    return (threads - 1) / (1 + serial * (threads - 1))


@dataclass(frozen=True)
class JobSizing:
    """How many threads a final method's job runs on: the fewest on which it takes no longer than the job limit."""

    max_threads: int

    # How long in seconds a job may take before it is given more CPUs, or None for no limit, which leaves each on one.
    job_limit: float | None

    def threads(self, cost: float, scaling: ThreadScaling) -> int:
        """Give the fewest threads on which a run takes no longer than the job limit.

        The run takes its single-threaded cost on one thread, and less on more, as it scales at its size. Where it
        would take longer on every CPU, it is given them all.

        Args:
            cost: The cost of a single-threaded run, in seconds of a CPU, and so how long it takes on one.
            scaling: How the run scales with its threads.

        Returns:
            int: The threads, one if there is no job limit.
        """
        if self.job_limit is None:
            return 1

        limit = self.job_limit

        return next(
            (threads for threads in range(1, self.max_threads) if cost * scaling.wall_factor(threads) <= limit),
            self.max_threads,
        )
