# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""How a method's runs scale with the threads they are given, by Amdahl's law."""

from __future__ import annotations

import math

from dataclasses import dataclass

# The methods whose runs may have several threads, whose cost fits have a serial share: the final methods and YAFU's
# factor() in yafu mode. Other steps always run on one thread.
SCALED_METHODS = frozenset({"siqs", "nfs_yafu", "nfs_cado", "yafu"})

# The share of a single-threaded run's time taken to stay serial on more threads where no runs show it, by their
# threads or their CPU time, cautiously high, as a too-low share would underestimate how long a run on many threads
# takes.
DEFAULT_SERIAL_FRACTION = 0.1

# How far a method's serial share near a size is taken to stray from the default before runs show it, as a standard
# deviation of the share itself, whatever the runs' noise.
SERIAL_PRIOR_SD = 0.1

# The methods whose runs' CPU time shows their serial share, as their threads stay off the CPU while they wait.
CPU_SHARE_METHODS = frozenset({"siqs", "nfs_yafu", "nfs_cado", "yafu"})

# The methods that do some work beside their threads throughout a run, as CADO-NFS's server does beside its clients,
# which its runs on one thread show as CPU time beyond their wall time, and which would otherwise make a run on several
# threads seem to have less of a serial share than it has. Where no such runs show it, it is taken as this share of a
# CPU, as CADO-NFS's on one thread have used 2-5% beyond their wall time.
SERVER_METHODS = frozenset({"nfs_cado"})
DEFAULT_SERVER_SHARE = 0.04

# How far the serial share a run's CPU time implies (cpu_serial_share) is taken to stray from the share at its size,
# as a standard deviation of the share itself, until the runs' own spread shows otherwise. YAFU NFS's runs on two to
# four threads near a size imply shares within about 0.03 of each other. Each such run counts as an observation of the
# share, beside how the runs' wall times differ with their threads, which a share the CPU time can't see (the threads'
# extra work, or any time they spin while they wait) still shows.
CPU_SERIAL_SD = 0.03


@dataclass(frozen=True)
class ThreadScaling:
    """How a method's runs scale with their threads at a size, by Amdahl's law.

    A run on t threads takes s + (1 - s) / t of the time it takes on one, its serial share s staying on one thread
    while the rest is spread over them all. Holding t CPUs for that long, it costs t s + 1 - s times a run on one.
    """

    serial: float = DEFAULT_SERIAL_FRACTION

    # Whether the share was fitted, from runs on different numbers of threads or from their CPU time, rather than
    # assumed.
    measured: bool = False

    # How far the share each run's CPU time implies strays from the share, as fitted from their spread
    # (CPU_SERIAL_SD).
    observation_sd: float = CPU_SERIAL_SD

    def wall_factor(self, threads: int) -> float:
        """Give the share of a single-threaded run's time that a run on some threads takes.

        Returns:
            float: The share.
        """
        return self.serial + (1 - self.serial) / threads

    def overhead(self, threads: int) -> float:
        """Give how many times a single-threaded run's cost, in seconds of a CPU, a run on some threads costs.

        Returns:
            float: The multiple.
        """
        return threads * self.wall_factor(threads)


def cpu_serial_share(cpu_use: float, threads: int, server: float = 0.0) -> float:
    """Give the serial share a run's CPU time implies, by Amdahl's law, its threads busy outside its serial phases.

    A run on t threads with serial share s takes s + (1 - s) / t of a single-threaded run's time, using that run's CPU
    time throughout, so its CPU time over its wall time times t, its CPU use u, is 1 / (1 + s (t - 1)). Work beside
    its threads of a share c of a CPU throughout adds c / t to it, which is taken off.

    Args:
        cpu_use: The run's CPU time over its wall time times its threads, more than zero.
        threads: Its threads, more than one.
        server: The share of a CPU its work beside its threads takes (SERVER_METHODS).

    Returns:
        float: The share, between 0 and 1.
    """
    use = cpu_use - server / threads

    if use <= 0:
        return 1.0

    return min(max((1 / use - 1) / (threads - 1), 0.0), 1.0)


def share_observation_precision(noise: float, observation_sd: float) -> float:
    """Give the precision of a run's observation of the serial share, in units of the runs' noise.

    Args:
        noise: The runs' noise, as a standard deviation in the log of their cost.
        observation_sd: How far the share a run's CPU time implies strays (ThreadScaling.observation_sd).

    Returns:
        float: The precision.
    """
    return (noise / observation_sd) ** 2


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
