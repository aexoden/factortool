# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""How much CPU time an external tool's run may use before it is taken to have run away (tools.tool_cpu_limit).

A run is killed once its process tree has used RUNAWAY_MULTIPLE times the longest CPU time the model expects of it, from
the runs near its size (FactoringModel.longest_cpu_time and the durations of its stages). One the model has no such cost
for, as the first run of a method near a size, is held instead to FALLBACK_MULTIPLE times a built-in curve. Either is at
least MIN_CPU_LIMIT, as a run measured to take a fraction of a second could otherwise be killed by a slow start, and its
CPU time is read only about every second. Production and tune limit their runs alike, each by this module.

The built-in curves (builtin_cpu_time) are deliberately loose: CPU times meant to be right only to within an order of
magnitude, anchored on what a modern CPU takes at one size and grown from there by the shape of the method's cost, which
a loose multiple then covers. SIQS grows as L(N)[1/2, 1] and NFS as L(N)[1/3, (64/9)^(1/3)], both faster than they do in
practice, so that the curves err high on large numbers rather than ever falling short. NFS adds a fixed cost, which
dominates at the smallest sizes CADO-NFS takes: its polynomial selection, filtering and linear algebra, its Python
driver, and its clients, one to a thread. ECM, P-1 and rho grow with their work, curves times B1, B1 or the gcds of
their iterations, times the cost of an arithmetic operation, taken as growing with the square of the digits from
ANCHOR_DIGITS and as flat below it, where a number fits in a few machine words. Each is exp of at most MAX_LOG_SECONDS,
so that no size overflows it.
"""

from __future__ import annotations

import math

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, PM1_B1, RHO_GCDS

# The multiple of the longest CPU time the model expects of a run that it may use.
RUNAWAY_MULTIPLE = 10.0

# The multiple of the built-in curve's CPU time that a run the model has no cost for may use.
FALLBACK_MULTIPLE = 50.0

# The least CPU time any run may use, in seconds.
MIN_CPU_LIMIT = 60.0

# The size the curves of ECM, P-1 and rho are anchored at, whose arithmetic costs grow with the square of the digits
# above it, and are flat below it.
ANCHOR_DIGITS = 60

# The seconds a run of ECM takes besides its curves, and a curve of ECM per unit of its B1, its stage 2 included, at
# ANCHOR_DIGITS: about GMP-ECM's, which is slower than AVX-ECM.
ECM_FIXED_SECONDS = 0.1
ECM_SECONDS_PER_B1 = 2e-6

# The seconds P-1 takes per unit of its B1, its stage 2 included, and rho per gcd, at ANCHOR_DIGITS.
PM1_SECONDS_PER_B1 = 1e-6
RHO_SECONDS_PER_GCD = 2e-4

# The seconds SIQS takes at 60 digits, and NFS at 100.
SIQS_ANCHOR = (60, 2.0)
NFS_ANCHOR = (100, 30_000.0)

# The seconds of CPU time NFS takes whatever the size, and for each thread, besides its curve. CADO-NFS was measured
# taking about 21 seconds at 57 digits and 24 at 60 on 2 threads, and 27 and 30 on 4, on a modern CPU, about 18
# seconds and 3 more a thread, almost all of it fixed: these are a little above that, as the multiple covers the rest.
NFS_FIXED_SECONDS = 20.0
NFS_SECONDS_PER_THREAD = 5.0

# The constant of NFS's L-notation, (64/9)^(1/3).
NFS_CONSTANT = math.cbrt(64 / 9)

# The largest log of a curve's seconds, below which exp can't overflow.
MAX_LOG_SECONDS = 700.0


def _log_l(digits: int, alpha: float, constant: float) -> float:
    """Give the log of L(N)[alpha, constant] for a number N of a size, taken at the middle of the size.

    Returns:
        float: The log.
    """
    log_n = (max(digits, 2) - 0.5) * math.log(10)

    return constant * math.pow(log_n, alpha) * math.pow(math.log(log_n), 1 - alpha)


def _from_anchor(anchor: tuple[int, float], digits: int, alpha: float, constant: float) -> float:
    """Give a time grown from an anchor's as L(N)[alpha, constant] grows.

    Returns:
        float: The time, in seconds.
    """
    size, seconds = anchor
    log = math.log(seconds) + _log_l(digits, alpha, constant) - _log_l(size, alpha, constant)

    return math.exp(min(log, MAX_LOG_SECONDS))


def _arithmetic(digits: int) -> float:
    """Give how many times its cost at ANCHOR_DIGITS an arithmetic operation on a number of a size costs.

    Returns:
        float: The multiple, one at ANCHOR_DIGITS or below.
    """
    return (max(digits, ANCHOR_DIGITS) / ANCHOR_DIGITS) ** 2


def builtin_cpu_time(method: str, digits: int, *, b1: int | None = None, curves: int = 1, threads: int = 1) -> float:
    """Give the built-in curve's CPU time for a run of a method on a composite of a size, as the module describes.

    Args:
        method: The method: "rho", "pm1", "ecm", "siqs", "nfs_yafu", "nfs_cado", or "yafu" for YAFU's factor(),
            taken as twice the cheaper of SIQS and NFS, its pretesting included.
        digits: The composite's size.
        b1: ECM's B1.
        curves: ECM's curves, as asked for. AVX-ECM runs a multiple of AVX_ECM_CURVES_PER_THREAD on each thread, so
            they are taken rounded up to that.
        threads: The threads the run has.

    Returns:
        float: The CPU time, in seconds.

    Raises:
        ValueError: If the method isn't one of these, or is ECM without a B1.
    """
    match method:
        case "rho":
            return RHO_GCDS * RHO_SECONDS_PER_GCD * _arithmetic(digits)
        case "pm1":
            return PM1_B1 * PM1_SECONDS_PER_B1 * _arithmetic(digits)
        case "ecm" if b1 is not None:
            at_once = AVX_ECM_CURVES_PER_THREAD * max(threads, 1)
            run = -(-max(curves, 1) // at_once) * at_once

            return ECM_FIXED_SECONDS + run * b1 * ECM_SECONDS_PER_B1 * _arithmetic(digits)
        case "siqs":
            return _from_anchor(SIQS_ANCHOR, digits, 1 / 2, 1.0)
        case "nfs_yafu" | "nfs_cado":
            fixed = NFS_FIXED_SECONDS + NFS_SECONDS_PER_THREAD * max(threads, 1)

            return fixed + _from_anchor(NFS_ANCHOR, digits, 1 / 3, NFS_CONSTANT)
        case "yafu":
            return 2 * min(
                builtin_cpu_time("siqs", digits, threads=threads), builtin_cpu_time("nfs_cado", digits, threads=threads)
            )
        case _:
            msg = f"No built-in CPU time for {method}" + (" without a B1" if method == "ecm" else "")
            raise ValueError(msg)


def cpu_limit(  # ruff: ignore[too-many-parameters] (ECM's curves and the threads are each a keyword)
    method: str, digits: int, longest: float | None, *, b1: int | None = None, curves: int = 1, threads: int = 1
) -> float:
    """Give the CPU time a run of a method on a composite of a size may use, as the module describes.

    Args:
        method: The method, as builtin_cpu_time takes it.
        digits: The composite's size.
        longest: The longest CPU time the model expects of the run, in seconds, or None if it has no cost for it.
        b1: ECM's B1.
        curves: ECM's curves, as asked for.
        threads: The threads the run has.

    Returns:
        float: The CPU time, in seconds.
    """
    if longest is not None:
        return max(MIN_CPU_LIMIT, RUNAWAY_MULTIPLE * longest)

    fallback = builtin_cpu_time(method, digits, b1=b1, curves=curves, threads=threads)

    return max(MIN_CPU_LIMIT, FALLBACK_MULTIPLE * fallback)
