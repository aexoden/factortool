# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The chance, from theory, that each step finds a prime factor of a given size.

The chances of P-1 and ECM follow GMP-ECM's model: the chance that a number near a size is smooth to B1 but for at most
one prime up to B2, from Dickman's rho function with Kruppa's correction for numbers near rather than below a size,
taking the order P-1 or a curve works in to be as likely smooth as a number a fixed factor smaller.
"""

from __future__ import annotations

import math

from functools import cache
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from scipy import special as scipy_special

from factortool.constants import PM1_B1, PM1_EFFECTIVE_B2, RHO_ITERATIONS
from factortool.ecm import gmp_ecm_default_b2
from factortool.util import SMALL_PRIME_LIMIT

if TYPE_CHECKING:
    from collections.abc import Iterable

    from factortool.progress import PretestMethod

FloatArray = npt.NDArray[np.float64]

# The group order of a curve of ECM is as likely smooth as a number this much smaller in the log, as its torsion makes
# it divisible by small primes. GMP-ECM's value, which an engine's efficiency (`efficiency` below) adjusts.
ECM_EXTRA_SMOOTHNESS = 3.134

# p - 1 is even, and as likely smooth as a number this much smaller in the log. GMP-ECM's value.
PM1_EXTRA_SMOOTHNESS = 1.2269688

# The polynomials YAFU's rho tries, each with RHO_ITERATIONS iterations, until one finds a factor.
RHO_POLYNOMIALS = 3

EULER_GAMMA = 0.5772156649015329

# The step and extent of the table of Dickman's rho function, beyond which it is taken as zero (rho(20) is about 1e-30).
_RHO_STEPS_PER_UNIT = 256
_RHO_MAX = 20

# The points the integral of stage 2 is evaluated at.
_STAGE2_POINTS = 65

# The largest size, in digits, of the prime factors whose chances are given.
MAX_FACTOR_DIGITS = 300

# The primes below 10, the first size bin.
_SMALL_PRIMES = (2, 3, 5, 7)


@cache
def _rho_table() -> FloatArray:
    """Tabulate Dickman's rho function from 0 to _RHO_MAX.

    It has closed forms up to 3. Beyond that, u rho(u) is the integral of rho over (u - 1, u), which the trapezoid rule
    solves for each step in turn. Unlike integrating rho'(u) = -rho(u - 1) / u, whose errors carry forward undiminished
    as rho falls, this keeps the error relative to rho, which falls super-exponentially: rho(10) is about 2.8e-11.

    Returns:
        FloatArray: rho at each multiple of 1 / _RHO_STEPS_PER_UNIT.
    """
    steps = _RHO_STEPS_PER_UNIT
    h = 1 / steps
    u = np.arange(_RHO_MAX * steps + 1, dtype=np.float64) / steps
    table = np.ones_like(u)

    first = (u > 1) & (u <= 2)  # ruff: ignore[magic-value-comparison] (Where the first closed form holds)
    table[first] = 1 - np.log(u[first])

    # Between 2 and 3, rho(u) = 1 - (1 - ln(u - 1)) ln u + Li2(1 - u) + pi^2 / 12, where Li2(1 - u) is spence(u).
    second = (u > 2) & (u <= 3)  # ruff: ignore[magic-value-comparison] (Where the second closed form holds)
    v = u[second]
    table[second] = 1 - (1 - np.log(v - 1)) * np.log(v) + scipy_special.spence(v) + math.pi**2 / 12

    # The sum of rho strictly inside the window (u - 1, u) of the next step.
    start = 3 * steps + 1
    values = cast("list[float]", table.tolist())
    inner = sum(values[start - steps + 1 : start])

    for i in range(start, len(values)):
        # u rho(u) = h (rho(u - 1) / 2 + inner + rho(u) / 2), solved for rho(u).
        values[i] = h * (values[i - steps] / 2 + inner) / (i * h - h / 2)
        inner += values[i] - values[i - steps + 1]

    return np.maximum(np.array(values, dtype=np.float64), 0.0)


def dickman_rho(alpha: FloatArray) -> FloatArray:
    """Give Dickman's rho function: the chance that a number below x has no prime factor above x^(1/alpha).

    Returns:
        FloatArray: rho at each alpha, 1 at or below 1 and 0 from _RHO_MAX.
    """
    table = _rho_table()
    u = np.arange(len(table), dtype=np.float64) / _RHO_STEPS_PER_UNIT

    return np.interp(alpha, u, table, left=1.0, right=0.0)


def _local_rho(alpha: FloatArray, log_x: FloatArray) -> FloatArray:
    """Give the chance that a number near x, rather than below it, has no prime factor above x^(1/alpha).

    Kruppa's first-order correction: rho(alpha) - gamma rho(alpha - 1) / ln x.

    Returns:
        FloatArray: The chances.
    """
    corrected = dickman_rho(alpha) - EULER_GAMMA * dickman_rho(alpha - 1) / log_x

    return np.where(alpha <= 1, 1.0, np.clip(corrected, 0.0, 1.0))


def smooth_chance(log_x: FloatArray, b1: float, b2: float) -> FloatArray:
    """Give the chance that a number near x is B1-smooth but for at most one prime factor up to B2.

    Stage 1 finds a factor whose order is B1-smooth, and stage 2 one whose order also has one prime between B1 and B2,
    q = B1^u for u from 1 to ln B2 / ln B1, which leaves a B1-smooth part of x / q, with density 1 / u.

    Args:
        log_x: The log of each number.
        b1: The stage 1 bound.
        b2: The stage 2 bound, or b1 for no stage 2.

    Returns:
        FloatArray: The chances.
    """
    log_x = np.maximum(log_x, 1e-9)
    log_b1 = math.log(b1)
    alpha = log_x / log_b1
    chance = _local_rho(alpha, log_x)

    if b2 > b1:
        beta = math.log(b2) / log_b1

        # t = alpha - u runs from alpha - beta, or 0 where q would exceed x, to alpha - 1.
        low = np.maximum(alpha - beta, 0.0)
        high = alpha - 1
        grid = np.linspace(0.0, 1.0, _STAGE2_POINTS)
        t = low[:, np.newaxis] + (high - low)[:, np.newaxis] * grid
        integrand = _local_rho(t, log_x[:, np.newaxis]) / (alpha[:, np.newaxis] - t)
        stage2 = np.trapezoid(integrand, grid, axis=1) * (high - low)
        chance += np.where(high > low, stage2, 0.0)

    return np.where(log_x <= log_b1, 1.0, np.clip(chance, 0.0, 1.0))


@cache
def size_bins() -> tuple[FloatArray, FloatArray]:
    """Give the sizes of prime factor the chances are given for, as bins of one digit each, from 1 to MAX_FACTOR_DIGITS.

    By Mertens' theorem, the expected number of prime factors of a number in a range of primes is the sum of 1 / p over
    it, which from 10^(s - 1) to 10^s is about ln(s / (s - 1)).

    Returns:
        tuple[FloatArray, FloatArray]: The log of the middle of each bin, at the geometric mean of its ends, and the
            expected number of prime factors in it.
    """
    digits = np.arange(1, MAX_FACTOR_DIGITS + 1, dtype=np.float64)
    log_p = (digits - 0.5) * math.log(10)
    means = np.log(digits / np.maximum(digits - 1, 1))
    means[0] = sum(1 / p for p in _SMALL_PRIMES)

    return log_p, means


@cache
def ecm_curve_chance(b1: int, b2: int) -> FloatArray:
    """Give the chance that one curve of ECM with the given bounds finds a prime factor of each size bin.

    Returns:
        FloatArray: The chances, by size bin.
    """
    chance = smooth_chance(size_bins()[0] - ECM_EXTRA_SMOOTHNESS, b1, b2)
    chance.flags.writeable = False

    return chance


def ecm_chance(b1: int, b2: int | None, curves: int, efficiency: float = 1.0) -> FloatArray:
    """Give the chance that curves of ECM find a prime factor of each size bin.

    Args:
        b1: The stage 1 bound.
        b2: The stage 2 bound, or None for GMP-ECM's default.
        curves: The curves run.
        efficiency: How much more likely each curve is to find a factor than theory says, for the engine running it.

    Returns:
        FloatArray: The chances, by size bin.
    """
    per_curve = np.minimum(ecm_curve_chance(b1, b2 or gmp_ecm_default_b2(b1)) * efficiency, 1.0)

    return 1 - (1 - per_curve) ** curves


@cache
def pretest_chance(method: PretestMethod) -> FloatArray:
    """Give the chance that a pretest, with the parameters factortool runs it with, finds a prime factor of each size.

    Trial factoring finds every prime below its bound. Each polynomial of rho finds a prime p within k iterations if its
    sequence modulo p has repeated by then, which it has with a chance of about 1 - exp(-k^2 / 2p).

    Returns:
        FloatArray: The chances, by size bin.
    """
    log_p = size_bins()[0]

    if method == "tf":
        chance = (log_p < math.log(SMALL_PRIME_LIMIT)).astype(np.float64)
    elif method == "rho":
        chance = -np.expm1(-RHO_POLYNOMIALS * RHO_ITERATIONS**2 * np.exp(-log_p) / 2)
    else:
        chance = smooth_chance(log_p - PM1_EXTRA_SMOOTHNESS, PM1_B1, PM1_EFFECTIVE_B2)

    chance.flags.writeable = False

    return chance


def miss_chance(pretests: Iterable[PretestMethod]) -> FloatArray:
    """Give the chance that the given pretests miss a prime factor of each size bin.

    Returns:
        FloatArray: The chances, by size bin.
    """
    miss = np.ones(MAX_FACTOR_DIGITS, dtype=np.float64)

    for method in pretests:
        miss *= 1 - pretest_chance(method)

    return miss
