# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The chance, from theory, that each step finds a prime factor of a given size.

The chances of P-1 and ECM follow GMP-ECM's model: the chance that a number near a size is smooth to B1 but for at most
one prime up to B2, from Dickman's rho function with Kruppa's correction for numbers near rather than below a size,
taking the order P-1 or a curve works in to be as likely smooth as a number a fixed factor smaller.
"""

from __future__ import annotations

import itertools
import math

from functools import cache
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from scipy import special as scipy_special

from factortool.constants import PM1_B1, PM1_EFFECTIVE_B2, RHO_GCDS, SERIAL_RHO_POLYNOMIALS
from factortool.ecm import gmp_ecm_default_b2
from factortool.util import SMALL_PRIME_LIMIT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

FloatArray = npt.NDArray[np.float64]

# The methods run once on each composite before ECM.
PretestMethod = Literal["tf", "rho", "pm1"]

# The group order of a curve of ECM is as likely smooth as a number this much smaller in the log, as its torsion makes
# it divisible by small primes. GMP-ECM's value, which an engine's efficiency (`efficiency` below) adjusts.
ECM_EXTRA_SMOOTHNESS = 3.134

# p - 1 is even, and as likely smooth as a number this much smaller in the log. GMP-ECM's value. p + 1 is too, as each
# prime power divides it as often as it does p - 1.
PM1_EXTRA_SMOOTHNESS = 1.2269688


class Pm1Method(NamedTuple):
    """How YAFU's pm1() runs: GMP-ECM's P-1, or YAFU's vectorized P±1.

    The vectorized P±1, in builds with AVX-512 since December 2026, runs P+1 from several random bases at once, each of
    which works, for a given prime p, in a group of order p - 1 or p + 1 with chance 1/2, and continues some of them in
    stage 2. YAFU runs GMP-ECM's P-1 instead on inputs below 2^64, which the chances don't tell apart, as rho finds
    nearly every factor of those.
    """

    # The bases of the vectorized P±1, or 0 where YAFU runs GMP-ECM's P-1.
    vector_bases: int = 0

    # Those of the bases continued in stage 2.
    stage2_bases: int = 0

    # The bound stage 2 runs to.
    b2: int = PM1_EFFECTIVE_B2


# GMP-ECM's P-1, which YAFU runs where it has no vectorized P±1.
GMP_ECM_PM1 = Pm1Method()


class YafuPretests(NamedTuple):
    """How a build of YAFU runs the pretests: the polynomials its rho runs, and its P-1."""

    rho_polynomials: int = SERIAL_RHO_POLYNOMIALS
    pm1: Pm1Method = GMP_ECM_PM1


# Serial rho and GMP-ECM's P-1, as YAFU ran them before its vectorized rho and P±1.
SERIAL_PRETESTS = YafuPretests()


def stored_pretests(
    rho_polynomials: int | None, pm1_vector_bases: int | None, pm1_stage2_bases: int | None, pm1_b2: int | None
) -> YafuPretests:
    """Give the pretests a session recorded its YAFU running, taking serial rho and GMP-ECM's P-1 where it didn't.

    Returns:
        YafuPretests: The pretests.
    """
    if pm1_vector_bases is None or pm1_stage2_bases is None or pm1_b2 is None:
        pm1 = GMP_ECM_PM1
    else:
        pm1 = Pm1Method(pm1_vector_bases, pm1_stage2_bases, pm1_b2)

    return YafuPretests(rho_polynomials or SERIAL_RHO_POLYNOMIALS, pm1)


# The iterations of rho between its gcds, once its rounds are that long. YAFU's fixed value.
_RHO_GCD_ITERATIONS = 256

# The largest chance of rho on one polynomial below which a factor's chance is taken as zero, as are larger factors'.
_RHO_NEGLIGIBLE = 1e-15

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
def _rho_reach() -> tuple[FloatArray, FloatArray]:
    """Give, for each length of the cycle rho's sequence modulo a prime may fall into, the longest tail rho finds.

    The tail is the part of the sequence before the cycle, and rho must find the prime within its limit on gcds. YAFU
    runs Brent's variant in rounds of r = 1, 2, 4, ... iterations. A round fixes x at the sequence's position P, steps
    r + 1 further, then compares x with each of the next r values, the product of the differences taken into a gcd
    every _RHO_GCD_ITERATIONS of them (or at the round's end). It finds the prime once x is in the cycle (P at least the
    tail) and a compared value lies a whole number of cycles on, at the first multiple of the cycle's length from r + 2
    to 2r + 1, if that comes by its last gcd.

    Returns:
        tuple[FloatArray, FloatArray]: Each length of cycle, and the longest tail with which it is found, or -1 if
            it isn't found with any.
    """
    rounds: list[tuple[int, int, int]] = []
    r, position, gcds = 1, 0, 0

    while gcds < RHO_GCDS:
        rounds.append((r, position, gcds))
        position += 2 * r + 1
        gcds += math.ceil(r / _RHO_GCD_ITERATIONS)
        r *= 2

    cycle = np.arange(1, r + 1, dtype=np.float64)
    reach = np.full_like(cycle, -1.0)

    for r, position, gcds in rounds:
        compared = np.ceil((r + 2) / cycle) * cycle
        gcd = gcds + np.ceil((compared - r - 1) / _RHO_GCD_ITERATIONS)
        reach = np.where((compared <= 2 * r + 1) & (gcd <= RHO_GCDS), position, reach)

    return cycle, reach


@cache
def _rho_certain() -> float:
    """Give the largest prime YAFU's rho always finds.

    Its sequence modulo such a prime, of at most that many values, has fallen into a cycle rho detects (_rho_reach) by
    then.

    Returns:
        float: The prime's bound.
    """
    cycle, reach = _rho_reach()
    found_by = np.minimum.accumulate(np.where(reach >= 0, reach + cycle, -1.0))

    return cast("list[float]", cycle.tolist())[int(np.argmin(found_by >= cycle))] - 1


def _rho_polynomial_chance(log_p: float) -> float:
    """Give the chance that YAFU's rho finds a prime p with one polynomial.

    The sequence is taken as a random mapping's, whose tail mu and cycle length lambda have a chance of about
    exp(-(mu + lambda)^2 / 2p) / p (Flajolet and Odlyzko), summed over those rho finds (_rho_reach). That is too rough
    for primes rho always finds (_rho_certain).

    Returns:
        float: The chance.
    """
    if log_p <= math.log(_rho_certain()):
        return 1.0

    cycle, reach = _rho_reach()
    scale = math.sqrt(2) * math.exp(log_p / 2)
    erf = cast("Callable[[FloatArray], FloatArray]", scipy_special.erf)
    found = erf((cycle + reach + 1) / scale) - erf(cycle / scale)
    chance = math.sqrt(math.pi) / scale * float(found[reach >= 0].sum())

    return min(chance, 1.0)


@cache
def _rho_polynomial_chances() -> FloatArray:
    """Give the chance that YAFU's rho finds a prime factor of each size with one polynomial.

    Returns:
        FloatArray: The chances, by size bin.
    """
    log_p = size_bins()[0]
    chance = np.zeros_like(log_p)

    for i, size in enumerate(cast("list[float]", log_p.tolist())):
        if (polynomial := _rho_polynomial_chance(size)) < _RHO_NEGLIGIBLE:
            break

        chance[i] = polynomial

    return chance


def _pm1_chance(log_p: FloatArray, pm1: Pm1Method) -> FloatArray:
    """Give the chance that YAFU's P-1, as it runs it, finds a prime factor of each size.

    GMP-ECM's P-1 finds p if p - 1 is smooth (smooth_chance). The vectorized P±1 finds it if p - 1 is B1-smooth and a
    base works in the group of order p - 1, or smooth but for one prime up to B2 and a base continued in stage 2 does,
    or either for p + 1, taken as independent of p - 1. Which of the bases work in which group is summed over.

    Returns:
        FloatArray: The chances.
    """
    order = log_p - PM1_EXTRA_SMOOTHNESS

    if pm1.vector_bases == 0:
        return smooth_chance(order, PM1_B1, pm1.b2)

    stage1 = smooth_chance(order, PM1_B1, PM1_B1)
    stage2 = smooth_chance(order, PM1_B1, pm1.b2)
    chance = np.zeros_like(log_p)
    continued = pm1.stage2_bases
    rest = pm1.vector_bases - continued
    none = np.zeros_like(log_p)

    # How many of the bases continued in stage 2, and of the rest, work in the group of order p - 1, the others p + 1.
    for minus_continued, minus_rest in itertools.product(range(continued + 1), range(rest + 1)):
        weight = math.comb(continued, minus_continued) * math.comb(rest, minus_rest) / (1 << pm1.vector_bases)
        plus_continued, plus_rest = continued - minus_continued, rest - minus_rest
        minus = stage2 if minus_continued else stage1 if minus_rest else none
        plus = stage2 if plus_continued else stage1 if plus_rest else none
        chance += weight * (minus + plus - minus * plus)

    return chance


@cache
def pretest_chance(method: PretestMethod, pretests: YafuPretests = SERIAL_PRETESTS) -> FloatArray:
    """Give the chance that a pretest, with the parameters factortool runs it with, finds a prime factor of each size.

    Trial factoring finds every prime below its bound. Rho finds a prime once its sequence modulo the prime has fallen
    into a cycle it detects (_rho_polynomial_chance), with any of its polynomials, taken as independent. P-1 finds it
    as _pm1_chance gives.

    Args:
        method: The pretest.
        pretests: How YAFU runs rho and P-1.

    Returns:
        FloatArray: The chances, by size bin.
    """
    log_p = size_bins()[0]

    if method == "tf":
        chance = (log_p < math.log(SMALL_PRIME_LIMIT)).astype(np.float64)
    elif method == "rho":
        chance = 1 - (1 - _rho_polynomial_chances()) ** pretests.rho_polynomials
    else:
        chance = _pm1_chance(log_p, pretests.pm1)

    chance.flags.writeable = False

    return chance


def miss_chance(pretests: Iterable[PretestMethod], build: YafuPretests = SERIAL_PRETESTS) -> FloatArray:
    """Give the chance that the given pretests miss a prime factor of each size bin.

    Args:
        pretests: The pretests.
        build: How YAFU runs rho and P-1.

    Returns:
        FloatArray: The chances, by size bin.
    """
    miss = np.ones(MAX_FACTOR_DIGITS, dtype=np.float64)

    for method in pretests:
        miss *= 1 - pretest_chance(method, build)

    return miss
