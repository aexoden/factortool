# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The parameters ECM runs with, where the tool that runs it doesn't report them."""

from __future__ import annotations

import math

from functools import cache

# The values GMP-ECM's stage 2 takes for the step between its baby steps (d1, as bestD calls it), in increasing order of
# Euler's totient, when it uses a power of two baby steps, as it does with its default NTT.
GMP_ECM_D1 = (
    12,
    30,
    60,
    120,
    240,
    510,
    1020,
    2310,
    4620,
    9240,
    19110,
    39270,
    79170,
    158340,
    324870,
    690690,
    1345890,
    2852850,
    5705700,
    11741730,
    23130030,
    48498450,
    96996900,
)

# The most blocks GMP-ECM's stage 2 is split into before it moves to the next d1.
GMP_ECM_MAX_BLOCKS = 6

# GMP-ECM's default B2 before rounding is (B1 * 11 / 6) ** this, as YAFU's model of it gives it. GMP-ECM itself uses
# 1.424828748, but the effective B2s it reports match this exponent across B1 = 10^3 to 10^10.
GMP_ECM_B2_EXPONENT = 1.43

# The smallest prime a d1 may not be divisible by for d2 to be used, and the bound below which d2 is chosen.
GMP_ECM_MIN_D2 = 5
GMP_ECM_MAX_D2 = 25


def _totient(n: int) -> int:
    """Count the integers up to n that are coprime to it.

    Returns:
        int: Euler's totient of n.
    """
    result = n
    remaining = n
    q = 2

    while q * q <= remaining:
        if remaining % q == 0:
            while remaining % q == 0:
                remaining //= q

            result -= result // q

        q += 1

    if remaining > 1:
        result -= result // remaining

    return result


def _coprime_count(start: int, end: int, d2: int) -> int:
    """Count the integers from start to end, inclusive, that d2 doesn't divide.

    Returns:
        int: The count.
    """
    return (end - start + 1) - (end // d2 - (start - 1) // d2)


def _d2(d1: int, baby_steps: int) -> int:
    """Choose d2 for a d1, the multiples of which stage 2 skips.

    It is the smallest prime from 5 to 23 that doesn't divide d1, or 1 if there is none or too few baby steps for it.

    Returns:
        int: The d2.
    """
    for d2 in range(GMP_ECM_MIN_D2, GMP_ECM_MAX_D2, 2):
        if d2 % 3 == 0:
            continue

        if d1 % d2 != 0:
            return d2 if d2 - 1 <= baby_steps else 1

    return 1


@cache
def gmp_ecm_default_b2(b1: int) -> int:
    """Give the B2 GMP-ECM runs ECM's stage 2 to when none is given, as it reports it.

    GMP-ECM aims for a B2 of (B1 * 11 / 6) ** 1.43, then rounds it up to the end of the last block of the stage 2 it
    chooses (its bestD, with the power-of-two baby steps of its default NTT). This follows YAFU's model of that choice,
    with the end of the last block corrected to match what GMP-ECM 7 reports, which it does for every B1 of the ECM
    schedule and every other tried from 1,000 up, though at a few smaller ones (23, 91 and 394) it is one too high. It
    doesn't depend on the number, apart from numbers too large for the NTT, far beyond what factortool runs.

    Returns:
        int: The B2.
    """
    target = math.pow(11 / 6 * b1, GMP_ECM_B2_EXPONENT)

    if target <= b1:
        return b1

    d1 = d2 = baby_steps = blocks = first = 0

    for d1 in GMP_ECM_D1:
        baby_steps = 1 << (_totient(d1) // 2 - 1).bit_length()
        d2 = _d2(d1, baby_steps)

        # The multiples of d1 covered, from the first whose block reaches B1 to the last whose block reaches B2,
        # leaving out those d2 divides.
        first = math.ceil((b1 - (d1 - 1) * d2) / d1)
        last = math.floor((target + (d1 - 1) * d2) / d1)
        multiples = last - first + 1

        if d2 > 1:
            multiples -= last // d2 - first // d2

        blocks = max(1, math.ceil(multiples / baby_steps))

        if blocks <= GMP_ECM_MAX_BLOCKS:
            break

    # The last multiple covered, once every block is full.
    wanted = blocks * baby_steps

    if d2 > 1:
        last = first - 1 + wanted * d2 // (d2 - 1)

        while _coprime_count(first, last, d2) < wanted:
            last += 1

        while last > first and _coprime_count(first, last - 1, d2) >= wanted:
            last -= 1

        # A multiple of d2 that follows is covered too.
        if (last + 1) % d2 == 0:
            last += 1
    else:
        last = first + wanted - 1

    return max(d1 * (last - d2 + 1) + d2 - 1, math.ceil(target))
