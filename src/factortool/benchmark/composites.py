# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Generation of composites of known structure for benchmarking."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import gmpy2

if TYPE_CHECKING:
    import random

# The smallest size of semiprime generated. Smaller ones can be, but are too small for any tool worth timing.
MIN_DIGITS = 4


def _power_of_ten(exponent: int) -> int:
    """Raise ten to a non-negative power.

    Returns:
        int: The power of ten.
    """
    # int ** int is typed as Any, as a negative exponent would give a float.
    return cast("int", 10**exponent)


def _random_prime(low: int, high: int, rng: random.Random) -> int:
    """Pick a random prime between low and high, inclusive. The range must contain a prime.

    Returns:
        int: The prime.
    """
    while True:
        # The smallest prime at or above a random point, which is retried if it is past the end of the range.
        p = int(gmpy2.next_prime(rng.randint(low, high) - 1))

        if p <= high:
            return p


def balanced_semiprime_factors(digits: int, rng: random.Random) -> tuple[int, int]:
    """Generate the two distinct prime factors of a balanced semiprime with exactly the given number of digits.

    The first prime is drawn from around the square root of the range of the given size, and the second is drawn to
    give a product of that size, so it is within a factor of ten of the first.

    Returns:
        tuple[int, int]: The two primes.

    Raises:
        ValueError: If the digit count is below MIN_DIGITS.
    """
    if digits < MIN_DIGITS:
        msg = f"A balanced semiprime needs at least {MIN_DIGITS} digits, not {digits}"
        raise ValueError(msg)

    low = _power_of_ten(digits - 1)
    high = _power_of_ten(digits) - 1

    p = _random_prime(int(gmpy2.isqrt(low)) + 1, int(gmpy2.isqrt(high)), rng)

    # The two ranges overlap around the square root, so the second prime could be the first again, giving a square.
    while (q := _random_prime(-(-low // p), high // p, rng)) == p:
        pass

    return p, q


def balanced_semiprime(digits: int, rng: random.Random) -> int:
    """Generate a balanced semiprime with exactly the given number of digits, as SIQS and NFS would be timed on.

    Returns:
        int: The semiprime.
    """
    p, q = balanced_semiprime_factors(digits, rng)

    return p * q
