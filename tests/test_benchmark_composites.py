# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[suspicious-non-cryptographic-random-usage] (seeded for reproducible composites)
"""Tests for the generation of benchmark composites."""

from __future__ import annotations

import random

import pytest

from factortool.benchmark.composites import MIN_DIGITS, balanced_semiprime, balanced_semiprime_factors
from factortool.util import is_prime

# Sizes from the smallest allowed through those a benchmark would use.
DIGIT_COUNTS = [MIN_DIGITS, MIN_DIGITS + 1, 20, 31, 60, 90, 120]

# Enough draws per size to make an occasional wrong size or prime likely to show.
DRAWS = 200


@pytest.mark.parametrize("digits", DIGIT_COUNTS)
def test_a_balanced_semiprime_has_two_close_primes_and_the_requested_size(digits: int) -> None:
    """Test that the factors are two distinct primes within a factor of ten of each other, of the right size."""
    rng = random.Random(0)
    balance = 10

    for _ in range(DRAWS):
        p, q = balanced_semiprime_factors(digits, rng)

        assert is_prime(p)
        assert is_prime(q)
        assert p != q
        assert max(p, q) < balance * min(p, q)
        assert len(str(p * q)) == digits


def test_the_semiprime_is_the_product_of_its_factors() -> None:
    """Test that the semiprime is drawn the same way as its factors, so their tests apply to it."""
    p, q = balanced_semiprime_factors(40, random.Random(5))

    assert balanced_semiprime(40, random.Random(5)) == p * q


def test_the_same_seed_gives_the_same_semiprime() -> None:
    """Test that a seed reproduces its semiprime, and that another seed gives a different one."""
    assert balanced_semiprime(40, random.Random(1)) == balanced_semiprime(40, random.Random(1))
    assert balanced_semiprime(40, random.Random(1)) != balanced_semiprime(40, random.Random(2))


@pytest.mark.parametrize("digits", [0, 1, MIN_DIGITS - 1])
def test_a_size_too_small_is_refused(digits: int) -> None:
    """Test that a digit count below MIN_DIGITS is refused with a clear message."""
    with pytest.raises(ValueError, match="at least"):
        _ = balanced_semiprime(digits, random.Random(0))
