# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the theoretical chances of finding a factor."""

from __future__ import annotations

import math

from typing import cast

import numpy as np
import pytest

from factortool import chances
from factortool.chances import (
    MAX_FACTOR_DIGITS,
    PM1_EXTRA_SMOOTHNESS,
    Pm1Method,
    YafuPretests,
    dickman_rho,
    ecm_chance,
    ecm_curve_chance,
    miss_chance,
    pretest_chance,
    size_bins,
    smooth_chance,
)
from factortool.constants import PM1_B1, PM1_EFFECTIVE_B2, PP1_EFFECTIVE_B2, RHO_GCDS
from factortool.ecm import gmp_ecm_default_b2


def test_dickman_rho_matches_known_values() -> None:
    """Dickman's rho matches its known values, and is 1 up to 1, relatively accurate far into its tail."""
    rho = dickman_rho(np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0]))
    known = [1.0, 1.0, 1 - math.log(2), 0.0486083882, 0.0049109256, 0.0003547247, 1.964969635e-5, 2.770171838e-11]

    assert rho == pytest.approx(known, rel=2e-4)


# GMP-ECM 7's expected curves for each level of its classic table, which its model gives.
@pytest.mark.parametrize(
    ("b1", "digits", "curves"),
    [(11_000, 20, 74), (50_000, 25, 221), (250_000, 30, 453), (1_000_000, 35, 984), (3_000_000, 40, 2541)],
)
def test_ecm_curve_chance_matches_gmp_ecm(b1: int, digits: int, curves: int) -> None:
    """A curve's chance at a level's B1 and default B2 gives GMP-ECM's expected curves for its digits."""
    chance = ecm_curve_chance(b1, gmp_ecm_default_b2(b1))[[digits - 1]]

    assert 1 / chance == pytest.approx([curves], rel=0.02)


def test_ecm_chance_compounds_curves_and_efficiency() -> None:
    """Several curves miss only if each does, and efficiency scales each curve's chance."""
    one = ecm_chance(11_000, None, 1)
    ten = ecm_chance(11_000, None, 10, efficiency=2.0)

    assert ten == pytest.approx(1 - (1 - np.minimum(2 * one, 1)) ** 10)


def test_smooth_chance_falls_with_size_and_rises_with_bounds() -> None:
    """Larger numbers are less often smooth, and larger bounds make them more so."""
    log_x = np.array([30.0, 40.0, 50.0])
    small = smooth_chance(log_x, 1000, 1000)
    staged = smooth_chance(log_x, 1000, 100_000)

    assert np.all(np.diff(small) < 0)
    assert np.all(staged > small)
    assert smooth_chance(np.array([5.0]), 1000, 1000) == pytest.approx([1.0])


def test_pretest_chances() -> None:
    """Trial factoring finds every factor below its bound, and rho and P-1 fall away above it."""
    tf = pretest_chance("tf")
    rho = pretest_chance("rho")
    pm1 = pretest_chance("pm1")

    assert list(tf[:8]) == [1, 1, 1, 1, 1, 1, 0, 0]
    assert pm1[10] > pm1[20] > pm1[30]

    # As measured of YAFU's serial rho: every factor of up to 11 digits, and of 12 and 13 digits, a third and a
    # twentieth of those in each size, which the chance at the middle of the size overstates.
    assert list(rho[:10]) == pytest.approx([1.0] * 10, abs=1e-6)
    assert rho[10] > 0.99
    assert 0.35 < rho[11] < 0.55
    assert 0.03 < rho[12] < 0.1
    assert not rho[30]


def test_vectorized_rho_finds_more_with_more_polynomials() -> None:
    """Vectorized rho's eight polynomials find more than serial rho's three."""
    # As measured of YAFU's vectorized rho: 12 and 13-digit factors two thirds and a fifth of the time, which the
    # chance at the middle of the size overstates.
    serial = pretest_chance("rho")
    vector = pretest_chance("rho", YafuPretests(rho_polynomials=8))

    assert np.all(vector >= serial)
    assert 0.6 < vector[11] < 0.9
    assert 0.1 < vector[12] < 0.25
    assert miss_chance(["rho"], YafuPretests(rho_polynomials=8)) == pytest.approx(1 - vector)


VECTOR_PM1 = YafuPretests(pm1=Pm1Method(8, 2, PP1_EFFECTIVE_B2))


def test_vectorized_p_1_finds_more_than_gmp_ecms() -> None:
    """YAFU's vectorized P±1 finds more than GMP-ECM's P-1, as each base works modulo p - 1 or p + 1."""
    # As measured of YAFU's vectorized P±1 and GMP-ECM's P-1 on primes at the middle of each size (3,000 of each).
    measured = {10: (0.894, 0.743), 12: (0.727, 0.532), 14: (0.510, 0.332), 16: (0.300, 0.187), 18: (0.158, 0.098)}
    vector = pretest_chance("pm1", VECTOR_PM1)
    serial = pretest_chance("pm1")

    assert np.all(vector >= serial)

    for digits, (vector_found, serial_found) in measured.items():
        assert vector[digits - 1] == pytest.approx(vector_found, rel=0.1)
        assert serial[digits - 1] == pytest.approx(serial_found, rel=0.1)

    assert miss_chance(["pm1"], VECTOR_PM1) == pytest.approx(1 - vector)


def test_vectorized_p_1s_bases_work_modulo_p_1_or_p_1_alike() -> None:
    """A base of the vectorized P±1 works modulo p - 1 or p + 1, each as likely smooth, so on its own it is P-1."""
    order = size_bins()[0] - PM1_EXTRA_SMOOTHNESS
    stage1 = smooth_chance(order, PM1_B1, PM1_B1)
    stage2 = smooth_chance(order, PM1_B1, PP1_EFFECTIVE_B2)

    assert pretest_chance("pm1", YafuPretests(pm1=Pm1Method(1, 1, PP1_EFFECTIVE_B2))) == pytest.approx(stage2)
    assert pretest_chance("pm1", YafuPretests(pm1=Pm1Method(1, 0, PP1_EFFECTIVE_B2))) == pytest.approx(stage1)
    assert pretest_chance("pm1") == pytest.approx(smooth_chance(order, PM1_B1, PM1_EFFECTIVE_B2))

    # Two bases in stage 2 work modulo both p - 1 and p + 1 half the time, and modulo one of them otherwise, when the
    # other bases do the other in stage 1, unless all of them work modulo the same one.
    both = 1 - (1 - stage2) ** 2
    one = 1 - (1 - stage2) * (1 - stage1 * (1 - 2**-6))

    assert pretest_chance("pm1", VECTOR_PM1) == pytest.approx((both + one) / 2)

    # Every base in stage 2 works modulo both unless all of them work modulo the same one.
    fft = YafuPretests(pm1=Pm1Method(8, 8, PP1_EFFECTIVE_B2))
    assert pretest_chance("pm1", fft) == pytest.approx(both * (1 - 2**-7) + stage2 * 2**-7)


def _yafu_rho_finds(tail: int, cycle: int, gcds: int) -> bool:
    """Follow YAFU's rho (brent_loop) on a sequence with a tail and a cycle of the given lengths.

    Returns:
        bool: Whether it finds the factor within its limit on gcds.
    """
    r, m, x, y, taken = 1, 256, 0, 0, 0

    while True:
        x = y
        y += r + 1
        k = 0

        while k < r:
            steps = min(m, r - k)
            found = any(x >= tail and (y + i - x) % cycle == 0 for i in range(1, steps + 1))
            y += steps
            k += m
            taken += 1

            if taken > gcds:
                return False

            if found:
                return True

        r *= 2


@pytest.mark.parametrize(
    ("tail", "cycle"),
    [(0, 1), (5, 3), (100, 7), (300, 200), (511, 255), (512, 257), (1100, 900), (2000, 1500), (3000, 70), (4096, 4095)],
)
def test_rho_reach_follows_yafus_loop(tail: int, cycle: int) -> None:
    """The longest tail with which rho finds each length of cycle is where YAFU's loop stops finding it."""
    cycles, reach = chances._rho_reach()
    longest = cast("list[float]", reach[cycles == cycle].tolist())[0]

    assert _yafu_rho_finds(tail, cycle, RHO_GCDS) == (tail <= longest)


def test_rho_reach_ends_at_the_limit_on_gcds() -> None:
    """Rho finds cycles up to the round its gcds run out in, and those of that round only up to its last gcd."""
    cycles, reach = chances._rho_reach()
    longest = int(cycles[reach >= 0].max())

    assert _yafu_rho_finds(0, longest, RHO_GCDS)
    assert not _yafu_rho_finds(0, longest + 1, RHO_GCDS)


def test_size_bins_follow_mertens() -> None:
    """The expected factors of the bins from 10^a to 10^b sum to ln(b / a)."""
    log_p, means = size_bins()

    assert len(log_p) == len(means) == MAX_FACTOR_DIGITS
    assert means[9:20].sum() == pytest.approx(math.log(20 / 9))
    assert log_p[0] == pytest.approx(0.5 * math.log(10))


def test_miss_chance_combines_the_pretests() -> None:
    """The pretests miss a factor only if each of them does."""
    miss = miss_chance(["tf", "rho"])

    assert miss == pytest.approx((1 - pretest_chance("tf")) * (1 - pretest_chance("rho")))
