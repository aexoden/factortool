# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the theoretical chances of finding a factor."""

from __future__ import annotations

import math

import numpy as np
import pytest

from factortool.chances import (
    MAX_FACTOR_DIGITS,
    dickman_rho,
    ecm_chance,
    ecm_curve_chance,
    miss_chance,
    pretest_chance,
    size_bins,
    smooth_chance,
)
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
    assert rho[5] > 0.9 > rho[6] > rho[7]
    assert pm1[10] > pm1[20] > pm1[30]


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
