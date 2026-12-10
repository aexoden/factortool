# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the CPU time an external tool's run may use before it is taken to have run away."""

from __future__ import annotations

import itertools
import math

import pytest

from factortool.constants import AVX_ECM_CURVES_PER_THREAD, NFS_CADO_MIN_DIGITS
from factortool.runaway import (
    ANCHOR_DIGITS,
    FALLBACK_MULTIPLE,
    MIN_CPU_LIMIT,
    NFS_ANCHOR,
    NFS_FIXED_SECONDS,
    NFS_SECONDS_PER_THREAD,
    RUNAWAY_MULTIPLE,
    SIQS_ANCHOR,
    builtin_cpu_time,
    cpu_limit,
)

METHODS = ("rho", "pm1", "siqs", "nfs_yafu", "nfs_cado", "yafu")


def test_a_run_the_model_has_a_cost_for_may_use_a_multiple_of_its_longest_with_a_floor() -> None:
    """Test that the model's longest CPU time decides the limit, but that one measured as short has the floor."""
    assert cpu_limit("siqs", 100, 15.0) == pytest.approx(RUNAWAY_MULTIPLE * 15.0)
    assert cpu_limit("siqs", 100, 0.05) == MIN_CPU_LIMIT


def test_a_run_the_model_has_no_cost_for_may_use_a_multiple_of_the_curve_with_a_floor() -> None:
    """Test that the built-in curve decides the limit of a run the model has no cost for, at least the floor."""
    assert cpu_limit("rho", 40, None) == MIN_CPU_LIMIT
    assert cpu_limit("siqs", 90, None) == pytest.approx(FALLBACK_MULTIPLE * builtin_cpu_time("siqs", 90))
    assert cpu_limit("ecm", 60, None, b1=11000, curves=2000) == pytest.approx(
        FALLBACK_MULTIPLE * builtin_cpu_time("ecm", 60, b1=11000, curves=2000)
    )


def test_the_curves_pass_through_their_anchors() -> None:
    """Test that SIQS and NFS take the times they are anchored at, at the sizes they are anchored at, NFS with more.

    NFS takes its fixed cost besides, and more of it on more threads.
    """
    fixed = NFS_FIXED_SECONDS + NFS_SECONDS_PER_THREAD

    assert builtin_cpu_time("siqs", SIQS_ANCHOR[0]) == pytest.approx(SIQS_ANCHOR[1])
    assert builtin_cpu_time("nfs_cado", NFS_ANCHOR[0]) == pytest.approx(NFS_ANCHOR[1] + fixed)
    assert builtin_cpu_time("nfs_cado", NFS_ANCHOR[0], threads=8) == pytest.approx(
        NFS_ANCHOR[1] + fixed + 7 * NFS_SECONDS_PER_THREAD
    )


# The CPU time CADO-NFS was measured taking at its smallest sizes on a modern CPU, in seconds, by size and threads.
CADO_NFS_MEASURED = {(57, 2): 21.1, (60, 2): 23.7, (57, 4): 27.2, (60, 4): 29.9}


@pytest.mark.parametrize(("digits", "threads"), list(CADO_NFS_MEASURED))
def test_cado_nfs_at_its_smallest_sizes_is_given_far_more_than_its_fixed_cost(digits: int, threads: int) -> None:
    """Test that CADO-NFS without costs is allowed many times what it was measured taking near its smallest size.

    Its fixed cost dominates there, so the curve alone would allow it little more than that on a slower CPU.
    """
    measured = CADO_NFS_MEASURED[digits, threads]

    assert builtin_cpu_time("nfs_cado", digits, threads=threads) > measured
    assert cpu_limit("nfs_cado", NFS_CADO_MIN_DIGITS, None, threads=threads) > 20 * measured
    assert cpu_limit("nfs_cado", digits, None, threads=64) > 20 * (measured + 3 * (64 - threads))


def test_ecm_is_given_the_curves_avx_ecm_runs() -> None:
    """Test that a run of ECM is taken to run its curves rounded up to those AVX-ECM runs at once on each thread."""
    at_once = AVX_ECM_CURVES_PER_THREAD

    assert builtin_cpu_time("ecm", 80, b1=50000, curves=1) == builtin_cpu_time("ecm", 80, b1=50000, curves=at_once)
    assert builtin_cpu_time("ecm", 80, b1=50000, curves=at_once + 1) == builtin_cpu_time(
        "ecm", 80, b1=50000, curves=2 * at_once
    )
    assert builtin_cpu_time("ecm", 80, b1=50000, curves=at_once + 1, threads=2) == builtin_cpu_time(
        "ecm", 80, b1=50000, curves=2 * at_once
    )
    assert builtin_cpu_time("ecm", 80, b1=50000, curves=1, threads=4) == builtin_cpu_time(
        "ecm", 80, b1=50000, curves=4 * at_once
    )


@pytest.mark.parametrize("method", ["rho", "pm1", "ecm"])
def test_arithmetic_costs_no_less_below_the_anchor(method: str) -> None:
    """Test that ECM, P-1 and rho cost as much below ANCHOR_DIGITS as at it, as a number there fits a few words."""
    at_anchor = builtin_cpu_time(method, ANCHOR_DIGITS, b1=11000, curves=100)

    assert builtin_cpu_time(method, 20, b1=11000, curves=100) == pytest.approx(at_anchor)
    assert builtin_cpu_time(method, ANCHOR_DIGITS + 1, b1=11000, curves=100) > at_anchor


@pytest.mark.parametrize("method", [*METHODS, "ecm"])
def test_the_curves_keep_growing_through_the_sizes_run(method: str) -> None:
    """Test that each curve grows with every digit from 60 to 200 digits, ECM's for a level's curves."""
    times = [builtin_cpu_time(method, digits, b1=3_000_000, curves=2350) for digits in range(60, 201)]

    assert all(later > earlier for earlier, later in itertools.pairwise(times))


@pytest.mark.parametrize("method", METHODS)
def test_the_curves_grow_with_size_and_never_overflow(method: str) -> None:
    """Test that each curve grows with the composite's size, and stays finite however large it is."""
    times = [builtin_cpu_time(method, digits) for digits in (30, 60, 90, 120, 200, 10**6)]

    assert times == sorted(times)
    assert all(0 < x < math.inf for x in times)


def test_the_ecm_curve_grows_with_its_work() -> None:
    """Test that a run of ECM takes longer for more curves or a larger B1."""
    base = builtin_cpu_time("ecm", 80, b1=50000, curves=100)

    assert builtin_cpu_time("ecm", 80, b1=50000, curves=200) > base
    assert builtin_cpu_time("ecm", 80, b1=250000, curves=100) > base


def test_factor_takes_longer_than_the_cheaper_of_siqs_and_nfs() -> None:
    """Test that factor(), which pretests and then runs SIQS or NFS, is given more than either alone at its best."""
    for digits in (60, 95, 120):
        cheaper = min(builtin_cpu_time("siqs", digits), builtin_cpu_time("nfs_cado", digits))

        assert builtin_cpu_time("yafu", digits) > cheaper


@pytest.mark.parametrize(("method", "b1"), [("ecm", None), ("tf", None), ("cofactor", 5)])
def test_a_method_without_a_curve_is_refused(method: str, b1: int | None) -> None:
    """Test that a method the curves don't cover, or ECM without its B1, raises rather than being left unlimited."""
    with pytest.raises(ValueError, match="No built-in CPU time"):
        _ = builtin_cpu_time(method, 60, b1=b1)
