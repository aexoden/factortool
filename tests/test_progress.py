# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the record of the work done on a composite."""

from __future__ import annotations

import pytest

from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.ecm import gmp_ecm_default_b2
from factortool.progress import (
    CompositeProgress,
    EcmWork,
    ecm_expected,
    ecm_level_reached,
    level_curves,
    level_curves_left,
    t_level,
)

from .helpers import ladder_curves, schedule_work


def test_no_work_reaches_no_level() -> None:
    """Test that a composite with no ECM run on it has reached no level, and no t-level."""
    assert ecm_level_reached(()) == 0
    assert CompositeProgress(n=1001).t_level == 0


def test_each_level_alone_reaches_its_t_level_with_no_curve_to_spare() -> None:
    """Test that each level's curves at its B1 are the fewest that alone reach the level's t-level."""
    for level, (curves, b1) in ECM_CURVES.items():
        assert ecm_level_reached((EcmWork(b1=b1, curves=curves),)) == level
        assert ecm_level_reached((EcmWork(b1=b1, curves=curves - 1),)) < level
        assert level <= t_level(ecm_expected((EcmWork(b1=b1, curves=curves),))) < level + 0.5


def test_the_schedule_run_in_turn_reaches_the_level_it_was_run_to() -> None:
    """Test that the levels run in turn, each its curves left, reach exactly the last."""
    for level in (ECM_MIN_LEVEL, 20, 25, 40):
        assert ecm_level_reached(schedule_work(level)) == level


def test_the_levels_below_leave_fewer_curves_to_run() -> None:
    """Test that a level run after those below it runs only the curves that bring their work up to its t-level."""
    curves, _ = ECM_CURVES[30]
    progress = CompositeProgress(n=1001, ecm_work=schedule_work(29))

    assert 0 < level_curves_left(progress, 30) == ladder_curves(30) < curves / 2
    assert level_curves_left(CompositeProgress(n=1001), 30) == curves


def test_a_reached_level_is_left_whole() -> None:
    """Test that a level the work has already reached is given its own curves, as it isn't run short."""
    progress = CompositeProgress(n=1001, ecm_work=schedule_work(30))

    assert level_curves_left(progress, 25) == ECM_CURVES[25][0]


def test_a_larger_b2_leaves_fewer_curves_to_run() -> None:
    """Test that the curves left are those of the B2 they are to run with, GMP-ECM's default by default."""
    curves, b1 = ECM_CURVES[30]
    progress = CompositeProgress(n=1001)

    assert level_curves_left(progress, 30, gmp_ecm_default_b2(b1)) == curves
    assert level_curves_left(progress, 30, 10 * gmp_ecm_default_b2(b1)) < curves


def test_work_without_a_b2_counts_gmp_ecms_default() -> None:
    """Test that curves whose B2 isn't known count as having run to GMP-ECM's default B2."""
    _, b1 = ECM_CURVES[25]
    unknown = (EcmWork(b1=b1, curves=50),)
    default = (EcmWork(b1=b1, curves=50, b2=gmp_ecm_default_b2(b1)),)
    smaller = (EcmWork(b1=b1, curves=50, b2=b1 * 10),)

    assert t_level(ecm_expected(unknown)) == pytest.approx(t_level(ecm_expected(default)))
    assert t_level(ecm_expected(smaller)) < t_level(ecm_expected(default))


def test_extra_curves_at_a_higher_b1_cover_the_levels_below() -> None:
    """Test that AVX-ECM's surplus curves count towards each level they reach."""
    _, b1 = ECM_CURVES[20]

    assert ecm_level_reached((EcmWork(b1=b1, curves=64),)) > 20


def test_a_reported_t_level_counts_as_work_run() -> None:
    """Test that a t-level a backend reported counts as ECM run to it, and adds to the work run on the composite."""
    reported = CompositeProgress(n=1001, reported_t_level=30.5)

    assert reported.t_level == pytest.approx(30.5, abs=0.1)
    assert reported.ecm_level == 30
    assert CompositeProgress(n=1001, reported_t_level=10).ecm_level == 0

    with_work = reported.after_ecm(EcmWork(b1=ECM_CURVES[30][1], curves=100))

    assert with_work.t_level > reported.t_level
    assert level_curves_left(reported, 32) < ECM_CURVES[32][0]


def test_ecm_work_is_appended_in_order() -> None:
    """Test that each run of ECM adds to the composite's work, keeping what ran before it."""
    first, second = EcmWork(b1=11000, curves=16, b2=1784474), EcmWork(b1=50000, curves=8)
    progress = CompositeProgress(n=1001).after_ecm(first).after_ecm(second)

    assert progress.ecm_work == (first, second)


def test_merging_keeps_the_greater_ecm_work_rather_than_adding_it() -> None:
    """Test that two records of a composite, which may share inherited work, keep the one that reaches further."""
    shared = schedule_work(20)
    lower = CompositeProgress(n=1001, completed=frozenset({"rho"}), ecm_work=shared)
    higher = CompositeProgress(n=1001, completed=frozenset({"pm1"}), ecm_work=schedule_work(22))

    merged = lower.merged(higher)

    assert merged.completed == {"rho", "pm1"}
    assert merged.ecm_work == schedule_work(22)
    assert higher.merged(lower).ecm_work == schedule_work(22)
    assert lower.merged(lower).ecm_work == shared


def test_a_tool_running_away_on_a_composite_is_kept_when_merged_but_not_passed_to_its_factors() -> None:
    """Test that a composite either record says a tool ran away on stays so, while its factors are other composites."""
    rescued = CompositeProgress(n=1001, completed=frozenset({"tf"}), rescue=True)
    plain = CompositeProgress(n=1001)

    assert rescued.merged(plain).rescue
    assert plain.merged(rescued).rescue
    assert not plain.merged(plain).rescue
    assert not rescued.for_factor(77).rescue


def test_merging_keeps_the_depth_weights_either_has() -> None:
    """Test that merged progress keeps the depth weights a split gave either record."""
    weighted = CompositeProgress(n=77, depth_weights=(0.5, 0.5))

    assert CompositeProgress(n=77).merged(weighted).depth_weights == (0.5, 0.5)
    assert weighted.merged(CompositeProgress(n=77)).depth_weights == (0.5, 0.5)


def test_merging_keeps_the_greater_reported_t_level() -> None:
    """Test that merged progress keeps the higher t-level a backend reported for either record."""
    reported = CompositeProgress(n=77, reported_t_level=30.5)
    higher = reported.model_copy(update={"reported_t_level": 35.0})

    assert CompositeProgress(n=77).merged(reported).reported_t_level == pytest.approx(30.5)
    assert reported.merged(CompositeProgress(n=77)).reported_t_level == pytest.approx(30.5)
    assert reported.merged(higher).reported_t_level == pytest.approx(35.0)
    assert higher.merged(reported).reported_t_level == pytest.approx(35.0)
    assert CompositeProgress(n=77).merged(CompositeProgress(n=77)).reported_t_level is None


def test_a_smaller_b2_needs_more_curves_than_the_levels_own_to_reach_it() -> None:
    """Test that curves to run with a B2 below GMP-ECM's default are as many as reach the level with it."""
    curves, b1 = ECM_CURVES[30]
    b2 = gmp_ecm_default_b2(b1) * 7 // 10
    alone = level_curves(30, b2)
    below = CompositeProgress(n=1001, ecm_work=schedule_work(29))

    assert level_curves(30) == curves < alone
    assert level_curves_left(CompositeProgress(n=1001), 30, b2) == alone
    assert ecm_level_reached((EcmWork(b1=b1, curves=alone, b2=b2),)) == 30
    assert ecm_level_reached((EcmWork(b1=b1, curves=curves, b2=b2),)) < 30
    assert ecm_level_reached((*below.ecm_work, EcmWork(b1=b1, curves=level_curves_left(below, 30, b2), b2=b2))) == 30
