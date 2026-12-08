# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the record of the work done on a composite."""

from __future__ import annotations

import pytest

from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.progress import CompositeProgress, EcmWork, ecm_level_reached

from .helpers import schedule_work


def test_no_work_reaches_no_level() -> None:
    """Test that a composite with no ECM run on it has reached no level."""
    assert ecm_level_reached(()) == 0


def test_the_schedule_reaches_the_level_it_was_run_to() -> None:
    """Test that the schedule's own work up to a level reaches exactly that level."""
    for level in (ECM_MIN_LEVEL, 10, 25, 40):
        assert ecm_level_reached(schedule_work(level)) == level


def test_too_few_curves_leave_the_level_unfinished() -> None:
    """Test that a level is not reached until its curves are run with at least its B1."""
    curves, b1 = ECM_CURVES[20]
    work = (*schedule_work(19), EcmWork(b1=b1, curves=curves - 1))

    assert ecm_level_reached(work) == 19
    assert ecm_level_reached((*work, EcmWork(b1=b1 - 1, curves=100))) == 19
    assert ecm_level_reached((*work, EcmWork(b1=b1, curves=1))) == 20


def test_extra_curves_at_a_higher_b1_cover_the_levels_below() -> None:
    """Test that AVX-ECM's surplus curves count towards each level whose B1 they reach."""
    _, b1 = ECM_CURVES[15]

    assert ecm_level_reached((EcmWork(b1=b1, curves=8),)) == 15


def test_a_level_run_alone_is_reached_though_the_levels_below_were_skipped() -> None:
    """Test that a level whose curves have run is reached, even where a level below it asks for more curves."""
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL + 1]

    assert curves < ECM_CURVES[ECM_MIN_LEVEL][0]
    assert ecm_level_reached((EcmWork(b1=b1, curves=curves),)) == ECM_MIN_LEVEL + 1


def test_ecm_work_is_appended_in_order() -> None:
    """Test that each run of ECM adds to the composite's work, keeping what ran before it."""
    first, second = EcmWork(b1=11000, curves=16, b2=1784474), EcmWork(b1=50000, curves=8)
    progress = CompositeProgress(n=1001).after_ecm(first).after_ecm(second)

    assert progress.ecm_work == (first, second)


def test_merging_keeps_the_greater_ecm_work_rather_than_adding_it() -> None:
    """Test that two records of a composite, which may share inherited work, keep the one that reaches further."""
    shared = schedule_work(10)
    lower = CompositeProgress(n=1001, completed=frozenset({"rho"}), ecm_work=shared)
    higher = CompositeProgress(n=1001, completed=frozenset({"pm1"}), ecm_work=schedule_work(12))

    merged = lower.merged(higher)

    assert merged.completed == {"rho", "pm1"}
    assert merged.ecm_work == schedule_work(12)
    assert higher.merged(lower).ecm_work == schedule_work(12)
    assert lower.merged(lower).ecm_work == shared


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
