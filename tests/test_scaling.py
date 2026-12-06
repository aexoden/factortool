# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for how runs scale with their threads, and how many a final method's job runs on."""

from __future__ import annotations

import pytest

from factortool.scaling import JobSizing, ThreadScaling


@pytest.mark.parametrize(
    ("job_limit", "threads"),
    [(None, 1), (1000.0, 1), (999.0, 2), (300.0, 5), (280.0, 5), (279.0, 6), (50.0, 8)],
)
def test_a_job_runs_on_the_fewest_threads_within_the_job_limit(job_limit: float | None, threads: int) -> None:
    """Test that a job takes the fewest threads on which it is within the limit, all of them if none, or one without.

    At the default serial share of 10%, 1000s on one thread take 325s on four and 280s on five.
    """
    assert JobSizing(8, job_limit).threads(1000.0, ThreadScaling()) == threads


def test_a_job_that_scales_worse_needs_more_threads() -> None:
    """Test that a run's threads follow its scaling: none serial divides it evenly, half never brings it within."""
    sizing = JobSizing(8, 300.0)

    assert sizing.threads(1000.0, ThreadScaling(0.0, measured=True)) == 4
    assert sizing.threads(1000.0, ThreadScaling(0.5, measured=True)) == 8


def test_with_one_cpu_a_job_runs_on_one_thread() -> None:
    """Test that with a single CPU, every job runs on it, however long it takes."""
    assert JobSizing(1, 10.0).threads(1000.0, ThreadScaling()) == 1
