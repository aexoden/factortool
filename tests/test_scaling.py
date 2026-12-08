# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for how runs scale with their threads, and how many a final method's job runs on."""

from __future__ import annotations

import pytest

from factortool.scaling import JobSizing, ThreadScaling, cpu_serial_share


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


@pytest.mark.parametrize(
    ("cpu_use", "threads", "server", "share"),
    [
        (1.0, 4, 0.0, 0.0),
        (1 / 1.3, 4, 0.0, 0.1),
        (0.25, 4, 0.0, 1.0),
        (1.25, 4, 0.0, 0.0),
        (0.1, 2, 0.0, 1.0),
        (1 / 1.3 + 0.01, 4, 0.04, 0.1),
        (0.01, 4, 0.04, 1.0),
    ],
)
def test_a_runs_cpu_time_implies_its_serial_share(cpu_use: float, threads: int, server: float, share: float) -> None:
    """Test that a run's CPU use is 1 / (1 + s (t - 1)), less the server's share over t, its share kept within 0 to 1.

    A run that used more than its threads' worth, as one whose helpers run alongside it may, implies no share at all,
    and one that used less than one thread's worth, as one that waited off the CPU may, a share of one.
    """
    assert cpu_serial_share(cpu_use, threads, server) == pytest.approx(share)
