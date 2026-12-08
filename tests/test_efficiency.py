# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the efficiency of ECM's engines."""

from __future__ import annotations

import math
import random

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from factortool.database import StateDatabase

import numpy as np
import pytest

from factortool.chances import ECM_EXTRA_SMOOTHNESS, smooth_chance
from factortool.costs import LEGACY_ECM_STARTUP_B1, Engines, Versions
from factortool.ecm import gmp_ecm_default_b2
from factortool.efficiency import EcmEfficiency, EcmTrial, fit_ecm_efficiency, fit_efficiency, load_ecm_trials

AVX = ("avx-ecm", "avx-ecm")
GMP = ("gmp-ecm", "gmp-ecm")


def trials(efficiency: float, count: int, engines: Engines = AVX, seed: int = 0) -> list[EcmTrial]:
    """Simulate runs of 8 curves at B1 = 50000 on 50-digit semiprimes, whose curves have the given efficiency.

    Returns:
        list[EcmTrial]: The trials.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    log_p = 24.5 * math.log(10)
    b1 = 50_000
    chance = float(smooth_chance(np.array([log_p - ECM_EXTRA_SMOOTHNESS]), b1, gmp_ecm_default_b2(b1)).sum())
    found = 1 - (1 - min(1.0, efficiency * chance)) ** 16

    return [EcmTrial(log_p, b1, None, 8, rng.random() < found, engines) for _ in range(count)]


def test_the_fit_recovers_the_efficiency() -> None:
    """Test that enough trials pin down how much more often curves find factors than theory says."""
    assert fit_efficiency(trials(1.0, 4000)) == pytest.approx(1.0, rel=0.15)
    assert fit_efficiency(trials(2.0, 4000)) == pytest.approx(2.0, rel=0.15)


def test_without_trials_curves_are_as_theory_says() -> None:
    """Test that no trials leave the efficiency at 1, and few move it only a little."""
    assert fit_efficiency([]) == pytest.approx(1.0)
    assert fit_ecm_efficiency([]) == EcmEfficiency()
    assert 0.5 < fit_efficiency(trials(3.0, 5)) < 3.0


def test_each_pair_of_engines_is_fitted_apart() -> None:
    """Test that each pair of engines gets its own efficiency, with all trials pooled for unknown engines."""
    efficiency = fit_ecm_efficiency(trials(2.0, 3000, AVX) + trials(1.0, 3000, GMP, seed=1))

    assert efficiency.of(AVX) == pytest.approx(2.0, rel=0.2)
    assert efficiency.of(GMP) == pytest.approx(1.0, rel=0.2)
    assert efficiency.of(AVX) > efficiency.of((None, None)) > efficiency.of(GMP)


def test_trials_are_the_tuning_runs_of_ecm_on_this_machine(database: StateDatabase) -> None:
    """Test that the trials are the finished tuning runs of ECM with these tools, but earlier versions' start-up's."""
    with database.transaction() as db:
        _ = db.execute(
            "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model, yafu_version) "
            "VALUES (1, 0, 'tune', 'standard', 'CPU', '3'), (2, 0, 'tune', 'standard', 'CPU', '2')"
        )
        _ = db.executemany(
            "INSERT INTO runs (session_id, method, n, digits, started_at, threads, tuning, outcome, ecm_b1, "
            "ecm_curves, ecm_stage1_engine, ecm_stage2_engine) VALUES (?, ?, ?, 4, 0, 1, ?, ?, ?, 8, ?, ?)",
            [
                (1, "ecm", "1001", 1, "split", 11000, "avx-ecm", "avx-ecm"),
                (1, "ecm", "1003", 1, "no_factor", 11000, None, None),
                (1, "ecm", "1003", 1, "no_factor", LEGACY_ECM_STARTUP_B1, None, None),
                (1, "ecm", "1003", 0, "no_factor", 11000, None, None),
                (1, "ecm", "1003", 1, "tool_failure", 11000, None, None),
                (1, "rho", "1003", 1, "no_factor", None, None, None),
                (2, "ecm", "1003", 1, "no_factor", 11000, None, None),
            ],
        )

    loaded = load_ecm_trials(database, Versions(cpu_model="CPU", yafu="3", cado_nfs=None))

    assert loaded == [
        EcmTrial(math.log(1001) / 2, 11000, None, 8, split=True, engines=("avx-ecm", "avx-ecm"), batch=8),
        EcmTrial(math.log(1003) / 2, 11000, None, 8, split=False, engines=(None, None), batch=8),
    ]


def stopping_trials(efficiency: float, digits: int, count: int) -> list[EcmTrial]:
    """Simulate GMP-ECM runs of up to 64 curves at B1 = 50000, one at a time, stopping at the first that finds a factor.

    Returns:
        list[EcmTrial]: The trials, with the curves each ran.
    """
    rng = random.Random(digits)  # ruff: ignore[suspicious-non-cryptographic-random-usage] (Repeatable test data)
    log_p = (digits - 0.5) * math.log(10)
    b1 = 50_000
    chance = float(smooth_chance(np.array([log_p - ECM_EXTRA_SMOOTHNESS]), b1, gmp_ecm_default_b2(b1)).sum())
    per_curve = 1 - (1 - min(1.0, efficiency * chance)) ** 2
    trials: list[EcmTrial] = []

    for _ in range(count):
        curves = next((k for k in range(1, 65) if rng.random() < per_curve), None)
        trials.append(EcmTrial(log_p, b1, None, curves or 64, split=curves is not None, engines=GMP, batch=1))

    return trials


@pytest.mark.parametrize("digits", [21, 23, 25])
def test_runs_stopped_at_a_factor_dont_overstate_the_efficiency(digits: int) -> None:
    """Test that the curves a run ran before the one that found its factor count as misses, whatever the split rate."""
    assert fit_efficiency(stopping_trials(1.0, digits, 3000)) == pytest.approx(1.0, rel=0.15)


def test_unknown_engines_take_the_pooled_efficiency() -> None:
    """Test that trials whose engines aren't known have no efficiency of their own."""
    efficiency = fit_ecm_efficiency(trials(2.0, 3000, AVX) + trials(1.0, 50, (None, None), seed=1))

    assert (None, None) not in efficiency.by_engines
    assert efficiency.of((None, None)) == efficiency.pooled
