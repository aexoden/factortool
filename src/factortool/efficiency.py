# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""How much more often an engine's curves of ECM find a factor than theory says, fitted from tuning's outcomes.

Tuning's composites are balanced semiprimes, so the size of the factors its runs of ECM look for is known, which
production's composites, pretested elsewhere to an unknown depth, can't show. Each engine, AVX-ECM or GMP-ECM for each
stage, uses its own curves, whose group orders may be smoother than those theory assumes.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np

from scipy import optimize

from factortool.chances import ECM_EXTRA_SMOOTHNESS, FloatArray, smooth_chance
from factortool.constants import AVX_ECM_CURVES_PER_THREAD
from factortool.costs import ECM_STARTUP_B1
from factortool.ecm import gmp_ecm_default_b2
from factortool.tools import AVX_ECM, GMP_ECM

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from factortool.costs import Versions
    from factortool.database import StateDatabase

# The engines that ran the stages of a run of ECM, each None where not known.
Engines = tuple[str | None, str | None]

# The spread of the efficiencies expected before any outcomes, as the standard deviation of their log: within a factor
# of two either way about two times in three.
PRIOR_LOG_SPREAD = math.log(2)

# The bounds of the log of an efficiency.
_LOG_BOUND = 3.0


@dataclass(frozen=True)
class EcmTrial:
    """A tuning run of ECM on a balanced semiprime: its curves, and whether they found one of its two factors."""

    log_p: float
    b1: int
    b2: int | None
    curves: int
    split: bool
    engines: Engines

    # The curves YAFU ran at once, the last batch of which found the factor if the run split, or 0 if not known.
    batch: int = 0


def ecm_batch(stage1_engine: str | None, threads: int, curves: int) -> int:
    """Give the curves YAFU runs at once, after each batch of which it stops if they found a factor.

    AVX-ECM runs AVX_ECM_CURVES_PER_THREAD on each thread at once, and GMP-ECM runs one curve at a time. Where the
    engine isn't known, the run is taken as one batch.

    Returns:
        int: The curves, at most those run.
    """
    if stage1_engine == AVX_ECM:
        return min(curves, AVX_ECM_CURVES_PER_THREAD * threads)

    return 1 if stage1_engine == GMP_ECM else curves


@dataclass(frozen=True)
class EcmEfficiency:
    """The efficiency of the curves of each pair of engines, and of all of them together for work whose are unknown."""

    pooled: float = 1.0
    by_engines: Mapping[Engines, float] = field(default_factory=dict[Engines, float])

    def of(self, engines: Engines) -> float:
        """Give the efficiency of the curves the given engines ran.

        Returns:
            float: The efficiency, or the pooled one if those engines have none of their own.
        """
        return self.by_engines.get(engines, self.pooled)


def load_ecm_trials(database: StateDatabase, versions: Versions) -> list[EcmTrial]:
    """Read the tuning runs of ECM made on the given CPU with the given YAFU, leaving out those measuring its start-up.

    Returns:
        list[EcmTrial]: The trials.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction() as db:
        rows = cast(
            "list[tuple[str, int, int | None, int, str, str | None, str | None, int]]",
            db.execute(
                "SELECT runs.n, runs.ecm_b1, runs.ecm_b2, runs.ecm_curves, runs.outcome, runs.ecm_stage1_engine, "
                "runs.ecm_stage2_engine, runs.threads FROM runs JOIN sessions ON sessions.id = runs.session_id "
                "WHERE runs.tuning = 1 AND runs.method = 'ecm' AND runs.outcome IN ('split', 'no_factor') "
                "AND runs.ecm_b1 IS NOT NULL AND runs.ecm_b1 != ? AND runs.ecm_curves > 0 "
                "AND sessions.cpu_model IS ? AND sessions.yafu_version IS ? ORDER BY runs.id",
                (ECM_STARTUP_B1, versions.cpu_model, versions.yafu),
            ).fetchall(),
        )

    return [
        EcmTrial(
            math.log(int(n)) / 2,
            b1,
            b2,
            curves,
            outcome == "split",
            (stage1, stage2),
            ecm_batch(stage1, threads, curves),
        )
        for n, b1, b2, curves, outcome, stage1, stage2, threads in rows
    ]


def _curve_chances(trials: Sequence[EcmTrial]) -> FloatArray:
    """Give the chance, from theory, that one curve of each trial finds a given one of its factors.

    Returns:
        FloatArray: The chances.
    """
    return np.array(
        [
            float(
                smooth_chance(
                    np.array([trial.log_p - ECM_EXTRA_SMOOTHNESS]), trial.b1, trial.b2 or gmp_ecm_default_b2(trial.b1)
                ).sum()
            )
            for trial in trials
        ],
        dtype=np.float64,
    )


def fit_efficiency(trials: Sequence[EcmTrial]) -> float:
    """Fit the efficiency of curves of ECM to trials, as the most probable given a prior centred on theory.

    Each curve finds each of a trial's two factors with the theoretical chance times the efficiency, so k curves miss
    both with a chance of (1 - e c)^(2 k). A run that split stopped after the batch that found one, so the curves before
    that batch missed, and its b curves found one, with a chance of 1 - (1 - e c)^(2 b).

    Returns:
        float: The efficiency, 1 without trials.
    """
    if not trials:
        return 1.0

    chances = _curve_chances(trials)
    split = np.array([trial.split for trial in trials], dtype=np.bool_)
    batches = [trial.batch or trial.curves for trial in trials]
    missed = np.array(
        [
            2 * (trial.curves - batch if trial.split else trial.curves)
            for trial, batch in zip(trials, batches, strict=True)
        ],
        dtype=np.float64,
    )
    finding = np.array([2 * batch for batch in batches], dtype=np.float64)

    def objective(log_efficiency: float) -> float:
        log_curve_miss = np.log1p(-np.clip(chances * math.exp(log_efficiency), 0.0, 1 - 1e-12))
        log_found = np.log(np.maximum(-np.expm1(finding * log_curve_miss), 1e-300))
        log_likelihood = float(missed @ log_curve_miss + log_found @ split)

        return -log_likelihood + log_efficiency**2 / (2 * PRIOR_LOG_SPREAD**2)

    result = optimize.minimize_scalar(objective, bounds=(-_LOG_BOUND, _LOG_BOUND), method="bounded")

    return math.exp(float(cast("float", result.x)))


def fit_ecm_efficiency(trials: Sequence[EcmTrial]) -> EcmEfficiency:
    """Fit the efficiency of each pair of engines' curves, and of all trials together.

    Returns:
        EcmEfficiency: The efficiencies.
    """
    by_engines: dict[Engines, list[EcmTrial]] = {}

    # Trials whose engines aren't known have no efficiency of their own, as work whose engines aren't known takes the
    # pooled one.
    for trial in trials:
        if trial.engines != (None, None):
            by_engines.setdefault(trial.engines, []).append(trial)

    return EcmEfficiency(
        fit_efficiency(trials), {engines: fit_efficiency(group) for engines, group in by_engines.items()}
    )
