# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""What is known of a composite's prime factors, given the pretesting it may have had elsewhere and the work run on it.

A composite's prime factors are taken as a Poisson process over the sizes, with the expected number in each size bin
given by Mertens' theorem (chances.size_bins), up to half the composite's size, as its smallest prime factor is no
larger, and conditioned on there being at least one, as the composite is known to be composite. Work run on it thins
the process by the chance of missing a factor of each size, and work that misses changes what is expected of the rest.

A backend's composites may have had any amount of pretesting elsewhere, which isn't reported, so a composite's depth is
one of the DEPTHS, each of which thins the process by its own work, with weights fitted to each backend's outcomes by
expectation maximization, weighting recent composites more. Pretesting a backend does report, as a t-level of ECM, thins
the process as work run on the composite would, and the depths are the pretesting elsewhere beyond it.
"""

from __future__ import annotations

import dataclasses
import math

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, cast

import numpy as np

from factortool.chances import (
    MAX_FACTOR_DIGITS,
    FloatArray,
    ecm_chance,
    ecm_curve_chance,
    pretest_chance,
    size_bins,
    stored_pretests,
)
from factortool.constants import FINAL_METHOD_NAMES
from factortool.ecm import gmp_ecm_default_b2
from factortool.efficiency import ecm_batch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from factortool.chances import PretestMethod, YafuPretests
    from factortool.costs import Engines
    from factortool.database import StateDatabase
    from factortool.efficiency import EcmEfficiency

# The B1 GMP-ECM's table gives each t-level, by which the depth of a t-level is the expected number of its curves needed
# to find a factor of that many digits. B1 between them is interpolated in the log.
_T_LEVEL_B1: dict[int, int] = {
    10: 300,
    15: 2_000,
    20: 11_000,
    25: 50_000,
    30: 250_000,
    35: 1_000_000,
    40: 3_000_000,
    45: 11_000_000,
    50: 43_000_000,
    55: 110_000_000,
    60: 260_000_000,
    65: 850_000_000,
}

# The t-level a composite pretested as fully as is worth doing before NFS has had, as a share of its digits. YAFU's
# default pretest ratio.
FULL_PRETEST_RATIO = 0.31

# The depths of pretesting a composite may have had elsewhere: none, trial factoring alone, ECM to each t-level, or as
# much as is worth doing before NFS.
DEPTHS: tuple[str, ...] = ("none", "tf", *(f"t{t}" for t in range(15, 65, 5)), "full")

# The weight given to having had no pretesting before a backend's outcomes are fitted, as pseudo-composites.
PRIOR_COMPOSITES = 2.0

# The number of a backend's composites after which an outcome counts for half as much, so the fit follows changes in
# what is fetched.
HALF_LIFE_COMPOSITES = 1000

# Outcomes weighing less than this are left out of a fit, which leaves the latest MAX_OUTCOMES.
_MIN_WEIGHT = 1e-3
MAX_OUTCOMES = math.floor(HALF_LIFE_COMPOSITES * math.log2(1 / _MIN_WEIGHT)) + 1

# The weight of a depth below which it is left out of the points of a chain of work (chain_points).
NEGLIGIBLE_WEIGHT = 1e-12

_EM_ITERATIONS = 200
_EM_TOLERANCE = 1e-9


def theoretical_weights() -> FloatArray:
    """Give the weights of the depths where nothing is fitted: no pretesting elsewhere.

    Returns:
        FloatArray: The weights, by depth.
    """
    weights = np.zeros(len(DEPTHS), dtype=np.float64)
    weights[0] = 1.0

    return weights


def t_level_b1(t: float) -> float:
    """Give the B1 of a t-level, interpolated in the log between those of GMP-ECM's table.

    Returns:
        float: The B1.
    """
    levels = sorted(_T_LEVEL_B1)

    return math.exp(float(np.interp(t, levels, [math.log(_T_LEVEL_B1[x]) for x in levels])))


def t_level_expected(t: float) -> FloatArray:
    """Give the factors of each size bin that ECM to a t-level is expected to find.

    A t-level is the curves at its B1 expected to find a factor of t digits, so it is expected to find c(s) / c(t) of
    each size, where c is the chance a curve finds one.

    Returns:
        FloatArray: The expected factors, by size bin.
    """
    b1 = round(t_level_b1(t))
    chance = ecm_curve_chance(b1, gmp_ecm_default_b2(b1))
    # The bin of factors of t digits is at index t - 1.
    at_t = float(np.interp(t - 1, np.arange(MAX_FACTOR_DIGITS, dtype=np.float64), chance))

    return chance / at_t


def t_level_miss(t: float) -> FloatArray:
    """Give the chance that ECM to a t-level misses a prime factor of each size bin (t_level_expected).

    Returns:
        FloatArray: The chances, by size bin.
    """
    return np.exp(-t_level_expected(t))


@cache
def reported_miss(t: float) -> FloatArray:
    """Give the chance that ECM to a t-level a backend reported was run misses a prime factor of each size bin.

    Returns:
        FloatArray: The chances, by size bin, read-only, as they are shared.
    """
    miss = t_level_miss(t)
    miss.flags.writeable = False

    return miss


@cache
def depth_miss(depth: str, digits: int) -> FloatArray:
    """Give the chance that the pretesting of a depth misses a prime factor of each size bin of a composite.

    Every depth but none includes trial factoring.

    Returns:
        FloatArray: The chances, by size bin.
    """
    if depth == "none":
        miss = np.ones(MAX_FACTOR_DIGITS, dtype=np.float64)
    else:
        miss = 1 - pretest_chance("tf")

        if depth != "tf":
            t = FULL_PRETEST_RATIO * digits if depth == "full" else float(depth.removeprefix("t"))
            miss *= t_level_miss(t)

    miss.flags.writeable = False

    return miss


def factor_bins(digits: int) -> int:
    """Give the number of size bins a composite's smallest prime factor may lie in: up to half its digits.

    Returns:
        int: The bins.
    """
    return min(max(1, -(-digits // 2)), MAX_FACTOR_DIGITS)


@cache
def _expected_factors(digits: int) -> FloatArray:
    """Give the expected number of prime factors of a composite in each size bin up to half its digits, by depth.

    Returns:
        FloatArray: The expected numbers, by depth and size bin, read-only, as they are shared.
    """
    bins = factor_bins(digits)
    means = size_bins()[1][:bins]
    expected = np.stack([means * depth_miss(depth, digits)[:bins] for depth in DEPTHS])
    expected.flags.writeable = False

    return expected


def _composite_chance(undetected: FloatArray) -> FloatArray:
    """Give the chance, for each depth, that there is at least one factor among those expected.

    Returns:
        FloatArray: The chances, by depth.
    """
    return -np.expm1(-undetected.sum(axis=-1))


@dataclass(frozen=True)
class FactorPosterior:
    """What is known of a composite's prime factors: the weight of each depth, and the factors expected of each.

    The expected factors are those not yet found, by depth and size bin, before conditioning on there being any.
    """

    digits: int
    weights: FloatArray
    expected: FloatArray

    @classmethod
    def fresh(cls, digits: int, weights: FloatArray) -> FactorPosterior:
        """Describe a composite that came to factortool with no work run on it.

        A depth under which it couldn't be composite, its pretesting having found every factor, is given no weight.

        Args:
            digits: The composite's size.
            weights: The weights of the depths.

        Returns:
            FactorPosterior: The posterior.
        """
        expected = _expected_factors(digits)

        return cls(digits, _normalized(weights * (_composite_chance(expected) > 0)), expected)

    def after_miss(self, miss: FloatArray) -> FactorPosterior:
        """Update the posterior for work that found no factor.

        Returns:
            FactorPosterior: The posterior, with the depths reweighted by how likely each made the work miss.
        """
        after = self.expected * miss[: self.expected.shape[1]]

        return dataclasses.replace(
            self, weights=_normalized(self.weights * self._miss_likelihood(after)), expected=after
        )

    def _miss_likelihood(self, after: FloatArray) -> FloatArray:
        """Give the chance, for each depth, that work leaving the given factors undetected found none.

        It is P(none detected, some left) / P(some): (e^-D - e^-V) / (1 - e^-V), where V are the factors expected
        before and D those detected.

        Returns:
            FloatArray: The chances, by depth.
        """
        before = _composite_chance(self.expected)
        detected = (self.expected - after).sum(axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            likelihood = np.exp(-detected) * _composite_chance(after) / before

        return np.where(before > 0, likelihood, 0.0)

    def split_chance(self, detect: FloatArray) -> float:
        """Give the chance that work with the given chance of detecting a factor of each size finds one.

        Returns:
            float: The chance.
        """
        return float(self.weights @ (1 - self._miss_likelihood(self.expected * (1 - detect[: self.expected.shape[1]]))))

    def found(self, detect: FloatArray) -> FloatArray:
        """Give the chance that the smallest factor work finds is of each size bin.

        It is of a bin if the work finds one there and none in the bins below, which over the bins sums to the chance
        it finds any (split_chance).

        Returns:
            FloatArray: The chance of each depth and size bin of the smallest factor found.
        """
        found = self.expected * detect[: self.expected.shape[1]]
        before = _composite_chance(self.expected)
        below = np.cumsum(found, axis=1) - found

        with np.errstate(invalid="ignore", divide="ignore"):
            joint = -np.expm1(-found) * np.exp(-below) / before[:, np.newaxis]

        return np.where(before[:, np.newaxis] > 0, joint, 0.0) * self.weights[:, np.newaxis]


@dataclass(frozen=True)
class ChainPoints:
    """What is known at each point of a chain of work, each step run after those before it all found nothing.

    Each array is by chain, if more than one, and step first: the chance it finds a factor
    (FactorPosterior.split_chance), the chance the smallest factor it finds is of each depth and size bin
    (FactorPosterior.found), and the factors expected once it ran, of each depth, up to each size bin.
    """

    splits: FloatArray
    found: FloatArray
    left: FloatArray


def chain_points(posterior: FactorPosterior, detects: FloatArray) -> ChainPoints:
    """Describe each point of some chains of work from a posterior, all of them at once.

    The posterior after several steps that found nothing is that after their misses together, so each point's is had
    from the start's, as FactorPosterior.after_miss would give it step by step. Depths of no more than
    NEGLIGIBLE_WEIGHT are left out, which changes each chance by no more than about that, and the found and left
    arrays are by the depths kept.

    Args:
        posterior: The posterior at the chain's start.
        detects: The chance each step finds a factor of each size bin, by chain, if more than one, and step.

    Returns:
        ChainPoints: The points.
    """
    # The depths of negligible weight are left out, as they make no difference to any point but cost as much as any.
    kept = posterior.weights > NEGLIGIBLE_WEIGHT
    weights0, expected0 = posterior.weights[kept], posterior.expected[kept]
    bins = factor_bins(posterior.digits)
    detect = detects[..., :bins]
    reach = np.cumprod(np.concatenate([np.ones_like(detect[..., :1, :]), 1 - detect[..., :-1, :]], axis=-2), axis=-2)
    expected = expected0 * reach[..., np.newaxis, :]
    chance = _composite_chance(expected)
    weights = _chain_weights(weights0, expected0, expected, theoretical_weights()[kept])
    detected = expected * detect[..., np.newaxis, :]

    with np.errstate(invalid="ignore", divide="ignore"):
        missed = np.exp(-detected.sum(axis=-1)) * _composite_chance(expected - detected) / chance
        joint = -np.expm1(-detected) * np.exp(-(np.cumsum(detected, axis=-1) - detected)) / chance[..., np.newaxis]

    splits = (weights * (1 - np.where(chance > 0, missed, 0.0))).sum(axis=-1)
    found = np.where(chance[..., np.newaxis] > 0, joint, 0.0) * weights[..., np.newaxis]

    return ChainPoints(splits, found, np.cumsum(expected - detected, axis=-1))


def _chain_weights(weights: FloatArray, start: FloatArray, expected: FloatArray, fallback: FloatArray) -> FloatArray:
    """Give the weights of the depths at each point of chains of work, from those at their start.

    Each is the start's times the chance that the work up to the point found nothing, as FactorPosterior.after_miss
    would give it, normalized, or the fallback where none has any.

    Args:
        weights: The weights at the start, by depth.
        start: The factors expected at the start, by depth and size bin.
        expected: The factors expected at each point, by chain, if more than one, point, depth and size bin.
        fallback: The weights where none has any, by depth.

    Returns:
        FloatArray: The weights, by chain, if more than one, point and depth.
    """
    before = _composite_chance(start)

    with np.errstate(invalid="ignore", divide="ignore"):
        likelihood = np.exp(expected.sum(axis=-1) - start.sum(axis=-1)) * _composite_chance(expected) / before

    weighted = weights * np.where(before > 0, likelihood, 0.0)
    sums = weighted.sum(axis=-1, keepdims=True)

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sums > 0, weighted / sums, fallback)


def _normalized(weights: FloatArray) -> FloatArray:
    """Scale weights to sum to one, or give no pretesting all the weight if none have any.

    Returns:
        FloatArray: The weights.
    """
    total = float(weights.sum())

    return theoretical_weights() if not total > 0 else weights / total


@dataclass(frozen=True)
class Outcome:
    """What factortool's work on one fresh composite showed, for fitting its backend's depths.

    The work is the chance each run missed a factor of each size, in order, up to and including the run that ended it,
    if any. A run of a pretest or ECM that split it found a factor of found_digits. A final method that split it showed
    its smallest prime factor, of smallest_digits. If neither is given, the work found nothing.
    """

    digits: int
    misses: tuple[FloatArray, ...]
    found_digits: int | None = None
    smallest_digits: int | None = None


def outcome_likelihood(outcome: Outcome) -> FloatArray:
    """Give the chance, by depth, of what the work on a composite showed.

    Returns:
        FloatArray: The likelihoods, by depth.
    """
    return cast("FloatArray", outcome_likelihoods([outcome])[0])


def outcome_likelihoods(outcomes: Sequence[Outcome]) -> FloatArray:
    """Give the chance, by depth, of what the work on each of some composites showed, those of a size at once.

    Returns:
        FloatArray: The likelihoods, a row for each outcome, by depth.
    """
    likelihoods = np.zeros((len(outcomes), len(DEPTHS)), dtype=np.float64)
    by_size: dict[int, list[int]] = {}

    for i, outcome in enumerate(outcomes):
        by_size.setdefault(outcome.digits, []).append(i)

    for digits, indices in by_size.items():
        likelihoods[indices] = _size_likelihoods(digits, [outcomes[i] for i in indices])

    return likelihoods


def _size_likelihoods(digits: int, outcomes: Sequence[Outcome]) -> FloatArray:
    """Give the chance, by depth, of what the work on each of some composites of one size showed (outcome_likelihoods).

    Returns:
        FloatArray: The likelihoods, a row for each outcome, by depth.
    """
    expected = _expected_factors(digits)
    likelihoods = np.empty((len(outcomes), len(DEPTHS)), dtype=np.float64)
    found = [i for i, x in enumerate(outcomes) if x.found_digits is not None]
    other = [i for i, x in enumerate(outcomes) if x.found_digits is None]

    if found:
        likelihoods[found] = _found_likelihoods(expected, [outcomes[i] for i in found])

    if other:
        likelihoods[other] = _missed_likelihoods(expected, [outcomes[i] for i in other])

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(_composite_chance(expected) > 0, likelihoods / _composite_chance(expected), 0.0)


def _misses_product(outcome: Outcome, bins: int, count: int | None = None) -> FloatArray:
    """Give the chance that the first runs of an outcome's work, or all of them, missed a factor of each size bin.

    Returns:
        FloatArray: The chances, by size bin.
    """
    misses = outcome.misses if count is None else outcome.misses[:count]

    return math.prod((miss[:bins] for miss in misses), start=np.ones(bins, dtype=np.float64))


def _found_likelihoods(expected: FloatArray, outcomes: Sequence[Outcome]) -> FloatArray:
    """Give the chance, by depth, that the last run of each composite's work found a factor of its size.

    It did so after the runs before it missed every factor, and found none smaller. The factors expected of each depth
    and size bin after some runs are those expected before times the chance they all missed, so each sum over size bins
    is a product of the chances, by outcome and size bin, and the expected factors, by size bin and depth, rather than
    an array by outcome, depth and size bin, which for a backend's outcomes takes far more time and memory.

    Args:
        expected: The expected factors of the composites' size, by depth and size bin (_expected_factors).
        outcomes: The outcomes, each of a run that found a factor.

    Returns:
        FloatArray: The likelihoods before the chance of a factor at all, a row for each outcome, by depth.
    """
    bins = int(cast("int", expected.shape[-1]))
    rows = np.arange(len(outcomes))
    earlier = np.stack([_misses_product(x, bins, len(x.misses) - 1) for x in outcomes])
    last = 1 - np.stack([x.misses[-1][:bins] for x in outcomes])
    found_bin = np.array([min(x.found_digits or 0, bins) - 1 for x in outcomes], dtype=np.int64)
    below = np.arange(bins) < found_bin[:, np.newaxis]
    smaller = (earlier * last * below) @ expected.T
    chance = -np.expm1(-expected[:, found_bin].T * (earlier[rows, found_bin] * last[rows, found_bin])[:, np.newaxis])

    return np.exp(-((1 - earlier) @ expected.T) - smaller) * chance


def _missed_likelihoods(expected: FloatArray, outcomes: Sequence[Outcome]) -> FloatArray:
    """Give the chance, by depth, that each composite's work missed every factor it had.

    Where a final method showed the smallest factor, there were none below its bin and at least one in it, and otherwise
    at least one somewhere. Sums over size bins are products, as in _found_likelihoods.

    Args:
        expected: The expected factors of the composites' size, by depth and size bin (_expected_factors).
        outcomes: The outcomes, none of a run that found a factor.

    Returns:
        FloatArray: The likelihoods before the chance of a factor at all, a row for each outcome, by depth.
    """
    bins = int(cast("int", expected.shape[-1]))
    misses = np.stack([_misses_product(x, bins) for x in outcomes])
    likelihoods = np.exp(-((1 - misses) @ expected.T)) * -np.expm1(-(misses @ expected.T))

    if shown := [i for i, x in enumerate(outcomes) if x.smallest_digits is not None]:
        smallest = np.array([min(outcomes[i].smallest_digits or 0, bins) - 1 for i in shown], dtype=np.int64)
        below = np.arange(bins) < smallest[:, np.newaxis]
        # The factors expected below the smallest bin, and those detected in it and above.
        absent = below @ expected.T
        detected = ((1 - misses[shown]) * ~below) @ expected.T
        undetected = expected[:, smallest].T * misses[shown, smallest][:, np.newaxis]
        likelihoods[shown] = np.exp(-absent - detected) * -np.expm1(-undetected)

    return likelihoods


def recency_weights(count: int) -> FloatArray:
    """Give the weight of each of a backend's outcomes, oldest first, halving every HALF_LIFE_COMPOSITES.

    Returns:
        FloatArray: The weights.
    """
    ages = np.arange(count - 1, -1, -1, dtype=np.float64)

    return 0.5 ** (ages / HALF_LIFE_COMPOSITES)


def fit_depth_weights(outcomes: Sequence[Outcome]) -> FloatArray:
    """Fit the weights of the depths to a backend's outcomes, oldest first, by expectation maximization.

    Recent outcomes weigh more (recency_weights), and PRIOR_COMPOSITES pseudo-composites with no pretesting keep the
    fit near theory until there are outcomes to move it.

    Returns:
        FloatArray: The weights, by depth.
    """
    if not outcomes:
        return theoretical_weights()

    # The outcomes old enough to weigh less than _MIN_WEIGHT are left out.
    start = max(0, len(outcomes) - MAX_OUTCOMES)
    weight = recency_weights(len(outcomes))[start:]
    likelihoods = outcome_likelihoods(outcomes[start:])
    prior = PRIOR_COMPOSITES * theoretical_weights()
    weights = np.full(len(DEPTHS), 1 / len(DEPTHS), dtype=np.float64)

    for _ in range(_EM_ITERATIONS):
        joint = likelihoods * weights
        totals = joint.sum(axis=1, keepdims=True)

        with np.errstate(invalid="ignore", divide="ignore"):
            responsibilities = np.where(totals > 0, joint / totals, 0.0)

        # An outcome no depth explains, which only a model this simple allows, counts for none.
        counted = float(weight @ (totals[:, 0] > 0))
        updated = (weight @ responsibilities + prior) / (counted + PRIOR_COMPOSITES)
        converged = np.allclose(updated, weights, rtol=0, atol=_EM_TOLERANCE)
        weights = updated

        if converged:
            break

    return _normalized(weights)


# A production run as load_outcomes reads it: its composite, method, outcome, ECM's B1, B2, curves and engines, its
# threads, whether its composite was fresh, the smallest factor it found, if it split it, the t-level its backend
# reported for its composite, if any, and the polynomials its session's rho ran and how its P-1 ran, if known.
type _OutcomeRow = tuple[
    str,
    str,
    str,
    int | None,
    int | None,
    int | None,
    str | None,
    str | None,
    int,
    int | None,
    str | None,
    float | None,
    int | None,
    int | None,
    int | None,
    int | None,
]


class _Misses:
    """The chances that runs of ECM and the pretests miss a factor of each size, each worked out once (load_outcomes).

    Production runs the same few steps on many composites, so their chances repeat.
    """

    def __init__(self, efficiency: EcmEfficiency) -> None:
        """Start with none worked out, for the efficiency of ECM's engines."""
        self._efficiency: EcmEfficiency = efficiency
        self._ecm: dict[tuple[int, int | None, int, Engines], FloatArray] = {}
        self._pretests: dict[tuple[PretestMethod, YafuPretests], FloatArray] = {}

    def ecm(self, b1: int, b2: int | None, curves: int, engines: Engines) -> FloatArray:
        """Give the chance that curves of ECM run with some engines miss a factor of each size (ecm_chance).

        Returns:
            FloatArray: The chances, by size bin, read-only, as they are shared.
        """
        key = (b1, b2, curves, engines)

        if (miss := self._ecm.get(key)) is None:
            miss = self._ecm[key] = _read_only(1 - ecm_chance(b1, b2, curves, self._efficiency.of(engines)))

        return miss

    def pretest(self, method: PretestMethod, pretests: YafuPretests) -> FloatArray:
        """Give the chance that a pretest misses a factor of each size (pretest_chance).

        Returns:
            FloatArray: The chances, by size bin, read-only, as they are shared.
        """
        key = (method, pretests)

        if (miss := self._pretests.get(key)) is None:
            miss = self._pretests[key] = _read_only(1 - pretest_chance(method, pretests))

        return miss


def _read_only(values: FloatArray) -> FloatArray:
    """Make an array read-only, to be shared.

    Returns:
        FloatArray: The array.
    """
    values.flags.writeable = False

    return values


class _History:
    """The work run so far on one fresh composite, as load_outcomes reads it."""

    def __init__(self, n: str, reported_t_level: float | None) -> None:
        """Start the history of a composite, with the pretesting its backend reported, if any."""
        self.digits: int = len(n)
        self.misses: list[FloatArray] = [] if reported_t_level is None else [reported_miss(reported_t_level)]

    def add_run(self, row: _OutcomeRow, misses: _Misses) -> bool:
        """Add the chance a run of a pretest or ECM missed a factor of each size to the work.

        YAFU stops after the batch of curves that finds a factor, so the curves of a run of ECM that split the composite
        before that batch missed, and the run that found it is that batch alone.

        Returns:
            bool: Whether the run was a pretest or ECM, and so added.
        """
        _, method, outcome, b1, b2, curves, stage1, stage2, threads, *_ = row

        if method == "ecm" and b1 is not None and curves:
            batch = ecm_batch(stage1, threads, curves) if outcome == "split" else curves

            if batch < curves:
                self.misses.append(misses.ecm(b1, b2, curves - batch, (stage1, stage2)))

            self.misses.append(misses.ecm(b1, b2, batch, (stage1, stage2)))
        elif method in {"tf", "rho", "pm1"}:
            self.misses.append(misses.pretest(cast("PretestMethod", method), stored_pretests(*row[12:])))
        else:
            return False

        return True

    def outcome(self, found_digits: int | None = None, smallest_digits: int | None = None) -> Outcome:
        """Describe what the work showed.

        Returns:
            Outcome: The outcome.
        """
        return Outcome(self.digits, tuple(self.misses), found_digits, smallest_digits)


def record_reported_pretests(database: StateDatabase, backend: str, t_levels: Mapping[int, float]) -> None:
    """Record the t-levels of ECM a backend reported had been run on composites it handed out, for load_outcomes.

    Only the first t-level reported for a composite is kept, as a composite's outcome runs from its first fetch to its
    split, and a later report may count work done after runs that came before it.

    Raises:
        DatabaseError: If the database cannot be written.
    """
    if not t_levels:
        return

    with database.transaction() as db:
        _ = db.executemany(
            "INSERT OR IGNORE INTO reported_pretests (backend, n, t_level) VALUES (?, ?, ?)",
            [(backend, str(n), t) for n, t in t_levels.items()],
        )


# The runs load_outcomes reads, as the common table expressions it starts with: a backend's production runs in standard
# mode but those of the composites left out (production), and the latest MAX_OUTCOMES of their composites (recent),
# given the backend and that count. The composites are grouped by +n, so that every run isn't read in the order of
# runs_n: reading the table in the order of that index, a page at a time scattered through it, took over a minute on a
# large database on a compressing filesystem, rather than seconds read in its own order.
OUTCOME_COMPOSITES = (
    "WITH production AS (SELECT runs.*, sessions.rho_polynomials, sessions.pm1_vector_bases, "
    "sessions.pm1_stage2_bases, sessions.pm1_b2 FROM runs "
    "JOIN sessions ON sessions.id = runs.session_id "
    "WHERE runs.tuning = 0 AND sessions.backend = ? AND sessions.factoring_mode = 'standard' "
    "AND runs.n NOT IN (SELECT n FROM runs WHERE rescue = 1 OR outcome = 'smooth')), "
    "recent AS (SELECT n FROM production WHERE fresh = 1 GROUP BY +n ORDER BY MIN(id) DESC LIMIT ?) "
)


def load_outcomes(database: StateDatabase, backend: str, efficiency: EcmEfficiency) -> list[Outcome]:
    """Read what factortool's work showed of each fresh composite a backend gave it, oldest first.

    Only standard mode's runs that finished count, after any pretesting the backend reported (record_reported_pretests).
    A composite's work runs until it splits, and work since then, on a composite fetched again, starts anew. A
    composite YAFU's factor() was run on, as a tool ran away on it (RunEntry.rescue), or that ECM found smooth
    (number.EcmSmooth), is left out, as it is unlike others. Only the latest MAX_OUTCOMES composites are read, as
    older ones weigh too little to be fitted.

    Args:
        database: The state database.
        backend: The backend.
        efficiency: The efficiency of ECM's engines, for the chance its runs missed a factor.

    Returns:
        list[Outcome]: The outcomes.

    Raises:
        DatabaseError: If the database cannot be read.
    """
    with database.transaction(write=False) as db:
        rows = cast(
            "list[_OutcomeRow]",
            db.execute(
                f"{OUTCOME_COMPOSITES}"  # ruff: ignore[suspicious-sql-string-construction] (Only a constant is interpolated)
                "SELECT production.n, method, outcome, ecm_b1, ecm_b2, ecm_curves, ecm_stage1_engine, "
                "ecm_stage2_engine, threads, fresh, (SELECT factor FROM run_factors WHERE run_id = production.id "
                "ORDER BY length(factor), factor LIMIT 1), reported_pretests.t_level, rho_polynomials, "
                "pm1_vector_bases, pm1_stage2_bases, pm1_b2 FROM production "
                "LEFT JOIN reported_pretests ON reported_pretests.backend = ? AND reported_pretests.n = production.n "
                "WHERE outcome IN ('split', 'no_factor') AND production.n IN (SELECT n FROM recent) "
                "ORDER BY production.id",
                (backend, MAX_OUTCOMES, backend),
            ).fetchall(),
        )

    misses = _Misses(efficiency)
    open_histories: dict[str, _History] = {}
    outcomes: dict[int, Outcome | None] = {}
    order: dict[str, int] = {}

    for row in rows:
        n, method, outcome, fresh, smallest, reported = row[0], row[1], row[2], row[9], row[10], row[11]

        if fresh != 1:
            continue

        if (history := open_histories.get(n)) is None:
            history = open_histories[n] = _History(n, reported)
            order[n] = len(outcomes)
            outcomes[order[n]] = None

        if method in FINAL_METHOD_NAMES:
            if outcome == "split" and smallest is not None:
                outcomes[order[n]] = history.outcome(smallest_digits=len(smallest))
                del open_histories[n]

            continue

        if not history.add_run(row, misses):
            continue

        if outcome == "split" and smallest is not None:
            outcomes[order[n]] = history.outcome(found_digits=len(smallest))
            del open_histories[n]

    for n, history in open_histories.items():
        outcomes[order[n]] = history.outcome()

    return [outcome for outcome in outcomes.values() if outcome is not None]
