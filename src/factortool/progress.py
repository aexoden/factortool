# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The factoring work done on a single composite."""

from __future__ import annotations

import math

from functools import lru_cache
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from factortool.chances import MAX_FACTOR_DIGITS, PretestMethod, ecm_curve_chance
from factortool.constants import ECM_CURVES, MIN_FACTORABLE
from factortool.ecm import gmp_ecm_default_b2
from factortool.pretesting import t_level_expected

if TYPE_CHECKING:
    from collections.abc import Sequence


class EcmWork(BaseModel):
    """Curves of ECM run on a composite, as they ran. B2 and the engine of each stage are None where not known."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    b1: PositiveInt
    curves: PositiveInt
    b2: PositiveInt | None = None
    stage1_engine: str | None = None
    stage2_engine: str | None = None


# A level's expected factors short of one by no more than this count as one, as sums of chances aren't exact.
_REACHED_TOLERANCE = 1e-9


@lru_cache(maxsize=4096)
def ecm_expected(work: tuple[EcmWork, ...], reported_t_level: float | None = None) -> tuple[float, ...]:
    """Give the factors of each size bin that ECM work is expected to find, as t-levels count them.

    Each curve is expected to find its chance of each (chances.ecm_curve_chance), with GMP-ECM's default B2 where its
    B2 isn't known, and a t-level a backend reported as many as its own curves would, one of its size.

    Returns:
        tuple[float, ...]: The expected factors, by size bin.
    """
    expected = np.zeros(MAX_FACTOR_DIGITS, dtype=np.float64)

    for x in work:
        expected += x.curves * ecm_curve_chance(x.b1, x.b2 or gmp_ecm_default_b2(x.b1))

    if reported_t_level is not None:
        expected += t_level_expected(reported_t_level)

    return tuple(expected.tolist())


def t_level(expected: Sequence[float]) -> float:
    """Give the t-level ECM's expected factors (ecm_expected) amount to: the size whose expected factors number one.

    Between size bins, the log of the expected factors is interpolated.

    Returns:
        float: The t-level, zero if not even the smallest factors are expected once.
    """
    if expected[0] < 1:
        return 0.0

    if (i := next((i for i, x in enumerate(expected) if x < 1), None)) is None:
        return float(len(expected))

    high, low = math.log(expected[i - 1]), math.log(expected[i])

    # The bin of factors of t digits is at index t - 1.
    return i + high / (high - low)


def level_reached(expected: Sequence[float]) -> int:
    """Give the highest level of the ECM schedule, a t-level, that ECM's expected factors (ecm_expected) reach.

    Returns:
        int: The level, or zero if they reach none.
    """
    return max((level for level in ECM_CURVES if expected[level - 1] >= 1 - _REACHED_TOLERANCE), default=0)


def ecm_level_reached(work: tuple[EcmWork, ...]) -> int:
    """Give the highest level of the ECM schedule, a t-level, the given work reaches.

    Returns:
        int: The level, or zero if the work reaches none.
    """
    return level_reached(ecm_expected(work))


def curves_to_reach(expected: Sequence[float], level: int, b2: int | None = None) -> int:
    """Give the curves of a level of ECM that bring ECM's expected factors (ecm_expected) up to the level's t-level.

    Args:
        expected: The expected factors, by size bin.
        level: The level.
        b2: The B2 the curves are to run with, or None for GMP-ECM's default.

    Returns:
        int: The curves, or those that alone reach the level (level_curves) if the expected factors already reach it.
    """
    short = 1 - expected[level - 1]

    if short <= _REACHED_TOLERANCE:
        short = 1.0

    return math.ceil(short / _level_chance(level, b2) - _REACHED_TOLERANCE)


def level_curves(level: int, b2: int | None = None) -> int:
    """Give the curves of a level of ECM that alone reach its t-level with a B2, its own (ECM_CURVES) with the default.

    Returns:
        int: The curves.
    """
    return math.ceil(1 / _level_chance(level, b2) - _REACHED_TOLERANCE)


def _level_chance(level: int, b2: int | None) -> float:
    """Give the chance a curve of a level of ECM with a B2, by default GMP-ECM's, finds a factor of the level's size.

    Returns:
        float: The chance.
    """
    b1 = ECM_CURVES[level][1]

    return float(np.interp(level - 1, np.arange(MAX_FACTOR_DIGITS), ecm_curve_chance(b1, b2 or gmp_ecm_default_b2(b1))))


def level_curves_left(progress: CompositeProgress, level: int, b2: int | None = None) -> int:
    """Give the curves of a level of ECM left to run on a composite, which bring its work up to the level's t-level.

    The work run on it and a t-level the backend reported both count (CompositeProgress.ecm_expected).

    Args:
        progress: The composite's progress.
        level: The level.
        b2: The B2 the curves are to run with, or None for GMP-ECM's default.

    Returns:
        int: The curves, or those that alone reach the level (level_curves) if the composite has already reached it.
    """
    return curves_to_reach(progress.ecm_expected, level, b2)


class CompositeProgress(BaseModel):
    """The standard-mode methods already run on a composite.

    A composite's factors inherit its progress, as each method is run once per composite and the work it did on the
    whole also covers the factors of its parts.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    n: int = Field(ge=MIN_FACTORABLE)

    # The methods run on the composite before ECM.
    completed: frozenset[PretestMethod] = frozenset()

    # The ECM work run on the composite, in the order it ran.
    ecm_work: tuple[EcmWork, ...] = ()

    # For a composite that inherited its work, the weights of the depths of pretesting elsewhere its factors may have
    # had, as the factor found when its composite was split reweighted them, or None for the backend's.
    depth_weights: tuple[float, ...] | None = None

    # The t-level of ECM the backend reported had been run on the composite, or on the composite it is a factor of,
    # before it was fetched, or None if none was reported.
    reported_t_level: PositiveFloat | None = None

    # Whether a tool ran away on the composite, so that it is to be finished by YAFU's factor() (Number._decision).
    # Its factors don't inherit it, as they are other composites.
    rescue: bool = False

    @property
    def ecm_expected(self) -> tuple[float, ...]:
        """The factors of each size bin the ECM work run on the composite and any reported are expected to find."""
        return ecm_expected(self.ecm_work, self.reported_t_level)

    @property
    def t_level(self) -> float:
        """The t-level the ECM work run on the composite and any reported amount to."""
        return t_level(self.ecm_expected)

    @property
    def ecm_level(self) -> int:
        """The highest level of the ECM schedule the work run on the composite and any reported reach, or zero."""
        return level_reached(self.ecm_expected)

    def after(self, method: PretestMethod) -> CompositeProgress:
        """The progress once the given method has also been run.

        Returns:
            CompositeProgress: The updated progress.
        """
        return self.model_copy(update={"completed": self.completed | {method}})

    def after_ecm(self, work: EcmWork) -> CompositeProgress:
        """The progress once the given ECM work has also been run.

        Returns:
            CompositeProgress: The updated progress.
        """
        return self.model_copy(update={"ecm_work": (*self.ecm_work, work)})

    def for_factor(self, n: int) -> CompositeProgress:
        """The progress inherited by a factor of this composite.

        Returns:
            CompositeProgress: The same progress, for the given factor, without the composite's rescue.
        """
        return self.model_copy(update={"n": n, "rescue": False})

    def merged(self, other: CompositeProgress) -> CompositeProgress:
        """The combined progress of two records for the same composite.

        The ECM work of the two may be largely the same work, inherited from a common composite, so it is not added
        together. The record whose work reaches the higher t-level is kept, or the one with more curves on a tie.

        Returns:
            CompositeProgress: The progress with the methods of both, the greater ECM work and reported t-level, and a
                rescue if either has one.
        """
        ecm_work = max(
            self.ecm_work, other.ecm_work, key=lambda work: (t_level(ecm_expected(work)), sum(x.curves for x in work))
        )

        return self.model_copy(
            update={
                "completed": self.completed | other.completed,
                "ecm_work": ecm_work,
                "depth_weights": self.depth_weights if self.depth_weights is not None else other.depth_weights,
                "reported_t_level": max(
                    (x for x in (self.reported_t_level, other.reported_t_level) if x is not None), default=None
                ),
                "rescue": self.rescue or other.rescue,
            }
        )
