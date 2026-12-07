# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The factoring work done on a single composite."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL, MIN_FACTORABLE

# The methods run once on each composite before ECM.
PretestMethod = Literal["tf", "rho", "pm1"]


class EcmWork(BaseModel):
    """Curves of ECM run on a composite, as they ran. B2 and the engine of each stage are None where not known."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    b1: PositiveInt
    curves: PositiveInt
    b2: PositiveInt | None = None
    stage1_engine: str | None = None
    stage2_engine: str | None = None


def ecm_level_reached(work: tuple[EcmWork, ...]) -> int:
    """The highest level of the ECM schedule the given work completes, along with every level below it.

    A level is complete when the curves run with at least its B1 number at least as many as the schedule asks for.

    Returns:
        int: The level, or zero if not even the first level is complete.
    """
    reached = 0

    for level in range(ECM_MIN_LEVEL, max(ECM_CURVES) + 1):
        curves, b1 = ECM_CURVES[level]

        if sum(x.curves for x in work if x.b1 >= b1) < curves:
            break

        reached = level

    return reached


def schedule_work(level: int) -> tuple[EcmWork, ...]:
    """The work the ECM schedule runs up to and including a level, with B2 and the engines unknown.

    Returns:
        tuple[EcmWork, ...]: The work of each level in turn.
    """
    return tuple(EcmWork(b1=ECM_CURVES[x][1], curves=ECM_CURVES[x][0]) for x in range(ECM_MIN_LEVEL, level + 1))


def level_curves_left(progress: CompositeProgress, level: int) -> int:
    """Give the curves of a level of ECM left to run on a composite, as a run interrupted may have run some.

    They are the level's curves less those run on it with at least the level's B1, as ecm_level_reached counts them,
    or all of the level's if that leaves none, as for a level whose lower levels are incomplete.

    Returns:
        int: The curves.
    """
    curves, b1 = ECM_CURVES[level]
    done = sum(x.curves for x in progress.ecm_work if x.b1 >= b1)

    return curves - done if done < curves else curves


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

    @property
    def ecm_level(self) -> int:
        """The highest ECM level the work run on the composite completes, or zero if it completes none."""
        return ecm_level_reached(self.ecm_work)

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
            CompositeProgress: The same progress, for the given factor.
        """
        return self.model_copy(update={"n": n})

    def merged(self, other: CompositeProgress) -> CompositeProgress:
        """The combined progress of two records for the same composite.

        The ECM work of the two may be largely the same work, inherited from a common composite, so it is not added
        together. The record whose work reaches the higher level is kept, or the one with more curves on a tie.

        Returns:
            CompositeProgress: The progress with the methods of both, and the greater ECM work and reported t-level.
        """
        ecm_work = max(
            self.ecm_work, other.ecm_work, key=lambda work: (ecm_level_reached(work), sum(x.curves for x in work))
        )

        return self.model_copy(
            update={
                "completed": self.completed | other.completed,
                "ecm_work": ecm_work,
                "depth_weights": self.depth_weights if self.depth_weights is not None else other.depth_weights,
                "reported_t_level": max(
                    (x for x in (self.reported_t_level, other.reported_t_level) if x is not None), default=None
                ),
            }
        )
