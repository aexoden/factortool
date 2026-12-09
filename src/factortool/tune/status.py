# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""How far tuning has come: which sizes are settled, and the time its runs are forecast to take still."""

from __future__ import annotations

import time

from dataclasses import dataclass
from typing import TYPE_CHECKING

from factortool.tune.planner import simulate
from factortool.util import format_duration

if TYPE_CHECKING:
    from factortool.tune.planner import Assessment

# The most runs a forecast of the time left schedules, beyond which it stops and gives the time as at least theirs.
# Each run it schedules is chosen as tuning chooses one, which takes tenths of a second where many runs remain, so it is
# capped to keep a forecast within a minute or so of a CPU.
FORECAST_MAX_RUNS = 300


@dataclass(frozen=True)
class SizeProgress:
    """Whether a size is settled (but for the steps --methods leaves out), and how closely its expected cost is known.

    The uncertainty is a share of the cost, infinite where a step has no estimate.
    """

    digits: int
    settled: bool
    uncertainty: float


@dataclass(frozen=True)
class Forecast:
    """The runs tuning is forecast to make still, from an assessment, and the time they take on tuning's CPUs.

    Where the forecast stopped at FORECAST_MAX_RUNS, or has probes, the first runs of steps with no runs, after which
    it can't see how the step's other runs will go, the time is at least the time left. It is the forecast --plan
    prints, so as rough: each run changes the costs, and with them the runs that follow.
    """

    runs: int
    wall: float
    capped: bool

    # The probes among the runs.
    probes: int

    # The seconds of a CPU the forecast took.
    cpu_time: float


@dataclass(frozen=True)
class Progress:
    """How far tuning has come, as of an assessment: each size's progress, and a forecast, if one was made."""

    sizes: tuple[SizeProgress, ...]
    forecast: Forecast | None = None

    @property
    def settled(self) -> frozenset[int]:
        """The sizes settled."""
        return frozenset(x.digits for x in self.sizes if x.settled)


def forecast(assessment: Assessment, max_runs: int = FORECAST_MAX_RUNS) -> Forecast:
    """Forecast the runs tuning would make from an assessment until every size settles, and the time they would take.

    It is as --plan forecasts them, but for any time limit, so that it says how long tuning would take to finish.

    Args:
        assessment: The assessment.
        max_runs: The most runs to schedule.

    Returns:
        Forecast: The forecast.
    """
    start = time.process_time()
    runs = simulate(
        assessment,
        cpus=assessment.setup.cpus,
        duration=lambda candidate: candidate.wall or 0.0,
        max_runs=max_runs,
    )
    wall = max((x.end for x in runs), default=0.0)
    probes = sum(x.candidate.kind == "probe" for x in runs)

    return Forecast(len(runs), wall, len(runs) >= max_runs, probes, time.process_time() - start)


def progress(assessment: Assessment, forecast: Forecast | None = None) -> Progress:
    """Give how far tuning has come as of an assessment, with a forecast made from it, if any.

    A size counts as settled where only the steps --methods leaves out keep it from it, as no run tuning makes would
    settle it further, and the report at the end counts it as settled but for them.

    Returns:
        Progress: The progress.
    """
    sizes = tuple(
        SizeProgress(x.digits, all(r.kind == "excluded" for r in x.reasons), x.uncertainty) for x in assessment.sizes
    )

    return Progress(sizes, forecast)


def forecast_left(forecast: Forecast, elapsed: float) -> str:
    """Describe the time a forecast gives as left, once the given seconds have passed since it was made.

    Args:
        forecast: The forecast.
        elapsed: The seconds since it was made.

    Returns:
        str: The time: "about 2h 40m"; "at least 5h 10m" where the forecast stopped at its most runs or has probes;
            "unknown" where it has probes and gives under a second; or "little" once the time it gave has passed.
    """
    left = max(forecast.wall - elapsed, 0.0)

    if forecast.capped or forecast.probes:
        return f"at least {format_duration(left)}" if left >= 1 or forecast.capped else "unknown"

    return f"about {format_duration(left)}" if left >= 1 else "little"
