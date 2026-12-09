# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""What tuning is doing and how far it has come: its jobs, the sizes settled and the time its runs take still."""

from __future__ import annotations

import itertools
import time

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from factortool.tune.planner import forecast_time, simulate
from factortool.util import format_count, format_duration

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    it can't see how the step's other runs will go, or projected runs, at sizes a step has no runs near, whose time it
    leaves out (forecast_time), the time is at least the time left. It is the forecast --plan prints, so as rough: each
    run changes the costs, and with them the runs that follow.
    """

    runs: int
    wall: float
    capped: bool

    # The probes among the runs.
    probes: int

    # The projected runs among the runs.
    projected: int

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
    runs = simulate(assessment, cpus=assessment.setup.cpus, duration=forecast_time, max_runs=max_runs)
    wall = max((x.end for x in runs), default=0.0)
    probes = sum(x.candidate.kind == "probe" for x in runs)
    projected = sum(x.candidate.projected for x in runs)

    return Forecast(len(runs), wall, len(runs) >= max_runs, probes, projected, time.process_time() - start)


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
        str: The time: "about 2h 40m"; "at least 5h 10m" where the forecast stopped at its most runs or has probes or
            projected runs; "unknown" where it has probes or projected runs and gives under a second; or "little" once
            the time it gave has passed.
    """
    left = max(forecast.wall - elapsed, 0.0)

    if forecast.capped or forecast.probes or forecast.projected:
        return f"at least {format_duration(left)}" if left >= 1 or forecast.capped else "unknown"

    return f"about {format_duration(left)}" if left >= 1 else "little"


@dataclass(frozen=True)
class RunStarted:
    """A run started, keyed by its place among the runs started, at a time by the wall clock."""

    key: int
    label: str
    threads: int
    expected: float | None
    at: float


@dataclass(frozen=True)
class RunEnded:
    """A run ended: made, in full or stopping as it found the factor, or its tool failed, or it was abandoned."""

    key: int
    outcome: Literal["made", "failed", "abandoned"]


@dataclass(frozen=True)
class RefitStarted:
    """A refit started, holding a CPU, at a time by the wall clock."""

    at: float


@dataclass(frozen=True)
class RefitEnded:
    """A refit ended, giving how far tuning has come, its forecast, if any, made as of when the refit started."""

    progress: Progress


@dataclass(frozen=True)
class Waiting:
    """Why the free CPUs wait rather than run, if known: the status forgets it as a run starts."""

    reason: str | None


type StatusEvent = RunStarted | RunEnded | RefitStarted | RefitEnded | Waiting


@dataclass
class Job:
    """A run being made, or the refit running, on the CPUs given by their place among tuning's, from zero."""

    label: str
    cpus: tuple[int, ...]
    began: float
    expected: float | None = None


def format_cpus(cpus: Sequence[int]) -> str:
    """Name CPUs by their place among tuning's, counting from one, consecutive ones as a range.

    Returns:
        str: The CPUs, "CPU 3" or "CPUs 3-4" (with an en dash), or "no CPU" for none, as no job should hold.
    """
    places = sorted(x + 1 for x in cpus)

    if not places:
        return "no CPU"

    if len(places) == 1:
        return f"CPU {places[0]}"

    if places == list(range(places[0], places[-1] + 1)):
        return f"CPUs {places[0]}\u2013{places[-1]}"

    return "CPUs " + ", ".join(str(x) for x in places)


class TuneStatus:
    """What tuning is doing and how far it has come, kept from the events it gives as it goes (StatusEvent).

    The CPUs are tuning's, numbered by their place among them, as tuning doesn't pin its jobs to CPUs: each run takes
    the lowest it finds free as it starts, as does a refit, which holds one.
    """

    def __init__(self, cpus: int, start: float, time_limit: float | None = None) -> None:
        """Start with nothing running, on tuning's CPUs, from its start by the wall clock, with its time limit."""
        self.cpus: int = cpus
        self.start: float = start
        self.time_limit: float | None = time_limit
        self.jobs: dict[int, Job] = {}
        self.refit: Job | None = None
        self.made: int = 0
        self.failed: int = 0
        self.waiting: str | None = None
        self.progress: Progress | None = None

        # The latest forecast, and when the refit that made it started, by the wall clock.
        self.forecast: tuple[Forecast, float] | None = None

    def apply(self, event: StatusEvent) -> None:
        """Note an event."""
        match event:
            case RunStarted():
                cpus = self._free(event.threads)
                self.jobs[event.key] = Job(event.label, cpus, event.at, event.expected)
                self.waiting = None
            case RunEnded():
                if self.jobs.pop(event.key, None) is not None:
                    self.made += event.outcome == "made"
                    self.failed += event.outcome == "failed"
            case RefitStarted():
                self.refit = Job("refitting the costs", self._free(1), event.at)
            case RefitEnded():
                if event.progress.forecast is not None and self.refit is not None:
                    self.forecast = (event.progress.forecast, self.refit.began)

                self.progress, self.refit = event.progress, None
            case Waiting():
                self.waiting = event.reason

    def _free(self, count: int) -> tuple[int, ...]:
        """Give the lowest CPUs free, as many as asked for, or as many as are free if fewer are.

        Returns:
            tuple[int, ...]: The CPUs.
        """
        held = {x for job in self.held() for x in job.cpus}

        return tuple(itertools.islice((x for x in range(self.cpus) if x not in held), count))

    def held(self) -> list[Job]:
        """Give the runs being made and the refit running, if any, in the order of their first CPUs.

        Returns:
            list[Job]: The jobs.
        """
        jobs = [*self.jobs.values(), *([] if self.refit is None else [self.refit])]

        return sorted(jobs, key=lambda x: min(x.cpus, default=self.cpus))

    def free(self) -> list[int]:
        """Give the CPUs no job holds.

        Returns:
            list[int]: The CPUs.
        """
        held = {x for job in self.held() for x in job.cpus}

        return [x for x in range(self.cpus) if x not in held]

    def time_left(self, now: float) -> str | None:
        """Describe the time the latest forecast gives as left, if one was made (forecast_left).

        Returns:
            str | None: The time, or None if no forecast was made.
        """
        if self.forecast is None:
            return None

        made, at = self.forecast

        return forecast_left(made, now - at)

    def summary(self, now: float) -> str:
        """Sum up how far tuning has come, for the log: the sizes settled, the runs made and the time left.

        Returns:
            str: The summary.
        """
        parts = [f"Tuning for {format_duration(now - self.start)}"]

        if self.progress is not None:
            parts.append(f"{len(self.progress.settled)} of {format_count(len(self.progress.sizes), 'size')} settled")

        failed = f" ({self.failed} failed)" if self.failed else ""
        parts.append(f"{format_count(self.made, 'run')} made{failed}")

        if (left := self.time_left(now)) is not None:
            parts.append(f"time left {left}" if left == "unknown" else f"time left {left} by the forecast")

        if self.time_limit is not None:
            parts.append(f"{format_duration(max(self.start + self.time_limit - now, 0.0))} to the time limit")

        return ", ".join(parts)

    def job_lines(self, now: float) -> list[str]:
        """Say what each CPU is doing and for how long, for the log, the free ones last with why they wait, if known.

        Returns:
            list[str]: A line for each job, and one for the free CPUs, if any.
        """
        lines: list[str] = []

        for job in self.held():
            took = format_duration(now - job.began)
            expected = "" if job.expected is None else f" of about {format_duration(job.expected)}"
            lines.append(f"{format_cpus(job.cpus)}: {job.label}, {took}{expected}")

        if free := self.free():
            lines.append(f"{format_cpus(free)}: free{'' if self.waiting is None else f', {self.waiting}'}")

        return lines
