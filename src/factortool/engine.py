# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
"""Factorization engine for processing numbers."""

from __future__ import annotations

import threading
import time

from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

from loguru import logger

from factortool.constants import ECM_CURVES
from factortool.interrupt import Interrupted, InterruptState
from factortool.jobs import CpuPool, Duration, Several, Successors, job_cpus, run_failed
from factortool.model import STAGES
from factortool.number import ChunkedLevel, EcmChunk, Number
from factortool.tools import ToolDeadlineExceeded, abandon_tools, tool_deadline
from factortool.util import format_count, format_number

if TYPE_CHECKING:
    from factortool.config import Config


class EngineStatus(Enum):
    """Status codes for the factorization engine."""

    SUCCESS = 0
    INTERRUPTED = 1
    TIME_LIMIT_EXCEEDED = 2


@dataclass(frozen=True)
class TimeLimits:
    """How long a run may take, in seconds from its start. None means no limit."""

    # Once this has passed, no further factorizations are started.
    soft: float | None = None

    # Once this has passed, the factorizations still running are abandoned.
    hard: float | None = None

    @property
    def earliest(self) -> float | None:
        """The limit that ends the run, as nothing is started once either limit has passed."""
        return min((limit for limit in (self.soft, self.hard) if limit is not None), default=None)


@dataclass(frozen=True)
class Step:
    """A step of standard mode, run as one job on each number that needs it, but for the levels of ECM run as chunks."""

    # What the log calls the step when its first job starts.
    description: str

    # Whether a number needs the step, as the model decides for its composites.
    needed: Callable[[Number], bool]

    # Run the step on a number, giving any level of ECM it is to run as chunks before going on (Number.factor_stage).
    factor: Callable[[Number], ChunkedLevel | None]

    # The stage the step runs, and those before it a number's composites choose, or None for the final methods.
    stage: int | None = None


def _stage_description(stage: int) -> str:
    """Describe a stage for the log.

    Returns:
        str: The description.
    """
    info = STAGES[stage]

    if info.level is None:
        return {"tf": "trial factoring", "rho": "rho factoring", "pm1": "P-1 factoring"}[info.method]

    curves, b1 = ECM_CURVES[info.level]

    return f"ECM at t-level {info.level} with {format_count(curves, 'curve')} of B1 = {b1}"


def _factor_final(number: Number) -> None:
    """Finish a number's composites with their final methods (Number.factor_final), which runs no level of ECM."""
    number.factor_final()


def _stage_step(stage: int) -> Step:
    """The step running a stage, or an earlier one, on each composite of a number whose model chooses it.

    Returns:
        Step: The step.
    """
    return Step(
        _stage_description(stage),
        lambda number: number.needs(stage),
        lambda number: number.factor_stage(stage),
        stage,
    )


# The steps of standard mode after trial factoring, which each number goes through in turn, skipping those its
# composites don't need. Only the last, the final methods, shares the spare CPUs: the earlier steps are single-threaded,
# and ECM, which gains the most from that, always runs so, as its costs are those the steps are chosen by, but a level
# of ECM long enough is divided into chunks, run as jobs at once. A number that still has composites after its final
# methods, which they left, goes through them again.
STEPS: tuple[Step, ...] = (
    *(_stage_step(stage) for stage in range(1, len(STAGES))),
    Step("final factoring", lambda number: number.needs_final(), _factor_final),
)

FINAL_STEP = len(STEPS) - 1


class PendingStep(NamedTuple):
    """A number's next step in standard mode, as an index into STEPS, or a chunk of a level of ECM of that step."""

    number: Number
    step: int
    chunk: EcmChunk | None = None


class FactorEngine:
    """Engine for managing factorization tasks."""

    def __init__(self, config: Config, interrupts: InterruptState) -> None:
        """Initialize the factorization engine."""
        self._config: Config = config

        self._limits: TimeLimits = TimeLimits()
        self._start_time: float = time.monotonic()
        self._expired: set[Number] = set()
        self._expired_lock: threading.Lock = threading.Lock()

        # The steps whose first job has started in the current run, as indexes into STEPS.
        self._started_steps: set[int] = set()
        self._started_steps_lock: threading.Lock = threading.Lock()

        self._interrupts: InterruptState = interrupts
        self._pool: CpuPool = CpuPool(config.max_threads)

    def _skip_expired(self, number: Number) -> bool:
        """Check if a number's assignment is expired, logging the first time it is skipped.

        Returns:
            bool: True if the number's assignment is expired, False otherwise.
        """
        with self._expired_lock:
            if number in self._expired:
                return True

            if not number.assignment_expired:
                return False

            self._expired.add(number)
            logger.warning("Skipping {} as its assignment has expired", format_number(number.n))

        return True

    def _is_time_limit_exceeded(self) -> bool:
        """Check if the current run has exceeded its time limit.

        Returns:
            bool: True if the run has a time limit and has reached it, False otherwise.
        """
        time_limit = self._limits.earliest

        return time_limit is not None and time.monotonic() - self._start_time > time_limit

    def _is_hard_time_limit_exceeded(self) -> bool:
        """Check if the current run has exceeded its hard time limit.

        Returns:
            bool: True if the run has a hard time limit and has exceeded it, False otherwise.
        """
        return self._limits.hard is not None and time.monotonic() - self._start_time >= self._limits.hard

    def _tool_deadline(self, number: Number) -> float | None:
        """Compute the earliest deadline for a number, considering both the hard time limit and the number's expiration.

        Returns:
            float | None: The earliest deadline as a monotonic timestamp, or None if no deadlines are set.
        """
        deadlines: list[float] = []

        if self._limits.hard is not None:
            deadlines.append(self._start_time + self._limits.hard)

        if number.expires_at is not None:
            deadlines.append(time.monotonic() + number.expires_at - time.time())

        return min(deadlines, default=None)

    def _attempt[R](self, number: Number, factor: Callable[[Number], R]) -> R | None:
        """Apply a factoring method to a number, abandoning it if a tool is still running at its deadline.

        Returns:
            R | None: What the method returned, or None if it was abandoned.
        """
        try:
            with tool_deadline(self._tool_deadline(number)):
                return factor(number)
        except ToolDeadlineExceeded as e:
            if self._is_hard_time_limit_exceeded():
                logger.warning("Abandoned {}, as the hard time limit was reached", e)
                return None

            with self._expired_lock:
                self._expired.add(number)

            logger.warning("Abandoned {}, as the assignment for {} has expired", e, format_number(number.n))

        return None

    def _time_left(self, number: Number) -> float | None:
        """Give the seconds left before a job on a number would be abandoned (_tool_deadline), if it would be.

        Returns:
            float | None: The seconds, or None if there is no deadline.
        """
        deadline = self._tool_deadline(number)

        return None if deadline is None else deadline - time.monotonic()

    def _skip_final(self, number: Number, *, yafu: bool = False) -> bool:
        """Check if a job finishing a number should not be started, as _skip decides, or as it can't finish in time.

        A number whose final method is sure to outlast its assignment, even on every CPU (Number.cannot_finish), is
        skipped as if its assignment had expired, as the work would be thrown away, which is logged, and its assignment
        is dropped, so that no later run resumes it (Number.drop_assignment). It is checked only once the number reaches
        its final method, as the steps before may split its composite into ones that can be finished in time.

        Returns:
            bool: True if the job should not be started.
        """
        if self._skip(number):
            return True

        if number.expires_at is None or not number.cannot_finish(left := number.expires_at - time.time(), yafu=yafu):
            return False

        with self._expired_lock:
            self._expired.add(number)

        logger.warning(
            "Skipping {}, as finishing it would take longer than the {:.0f}s left before its assignment expires, even "
            "on {}",
            format_number(number.n),
            left,
            format_count(self._config.max_threads, "CPU"),
        )
        number.drop_assignment()

        return True

    def _is_expired(self, number: Number) -> bool:
        """Check if a number's assignment is expired, or its tool was abandoned at its expiry, without logging it.

        Returns:
            bool: True if the number's assignment is expired.
        """
        with self._expired_lock:
            return number in self._expired or number.assignment_expired

    def _count_left(self, numbers: Collection[Number]) -> int:
        """Count the numbers still being factored, leaving out those whose assignment has expired.

        Returns:
            int: The count of numbers left.
        """
        return sum(1 for number in numbers if number.active and not self._is_expired(number))

    def _skip(self, number: Number) -> bool:
        """Check if a job on a number should not be started, as factoring is stopping or its assignment has expired.

        Returns:
            bool: True if the job should not be started.
        """
        return self._interrupts.stop_factoring or self._is_time_limit_exceeded() or self._skip_expired(number)

    def _end_status(self, numbers: Collection[Number]) -> EngineStatus:
        """Decide the status a run ends with, logging why it ended early if it did.

        Returns:
            EngineStatus: The status to end the run with.
        """
        if self._interrupts.stop_factoring:
            if left := self._count_left(numbers):
                logger.info("Leaving {} unfinished due to interrupt", format_count(left, "number"))

            return EngineStatus.INTERRUPTED

        if self._is_time_limit_exceeded():
            logger.warning(
                "Time limit exceeded: runtime ({:.1f}s) exceeds ({:.1f}s)",
                time.monotonic() - self._start_time,
                self._limits.earliest,
            )

            if left := self._count_left(numbers):
                logger.info("Leaving {} unfinished due to the time limit", format_count(left, "number"))

            return EngineStatus.TIME_LIMIT_EXCEEDED

        return EngineStatus.SUCCESS

    #
    # Public Methods
    #

    def run(self, numbers: Collection[Number], limits: TimeLimits | None = None) -> EngineStatus:
        """Run factorization using the configured mode.

        Returns:
            EngineStatus: The ending status of the factorization run.

        A number that an external tool fails on is left unfactored, and the run continues with the rest.

        Raises:
            ToolError: If an external tool fails several times in a row.
        """
        self._limits = limits if limits is not None else TimeLimits()
        self._start_time = time.monotonic()

        # A number may come back with a new assignment after an earlier one expired.
        with self._expired_lock:
            self._expired.clear()

        try:
            with self._interrupts.abortable(abandon_tools):
                if self._config.factoring_mode == "yafu":
                    status = self._run_yafu(numbers)
                else:
                    status = self._run_standard(numbers)
        except Interrupted:
            logger.warning("Abandoned the factorizations in progress")
            status = EngineStatus.INTERRUPTED

        return status

    def _run_yafu(self, numbers: Collection[Number]) -> EngineStatus:
        """Factor numbers using direct YAFU calls, as many at once as the CPUs allow.

        Each number is a job, holding one CPU unless fewer numbers are left to start than CPUs are free, when it is
        given its share of them, or unless it needs more to finish within the job limit or before its deadline
        (Number.final_cpus), when it waits for them, while those estimated to end before it could start run on the
        CPUs it can't yet use (Number.final_duration). The numbers with the largest composites start first, leaving the
        shortest jobs to fill the CPUs at the end. A number sure to outlast its assignment is skipped (_skip_final).

        Returns:
            EngineStatus: The ending status of the factorization run.

        Raises:
            Interrupted: If a job's tool is killed because the work is being abandoned, and no other job failed.
        """
        logger.info("Using direct YAFU factoring mode for {}", format_count(len(numbers), "number"))

        def factor(number: Number) -> None:
            cpus = job_cpus()
            on = f" on {format_count(cpus, 'CPU')}" if cpus > 1 else ""
            logger.info("Factoring {} using YAFU{}", format_number(number.n), on)
            Number.factor_yafu_direct(number)

        self._pool.run(
            [number for number in numbers if number.active],
            partial(self._attempt, factor=factor),
            skip=partial(self._skip_final, yafu=True),
            priority=lambda number: (-max(number.composite_factors),),
            needs=lambda number: number.final_cpus(self._time_left(number), yafu=True),
            duration=lambda number: number.final_duration(self._time_left(number), yafu=True),
        )

        # Check once more for an interrupt that may have occurred during the final factorizations.
        return self._end_status(numbers)

    def _run_standard(self, numbers: Collection[Number]) -> EngineStatus:
        """Factor numbers using the built-in sequence of methods, pipelined across the batch.

        Trial factoring runs first on each number in turn. It is pure Python, taking milliseconds a number, so running
        it as concurrent jobs would gain nothing, as they would contend for the GIL, and would only inflate its timings.

        Each later step a number needs is a job, which once it ends queues the number's next step, so that every CPU is
        kept busy until the batch is ending. A level of ECM the model divides into chunks (Number.factor_stage) is
        instead run as a job for each chunk, and the number's next step is queued by the job of the chunk that ends
        last (_run_chunk), so that a number has at most one level running. The earliest step queued starts first and,
        among numbers at the same step, the one with the largest composite. A level's first chunk takes its step's
        place, and its job runs the chunks still to start in turn, while the others wait behind every step as fillers
        of the CPUs nothing else wants (_priority). A number's final method shares the spare CPUs with the numbers yet
        to reach theirs, as described in CpuPool.run, and its job holds at least the CPUs it needs to finish within the
        job limit and before its deadline (Number.final_cpus), waiting for them if need be. Meanwhile, the steps and
        chunks estimated to end before it could start run on the CPUs it can't yet use (_pending_duration). A number
        sure to outlast its assignment isn't finished (_skip_final).

        Returns:
            EngineStatus: The ending status of the factorization run.

        Raises:
            Interrupted: If a job's tool is killed because the work is being abandoned, and no other job failed.
        """
        logger.info("Using standard factoring mode for {}", format_count(len(numbers), "number"))

        with self._started_steps_lock:
            self._started_steps.clear()

        logger.info(
            "Starting trial factoring ({} of {} left)", self._count_left(numbers), format_count(len(numbers), "number")
        )

        for number in numbers:
            if self._interrupts.stop_factoring or self._is_time_limit_exceeded():
                return self._end_status(numbers)

            if number.active and not self._skip_expired(number) and number.needs(0):
                with self._pool.job(1):
                    _ = self._attempt(number, partial(Number.factor_stage, stage=0))

        self._pool.run(
            [pending for number in numbers if (pending := self._next_step(number, 0)) is not None],
            partial(self._run_step, numbers=numbers),
            skip=self._skip_pending,
            priority=self._priority,
            last=lambda pending: pending.step == FINAL_STEP,
            needs=self._pending_cpus,
            dropped=self._drop_pending,
            filler=self._is_filler,
            duration=self._pending_duration,
        )

        return self._end_status(numbers)

    @staticmethod
    def _is_filler(pending: PendingStep) -> bool:
        """Whether an item is a chunk of a level of ECM but its first, which fills CPUs nothing else wants.

        Returns:
            bool: True if it is.
        """
        return pending.chunk is not None and pending.chunk.part > 0

    def _priority(self, pending: PendingStep) -> tuple[int, int]:
        """Give an item's priority: its step, then the size of its number's largest composite, largest first.

        The chunks of a level of ECM but its first come after every step, the final one included, so that they run only
        on CPUs nothing else wants (_is_filler), while the first takes its step's place, and goes on with the others
        still to start (_run_chunk), so that the number goes through its level at least as it did on one CPU. Taking the
        largest number's next step first instead was simulated (tests/test_job_order.py): it cuts idle CPUs and
        completion times in batches of mid-size numbers, but is rejected for delaying the smaller numbers of batches of
        mixed sizes.

        Returns:
            tuple[int, int]: The priority.
        """
        step = len(STEPS) if self._is_filler(pending) else pending.step

        return (step, -max(pending.number.composite_factors))

    def _skip_pending(self, pending: PendingStep) -> bool:
        """Check if a number's step should not be started (_skip, or for its final step, _skip_final).

        A chunk of a level of ECM is also skipped once dropped, as another found a factor, or once its number is set
        aside.

        Returns:
            bool: True if the step should not be started.
        """
        if pending.chunk is not None:
            return (
                not pending.number.chunk_pending(pending.chunk)
                or not pending.number.active
                or self._skip(pending.number)
            )

        return self._skip_final(pending.number) if pending.step == FINAL_STEP else self._skip(pending.number)

    @staticmethod
    def _drop_pending(pending: PendingStep) -> None:
        """Count a chunk of a level of ECM that won't be started as ended, so that its level isn't left waiting for it.

        A chunk the first chunk's job claimed in the meantime (_run_chunk) is that job's to end. The level may end with
        one dropped, but the number then has nothing more to run in this run, as a chunk is dropped only once its number
        is skipped or set aside, or the run is ending, or once another chunk found a factor or was claimed, and then the
        level ends with a chunk that ran.
        """
        if pending.chunk is not None:
            pending.number.drop_ecm_chunk(pending.chunk)

    def _pending_cpus(self, pending: PendingStep) -> int:
        """Give the CPUs a number's step needs: one, or for its final step, what its final methods need.

        Returns:
            int: The CPUs.
        """
        return pending.number.final_cpus(self._time_left(pending.number)) if pending.step == FINAL_STEP else 1

    def _pending_duration(self, pending: PendingStep) -> Duration | None:
        """Estimate how long a number's step holds its CPUs, so that it may start past a job waiting.

        A chunk of a level of ECM is estimated as Number.chunk_duration does, a final step on the CPUs it needs as
        Number.final_duration does, and any other step as Number.stage_duration does for its stage.

        Returns:
            Duration | None: The duration, or None if it isn't estimated.
        """
        number, step, chunk = pending

        if chunk is not None:
            return number.chunk_duration(chunk)

        if (stage := STEPS[step].stage) is None:
            return number.final_duration(self._time_left(number))

        return number.stage_duration(stage)

    @staticmethod
    def _next_step(number: Number, first: int) -> PendingStep | None:
        """Find the first step from the given one that a number needs.

        Returns:
            PendingStep | None: The step, or None if the number needs none.
        """
        return next(
            (PendingStep(number, step) for step in range(first, len(STEPS)) if STEPS[step].needed(number)), None
        )

    def _run_step(self, pending: PendingStep, numbers: Collection[Number]) -> Successors[PendingStep]:
        """Run a step on a number, unless it no longer needs it, as its composites' decisions may have changed since.

        A step that comes to a level of ECM to run as chunks gives a job for each, which go on with it once they end
        (_run_chunk).

        Returns:
            Successors[PendingStep]: The number's next step, if it needs any, or the chunks of the level it is to run.
        """
        number, step, chunk = pending

        if chunk is not None:
            return self._run_chunk(number, step, chunk)

        if STEPS[step].needed(number):
            self._log_first_start(step, numbers)

            if step == FINAL_STEP and (cpus := job_cpus()) > 1:
                logger.info("Finishing {} on {}", format_number(number.n), format_count(cpus, "CPU"))

            if (level := self._attempt(number, STEPS[step].factor)) is not None:
                return Several(PendingStep(number, step, x) for x in level.chunks)

        # A final method may leave composites, which go through the steps again if any needs one.
        if step == FINAL_STEP:
            return self._next_step(number, 0) if number.needs(len(STAGES) - 1) else None

        return self._next_step(number, step + 1)

    def _run_chunk(self, number: Number, step: int, chunk: EcmChunk) -> PendingStep | None:
        """Run a chunk of a level of ECM, and once the level's last chunk has ended, go on with the number's step.

        Whether the chunk runs, is abandoned at a deadline, fails or raises, it is counted as ended, so that its level
        never waits for it. The job of a level's first chunk then claims and runs each chunk still to start in turn
        (Number.claim_ecm_chunk), checking _skip before each as the pool would, and stopping once another job has
        raised (run_failed), so that the level goes on at least on its CPU while the other chunks wait as fillers
        (_priority).

        Returns:
            PendingStep | None: The number's next step, which may be the same one for its stages after the level, if
                this job ended the level and the number needs any.
        """
        leads, claimed = chunk.part == 0, False

        while True:
            ended = False

            try:
                _ = self._attempt(number, partial(Number.run_ecm_chunk, chunk=chunk, claimed=claimed))
            finally:
                ended = number.end_ecm_chunk(chunk)

            if ended:
                return self._next_step(number, step)

            if (
                not leads
                or self._skip(number)
                or run_failed()
                or (following := number.claim_ecm_chunk(chunk.level)) is None
            ):
                return None

            chunk, claimed = following, True

    def _log_first_start(self, step: int, numbers: Collection[Number]) -> None:
        """Log the start of a step, with how many numbers are left, if no job has started it yet in this run."""
        with self._started_steps_lock:
            if step in self._started_steps:
                return

            self._started_steps.add(step)

        logger.info(
            "Starting {} ({} of {} left)",
            STEPS[step].description,
            self._count_left(numbers),
            format_count(len(numbers), "number"),
        )
