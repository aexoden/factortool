# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
"""Factorization engine for processing numbers."""

from __future__ import annotations

import concurrent.futures
import contextlib
import math
import threading
import time
import weakref

from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable

from loguru import logger

from factortool.constants import ECM_CURVES
from factortool.interrupt import Interrupted, InterruptState
from factortool.jobs import CpuHold, CpuPool, Duration, Several, Successors, job_cpus, run_failed
from factortool.model import STAGES
from factortool.number import FINISHING_NAMES, PRETEST_METHOD_NAMES, ChunkedLevel, EcmChunk, Number
from factortool.tools import ToolDeadlineExceeded, abandon_tools, tool_deadline
from factortool.util import format_count, format_number

if TYPE_CHECKING:
    from factortool.config import Config
    from factortool.live import JobFeed, LiveState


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

    return f"ECM to t-level {info.level} with B1 = {ECM_CURVES[info.level][1]}"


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
    Step("final factoring", lambda number: number.needs_final(), lambda number: number.factor_final()),
)

FINAL_STEP = len(STEPS) - 1


class PendingStep(NamedTuple):
    """A number's next step in standard mode, as an index into STEPS, or a chunk of a level of ECM of that step."""

    number: Number
    step: int
    chunk: EcmChunk | None = None


class Refill(NamedTuple):
    """What a continuous run's source is told as it is asked for more numbers (NumberSource.more)."""

    # The numbers still being factored, which the run won't take on again. Those the engine gave up on, as their
    # assignments expired, have ended, and may be taken on afresh under a new assignment (FactorEngine.admit).
    held: frozenset[Number]

    # The monotonic time the run stops fetching by, at its time limit, if it has one.
    until: float | None

    # Set once the run has failed, so that the refill is abandoned as soon as it can be, its numbers being dropped.
    abandoned: threading.Event

    # The numbers expected to end while a refill is underway (_Refills.reserve), which a refill should fetch at least,
    # as far as the source's own limits allow, so that the next isn't due as soon as it ends.
    least: int = 0

    # Gives the CPU the refill holds back to the run for a block (CpuHold.released), as while it waits on a service, so
    # that a job may run on it meanwhile. The refill takes one again, ahead of the items queued, once the block ends.
    released: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext

    # Gives the seconds the refill has so far been underway while no job of the run ran (CpuHold.idle), as its CPUs
    # idled, so that the source may leave them out of the run's throughput.
    idle: Callable[[], float] = float

    # Set by the source once the refill has waited on its service, for work, after a failure or for a rate limit to end,
    # as how long it took then says nothing of how long a refill takes (_Refills.reserve).
    waited: threading.Event | None = None


class NumberSource(Protocol):
    """Where a continuous run gets more numbers to factor as the ones in hand run out (FactorEngine.run)."""

    def more(self, refill: Refill) -> Collection[Number] | None:
        """Get more numbers to factor, which may take some time, or None once no more will come.

        Called from a thread of the engine's own, one call at a time. Numbers already held are left out of the refill
        (FactorEngine.admit), so the source should leave them out itself, and wait for others. An empty collection
        means none for now: the source is asked again once a job ends, or at once if none is running. An exception ends
        the run as a failed job does.
        """
        ...

    def early(self, held: int) -> bool:
        """Tell whether a refill made before the CPUs run short would get a full fetch, so that it is worth making then.

        Called in the run's own thread while no refill is underway, so it must be quick. Without one, a refill waits
        until fewer chains than CPUs are left. The fetch is full whatever the numbers expected to end while a refill is
        underway (Refill.least), of which it gets what it has room for, as a refill held back for them would come once
        the CPUs run short, too late.

        Args:
            held: The numbers the run still holds.
        """
        ...


# How many times the numbers expected to end while a refill is underway a continuous run keeps in reserve, starting the
# next refill once fewer chains than the CPUs and those are left (_Refills.reserve). Those numbers are the last
# refill's, or those the rate they end at and its duration give, which are estimates, while a refill may take longer,
# as when the model is refitted, so the margin is generous: a refill started early only holds a few more numbers, while
# one started late leaves CPUs idle.
REFILL_MARGIN = 2

# The seconds over which the rate the numbers of a continuous run end at loses half its weight (_Refills).
REFILL_RATE_HALF_LIFE = 300.0


class _Refills[T]:
    """The supply of a run with a source of numbers (jobs.Supply): fetches more before the CPUs would idle.

    More are fetched once fewer chains are left than the CPUs and the numbers expected to end while a refill is underway
    (reserve), so that the CPUs are still busy as its numbers come. Until a refill has been measured, that is once fewer
    chains than CPUs are left, when the last jobs would otherwise start sharing the spare CPUs, as the end of a batch
    does. The numbers are got in a thread of their own, and made the run's items there (FactorEngine.admit), while the
    pool holds a CPU for it, which the source may give back while it waits (Refill.released).
    """

    def __init__(
        self, engine: FactorEngine, source: NumberSource, items: Callable[[Collection[Number]], list[T]]
    ) -> None:
        """Supply a run of an engine with the items made from the numbers a source gives."""
        self._engine: FactorEngine = engine
        self._source: NumberSource = source
        self._items: Callable[[Collection[Number]], list[T]] = items
        self._exhausted: bool = False
        self._executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix="Refill"
        )

        # The numbers in hand as the last refill ended (or the run started), and when that refill started. Read and
        # written only while no request is underway, or in the request's own thread.
        self._in_hand: int = engine.holding()
        self._since: float = time.monotonic()

        # The numbers ended and the seconds passed from one refill's start to the next, each decayed with a half-life of
        # REFILL_RATE_HALF_LIFE, so that the rate follows the work without one short interval deciding it.
        self._ended: float = 0.0
        self._seconds: float = 0.0

        # The seconds the last refill measured took, once one is, and the numbers ended while it was underway, with the
        # margin (REFILL_MARGIN), kept at least half what they were for the one before, rounded down.
        self._duration: float | None = None
        self._tail: int = 0

    @property
    def live(self) -> bool:
        """Whether more numbers may still come: the source has more and the run is still fetching."""
        return not self._exhausted and self._engine.fetching

    @property
    def reserve(self) -> int:
        """The numbers expected to end while a refill is underway, with a margin (REFILL_MARGIN), or 0 until measured.

        They are those that ended while the last refill measured was underway, or, if more, those the rate they end at
        gives over its duration. Where the job order is largest, the last numbers of a fetch are its smallest, so that
        they end faster than the rest, and a refill is underway while they do, so that the rate, of them all, may give
        too few. A refill that fetched nothing, or waited on its service (Refill.waited), isn't measured, and one in
        which the numbers held ran short of the CPUs counts for twice as many, as more would have ended had there been
        more.

        Returns:
            int: The numbers.
        """
        if self._seconds <= 0 or self._duration is None:
            return self._tail

        return max(self._tail, math.ceil(REFILL_MARGIN * self._ended / self._seconds * self._duration))

    def request(self, chains: int, hold: CpuHold) -> concurrent.futures.Future[Iterable[T]] | None:
        """Start getting more numbers, if the chains left are fewer than the CPUs, or the CPUs and the reserve.

        In the latter case, before the CPUs run short, only if the source would then fetch in full (NumberSource.early).
        The source may give the refill's CPU back while it waits (Refill.released).

        Returns:
            Future[Iterable[T]] | None: The items made from them, or None if none are wanted now.
        """
        cpus, reserve = self._engine.cpus, self.reserve

        if not self.live or chains >= cpus + reserve:
            return None

        # A refill before the CPUs run short is made only if the source would fetch in full then.
        if chains >= cpus and not self._source.early(self._engine.holding()):
            return None

        return self._executor.submit(self._refill, hold)

    def _refill(self, hold: CpuHold) -> Iterable[T]:
        """Get more numbers from the source and make the run's items of them, measuring how long that took.

        Returns:
            Iterable[T]: The items.
        """
        started = time.monotonic()
        waited = threading.Event()
        refill = self._engine.refill(self.reserve, released=hold.released, idle=lambda: hold.idle, waited=waited)
        held = len(refill.held)

        elapsed = max(0.0, started - self._since)
        decay = math.pow(0.5, elapsed / REFILL_RATE_HALF_LIFE)
        self._ended = self._ended * decay + max(0, self._in_hand - held)
        self._seconds = self._seconds * decay + elapsed
        self._since = started

        if (numbers := self._source.more(refill)) is None:
            self._exhausted = True
            return []

        admitted = self._engine.admit(numbers)
        items = self._items(admitted)

        # One that fetched nothing, as the run holds enough, or waited on its service, says nothing of a refill's time.
        if numbers and not waited.is_set():
            # The time it waited to have a CPU again, while every CPU was busy, left none idle.
            self._duration = time.monotonic() - started - hold.regaining
            self._tail = self._tail_after(held, self._engine.still_held(refill.held))

        self._in_hand = held + len(admitted)

        return items

    def _tail_after(self, held: int, left: int) -> int:
        """Give the numbers to keep in reserve after a refill measured, from those that ended while it was underway.

        They are REFILL_MARGIN times those, or twice that if the numbers held ran short of the CPUs before it ended, as
        more would then have ended had there been more, but no fewer than half the last refill's, rounded down.

        Args:
            held: The numbers held as the refill started.
            left: Those of them still held as it ended.

        Returns:
            int: The numbers.
        """
        ended = max(0, held - left)
        margin = 2 * REFILL_MARGIN if left < self._engine.cpus else REFILL_MARGIN

        return max(margin * ended, self._tail // 2)

    def abandon(self) -> None:
        """Have the refill underway abandoned, as the run has failed (Refill.abandoned)."""
        self._engine.abandon_refills()

    def close(self) -> None:
        """Stop the thread getting the numbers, once any request underway has ended."""
        self._executor.shutdown()


# What the live state calls a request of a continuous run's source, which holds a CPU while underway but for while it
# waits on its service.
FETCHING_LABEL = "fetching more numbers"


def _largest_composite(number: Number) -> int | None:
    """Give a number's largest composite.

    Returns:
        int | None: The composite, or None if it has none left.
    """
    # Read once, as another thread may replace them.
    composites = number.composite_factors

    return max(composites) if composites else None


def describe_yafu(number: Number) -> tuple[str, int | None]:
    """Describe a job of yafu mode for the live state: YAFU's factor(), and its number's largest composite.

    Returns:
        tuple[str, int | None]: The label and the composite.
    """
    return "YAFU factor()", _largest_composite(number)


def describe_step(pending: PendingStep) -> tuple[str, int | None]:
    """Describe a job of standard mode for the live state: its method, and the composite it works on.

    A step names the method of its stage, a chunk its level of ECM and which chunk it is, and the final step the final
    methods its number's composites were sized for (Number.final_methods), the composite being the largest of its
    number's but for a chunk's own.

    Returns:
        tuple[str, int | None]: The label and the composite.
    """
    number, step, chunk = pending

    if chunk is not None:
        level = chunk.level
        return f"ECM t{level.level} ({chunk.part + 1}/{len(level.curves)})", level.n

    if (stage := STEPS[step].stage) is None:
        methods = ", ".join(FINISHING_NAMES.get(x, x) for x in number.final_methods) or "final factoring"
        return methods, _largest_composite(number)

    info = STAGES[stage]
    label = f"ECM t{info.level}" if info.method == "ecm" else PRETEST_METHOD_NAMES[info.method]

    return label, _largest_composite(number)


class _JobWatcher[T]:
    """Feeds the jobs of a run of the engine's pool to a session's dashboard, each described by its item (Watcher)."""

    def __init__(self, feed: JobFeed, describe: Callable[[T], tuple[str, int | None]]) -> None:
        """Feed the jobs to the dashboard, describing each by its item."""
        self._feed: JobFeed = feed
        self._describe: Callable[[T], tuple[str, int | None]] = describe

    def started(self, item: T | None, cpus: int, expected: float | None) -> int:
        """Note that a job, or a request of the run's source, started.

        Returns:
            int: The key to tell of its end by.
        """
        label, composite = (FETCHING_LABEL, None) if item is None else self._describe(item)

        return self._feed.started(label, composite, cpus, expected)

    def ended(self, key: int) -> None:
        """Note that a job ended."""
        self._feed.ended(key)


class FactorEngine:
    """Engine for managing factorization tasks."""

    def __init__(
        self, config: Config, interrupts: InterruptState, live: LiveState | None = None, jobs: JobFeed | None = None
    ) -> None:
        """Initialize the factorization engine, with a session's live state and its dashboard's feed of jobs, if any.

        Its start is noted in the live state, and the jobs it runs fed to the dashboard.
        """
        self._config: Config = config
        self._live: LiveState | None = live
        self._jobs: JobFeed | None = jobs

        self._limits: TimeLimits = TimeLimits()
        self._start_time: float = time.monotonic()

        # The numbers given up on as their assignments expired, by object rather than value (admit), keyed by their ids,
        # each forgotten once nothing refers to it, as when no work on it is left queued.
        self._expired: weakref.WeakValueDictionary[int, Number] = weakref.WeakValueDictionary()
        self._expired_lock: threading.Lock = threading.Lock()

        # Set once a continuous run has failed, abandoning its refills (Refill.abandoned).
        self._abandoned: threading.Event = threading.Event()

        # The steps whose first job has started in the current run, as indexes into STEPS.
        self._started_steps: set[int] = set()
        self._started_steps_lock: threading.Lock = threading.Lock()

        self._interrupts: InterruptState = interrupts
        self._pool: CpuPool = CpuPool(config.max_threads)

        # The numbers in hand, replaced rather than changed, so that a thread may read them as more come in. Each was
        # added with the generation of its refill (admit), the numbers given to run being the first.
        self._numbers: tuple[Number, ...] = ()
        self._generations: dict[Number, int] = {}
        self._generation: int = 0
        self._numbers_lock: threading.Lock = threading.Lock()

    @property
    def cpus(self) -> int:
        """The CPUs the engine's jobs share."""
        return self._pool.cpus

    @property
    def fetching(self) -> bool:
        """Whether a run with a source of numbers may still get more: no interrupt or time limit has stopped it."""
        return not self._interrupts.stop_fetching and not self._is_time_limit_exceeded()

    def refill(
        self,
        least: int = 0,
        released: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext,
        idle: Callable[[], float] = float,
        waited: threading.Event | None = None,
    ) -> Refill:
        """Describe the run to its source as it is asked for more numbers, the least of which it should fetch.

        Args:
            least: The least numbers to fetch (Refill.least).
            released: Gives the refill's CPU back for a block (Refill.released).
            idle: Gives the seconds the refill has been underway with no job running (Refill.idle).
            waited: Set once the refill has waited on its service (Refill.waited).

        Returns:
            Refill: The numbers held, when the run stops fetching, the least to fetch, how to give the CPU back, how
                long the CPUs have idled, and what to set once the refill has waited on its service.
        """
        with self._numbers_lock:
            held = frozenset(self._held())

        limit = self._limits.earliest

        return Refill(
            held, None if limit is None else self._start_time + limit, self._abandoned, least, released, idle, waited
        )

    def still_held(self, numbers: Collection[Number]) -> int:
        """Count the numbers given that are still being factored (_held).

        They are counted by object, as one given up on as its assignment expired may have come back as another, equal to
        it, which is held in its place (admit).

        Returns:
            int: The numbers.
        """
        given = {id(number) for number in numbers}

        with self._numbers_lock:
            return sum(1 for number in self._held() if id(number) in given)

    def holding(self) -> int:
        """Count the numbers in hand still being factored (_held).

        Returns:
            int: The numbers.
        """
        with self._numbers_lock:
            return sum(1 for _ in self._held())

    def _held(self) -> Iterable[Number]:
        """Give the numbers in hand still being factored: active, and not given up on as their assignments expired.

        Returns:
            Iterable[Number]: The numbers.
        """
        return (number for number in self._numbers if number.active and not self._is_expired(number))

    def abandon_refills(self) -> None:
        """Have a refill underway abandoned, and its numbers not trial factored, as the run has failed."""
        self._abandoned.set()

    def admit(self, numbers: Collection[Number]) -> list[Number]:
        """Take on more numbers as a refill of the run, but for those already held, forgetting those that have ended.

        A number given up on as its assignment expired has ended, and may come back under a new assignment as another
        object, which is taken on: a number's expiry is kept by object, so that the work on the old one still queued is
        skipped as it comes up, while the new one is worked.

        Returns:
            list[Number]: The numbers taken on, in order, as the first refill's are given.
        """
        with self._numbers_lock:
            kept = list(self._held())
            added = sorted(set(numbers) - set(kept))
            kept_ids = {id(number) for number in kept}
            ended = [number for number in self._numbers if id(number) not in kept_ids]
            self._generation += 1
            self._numbers = (*kept, *added)

            for number in ended:
                _ = self._generations.pop(number, None)

            self._generations.update((number, self._generation) for number in added)

        return added

    def _generation_of(self, number: Number) -> int:
        """Give the refill a number came with, zero for those given to run.

        Returns:
            int: The generation.
        """
        return self._generations.get(number, 0)

    def _skip_expired(self, number: Number) -> bool:
        """Check if a number's assignment is expired, logging the first time it is skipped.

        Returns:
            bool: True if the number's assignment is expired, False otherwise.
        """
        with self._expired_lock:
            if self._expired.get(id(number)) is number:
                return True

            if not number.assignment_expired:
                return False

            self._expired[id(number)] = number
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

            self._mark_expired(number)
            logger.warning("Abandoned {}, as the assignment for {} has expired", e, format_number(number.n))

        return None

    def _time_left(self, number: Number) -> float | None:
        """Give the seconds left before a job on a number would be abandoned (_tool_deadline), if it would be.

        Returns:
            float | None: The seconds, or None if there is no deadline.
        """
        deadline = self._tool_deadline(number)

        return None if deadline is None else deadline - time.monotonic()

    def _skip_final(self, number: Number) -> bool:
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

        if number.expires_at is None or not number.cannot_finish(left := number.expires_at - time.time()):
            return False

        self._mark_expired(number)
        logger.warning(
            "Skipping {}, as it can't finish in the {:.0f}s left on its assignment, even on {}",
            format_number(number.n),
            left,
            format_count(self._config.max_threads, "CPU"),
        )
        number.drop_assignment()

        return True

    def _mark_expired(self, number: Number) -> None:
        """Count a number as expired for the rest of the run, as its work would be thrown away."""
        with self._expired_lock:
            self._expired[id(number)] = number

    def _is_expired(self, number: Number) -> bool:
        """Check if a number's assignment is expired, or its tool was abandoned at its expiry, without logging it.

        Returns:
            bool: True if the number's assignment is expired.
        """
        with self._expired_lock:
            return self._expired.get(id(number)) is number or number.assignment_expired

    def _count_left(self) -> int:
        """Count the numbers in hand still being factored, leaving out those whose assignment has expired.

        Returns:
            int: The count of numbers left.
        """
        return sum(1 for number in self._numbers if number.active and not self._is_expired(number))

    def _skip(self, number: Number) -> bool:
        """Check if a job on a number should not be started, as factoring is stopping or its assignment has expired.

        Returns:
            bool: True if the job should not be started.
        """
        return self._interrupts.stop_factoring or self._is_time_limit_exceeded() or self._skip_expired(number)

    def _end_status(self) -> EngineStatus:
        """Decide the status a run ends with, logging why it ended early if it did.

        Returns:
            EngineStatus: The status to end the run with.
        """
        if self._interrupts.stop_factoring:
            if left := self._count_left():
                logger.info("Leaving {} unfinished due to interrupt", format_count(left, "number"))

            return EngineStatus.INTERRUPTED

        if self._is_time_limit_exceeded():
            logger.warning(
                "Stopping at the {:.0f}s time limit, after {:.0f}s",
                self._limits.earliest,
                time.monotonic() - self._start_time,
            )

            if left := self._count_left():
                logger.info("Leaving {} unfinished due to the time limit", format_count(left, "number"))

            return EngineStatus.TIME_LIMIT_EXCEEDED

        return EngineStatus.SUCCESS

    #
    # Public Methods
    #

    def run(
        self, numbers: Collection[Number], limits: TimeLimits | None = None, source: NumberSource | None = None
    ) -> EngineStatus:
        """Run factorization using the configured mode.

        With a source, the run is continuous: once fewer numbers are left short of their final step than there are
        CPUs and numbers expected to end while it gets more, it gets more from the source (_Refills) while the rest go
        on, until the source has no more or an interrupt or the time limit stops it fetching, and the numbers in hand
        are then finished as a batch's are. The numbers of each refill come after those of the earlier ones, whatever
        their steps, so that the work in hand isn't held up by the work that comes after it.

        Returns:
            EngineStatus: The ending status of the factorization run.

        A number that an external tool fails on is left unfactored, and the run continues with the rest.

        Raises:
            ToolError: If an external tool fails several times in a row.
        """
        self._limits = limits if limits is not None else TimeLimits()
        self._start_time = time.monotonic()

        if self._live is not None:
            self._live.factoring_started()

        with self._numbers_lock:
            self._numbers = tuple(numbers)
            self._generations = {}
            self._generation = 0

        # A number may come back with a new assignment after an earlier one expired.
        with self._expired_lock:
            self._expired.clear()

        self._abandoned.clear()

        try:
            with self._interrupts.abortable(abandon_tools):
                run = self._run_yafu if self._config.factoring_mode == "yafu" else self._run_standard
                status = run(source)
        except Interrupted:
            logger.warning("Abandoned the factorizations in progress")
            status = EngineStatus.INTERRUPTED

        return status

    def _run_yafu(self, source: NumberSource | None) -> EngineStatus:
        """Factor numbers using direct YAFU calls, as many at once as the CPUs allow.

        Each number is a job, holding one CPU unless fewer numbers are left to start than CPUs are free, when it is
        given its share of them, or unless it needs more to finish within the job limit or before its deadline
        (Number.final_cpus), when it waits for them, while those estimated to end before it could start run on the CPUs
        it can't yet use (Number.final_duration). The numbers start in the order job_order gives (_number_priority),
        those of a later refill after those already in hand. A number sure to outlast its assignment is skipped
        (_skip_final).

        Numbers aren't trial factored first, as they are in standard mode (_trial_factor): factor() trial divides a
        number and runs rho itself before SIQS or NFS, as its own choices have it, though nothing guarantees that these
        find every small prime.

        Returns:
            EngineStatus: The ending status of the factorization run.

        Raises:
            Interrupted: If a job's tool is killed because the work is being abandoned, and no other job failed.
        """
        numbers = self._numbers
        logger.info("Using direct YAFU factoring mode for {}", format_count(len(numbers), "number"))

        def factor(number: Number) -> None:
            cpus = job_cpus()
            on = f" on {format_count(cpus, 'CPU')}" if cpus > 1 else ""
            logger.info("Factoring {} using YAFU{}", format_number(number.n), on)
            Number.factor_yafu_direct(number)

        def items(added: Collection[Number]) -> list[Number]:
            return [number for number in added if number.active]

        refills = None if source is None else _Refills(self, source, items)

        try:
            self._pool.run(
                items(numbers),
                partial(self._attempt, factor=factor),
                skip=self._skip_final,
                priority=self._number_priority,
                needs=lambda number: number.final_cpus(self._time_left(number)),
                duration=lambda number: number.final_duration(self._time_left(number)),
                supply=refills,
                watcher=None if self._jobs is None else _JobWatcher(self._jobs, describe_yafu),
            )
        finally:
            if refills is not None:
                refills.close()

        # Check once more for an interrupt that may have occurred during the final factorizations.
        return self._end_status()

    def _run_standard(self, source: NumberSource | None) -> EngineStatus:
        """Factor numbers using the built-in sequence of methods, pipelined across the batch.

        Trial factoring runs first on each number in turn. It is pure Python, taking milliseconds a number, so running
        it as concurrent jobs would gain nothing, as they would contend for the GIL, and would only inflate its timings.

        Each later step a number needs is a job, which once it ends queues the number's next step, so that every CPU is
        kept busy until the batch is ending. A level of ECM the model divides into chunks (Number.factor_stage) is
        instead run as a job for each chunk, and the number's next step is queued by the job of the chunk that ends last
        (_run_chunk), so that a number has at most one level running. The steps start in the order job_order gives
        (_priority). A level's first chunk takes its step's place, and its job runs the chunks still to start in turn,
        while the others wait as fillers of the CPUs nothing else wants, or in depth order run with their number. A
        number's final method shares the spare CPUs with the numbers yet to reach theirs, as described in CpuPool.run,
        and its job holds at least the CPUs it needs to finish within the job limit and before its deadline
        (Number.final_cpus), waiting for them if need be. Meanwhile, the steps and chunks estimated to end before it
        could start run on the CPUs it can't yet use (_pending_duration). A number sure to outlast its assignment isn't
        finished (_skip_final). The numbers a refill brings are trial factored in the thread that got them, and their
        steps follow those of the numbers already in hand.

        Returns:
            EngineStatus: The ending status of the factorization run.

        Raises:
            Interrupted: If a job's tool is killed because the work is being abandoned, and no other job failed.
        """
        numbers = self._numbers
        logger.info("Using standard factoring mode for {}", format_count(len(numbers), "number"))

        with self._started_steps_lock:
            self._started_steps.clear()

        logger.info(
            "Starting trial factoring ({} of {} left)", self._count_left(), format_count(len(numbers), "number")
        )

        if not self._trial_factor(numbers):
            return self._end_status()

        def items(added: Collection[Number]) -> list[PendingStep]:
            _ = self._trial_factor(added)
            return [pending for number in added if (pending := self._next_step(number, 0)) is not None]

        refills = None if source is None else _Refills(self, source, items)

        try:
            self._pool.run(
                [pending for number in numbers if (pending := self._next_step(number, 0)) is not None],
                self._run_step,
                skip=self._skip_pending,
                priority=self._priority,
                last=lambda pending: pending.step == FINAL_STEP,
                needs=self._pending_cpus,
                dropped=self._drop_pending,
                filler=self._is_filler,
                duration=self._pending_duration,
                supply=refills,
                watcher=None if self._jobs is None else _JobWatcher(self._jobs, describe_step),
            )
        finally:
            if refills is not None:
                refills.close()

        return self._end_status()

    def _trial_factor(self, numbers: Collection[Number]) -> bool:
        """Trial factor each number in turn that needs it, unless factoring stops first.

        Each composite not yet trial factored needs it, whatever the model's costs say (model.tf_due), so that no tool
        runs on one before it is.

        Returns:
            bool: False if factoring stopped before every number was trial factored.
        """
        for number in numbers:
            if self._interrupts.stop_factoring or self._is_time_limit_exceeded() or self._abandoned.is_set():
                return False

            if number.active and not self._skip_expired(number) and number.needs(0):
                with self._pool.job(1):
                    _ = self._attempt(number, partial(Number.factor_stage, stage=0))

        return True

    @staticmethod
    def _is_filler(pending: PendingStep) -> bool:
        """Whether an item is a chunk of a level of ECM but its first, a branch rather than a chain (CpuPool.run).

        Returns:
            bool: True if it is.
        """
        return pending.chunk is not None and pending.chunk.part > 0

    def _priority(self, pending: PendingStep) -> tuple[int, ...]:
        """Give an item's priority: by step, then by its number (_number_priority), or in depth order by number alone.

        The orders are compared by simulation in tests/test_job_order.py.

        The chunks of a level of ECM but its first come after every step, whatever their refill, so that they run only
        on CPUs nothing else wants (_is_filler), while the first takes its step's place and goes on with the others
        (_run_chunk). In depth order they come with their number instead.

        Returns:
            tuple[int, ...]: The priority.
        """
        if self._config.job_order == "depth":
            return self._number_priority(pending.number)

        generation, key = self._number_priority(pending.number)

        filler = self._is_filler(pending)

        return (int(filler), generation, len(STEPS) if filler else pending.step, key)

    def _number_priority(self, number: Number) -> tuple[int, int]:
        """Give a number's priority, which in yafu mode is its job's: its refill, then its place within it by job_order.

        A number's refill comes first, so that a refill's numbers don't hold up those already in hand. Within a refill,
        largest and smallest go by the number's largest composite, and depth by the number given, smallest first, so
        that a number whose last step left composites keeps its place.

        Returns:
            tuple[int, int]: The priority.
        """
        generation = self._generation_of(number)
        order = self._config.job_order

        if order == "depth":
            return (generation, number.n)

        largest = max(number.composite_factors)

        return (generation, -largest if order == "largest" else largest)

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

    def _run_step(self, pending: PendingStep) -> Successors[PendingStep]:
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
            self._log_first_start(step)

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
        raised (run_failed), so that the level goes on at least on its CPU while the other chunks wait their turn
        (_priority).

        Returns:
            PendingStep | None: The number's next step, which may be the same one for its stages after the level, if
                this job ended the level and the number needs any.
        """
        leads, claimed = chunk.part == 0, False

        while True:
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

    def _log_first_start(self, step: int) -> None:
        """Log the start of a step, with how many numbers are left, if no job has started it yet in this run."""
        with self._started_steps_lock:
            if step in self._started_steps:
                return

            self._started_steps.add(step)

        logger.info(
            "Starting {} ({} of {} left)",
            STEPS[step].description,
            self._count_left(),
            format_count(len(self._numbers), "number"),
        )
