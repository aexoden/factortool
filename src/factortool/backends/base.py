# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Protocol describing a source of composite numbers and a destination for factorizations.

Also provides BaseBackend, which implements the fetch and submission behavior shared by the concrete backends.
"""

from __future__ import annotations

import contextlib
import enum
import queue
import threading
import time

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Protocol

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

import requests

from loguru import logger

from factortool.assignments import Assignment, AssignmentStore
from factortool.constants import MIN_FACTORABLE
from factortool.http import MAX_DELAY, RETRY_DELAY, HttpClient, PermanentHttpError, build_user_agent
from factortool.interrupt import ABORT, POLL_INTERVAL, Interrupted, InterruptState
from factortool.number import Number
from factortool.pretesting import record_reported_pretests
from factortool.progress import CompositeProgress
from factortool.submissions import Submission, SubmissionStore
from factortool.util import format_count, format_duration, format_number, is_prime, pluralize

if TYPE_CHECKING:
    from factortool.config import Config
    from factortool.database import StateDatabase
    from factortool.model import FactoringModel
    from factortool.runs import RunLog

# The longest a partial batch of submissions is held before submission.
SUBMIT_MAX_HOLD = 30.0

# How many times to attempt a submission before setting it aside, for the next run or a continuous run's next refill.
SUBMIT_ATTEMPTS = 5

# How long a backend that is shutting down keeps retrying submissions before giving up.
FLUSH_TIMEOUT = 30.0

# How long to wait when a service returns no composites within the requested range. Matches the delay used by the
# reference mersenne.ca aliquot.php client. A service that assigns work is asked again sooner, once one of the run's
# assignments ends, while it holds any, as the service may limit how many one holds (BaseBackend._wait_for_work).
NO_WORK_DELAY = 65.0


@dataclass(frozen=True)
class FetchCriteria:
    """Criteria for fetching composite numbers.

    Backends must reject unsupported constraints rather than silently ignoring them.
    """

    count: int
    min_digits: int
    max_digits: int | None = None
    skip_count: int = 0

    # Whether the smallest composites must be fetched first, rather than whichever the service picks.
    sequential: bool = False

    # The composites to leave out, as a continuous run leaves out those it holds.
    exclude: frozenset[int] = frozenset()

    # The monotonic time to give up waiting for composites by, if any, as a continuous run stops fetching at its time
    # limit, and an event that, once set, has the fetch given up, as when the run has failed.
    until: float | None = None
    stop: threading.Event | None = None

    # An event set once the fetch has waited on the service, for work, after a failure or for a rate limit to end, as a
    # continuous run's refill then took longer than a refill takes.
    waited: threading.Event | None = None

    def __post_init__(self) -> None:
        """Validate fetch constraints.

        Raises:
            ValueError: If counts or digit bounds are invalid.
        """
        if self.count < 0:
            message = "count must be nonnegative"
            raise ValueError(message)
        if self.skip_count < 0:
            message = "skip_count must be nonnegative"
            raise ValueError(message)
        if self.skip_count > 0 and not self.sequential:
            message = "skip_count requires sequential"
            raise ValueError(message)
        if self.min_digits < 1:
            message = "min_digits must be at least 1"
            raise ValueError(message)
        if self.max_digits is not None and self.max_digits < self.min_digits:
            message = "max_digits must be at least min_digits"
            raise ValueError(message)


@dataclass(frozen=True)
class FetchedComposite:
    """A composite a service returned, with the t-level of ECM it reported had been run on it, if any."""

    n: int
    reported_t_level: float | None = None


class SubmitOutcome(enum.Enum):
    """Outcome of a submission to a remote service."""

    # The service accepted the submission.
    ACCEPTED = enum.auto()

    # The service will never accept the submission.
    REJECTED = enum.auto()

    # The service temporarily rejected the submission.
    FAILED = enum.auto()

    # The service refused the request as a whole, not just this submission in particular.
    DEFERRED = enum.auto()


@dataclass
class QueuedSubmission:
    """A submission waiting for the submission worker."""

    submission: Submission
    attempts: int = 0

    # When the submission should be sent even if its batch isn't full, as a time.monotonic() value.
    hold_until: float = 0.0


class Backend(Protocol):
    """A remote service that hands out composite numbers and accepts their factorizations."""

    @property
    def assigns_work(self) -> bool:
        """Whether the service reserves fetched composites for this client."""
        ...

    @property
    def assignment_lifetime(self) -> float:
        """The lifetime of the assignment in seconds."""
        ...

    @property
    def accepts_partial_results(self) -> bool:
        """Whether the service accepts factorizations that include composite factors."""
        ...

    @property
    def submissions_refused(self) -> bool:
        """Whether the service refused a submission request outright during the run."""
        ...

    def resume(self) -> set[Number]:
        """Resume the numbers whose assignments a previous run left unfinished, with the factors and progress saved."""
        ...

    def fetch(self, criteria: FetchCriteria) -> set[Number]:
        """Fetch up to criteria.count matching composites, possibly returning an empty set.

        A service that limits how many composites a single request returns is asked for no more than that limit.

        Raises:
            PermanentHttpError: If a permanent client error is encountered and should not be retried, or if the service
                refused a submission request earlier in the run.
            ValueError: If criteria are invalid or contain unsupported constraints.
        """
        ...

    def submit(self, numbers: Collection[Number]) -> None:
        """Queue factored numbers for submission, releasing their assignments."""
        ...

    @property
    def sending(self) -> bool:
        """Whether results are still being sent, rather than left for the next run after a failure that stopped it."""
        ...

    def retry_set_aside(self) -> None:
        """Queue again the submissions set aside after failing repeatedly, as a continuous run does now and then."""
        ...

    def use_model(self, model: FactoringModel) -> None:
        """Have the numbers fetched or resumed from now on decide their steps with another model."""
        ...

    def checkpoint(self, number: Number) -> None:
        """Record the progress made on an assigned number, so a later run can resume it."""
        ...

    def drop(self, number: Number) -> None:
        """Give up a number's assignment, so that no later run resumes it."""
        ...

    def get_successful_submission_count(self) -> int:
        """Get the number of accepted factorizations."""
        ...

    def close(self) -> None:
        """Flush pending submissions and release resources, retaining unsent and unfinished work for the next run."""
        ...


def snapshot_assignment(number: Number) -> Assignment | None:
    """Capture a number's assignment with the factors found and the work done so far.

    Returns:
        Assignment | None: The assignment, or None if the number is not assigned.
    """
    if number.expires_at is None:
        return None

    return Assignment(
        n=number.n, expires_at=number.expires_at, factors=tuple(sorted(number.known_factors)), progress=number.progress
    )


class BaseBackend(ABC):
    """Shared implementation of the Backend protocol for remote services.

    Subclasses only describe how to talk to their service. This class implements the common logic for managing fetch and
    submission behavior. A subclass must call _start_submitting once it is ready to submit.
    """

    # Name of the service, used for logging.
    name: ClassVar[str]

    # Whether the service reserves fetched composites for this client.
    assigns_work: bool

    # How long, in seconds, the service holds a fetched composite for this client. Only meaningful if assigns_work.
    assignment_lifetime: float

    # Whether the service accepts factorizations that include composite factors.
    accepts_partial_results: bool

    # The largest number of composites to submit in a single batch.
    submit_batch_size: ClassVar[int] = 1

    # How long, in seconds, a submission that keeps failing stays available for sending, unless its assignment expires
    # sooner. A factorization never goes stale by itself, so this only bounds the attempts.
    submission_lifetime: ClassVar[float] = 30 * 86400.0

    # HTTP status codes, beyond 502, 503 and 504, that the service returns for failures that retrying can fix.
    transient_status_codes: ClassVar[frozenset[int]] = frozenset()

    def __init__(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (State and service details)
        self,
        config: Config,
        model: FactoringModel,
        database: StateDatabase,
        request_interval: float,
        identity: str,
        interrupts: InterruptState | None = None,
        runs: RunLog | None = None,
    ) -> None:
        """Initialize the backend and queue the submissions a previous run didn't send.

        Args:
            config (Config): Application configuration.
            model (FactoringModel): The model choosing each step of standard mode.
            database (StateDatabase): The state database, which holds the unsent results, rate limits and assignments.
            request_interval (float): The minimum time between the starts of consecutive requests, in seconds.
            identity (str): Account name used with the service, included in the User-Agent. May be empty.
            interrupts (InterruptState | None): Interrupt state for interrupt signals, or None for a private one.
            runs (RunLog | None): Where the numbers it hands out record their runs, or None not to record them.

        Raises:
            DatabaseError: If the state left by previous runs cannot be read.
        """
        self._config: Config = config
        self._model: FactoringModel = model
        self._database: StateDatabase = database
        self._interrupts: InterruptState = interrupts if interrupts is not None else InterruptState()
        self._runs: RunLog | None = runs
        self._submissions: SubmissionStore = SubmissionStore(database, config.backend)
        # None wakes the worker as the backend closes.
        self._submit_queue: queue.Queue[QueuedSubmission | None] = queue.Queue()

        self._assignments: AssignmentStore | None = (
            AssignmentStore(database, config.backend) if self.assigns_work else None
        )
        self._assigned: dict[int, Number] = {}
        self._assigned_lock: threading.Lock = threading.Lock()

        # Composites whose results are queued but could not be stored.
        self._unrecorded: set[int] = set()

        carried_over = self._submissions.load()
        self._resubmitting: set[int] = {x.n for x in carried_over}

        self._carried_assignments: list[Assignment] = []

        if self._assignments is not None:
            self._carried_assignments = [x for x in self._assignments.load() if x.n not in self._resubmitting]
            self._assignments.release(self._resubmitting)

        for submission in carried_over:
            self._submit_queue.put_nowait(QueuedSubmission(submission))

        if carried_over:
            logger.info("Resubmitting {} from a previous run", format_count(len(carried_over), "result"))

        self._http_client: HttpClient = HttpClient(
            self.name,
            request_interval,
            build_user_agent(identity, config.user_agent),
            self._submissions.rate_limited_until,
            self._submissions.note_rate_limit,
            transient_status_codes=self.transient_status_codes,
            on_delay=self._delayed,
        )

        # Set once the backend is closing, after which the worker stops when the queue is empty.
        self._closing: threading.Event = threading.Event()
        self._closing_since: float = 0.0

        # Set to make the worker stop prematurely, even if the queue is not empty.
        self._give_up: threading.Event = threading.Event()

        # Set once the service refuses a submission request outright, after which nothing further is sent this run.
        self._refused: threading.Event = threading.Event()

        self._last_progress: float = time.monotonic()
        self._last_queued: float = time.monotonic()
        self._successful_submissions: int = 0
        self._submission_lock: threading.Lock = threading.Lock()

        # The submissions set aside after SUBMIT_ATTEMPTS failures, still stored, until retry_set_aside.
        self._set_aside: list[QueuedSubmission] = []

        # The criteria of the fetch underway, which may say when to give it up (_fetch_ended), and the thread it is in.
        self._fetching: FetchCriteria | None = None
        self._fetch_thread: int | None = None

        # Set once a result is resolved, accepted or rejected, or discarded as expired, which ends its assignment, and
        # cleared as a fetch asks for work, so that a fetch waiting for work while assignments are held asks again once
        # one of them has ended (_wait_for_work).
        self._freed: threading.Event = threading.Event()

        self._submit_thread: threading.Thread = threading.Thread(
            target=self._submit_worker, name=f"{type(self).__name__}-Submission-Worker", daemon=True
        )
        self._submitting: bool = False

    @property
    def submissions_refused(self) -> bool:
        """Whether the service refused a submission request outright during the run."""
        return self._refused.is_set()

    @property
    def sending(self) -> bool:
        """Whether the submission worker is still sending results, rather than having stopped or given up."""
        return self._submitting and self._submit_thread.is_alive() and not self._give_up.is_set()

    def _start_submitting(self) -> None:
        """Start the submission worker."""
        self._submitting = True
        self._submit_thread.start()

    def _discard_non_composites(self, numbers: Sequence[int]) -> list[int]:
        """Discard anything the service returned that is not a composite, as there is nothing to factor.

        Returns:
            list[int]: The numbers that are composite.
        """
        composites = [n for n in numbers if n >= MIN_FACTORABLE and not is_prime(n)]

        if len(composites) < len(numbers):
            discarded = len(numbers) - len(composites)
            logger.warning(
                "Discarding {} from {} that {} not composite",
                format_count(discarded, "number"),
                self.name,
                pluralize(discarded, "is", "are"),
            )

        return composites

    def fetch(self, criteria: FetchCriteria) -> set[Number]:
        """Fetch up to criteria.count matching composites, possibly returning an empty set.

        A request for more composites than the service returns at once (_fetch_limit) is reduced to that limit.
        Composites above criteria.max_digits are discarded even if the service would otherwise return them. Retries
        continue until composites are found, unless an interrupt arrives or criteria.until passes, in which case an
        empty set is returned.

        Returns:
            set[Number]: A set of composite numbers matching the criteria.

        Raises:
            PermanentHttpError: If a permanent client error is encountered and should not be retried, or if the service
                refused a submission request earlier in the run.
            ValueError: If the service does not support the requested criteria.
        """
        self._validate_criteria(criteria)

        if criteria.count == 0:
            return set()

        self._raise_if_refused()

        # A service that doesn't assign work hands back the composites left out (_left_out) as readily as any, the
        # smallest above all, so as many more are asked for, and the smallest of the rest kept.
        skipped = len(self._left_out(criteria)) if self._assignments is None else 0
        criteria, wanted = self._fetch_count(criteria, skipped)
        self._fetch_thread = threading.get_ident()
        self._fetching = criteria

        try:
            return self._fetch_until_found(criteria, wanted)
        finally:
            self._fetching = None
            self._fetch_thread = None

    def _left_out(self, criteria: FetchCriteria) -> frozenset[int]:
        """Give the composites a fetch leaves out: those excluded, and those whose results aren't yet sent.

        A service that assigns work hands out a composite again once its assignment has ended, to whoever asks first, so
        one excluded is left out only while the run holds it under an assignment that hasn't expired. One whose
        assignment has ended since the fetch began, as it expired, the run dropped it or its result was resolved, is
        taken on afresh (_assign) if handed back, rather than held at the service for another assignment's length with
        nobody working on it.

        Returns:
            frozenset[int]: The composites.
        """
        exclude = criteria.exclude

        if self._assignments is not None and exclude:
            with self._assigned_lock:
                exclude = frozenset(
                    n
                    for n in exclude
                    if (number := self._assigned.get(n)) is not None and not number.assignment_expired
                )

        return exclude | self._submissions.pending_numbers()

    def _fetch_until_found(self, criteria: FetchCriteria, wanted: int) -> set[Number]:
        """Request composites until some are found, the fetch is abandoned, or the time to give up by passes.

        Args:
            criteria: The criteria, their count widened to allow for the composites left out.
            wanted: The most numbers to keep.

        Returns:
            set[Number]: The numbers fetched, or an empty set if none were.

        Raises:
            PermanentHttpError: If a permanent client error is encountered, or the service refused a submission request.
        """
        delay = RETRY_DELAY

        while not self._interrupts.stop_fetching and self._fetch_ended() is None:
            self._raise_if_refused()
            self._freed.clear()

            try:
                composites = self._try_request_composites(criteria, delay)
            except Interrupted:
                break

            if composites is None:
                if criteria.waited is not None:
                    criteria.waited.set()

                if self._fetch_wait(delay):
                    break

                delay = min(MAX_DELAY, delay * 2)
                continue

            if numbers := self._to_numbers(composites, criteria, wanted):
                # A request already sent when a submission request was refused can still return work.
                assigned = self._assign(numbers)
                self._raise_if_refused()

                if len(numbers) < wanted:
                    logger.info("Fetched {} of the {} numbers wanted from {}", len(numbers), wanted, self.name)
                else:
                    logger.info("Fetched {} from {}", format_count(len(numbers), "number"), self.name)
                return assigned

            left_out = self._left_out(criteria)

            if self._wait_for_work(criteria, held=bool(composites) and all(x.n in left_out for x in composites)):
                break

        # The fetch may have been abandoned due to a refused submission request.
        self._raise_if_refused()

        if self._interrupts.stop_fetching or (ended := self._fetch_ended()) is None:
            logger.warning("Abandoning fetch from {} due to an interrupt", self.name)
        else:
            logger.warning("Abandoning fetch from {}, as {}", self.name, ended)

        return set()

    def _delayed(self) -> None:
        """Note that the fetch underway, if this thread is making it, waited on the service (FetchCriteria.waited)."""
        criteria = self._fetching

        if criteria is not None and criteria.waited is not None and self._fetch_thread == threading.get_ident():
            criteria.waited.set()

    def _fetch_ended(self) -> str | None:
        """Tell why the fetch underway is to be given up, as its criteria have it, if it is.

        Returns:
            str | None: Why, or None if it isn't.
        """
        if (criteria := self._fetching) is None:
            return None

        if criteria.stop is not None and criteria.stop.is_set():
            return "the run has failed"

        if criteria.until is not None and time.monotonic() >= criteria.until:
            return "the time limit was reached"

        return None

    def _fetch_count(self, criteria: FetchCriteria, skipped: int) -> tuple[FetchCriteria, int]:
        """Size a fetch's request, logging how many composites it is to keep.

        The numbers kept are those asked for, at most the service's maximum (_fetch_limit). The request asks for as
        many more as the composites it is to skip, up to that maximum.

        Args:
            criteria: The criteria, whose count is the numbers wanted.
            skipped: The composites the service may hand back that are left out (_left_out).

        Returns:
            tuple[FetchCriteria, int]: The criteria with the count to request, and the most numbers to keep.
        """
        limit = self._fetch_limit(criteria)
        requested = criteria.count
        wanted = requested if limit is None else min(requested, limit)
        asked = requested + skipped if limit is None else min(requested + skipped, limit)
        held = len(criteria.exclude)
        hold = f", to hold {held + wanted}" if held else ""

        if wanted < requested:
            logger.info(
                "Fetching {} from {}, its maximum ({} requested){}",
                format_count(wanted, "composite number"),
                self.name,
                requested,
                hold,
            )
        else:
            logger.info("Fetching {} from {}{}", format_count(wanted, "composite number"), self.name, hold)

        if asked > wanted:
            capped = ", its maximum, to skip what it can of" if asked < requested + skipped else ", to skip"
            logger.debug("Asking {} for {}{} the {} in hand or awaiting submission", self.name, asked, capped, skipped)

        return replace(criteria, count=asked), wanted

    def _try_request_composites(self, criteria: FetchCriteria, delay: float) -> list[FetchedComposite] | None:
        """Request composites from the service, logging a failure that is worth retrying after the given delay.

        Returns:
            list[FetchedComposite] | None: The composites returned, or None if the request failed and should be
                retried.

        Raises:
            Interrupted: If an interrupt abandoned the request.
            PermanentHttpError: If the service refused the request, which should not be retried.
        """
        try:
            return [
                x if isinstance(x, FetchedComposite) else FetchedComposite(x)
                for x in self._request_composites(criteria)
            ]
        except PermanentHttpError:
            raise
        except ValueError as e:
            logger.error(
                "Failed to parse response from {}: {}. Retrying in {}...", self.name, e, format_duration(delay)
            )
        except requests.RequestException as e:
            logger.error("Failed to fetch numbers from {}: {}. Retrying in {}...", self.name, e, format_duration(delay))

        return None

    def _wait_for_work(self, criteria: FetchCriteria, *, held: bool = False) -> bool:
        """Wait before asking again for work, after the service had none matching the criteria.

        A service that assigns work may give none while the run holds assignments as it limits how many one holds, so
        it is then asked again as soon as one of them ends, as its result is resolved or discarded, rather than after
        the full delay.

        Args:
            criteria: The criteria.
            held: Whether the service returned only composites left out (_left_out).

        Returns:
            bool: True if the fetch should be abandoned instead.
        """
        assignments = self._held_assignments()

        if criteria.waited is not None:
            criteria.waited.set()

        sooner = " or once an assignment ends" if assignments else ""

        if held:
            logger.info(
                "{} returned only composites in hand or awaiting submission. Retrying in {}{}...",
                self.name,
                format_duration(NO_WORK_DELAY),
                sooner,
            )
        elif assignments:
            logger.info(
                "No work available from {} between {} and {} digits ({} held). Retrying in {}{}...",
                self.name,
                criteria.min_digits,
                criteria.max_digits if criteria.max_digits is not None else "unlimited",
                format_count(assignments, "assignment"),
                format_duration(NO_WORK_DELAY),
                sooner,
            )
        else:
            logger.info(
                "No work available from {} between {} and {} digits. Retrying in {}...",
                self.name,
                criteria.min_digits,
                criteria.max_digits if criteria.max_digits is not None else "unlimited",
                format_duration(NO_WORK_DELAY),
            )

        # A service that assigns work is asked again once one ends even if none is held now, as the last may have ended
        # while it was asked, freeing one it held back.
        if self._assignments is None:
            return self._fetch_wait(NO_WORK_DELAY)

        return self._fetch_wait(NO_WORK_DELAY, wake=self._freed)

    def _held_assignments(self) -> int:
        """Count the assignments the run holds: the numbers it works under one, and those whose results aren't sent.

        A number whose assignment expired is kept until the service hands it back (_assign), but isn't counted.

        Returns:
            int: The assignments, none if the service doesn't assign work.
        """
        if self._assignments is None:
            return 0

        with self._assigned_lock:
            assigned = {n for n, number in self._assigned.items() if not number.assignment_expired}

        return len(assigned | self._submissions.pending_numbers())

    def _to_numbers(self, composites: Sequence[FetchedComposite], criteria: FetchCriteria, wanted: int) -> set[Number]:
        """Make numbers to factor from the composites a service returned, discarding any outside the criteria.

        Those excluded, or whose results are still to be sent, are left out too, and of the rest, at most the wanted
        count is kept, the smallest first.

        A t-level of ECM the service reported for a composite is kept as its progress, and recorded for the fit of the
        backend's pretesting.

        Returns:
            set[Number]: The composites within criteria.max_digits.
        """
        # Composites out of range are discarded first, sparing a primality test, as are those left out: those excluded,
        # and those whose results aren't yet sent, which would otherwise be factored again.
        left_out = self._left_out(criteria)
        in_range = {
            x.n: x.reported_t_level
            for x in composites
            if (criteria.max_digits is None or len(str(x.n)) <= criteria.max_digits) and x.n not in left_out
        }
        numbers: set[Number] = set()
        reported: dict[int, float] = {}

        for n in sorted(self._discard_non_composites(list(in_range)))[:wanted]:
            progress: tuple[CompositeProgress, ...] = ()

            if (t_level := in_range[n]) is not None:
                progress = (CompositeProgress(n=n, reported_t_level=t_level),)
                reported[n] = t_level

            numbers.add(Number(n, self._config, self._model, self, progress=progress, runs=self._runs))

        try:
            record_reported_pretests(self._database, self._config.backend, reported)
        except OSError as e:
            logger.error("Failed to record the pretesting {} reported in {}: {}", self.name, self._database.path, e)

        return numbers

    def _raise_if_refused(self) -> None:
        """Raise an exception if a submission request was previously refused.

        Raises:
            PermanentHttpError: If the service refused a submission request earlier in the run.
        """
        if self._refused.is_set():
            msg = f"{self.name} refused a submission request earlier in the run"
            raise PermanentHttpError(msg)

    def resume(self) -> set[Number]:
        """Resume the numbers whose assignments a previous run left unfinished, with the factors and progress it saved.

        A number whose result is already waiting to be resubmitted is not resumed, as the previous run must have been
        stopped between submitting it and releasing its assignment. A number that is already fully factored, because the
        previous run could not store its result, is queued for submission instead of being resumed.

        Returns:
            set[Number]: The resumed numbers, which is empty if the service does not assign work.
        """
        if self._assignments is None:
            return set()

        resumed: list[Number] = []

        for assignment in self._carried_assignments:
            number = Number(
                assignment.n,
                self._config,
                self._model,
                self,
                assignment.factors,
                assignment.progress,
                runs=self._runs,
            )
            number.expires_at = assignment.expires_at
            resumed.append(number)

        self._carried_assignments = []

        with self._assigned_lock:
            self._assigned.update((x.n, x) for x in resumed)

        self._record_assignments(resumed)

        if finished := [x for x in resumed if x.factored]:
            logger.info("Resubmitting {} a previous run could not record", format_count(len(finished), "result"))
            self.submit(finished)

        unfinished = {x for x in resumed if not x.factored}

        if unfinished:
            logger.info("Resuming {} from a previous run", format_count(len(unfinished), "composite"))

        return unfinished

    def _assign(self, numbers: set[Number]) -> set[Number]:
        """Take on the assignments of freshly fetched numbers, recording them before any work is done.

        Returns:
            set[Number]: The assigned numbers.
        """
        if self._assignments is None:
            return numbers

        expires_at = time.time() + self.assignment_lifetime
        assigned: set[Number] = set()

        with self._assigned_lock:
            for fetched in numbers:
                # One whose earlier assignment expired, which the run gave up on, is worked afresh as another number.
                if (number := self._assigned.get(fetched.n)) is None or number.assignment_expired:
                    number = self._assigned[fetched.n] = fetched

                number.expires_at = expires_at
                assigned.add(number)

        self._record_assignments(assigned)

        return assigned

    def _record_assignments(self, numbers: Iterable[Number]) -> None:
        """Record the assignments of the given numbers along with their progress."""
        if self._assignments is not None:
            self._assignments.record(x for x in map(snapshot_assignment, numbers) if x is not None)

    def checkpoint(self, number: Number) -> None:
        """Record the progress made on a number, if it is held under an assignment."""
        if self._assignments is None or (assignment := snapshot_assignment(number)) is None:
            return

        with self._assigned_lock:
            if self._assigned.get(number.n) is not number:
                return

            self._assignments.record([assignment])

    def drop(self, number: Number) -> None:
        """Stop retaining a number's assignment, so that no later run resumes it, leaving the service to reassign it.

        Its progress goes with it, as a number dropped is one that can't be finished before its assignment expires, and
        a backend that assigns work accepts only complete factorizations.
        """
        if self._assignments is None:
            return

        with self._assigned_lock:
            if self._assigned.get(number.n) is not number:
                return

            _ = self._assigned.pop(number.n)
            self._assignments.release([number.n])

    def submit(self, numbers: Collection[Number]) -> None:
        """Add factored numbers to the submission queue.

        Each is held for up to SUBMIT_MAX_HOLD in the hope of filling a batch, unless the previous result arrived at
        least that long ago. A submission is never held within SUBMIT_MAX_HOLD of its expiration.
        """
        now = time.time()
        submitted = [number for number in numbers if len(number.prime_factors) > 0]
        submissions = [
            Submission(
                n=number.n,
                prime_factors=tuple(number.prime_factors),
                composite_factors=tuple(number.composite_factors),
                expires_at=number.expires_at if number.expires_at is not None else now + self.submission_lifetime,
            )
            for number in submitted
        ]

        if not submissions:
            return

        recorded = self._submissions.add(submissions)

        if self._assignments is not None:
            with self._assigned_lock:
                if recorded:
                    # The database now keeps each result, so the assignment no longer needs to be retained.
                    for submission in submissions:
                        _ = self._assigned.pop(submission.n, None)

                    self._assignments.release(x.n for x in submissions)
                else:
                    # Otherwise, the assignment keeps the result so a later run can submit it.
                    held = [x for x in submitted if self._assigned.get(x.n) is x]
                    self._unrecorded.update(x.n for x in held)
                    self._assignments.record(x for x in map(snapshot_assignment, held) if x is not None)

        with self._submission_lock:
            queued_at = time.monotonic()
            hold = SUBMIT_MAX_HOLD if queued_at - self._last_queued < SUBMIT_MAX_HOLD else 0.0
            self._last_queued = queued_at

            for submission in submissions:
                lifetime = submission.expires_at - now
                hold_until = queued_at + min(hold, max(0.0, lifetime - SUBMIT_MAX_HOLD))
                self._submit_queue.put_nowait(QueuedSubmission(submission, hold_until=hold_until))

    def retry_set_aside(self) -> None:
        """Queue again the submissions set aside after SUBMIT_ATTEMPTS failures, each with its attempts afresh.

        A run that stops relies on the next to retry them, as it loads them from the state database; a continuous run
        does so at each refill instead.
        """
        if not self.sending:
            # They are left stored, for the next run.
            return

        with self._submission_lock:
            set_aside, self._set_aside = self._set_aside, []

        if not set_aside:
            return

        logger.info("Retrying {} set aside after failing", format_count(len(set_aside), "result"))

        for queued in set_aside:
            self._submit_queue.put_nowait(QueuedSubmission(queued.submission))

    def use_model(self, model: FactoringModel) -> None:
        """Have the numbers fetched or resumed from now on decide their steps with another model, as refitted."""
        self._model = model

    def get_successful_submission_count(self) -> int:
        """Get the number of accepted factorizations.

        Returns:
            int: The number of accepted factorizations.
        """
        with self._submission_lock:
            return self._successful_submissions

    def close(self) -> None:
        """Flush any pending submissions, stop the submission worker and retain any unfinished assignments.

        The worker is given until its submissions stop resolving for FLUSH_TIMEOUT, not counting any wait for a rate
        limit. An interrupt received in the meantime stops it at once.

        Raises:
            OSError: If the pending submissions or the unfinished assignments cannot be written.
        """
        if self._submitting:
            self._closing_since = time.monotonic()
            self._closing.set()
            self._submit_queue.put_nowait(None)
            self._await_worker()

        try:
            self._submissions.close()
            self._release_unrecorded()
        finally:
            if self._assignments is not None:
                self._assignments.close()

        if self._successful_submissions > 0:
            logger.info(
                "Successfully submitted {} to {}",
                format_count(self._successful_submissions, "factorization"),
                self.name,
            )

        if (pending := self._submissions.pending_count) > 0:
            logger.warning(
                "{} could not be submitted to {}, and will be retried next run",
                format_count(pending, "result"),
                self.name,
            )

    def _release_unrecorded(self, composites: Iterable[int] | None = None) -> None:
        """Release the assignments retained for results that could not be stored."""
        if self._assignments is None:
            return

        with self._assigned_lock:
            released = self._unrecorded.copy() if composites is None else self._unrecorded.intersection(composites)

            if not released:
                return

            self._unrecorded -= released

            for n in released:
                _ = self._assigned.pop(n, None)

            self._assignments.release(released)

    def _await_worker(self) -> None:
        """Wait for the submission worker to stop, telling it to give up if an interrupt arrives."""
        level = self._interrupts.level
        announced = False

        while self._submit_thread.is_alive():
            self._submit_thread.join(POLL_INTERVAL)

            if self._give_up.is_set() or not self._submit_thread.is_alive():
                continue

            rate_limit = self._http_client.rate_limited_until - time.time()

            if self._interrupts.level > level:
                logger.warning("Abandoning the remaining submissions to {} due to an interrupt", self.name)
                self._give_up.set()
            elif rate_limit > 0 and self._interrupts.level >= ABORT:
                logger.warning("Not waiting for the {} rate limit to end before exiting", self.name)
                self._give_up.set()
            elif rate_limit > 0 and not announced:
                logger.info(
                    "Waiting {:.0f} seconds for the {} rate limit before submitting the rest. Interrupt to exit and "
                    "submit them next run",
                    rate_limit,
                    self.name,
                )
                announced = True

    def _fetch_limit(self, criteria: FetchCriteria) -> int | None:  # ruff: ignore[unused-self, unused-method-parameter] (Overridable hook)
        """The most composites the service returns for one fetch with the given criteria. By default, there is none.

        Returns:
            int | None: The maximum count, or None if there is no limit.
        """
        return None

    def _validate_criteria(self, criteria: FetchCriteria) -> None:  # ruff: ignore[empty-method-without-abstract-decorator] (Optional hook)
        """Reject criteria the service cannot honor by raising a ValueError. By default, all criteria are supported."""

    @abstractmethod
    def _request_composites(self, criteria: FetchCriteria) -> Sequence[int | FetchedComposite]:
        """Request composites from the service, which may return fewer than requested or none at all.

        Returns:
            Sequence[int | FetchedComposite]: The composite numbers returned by the service, each with the t-level of
                ECM the service reported for it, if it reports any.

        Raises:
            ValueError: If the response is malformed.
        """

    @abstractmethod
    def _submit_number(self, submission: Submission) -> SubmitOutcome:
        """Make a single attempt to submit a factorization to the service.

        Returns:
            SubmitOutcome: The outcome of the submission attempt.

        Raises:
            Interrupted: If the submission was interrupted before completion.
        """

    def _submit_numbers(self, submissions: Sequence[Submission]) -> list[SubmitOutcome]:
        """Make a single attempt to submit a batch of factorizations. By default, each is submitted individually.

        Once a request is refused outright, the rest of the batch is deferred without being sent.

        Returns:
            list[SubmitOutcome]: The outcomes of the submission attempts.

        Raises:
            Interrupted: If the submission was interrupted before completion.
        """
        outcomes: list[SubmitOutcome] = []

        for submission in submissions:
            if SubmitOutcome.DEFERRED in outcomes:
                outcomes.append(SubmitOutcome.DEFERRED)
            else:
                outcomes.append(self._submit_number(submission))

        return outcomes

    def _fetch_wait(self, delay: float, *, wake: threading.Event | None = None) -> bool:
        """Wait before another attempt at a fetch, ending early if an interrupt arrives or a submission is refused.

        A fetch whose criteria say when to give it up (_fetch_ended), or that is woken early, waits in short turns,
        abandoned once they do.

        Args:
            delay: The seconds to wait.
            wake: An event that, once set, ends the wait early without abandoning the fetch.

        Returns:
            bool: True if the fetch should be abandoned, False otherwise.
        """
        criteria = self._fetching

        if wake is None and (criteria is None or (criteria.until is None and criteria.stop is None)):
            return self._interrupts.wait(delay, until=self._refused)

        deadline = time.monotonic() + delay

        while (left := deadline - time.monotonic()) > 0:
            if wake is not None and wake.is_set():
                return False

            if self._fetch_ended() is not None or self._interrupts.wait(min(left, POLL_INTERVAL), until=self._refused):
                return True

        return self._fetch_ended() is not None

    def _submission_wait(self, delay: float) -> bool:
        """Wait before another attempt at a submission, for as long as the attempt should continue.

        Returns:
            bool: True if the submission should be abandoned, False otherwise.
        """
        was_closing = self._closing.is_set()
        deadline = time.monotonic() + delay

        while not self._give_up.is_set():
            now = time.monotonic()
            remaining = deadline - now

            if remaining <= 0:
                return False

            if self._closing.is_set():
                if not was_closing:
                    return False

                # Waiting for a rate limit or a request interval isn't a sign of a broken service.
                rate_limit_ended = now + self._http_client.rate_limited_until - time.time()
                stalled_since = max(
                    self._last_progress, self._closing_since, rate_limit_ended, self._http_client.next_request_at
                )
                allowance = stalled_since + FLUSH_TIMEOUT - now

                if allowance <= 0:
                    logger.warning("Giving up on submitting to {}, as it is not responding", self.name)
                    self._give_up.set()
                    break

                deadline = min(deadline, now + allowance)
                remaining = deadline - now

            _ = self._give_up.wait(min(remaining, POLL_INTERVAL))

        return True

    def _collect(self, held: list[QueuedSubmission], timeout: float) -> None:
        """Move everything queued into held, first waiting up to timeout for something to be queued or for closing."""
        with contextlib.suppress(queue.Empty):
            queued = self._submit_queue.get(timeout=timeout) if timeout > 0 else self._submit_queue.get_nowait()

            while True:
                if queued is not None:
                    held.append(queued)

                queued = self._submit_queue.get_nowait()

    def _batch_ready(self, held: Sequence[QueuedSubmission]) -> bool:
        """Determine whether to send a batch now rather than wait for more submissions.

        Returns:
            bool: True if anything is held and a batch is full, the backend is closing or a hold has ended.
        """
        if not held:
            return False

        return (
            len(held) >= self.submit_batch_size
            or self._closing.is_set()
            or min(queued.hold_until for queued in held) <= time.monotonic()
        )

    def _take_batch(self, held: list[QueuedSubmission]) -> list[QueuedSubmission]:
        """Take up to submit_batch_size submissions from the front of held, discarding any that have expired.

        Returns:
            list[QueuedSubmission]: The batch, which is empty if everything taken had expired.
        """
        batch: list[QueuedSubmission] = []
        expired: list[Submission] = []
        now = time.time()

        while held and len(batch) < self.submit_batch_size:
            queued = held.pop(0)

            # The composite behind an expired assignment may have already been reassigned.
            if queued.submission.expires_at <= now:
                expired.append(queued.submission)
            else:
                batch.append(queued)

        self._discard_expired(expired)
        return batch

    def _discard_expired(self, submissions: Sequence[Submission]) -> None:
        """Handle submissions that have expired without being submitted."""
        for submission in submissions:
            logger.warning(
                "Discarding the result for {}, as it was not submitted in time",
                format_number(submission.n, truncate=False),
            )

        self._submissions.resolve(submissions)
        self._release_unrecorded(x.n for x in submissions)

        if submissions:
            self._freed.set()

    def _submit_batch(self, batch: Sequence[QueuedSubmission]) -> bool:
        """Make an attempt at a batch of submissions.

        If the service refuses the request outright, the worker is told to stop, leaving everything unsent for the next
        run.

        Returns:
            bool: True if any submission was queued for another attempt.
        """
        outcomes = self._submit_numbers([queued.submission for queued in batch])
        now = time.time()
        resolved: list[Submission] = []
        expired: list[Submission] = []
        retrying = False

        for queued, outcome in zip(batch, outcomes, strict=True):
            if outcome == SubmitOutcome.DEFERRED:
                continue

            if outcome != SubmitOutcome.FAILED:
                resolved.append(queued.submission)
                continue

            queued.attempts += 1

            if queued.submission.expires_at <= now:
                expired.append(queued.submission)
            elif queued.attempts < SUBMIT_ATTEMPTS:
                self._submit_queue.put_nowait(queued)
                retrying = True
            else:
                logger.warning(
                    "Setting the result for {} aside after {} failed attempts, to be retried later",
                    format_number(queued.submission.n, truncate=False),
                    queued.attempts,
                )

                with self._submission_lock:
                    self._set_aside.append(queued)

        self._submissions.resolve(resolved)
        self._release_unrecorded(x.n for x in resolved)
        self._discard_expired(expired)

        if resolved:
            self._last_progress = time.monotonic()
            logger.info("{}", self._describe_submissions(outcomes))

        with self._submission_lock:
            self._successful_submissions += outcomes.count(SubmitOutcome.ACCEPTED)

        if resolved:
            self._freed.set()

        if SubmitOutcome.DEFERRED in outcomes:
            logger.error("{} refused a submission, so nothing more is submitted this run", self.name)
            self._refused.set()
            self._give_up.set()

        return retrying

    def _describe_submissions(self, outcomes: Sequence[SubmitOutcome]) -> str:
        """Describe the outcomes of a batch of submissions for the log.

        Returns:
            str: A summary of how many submissions in the batch were accepted.
        """
        accepted = outcomes.count(SubmitOutcome.ACCEPTED)
        noun = pluralize(len(outcomes), "factorization")

        if accepted == len(outcomes):
            return f"{self.name} accepted {accepted} {noun}"

        return f"{self.name} accepted {accepted} of {len(outcomes)} {noun}"

    def _submit_queued(self) -> None:
        """Submit queued numbers until closed and the queue is empty or no more retries are possible.

        Submissions are held until a batch is full, the oldest hold ends or the backend is closing. Spacing between
        batches is left to the HTTP client.

        Raises:
            Interrupted: If the submission process is interrupted.
        """
        held: list[QueuedSubmission] = []
        delay = RETRY_DELAY

        while not self._give_up.is_set():
            if not self._batch_ready(held):
                timeout = POLL_INTERVAL

                if held:
                    timeout = min(timeout, min(queued.hold_until for queued in held) - time.monotonic())

                self._collect(held, timeout)

                if not held and self._closing.is_set() and self._submit_queue.empty():
                    return

                continue

            # Anything queued while waiting for the service joins the batch.
            self._http_client.await_ready(self._submission_wait)
            self._collect(held, 0.0)
            batch = self._take_batch(held)

            if not batch:
                continue

            if self._submit_batch(batch):
                if self._submission_wait(delay):
                    return

                delay = min(MAX_DELAY, delay * 2)
            else:
                delay = RETRY_DELAY

    def _submit_worker(self) -> None:
        """Background worker that submits queued numbers, leaving whatever it cannot send for the next run."""
        try:
            self._submit_queued()
        except Interrupted:
            logger.debug("Abandoned a submission to {}, leaving it for the next run", self.name)
        except Exception:  # ruff: ignore[catch-exception-or-base-exception] (The results are kept, and the run must shut down.)
            logger.exception("The {} submission worker failed", self.name)
