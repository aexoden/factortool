# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
"""Utility for factoring numbers using various methods."""

from __future__ import annotations

import contextlib
import sys
import time

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, get_args

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Sequence

import click

from loguru import logger

from factortool.__about__ import __version__
from factortool.arguments import CONTEXT_SETTINGS, ConfigArguments, config_options, parse_command, require_finite
from factortool.backends.base import Backend, FetchCriteria
from factortool.backends.factory import create_backend
from factortool.batch import BatchController, BatchKey
from factortool.chances import SERIAL_PRETESTS
from factortool.config import BackendName, FactoringMode, JobOrder, load_config
from factortool.constants import DEFAULT_TARGET_DURATION
from factortool.costs import Versions, session_versions
from factortool.dashboard import Header, dashboard
from factortool.database import StateDatabase, UnusableDatabaseError
from factortool.display import available as dashboard_available
from factortool.engine import EngineStatus, FactorEngine, Refill, TimeLimits
from factortool.exit_status import ExitStatus
from factortool.explore import Explorer, explorer_for, explorer_from, load_troubled, notice
from factortool.http import PermanentHttpError
from factortool.interrupt import Interrupted, InterruptState
from factortool.live import JobFeed, LiveState
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.model import FactoringModel, latest_pretests
from factortool.number import Number, Outcome
from factortool.refresh import ModelRefresher, fit_model
from factortool.retention import tidy_state
from factortool.runs import RunLog, SessionInfo, start_session
from factortool.tools import ToolError, probe_yafu, tool_failures
from factortool.tune.planner import unsplit_cost
from factortool.util import format_count, format_number, remove_stale_work_dirs, setup_logger

if TYPE_CHECKING:
    from factortool.config import Config

# How far past the target duration an automatically sized batch may run by default before no more work is started. A
# batch of assigned work is sized for at most the assignment lifetime divided by this, for the same margin.
TIME_LIMIT_FACTOR = 2.0

# The seconds of work a continuous run fetches at a time, as far as its target duration allows (continuous_fetch_size),
# so that the numbers held, which on FactorDB nobody else is kept from working, are few, while the fetches are no more
# often than about this.
CONTINUOUS_FETCH_DURATION = 60.0

# The fewest numbers a continuous run fetches at a time for each CPU, as far as its target duration allows, so that a
# fetch of large numbers isn't of a few at a time, and the durations of a fetch's numbers average out.
CONTINUOUS_FETCH_PER_CPU = 2

# Exit statuses that do not report an error, and so give way to a cleanup failure.
NON_ERROR_EXIT_STATUSES = frozenset({ExitStatus.SUCCESS, ExitStatus.INTERRUPTED})


@dataclass(frozen=True, kw_only=True)
class Arguments(ConfigArguments):
    """Arguments of factortool."""

    backend: BackendName | None
    factoring_mode: FactoringMode | None
    job_order: JobOrder | None
    min_digits: int
    max_digits: int
    batch_size: int
    target_duration: float
    max_job_duration: float | None
    time_limit: float | None
    hard_time_limit: float
    skip_count: int
    sequential: bool
    no_new_work: bool
    continuous: bool
    dashboard: bool

    @property
    def fetch_sequentially(self) -> bool:
        """Whether to fetch the smallest composites first, as asked for or as a skip count needs."""
        return self.sequential or self.skip_count > 0


COMMAND = click.version_option(__version__, message="Factortool version: %(version)s")(
    click.Command(
        "factortool",
        help="Utility for factoring numbers using various methods.",
        context_settings=CONTEXT_SETTINGS,
        params=[
            *config_options("Number of CPUs to use, shared among concurrent jobs (overrides max_threads in config)"),
            click.Option(
                ["--backend"],
                type=click.Choice(get_args(BackendName)),
                help="Backend to fetch numbers from and submit results to (overrides backend in config)",
            ),
            click.Option(
                ["--factoring-mode"],
                type=click.Choice(get_args(FactoringMode)),
                help="Factoring mode to use (overrides factoring_mode in config)",
            ),
            click.Option(
                ["--job-order"],
                type=click.Choice(get_args(JobOrder)),
                help="Order to start the numbers' jobs in (overrides job_order in config)",
            ),
            click.Option(
                ["--min-digits"],
                type=click.IntRange(min=1),
                default=1,
                help="Minimum number of digits fetched composite numbers should have",
            ),
            click.Option(
                ["--max-digits"],
                type=click.IntRange(min=0),
                default=0,
                help="Maximum number of digits fetched composite numbers should have (required by mersenne.ca)",
            ),
            click.Option(
                ["--batch-size"],
                type=click.IntRange(min=0),
                default=0,
                help="Number of composite numbers to work on at a time (0 for automatic)",
            ),
            click.Option(
                ["--target-duration"],
                type=click.FloatRange(min=0, min_open=True),
                callback=require_finite,
                default=DEFAULT_TARGET_DURATION,
                help=(
                    "Target duration in seconds for each batch, or in a continuous run for the numbers in hand "
                    "(only used when --batch-size is 0)"
                ),
            ),
            click.Option(
                ["--max-job-duration"],
                type=click.FloatRange(min=0, min_open=True),
                callback=require_finite,
                help=(
                    "Seconds a job may take before it is given more CPUs (overrides max_job_duration in config, "
                    f"which defaults to {DEFAULT_TARGET_DURATION:.0f})"
                ),
            ),
            click.Option(
                ["--time-limit"],
                type=click.FloatRange(min=0),
                callback=require_finite,
                help="Seconds after which no new factorizations are started (0 for no limit)",
            ),
            click.Option(
                ["--hard-time-limit"],
                type=click.FloatRange(min=0),
                callback=require_finite,
                default=0.0,
                help="Seconds after which running factorizations are abandoned (0 for no limit)",
            ),
            click.Option(
                ["--skip-count"],
                type=click.IntRange(min=0),
                default=0,
                help="Skip this many numbers when fetching from FactorDB (implies --sequential)",
            ),
            click.Option(
                ["--sequential"],
                is_flag=True,
                help="Fetch the smallest composites from FactorDB first, rather than a random sample",
            ),
            click.Option(
                ["--no-new-work"],
                is_flag=True,
                help="Do not fetch new work from the backend. Only supported by mersenne.ca.",
            ),
            click.Option(
                ["--continuous"],
                is_flag=True,
                help="Keep fetching more numbers before the CPUs come free, until interrupted or the time limit passes",
            ),
            click.Option(
                ["--dashboard"],
                is_flag=True,
                help="Show what each CPU is doing and how the run is going in place of the log, which goes below it",
            ),
        ],
    )
)


def parse_arguments(args: Sequence[str] | None = None) -> Arguments:
    """Parse factortool's command-line arguments, exiting if they are invalid or the help or version was asked for.

    Returns:
        Arguments: The parsed arguments.
    """
    return parse_command(COMMAND, Arguments, args)


class Cleanup:
    """Runs cleanup steps independently."""

    def __init__(self) -> None:
        """Initialize the cleanup."""
        self.failed: bool = False

    def run[**P](self, description: str, step: Callable[P, object], /, *args: P.args, **kwargs: P.kwargs) -> None:
        """Run a step, logging a failure instead of raising it."""
        try:
            _ = step(*args, **kwargs)
        except OSError as e:
            logger.error("Failed to {}: {}", description, e)
            self.failed = True
        except Exception:  # ruff: ignore[catch-exception-or-base-exception] (A bug in one step must not skip the rest)
            logger.exception("Failed to {}", description)
            self.failed = True


@dataclass(frozen=True)
class Session:
    """State that lasts for a factoring session, rather than a single batch."""

    config: Config

    # The model the session started with. A continuous run takes up the models it refits (Refills), leaving this one to
    # the numbers it started with, so use Refills' own while it runs.
    model: FactoringModel

    database: StateDatabase
    backend: Backend
    interrupts: InterruptState
    runs: RunLog | None = None
    session_id: int | None = None
    cleanup: Cleanup = field(default_factory=Cleanup)

    # The numbers kept for the dashboard, if kept, and where the jobs running are fed to it, while it is shown.
    live: LiveState | None = None
    jobs: JobFeed | None = None


def validate_arguments(args: Arguments, backend_name: str) -> None:
    """Reject combinations of arguments that conflict, or that the selected backend cannot honor.

    Each argument's own range is checked by the parser.
    """
    if 0 < args.max_digits < args.min_digits:
        logger.error("--max-digits ({}) is below --min-digits ({})", args.max_digits, args.min_digits)
        sys.exit(ExitStatus.INVALID_INPUT)

    if args.continuous and args.no_new_work:
        logger.error("--continuous can't be combined with --no-new-work, which fetches nothing")
        sys.exit(ExitStatus.INVALID_INPUT)

    if backend_name == "mersenne_ca":
        if args.max_digits <= 0:
            logger.error("The mersenne.ca backend requires --max-digits")
            sys.exit(ExitStatus.INVALID_INPUT)

        if args.skip_count != 0:
            logger.error("The mersenne.ca backend does not support --skip-count, since it assigns distinct work")
            sys.exit(ExitStatus.INVALID_INPUT)

        if args.sequential:
            logger.error("The mersenne.ca backend does not support --sequential, since it chooses the work it assigns")
            sys.exit(ExitStatus.INVALID_INPUT)
    elif args.no_new_work:
        # FactorDB doesn't assign work, and we don't retain unfinished work, so this option would have no effect.
        logger.error("The FactorDB backend does not support --no-new-work, since it does not assign work.")
        sys.exit(ExitStatus.INVALID_INPUT)


def validate_tools(config: Config) -> None:
    """Reject a configuration whose external tools are missing, before any work is fetched."""
    problems = config.find_tool_problems()

    for problem in problems:
        logger.error("Configuration error: {}", problem)

    if problems:
        sys.exit(ExitStatus.INVALID_INPUT)


def report_summary(numbers: Collection[Number]) -> None:
    """Log a summary of the factoring results, including method usage and failures."""
    method_counts = Counter(method for number in numbers for method in set(number.methods))
    outcomes = Counter(number.outcome for number in numbers)
    failed_numbers = sorted(number for number in numbers if number.outcome is Outcome.FAILED)

    if len(failed_numbers) > 0:
        logger.warning(
            "{} failed to factor: {}",
            format_count(len(failed_numbers), "number"),
            ", ".join(format_number(x.n, truncate=False) for x in failed_numbers),
        )

    unfactored = [
        f"{outcomes[outcome]} {outcome.value}"
        for outcome in Outcome
        if outcome is not Outcome.FACTORED and outcomes[outcome]
    ]

    logger.info(
        "Factored {} of {}{}",
        outcomes[Outcome.FACTORED],
        format_count(len(numbers), "number"),
        f" ({', '.join(unfactored)})" if unfactored else "",
    )

    if method_counts:
        logger.info(
            "The following methods were used: {}",
            ", ".join(f"{method} ({count})" for method, count in method_counts.items()),
        )


def acquire_numbers(
    backend: Backend,
    criteria: FetchCriteria,
    *,
    fetch: bool = True,
    fit: Callable[[Collection[Number]], set[Number]] | None = None,
) -> set[Number]:
    """Collect a batch of numbers to work on by resuming retained assignments and optionally fetching new work.

    Args:
        backend: The backend.
        criteria: What to fetch, the count including the numbers resumed.
        fetch: Whether to fetch new work.
        fit: If given, chooses which of the numbers fetched to keep, for a backend that resumes none.

    Returns:
        set[Number]: A set of numbers to factor, which may be empty.

    Raises:
        PermanentHttpError: If the backend reports a permanent error while fetching.
    """
    numbers = backend.resume()
    remaining = criteria.count - len(numbers)

    if fetch and remaining > 0:
        fetched = backend.fetch(replace(criteria, count=remaining, exclude=criteria.exclude | {x.n for x in numbers}))
        numbers |= fetched if fit is None else fit(fetched)

    return numbers


def fit_seeded_batch(
    model: FactoringModel,
    cpus: int,
    budget: float,
    fetched: Collection[Number],
    *,
    least: int = 1,
) -> set[Number]:
    """Keep the smallest numbers fetched whose costs fit a seeded batch's budget.

    A batch seeded from the cost of a number at the size assumed (seed_batch_size) may be fetched larger, as when the
    service has no composites that small, and the batch would then end at its time limit with nothing finished. So each
    number is costed at its composites' actual sizes (planner.unsplit_cost), a composite with no cost near its size at
    the dearest cost known among the batch's, and the numbers fetched are kept, smallest first, while the total fits the
    budget, keeping no fewer than least. If no composite of the batch has a cost, only least are kept. This is for a
    backend that doesn't assign work, which resumes none and loses nothing by dropping the rest.

    Args:
        model: The model.
        cpus: The CPUs a final method's job may hold.
        budget: The CPU time the numbers are to fill, in seconds: the fetch's share of the batch's sizing duration on
            every CPU (batch_fit).
        fetched: The numbers fetched.
        least: The fewest numbers to keep.

    Returns:
        set[Number]: The numbers fetched to keep.
    """
    costs: dict[int, float | None] = {}

    def cost_at(digits: int) -> float | None:
        if digits not in costs:
            try:
                costs[digits] = unsplit_cost(model, digits, cpus)
            except ValueError:
                costs[digits] = None

        return costs[digits]

    ordered = sorted(fetched, key=lambda number: number.n)
    sizes = {number: [len(str(n)) for n in number.composite_factors] for number in ordered}
    known = [cost for digits in {d for x in sizes.values() for d in x} if (cost := cost_at(digits)) is not None]

    if not known:
        first = set(ordered[:least])

        if len(first) < len(ordered):
            logger.info(
                "Keeping {} of the {} fetched, as no costs are known for their sizes",
                format_count(len(first), "number"),
                len(ordered),
            )

        return first

    dearest = max(known)

    def cost_of(number: Number) -> float:
        return sum(c if (c := cost_at(d)) is not None else dearest for d in sizes[number])

    total = 0.0
    kept: set[Number] = set()

    for number in ordered:
        cost = cost_of(number)

        if total + cost > budget and len(kept) >= least:
            break

        total += cost
        kept.add(number)

    if len(kept) < len(ordered):
        logger.info(
            "Keeping the smallest {} of the {} fetched, expected to take {:.0f} of the fetch's {:.0f} CPU seconds",
            format_count(len(kept), "number"),
            len(ordered),
            total,
            budget,
        )

    return kept


def start_backend(
    config: Config,
    model: FactoringModel,
    database: StateDatabase,
    interrupts: InterruptState,
    runs: RunLog | None = None,
) -> Backend:
    """Create the configured backend, exiting if it cannot start.

    Returns:
        Backend: The configured backend.
    """
    try:
        return create_backend(config, model, database, interrupts, runs)
    except Interrupted:
        logger.warning("Interrupted while starting the {} backend", config.backend)
        sys.exit(ExitStatus.INTERRUPTED)
    except PermanentHttpError as e:
        logger.error("Unable to start the {} backend: {}", config.backend, e)
        sys.exit(ExitStatus.PERMANENT_HTTP_ERROR)
    except OSError as e:
        logger.error("Unable to read the {} backend's state: {}", config.backend, e)
        sys.exit(ExitStatus.INVALID_INPUT)


def lock_instance(config: Config) -> contextlib.ExitStack:
    """Claim the state and working directories, exiting if another instance is using either.

    Returns:
        contextlib.ExitStack: Releases the directories when closed.
    """
    try:
        return lock_directories([config.state_path, config.work_path])
    except DirectoryInUseError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.ALREADY_RUNNING)
    except OSError as e:
        logger.error("Unable to lock the state and working directories: {}", e)
        sys.exit(ExitStatus.INVALID_INPUT)


def get_time_limits(args: Arguments, backend: Backend) -> TimeLimits:
    """Determine how long the factoring may run before the run is cut short.

    Unless a time limit is given, an automatically sized batch stops starting factorizations at a multiple of its target
    duration. A backend that assigns work needs no such limit, nor does a continuous run, whose limits are the whole
    run's, as a batch's are.

    Returns:
        TimeLimits: The time limits for the factoring run, including the soft and hard limits.
    """
    hard = args.hard_time_limit or None

    if args.time_limit is not None:
        return TimeLimits(soft=args.time_limit or None, hard=hard)

    if args.batch_size > 0 or backend.assigns_work or args.continuous:
        return TimeLimits(hard=hard)

    return TimeLimits(soft=TIME_LIMIT_FACTOR * args.target_duration, hard=hard)


def get_sizing_duration(args: Arguments, backend: Backend) -> float:
    """Determine the duration an automatically sized batch is sized for.

    A backend that assigns work caps it at the assignment lifetime divided by TIME_LIMIT_FACTOR, so a batch can overrun
    its estimate by as much as an unassigned batch may overrun its target and still finish before its assignments
    expire. Retained assignments resumed into the batch have less of their lifetime left, so they may still expire.

    Returns:
        float: The duration, in seconds, to size the batch for.
    """
    if not backend.assigns_work:
        return args.target_duration

    return min(args.target_duration, backend.assignment_lifetime / TIME_LIMIT_FACTOR)


def fetch_size(args: Arguments, batch_controller: BatchController, cpus: int, held: int = 0, least: int = 0) -> int:
    """Determine how many numbers to fetch: the batch size given, or else as continuous_fetch_size or the batch size.

    Args:
        args: The arguments.
        batch_controller: What sizes the batches.
        cpus: The CPUs the numbers are factored on.
        held: The numbers a continuous run still holds.
        least: The numbers a continuous run expects to end while a refill is underway (Refill.least).

    Returns:
        int: The numbers to fetch, those resumed included.
    """
    if args.batch_size > 0:
        return args.batch_size

    if args.continuous:
        return continuous_fetch_size(batch_controller, cpus, held, least)

    return batch_controller.batch_size


def continuous_fetch_size(batch_controller: BatchController, cpus: int, held: int, least: int) -> int:
    """Size a continuous run's fetch, so that a number fetched is back within about the target duration.

    The numbers held and fetched together are at most a batch's (BatchController.batch_size), which take the target
    duration, and within that a fetch is of CONTINUOUS_FETCH_DURATION's worth of numbers, CONTINUOUS_FETCH_PER_CPU for
    each CPU or the numbers expected to end while a refill is underway, whichever is the most, at the throughput
    measured or that of a batch seeded from the model's costs (BatchController.expected_count). Until there is either, a
    fetch is of a batch's numbers. A fetch leaves no CPU without a number, though, even past the batch's.

    Args:
        batch_controller: What sizes the batches.
        cpus: The CPUs the numbers are factored on.
        held: The numbers the run still holds.
        least: The numbers expected to end while a refill is underway (Refill.least).

    Returns:
        int: The numbers to fetch, none if the run holds a batch's and every CPU has a number.
    """
    return max(
        min(_continuous_wanted(batch_controller, cpus, least), batch_controller.batch_size - held), cpus - held, 0
    )


def continuous_fetch_full(batch_controller: BatchController, cpus: int, held: int) -> bool:
    """Tell whether a continuous run's fetch would be in full, rather than cut short by the numbers held.

    The numbers expected to end while a refill is underway aren't counted, as the fetch gets what it has room for of
    them (continuous_fetch_size).

    Returns:
        bool: True if so.
    """
    return held + _continuous_wanted(batch_controller, cpus, 0) <= batch_controller.batch_size


def _continuous_wanted(batch_controller: BatchController, cpus: int, least: int) -> int:
    """Give the numbers a continuous run's fetch is of, but for the batch's limit (continuous_fetch_size).

    Returns:
        int: The numbers.
    """
    batch = batch_controller.batch_size
    worth = batch_controller.expected_count(CONTINUOUS_FETCH_DURATION)

    return max(batch if worth is None else worth, CONTINUOUS_FETCH_PER_CPU * cpus, least)


def seed_batch_size(args: Arguments, session: Session, batch_controller: BatchController) -> None:
    """Size the first automatic batch of a selection not yet measured from the model's costs (BatchController.seed).

    A number is taken to cost what one whose planned steps all find nothing does (planner.unsplit_cost), which a number
    is expected to cost at most. The sizes aren't known before fetching, so it is taken to be of --min-digits, the
    smallest FactorDB gives, or on a backend that assigns work from a range, of --max-digits, the dearest it may assign,
    so that the batch doesn't outlast its assignments. Where any of the cost has no estimate near that size, or in yafu
    mode, which chooses no steps, or if the cost can't be found, the batch is sized as if it weren't seeded.
    """
    config = session.config

    if args.batch_size > 0 or args.no_new_work or config.factoring_mode != "standard" or batch_controller.measured:
        return

    digits = args.max_digits if session.backend.assigns_work and args.max_digits > 0 else args.min_digits

    try:
        cost = unsplit_cost(session.model, digits, config.max_threads)
    except ValueError as e:
        logger.warning("Not sizing the first batch from the model's costs, as they couldn't be assessed: {}", e)
        return

    if cost is not None:
        batch_controller.seed(cost, digits)


def batch_fit(
    args: Arguments, session: Session, batch_controller: BatchController, count: int
) -> Callable[[Collection[Number]], set[Number]] | None:
    """Give how a batch's numbers fetched are fitted to its costs at their sizes, if they are (fit_seeded_batch).

    They are for a batch seeded from the model's costs, on a backend that doesn't assign work, as one that does was
    seeded at the dearest size it may assign. The budget is the fetch's share of the batch's, as a continuous run's
    first fetch is only a minute's worth of it (continuous_fetch_size), which keeps a number for each CPU, as a fetch
    leaves no CPU without one.

    Args:
        args: The arguments.
        session: The session.
        batch_controller: What sizes the batches.
        count: The numbers fetched for.

    Returns:
        Callable[[Collection[Number]], set[Number]] | None: What acquire_numbers fits the numbers
            fetched with, or None if they aren't fitted.
    """
    config, backend = session.config, session.backend

    if args.batch_size > 0 or not batch_controller.seeded or backend.assigns_work:
        return None

    share = min(1.0, count / batch_controller.batch_size)
    budget = get_sizing_duration(args, backend) * config.max_threads * share

    least = config.max_threads if args.continuous else 1

    return partial(fit_seeded_batch, session.model, config.max_threads, budget, least=least)


def warn_if_assignments_may_expire(backend: Backend, args: Arguments, batch_controller: BatchController) -> None:
    """Warn if a batch is sized to avoid outlasting its assignments, or if a batch of a given size may outlast them.

    A batch of a given size is only warned about once its selection has a measured throughput.
    """
    # Without new work, nothing is sized or fetched, and only the retained assignments are worked.
    if not backend.assigns_work or args.no_new_work:
        return

    if args.batch_size > 0:
        expected = batch_controller.expected_duration(args.batch_size)

        if expected is not None and expected > backend.assignment_lifetime:
            logger.warning(
                "A batch of {} is expected to take {:.0f}s, so assignments (lasting {:.0f}s) may expire",
                format_count(args.batch_size, "number"),
                expected,
                backend.assignment_lifetime,
            )

        return

    if (duration := get_sizing_duration(args, backend)) < args.target_duration:
        logger.warning(
            "Sizing the batch for {:.0f}s rather than {:.0f}s, to finish within the {:.0f}s assignment lifetime",
            duration,
            args.target_duration,
            backend.assignment_lifetime,
        )


def report_unfinished(backend: Backend, numbers: Collection[Number]) -> None:
    """Report the partial factorizations that cannot be resumed if the backend accepts them, and discard them otherwise.

    A number whose assignment is still held is left alone, as the backend retains it for the next run.
    """
    for number in numbers:
        if not number.partially_factored or (number.expires_at is not None and not number.assignment_expired):
            continue

        if backend.accepts_partial_results:
            number.report_partial()
        else:
            logger.warning(
                "Discarding the partial factorization of {}, as its assignment expired",
                format_number(number.n, truncate=False),
            )


def account(
    args: Arguments, session: Session, batch_controller: BatchController, numbers: Collection[Number], duration: float
) -> None:
    """Record and report the numbers of a batch (record_throughput, report).

    Args:
        args: The arguments.
        session: The session.
        batch_controller: What records the throughput.
        numbers: The numbers.
        duration: The seconds they took.
    """
    record_throughput(args, session, batch_controller, len([x for x in numbers if x.factored]), duration)
    report(session, numbers)


def record_throughput(  # ruff: ignore[too-many-parameters] (The run, its controller, and what is recorded)
    args: Arguments,
    session: Session,
    batch_controller: BatchController,
    factored: int,
    duration: float,
    *,
    held: int = 0,
) -> None:
    """Log the numbers factored in a time and record the throughput, unless nothing was to be fetched (Cleanup.run).

    Args:
        args: The arguments.
        session: The session.
        batch_controller: What records the throughput.
        factored: The numbers factored.
        duration: The seconds they took.
        held: The numbers in hand to count as the largest batch, if more (BatchController.record_batch).
    """
    logger.info("Factored {} in {:.2f} seconds", format_count(factored, "number"), duration)

    # Record the batch only if new work was fetched.
    if not args.no_new_work:
        session.cleanup.run("record the batch", partial(batch_controller.record_batch, held=held), factored, duration)


def report(session: Session, numbers: Collection[Number]) -> None:
    """Report the numbers of a batch, or those that ended since a continuous run's last refill.

    Each step is attempted even if another fails (Cleanup.run): unfinished work is reported, the numbers summarized,
    and the tool state saved.
    """
    cleanup = session.cleanup

    if numbers and session.live is not None:
        cleanup.run("record the numbers ended", session.live.end, numbers)

    if numbers:
        cleanup.run("report unfinished work", report_unfinished, session.backend, numbers)
        cleanup.run("report summary", report_summary, numbers)

    cleanup.run("save tool state", tool_failures.save, session.database)

    if session.runs is not None:
        cleanup.run("record the runs", session.runs.raise_if_failed)


class Refills:
    """Fetches more numbers for a continuous run before the CPUs would idle (engine.NumberSource).

    Each refill first reports the numbers that ended since the last, those the engine gave up on as their assignments
    expired among them, as a batch does at its end (report), and queues again the results set aside after failing
    (Backend.retry_set_aside), as the next run would. The throughput is recorded once as many numbers have been factored
    as the last refill fetched, or a batch has, if more, so that the batch size may grow as a batch run's does, or
    sooner while the batch is seeded, or once the time a batch is sized to take has passed, so that a throughput
    measured too high, which makes the batch too large to be factored in that time, is soon put right (_record_due). It
    is over the time since it was last recorded less the time refills were underway while no job ran (Refill.idle), so
    that it is measured as a batch's is. A refill takes up the model refitted if one is due (ModelRefresher), then
    fetches the numbers continuous_fetch_size gives, or the batch size given, none if the run already holds enough,
    leaving out those already held and giving up at the run's time limit or once the run fails, giving the refill's CPU
    back to the run while it does (Refill.released), and has the model explore what the refill adds, taking over its
    explorer. It stops fetching once an interrupt asks it to, the backend has refused a request or stopped sending
    results, or the state couldn't be saved, leaving the numbers in hand to be finished.

    The model it takes up isn't the session's (Session.model), which stays the one the run started with.
    """

    def __init__(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] (The run and its parts)
        self,
        args: Arguments,
        session: Session,
        batch_controller: BatchController,
        refresher: ModelRefresher,
        numbers: Collection[Number],
        explorer: Explorer | None,
    ) -> None:
        """Refill a session's run from its first numbers, and the explorer they explore with, if any."""
        self._args: Arguments = args
        self._session: Session = session
        self._batch_controller: BatchController = batch_controller
        self._refresher: ModelRefresher = refresher
        self._model: FactoringModel = session.model
        self._explorer: Explorer | None = explorer
        self._notice: str | None = None if explorer is None else notice(explorer)
        self._refills: int = 0

        # When the throughput was last recorded, the numbers factored since, the seconds the CPUs idled since as refills
        # were underway, and the numbers last fetched.
        self._since: float = time.monotonic()
        self._factored: int = 0
        self._idle: float = 0.0
        self._fetched: int = len(numbers)

        # The numbers in hand, not yet accounted for, and those of them fetched since the model was taken up.
        self.in_hand: set[Number] = set(numbers)
        self._modelled: set[Number] = set(numbers)

        # Whether the backend refused to hand out more work.
        self.refused: bool = False

    def more(self, refill: Refill) -> Collection[Number] | None:
        """Fetch more numbers, once the numbers ended since the last refill are accounted for.

        Returns:
            Collection[Number] | None: The numbers not already held, or None once no more are to be fetched.
        """
        session = self._session
        backend = session.backend

        if session.interrupts.stop_fetching or self.refused or not self._account(refill.held):
            return None

        if backend.submissions_refused or not backend.sending:
            logger.error("Not fetching more numbers, as results are no longer being sent")
            return None

        backend.retry_set_aside()

        args = self._args
        batch_size = self._size(refill)

        if batch_size <= 0:
            # The run holds a batch's numbers, every CPU having one: none for now, the engine asking again as one ends.
            return set()

        def give_up() -> bool:
            return (
                session.interrupts.stop_fetching
                or refill.abandoned.is_set()
                or (refill.until is not None and time.monotonic() >= refill.until)
            )

        if (model := self._refresher.refit_if_due(give_up)) is not None:
            self._model = model
            self._modelled = set()
            self._explorer = None
            backend.use_model(model)

        # The fetch mostly waits on the service, so the CPU is given back meanwhile, a job running on it. Checking and
        # recording what it fetched takes little.
        try:
            with refill.released():
                numbers = backend.fetch(
                    FetchCriteria(
                        count=batch_size,
                        min_digits=args.min_digits,
                        max_digits=args.max_digits if args.max_digits > 0 else None,
                        skip_count=args.skip_count,
                        sequential=args.fetch_sequentially,
                        exclude=frozenset(x.n for x in refill.held),
                        until=refill.until,
                        stop=refill.abandoned,
                        waited=refill.waited,
                    )
                )
        except PermanentHttpError as e:
            logger.error("Unable to fetch more numbers, so finishing those in hand: {}", e)
            self.refused = True
            return None

        # A refill while no job runs, as it waits for work once the numbers in hand have ended, isn't counted in the
        # throughput, as a batch's fetch isn't. While jobs run, the numbers in hand are factored meanwhile.
        self._idle += refill.idle()

        if not numbers:
            # The fetch returns nothing only when it is abandoned, as fetching stopped (BaseBackend.fetch).
            return None

        # The backend leaves out the numbers held, but the engine leaves out any that come back all the same. One handed
        # back as its assignment expired while the fetch was underway is another object, equal to the one held as the
        # refill started, which has ended: it is accounted for, and the new one taken on in its place.
        held = {id(x) for x in refill.held}
        fresh = {x for x in numbers if id(x) not in held}

        if replaced := {x for x in self.in_hand if x in fresh}:
            self._end(replaced)

        if session.live is not None:
            session.live.take_on(fresh)

        self._refills += 1
        self._fetched = len(numbers)
        self.in_hand |= fresh
        self._modelled = {x for x in self._modelled if id(x) in held and x not in fresh} | fresh
        self._explore(fresh, give_up)

        return fresh

    def _size(self, refill: Refill) -> int:
        """Give how many numbers a refill fetches (fetch_size).

        While the batch is still seeded once the numbers ended are accounted for, the throughput hasn't been measured,
        and the seed's minute of work may be far more than a minute: the refill then gives just a number to each CPU
        without one, until the throughput is recorded (_record_due).

        Returns:
            int: The numbers, none if the run holds enough.
        """
        cpus, held = self._session.config.max_threads, len(refill.held)

        if self._batch_controller.seeded:
            return max(cpus - held, 0)

        return fetch_size(self._args, self._batch_controller, cpus, held, refill.least)

    def early(self, held: int) -> bool:
        """Tell whether a refill made before the CPUs run short would fetch in full (continuous_fetch_full).

        A batch size given is always fetched in full, and a seeded batch's refill never is, as it gives only the CPUs
        without a number one (_size).

        Returns:
            bool: True if so.
        """
        if self._args.batch_size > 0:
            return True

        if self._batch_controller.seeded:
            return False

        return continuous_fetch_full(self._batch_controller, self._session.config.max_threads, held)

    def _account(self, held: Collection[Number]) -> bool:
        """Account for the numbers that ended since the last refill, unless the state couldn't be saved before.

        Args:
            held: The numbers the engine is still factoring, so that the rest in hand have ended.

        Returns:
            bool: Whether the state has been saved, so that the run may go on fetching.
        """
        if not self._state_saved():
            return False

        self._end({number for number in self.in_hand if number not in held})

        if not self._state_saved():
            logger.error("Not fetching more numbers, as the state couldn't be saved")
            return False

        return True

    def _end(self, ended: set[Number]) -> None:
        """Account for numbers in hand that have ended, counting those factored for the throughput, and report them."""
        self.in_hand -= ended
        self._factored += len([x for x in ended if x.factored])

        if self._record_due():
            self._record()

        report(self._session, ended)

    def _record_due(self) -> bool:
        """Tell whether the throughput is to be recorded, a number having been factored since it last was.

        It is once as many have been factored as the last refill fetched, or, where the batch is sized automatically, as
        a batch has, if more, so that it may grow as a batch run's does. A batch size given doesn't grow, so that the
        throughput is recorded as a batch of it would be. A batch seeded from the model's costs, whose throughput may be
        far off, is recorded once as many have been factored as there are CPUs, or every number in hand has ended, as
        the first to end is the quickest and alone would measure too high. An automatic batch is recorded too once the
        time it is sized to take has passed, as one sized from a throughput measured too high, or a refill sized from
        it, would take longer, keeping the throughput from being put right for as long.

        Returns:
            bool: True if so.
        """
        controller = self._batch_controller

        if self._factored < 1:
            return False

        if self._args.batch_size > 0:
            return self._factored >= self._fetched

        if controller.seeded:
            return self._factored >= self._session.config.max_threads or not self.in_hand

        return (
            self._factored >= max(self._fetched, controller.batch_size)
            or self._measuring(time.monotonic()) >= controller.target_duration
        )

    def _state_saved(self) -> bool:
        """Whether every step of accounting for the numbers so far has succeeded (Cleanup.failed).

        Returns:
            bool: True if so.
        """
        return not self._session.cleanup.failed

    def _measuring(self, now: float) -> float:
        """Give the seconds from when the throughput was last recorded to a monotonic time, but the CPUs' idle refills.

        Returns:
            float: The seconds.
        """
        return max(0.0, now - self._since - self._idle)

    def _record(self) -> None:
        """Record the throughput since it was last recorded (record_throughput), leaving out the CPUs' idle refills.

        A seeded batch's is recorded with the numbers in hand as its largest batch, those factored included
        (BatchController.record_batch).
        """
        now = time.monotonic()
        controller = self._batch_controller
        held = len(self.in_hand) + self._factored if controller.seeded else 0
        record_throughput(self._args, self._session, controller, self._factored, self._measuring(now), held=held)
        self._since = now
        self._factored = 0
        self._idle = 0.0

    def finish(self) -> None:
        """Account for every number left in hand, as the run ends, and end the helper process."""
        ended, self.in_hand = self.in_hand, set()
        self._factored += len([x for x in ended if x.factored])
        self._record()
        report(self._session, ended)
        self._session.cleanup.run("end the helper process", self._refresher.close)

    def _explore(self, fresh: Collection[Number], give_up: Callable[[], bool]) -> None:
        """Have the model explore what a refill's numbers add, taking over the explorer of the numbers it decides for.

        The sizes assessed are those of every number in hand fetched since the model was taken up, while only the
        refill's add to the budget, the explorer taking over what the last one of the same model spent and has running
        (explore.explorer_from). If they couldn't be assessed, the last one is kept. The notice of what they lack is
        logged only when it differs from the last one logged.
        """
        session = self._session
        config = session.config

        if config.factoring_mode != "standard" or config.explore_share <= 0:
            return

        sizes = [len(str(n)) for number in self._modelled for n in number.composite_factors]

        if (assessment := self._refresher.assess(sizes, give_up)) is None:
            return

        added = [len(str(n)) for number in fresh for n in number.composite_factors]
        seed = None if session.session_id is None else f"{session.session_id}:{self._refills}"

        try:
            troubled = load_troubled(session.database, session_versions_of(session))
            explorer = explorer_from(
                self._model, config, added, assessment, troubled=troubled, seed=seed, previous=self._explorer
            )
        except (OSError, ValueError) as e:
            logger.warning("Not exploring the costs of the numbers fetched, as they couldn't be assessed: {}", e)
            return

        self._explorer = explorer

        if explorer is not None and (text := notice(explorer)) is not None and text != self._notice:
            logger.info("{}", text)
            self._notice = text


def session_versions_of(session: Session) -> Versions:
    """Give the CPU and tools whose runs a session's model is fitted from.

    Returns:
        Versions: The versions, none known for a session that wasn't recorded.

    Raises:
        DatabaseError: If the session cannot be read.
    """
    if session.session_id is None:
        return Versions(None, None, None)

    return session_versions(session.database, session.session_id)


def run_batch(args: Arguments, session: Session) -> ExitStatus:
    """Acquire a batch of numbers, factor them, and save state and results.

    In a continuous run, more numbers are fetched before the CPUs come free (Refills), until no more are to be.

    Returns:
        ExitStatus: The exit status for the batch, not counting any cleanup failure.
    """
    config, backend = session.config, session.backend
    max_digits = args.max_digits if args.max_digits > 0 else None
    key = BatchKey(
        backend=config.backend,
        factoring_mode=config.factoring_mode,
        max_threads=config.max_threads,
        min_digits=args.min_digits,
        max_digits=max_digits,
        skip_count=args.skip_count,
        sequential=args.fetch_sequentially,
    )

    try:
        batch_controller = BatchController(get_sizing_duration(args, backend), key, session.database)
    except OSError as e:
        logger.error("Unable to read the batch state in {}: {}", config.state_path, e)
        return ExitStatus.INVALID_INPUT

    seed_batch_size(args, session, batch_controller)
    batch_size = fetch_size(args, batch_controller, config.max_threads)

    if args.no_new_work:
        logger.info("As requested, not fetching new work")

    warn_if_assignments_may_expire(backend, args, batch_controller)

    # Read before any work is fetched, so that a failure leaves no assignment taken.
    try:
        versions = session_versions_of(session) if args.continuous else None
    except OSError as e:
        logger.error("Unable to read the session in {}: {}", config.state_path, e)
        return ExitStatus.INVALID_INPUT

    try:
        numbers = acquire_numbers(
            backend,
            FetchCriteria(
                count=batch_size,
                min_digits=args.min_digits,
                max_digits=max_digits,
                skip_count=args.skip_count,
                sequential=args.fetch_sequentially,
            ),
            fetch=not args.no_new_work,
            fit=batch_fit(args, session, batch_controller, batch_size),
        )
    except PermanentHttpError as e:
        logger.error("Unable to fetch numbers: {}", e)
        return ExitStatus.PERMANENT_HTTP_ERROR

    if not numbers:
        logger.warning("No numbers to factor")
        return ExitStatus.SUCCESS

    if session.live is not None:
        session.live.take_on(numbers)

    explorer = start_exploring(session, numbers)
    refills = None

    if versions is not None:
        refills = start_refills(args, session, batch_controller, numbers, explorer, versions=versions)

    return factor_numbers(args, session, batch_controller, numbers, refills)


def start_refills(  # ruff: ignore[too-many-parameters] (The run, its first numbers, and its model's versions)
    args: Arguments,
    session: Session,
    batch_controller: BatchController,
    numbers: Collection[Number],
    explorer: Explorer | None,
    *,
    versions: Versions,
) -> Refills:
    """Prepare to refill a continuous run, with its helper process refitting the model from the given versions' runs.

    Returns:
        Refills: The refills.
    """
    config = session.config
    refresher = ModelRefresher(config.database_path, config, versions)

    return Refills(args, session, batch_controller, refresher, numbers, explorer)


def factor_numbers(
    args: Arguments,
    session: Session,
    batch_controller: BatchController,
    numbers: Collection[Number],
    refills: Refills | None,
) -> ExitStatus:
    """Factor a batch's numbers, or a continuous run's from its first, and account for them as they end.

    Returns:
        ExitStatus: The exit status for the factoring, not counting any cleanup failure.
    """
    status = EngineStatus.SUCCESS
    tool_failed = False
    start_time = time.monotonic()

    # Each number retains its own state, so we can safely process them independently, regardless of what happens in the
    # engine.
    try:
        engine = FactorEngine(session.config, session.interrupts, session.live, session.jobs)
        limits = get_time_limits(args, session.backend)
        status = (
            engine.run(sorted(numbers), limits) if refills is None else engine.run(sorted(numbers), limits, refills)
        )
    except ToolError as e:
        logger.critical("{}", e)
        tool_failed = True
    finally:
        if refills is None:
            account(args, session, batch_controller, numbers, time.monotonic() - start_time)
        else:
            refills.finish()

    if tool_failed:
        return ExitStatus.TOOL_FAILURE

    # The backend's refusal needs attention first, as a refused submission does (run_session_with_state).
    if refills is not None and refills.refused:
        return ExitStatus.PERMANENT_HTTP_ERROR

    if status == EngineStatus.INTERRUPTED or session.interrupts.interrupted:
        return ExitStatus.INTERRUPTED

    # Reaching the time limit is the expected end of a batch that overran its target, and it's not an error.
    return ExitStatus.SUCCESS


def start_exploring(session: Session, numbers: Collection[Number]) -> Explorer | None:
    """Assess the sizes of a batch's composites and have the model explore what they lack (explore.explorer_for).

    Where its sizes aren't settled, it says so once, with what they lack and the tune command that would measure it.
    If tuning's runs can't be read or the costs assessed, the batch is factored without exploring.

    Returns:
        Explorer | None: The explorer, or None if nothing is explored.
    """
    config = session.config

    if config.factoring_mode != "standard" or config.explore_share <= 0:
        return None

    sizes = [len(str(n)) for number in numbers for n in number.composite_factors]
    start = time.monotonic()

    try:
        versions = session_versions_of(session)
        explorer = explorer_for(
            session.model,
            config,
            sizes,
            troubled=load_troubled(session.database, versions),
            seed=session.session_id,
        )
    except (OSError, ValueError) as e:
        logger.warning("Not exploring costs, as they couldn't be assessed: {}", e)
        return None

    logger.debug("Assessed the costs at the batch's sizes in {:.2f}s", time.monotonic() - start)

    if explorer is not None and (text := notice(explorer)) is not None:
        logger.info("{}", text)

    return explorer


def record_session(args: Arguments, config: Config, database: StateDatabase) -> int:
    """Record the start of the session, with what it fetches and the YAFU it runs, exiting if it can't be recorded.

    Returns:
        int: The session's id.
    """
    yafu = probe_yafu(config.yafu_paths)
    info = SessionInfo(
        backend=config.backend,
        factoring_mode=config.factoring_mode,
        min_digits=args.min_digits,
        max_digits=args.max_digits or None,
        skip_count=args.skip_count,
        sequential=args.fetch_sequentially,
        yafu_version=yafu.version,
        rho_polynomials=yafu.rho_polynomials,
        pm1=yafu.pm1,
    )

    try:
        return start_session(database, info)
    except OSError as e:
        logger.error("Unable to write the state in {}: {}", config.state_path, e)
        sys.exit(ExitStatus.INVALID_INPUT)


def load_model(config: Config, database: StateDatabase, session_id: int) -> FactoringModel:
    """Build the model from the runs recorded, exiting if they can't be read.

    It chooses each step of standard mode, and in either mode, the CPUs a job needs to take no longer than the job limit
    (Config.job_limit). In yafu mode, which chooses no steps, the chances aren't fitted. If the runs can't be fitted,
    the built-in policy decides every step, and a job needs every CPU above DEFAULT_NFS_DIGITS and one below, as it
    does for a method with no runs, so that the run can go on.

    Returns:
        FactoringModel: The model.
    """
    pretests = SERIAL_PRETESTS
    start = time.monotonic()

    try:
        versions = session_versions(database, session_id)
        pretests = latest_pretests(database, versions)
        model = fit_model(config, database, versions)
    except OSError as e:
        logger.error("Unable to read the runs in {}: {}", config.state_path, e)
        sys.exit(ExitStatus.INVALID_INPUT)
    except ValueError as e:
        # Numpy's LinAlgError among them, from fitting runs that don't fit.
        logger.error(
            "Unable to fit the costs of the runs in {}, so using the built-in policy: {}", config.state_path, e
        )
        return FactoringModel(config, job_limit=config.job_limit, pretests=pretests)

    logger.debug("Fitted the model in {:.2f}s", time.monotonic() - start)

    return model


def open_state(config: Config) -> StateDatabase:
    """Open the state database and load the tool state.

    Returns:
        StateDatabase: The open database.
    """
    try:
        database = StateDatabase(config.database_path)
    except UnusableDatabaseError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.INVALID_INPUT)

    try:
        tool_failures.load(database)
    except OSError as e:
        logger.error("Unable to read the state in {}: {}", config.state_path, e)
        database.close()
        sys.exit(ExitStatus.INVALID_INPUT)

    return database


def run_session(args: Arguments, config: Config) -> ExitStatus:
    """Run a factoring session against state that no other instance is using.

    Returns:
        ExitStatus: The exit status for the session.
    """
    interrupts = InterruptState()
    interrupts.install()
    database = open_state(config)

    try:
        return run_session_with_state(args, config, database, interrupts)
    finally:
        database.close()


@contextlib.contextmanager
def show_dashboard(args: Arguments, session: Session) -> Generator[JobFeed | None]:
    """Show the dashboard while the session runs, if asked for and standard error is a terminal, with the log below it.

    Yields:
        JobFeed | None: What feeds the session's jobs to the dashboard, if it is shown.
    """
    if not args.dashboard or session.session_id is None:
        yield None
        return

    if not dashboard_available():
        logger.warning("Not showing the dashboard, as standard error isn't a terminal")
        yield None
        return

    config = session.config
    limits = get_time_limits(args, session.backend)
    header = Header(
        backend=config.backend,
        factoring_mode=config.factoring_mode,
        min_digits=args.min_digits,
        max_digits=args.max_digits or None,
        cpus=config.max_threads,
        continuous=args.continuous,
        start=time.time(),
        time_limit=limits.soft,
        hard_time_limit=limits.hard,
    )

    with contextlib.ExitStack() as stack:
        jobs: JobFeed | None = None

        try:
            board = stack.enter_context(dashboard(header, config.database_path, session.session_id, config.log_level))
        except OSError as e:
            logger.warning("Not showing the dashboard, as its process couldn't start: {}", e)
        else:
            jobs = JobFeed(config.max_threads, board.send)
            jobs.start()
            _ = stack.callback(jobs.close)

        # Yielded outside the handler, so that what the session raises isn't taken as raised while handling it.
        yield jobs


def run_session_with_state(
    args: Arguments, config: Config, database: StateDatabase, interrupts: InterruptState
) -> ExitStatus:
    """Run a factoring session once its state is open.

    Returns:
        ExitStatus: The exit status for the session.
    """
    session_id = record_session(args, config, database)
    tidy_state(database, session_id, lambda: interrupts.stop_fetching)
    runs = RunLog(database, session_id)
    model = load_model(config, database, session_id)
    backend = start_backend(config, model, database, interrupts, runs)
    live = LiveState(database, session_id)
    session = Session(config, model, database, backend, interrupts, runs, session_id, live=live)

    with show_dashboard(args, session) as jobs:
        session = replace(session, jobs=jobs)
        logger.info("Using backend: {}", config.backend)
        logger.info("Using factoring mode: {}", config.factoring_mode)
        logger.info("Using job order: {}", config.job_order)
        logger.info("Using up to {}", format_count(config.max_threads, "CPU"))

        # The backend is closed last, as flushing its pending submissions can take some time.
        try:
            live.start()
            status = run_batch(args, session)
        finally:
            session.cleanup.run("stop recording the numbers", live.close)
            session.cleanup.run("close the backend", session.backend.close)

    # The refused results are kept for the next run, but whatever caused the refusal needs attention first.
    if session.backend.submissions_refused and status in NON_ERROR_EXIT_STATUSES:
        status = ExitStatus.PERMANENT_HTTP_ERROR

    # An interrupt may have arrived while the backend was flushing its submissions.
    if interrupts.interrupted and status in NON_ERROR_EXIT_STATUSES:
        status = ExitStatus.INTERRUPTED

    if session.cleanup.failed and status in NON_ERROR_EXIT_STATUSES:
        status = ExitStatus.CLEANUP_FAILED

    return status


def main() -> None:
    """Factor numbers using various methods."""
    args = parse_arguments()

    setup_logger(args.log_level)

    config = load_config(
        args.config_path,
        backend=args.backend,
        factoring_mode=args.factoring_mode,
        job_order=args.job_order,
        log_level=args.log_level,
        max_job_duration=args.max_job_duration,
        max_threads=args.max_threads,
    )

    setup_logger(config.log_level)

    validate_arguments(args, config.backend)
    validate_tools(config)

    with lock_instance(config):
        remove_stale_work_dirs(config.work_path)
        status = run_session(args, config)

    if status != ExitStatus.SUCCESS:
        sys.exit(status)
