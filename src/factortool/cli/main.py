# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
"""Utility for factoring numbers using various methods."""

from __future__ import annotations

import sys
import time

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, get_args

if TYPE_CHECKING:
    import contextlib

    from collections.abc import Callable, Collection, Sequence

import click

from loguru import logger

from factortool.__about__ import __version__
from factortool.arguments import CONTEXT_SETTINGS, ConfigArguments, config_options, parse_command, require_finite
from factortool.backends.base import Backend, FetchCriteria
from factortool.backends.factory import create_backend
from factortool.batch import BatchController, BatchKey
from factortool.chances import SERIAL_PRETESTS
from factortool.config import BackendName, FactoringMode, load_config
from factortool.constants import DEFAULT_TARGET_DURATION
from factortool.costs import Versions, session_versions
from factortool.database import StateDatabase, UnusableDatabaseError
from factortool.engine import EngineStatus, FactorEngine, TimeLimits
from factortool.exit_status import ExitStatus
from factortool.explore import explorer_for, load_troubled, notice
from factortool.http import PermanentHttpError
from factortool.interrupt import Interrupted, InterruptState
from factortool.lock import DirectoryInUseError, lock_directories
from factortool.model import FactoringModel, latest_pretests
from factortool.number import Number, Outcome
from factortool.runs import RunLog, SessionInfo, start_session
from factortool.tools import ToolError, probe_yafu, tool_failures
from factortool.tune.planner import unsplit_cost
from factortool.util import format_count, format_number, remove_stale_work_dirs, setup_logger

if TYPE_CHECKING:
    from factortool.config import Config

# How far past the target duration an automatically sized batch may run by default before no more work is started. A
# batch of assigned work is sized for at most the assignment lifetime divided by this, for the same margin.
TIME_LIMIT_FACTOR = 2.0

# Exit statuses that do not report an error, and so give way to a cleanup failure.
NON_ERROR_EXIT_STATUSES = frozenset({ExitStatus.SUCCESS, ExitStatus.INTERRUPTED})


@dataclass(frozen=True, kw_only=True)
class Arguments(ConfigArguments):
    """Arguments of factortool."""

    backend: BackendName | None
    factoring_mode: FactoringMode | None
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
                help="Target duration in seconds for each batch (only used when --batch-size is 0)",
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
        except Exception:  # ruff: ignore[blind-except] (A bug in one step must not skip the rest)
            logger.exception("Failed to {}", description)
            self.failed = True


@dataclass(frozen=True)
class Session:
    """State that lasts for a factoring session, rather than a single batch."""

    config: Config
    model: FactoringModel
    database: StateDatabase
    backend: Backend
    interrupts: InterruptState
    runs: RunLog | None = None
    session_id: int | None = None
    cleanup: Cleanup = field(default_factory=Cleanup)


def validate_arguments(args: Arguments, backend_name: str) -> None:
    """Reject combinations of arguments that conflict, or that the selected backend cannot honor.

    Each argument's own range is checked by the parser.
    """
    if 0 < args.max_digits < args.min_digits:
        logger.error("--max-digits ({}) is below --min-digits ({})", args.max_digits, args.min_digits)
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
    fit: Callable[[Collection[Number], Collection[Number]], set[Number]] | None = None,
) -> set[Number]:
    """Collect a batch of numbers to work on by resuming retained assignments and optionally fetching new work.

    Args:
        backend: The backend.
        criteria: What to fetch, the count including the numbers resumed.
        fetch: Whether to fetch new work.
        fit: If given, chooses which of the numbers fetched to keep, given those resumed and those fetched, so that the
            numbers resumed are always kept.

    Returns:
        set[Number]: A set of numbers to factor, which may be empty.

    Raises:
        PermanentHttpError: If the backend reports a permanent error while fetching.
    """
    numbers = backend.resume()
    remaining = criteria.count - len(numbers)

    if fetch and remaining > 0:
        fetched = backend.fetch(replace(criteria, count=remaining))
        numbers |= fetched if fit is None else fit(numbers, fetched)

    return numbers


def fit_seeded_batch(
    model: FactoringModel, cpus: int, budget: float, resumed: Collection[Number], fetched: Collection[Number]
) -> set[Number]:
    """Keep the smallest numbers fetched whose costs, with those of the numbers resumed, fit a seeded batch's budget.

    A batch seeded from the cost of a number at the size assumed (seed_batch_size) may be fetched larger, as when the
    service has no composites that small, and the batch would then end at its time limit with nothing finished. So each
    number is costed at its composites' actual sizes (planner.unsplit_cost), a composite with no cost near its size at
    the dearest cost known among the batch's, and the numbers fetched are kept, smallest first, while the total fits the
    budget, keeping at least one number in all. If no composite of the batch has a cost, a single number is kept, or
    only those resumed. This is for a backend that doesn't assign work, which loses nothing by dropping the rest.

    Args:
        model: The model.
        cpus: The CPUs a final method's job may hold.
        budget: The CPU time the batch is sized for, in seconds: its sizing duration on every CPU.
        resumed: The numbers resumed, which are all kept.
        fetched: The numbers fetched.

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
    sizes = {number: [len(str(n)) for n in number.composite_factors] for number in [*resumed, *ordered]}
    known = [cost for digits in {d for x in sizes.values() for d in x} if (cost := cost_at(digits)) is not None]

    if not known:
        first: set[Number] = set() if resumed else set(ordered[:1])

        if len(first) < len(ordered):
            logger.info(
                "Keeping {} of the {} fetched, as their sizes have no costs to fit the batch to",
                format_count(len(first), "number"),
                len(ordered),
            )

        return first

    dearest = max(known)

    def cost_of(number: Number) -> float:
        return sum(c if (c := cost_at(d)) is not None else dearest for d in sizes[number])

    total = sum(cost_of(number) for number in resumed)
    kept: set[Number] = set()

    for number in ordered:
        total += cost_of(number)

        if total > budget and (kept or resumed):
            break

        kept.add(number)

    if len(kept) < len(ordered):
        logger.info(
            "Keeping the smallest {} of the {} fetched, as the costs of the numbers at their sizes fill the batch's "
            "{:.0f} CPU seconds",
            format_count(len(kept), "number"),
            len(ordered),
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
    duration. A backend that assigns work needs no such limit.

    Returns:
        TimeLimits: The time limits for the factoring run, including the soft and hard limits.
    """
    hard = args.hard_time_limit or None

    if args.time_limit is not None:
        return TimeLimits(soft=args.time_limit or None, hard=hard)

    if args.batch_size > 0 or backend.assigns_work:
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
    args: Arguments, session: Session, batch_controller: BatchController
) -> Callable[[Collection[Number], Collection[Number]], set[Number]] | None:
    """Give how a batch's numbers fetched are fitted to its costs at their sizes, if they are (fit_seeded_batch).

    They are for a batch seeded from the model's costs, on a backend that doesn't assign work, as one that does was
    seeded at the dearest size it may assign.

    Returns:
        Callable[[Collection[Number], Collection[Number]], set[Number]] | None: What acquire_numbers fits the numbers
            fetched with, or None if they aren't fitted.
    """
    config, backend = session.config, session.backend

    if args.batch_size > 0 or not batch_controller.seeded or backend.assigns_work:
        return None

    budget = get_sizing_duration(args, backend) * config.max_threads

    return partial(fit_seeded_batch, session.model, config.max_threads, budget)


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
                "A batch of {} is expected to take {:.0f}s, so assignments may expire before they are completed "
                "(they last {:.0f}s)",
                format_count(args.batch_size, "number"),
                expected,
                backend.assignment_lifetime,
            )

        return

    if (duration := get_sizing_duration(args, backend)) < args.target_duration:
        logger.warning(
            "Sizing the batch for {:.0f}s instead of the {:.0f}s target duration, so that it finishes well within the "
            "{:.0f}s assignment lifetime",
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
                "Discarding the partial factorization of {}, as it was not completed before its assignment expired",
                format_number(number.n, truncate=False),
            )


def run_batch(args: Arguments, session: Session) -> ExitStatus:
    """Acquire a batch of numbers, factor them, and save state and results.

    Returns:
        ExitStatus: The exit status for the batch, not counting any cleanup failure.
    """
    config, backend = session.config, session.backend
    limits = get_time_limits(args, backend)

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
    batch_size = args.batch_size if args.batch_size > 0 else batch_controller.batch_size

    if args.no_new_work:
        logger.info("As requested, not fetching new work")

    warn_if_assignments_may_expire(backend, args, batch_controller)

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
            fit=batch_fit(args, session, batch_controller),
        )
    except PermanentHttpError as e:
        logger.error("Unable to fetch numbers: {}", e)
        return ExitStatus.PERMANENT_HTTP_ERROR

    if not numbers:
        logger.warning("No numbers to factor")
        return ExitStatus.SUCCESS

    start_exploring(session, numbers)

    status = EngineStatus.SUCCESS
    tool_failed = False
    start_time = time.monotonic()

    # Each number retains its own state, so we can safely process them independently, regardless of what happens in the
    # engine.
    try:
        status = FactorEngine(config, session.interrupts).run(sorted(numbers), limits)
    except ToolError as e:
        logger.critical("{}", e)
        tool_failed = True
    finally:
        duration = time.monotonic() - start_time
        factored_count = len([number for number in numbers if number.factored])

        logger.info("Factored {} in {:.2f} seconds", format_count(factored_count, "number"), duration)

        cleanup = session.cleanup

        # Record the batch only if new work was fetched.
        if not args.no_new_work:
            cleanup.run("record the batch", batch_controller.record_batch, factored_count, duration)

        cleanup.run("report unfinished work", report_unfinished, backend, numbers)
        cleanup.run("report summary", report_summary, numbers)
        cleanup.run("save tool state", tool_failures.save, session.database)

        if session.runs is not None:
            cleanup.run("record the runs", session.runs.raise_if_failed)

    if tool_failed:
        return ExitStatus.TOOL_FAILURE

    if status == EngineStatus.INTERRUPTED or session.interrupts.interrupted:
        return ExitStatus.INTERRUPTED

    # Reaching the time limit is the expected end of a batch that overran its target, and it's not an error.
    return ExitStatus.SUCCESS


def start_exploring(session: Session, numbers: Collection[Number]) -> None:
    """Assess the sizes of a batch's composites and have the model explore what they lack (explore.explorer_for).

    Where its sizes aren't settled, it says so once, with what they lack and the tune command that would measure it.
    If tuning's runs can't be read or the costs assessed, the batch is factored without exploring.
    """
    config = session.config

    if config.factoring_mode != "standard" or config.explore_share <= 0:
        return

    sizes = [len(str(n)) for number in numbers for n in number.composite_factors]
    start = time.monotonic()

    try:
        versions = (
            Versions(None, None, None)
            if session.session_id is None
            else session_versions(session.database, session.session_id)
        )
        explorer = explorer_for(
            session.model,
            config,
            sizes,
            troubled=load_troubled(session.database, versions),
            seed=session.session_id,
        )
    except (OSError, ValueError) as e:
        logger.warning("Not exploring costs, as they couldn't be assessed: {}", e)
        return

    logger.debug("Assessed the costs at the batch's sizes in {:.2f}s", time.monotonic() - start)

    if explorer is not None and (text := notice(explorer)) is not None:
        logger.info("{}", text)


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

    try:
        versions = session_versions(database, session_id)
        pretests = latest_pretests(database, versions)

        return FactoringModel.load(
            config, database, versions, job_limit=config.job_limit, chances=config.factoring_mode == "standard"
        )
    except OSError as e:
        logger.error("Unable to read the runs in {}: {}", config.state_path, e)
        sys.exit(ExitStatus.INVALID_INPUT)
    except ValueError as e:
        # Numpy's LinAlgError among them, from fitting runs that don't fit.
        logger.error(
            "Unable to fit the costs of the runs in {}, so the built-in policy decides: {}", config.state_path, e
        )
        return FactoringModel(config, job_limit=config.job_limit, pretests=pretests)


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


def run_session_with_state(
    args: Arguments, config: Config, database: StateDatabase, interrupts: InterruptState
) -> ExitStatus:
    """Run a factoring session once its state is open.

    Returns:
        ExitStatus: The exit status for the session.
    """
    session_id = record_session(args, config, database)
    runs = RunLog(database, session_id)
    model = load_model(config, database, session_id)
    backend = start_backend(config, model, database, interrupts, runs)
    session = Session(config, model, database, backend, interrupts, runs, session_id)

    logger.info("Using backend: {}", config.backend)
    logger.info("Using factoring mode: {}", config.factoring_mode)
    logger.info("Using up to {}", format_count(config.max_threads, "CPU"))

    # The backend is closed last, as flushing its pending submissions can take some time.
    try:
        status = run_batch(args, session)
    finally:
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
