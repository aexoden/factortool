# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""Utility reporting how factortool chooses the steps for a composite of a given size."""

from __future__ import annotations

import math
import sys

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, get_args

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from factortool.explore import Exploration, Explorer
    from factortool.model import Estimate, Report
    from factortool.tune.planner import TuningRuns

import click

from loguru import logger

from factortool.arguments import CONTEXT_SETTINGS, config_options, parse_command, require_finite
from factortool.config import BackendName, Config, load_config
from factortool.constants import (
    DEFAULT_TARGET_DURATION,
    ECM_CURVES,
    FINAL_METHOD_NAMES,
    NFS_CADO_MIN_DIGITS,
    NFS_YAFU_MIN_DIGITS,
)
from factortool.costs import latest_versions
from factortool.database import StateDatabase, UnusableDatabaseError
from factortool.exit_status import ExitStatus
from factortool.explore import explorer_for
from factortool.model import STAGES, FactoringModel
from factortool.pretesting import DEPTHS
from factortool.runs import cpu_model
from factortool.tune.planner import load_tuning
from factortool.util import LogLevel, format_count, setup_logger

# Like grep finding no match, there being no data to analyze is reported apart from an error.
NO_DATA_EXIT_STATUS = 1

# The time from which a cost is shown to three significant digits, as three decimals would overflow its column.
WIDE_SECONDS = 1e6

# The smallest weight of a depth of pretesting shown.
MIN_SHOWN_WEIGHT = 0.005

STAGE_NAMES: dict[str, str] = {"tf": "TF", "rho": "Rho", "pm1": "P-1"}


@dataclass(frozen=True, kw_only=True)
class Arguments:
    """Arguments of the analyzer."""

    config_path: Path
    log_level: LogLevel | None
    digits: int
    pretest_ratio: float | None
    backend: BackendName | None
    max_job_duration: float | None


def _check_ratio(_context: click.Context, _parameter: click.Parameter, value: float | None) -> float | None:
    """Reject a pretest ratio that isn't finite or is more than 1, which FloatRange lets through or can't express.

    Returns:
        float | None: The ratio.

    Raises:
        click.BadParameter: If the ratio isn't finite or is more than 1.
    """
    if value is not None and not (math.isfinite(value) and value <= 1):
        msg = f"{value} is not a share of the digits in the range 0<x<=1."
        raise click.BadParameter(msg)

    return value


COMMAND = click.Command(
    "analyzer",
    help="Utility reporting how factortool chooses the steps for a composite of a given size.",
    context_settings=CONTEXT_SETTINGS,
    params=[
        click.Option(["--digits"], type=click.IntRange(min=2), required=True, help="Digits to analyze"),
        click.Option(
            ["--pretest-ratio"],
            type=click.FloatRange(min=0, min_open=True),
            help="Analyze a composite the backend reports ECM was run on to this share of its digits, as a t-level",
            callback=_check_ratio,
        ),
        click.Option(
            ["--backend"],
            type=click.Choice(get_args(BackendName)),
            help="Backend whose composites to analyze, whose pretesting is fitted apart (overrides backend in config)",
        ),
        click.Option(
            ["--max-job-duration"],
            type=click.FloatRange(min=0, min_open=True),
            callback=require_finite,
            help=(
                "Seconds a job may take before it is given more CPUs (overrides max_job_duration in config, which "
                f"defaults to {DEFAULT_TARGET_DURATION:.0f}s, as factortool's)"
            ),
        ),
        *config_options(None),
    ],
)


def parse_arguments(args: Sequence[str] | None = None) -> Arguments:
    """Parse the analyzer's command-line arguments, exiting if they are invalid or the help was asked for.

    Returns:
        Arguments: The parsed arguments.
    """
    return parse_command(COMMAND, Arguments, args)


def _ineligible_reason(method: str, config: Config) -> str:
    """Describe why an ineligible final factoring method won't be used.

    SIQS is always eligible.

    Returns:
        str: A short description of the reason.
    """
    enabled, setting, min_digits = {
        "nfs_cado": (config.use_nfs_cado, "use_nfs_cado", NFS_CADO_MIN_DIGITS),
        "nfs_yafu": (config.use_nfs_yafu, "use_nfs_yafu", NFS_YAFU_MIN_DIGITS),
    }[method]

    if not enabled:
        return f"{setting} is disabled"

    return f"below minimum of {min_digits} digits"


def _format_cost(estimate: Estimate | None) -> tuple[str, str]:
    """Format a cost and where it comes from, for a table.

    Returns:
        tuple[str, str]: The cost, and its source: the runs near the size it is estimated from, or none.
    """
    if estimate is None:
        return f"{'N/A':>11}", "none"

    return f"{_format_seconds(estimate.cost):>10}s", format_count(estimate.runs, "run")


def _format_seconds(seconds: float) -> str:
    """Format a time in seconds with three decimals, or fewer significant digits once it would be too wide.

    Returns:
        str: The time, without its unit.
    """
    return f"{seconds:0.3f}" if seconds < WIDE_SECONDS else f"{seconds:0.3g}"


def _format_range(estimate: Estimate | None) -> str:
    """Format the range a single run's cost lies in, for a table.

    Returns:
        str: The range, or a dash if it isn't known.
    """
    if estimate is None or estimate.run_range is None:
        return "-"

    low, high = estimate.run_range

    return f"{_format_seconds(low)}s-{_format_seconds(high)}s"


def _stage_name(stage: int) -> str:
    """Name a stage for a table.

    Returns:
        str: The name.
    """
    info = STAGES[stage]

    if info.level is None:
        return STAGE_NAMES[info.method]

    curves, b1 = ECM_CURVES[info.level]

    return f"ECM t{info.level} ({curves} x B1={b1})"


def _print_stages(report: Report, composite: str) -> None:
    """Print each stage's cost and chance, and whether it is run."""
    print(f"Steps, for a {composite} whose earlier steps found nothing:")
    print(f"  {'Step':<28}  {'Cost':>11}  {'Runs near':<10}  {'P(factor)':>9}  Decision")

    for stage in report.stages:
        cost, source = _format_cost(stage.estimate)
        decision = "skip" if not stage.run else "run" if stage.estimate is not None else "run (built-in policy)"
        print(f"  {_stage_name(stage.stage):<28}  {cost}  {source:<10}  {stage.chance * 100:8.3f}%  {decision}")


def _print_final_methods(  # ruff: ignore[too-many-arguments] (The report, and what production explores)
    model: FactoringModel,
    report: Report,
    digits: int,
    config: Config,
    exploration: Exploration | None,
    *,
    pretested: bool,
) -> None:
    """Print each final factoring method's cost, the threads it runs on and how long it takes, and whether it is used.

    A method with no cost near the size is shown with the threads its job would need all the same, as one with no runs
    at all needs every CPU above DEFAULT_NFS_DIGITS. YAFU's own cost in yafu mode is left out for a composite with a
    reported pretest, as it is fitted to every run of YAFU, while YAFU skips the ECM a reported pretest covers.
    """
    eligible = model.eligible_final_methods(digits)

    print("Final factoring methods:")
    print(
        f"  {'Method':<8}  {'Cost':>11}  {'Runs near':<10}  {'One run (95%)':<23}  {'Threads':>7}  {'Time':>11}  Status"
    )

    for method, method_name in FINAL_METHOD_NAMES.items():
        estimate = model.final_estimate(method, digits) if method in eligible else None
        cost, source = _format_cost(estimate)
        wall = f"{'-':>11}" if estimate is None else f"{_format_seconds(estimate.wall_time):>10}s"
        threads = (
            "-"
            if method not in eligible
            else str(estimate.threads if estimate is not None else model.job_threads([(method, digits)]))
        )

        if method not in eligible:
            status = f"not used ({_ineligible_reason(method, config)})"
        elif exploration is not None and exploration.sample.level is None and method == exploration.method:
            status = f"explored ({exploration.reason})"
        elif method == report.final.final_method:
            status = "selected"
        else:
            status = "eligible"

        print(
            f"  {method_name:<8}  {cost}  {source:<10}  {_format_range(estimate):<23}  {threads:>7}  {wall}  {status}"
        )

    print(
        f"A final method runs on the fewest threads, of {config.max_threads}, on which it is estimated to take at most "
        f"{config.job_limit:.0f}s, its cost the CPU time it holds them for."
    )

    if not pretested and (yafu := model.final_estimate("yafu", digits)) is not None:
        print()
        print(
            f"YAFU's factor() in yafu mode, from production runs: {_format_seconds(yafu.cost)}s "
            f"({_format_range(yafu)}) on {format_count(yafu.threads, 'thread')}, taking "
            f"{_format_seconds(yafu.wall_time)}s"
        )


def _print_exploration(explorer: Explorer | None, exploration: Exploration | None, config: Config) -> None:
    """Print what production explores at the size, and why, or why it explores nothing."""
    if explorer is None:
        print("Production explores nothing, as explore_share is 0 or the factoring mode is yafu.")
        return

    if exploration is not None:
        where = (
            "on a composite that has had the levels chosen"
            if exploration.sample.level is not None
            else "in place of the method selected"
        )
        print(
            f"Production explores {exploration.name} at this size {where} ({exploration.reason}), within "
            f"{config.explore_share:.0%} of a batch's expected CPU time."
        )
        return

    if not (labels := explorer.lacking()[1]):
        print("Production explores nothing at this size, as its expected cost is known closely enough.")
    else:
        print(
            f"Production explores nothing at this size: what is uncertain there ({', '.join(labels)}) is measured as "
            "production runs it, or by tune."
        )


def _print_model(  # ruff: ignore[too-many-arguments] (The report and how it was made)
    model: FactoringModel, report: Report, digits: int, backend: str, composite: str, *, theoretical: bool
) -> None:
    """Print the expected cost, and what the chances were fitted from."""
    if report.cost is None:
        uncosted = next((x.stage for x in report.stages if x.run and x.estimate is None), None)

        if model.final_estimate(model.final_order(digits)[0], digits) is None:
            reason = "No final method has a cost near this size"
        elif uncosted is None:
            reason = "A cofactor its steps may leave has no final method's cost near its size"
        else:
            reason = f"{_stage_name(uncosted)} has no cost near this size"

        print(f"{reason}, so the built-in policy decides the steps.")
    else:
        print(f"Expected cost of completing a {composite}: {report.cost:0.3f}s of a CPU")

        if untuned := sum(1 for stage in report.stages if stage.run and stage.estimate is None):
            print(
                f"It leaves out {format_count(untuned, 'step')} the built-in policy runs with no cost near this size."
            )

    print()

    if theoretical:
        print("Chances are from theory alone, as theoretical_chances is set.")
        return

    weights = ", ".join(
        f"{depth} {weight * 100:0.1f}%"
        for depth, weight in zip(DEPTHS, cast("list[float]", model.weights.tolist()), strict=True)
        if weight >= MIN_SHOWN_WEIGHT
    )
    print(f"Pretesting elsewhere, fitted to {backend}'s composites: {weights}")
    print(f"Efficiency of ECM's curves over theory, fitted to tuning runs: {model.efficiency.pooled:0.3f}")


def _load_model(config: Config, backend: str) -> tuple[FactoringModel, TuningRuns] | None:
    """Build the model from the state database for a backend's composites, reading the database without changing it.

    Returns:
        tuple[FactoringModel, TuningRuns] | None: The model, and what tuning's runs show beyond their costs, or None if
            there is no state database.
    """
    if not config.database_path.exists():
        return None

    try:
        database = StateDatabase(config.database_path, read_only=True)
    except UnusableDatabaseError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.INVALID_INPUT)

    try:
        versions = latest_versions(database, cpu_model())
        model = FactoringModel.load(config, database, versions, backend, job_limit=config.job_limit)

        return model, load_tuning(database, versions)
    except OSError as e:
        logger.error("Unable to read the runs in {}: {}", config.state_path, e)
        sys.exit(ExitStatus.INVALID_INPUT)
    except ValueError as e:
        # Numpy's LinAlgError among them, from fitting runs that don't fit.
        logger.error("Unable to fit the costs of the runs in {}: {}", config.state_path, e)
        sys.exit(ExitStatus.INVALID_INPUT)
    finally:
        database.close()


def main() -> None:
    """Report how factortool chooses the steps for a composite of a given size."""
    args = parse_arguments()

    setup_logger(args.log_level)

    # The backend is only analyzed, not contacted, so it is given apart from the configuration, which would otherwise
    # require its settings.
    config = load_config(args.config_path, log_level=args.log_level, max_job_duration=args.max_job_duration)
    backend = args.backend or config.backend

    setup_logger(config.log_level)

    loaded = _load_model(config, backend)

    if loaded is None or not loaded[0].has_costs(args.digits):
        logger.error("No tuning or production runs near {} digits.", args.digits)
        sys.exit(NO_DATA_EXIT_STATUS)

    model, tuning = loaded
    explorer = explorer_for(model, config, [args.digits], tuning)
    exploration = None if explorer is None else explorer.explain(args.digits)

    t_level = None if args.pretest_ratio is None else args.pretest_ratio * args.digits
    report = model.report(args.digits, t_level)
    pretested = "" if t_level is None else f", reported pretested to t{t_level:0.1f}"

    print(f"Factoring a {args.digits}-digit composite from {backend}{pretested}:")
    print()
    composite = "fresh composite" if t_level is None else "composite pretested as reported"
    _print_stages(report, composite)
    print()
    _print_final_methods(model, report, args.digits, config, exploration, pretested=t_level is not None)
    _print_exploration(explorer, exploration, config)
    print()
    _print_model(model, report, args.digits, backend, composite, theoretical=config.theoretical_chances)
