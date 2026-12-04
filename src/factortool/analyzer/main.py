# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""Utility for analyzing factorization statistics."""

from __future__ import annotations

import sys

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

import click

from loguru import logger

from factortool.arguments import CONTEXT_SETTINGS, config_options, parse_command
from factortool.config import Config, load_config
from factortool.constants import (
    ECM_MIN_LEVEL,
    FINAL_METHOD_NAMES,
    JOB_THREADS,
    NFS_CADO_MIN_DIGITS,
    NFS_YAFU_MIN_DIGITS,
)
from factortool.exit_status import ExitStatus
from factortool.stats import ECMCutoffs, FactoringStats, InvalidStatsError
from factortool.util import LogLevel, setup_logger

# Like grep finding no match, there being no data to analyze is reported apart from an error.
NO_DATA_EXIT_STATUS = 1


@dataclass(frozen=True, kw_only=True)
class Arguments:
    """Arguments of the analyzer."""

    config_path: Path
    log_level: LogLevel | None
    digits: int
    threads: int


COMMAND = click.Command(
    "analyzer",
    help="Utility for analyzing statistics gathered by factortool.",
    context_settings=CONTEXT_SETTINGS,
    params=[
        click.Option(["--digits"], type=click.IntRange(min=1), required=True, help="Digits to analyze"),
        click.Option(
            ["--threads"],
            type=click.IntRange(min=1),
            default=JOB_THREADS,
            help="Analyze statistics gathered with this many threads, which factortool decides from by default",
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

    Returns:
        str: A short description of the reason.
    """
    if method == "siqs":
        return f"above max_siqs_digits of {config.max_siqs_digits}"

    enabled, setting, min_digits = {
        "nfs_cado": (config.use_nfs_cado, "use_nfs_cado", NFS_CADO_MIN_DIGITS),
        "nfs_yafu": (config.use_nfs_yafu, "use_nfs_yafu", NFS_YAFU_MIN_DIGITS),
    }[method]

    if not enabled:
        return f"{setting} is disabled"

    return f"below minimum of {min_digits} digits"


def _format_time(seconds: float | None) -> str:
    """Format a time for a table column, or as unavailable if there is none.

    Returns:
        str: The formatted time.
    """
    return f"{seconds:7.3f}s" if seconds is not None else f"{'N/A':>8}"


def _print_ecm_table(
    stats: FactoringStats, digits: int, threads: int, final_methods: Sequence[str], cutoffs: ECMCutoffs
) -> None:
    """Print the estimated average times from stopping ECM after each level with data.

    The estimates run until a number first splits, so they leave out the work on any composite cofactor.
    """
    levels = stats.get_ecm_levels(digits, threads)

    # A level of zero is doing no ECM at all. The cutoffs are shown even without data, as they may be beyond it.
    shown_levels = {0, *levels, cutoffs.target}

    if cutoffs.optimal is not None:
        shown_levels.add(cutoffs.optimal)

    print("Stopping ECM after doing the given level averages:")
    print(f"  {'Lvl':>4}  {'Runs':>8}  {'ECM time':>8}  {'P(fact)':>8}  {'From ECM':>8}  {'Overall':>8}")

    previous_level = 0

    for ecm_level in sorted(shown_levels):
        # There can be gaps, as cofactors start ECM at whichever level found them.
        if ecm_level > max(previous_level + 1, ECM_MIN_LEVEL):
            print(f"  {'...':>4}")

        previous_level = ecm_level

        ecm = stats.get_ecm_stats(digits, ecm_level, threads)
        _, ecm_average_time = stats.get_ecm_average_time(digits, ecm_level, threads, final_methods)
        _, average_time = stats.get_average_time(digits, ecm_level, threads, final_methods)

        markers: list[str] = []

        if ecm_level == cutoffs.optimal:
            markers.append("optimal")

        if ecm_level == cutoffs.target:
            markers.append("current")

        marker_str = f"  <- {', '.join(markers)}" if markers else ""

        if ecm_level == 0:
            ecm_str = f"{'none':>4}  {'-':>8}  {'-':>8}  {'-':>8}"
        elif ecm is None:
            ecm_str = f"{ecm_level:4}  {0:8}  {'-':>8}  {'-':>8}"
        else:
            ecm_str = f"{ecm_level:4}  {ecm.run_count:8}  {_format_time(ecm.average_time)}  {ecm.p_factor * 100:7.3f}%"

        print(f"  {ecm_str}  {_format_time(ecm_average_time)}  {_format_time(average_time)}{marker_str}")

    print()
    print("The From ECM and Overall times, and the cutoffs, run until the number first splits. They leave out any")
    print("composite cofactor still to factor, unlike YAFU's times, which are complete factorizations.")

    if levels and levels[0] > ECM_MIN_LEVEL:
        print()
        print(f"There is no ECM data below level {levels[0]}. The From ECM times assume the levels before it are done.")
        print("The Overall times can't be estimated without data for those levels.")


def _print_probability_stats(stats: FactoringStats, digits: int) -> None:
    """Print the statistics for trial factoring, rho and P-1, which always run single-threaded."""
    for method, method_name in (("tf", "trial factoring"), ("rho", "rho"), ("pm1", "P-1")):
        if (method_stats := stats.get_probability_stats(digits, method, 1)) is None:
            print(f"No {method_name} data present for {digits} digits.")
        else:
            print(
                f"Average time for {method_stats.run_count} {method_name} runs with a"
                f" {method_stats.p_factor * 100:0.3f}% success rate is {method_stats.average_time:0.3f}s"
            )


def _print_final_methods(
    stats: FactoringStats, digits: int, threads: int, config: Config, final_methods: Sequence[str]
) -> None:
    """Print each final factoring method's statistics and whether it is used."""
    selected_method = stats.get_final_method(digits, threads, final_methods)

    print("Final factoring methods:")
    print(f"  {'Method':<8}  {'Runs':>8}  {'Avg time':>9}  Status")

    for method, method_name in FINAL_METHOD_NAMES.items():
        final_count, final_time = stats.get_final_stats(method, digits, threads)
        final_time_str = f"{final_time:8.3f}s" if final_time is not None else f"{'N/A':>9}"

        if method == selected_method:
            status = "selected" if final_time is not None else "selected (to collect data)"
        elif method in final_methods:
            status = "eligible"
        else:
            status = f"not used ({_ineligible_reason(method, config)})"

        print(f"  {method_name:<8}  {final_count:8}  {final_time_str}  {status}")


def _print_ecm_cutoffs(cutoffs: ECMCutoffs) -> None:
    """Print the optimal ECM cutoff and the one currently in use."""
    optimal_ecm_level, current_ecm_level = cutoffs

    if optimal_ecm_level is None:
        print("Optimal ECM cutoff: N/A (insufficient data)")
    else:
        print(f"Optimal ECM cutoff: {optimal_ecm_level or 'none'}")

    if optimal_ecm_level is None:
        extra_text = " (initial estimate; insufficient data)"
    elif current_ecm_level > optimal_ecm_level:
        extra_text = " (extended to gather data)"
    else:
        extra_text = ""

    print(f"Current ECM cutoff: {current_ecm_level or 'none'}{extra_text}")


def main() -> None:
    """Analyze factorization statistics."""
    args = parse_arguments()

    setup_logger(args.log_level)

    config = load_config(args.config_path, log_level=args.log_level)

    setup_logger(config.log_level)

    try:
        stats = FactoringStats(config.stats_path, read_only=True)
    except InvalidStatsError as e:
        logger.error("{}", e)
        sys.exit(ExitStatus.INVALID_INPUT)

    _print_probability_stats(stats, args.digits)

    print()

    final_methods = config.final_methods.for_digits(args.digits)
    yafu_count, yafu_time = stats.get_yafu_stats(args.digits, args.threads)

    if yafu_count == 0 and all(
        stats.get_final_stats(method, args.digits, args.threads)[0] == 0 for method in FINAL_METHOD_NAMES
    ):
        logger.error("No YAFU, SIQS or NFS data present for this digit count.")
        sys.exit(NO_DATA_EXIT_STATUS)

    print(f"ECM Crossover Analysis for {args.digits} digits:")
    print()

    _print_final_methods(stats, args.digits, args.threads, config, final_methods)

    print()

    if yafu_time is not None:
        print(f"Average time for YAFU (direct) is {yafu_time:0.3f}s")
        print()

    cutoffs = stats.get_ecm_cutoffs(args.digits, args.threads, final_methods)

    _print_ecm_table(stats, args.digits, args.threads, final_methods, cutoffs)

    print()

    _print_ecm_cutoffs(cutoffs)
