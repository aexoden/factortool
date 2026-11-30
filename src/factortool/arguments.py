# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Command-line argument parsing shared by the utilities."""

from __future__ import annotations

import math
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, get_args, override

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

import click

from factortool.exit_status import ExitStatus
from factortool.util import LogLevel

# Settings shared by every command: -h as well as --help, and the defaults shown in the help.
CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"], "show_default": True}


@dataclass(frozen=True, kw_only=True)
class ConfigArguments:
    """Arguments of a utility that reads the configuration file, with options that override its settings.

    The defaults are given by the options, so that the help can show them.
    """

    config_path: Path
    log_level: LogLevel | None
    max_threads: int | None


def config_options(max_threads_help: str | None) -> list[click.Parameter]:
    """Create the options that set ConfigArguments.

    Args:
        max_threads_help: The help for --max-threads, or None to leave the option out, for a utility that chooses its
            own thread counts.

    Returns:
        list[click.Parameter]: The options, in the order the help lists them.
    """
    options: list[click.Parameter] = [
        click.Option(
            ["--config-path"],
            type=click.Path(dir_okay=False, path_type=Path),
            default=Path("config.json"),
            help="Path to the configuration file",
        ),
        # Log levels are accepted in any case, as the configuration file does.
        click.Option(
            ["--log-level"],
            type=click.Choice(get_args(LogLevel), case_sensitive=False),
            # Click would list the levels in lowercase, unlike the configuration file.
            metavar=f"[{'|'.join(get_args(LogLevel))}]",
            help="Minimum level of log messages to show (overrides log_level in config)",
        ),
    ]

    if max_threads_help is not None:
        options.append(click.Option(["--max-threads"], type=click.IntRange(min=1), help=max_threads_help))

    return options


class CommaSeparated[T](click.ParamType[tuple[T, ...], str]):
    """A list of values separated by commas, each converted by another type, such as `1,2,4` for integers."""

    def __init__(self, item_type: click.ParamType[T, str]) -> None:
        """Initialize the type for lists of values of the given type."""
        self.item_type: click.ParamType[T, str] = item_type
        self.name: str = f"{item_type.name} list"

    @override
    def convert(
        self, value: str | tuple[T, ...], param: click.Parameter | None, ctx: click.Context | None
    ) -> tuple[T, ...]:
        """Convert a string of comma-separated values. A value already converted, as click may pass, is kept.

        Returns:
            tuple[T, ...]: The converted values, in the order given, without duplicates.
        """
        if isinstance(value, tuple):
            return value

        items = [item.strip() for item in value.split(",")]

        if any(not item for item in items):
            self.fail(f"{value!r} is not a list of values separated by commas.", param, ctx)

        return tuple(dict.fromkeys(self.item_type.convert(item, param, ctx) for item in items))

    @override
    def get_metavar(self, param: click.Parameter, ctx: click.Context) -> str:
        """Describe the values as the item type would, followed by a note that several may be given.

        Returns:
            str: The metavar for the help.
        """
        item = self.item_type.get_metavar(param, ctx) or self.item_type.name.upper()

        return f"{item}[,...]"


def require_finite(context: click.Context, param: click.Parameter, value: float | None) -> float | None:
    """Reject an infinite or NaN value of a floating-point option, which its range does not exclude.

    Returns:
        float | None: The value, unchanged.

    Raises:
        click.BadParameter: If the value is not finite.
    """
    if value is not None and not math.isfinite(value):
        msg = f"{value} is not a finite number."
        raise click.BadParameter(msg, ctx=context, param=param)

    return value


def parse_command[T](command: click.Command, arguments: Callable[..., T], args: Sequence[str] | None = None) -> T:
    """Parse command-line arguments with a command whose parameters are the arguments' fields.

    The help and the version are shown on request, and exit with status 0. Invalid usage is reported and exits with
    the status for invalid input. An option spelled with underscores, as earlier versions did, is reported with its
    current spelling.

    Args:
        command: The command that parses the arguments.
        arguments: Creates the arguments, given each parameter of the command as a keyword argument.
        args: The arguments to parse, defaulting to those the program was given.

    Returns:
        T: The parsed arguments.
    """
    try:
        with command.make_context(command.name, list(sys.argv[1:] if args is None else args)) as context:
            return arguments(**context.params)
    except click.exceptions.Exit as e:
        sys.exit(e.exit_code)
    except click.NoSuchOption as e:
        _renamed_option_error(command, e).show()
        sys.exit(ExitStatus.INVALID_INPUT)
    except click.ClickException as e:
        e.show()
        sys.exit(ExitStatus.INVALID_INPUT)


def _renamed_option_error(command: click.Command, error: click.NoSuchOption) -> click.NoSuchOption:
    """Name the current spelling of an option given with underscores, rather than click's less certain suggestions.

    Returns:
        click.NoSuchOption: The error to report.
    """
    renamed = error.option_name.replace("_", "-")
    options = {name for param in command.params for name in (*param.opts, *param.secondary_opts)}

    if renamed == error.option_name or renamed not in options:
        return error

    return click.NoSuchOption(
        error.option_name, f"No such option '{error.option_name}'. Use '{renamed}' instead.", ctx=error.ctx
    )
