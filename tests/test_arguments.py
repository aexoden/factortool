# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the command-line argument parsing shared by the utilities."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

import click
import pytest

from factortool.arguments import CONTEXT_SETTINGS, ConfigArguments, config_options, parse_command
from factortool.exit_status import ExitStatus

COMMAND = click.Command(
    "utility", help="A utility for testing.", context_settings=CONTEXT_SETTINGS, params=config_options("Threads")
)


def parse(args: Sequence[str]) -> ConfigArguments:
    """Parse arguments with the shared options alone.

    Returns:
        ConfigArguments: The parsed arguments.
    """
    return parse_command(COMMAND, ConfigArguments, args)


def test_the_shared_options_have_defaults_that_leave_the_configuration_alone() -> None:
    """Test that, without options, the default configuration file is read and none of its settings are overridden."""
    assert parse([]) == ConfigArguments(config_path=Path("config.json"), log_level=None, max_threads=None)


@pytest.mark.parametrize(
    ("argument", "expected"), [(["--log-level", "debug"], "DEBUG"), (["--log-level", "Info"], "INFO")]
)
def test_a_log_level_is_accepted_in_any_case(argument: list[str], expected: str) -> None:
    """Test that the log level option accepts a level in any case, giving it as the configuration names it."""
    assert parse(argument).log_level == expected


def test_the_shared_options_are_parsed() -> None:
    """Test that the configuration path and thread count are taken from their options."""
    args = parse(["--config-path", "other.json", "--max-threads", "8"])

    assert (args.config_path, args.max_threads) == (Path("other.json"), 8)


@pytest.mark.parametrize(
    "arguments",
    [["--log-level", "verbose"], ["--max-threads", "many"], ["--no-such-option"], ["extra"]],
    ids=["unknown-level", "not-a-number", "unknown-option", "positional"],
)
def test_invalid_usage_is_reported_and_exits_as_invalid_input(
    capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    """Test that arguments the parser rejects are reported, with the usage for these, and exit as invalid input."""
    with pytest.raises(SystemExit) as raised:
        _ = parse(arguments)

    assert raised.value.code == ExitStatus.INVALID_INPUT

    err = capsys.readouterr().err

    assert err.startswith("Usage: utility [OPTIONS]")
    assert "Error: " in err


@pytest.mark.parametrize("option", ["-h", "--help"])
def test_the_help_lists_the_options_and_exits_successfully(capsys: pytest.CaptureFixture[str], option: str) -> None:
    """Test that the help is shown on request, with each option, and exits with status 0."""
    with pytest.raises(SystemExit) as raised:
        _ = parse([option])

    assert raised.value.code == ExitStatus.SUCCESS

    out = capsys.readouterr().out

    assert "A utility for testing." in out
    assert all(name in out for name in ("--config-path", "--log-level", "--max-threads"))
    assert "[TRACE|DEBUG|INFO|SUCCESS|WARNING|ERROR|CRITICAL]" in out
    assert "config.json" in out


def test_a_shared_option_spelled_with_underscores_is_rejected_with_its_new_spelling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that every utility names the current spelling of an option given with underscores, even with a value."""
    with pytest.raises(SystemExit) as raised:
        _ = parse(["--config_path=other.json"])

    assert raised.value.code == ExitStatus.INVALID_INPUT
    assert "No such option '--config_path'. Use '--config-path' instead." in capsys.readouterr().err
