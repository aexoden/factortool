# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the CLI of factortool."""

from __future__ import annotations

import contextlib
import json
import signal
import sys
import threading
import time

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, call

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Mapping, Sequence
    from pathlib import Path

    from factortool.backends.base import Backend
    from factortool.config import Config
    from factortool.refresh import ModelRefresher
    from factortool.tune.planner import Assessment

import pytest

from loguru import logger

from factortool.__about__ import __version__
from factortool.backends.base import FetchCriteria
from factortool.batch import (
    BATCH_MAX_GROWTH,
    BatchController,
    BatchKey,
    BatchMeasurement,
    load_measurements,
    save_measurements,
)
from factortool.chances import Pm1Method
from factortool.cli.main import (
    COMMAND,
    Cleanup,
    Refills,
    Session,
    acquire_numbers,
    continuous_fetch_full,
    continuous_fetch_size,
    fetch_size,
    fit_seeded_batch,
    get_sizing_duration,
    get_time_limits,
    load_model,
    main,
    parse_arguments,
    report_summary,
    report_unfinished,
    start_backend,
    validate_arguments,
    warn_if_assignments_may_expire,
)
from factortool.constants import MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.database import DatabaseError, StateDatabase
from factortool.engine import EngineStatus, FactorEngine, Refill, TimeLimits
from factortool.exit_status import ExitStatus
from factortool.explore import Explorer, assess_sizes
from factortool.http import PermanentHttpError
from factortool.interrupt import Interrupted, InterruptState
from factortool.live import LiveState
from factortool.lock import lock_directories
from factortool.model import Decision, FactoringModel
from factortool.number import Number
from factortool.progress import CompositeProgress
from factortool.runs import RunLog, SessionInfo, start_session
from factortool.tools import CadoNfsError, ToolError, ToolFailure, YafuBuild, YafuError, tool_failures
from factortool.util import WORK_DIR_MARKER

from .helpers import fake_time, make_config, make_model, make_number, state_database

# The stage that runs trial factoring.
TF = 0

CRITERIA = FetchCriteria(count=3, min_digits=1, max_digits=100)

# Composite, so Number does not treat them as already factored.
CARRIED_OVER = [100, 102]
FETCHED = [104, 106, 108]


# Every run asks YAFU for its version and rho's polynomials, which the stand-in for YAFU can't give.
@pytest.fixture(autouse=True)  # ruff: ignore[pytest-fixture-autouse] (See the comment above)
def _no_yafu_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave YAFU's build unknown rather than run the stand-in for YAFU to ask it."""
    monkeypatch.setattr("factortool.cli.main.probe_yafu", Mock(return_value=YafuBuild()), raising=True)


def write_config(tmp_path: Path, **overrides: object) -> None:
    """Write a configuration file whose tools are present, with any executable standing in for YAFU."""
    config = {"backend": "factordb", "max_threads": 1, "yafu_path": sys.executable, **overrides}
    _ = (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")


class FakeBackend:
    """A backend that records requests, assigning work unless told otherwise."""

    assignment_lifetime: float = 3600.0

    def __init__(
        self,
        *,
        assigns_work: bool = True,
        accepts_partial_results: bool = True,
        resumed: Collection[int] = (),
        fetched: Sequence[int] = FETCHED,
    ) -> None:
        """Initialize the fake backend, which resumes the given composites and fetches from the others given."""
        self.assigns_work: bool = assigns_work
        self.fetched: Sequence[int] = fetched
        self.accepts_partial_results: bool = accepts_partial_results
        self.resumed: Collection[int] = resumed
        self.requested: list[int] = []
        self.criteria: list[FetchCriteria] = []
        self.submitted: list[int] = []
        self.submissions_refused: bool = False
        self.sending: bool = True
        self.retried: int = 0
        self.models: list[FactoringModel] = []

    def resume(self) -> set[Number]:
        """Hand back the composites this backend resumes.

        Returns:
            set[Number]: The resumed composites.
        """
        return {make_number(n) for n in self.resumed}

    def fetch(self, criteria: FetchCriteria) -> set[Number]:
        """Record the request and hand back the canned composites.

        Returns:
            set[Number]: The composites this backend always returns.
        """
        self.requested.append(criteria.count)
        self.criteria.append(criteria)
        config = make_config()
        model = make_model()
        fetched = [n for n in self.fetched if n not in criteria.exclude]

        return {Number(n, config, model, None) for n in fetched[: criteria.count]}

    def submit(self, numbers: Collection[Number]) -> None:
        """Record a factorization instead of reporting it anywhere."""
        self.submitted.extend(x.n for x in numbers)

    def retry_set_aside(self) -> None:
        """Count a request to retry the results set aside, of which there are none."""
        self.retried += 1

    def use_model(self, model: FactoringModel) -> None:
        """Record the model the numbers fetched from now on are to use."""
        self.models.append(model)

    def checkpoint(self, number: Number) -> None:
        """Ignore the progress made on a number."""

    def drop(self, number: Number) -> None:
        """Ignore a number given up."""

    def get_successful_submission_count(self) -> int:
        """Report how many factorizations were handed over.

        Returns:
            int: The number of submissions recorded.
        """
        return len(self.submitted)

    def close(self) -> None:
        """Close the fake backend, doing nothing."""


def factoring(outcome: EngineStatus | Exception = EngineStatus.SUCCESS) -> Mock:
    """Stand in for an engine run that trial factors every number before ending with the given outcome.

    Returns:
        Mock: A replacement for FactorEngine.run.
    """

    def run(numbers: Collection[Number], _limits: TimeLimits) -> EngineStatus:
        for number in numbers:
            assert number.factor_stage(TF) is None

        if isinstance(outcome, Exception):
            raise outcome

        return outcome

    return Mock(side_effect=run)


def test_a_normal_run_tops_the_batch_back_up() -> None:
    """Test that retained work counts toward the batch, and the rest is fetched leaving it out, as it is held."""
    backend = FakeBackend(resumed=CARRIED_OVER)

    numbers = acquire_numbers(backend, CRITERIA)

    assert backend.requested == [1]
    assert backend.criteria[0].exclude == frozenset(CARRIED_OVER)
    assert sorted(x.n for x in numbers) == sorted([*CARRIED_OVER, FETCHED[0]])


def test_no_new_work_works_only_what_is_already_assigned() -> None:
    """Test that the no new work option only uses already assigned work."""
    backend = FakeBackend(resumed=CARRIED_OVER)

    numbers = acquire_numbers(backend, CRITERIA, fetch=False)

    assert backend.requested == []
    assert sorted(x.n for x in numbers) == CARRIED_OVER


def test_no_new_work_with_nothing_carried_over_finds_no_work() -> None:
    """Test that the no new work option finds no work when nothing is retained."""
    backend = FakeBackend()

    numbers = acquire_numbers(backend, CRITERIA, fetch=False)

    assert backend.requested == []
    assert numbers == set()


def test_an_early_exit_reports_partial_progress_without_an_assignment() -> None:
    """Test that an early exit reports partial progress for a backend that does not assign work."""
    backend = FakeBackend(assigns_work=False)
    model = make_model()

    partially_factored = Number(200, make_config(), model, backend)
    partially_factored.prime_factors = [2, 2]
    partially_factored.composite_factors = [50]
    untouched = Number(300, make_config(), model, backend)

    report_unfinished(backend, [partially_factored, untouched])

    assert backend.submitted == [200]


def make_unfinished(monkeypatch: pytest.MonkeyPatch, expires_at: float | None) -> tuple[list[Number], Mock]:
    """Build a finished, a partially factored and an untouched number sharing an assignment expiry.

    Returns:
        tuple[list[Number], Mock]: All three numbers, and the mock recording the partially factored one's reports.
    """
    done = make_number(100)
    done.prime_factors = [2, 2, 5, 5]
    done.composite_factors = []

    # A method can return a composite cofactor without the engine reporting anything other than success.
    partially_factored = make_number(200)
    partially_factored.prime_factors = [2]
    partially_factored.composite_factors = [100]
    report_partial = Mock()
    monkeypatch.setattr(partially_factored, "report_partial", report_partial)

    numbers = [done, partially_factored, make_number(300)]

    for number in numbers:
        number.expires_at = expires_at

    return numbers, report_partial


@pytest.mark.parametrize("accepts_partial_results", [True, False])
def test_unfinished_work_whose_assignment_is_held_is_left_to_the_backend(
    monkeypatch: pytest.MonkeyPatch, *, accepts_partial_results: bool
) -> None:
    """Test that a partial factorization is neither reported nor discarded while its assignment is held."""
    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    backend = FakeBackend(accepts_partial_results=accepts_partial_results)
    numbers, report_partial = make_unfinished(monkeypatch, time.time() + 3600.0)

    report_unfinished(backend, numbers)

    report_partial.assert_not_called()
    warning.assert_not_called()


def test_a_partial_result_the_backend_does_not_want_is_discarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a partial factorization is not reported once its assignment has expired, if the backend refuses it."""
    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    backend = FakeBackend(accepts_partial_results=False)
    numbers, report_partial = make_unfinished(monkeypatch, time.time() - 1.0)

    report_unfinished(backend, numbers)

    report_partial.assert_not_called()
    assert [call.args[1] for call in warning.call_args_list] == ["200 <3>"]


def test_a_partial_result_whose_assignment_expired_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a backend accepting partial factorizations is sent one that can no longer be completed."""
    backend = FakeBackend(accepts_partial_results=True)
    numbers, report_partial = make_unfinished(monkeypatch, time.time() - 1.0)

    report_unfinished(backend, numbers)

    report_partial.assert_called_once_with()


def test_no_new_work_is_rejected_by_a_backend_that_assigns_nothing() -> None:
    """Test that the no new work option is refused on FactorDB, where it could only ever find no work."""
    args = parse_arguments(["--no-new-work"])

    with pytest.raises(SystemExit) as error:
        validate_arguments(args, "factordb")

    assert error.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize(
    "arguments",
    [["--skip-count", "0"], ["--max-digits", "80", "--skip-count", "1"], ["--max-digits", "80", "--sequential"]],
    ids=["unbounded", "skipping", "sequential"],
)
def test_mersenne_ca_rejects_unbounded_skipping_or_sequential_requests(arguments: list[str]) -> None:
    """Test that mersenne.ca work must have a maximum size, and cannot be chosen by order, as it assigns the work."""
    args = parse_arguments(arguments)

    with pytest.raises(SystemExit) as error:
        validate_arguments(args, "mersenne_ca")

    assert error.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize(
    "arguments",
    [
        ["--min-digits", "0"],
        ["--min-digits", "-3"],
        ["--max-digits", "-1"],
        ["--batch-size", "-1"],
        ["--skip-count", "-1"],
        ["--target-duration", "0"],
        ["--target-duration", "-600"],
        ["--target-duration", "nan"],
        ["--target-duration", "inf"],
        ["--time-limit", "-1"],
        ["--time-limit", "nan"],
        ["--hard-time-limit", "-1"],
        ["--hard-time-limit", "inf"],
        ["--max-threads", "0"],
    ],
)
def test_out_of_range_arguments_are_rejected(capsys: pytest.CaptureFixture[str], arguments: list[str]) -> None:
    """Test that arguments no run could honor are refused by the parser, naming the option."""
    with pytest.raises(SystemExit) as error:
        _ = parse_arguments(arguments)

    assert error.value.code == ExitStatus.INVALID_INPUT
    assert f"Invalid value for '{arguments[0]}'" in capsys.readouterr().err


def test_the_help_shows_the_range_of_each_option(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the help gives the values each ranged option accepts."""
    with pytest.raises(SystemExit) as raised:
        _ = parse_arguments(["--help"])

    assert raised.value.code == ExitStatus.SUCCESS

    out = capsys.readouterr().out

    assert "x>=1" in out
    assert "x>0" in out


def test_a_maximum_size_below_the_minimum_is_rejected() -> None:
    """Test that a digit range no number could fall within is refused up front."""
    args = parse_arguments(["--min-digits", "60", "--max-digits", "50"])

    with pytest.raises(SystemExit) as error:
        validate_arguments(args, "factordb")

    assert error.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--min-digits", "1", "--max-digits", "1"],
        ["--batch-size", "5", "--skip-count", "0"],
        ["--time-limit", "0", "--hard-time-limit", "0"],
    ],
)
def test_arguments_at_the_edge_of_their_range_are_accepted(arguments: list[str]) -> None:
    """Test that the smallest usable values are not refused."""
    validate_arguments(parse_arguments(arguments), "factordb")


@pytest.mark.parametrize("arguments", [["--min-digits", "many"], ["--no-such-option"]])
def test_unparseable_arguments_exit_as_a_usage_error(arguments: list[str]) -> None:
    """Test that arguments the parser rejects exit with the same status as an invalid configuration."""
    with pytest.raises(SystemExit) as error:
        _ = parse_arguments(arguments)

    assert error.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize("option", [name for param in COMMAND.params for name in param.opts if "-" in name[2:]])
def test_an_option_spelled_with_underscores_is_rejected_with_its_new_spelling(
    capsys: pytest.CaptureFixture[str], option: str
) -> None:
    """Test that the underscore spelling of an option, as earlier versions used, is refused with a suggestion."""
    with pytest.raises(SystemExit) as error:
        _ = parse_arguments([f"--{option[2:].replace('-', '_')}", "1"])

    assert error.value.code == ExitStatus.INVALID_INPUT
    assert f"Use '{option}' instead." in capsys.readouterr().err


@pytest.mark.parametrize(
    "overrides",
    [
        {"yafu_path": "missing-yafu"},
        {"yafu_ini_path": "missing.ini"},
        {"cado_nfs_path": "missing-cado-nfs.py", "use_nfs_cado": True},
    ],
)
def test_missing_tools_end_the_run_before_the_backend_is_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: dict[str, object]
) -> None:
    """Test that a tool that isn't there is reported before work is fetched for it."""
    write_config(tmp_path, **overrides)
    create_backend = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", create_backend)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.INVALID_INPUT
    create_backend.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ("factordb", "standard", "largest", 1)),
        (
            [
                *("--backend", "mersenne_ca", "--factoring-mode", "yafu", "--job-order", "depth"),
                *("--max-threads", "8", "--max-digits", "80"),
            ],
            ("mersenne_ca", "yafu", "depth", 8),
        ),
    ],
    ids=["configured", "overridden"],
)
def test_the_options_override_the_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], expected: tuple[str, str, str, int]
) -> None:
    """Test that the backend, factoring mode, job order and thread count options override the configured settings."""
    write_config(tmp_path, gimps_login="user")
    validate_tools = Mock(side_effect=SystemExit(1))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *argv])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.validate_tools", validate_tools, raising=True)

    with pytest.raises(SystemExit):
        main()

    (config,) = cast("tuple[Config]", validate_tools.call_args.args)

    assert (config.backend, config.factoring_mode, config.job_order, config.max_threads) == expected


def test_an_invalid_override_ends_the_run_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that an override the configuration rejects ends the run before the backend is started."""
    write_config(tmp_path)
    create_backend = Mock()
    monkeypatch.chdir(tmp_path)
    # mersenne.ca also needs gimps_login, which the configuration doesn't set.
    monkeypatch.setattr(sys, "argv", ["factortool", "--backend", "mersenne_ca", "--max-digits", "80"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", create_backend)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.INVALID_INPUT
    create_backend.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], [call(None), call("WARNING")]), (["--log-level", "debug"], [call("DEBUG"), call("DEBUG")])],
    ids=["configured", "overridden"],
)
def test_the_log_level_option_overrides_the_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], expected: list[object]
) -> None:
    """Test that logging is set up before the configuration is read, then at the configured level unless overridden."""
    write_config(tmp_path, log_level="warning", yafu_path="missing-yafu")
    setup_logger = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *argv])
    monkeypatch.setattr("factortool.cli.main.setup_logger", setup_logger, raising=True)

    # The missing tool ends the run once the configuration has been read.
    with pytest.raises(SystemExit):
        main()

    assert setup_logger.call_args_list == expected


@pytest.mark.parametrize("error", [YafuError("YAFU failed"), CadoNfsError("CADO failed")])
def test_a_tool_failure_exits_with_the_tool_failure_status_after_cleaning_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: ToolError
) -> None:
    """Test that a tool failure during the run still saves state before exiting with the tool failure status."""
    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "3"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=FakeBackend(assigns_work=False)))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", factoring(error), raising=True)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.TOOL_FAILURE
    assert not (tmp_path / "state" / "stats.json").exists()
    assert batch_recorded(tmp_path)


def test_a_termination_signal_still_saves_state_before_exiting_as_interrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a run ended by SIGTERM saves its state, and exits with the interrupted status."""
    write_config(tmp_path)
    backend = FakeBackend(assigns_work=False)
    close = Mock()
    monkeypatch.setattr(backend, "close", close)
    interrupts = InterruptState()

    def run(_self: FactorEngine, numbers: Collection[Number], _limits: TimeLimits) -> EngineStatus:
        for number in numbers:
            assert number.factor_stage(TF) is None

        signal.raise_signal(signal.SIGTERM)
        time.sleep(0.5)

        return EngineStatus.SUCCESS

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "3"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", run, raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState", lambda: interrupts, raising=True)

    try:
        with pytest.raises(SystemExit) as raised:
            main()
    finally:
        interrupts.uninstall()

    assert raised.value.code == ExitStatus.INTERRUPTED
    assert not (tmp_path / "state" / "stats.json").exists()
    assert batch_recorded(tmp_path)
    close.assert_called_once()


@pytest.mark.parametrize(
    ("arguments", "assigns_work", "limits"),
    [
        (["--target-duration", "300"], False, TimeLimits(soft=600.0)),
        (["--target-duration", "300"], True, TimeLimits()),
        (["--batch-size", "3", "--target-duration", "300"], False, TimeLimits()),
        (["--time-limit", "900"], True, TimeLimits(soft=900.0)),
        (["--batch-size", "3", "--time-limit", "900"], False, TimeLimits(soft=900.0)),
        (["--time-limit", "0"], False, TimeLimits()),
        (["--hard-time-limit", "7200"], False, TimeLimits(soft=1200.0, hard=7200.0)),
        (["--hard-time-limit", "7200"], True, TimeLimits(hard=7200.0)),
        (["--time-limit", "0", "--hard-time-limit", "7200"], False, TimeLimits(hard=7200.0)),
        (["--continuous"], False, TimeLimits()),
        (["--continuous", "--time-limit", "900", "--hard-time-limit", "7200"], False, TimeLimits(900.0, 7200.0)),
    ],
    ids=[
        "automatic-batch",
        "assigned-work",
        "explicit-batch",
        "explicit-limit-on-assigned-work",
        "explicit-limit-on-explicit-batch",
        "disabled",
        "hard-limit",
        "hard-limit-on-assigned-work",
        "hard-limit-only",
        "continuous",
        "continuous-with-limits",
    ],
)
def test_the_time_limits_follow_the_arguments_and_the_backend(
    arguments: list[str], limits: TimeLimits, *, assigns_work: bool
) -> None:
    """Test that only an automatic batch of unassigned work is limited by default, and that the options override it."""
    backend = FakeBackend(assigns_work=assigns_work)

    assert get_time_limits(parse_arguments(arguments), backend) == limits


@pytest.mark.parametrize(
    ("target_duration", "assigns_work", "duration"),
    [(1801.0, True, 1800.0), (1800.0, True, 1800.0), (600.0, True, 600.0), (7200.0, False, 7200.0)],
)
def test_a_batch_of_assigned_work_is_sized_to_finish_well_before_it_expires(
    target_duration: float, duration: float, *, assigns_work: bool
) -> None:
    """Test that assigned work is sized for at most half its assignment lifetime, and other work for its target."""
    args = parse_arguments(["--target-duration", str(target_duration)])

    assert get_sizing_duration(args, FakeBackend(assigns_work=assigns_work)) == duration


@pytest.mark.parametrize(
    ("arguments", "assigns_work", "warned"),
    [
        (["--target-duration", "1801"], True, True),
        (["--target-duration", "1800"], True, False),
        (["--target-duration", "1801"], False, False),
        (["--target-duration", "1801", "--batch-size", "3"], True, False),
        (["--target-duration", "1801", "--no-new-work"], True, False),
    ],
)
def test_a_target_duration_cut_short_by_the_assignment_lifetime_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], *, assigns_work: bool, warned: bool
) -> None:
    """Test that the warning is given only when the assignment lifetime shortens an automatically sized batch."""
    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)

    controller = Mock(spec=BatchController, expected_duration=Mock(return_value=None))

    warn_if_assignments_may_expire(FakeBackend(assigns_work=assigns_work), parse_arguments(arguments), controller)

    assert warning.called == warned


@pytest.mark.parametrize(
    ("expected", "assigns_work", "warned"),
    [(3601.0, True, True), (3600.0, True, False), (None, True, False), (3601.0, False, False)],
)
def test_a_batch_size_expected_to_outlast_its_assignments_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, expected: float | None, *, assigns_work: bool, warned: bool
) -> None:
    """Test that a given batch size is warned about only if its measured duration exceeds the assignment lifetime."""
    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    controller = Mock(spec=BatchController, expected_duration=Mock(return_value=expected))

    warn_if_assignments_may_expire(
        FakeBackend(assigns_work=assigns_work), parse_arguments(["--batch-size", "5"]), controller
    )

    assert warning.called == warned


def test_a_batch_size_is_not_warned_about_without_new_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a batch size is not warned about when nothing is fetched, as it then sets no batch's size."""
    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    controller = Mock(spec=BatchController, expected_duration=Mock(return_value=7200.0))

    warn_if_assignments_may_expire(FakeBackend(), parse_arguments(["--batch-size", "5", "--no-new-work"]), controller)

    assert not warning.called


def test_an_automatic_batch_of_assigned_work_is_fetched_for_the_capped_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the batch fetched from a backend that assigns work is sized for the capped duration."""
    write_config(tmp_path)
    key = BatchKey(factoring_mode="standard", max_threads=1, min_digits=1)
    measurement = BatchMeasurement(key=key, last_update=time.time(), numbers=1.0, seconds=1.0, largest_batch=10_000)
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    with database.transaction() as db:
        save_measurements(db, [measurement])

    database.close()
    backend = FakeBackend()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--target-duration", "3000"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert backend.requested == [1800]


@pytest.mark.parametrize(
    ("arguments", "assigns_work", "cost", "sized_at", "requested"),
    [
        (["--min-digits", "70"], False, 60.0, 70, 10),
        (["--min-digits", "70", "--max-digits", "80"], False, 60.0, 70, 10),
        (["--min-digits", "70", "--max-digits", "80"], True, 60.0, 80, 10),
        (["--min-digits", "70", "--max-threads", "4"], False, 60.0, 70, 40),
        (["--min-digits", "70"], False, None, 70, 1),
        (["--min-digits", "70", "--batch-size", "3"], False, 60.0, None, 3),
        (["--min-digits", "70", "--factoring-mode", "yafu"], False, 60.0, None, 1),
    ],
    ids=["min-digits", "range", "assigned-range", "threads", "no-cost", "given-size", "yafu"],
)
def test_a_first_batch_is_sized_from_the_models_cost_of_a_number(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arguments: list[str],
    cost: float | None,
    sized_at: int | None,
    requested: int,
    *,
    assigns_work: bool,
) -> None:
    """Test that an automatic batch with no measurement is sized from the cost of a number at the size it assumes.

    That is --min-digits, or on a backend assigning work from a range, --max-digits. A batch of a given size, or in yafu
    mode, isn't, and without a cost near the size, the batch is of one, as before.
    """
    write_config(tmp_path)
    backend = FakeBackend(assigns_work=assigns_work)
    estimate = Mock(return_value=cost)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *arguments])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.unsplit_cost", estimate)
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert backend.requested == [requested]
    # The seed is asked first, and the fit of what is fetched then asks the cost at its sizes.
    assert [c.args[1] for c in estimate.call_args_list][:1] == ([] if sized_at is None else [sized_at])


def sized(digits: int, count: int) -> list[int]:
    """Give even, so composite, numbers of a size.

    Returns:
        list[int]: The numbers, in increasing order.
    """
    return [10 ** (digits - 1) + 2 * i for i in range(count)]


def cost_by_size(_model: object, digits: int, _cpus: int) -> float | None:
    """Give a stand-in for unsplit_cost: 60 seconds a number up to 80 digits, 300 from 95, and none between.

    Returns:
        float | None: The cost.
    """
    return 60.0 if digits <= 80 else 300.0 if digits >= 95 else None


def run_seeded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: FakeBackend,
    arguments: Sequence[str],
    cost: Callable[[object, int, int], float | None] = cost_by_size,
    *,
    cpus: int = 1,
) -> list[int]:
    """Run a batch seeded from a cost of a number by size, with the arguments given, on some CPUs.

    Returns:
        list[int]: The numbers the engine was given to factor.
    """
    write_config(tmp_path, max_threads=cpus)
    run = Mock(return_value=EngineStatus.SUCCESS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *arguments])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.unsplit_cost", cost)
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", run, raising=True)

    main()

    numbers = cast("list[Number]", run.call_args.args[0])

    return sorted(x.n for x in numbers)


def test_a_seeded_batch_fetched_larger_than_assumed_keeps_what_fits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a batch seeded at 80 digits but fetched at 95 keeps the smallest numbers whose costs fit its duration.

    The seed is ten numbers at 60 seconds each, but at 300 seconds, two fill the 600 seconds of its one CPU.
    """
    fetched = sized(95, 10)
    backend = FakeBackend(assigns_work=False, fetched=fetched[::-1])

    assert run_seeded(monkeypatch, tmp_path, backend, ["--min-digits", "80"]) == fetched[:2]
    assert backend.requested == [10]


def test_a_continuous_runs_first_fetch_is_fitted_to_its_share_of_a_seeded_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a continuous run's first fetch, a minute's worth of its seeded batch, keeps what fits that minute.

    The seed is 100 numbers at 6 seconds each, so a minute's worth is ten, but at 30 seconds, two fill its 60 seconds.
    """
    fetched = sized(95, 10)
    backend = FakeBackend(assigns_work=False, fetched=fetched)

    def cost(_model: object, digits: int, _cpus: int) -> float | None:
        return 6.0 if digits <= 80 else 30.0

    monkeypatch.setattr("factortool.cli.main.start_refills", Mock(return_value=None))
    numbers = run_seeded(monkeypatch, tmp_path, backend, ["--continuous", "--min-digits", "80"], cost)

    assert backend.requested == [10]
    assert numbers == fetched[:2]


def test_a_continuous_runs_first_fetch_keeps_a_number_for_each_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a continuous run's first fetch keeps a number for each CPU, however few fit its share of the batch.

    The seed is 400 numbers at 6 seconds each on four CPUs, so a minute's worth is 40, whose 240 CPU seconds one number
    at 300 seconds would fill.
    """
    fetched = sized(95, 10)
    backend = FakeBackend(assigns_work=False, fetched=fetched)

    def cost(_model: object, digits: int, _cpus: int) -> float | None:
        return 6.0 if digits <= 80 else 300.0

    monkeypatch.setattr("factortool.cli.main.start_refills", Mock(return_value=None))
    numbers = run_seeded(monkeypatch, tmp_path, backend, ["--continuous", "--min-digits", "80"], cost, cpus=4)

    assert backend.requested == [40]
    assert numbers == fetched[:4]


def test_a_seeded_batch_fetched_at_the_size_assumed_is_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a seeded batch whose numbers are of the size assumed keeps them all."""
    backend = FakeBackend(assigns_work=False, fetched=sized(80, 12))

    assert run_seeded(monkeypatch, tmp_path, backend, ["--min-digits", "80"]) == sized(80, 10)


def test_a_seeded_batch_on_a_backend_assigning_work_keeps_what_it_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a backend assigning work, whose batch is seeded at --max-digits, keeps every number assigned.

    Its numbers here cost five times what the seed assumed, which would trim a batch from a backend not assigning work.
    """
    fetched = sized(95, 10)
    backend = FakeBackend(assigns_work=True, fetched=fetched)

    numbers = run_seeded(monkeypatch, tmp_path, backend, ["--min-digits", "70", "--max-digits", "80"])

    assert numbers == fetched
    assert backend.requested == [10]


def test_an_unseeded_batch_keeps_what_it_fetched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a batch of a given size, or with no cost to seed it, keeps every number fetched."""
    fetched = sized(95, 4)

    given = FakeBackend(assigns_work=False, fetched=fetched)
    numbers = run_seeded(monkeypatch, tmp_path, given, ["--min-digits", "80", "--batch-size", "4"])
    assert numbers == fetched

    unseeded = FakeBackend(assigns_work=False, fetched=fetched)

    assert run_seeded(monkeypatch, tmp_path, unseeded, ["--min-digits", "85"]) == fetched[:1]
    assert unseeded.requested == [1]


def test_a_seed_on_a_backend_assigning_work_uses_the_sizing_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a short assignment lifetime sizes the seed for half of it, not the target duration."""
    backend = FakeBackend(assigns_work=True, fetched=sized(80, 20))
    backend.assignment_lifetime = 600.0

    numbers = run_seeded(monkeypatch, tmp_path, backend, ["--min-digits", "70", "--max-digits", "80"])

    assert backend.requested == [5]
    assert len(numbers) == 5


@pytest.mark.parametrize(
    ("fetched", "least", "kept"),
    [((85, 86, 87), 1, (85,)), ((85, 86, 87), 2, (85, 86)), ((80, 85, 95), 1, (80, 85))],
    ids=["no-cost-keeps-one", "no-cost-keeps-the-least", "unknown-costs-the-dearest"],
)
def test_a_seeded_batch_is_fitted_by_the_costs_known(
    monkeypatch: pytest.MonkeyPatch, fetched: tuple[int, ...], least: int, kept: tuple[int, ...]
) -> None:
    """Test the fit of a seeded batch to a budget of 400 CPU seconds, where some of its sizes have no cost.

    With no cost at any size, a single number is kept, or the least asked for. A size with no cost counts at the dearest
    known among the batch's: 300 seconds for 85 digits beside 95, so 80 and 85 digits fit, but not 95 as well.
    """
    monkeypatch.setattr("factortool.cli.main.unsplit_cost", cost_by_size)
    numbers = [make_number(sized(digits, i + 1)[i]) for i, digits in enumerate(fetched)]

    chosen = fit_seeded_batch(make_model(), 1, 400.0, numbers, least=least)

    assert sorted(len(str(x.n)) for x in chosen) == list(kept)


def test_a_measured_batch_is_not_sized_from_the_models_cost(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a selection with a measurement is sized by it, without asking the model for a cost."""
    write_config(tmp_path)
    key = BatchKey(backend="factordb", factoring_mode="standard", max_threads=1, min_digits=1)
    measurement = BatchMeasurement(key=key, last_update=time.time(), numbers=1.0, seconds=100.0, largest_batch=100)
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    with database.transaction() as db:
        save_measurements(db, [measurement])

    database.close()
    backend = FakeBackend(assigns_work=False)
    estimate = Mock(return_value=1.0)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.unsplit_cost", estimate)
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert backend.requested == [6]
    assert not estimate.called


def test_a_cost_that_cant_be_assessed_leaves_the_first_batch_unseeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a failure to assess the cost of a number is warned about, and the batch sized as without a cost."""
    write_config(tmp_path)
    backend = FakeBackend(assigns_work=False)
    warning = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    error = ValueError("singular")
    monkeypatch.setattr("factortool.cli.main.unsplit_cost", Mock(side_effect=error))
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert backend.requested == [1]
    assert (
        call("Not sizing the first batch from the model's costs, as they couldn't be assessed: {}", error)
        in warning.call_args_list
    )


@pytest.mark.parametrize(
    ("arguments", "sequential", "skip_count"),
    [([], False, 0), (["--sequential"], True, 0), (["--skip-count", "5"], True, 5)],
    ids=["random", "sequential", "skipping"],
)
def test_the_fetch_order_reaches_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str], *, sequential: bool, skip_count: int
) -> None:
    """Test that composites are fetched randomly unless asked for sequentially, as a skip count implies."""
    write_config(tmp_path)
    backend = FakeBackend(assigns_work=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "3", *arguments])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert [(c.sequential, c.skip_count) for c in backend.criteria] == [(sequential, skip_count)]
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        with database.transaction() as db:
            assert [m.key.sequential for m in load_measurements(db)] == [sequential]
            sessions = db.execute("SELECT sequential, skip_count FROM sessions").fetchall()
            assert sessions == [(int(sequential), skip_count)]
    finally:
        database.close()


@pytest.mark.parametrize(
    ("arguments", "limits"),
    [([], TimeLimits(soft=1200.0)), (["--batch-size", "3", "--hard-time-limit", "60"], TimeLimits(hard=60.0))],
)
def test_the_run_is_given_the_time_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str], limits: TimeLimits
) -> None:
    """Test that the time limits reach the engine with the run rather than when the engine is created."""
    write_config(tmp_path)
    run = Mock(return_value=EngineStatus.SUCCESS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *arguments])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=FakeBackend(assigns_work=False)))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", run, raising=True)

    main()

    assert run.call_args.args[1] == limits


def test_a_failed_cleanup_step_does_not_skip_the_rest() -> None:
    """Test that every cleanup step runs, whether an earlier one failed as expected or unexpectedly."""
    cleanup = Cleanup()
    last = Mock()

    cleanup.run("write a file", Mock(side_effect=OSError("disk full")))
    cleanup.run("do something else", Mock(side_effect=RuntimeError("bug")))
    cleanup.run("finish", last, 1, key="value")

    last.assert_called_once_with(1, key="value")
    assert cleanup.failed


def test_a_cleanup_without_failures_is_not_failed() -> None:
    """Test that steps that succeed leave the cleanup unfailed."""
    cleanup = Cleanup()

    cleanup.run("finish", Mock())

    assert not cleanup.failed


def batch_recorded(tmp_path: Path) -> bool:
    """Check that a run in the directory recorded its batch, as its cleanup does.

    Returns:
        bool: True if a batch measurement is stored.
    """
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        with database.transaction() as db:
            return bool(load_measurements(db))
    finally:
        database.close()


def run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run: Mock,
    *,
    backend: FakeBackend | None = None,
    close: Mock | None = None,
    arguments: Sequence[str] = (),
    settings: Mapping[str, object] | None = None,
) -> tuple[int, Mock]:
    """Run main against a fake backend and a stand-in for the engine, with any given arguments and settings.

    Returns:
        tuple[int, Mock]: The exit status and the mock standing in for closing the backend.
    """
    write_config(tmp_path, **(settings or {}))
    backend = FakeBackend(assigns_work=False) if backend is None else backend
    close = Mock() if close is None else close
    monkeypatch.setattr(backend, "close", close)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", *arguments])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=backend))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", run, raising=True)

    try:
        main()
    except SystemExit as e:
        status = e.code
    else:
        status = 0

    assert isinstance(status, int)

    return status, close


@pytest.mark.parametrize("failing", ["BatchController.record_batch", "report_unfinished", "report_summary"])
def test_a_failed_cleanup_step_still_saves_the_rest_and_closes_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failing: str
) -> None:
    """Test that a cleanup failure leaves the later steps to run, and is reported by the exit status."""
    monkeypatch.setattr(f"factortool.cli.main.{failing}", Mock(side_effect=OSError("disk full")), raising=True)

    status, close = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))

    assert status == ExitStatus.CLEANUP_FAILED
    assert not (tmp_path / "state" / "stats.json").exists()
    close.assert_called_once_with()


@pytest.mark.parametrize(
    ("run", "exit_status"),
    [
        (Mock(side_effect=YafuError("YAFU failed")), ExitStatus.TOOL_FAILURE),
        (Mock(return_value=EngineStatus.INTERRUPTED), ExitStatus.CLEANUP_FAILED),
        (Mock(return_value=EngineStatus.TIME_LIMIT_EXCEEDED), ExitStatus.CLEANUP_FAILED),
    ],
)
def test_a_cleanup_failure_only_gives_way_to_another_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run: Mock, exit_status: int
) -> None:
    """Test that a tool failure keeps its own exit status, while an interrupt or time limit yields to the failure."""
    monkeypatch.setattr("factortool.cli.main.report_summary", Mock(side_effect=OSError("disk full")), raising=True)

    status, close = run_main(monkeypatch, tmp_path, run)

    assert status == exit_status
    close.assert_called_once_with()


def test_tool_failures_are_saved_for_the_next_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool failing once in each run is reported as broken once the runs add up."""

    def run(_numbers: Collection[Number], _limits: TimeLimits) -> EngineStatus:
        with contextlib.suppress(ToolFailure):
            tool_failures.failed(YafuError, "ECM", "it broke")

        return EngineStatus.SUCCESS

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        status, _ = run_main(monkeypatch, tmp_path, Mock(side_effect=run))
        tool_failures.reset()

        assert status == 0

    status, _ = run_main(monkeypatch, tmp_path, Mock(side_effect=run))

    assert status == ExitStatus.TOOL_FAILURE


def test_a_failure_to_close_the_backend_is_reported_by_the_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a backend that cannot shut down cleanly is reported once everything else has been saved."""
    close = Mock(side_effect=RuntimeError("bug"))

    status, _ = run_main(monkeypatch, tmp_path, factoring(), close=close)

    assert status == ExitStatus.CLEANUP_FAILED
    assert not (tmp_path / "state" / "stats.json").exists()
    assert batch_recorded(tmp_path)


@pytest.mark.parametrize("directory", ["state", "work"])
def test_a_directory_in_use_by_another_instance_ends_the_run_before_any_state_is_touched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, directory: str
) -> None:
    """Test that a second instance sharing the state or working directory refuses to run."""
    run = Mock(return_value=EngineStatus.SUCCESS)

    with lock_directories([tmp_path / directory]):
        status, close = run_main(monkeypatch, tmp_path, run)

    assert status == ExitStatus.ALREADY_RUNNING
    assert not (tmp_path / "state" / "stats.json").exists()
    run.assert_not_called()
    close.assert_not_called()


def test_the_directories_are_released_once_the_run_ends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a finished run does not keep the next one out."""
    for _ in range(2):
        status, _ = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))

        assert status == ExitStatus.SUCCESS


def test_a_run_removes_the_working_directories_left_by_a_killed_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the tools' working directories left behind by a hard kill are removed once the lock is held."""
    stale = tmp_path / "work" / "cado-nfs-abc"
    stale.mkdir(parents=True)
    (stale / WORK_DIR_MARKER).touch()

    with lock_directories([tmp_path / "work"]):
        status, _ = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))

    assert status == ExitStatus.ALREADY_RUNNING
    assert stale.is_dir()

    status, _ = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))

    assert status == ExitStatus.SUCCESS
    assert not stale.exists()


def test_a_run_ended_by_its_time_limit_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that reaching the time limit is not reported as a failure, so a wrapper script starts the next run."""
    status, _ = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.TIME_LIMIT_EXCEEDED))

    assert status == ExitStatus.SUCCESS


def summarize(numbers: list[Number]) -> list[str]:
    """Report the summary of a run, capturing the log messages.

    Returns:
        list[str]: The log messages, without their trailing newlines.
    """
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        report_summary(numbers)
    finally:
        logger.remove(sink)

    return [message.rstrip("\n") for message in messages]


def test_the_summary_only_counts_tool_failures_as_failures() -> None:
    """Test that numbers the run never finished are reported as such, rather than as having failed to factor."""
    factored, failed, expired, unfinished, *_ = numbers = [make_number(n) for n in (100, 102, 104, 106, 108, 110)]
    factored.prime_factors, factored.composite_factors, factored.methods = [2, 2, 5, 5], [], ["TF", "TF"]
    failed.tool_failed = True
    expired.expires_at = 0.0
    unfinished.started = True

    assert summarize(numbers) == [
        "1 number failed to factor: 102 <3>",
        "Factored 1 of 6 numbers (1 failed, 1 expired, 1 unfinished, 2 not started)",
        "The following methods were used: TF (1)",
    ]


def test_the_summary_of_a_complete_run_has_nothing_else_to_report() -> None:
    """Test that a run that factored everything reports no other outcomes."""
    number = make_number(100)
    number.prime_factors, number.composite_factors, number.methods = [2, 2, 5, 5], [], ["TF"]

    assert summarize([number]) == ["Factored 1 of 1 number", "The following methods were used: TF (1)"]


def test_the_summary_of_a_run_that_started_nothing_lists_no_methods() -> None:
    """Test that a run stopped before any method found a factor does not report an empty list of methods."""
    assert summarize([make_number(100), make_number(102)]) == ["Factored 0 of 2 numbers (2 not started)"]


def test_an_unexpected_engine_failure_still_cleans_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a failure other than a tool error is raised only after the state is saved and the backend closed."""
    close = Mock()

    with pytest.raises(RuntimeError, match="bug"):
        _ = run_main(monkeypatch, tmp_path, factoring(RuntimeError("bug")), close=close)

    assert not (tmp_path / "state" / "stats.json").exists()
    assert batch_recorded(tmp_path)
    close.assert_called_once_with()


def test_a_permanent_fetch_error_closes_the_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a fetch the backend permanently refuses ends the run with its status after closing the backend."""
    backend = FakeBackend(assigns_work=False)
    monkeypatch.setattr(backend, "fetch", Mock(side_effect=PermanentHttpError("forbidden")))
    run = Mock()

    status, close = run_main(monkeypatch, tmp_path, run, backend=backend)

    assert status == ExitStatus.PERMANENT_HTTP_ERROR
    run.assert_not_called()
    close.assert_called_once_with()


@pytest.mark.parametrize("interrupted", [False, True], ids=["finished", "interrupted"])
def test_a_refused_submission_request_ends_the_run_with_a_permanent_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, interrupted: bool
) -> None:
    """Test that a run whose results the backend refused to accept stops the loop, even if it was also interrupted."""
    backend = FakeBackend(assigns_work=False)
    backend.submissions_refused = True
    monkeypatch.setattr(InterruptState, "interrupted", interrupted)

    status, close = run_main(monkeypatch, tmp_path, factoring(), backend=backend)

    assert status == ExitStatus.PERMANENT_HTTP_ERROR
    close.assert_called_once_with()


@pytest.mark.parametrize(
    ("run", "close_error", "exit_status"),
    [
        (Mock(return_value=EngineStatus.SUCCESS), None, ExitStatus.INTERRUPTED),
        (Mock(return_value=EngineStatus.TIME_LIMIT_EXCEEDED), None, ExitStatus.INTERRUPTED),
        (Mock(side_effect=YafuError("YAFU failed")), None, ExitStatus.TOOL_FAILURE),
        (Mock(return_value=EngineStatus.SUCCESS), RuntimeError("bug"), ExitStatus.CLEANUP_FAILED),
    ],
)
def test_an_interrupt_while_closing_the_backend_is_reported_by_the_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run: Mock, close_error: Exception | None, exit_status: int
) -> None:
    """Test that an interrupt during the final flush still ends the run as interrupted, unless an error outranks it."""

    def interrupt_during_close() -> None:
        monkeypatch.setattr(InterruptState, "interrupted", True)

        if close_error is not None:
            raise close_error

    status, _ = run_main(monkeypatch, tmp_path, run, close=Mock(side_effect=interrupt_during_close))

    assert status == exit_status


@pytest.mark.parametrize(
    ("error", "exit_status"),
    [
        (Interrupted("interrupted"), ExitStatus.INTERRUPTED),
        (PermanentHttpError("forbidden"), ExitStatus.PERMANENT_HTTP_ERROR),
        (DatabaseError("disk I/O error"), ExitStatus.INVALID_INPUT),
    ],
    ids=["interrupted", "permanent-error", "unreadable-state"],
)
def test_a_backend_that_cannot_start_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception, exit_status: int
) -> None:
    """Test that an interrupt while a backend waits to start is reported as one, rather than as a failure."""
    config = make_config(state_path=tmp_path)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(side_effect=error))

    with pytest.raises(SystemExit) as raised:
        _ = start_backend(config, FactoringModel(config), state_database(config), InterruptState())

    assert raised.value.code == exit_status


def test_a_state_directory_that_cannot_be_created_ends_the_run_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a state directory that cannot be created is reported before any work is fetched."""
    _ = (tmp_path / "state").write_text("not a directory", encoding="utf-8")
    run = Mock()

    status, close = run_main(monkeypatch, tmp_path, run)

    assert status == ExitStatus.INVALID_INPUT
    run.assert_not_called()
    close.assert_not_called()


def test_no_new_work_factors_only_the_retained_work(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a run told not to fetch new work factors what it already holds without asking for more."""
    backend = FakeBackend(resumed=CARRIED_OVER)
    run = factoring()
    arguments = ["--backend", "mersenne_ca", "--max-digits", "80", "--no-new-work"]

    status, _ = run_main(
        monkeypatch, tmp_path, run, backend=backend, arguments=arguments, settings={"gimps_login": "user"}
    )

    assert status == ExitStatus.SUCCESS
    assert backend.requested == []
    (numbers, _limits) = cast("tuple[Collection[Number], TimeLimits]", run.call_args.args)
    assert sorted(x.n for x in numbers) == CARRIED_OVER


@pytest.mark.parametrize(
    ("interrupted", "exit_status"),
    [(False, ExitStatus.SUCCESS), (True, ExitStatus.INTERRUPTED)],
    ids=["finished", "interrupted"],
)
def test_a_run_with_no_numbers_to_factor_ends_without_factoring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, interrupted: bool, exit_status: int
) -> None:
    """Test that finding no work is not an error, unless the run was also interrupted."""
    backend = FakeBackend(assigns_work=False)
    monkeypatch.setattr(backend, "fetch", Mock(return_value=set()))
    monkeypatch.setattr(InterruptState, "interrupted", interrupted)
    run = Mock()

    status, close = run_main(monkeypatch, tmp_path, run, backend=backend)

    assert status == exit_status
    run.assert_not_called()
    close.assert_called_once_with()


def test_a_statistics_file_from_an_earlier_version_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the statistics file earlier versions kept is neither read nor written, but left for the user."""
    stats_path = tmp_path / "state" / "stats.json"
    stats_path.parent.mkdir()
    _ = stats_path.write_text("not statistics", encoding="utf-8")
    run = Mock(return_value=EngineStatus.SUCCESS)

    status, close = run_main(monkeypatch, tmp_path, run)

    assert status == ExitStatus.SUCCESS
    assert stats_path.read_text(encoding="utf-8") == "not statistics"
    run.assert_called_once()
    close.assert_called_once_with()


@pytest.mark.parametrize("argv", [["--version"], ["--min-digits", "0", "--version"]], ids=["alone", "with-invalid"])
def test_the_version_option_prints_the_version_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """Test that the version option reports the version without reading the configuration, whatever else is given."""
    load_config = Mock()
    monkeypatch.setattr(sys, "argv", ["factortool", *argv])
    monkeypatch.setattr("factortool.cli.main.load_config", load_config, raising=True)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.SUCCESS
    assert capsys.readouterr().out == f"Factortool version: {__version__}\n"
    load_config.assert_not_called()


def test_an_unusable_state_database_ends_the_run_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a state database that can't be used, such as one that isn't a database, stops the run at once."""
    (tmp_path / "state").mkdir()
    _ = (tmp_path / "state" / "factortool.db").write_bytes(b"not a database, but long enough for SQLite to read" * 4)
    run = Mock(return_value=EngineStatus.SUCCESS)

    status, close = run_main(monkeypatch, tmp_path, run, arguments=["--batch-size", "1"])

    assert status == ExitStatus.INVALID_INPUT
    run.assert_not_called()
    close.assert_not_called()


def test_state_that_cannot_be_read_ends_the_run_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that tool state that can't be read stops the run before any work is fetched, closing the database."""
    monkeypatch.setattr("factortool.cli.main.tool_failures.load", Mock(side_effect=DatabaseError("disk I/O error")))
    run = Mock(return_value=EngineStatus.SUCCESS)
    closed: list[StateDatabase] = []
    close = StateDatabase.close

    def recording_close(database: StateDatabase) -> None:
        closed.append(database)
        close(database)

    monkeypatch.setattr(StateDatabase, "close", recording_close)

    status, _ = run_main(monkeypatch, tmp_path, run, arguments=["--batch-size", "1"])

    assert status == ExitStatus.INVALID_INPUT
    run.assert_not_called()
    assert len(closed) == 1


def test_batch_state_that_cannot_be_read_ends_the_batch_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a failure to read the batch measurements ends the run with status 2 rather than a traceback."""
    monkeypatch.setattr("factortool.cli.main.BatchController", Mock(side_effect=DatabaseError("disk I/O error")))
    run = Mock(return_value=EngineStatus.SUCCESS)

    status, close = run_main(monkeypatch, tmp_path, run)

    assert status == ExitStatus.INVALID_INPUT
    run.assert_not_called()
    close.assert_called_once_with()


def test_the_backend_is_given_the_sessions_run_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the backend is given a run log, so that the numbers it hands out record their runs."""
    write_config(tmp_path)
    create_backend = Mock(return_value=FakeBackend(assigns_work=False))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "1"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", create_backend)
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)

    main()

    assert isinstance(create_backend.call_args.args[4], RunLog)


def test_the_session_records_yafus_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the session records the version of YAFU its runs use."""
    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "1"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=FakeBackend(assigns_work=False)))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", Mock(return_value=EngineStatus.SUCCESS), raising=True)
    build = YafuBuild("3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)", 8, Pm1Method(8, 2, 19_460_920))
    monkeypatch.setattr("factortool.cli.main.probe_yafu", Mock(return_value=build))

    main()

    with state_database(make_config(state_path=tmp_path / "state")).transaction() as db:
        versions = db.execute(
            "SELECT yafu_version, rho_polynomials, pm1_vector_bases, pm1_stage2_bases, pm1_b2, cado_nfs_version "
            "FROM sessions"
        ).fetchall()

    assert versions == [("3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)", 8, 8, 2, 19_460_920, None)]


def test_the_session_records_its_numbers_and_how_they_ended(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the numbers a session takes on are recorded with how each ended."""
    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["factortool", "--batch-size", "2"])
    monkeypatch.setattr("factortool.cli.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.InterruptState.install", Mock(), raising=True)
    monkeypatch.setattr("factortool.cli.main.create_backend", Mock(return_value=FakeBackend(assigns_work=False)))
    monkeypatch.setattr("factortool.cli.main.FactorEngine.run", factoring(), raising=True)

    main()

    with state_database(make_config(state_path=tmp_path / "state")).transaction() as db:
        numbers = db.execute("SELECT n, ended_at IS NOT NULL, outcome FROM session_numbers ORDER BY n").fetchall()

    assert numbers == [(str(n), 1, "factored") for n in FETCHED[:2]]


def test_a_session_that_cannot_be_recorded_ends_the_run_as_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a state database that can't record the session stops the run before any work is fetched."""
    monkeypatch.setattr("factortool.cli.main.start_session", Mock(side_effect=DatabaseError("database is locked")))
    run = Mock(return_value=EngineStatus.SUCCESS)

    status, _ = run_main(monkeypatch, tmp_path, run, arguments=["--batch-size", "1"])

    assert status == ExitStatus.INVALID_INPUT
    run.assert_not_called()


def test_runs_that_cannot_be_recorded_end_the_run_as_a_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that losing the record of a run is reported by the exit status, as its factors may be lost with it."""
    monkeypatch.setattr(RunLog, "raise_if_failed", Mock(side_effect=DatabaseError("disk full")))

    status, close = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))

    assert status == ExitStatus.CLEANUP_FAILED
    close.assert_called_once_with()


def test_a_failure_to_delete_old_state_is_logged_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the old state is deleted as a session starts, and that failing to is no reason to stop."""
    monkeypatch.setattr(
        "factortool.retention.prune_runs", tidy := Mock(side_effect=DatabaseError("database is locked"))
    )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        status, _ = run_main(monkeypatch, tmp_path, Mock(return_value=EngineStatus.SUCCESS))
    finally:
        logger.remove(sink)

    assert status == ExitStatus.SUCCESS
    tidy.assert_called_once()
    # The deletion is told to stop once interrupted, which it wasn't.
    stop = cast("Callable[[], bool]", tidy.call_args.args[1])
    assert not stop()
    assert any(x.startswith("Unable to delete the old runs") for x in messages)


def test_runs_that_cant_be_fitted_leave_the_built_in_policy_to_decide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a failure to fit the costs is logged, and the run goes on with the built-in policy."""
    monkeypatch.setattr("factortool.cli.main.FactoringModel.load", Mock(side_effect=ValueError("singular")))
    database = state_database(make_config(state_path=tmp_path))

    model = load_model(make_config(state_path=tmp_path), database, 1)

    assert model.decide(CompositeProgress(n=10**59 + 1)) == Decision(stage=0)


@pytest.mark.parametrize(
    ("argv", "setting", "expected"),
    [
        ([], None, 600.0),
        (["--target-duration", "1200"], None, 600.0),
        (["--target-duration", "1200"], 300.0, 300.0),
        (["--max-job-duration", "90"], 300.0, 90.0),
    ],
    ids=["default", "target-duration", "setting", "option"],
)
def test_the_job_limit_is_the_max_job_duration_or_ten_minutes(
    argv: list[str], setting: float | None, expected: float
) -> None:
    """Test that a job may take max_job_duration, which --max-job-duration overrides, or else ten minutes.

    The target duration doesn't change it, so that tune and the analyzer, which have none, size jobs alike.
    """
    args = parse_arguments(argv)
    config = make_config(max_job_duration=setting).override(max_job_duration=args.max_job_duration)

    assert config.job_limit == pytest.approx(expected)


@pytest.mark.parametrize(("mode", "chances"), [("yafu", False), ("standard", True)])
def test_yafu_mode_loads_the_costs_to_size_its_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, *, chances: bool
) -> None:
    """Test that yafu mode loads the model's costs too, with the job limit, but not the chances it doesn't use."""
    load = Mock(return_value=Mock())
    monkeypatch.setattr("factortool.cli.main.FactoringModel.load", load)
    database = state_database(make_config(state_path=tmp_path))

    _ = load_model(make_config(state_path=tmp_path, factoring_mode=mode, max_job_duration=300.0), database, 1)

    assert load.call_args.kwargs == {"job_limit": 300.0, "chances": chances}


def test_continuous_operation_is_rejected_without_new_work() -> None:
    """Test that a continuous run, which keeps fetching, can't be asked to fetch nothing."""
    with pytest.raises(SystemExit) as raised:
        validate_arguments(parse_arguments(["--continuous", "--no-new-work", "--max-digits", "100"]), "mersenne_ca")

    assert raised.value.code == ExitStatus.INVALID_INPUT


class StubRefresher:
    """Stands in for the helper process refitting the model, giving the models it is given, then none."""

    def __init__(self, *models: FactoringModel, assessing: FactoringModel | None = None) -> None:
        """Give the models in turn, one each refit due, assessing with a model if one is given."""
        self.models: list[FactoringModel] = list(models)
        self.assessing: FactoringModel | None = assessing
        self.assessed: list[list[int]] = []
        self.closed: bool = False

    def refit_if_due(self, _give_up: Callable[[], bool]) -> FactoringModel | None:
        """Give the next model, if any.

        Returns:
            FactoringModel | None: The model, or None.
        """
        return self.models.pop(0) if self.models else None

    def assess(self, sizes: Collection[int], _give_up: Callable[[], bool]) -> Assessment | None:
        """Record the sizes, and assess them if a model to assess with was given.

        Returns:
            Assessment | None: The assessment, or None.
        """
        self.assessed.append(sorted(sizes))

        return None if self.assessing is None else assess_sizes(self.assessing, make_config(), sizes)

    def close(self) -> None:
        """Record that the process was ended."""
        self.closed = True


def make_refills(
    tmp_path: Path,
    backend: FakeBackend,
    numbers: Collection[Number] = (),
    *,
    refresher: StubRefresher | None = None,
    interrupts: InterruptState | None = None,
    batch_size: int = 0,
    recorded: bool = False,
    cpus: int = 1,
) -> Refills:
    """Build the refills of a continuous run on a fake backend, from the numbers given.

    Where the session is recorded, its numbers are recorded too (LiveState), those given taken on.

    Returns:
        Refills: The refills.
    """
    config = make_config(state_path=str(tmp_path / "state"), max_threads=cpus)
    config.state_path.mkdir(exist_ok=True)
    database = state_database(config)
    session_id = (
        start_session(database, SessionInfo(backend="factordb", factoring_mode="standard")) if recorded else None
    )
    live = None if session_id is None else LiveState(database, session_id)
    session = Session(
        config,
        make_model(),
        database,
        cast("Backend", backend),
        interrupts or InterruptState(),
        session_id=session_id,
        live=live,
    )

    if live is not None:
        live.take_on(numbers)
    key = BatchKey(factoring_mode="standard", max_threads=1, min_digits=1)
    controller = BatchController(600.0, key, database)
    stub = cast("ModelRefresher", cast("object", refresher or StubRefresher()))

    arguments = ["--continuous", *(["--batch-size", str(batch_size)] if batch_size else [])]

    return Refills(parse_arguments(arguments), session, controller, stub, numbers, None)


def measured_controller(tmp_path: Path, numbers: int, seconds: float, *, cpus: int = 4) -> BatchController:
    """Build a batch controller for a target duration of 600 seconds, with a throughput measured if numbers are given.

    Returns:
        BatchController: The controller.
    """
    config = make_config(state_path=str(tmp_path / "state"))
    config.state_path.mkdir(exist_ok=True)
    controller = BatchController(
        600.0, BatchKey(factoring_mode="standard", max_threads=cpus, min_digits=1), state_database(config)
    )

    if numbers:
        controller.record_batch(numbers, seconds)

    return controller


@pytest.mark.parametrize(
    ("numbers", "held", "least", "size"),
    [
        # Small numbers: a minute's worth of 10 a second, the batch of 600 they make in ten minutes being far off.
        (6000, 0, 0, 600),
        # A minute's worth less than two numbers a CPU.
        (60, 0, 0, 8),
        # More expected to end while a refill is underway than a minute's worth.
        (6000, 0, 700, 700),
        # Within a batch's worth with those held: no more than ten minutes' worth in hand, whatever is expected to end.
        (6000, 5950, 0, 50),
        (6000, 5950, 700, 50),
        # Large numbers, a batch being fewer than two a CPU: still one for each CPU left without a number.
        (6, 2, 0, 4),
        (6, 0, 0, 6),
        # None once a batch is held and every CPU has a number.
        (6, 6, 0, 0),
    ],
)
def test_a_continuous_fetch_is_a_minutes_worth_within_the_target_duration(
    tmp_path: Path, numbers: int, held: int, least: int, size: int
) -> None:
    """Test that a continuous run fetches a minute's work, two a CPU or what ends during a refill, within a batch."""
    # The numbers given are factored in ten minutes, the target duration, and the largest batch is twice them.
    controller = measured_controller(tmp_path, numbers, 600.0)

    assert continuous_fetch_size(controller, 4, held, least) == size


@pytest.mark.parametrize(("held", "full"), [(5400, True), (5401, False)])
def test_a_continuous_fetch_is_full_while_a_batch_has_room_for_it(tmp_path: Path, held: int, *, full: bool) -> None:
    """Test that a fetch is full, and so worth making before the CPUs run short, only while a batch has room for it."""
    # A batch of 6000, and a minute's worth of 600.
    controller = measured_controller(tmp_path, 6000, 600.0)

    assert continuous_fetch_full(controller, 4, held) is full


def test_a_refill_with_no_room_fetches_nothing(tmp_path: Path) -> None:
    """Test that a refill while a batch is held and every CPU has a number gets none, without asking the backend."""
    backend = FakeBackend(assigns_work=False)
    going = make_number(102)
    refills = make_refills(tmp_path, backend, [going])

    assert refills.more(holding(going)) == set()
    assert backend.criteria == []
    assert not refills.early(1)


def test_an_unmeasured_continuous_fetch_is_a_batch(tmp_path: Path) -> None:
    """Test that a continuous run's fetch before its throughput is measured is a batch, or one for each CPU idle."""
    controller = measured_controller(tmp_path, 0, 0.0)

    assert controller.batch_size == 1
    assert continuous_fetch_size(controller, 4, 0, 0) == 4
    assert continuous_fetch_size(controller, 4, 3, 0) == 1
    assert continuous_fetch_size(controller, 4, 5, 3) == 0


def test_a_seeded_continuous_fetch_is_a_minutes_worth_of_the_batch(tmp_path: Path) -> None:
    """Test that a continuous run's first fetch, its batch seeded, is a minute's worth of it, not the whole batch."""
    controller = measured_controller(tmp_path, 0, 0.0)
    # A batch of 1000 numbers at 2.4 CPU seconds each on four CPUs for ten minutes: 100 a minute.
    controller.seed(2.4, 80)

    assert controller.batch_size == 1000
    assert fetch_size(parse_arguments(["--continuous"]), controller, 4) == 100
    assert continuous_fetch_size(controller, 4, 950, 0) == 50
    assert continuous_fetch_full(controller, 4, 900)
    assert not continuous_fetch_full(controller, 4, 901)
    assert fetch_size(parse_arguments([]), controller, 4) == 1000


def test_a_given_batch_size_is_fetched_in_a_continuous_run_too(tmp_path: Path) -> None:
    """Test that a batch size given is each fetch's, continuous or not, and the batch's otherwise in a batch run."""
    controller = measured_controller(tmp_path, 6000, 600.0)

    assert fetch_size(parse_arguments(["--continuous", "--batch-size", "7"]), controller, 4, 3, 50) == 7
    assert fetch_size(parse_arguments(["--batch-size", "7"]), controller, 4) == 7
    assert fetch_size(parse_arguments([]), controller, 4) == 6000
    assert fetch_size(parse_arguments(["--continuous"]), controller, 4) == 600


def holding(*numbers: Number, until: float | None = None, least: int = 0) -> Refill:
    """Describe a run to its refills, with the numbers it is still factoring, its time limit and the least to fetch.

    Returns:
        Refill: The description.
    """
    return Refill(frozenset(numbers), until, threading.Event(), least)


def test_a_refill_accounts_for_the_numbers_ended_and_fetches_more(tmp_path: Path) -> None:
    """Test that a refill reports the numbers that ended, retries the results set aside and fetches a batch."""
    backend = FakeBackend(assigns_work=False)
    done, going, expired = make_number(4), make_number(102), make_number(110)
    done.prime_factors = [2, 2]
    done.composite_factors = []
    refills = make_refills(tmp_path, backend, [done, going, expired], batch_size=2)
    refill = holding(going, until=123.0)

    fetched = refills.more(refill)

    assert fetched
    assert {x.n for x in fetched} <= set(FETCHED)
    assert refills.in_hand == {going, *fetched}
    assert backend.retried == 1
    assert backend.criteria[0].until == pytest.approx(123.0)
    assert backend.criteria[0].stop is refill.abandoned


def test_a_refill_has_its_fetch_say_whether_it_waited(tmp_path: Path) -> None:
    """Test that a refill's fetch sets the event the engine gives it once it waits on its service (Refill.waited)."""
    backend = FakeBackend(assigns_work=False)
    going = make_number(102)
    refills = make_refills(tmp_path, backend, [going], batch_size=2)
    refill = Refill(frozenset({going}), None, threading.Event(), waited=threading.Event())

    _ = refills.more(refill)

    assert backend.criteria[0].waited is refill.waited


def test_a_refill_gives_its_cpu_back_while_it_fetches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a refill fetches with the CPU it holds given back to the run, and has it again once it has fetched."""
    backend = FakeBackend(assigns_work=False)
    going = make_number(102)
    refills = make_refills(tmp_path, backend, [going], batch_size=2)
    released = False
    fetched_released: list[bool] = []

    @contextlib.contextmanager
    def release() -> Generator[None]:
        nonlocal released
        released = True

        try:
            yield
        finally:
            released = False

    original = backend.fetch

    def fetch(criteria: FetchCriteria) -> set[Number]:
        fetched_released.append(released)
        return original(criteria)

    monkeypatch.setattr(backend, "fetch", fetch)
    refill = Refill(frozenset({going}), None, threading.Event(), 0, release)

    assert refills.more(refill)
    assert fetched_released == [True]
    assert not released


def test_a_refill_fetches_at_least_the_numbers_expected_to_end_while_it_is_underway(tmp_path: Path) -> None:
    """Test that a refill fetches the numbers the engine expects to end during one, if more than a batch would have."""
    backend = FakeBackend(assigns_work=False)
    going = make_number(102)
    refills = make_refills(tmp_path, backend, [going])

    # Six numbers in ten minutes: a minute's worth is none, and a batch, which the numbers held may make up, is six.
    refills._batch_controller.record_batch(6, 600.0)

    _ = refills.more(holding(going, least=3))

    assert backend.criteria[0].count == 3


def test_a_refill_records_the_numbers_it_accounted_for_and_fetched(tmp_path: Path) -> None:
    """Test that a refill records the numbers that ended with their outcomes, and those fetched as in hand."""
    backend = FakeBackend(assigns_work=False)
    done, going = make_number(4), make_number(102)
    done.prime_factors = [2, 2]
    done.composite_factors = []
    refills = make_refills(tmp_path, backend, [done, going], recorded=True, batch_size=2)

    fetched = refills.more(holding(going)) or set()

    with refills._session.database.transaction() as db:
        rows = cast("list[tuple[str, str | None]]", db.execute("SELECT n, outcome FROM session_numbers").fetchall())

    assert fetched
    assert sorted(rows) == sorted([("4", "factored"), ("102", None), *((str(x.n), None) for x in fetched)])


def test_a_refill_leaves_out_the_numbers_held_but_not_one_given_up_on(tmp_path: Path) -> None:
    """Test that a refill has the backend leave out the numbers still factored, but not one whose assignment expired.

    The expired one is accounted for, and one fetched again under a new assignment is taken on in its place.
    """
    backend = FakeBackend(assigns_work=False)
    going, expired = make_number(FETCHED[0]), make_number(FETCHED[1])
    expired.expires_at = 0.0
    refills = make_refills(tmp_path, backend, [going, expired], batch_size=2)

    fetched = refills.more(holding(going)) or set()

    assert backend.criteria[0].exclude == {FETCHED[0]}
    assert {x.n for x in fetched} == {FETCHED[1], FETCHED[2]}
    assert {id(x) for x in refills.in_hand} == {id(going), *(id(x) for x in fetched)}


def test_a_refill_takes_on_a_number_handed_back_as_its_assignment_expired_during_the_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a number held as a refill started, handed back under a new assignment as another, is taken on.

    The one held has ended, and is accounted for in its place.
    """
    backend = FakeBackend(assigns_work=False)
    going, expiring = make_number(102), make_number(110)
    refills = make_refills(tmp_path, backend, [going, expiring], recorded=True, batch_size=2)
    again = make_number(110)

    def fetch(_criteria: FetchCriteria) -> set[Number]:
        expiring.expires_at = 0.0
        return {again}

    monkeypatch.setattr(backend, "fetch", fetch)

    fetched = refills.more(holding(going, expiring)) or set()

    with refills._session.database.transaction() as db:
        rows = cast("list[tuple[str, str | None]]", db.execute("SELECT n, outcome FROM session_numbers").fetchall())

    assert [id(x) for x in fetched] == [id(again)]
    assert {id(x) for x in refills.in_hand} == {id(going), id(again)}
    assert {id(x) for x in refills._modelled} == {id(going), id(again)}
    assert sorted(rows, key=str) == sorted([("102", None), ("110", None), ("110", "expired")], key=str)


def test_the_throughput_is_recorded_once_a_refills_worth_is_factored(tmp_path: Path) -> None:
    """Test that refills with too few numbers factored record nothing, keeping the first batch's size, until enough are.

    The throughput is then over the time since it was last recorded, as a batch's would be.
    """
    backend = FakeBackend(assigns_work=False)
    numbers = [make_number(n) for n in (4, 6, 8)]
    refills = make_refills(tmp_path, backend, numbers, batch_size=3)

    _ = refills.more(holding(*numbers))

    assert not batch_recorded(tmp_path)

    numbers[0].prime_factors = [2, 2]
    numbers[0].composite_factors = []
    _ = refills.more(holding(*numbers[1:]))

    assert not batch_recorded(tmp_path)

    for number, factors in zip(numbers[1:], ([2, 3], [2, 2, 2]), strict=True):
        number.prime_factors = factors
        number.composite_factors = []

    _ = refills.more(holding())

    assert batch_recorded(tmp_path)


def test_a_seeded_throughput_is_recorded_once_a_cpus_worth_is_factored(tmp_path: Path) -> None:
    """Test that a seeded batch is recorded once as many numbers are factored as there are CPUs, not at the first.

    The first to end is the quickest, so it alone would measure too high. The numbers in hand count as the largest
    batch, not the two factored, so the batch isn't cut to four.
    """
    backend = FakeBackend(assigns_work=False)
    numbers = [make_number(n) for n in (4, 6, 8, 9)]
    refills = make_refills(tmp_path, backend, numbers, cpus=2)

    # A batch of 100 numbers, more than the four held.
    refills._batch_controller.seed(6.0, 80)
    numbers[0].prime_factors = [2, 2]
    numbers[0].composite_factors = []

    _ = refills.more(holding(*numbers[1:]))

    assert not batch_recorded(tmp_path)
    assert backend.requested == []

    numbers[1].prime_factors = [2, 3]
    numbers[1].composite_factors = []
    _ = refills.more(holding(*numbers[2:]))

    assert batch_recorded(tmp_path)
    assert not refills._batch_controller.seeded
    assert refills._batch_controller.batch_size == BATCH_MAX_GROWTH * 4


def test_a_seeded_throughput_is_recorded_once_every_number_in_hand_has_ended(tmp_path: Path) -> None:
    """Test that a seeded batch is recorded with fewer factored than CPUs, once no number is left in hand."""
    backend = FakeBackend(assigns_work=False)
    number = make_number(4)
    refills = make_refills(tmp_path, backend, [number], cpus=2)
    refills._batch_controller.seed(6.0, 80)
    number.prime_factors = [2, 2]
    number.composite_factors = []

    _ = refills.more(holding())

    assert batch_recorded(tmp_path)


def test_a_seeded_refill_is_never_made_early(tmp_path: Path) -> None:
    """Test that a refill before the CPUs run short isn't made while the batch is seeded, as it would fetch none."""
    refills = make_refills(tmp_path, FakeBackend(assigns_work=False), cpus=8)
    refills._batch_controller.seed(6.0, 80)

    assert not refills.early(1)


def test_a_seeded_refill_with_none_factored_gives_each_cpu_a_number(tmp_path: Path) -> None:
    """Test that a refill while the batch is seeded and none has been factored fetches a number for each idle CPU only.

    The seed's minute of work, ten numbers here, may be far more, as numbers harder than the seed assumed reach their
    final methods before any is factored.
    """
    backend = FakeBackend(assigns_work=False)
    held, ended = make_number(4), make_number(6)
    refills = make_refills(tmp_path, backend, [held, ended])
    refills._batch_controller.seed(6.0, 80)

    assert refills.more(holding(held)) == set()
    assert backend.requested == []

    _ = refills.more(holding())

    assert backend.requested == [1]
    assert refills._batch_controller.seeded


def test_the_throughput_is_recorded_once_a_batch_is_factored_if_more_than_a_refill(tmp_path: Path) -> None:
    """Test that a continuous run records its throughput once a batch's numbers are factored, so the batch may grow."""
    backend = FakeBackend(assigns_work=False)
    number = make_number(4)
    refills = make_refills(tmp_path, backend, [number])

    # Four numbers in ten minutes: a batch of four, more than the one number last fetched.
    refills._batch_controller.record_batch(4, 600.0)
    number.prime_factors = [2, 2]
    number.composite_factors = []

    _ = refills.more(holding())

    assert refills._factored == 1


@pytest.mark.parametrize(("idle", "recorded"), [(0.0, True), (300.0, False)])
def test_the_throughput_is_recorded_once_a_batchs_time_has_passed_if_too_few_are_factored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, idle: float, recorded: bool
) -> None:
    """Test that a throughput measured too high is put right once the time a batch is sized to take has passed.

    Its batch, and the refills sized from it, would take far longer than that to factor, keeping it, and the refills'
    size, as they are meanwhile. The time a refill left the CPUs idle doesn't count.
    """
    now = 1000.0
    monkeypatch.setattr("factortool.cli.main.time", fake_time(monotonic=lambda: now))
    backend = FakeBackend(assigns_work=False)
    numbers = [make_number(n) for n in (4, 6, 8)]
    refills = make_refills(tmp_path, backend, numbers)

    # Seventy-four numbers in 78 seconds: a batch of 148, of which three are fetched and two factored in ten minutes.
    refills._batch_controller.record_batch(74, 78.0)

    for number, factors in zip(numbers[:2], ([2, 2], [2, 3]), strict=True):
        number.prime_factors = factors
        number.composite_factors = []

    now += 599.0
    _ = refills.more(Refill(frozenset({numbers[2]}), None, threading.Event(), idle=lambda: idle))

    assert stored_measurement(tmp_path).seconds == pytest.approx(78.0, abs=1.0)
    assert backend.criteria[-1].count == 56

    now += 1.0
    _ = refills.more(holding(numbers[2]))

    assert stored_measurement(tmp_path).seconds == pytest.approx(678.0 if recorded else 78.0, abs=1.0)
    assert (backend.criteria[-1].count < 56) == recorded


def test_the_throughput_of_a_batch_size_given_is_not_recorded_in_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a continuous run with a batch size given records its throughput only once a refill's is factored."""
    now = 1000.0
    monkeypatch.setattr("factortool.cli.main.time", fake_time(monotonic=lambda: now))
    backend = FakeBackend(assigns_work=False)
    numbers = [make_number(n) for n in (4, 6, 8)]
    refills = make_refills(tmp_path, backend, numbers, batch_size=3)
    numbers[0].prime_factors = [2, 2]
    numbers[0].composite_factors = []

    now += 3600.0
    _ = refills.more(holding(*numbers[1:]))

    assert not batch_recorded(tmp_path)


def stored_measurement(tmp_path: Path) -> BatchMeasurement:
    """Read the one batch measurement a run in the directory stored.

    Returns:
        BatchMeasurement: The measurement.
    """
    database = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        with database.transaction() as db:
            (measurement,) = load_measurements(db)
    finally:
        database.close()

    return measurement


@pytest.mark.parametrize(("idle", "seconds"), [(3600.0, 10.0), (0.0, 3610.0)])
def test_the_throughput_leaves_out_the_time_a_refill_left_the_cpus_idle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, idle: float, seconds: float
) -> None:
    """Test that a refill's wait isn't counted in the throughput while no job ran, as a batch's fetch isn't.

    While jobs run, the numbers in hand are factored meanwhile, so the wait counts.
    """
    now = 1000.0
    monkeypatch.setattr("factortool.cli.main.time", fake_time(monotonic=lambda: now))
    backend = FakeBackend(assigns_work=False)
    fetch = backend.fetch

    def slow_fetch(criteria: FetchCriteria) -> set[Number]:
        nonlocal now
        now += 3600.0
        return fetch(criteria)

    monkeypatch.setattr(backend, "fetch", slow_fetch)
    number = make_number(4)
    refills = make_refills(tmp_path, backend, [number], batch_size=1)

    _ = refills.more(Refill(frozenset({number}), None, threading.Event(), idle=lambda: idle))
    now += 10.0
    number.prime_factors = [2, 2]
    number.composite_factors = []
    _ = refills.more(holding())

    database = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        with database.transaction() as db:
            (measurement,) = load_measurements(db)
    finally:
        database.close()

    assert measurement.numbers == pytest.approx(1.0)
    assert measurement.seconds == pytest.approx(seconds)


def test_a_refill_explores_what_it_adds_taking_over_the_last_explorer(tmp_path: Path) -> None:
    """Test that a refill's explorer adds only its numbers' budget to what the last one had, keeping what it spent.

    The sizes assessed are those of every number the model decides for, and after a refit, only the refill's.
    """
    backend = FakeBackend(assigns_work=False)
    going = make_number(1000003 * 1000033)
    refitted = make_model()
    refresher = StubRefresher(assessing=make_model())
    refills = make_refills(tmp_path, backend, [going], refresher=refresher, batch_size=2)

    first = refills.more(holding(going)) or set()
    explorer = refills._model._explorer

    assert refresher.assessed[-1] == sorted(len(str(n)) for x in (going, *first) for n in x.composite_factors)
    assert isinstance(explorer, Explorer)

    explorer.spent = 1.0
    backend.fetched = [110]
    second = refills.more(holding(going, *first)) or set()
    carried = refills._model._explorer

    assert isinstance(carried, Explorer)
    assert carried is not explorer
    assert carried.spent == pytest.approx(1.0)
    assert carried.budget >= explorer.budget

    refresher.models.append(refitted)
    backend.fetched = [112]
    third = refills.more(holding(going, *first, *second)) or set()

    assert refresher.assessed[-1] == sorted(len(str(n)) for x in third for n in x.composite_factors)
    assert isinstance(refitted._explorer, Explorer)
    assert not refitted._explorer.spent
    assert refills._model is refitted


def test_a_refill_that_cant_be_assessed_keeps_the_explorer(tmp_path: Path) -> None:
    """Test that the numbers in hand keep exploring as they were when a refill's sizes couldn't be assessed."""
    backend = FakeBackend(assigns_work=False)
    refills = make_refills(tmp_path, backend)
    explorer = cast("Explorer", Mock())
    refills._model.explore_with(explorer)

    _ = refills.more(holding())

    assert refills._model._explorer is explorer


def test_results_no_longer_sent_stop_the_refills(tmp_path: Path) -> None:
    """Test that a continuous run fetches nothing more once its results are no longer being sent."""
    backend = FakeBackend(assigns_work=False)
    backend.sending = False
    refills = make_refills(tmp_path, backend)

    assert refills.more(holding()) is None
    assert backend.requested == []
    assert backend.retried == 0


def test_a_refill_takes_up_a_refitted_model(tmp_path: Path) -> None:
    """Test that the numbers fetched after a refit decide with the model refitted."""
    backend = FakeBackend(assigns_work=False)
    refitted = make_model()
    refills = make_refills(tmp_path, backend, refresher=StubRefresher(refitted))

    _ = refills.more(holding())
    _ = refills.more(holding())

    assert backend.models == [refitted]


def test_an_interrupt_stops_the_refills(tmp_path: Path) -> None:
    """Test that a continuous run fetches nothing more once interrupted."""
    backend = FakeBackend(assigns_work=False)
    interrupts = InterruptState()
    interrupts._level = 1
    refills = make_refills(tmp_path, backend, interrupts=interrupts)

    assert refills.more(holding()) is None
    assert backend.requested == []


def test_a_refused_fetch_stops_the_refills(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a fetch the backend refuses stops the refills, leaving the numbers in hand to finish."""
    backend = FakeBackend(assigns_work=False)
    fetch = Mock(side_effect=PermanentHttpError("forbidden"))
    monkeypatch.setattr(backend, "fetch", fetch)
    refills = make_refills(tmp_path, backend)

    assert refills.more(holding()) is None
    assert refills.more(holding()) is None
    assert refills.refused
    fetch.assert_called_once()


def test_state_that_cant_be_saved_stops_the_refills(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a refill whose accounting fails fetches nothing, as the run's results may not be kept."""
    backend = FakeBackend(assigns_work=False)
    monkeypatch.setattr("factortool.cli.main.tool_failures.save", Mock(side_effect=OSError("disk full")))
    refills = make_refills(tmp_path, backend)

    assert refills.more(holding()) is None
    assert backend.requested == []


def test_the_end_of_a_continuous_run_accounts_for_every_number_in_hand(tmp_path: Path) -> None:
    """Test that the numbers left as a continuous run ends are summarized and reported, and the process ended."""
    backend = FakeBackend(assigns_work=False)
    refresher = StubRefresher()
    partial = Number(30, make_config(), make_model(), backend)
    partial.prime_factors = [2]
    partial.composite_factors = [15]
    refills = make_refills(tmp_path, backend, [partial], refresher=refresher)

    refills.finish()

    assert refills.in_hand == set()
    assert backend.submitted == [30]
    assert refresher.closed


def test_an_engine_refilled_factors_and_accounts_for_every_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that an engine refilled by a continuous run's refills factors each number fetched, and accounts for all."""
    backend = FakeBackend(assigns_work=False)
    interrupts = InterruptState()
    fetch = backend.fetch
    factored: list[int] = []

    def fetch_then_stop(criteria: FetchCriteria) -> set[Number]:
        if len(backend.requested) == len(FETCHED) - 1:
            interrupts._level = 1

        backend.fetched = [FETCHED[len(backend.requested)]]
        return fetch(criteria)

    def factor_yafu_direct(self: Number) -> None:
        factored.append(self.n)
        self.prime_factors = [self.n]
        self.composite_factors = []

    monkeypatch.setattr(backend, "fetch", fetch_then_stop)
    monkeypatch.setattr("factortool.number.Number.factor_yafu_direct", factor_yafu_direct, raising=True)
    given = make_number(102)
    refills = make_refills(tmp_path, backend, [given], interrupts=interrupts)
    engine = FactorEngine(make_config(factoring_mode="yafu", max_threads=2), interrupts)

    try:
        assert engine.run([given], source=refills) == EngineStatus.SUCCESS
    finally:
        refills.finish()

    assert sorted(factored) == [102, *FETCHED]
    assert refills.in_hand == set()


def test_a_continuous_run_gives_the_engine_its_refills(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a continuous run hands the engine a source to refill from, ending with the status a refusal gives."""
    backend = FakeBackend(assigns_work=False)
    fetch = Mock(side_effect=[{make_number(104)}, PermanentHttpError("forbidden")])
    monkeypatch.setattr(backend, "fetch", fetch)
    monkeypatch.setattr("factortool.cli.main.ModelRefresher", Mock(return_value=StubRefresher()), raising=True)

    def run(_numbers: Collection[Number], _limits: TimeLimits, source: Refills) -> EngineStatus:
        assert source.more(holding()) is None
        return EngineStatus.SUCCESS

    status, close = run_main(monkeypatch, tmp_path, Mock(side_effect=run), backend=backend, arguments=["--continuous"])

    assert status == ExitStatus.PERMANENT_HTTP_ERROR
    assert fetch.call_count == 2
    close.assert_called_once_with()
