# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for importing the state files written before the state database."""

from __future__ import annotations

import json
import time

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from pathlib import Path

    from factortool.config import Config
    from factortool.database import StateDatabase

import pytest

from loguru import logger

from factortool.assignments import AssignmentStore
from factortool.batch import BatchKey, load_measurements
from factortool.legacy import import_legacy_state
from factortool.progress import CompositeProgress, schedule_work
from factortool.submissions import Submission, SubmissionStore
from factortool.tools import ToolFailures, YafuError

from .helpers import make_config


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Provide a configuration whose state directory is the database fixture's.

    Returns:
        Config: The configuration.
    """
    (tmp_path / "state").mkdir(exist_ok=True)
    return make_config(state_path=str(tmp_path / "state"))


def test_nothing_happens_without_old_state(database: StateDatabase, config: Config) -> None:
    """Test that a state directory without old files imports nothing."""
    import_legacy_state(database, config)

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM tool_failure_streaks").fetchone() == (0,)


def test_tool_failure_streaks_are_imported(database: StateDatabase, config: Config) -> None:
    """Test that the saved failure streaks carry over, and the old file is removed."""
    _ = config.tool_state_path.write_text(json.dumps({"streaks": {"ECM": 2, "SIQS": 0}}), encoding="utf-8")

    import_legacy_state(database, config)

    assert not config.tool_state_path.exists()
    failures = ToolFailures()
    failures.load(database)

    with pytest.raises(YafuError, match="ECM has failed 3 times in a row"):
        failures.failed(YafuError, "ECM", "it broke")


def test_batch_measurements_are_imported(database: StateDatabase, config: Config) -> None:
    """Test that the measured throughputs carry over, and the old file is removed."""
    key = BatchKey(factoring_mode="standard", max_threads=2, min_digits=60, max_digits=70, sequential=True)
    measurement = {"key": key.model_dump(), "last_update": time.time(), "numbers": 5.0, "seconds": 10.0}
    state = {"measurements": [measurement | {"largest_batch": 3}]}
    _ = config.batch_state_path.write_text(json.dumps(state), encoding="utf-8")

    import_legacy_state(database, config)

    assert not config.batch_state_path.exists()

    with database.transaction() as db:
        (imported,) = load_measurements(db)

    assert (imported.key, imported.numbers, imported.seconds, imported.largest_batch) == (key, 5.0, 10.0, 3)


def test_assignments_are_imported_with_ecm_levels_as_the_schedules_work(
    database: StateDatabase, config: Config
) -> None:
    """Test that assignments carry over, each ECM level reached becoming the current schedule's curves at its B1."""
    expires_at = time.time() + 3600.0
    progress = [{"n": 1001, "completed": ["tf", "rho"], "ecm_level": 12}, {"n": 1003}]
    assignments = [
        {"n": 15015 * 1003, "expires_at": expires_at, "factors": [3, 5, 1001, 1003], "progress": progress},
        {"n": 101, "expires_at": expires_at},
    ]
    state = {"last_update": time.time(), "backend": "mersenne_ca", "assignments": assignments}
    _ = config.assignment_state_path.write_text(json.dumps(state), encoding="utf-8")

    import_legacy_state(database, config)

    assert not config.assignment_state_path.exists()
    small, large = AssignmentStore(database, "mersenne_ca").load()

    assert (small.n, small.factors, small.progress) == (101, (), ())
    assert large.factors == (3, 5, 1001, 1003)
    assert large.progress == (
        CompositeProgress(n=1001, completed=frozenset({"tf", "rho"}), ecm_work=schedule_work(12)),
        CompositeProgress(n=1003),
    )
    assert large.progress[0].ecm_level == 12


def journal_line(backend: str, **record: object) -> str:
    """Format a line of the pending submissions journal.

    Returns:
        str: The line, with its newline.
    """
    return json.dumps({"backend": backend, **record}) + "\n"


def test_pending_submissions_are_imported(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, config: Config
) -> None:
    """Test that the journal is replayed, so only unresolved submissions and rate limits carry over."""
    fifteen = Submission(n=15, prime_factors=(3, 5), composite_factors=(), expires_at=1.0).model_dump()
    partial = Submission(n=15015, prime_factors=(3, 5), composite_factors=(1001,), expires_at=2.0).model_dump()
    complete = Submission(n=15015, prime_factors=(3, 5, 7, 11, 13), composite_factors=(), expires_at=3.0)
    rate_limited_until = time.time() + 600.0
    lines = [
        journal_line("factordb", submission=fifteen),
        journal_line("factordb", submission=partial),
        journal_line("factordb", resolved=fifteen),
        journal_line("factordb", submission=complete.model_dump()),
        journal_line("factordb", resolved=partial),
        journal_line("mersenne_ca", submission=fifteen),
        journal_line("factordb", rate_limited_until=rate_limited_until),
        '{"backend":"factordb","submission":{"n":21,"prime_f',
    ]
    _ = config.pending_submissions_path.write_text("".join(lines), encoding="utf-8")

    warning = Mock()
    monkeypatch.setattr("factortool.legacy.logger.warning", warning, raising=True)

    import_legacy_state(database, config)

    assert not config.pending_submissions_path.exists()
    warning.assert_called_once_with("Ignoring {} in the pending submissions", "1 unreadable line")
    store = SubmissionStore(database, "factordb")

    assert store.load() == [complete]
    assert store.rate_limited_until == rate_limited_until
    assert [x.n for x in SubmissionStore(database, "mersenne_ca").load()] == [15]


@pytest.mark.parametrize(
    ("setting", "content"),
    [
        ("tool_state_path", b"not json"),
        ("tool_state_path", b'{"streaks": {"ECM": -1}}'),
        ("tool_state_path", b"\xff"),
        ("tool_state_path", b'{"streaks": []}'),
        ("batch_state_path", b'{"measurements": [{"key": {}}]}'),
        ("assignment_state_path", b"{not json"),
        (
            "assignment_state_path",
            b'{"last_update": 1.0, "backend": "mersenne_ca", "assignments": [{"n": 1, "expires_at": 1.0}]}',
        ),
        # Valid on its own, but with the progress on a composite twice, which the database refuses.
        (
            "assignment_state_path",
            (
                b'{"last_update": 1.0, "backend": "mersenne_ca", "assignments": [{"n": 1002001, "expires_at": 1.0, '
                b'"factors": [1001, 1001], "progress": [{"n": 1001}, {"n": 1001}]}]}'
            ),
        ),
    ],
)
def test_an_unreadable_file_is_discarded(database: StateDatabase, config: Config, setting: str, content: bytes) -> None:
    """Test that a damaged or outdated file costs the state it held rather than the run, and is removed."""
    path = cast("Path", getattr(config, setting))
    _ = path.write_bytes(content)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        import_legacy_state(database, config)
    finally:
        logger.remove(sink)

    assert not path.exists()
    assert any(x.startswith("Discarding unreadable") for x in messages)
    assert not any(x.startswith("Moved") for x in messages)

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM tool_failure_streaks").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM batch_measurements").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM assignments").fetchone() == (0,)


def test_a_file_that_cannot_be_removed_is_imported_again_harmlessly(
    database: StateDatabase, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a file is removed only after its import is committed, and importing it again changes nothing."""
    _ = config.tool_state_path.write_text(json.dumps({"streaks": {"ECM": 2}}), encoding="utf-8")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr("pathlib.Path.unlink", refuse)

        with pytest.raises(PermissionError):
            import_legacy_state(database, config)

    assert config.tool_state_path.exists()
    import_legacy_state(database, config)

    assert not config.tool_state_path.exists()

    with database.transaction() as db:
        assert db.execute("SELECT method, streak FROM tool_failure_streaks").fetchall() == [("ECM", 2)]


@pytest.mark.parametrize(
    "content",
    [
        b'{"last_update": 1.0, "min_digits": 60, "skip_count": 0, "items_per_second": 0.5}',
        b'{"last_update": 1.0, "key": {"backend": "factordb"}, "items_per_second": 0.5}',
    ],
    ids=["0.1.0", "development"],
)
def test_a_single_rate_batch_state_is_removed_with_an_explanation(
    database: StateDatabase, config: Config, content: bytes
) -> None:
    """Test that the batch state of an earlier version is removed with a note saying why, rather than a warning."""
    _ = config.batch_state_path.write_bytes(content)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{level} {message}")

    try:
        import_legacy_state(database, config)
    finally:
        logger.remove(sink)

    assert not config.batch_state_path.exists()
    expected = (
        f"INFO Removed the batch state at {config.batch_state_path}: it is from an earlier version that measured a "
        "single rate for every selection of work, which doesn't carry over, so batch sizes will be measured afresh\n"
    )
    assert messages == [expected]

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM batch_measurements").fetchone() == (0,)
