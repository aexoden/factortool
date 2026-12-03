# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for importing the state files written before the state database."""

from __future__ import annotations

import json
import time

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path

    from factortool.config import Config
    from factortool.database import StateDatabase

import pytest

from loguru import logger

from factortool.batch import BatchKey, load_measurements
from factortool.legacy import import_legacy_state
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


@pytest.mark.parametrize(
    ("setting", "content"),
    [
        ("tool_state_path", b"not json"),
        ("tool_state_path", b'{"streaks": {"ECM": -1}}'),
        ("tool_state_path", b"\xff"),
        ("tool_state_path", b'{"streaks": []}'),
        ("batch_state_path", b'{"last_update": 1.0, "key": {}, "items_per_second": 1.0}'),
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
