# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Shared fixtures for factortool tests."""

from __future__ import annotations

import sys

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

import pytest

from factortool.database import StateDatabase
from factortool.tools import tool_failures

from .helpers import close_state_databases

# The reaper runs only on POSIX platforms, and can't be imported on Windows.
collect_ignore = ["test_reaper.py"] if sys.platform == "win32" else []


# Every test that reaches a tool would otherwise have to ask for this.
@pytest.fixture(autouse=True)  # ruff: ignore[pytest-fixture-autouse] (See the comment above)
def _fresh_tool_failures() -> None:
    """Keep the tool failures of one test from counting toward another's."""
    tool_failures.reset()


@pytest.fixture(autouse=True)  # ruff: ignore[pytest-fixture-autouse] (Any test may open a configuration's database)
def _close_state_databases() -> Generator[None]:
    """Close the databases a test opened through state_database once it ends.

    Yields:
        None: Control, for the duration of the test.
    """
    yield
    close_state_databases()


@pytest.fixture
def database(tmp_path: Path) -> Generator[StateDatabase]:
    """Provide an empty state database in the test's temporary directory.

    Yields:
        StateDatabase: The database, closed once the test ends.
    """
    state = StateDatabase(tmp_path / "state" / "factortool.db")

    try:
        yield state
    finally:
        state.close()
