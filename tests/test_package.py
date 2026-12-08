# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for what importing the package sets up."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from typing import cast

import pytest

from factortool import BLAS_THREAD_SETTINGS

# What a child process prints: the BLAS settings once it has imported a module that imports numpy.
_SHOW_SETTINGS = f"""
import json, os
import factortool.costs
print(json.dumps({{name: os.environ.get(name) for name in {BLAS_THREAD_SETTINGS!r}}}))
"""


def _settings(env: dict[str, str]) -> dict[str, str | None]:
    """Give the BLAS settings a fresh process has after importing factortool's modules, from an environment.

    Returns:
        dict[str, str | None]: Each setting's value.
    """
    output = subprocess.run(
        [sys.executable, "-c", _SHOW_SETTINGS], env=env, capture_output=True, text=True, check=True, timeout=60
    ).stdout

    return cast("dict[str, str | None]", json.loads(output))


def test_numpys_blas_runs_on_one_thread_unless_told_otherwise() -> None:
    """Test that each BLAS's threads are limited to one, a value the user set kept."""
    env = {k: v for k, v in os.environ.items() if k not in BLAS_THREAD_SETTINGS}

    assert _settings(env) == dict.fromkeys(BLAS_THREAD_SETTINGS, "1")
    assert _settings({**env, "OPENBLAS_NUM_THREADS": "4"})["OPENBLAS_NUM_THREADS"] == "4"


def test_an_empty_blas_setting_is_taken_as_unset() -> None:
    """Test that a BLAS setting set empty, which the libraries take as unset, is limited to one thread too."""
    env = {k: v for k, v in os.environ.items() if k not in BLAS_THREAD_SETTINGS}

    assert _settings({**env, "OPENBLAS_NUM_THREADS": ""})["OPENBLAS_NUM_THREADS"] == "1"


@pytest.mark.skipif(sys.platform != "linux", reason="Counts the process's threads in /proc")
def test_numpy_starts_no_threads_of_its_own() -> None:
    """Test that numpy, once factortool's modules have loaded it, multiplies matrices without starting threads."""
    env = {k: v for k, v in os.environ.items() if k not in BLAS_THREAD_SETTINGS}
    script = (
        "import os; import factortool.costs; import numpy as np; a = np.ones((500, 500)); _ = a @ a; "
        "print(len(os.listdir('/proc/self/task')))"
    )
    output = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True, timeout=60
    ).stdout

    assert output.strip() == "1"
