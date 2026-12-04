# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the analyzer."""

from __future__ import annotations

import json
import sys

from typing import TYPE_CHECKING
from unittest.mock import Mock, call

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

import pytest

from loguru import logger

from factortool.analyzer.main import NO_DATA_EXIT_STATUS, main
from factortool.constants import ECM_MIN_LEVEL
from factortool.exit_status import ExitStatus
from factortool.stats import FactoringStats

DIGITS = 50


def analyze(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    *arguments: str,
    digits: int = DIGITS,
    settings: Mapping[str, object] | None = None,
) -> list[str]:
    """Run the analyzer for a digit count against the statistics in tmp_path, with any extra arguments and settings.

    Returns:
        list[str]: The lines of the output, without their leading and trailing whitespace.
    """
    config = {
        "backend": "factordb",
        "max_threads": 1,
        "state_path": str(tmp_path),
        "yafu_path": "yafu",
        **(settings or {}),
    }
    config_path = tmp_path / "config.json"
    _ = config_path.write_text(json.dumps(config), encoding="utf-8")

    monkeypatch.setattr(
        sys, "argv", ["analyzer", "--config-path", str(config_path), "--digits", str(digits), *arguments]
    )
    monkeypatch.setattr("factortool.analyzer.main.setup_logger", Mock(), raising=True)

    main()

    return [line.strip() for line in capsys.readouterr().out.splitlines()]


def run_analyzer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    stats: FactoringStats,
    *arguments: str,
) -> list[str]:
    """Run the analyzer for DIGITS against the given statistics, with any extra arguments.

    Returns:
        list[str]: The lines of the ECM table, without their leading and trailing whitespace.
    """
    stats.save_data()

    lines = analyze(monkeypatch, capsys, tmp_path, *arguments)

    return lines[lines.index("Stopping ECM after doing the given level averages:") + 2 :]


def add_ecm_runs(stats: FactoringStats, level: int, runs: int = 1024, threads: int = 1) -> None:
    """Record ECM runs at a level that take one second and find a factor half of the time."""
    for run in range(runs):
        stats.update_ecm(DIGITS, level, threads, 1.0, success=run % 2 == 0)


@pytest.mark.parametrize("digits", ["0", "-5", "many"])
def test_an_unusable_digit_count_is_rejected(monkeypatch: pytest.MonkeyPatch, digits: str) -> None:
    """Test that a digit count no number could have is refused as invalid input."""
    monkeypatch.setattr(sys, "argv", ["analyzer", "--digits", digits])
    monkeypatch.setattr("factortool.analyzer.main.setup_logger", Mock(), raising=True)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], [call(None), call("WARNING")]), (["--log-level", "debug"], [call("DEBUG"), call("DEBUG")])],
    ids=["configured", "overridden"],
)
def test_the_log_level_option_overrides_the_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], expected: list[object]
) -> None:
    """Test that logging is set up before the configuration is read, then at the configured level unless overridden."""
    config = {
        "backend": "factordb",
        "log_level": "warning",
        "max_threads": 1,
        "state_path": str(tmp_path),
        "yafu_path": "yafu",
    }
    config_path = tmp_path / "config.json"
    _ = config_path.write_text(json.dumps(config), encoding="utf-8")
    setup_logger = Mock()
    monkeypatch.setattr(sys, "argv", ["analyzer", "--config-path", str(config_path), "--digits", str(DIGITS), *argv])
    monkeypatch.setattr("factortool.analyzer.main.setup_logger", setup_logger, raising=True)

    # Without any statistics, the analyzer exits once the configuration has been read.
    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == NO_DATA_EXIT_STATUS
    assert setup_logger.call_args_list == expected


def test_ecm_levels_beyond_a_gap_are_shown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a level with no data is marked as skipped, rather than ending the table."""
    stats = FactoringStats(tmp_path / "stats.json")
    stats.update_final("siqs", DIGITS, 1, 10.0)
    add_ecm_runs(stats, ECM_MIN_LEVEL)
    add_ecm_runs(stats, ECM_MIN_LEVEL + 1)
    add_ecm_runs(stats, ECM_MIN_LEVEL + 5, runs=4)

    rows = [line.split() for line in run_analyzer(monkeypatch, capsys, tmp_path, stats)]

    # The first unmeasured level is being done to collect data, so it is shown as the current cutoff.
    assert rows[:6] == [
        ["none", "-", "-", "-", "10.000s", "N/A"],
        ["2", "1024", "1.000s", "50.000%", "6.000s", "N/A"],
        ["3", "1024", "1.000s", "50.000%", "4.000s", "N/A", "<-", "optimal"],
        ["..."],
        ["7", "4", "1.000s", "50.000%", "N/A", "N/A"],
        ["..."],
    ]
    assert rows[6][:2] == ["13", "0"]
    assert rows[6][-2:] == ["<-", "current"]


def test_ecm_levels_are_shown_without_data_for_the_first_levels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that data starting partway through the levels is analyzed from there, noting what is missing."""
    stats = FactoringStats(tmp_path / "stats.json")
    stats.update_final("siqs", DIGITS, 1, 10.0)
    add_ecm_runs(stats, 20)
    add_ecm_runs(stats, 21)

    lines = run_analyzer(monkeypatch, capsys, tmp_path, stats)

    assert [line.split() for line in lines[:4]] == [
        ["none", "-", "-", "-", "10.000s", "N/A"],
        ["..."],
        ["20", "1024", "1.000s", "50.000%", "6.000s", "N/A"],
        ["21", "1024", "1.000s", "50.000%", "4.000s", "N/A", "<-", "optimal"],
    ]
    assert "There is no ECM data below level 20. The From ECM times assume the levels before it are done." in lines
    assert "The Overall times can't be estimated without data for those levels." in lines
    assert (
        "The From ECM and Overall times, and the cutoffs, run until the number first splits. They leave out any"
        in lines
    )
    assert "Optimal ECM cutoff: 21" in lines


def test_the_thread_count_option_selects_the_statistics_analyzed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the statistics gathered with the given thread count are analyzed, rather than single-threaded ones."""
    stats = FactoringStats(tmp_path / "stats.json")
    stats.update_final("siqs", DIGITS, 4, 10.0)
    add_ecm_runs(stats, ECM_MIN_LEVEL, threads=4)

    rows = [line.split() for line in run_analyzer(monkeypatch, capsys, tmp_path, stats, "--threads", "4")]

    assert rows[:2] == [
        ["none", "-", "-", "-", "10.000s", "N/A"],
        ["2", "1024", "1.000s", "50.000%", "6.000s", "N/A", "<-", "optimal"],
    ]


def test_single_threaded_statistics_are_analyzed_whatever_max_threads_is(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer reports the statistics factortool decides from, rather than those of max_threads."""
    stats = FactoringStats(tmp_path / "stats.json")
    stats.update_final("siqs", DIGITS, 1, 10.0)
    stats.update_final("siqs", DIGITS, 4, 99.0)
    stats.save_data()

    lines = analyze(monkeypatch, capsys, tmp_path, settings={"max_threads": 4})

    assert any(line.split()[:3] == ["SIQS", "1", "10.000s"] for line in lines)


@pytest.mark.parametrize("threads", ["0", "-3", "many"])
def test_an_unusable_thread_count_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, threads: str) -> None:
    """Test that a thread count no run could use is refused before the statistics are opened."""
    config = {"backend": "factordb", "max_threads": 1, "state_path": str(tmp_path), "yafu_path": "yafu"}
    config_path = tmp_path / "config.json"
    _ = config_path.write_text(json.dumps(config), encoding="utf-8")
    factoring_stats = Mock()
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyzer", "--config-path", str(config_path), "--digits", str(DIGITS), "--threads", threads],
    )
    monkeypatch.setattr("factortool.analyzer.main.setup_logger", Mock(), raising=True)
    monkeypatch.setattr("factortool.analyzer.main.FactoringStats", factoring_stats, raising=True)

    with pytest.raises(SystemExit) as raised:
        main()

    assert raised.value.code == ExitStatus.INVALID_INPUT
    factoring_stats.assert_not_called()


def test_an_invalid_statistics_file_is_rejected(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a statistics file that can't be read as statistics is refused, with the status of invalid input."""
    _ = (tmp_path / "stats.json").write_text("not statistics", encoding="utf-8")
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="ERROR")

    try:
        with pytest.raises(SystemExit) as raised:
            _ = analyze(monkeypatch, capsys, tmp_path)
    finally:
        logger.remove(sink)

    assert raised.value.code == ExitStatus.INVALID_INPUT
    assert len(messages) == 1
    assert "is invalid or incompatible" in messages[0]


@pytest.mark.parametrize(
    ("digits", "settings", "final_times", "expected"),
    [
        (
            60,
            {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True, "use_nfs_yafu": True},
            {"siqs": 10.0, "nfs_cado": 20.0},
            [
                "SIQS             1    10.000s  selected",
                "CADO-NFS         1    20.000s  eligible",
                "YAFU NFS         0        N/A  not used (below minimum of 85 digits)",
            ],
        ),
        (
            90,
            {"cado_nfs_path": "cado-nfs.py", "max_siqs_digits": 80, "use_nfs_cado": True, "use_nfs_yafu": True},
            {"nfs_cado": 100.0, "nfs_yafu": 50.0},
            [
                "SIQS             0        N/A  not used (above max_siqs_digits of 80)",
                "CADO-NFS         1   100.000s  eligible",
                "YAFU NFS         1    50.000s  selected",
            ],
        ),
    ],
    ids=["nfs_too_small", "siqs_too_large"],
)
def test_each_final_method_is_shown_with_whether_it_is_used(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    digits: int,
    settings: Mapping[str, object],
    final_times: Mapping[str, float],
    expected: list[str],
) -> None:
    """Test that a final method is shown as selected, eligible, or not used along with the reason it isn't."""
    stats = FactoringStats(tmp_path / "stats.json")

    for method, final_time in final_times.items():
        stats.update_final(method, digits, 1, final_time)

    stats.save_data()

    lines = analyze(monkeypatch, capsys, tmp_path, digits=digits, settings=settings)

    table = lines.index("Final factoring methods:") + 2
    assert lines[table : table + 3] == expected


def test_the_single_threaded_methods_and_yafu_are_summarized(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the trial factoring, rho, P-1 and direct YAFU averages are shown, with no ECM cutoff yet estimated."""
    stats = FactoringStats(tmp_path / "stats.json")

    for method in ("tf", "rho", "pm1"):
        stats.update_probability(DIGITS, method, 1, 0.5, success=True)
        stats.update_probability(DIGITS, method, 1, 1.5, success=False)

    stats.update_probability(DIGITS, "yafu", 1, 4.0, success=True)
    stats.save_data()

    lines = analyze(monkeypatch, capsys, tmp_path)

    assert lines[:3] == [
        "Average time for 2 trial factoring runs with a 50.000% success rate is 1.000s",
        "Average time for 2 rho runs with a 50.000% success rate is 1.000s",
        "Average time for 2 P-1 runs with a 50.000% success rate is 1.000s",
    ]
    assert "Average time for YAFU (direct) is 4.000s" in lines
    assert lines[-2:] == [
        "Optimal ECM cutoff: N/A (insufficient data)",
        f"Current ECM cutoff: {DIGITS // 3} (initial estimate; insufficient data)",
    ]


def test_a_current_cutoff_at_the_optimal_one_is_shown_without_a_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a cutoff that isn't extended beyond the optimal one is shown plainly."""
    stats = FactoringStats(tmp_path / "stats.json")
    stats.update_final("siqs", DIGITS, 1, 10.0)
    add_ecm_runs(stats, ECM_MIN_LEVEL)

    # A level slower than the final method is never run to collect data.
    for _ in range(4):
        stats.update_ecm(DIGITS, ECM_MIN_LEVEL + 1, 1, 20.0, success=False)

    lines = run_analyzer(monkeypatch, capsys, tmp_path, stats)

    assert lines[-2:] == [f"Optimal ECM cutoff: {ECM_MIN_LEVEL}", f"Current ECM cutoff: {ECM_MIN_LEVEL}"]
