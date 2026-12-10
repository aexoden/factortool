# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the analyzer."""

from __future__ import annotations

import json
import math
import sqlite3
import sys

from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

import pytest

from loguru import logger

from factortool.analyzer import main as analyzer_main
from factortool.analyzer.main import NO_DATA_EXIT_STATUS, main
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import ECM_B1_WINDOW, NEAR_DIGITS
from factortool.database import StateDatabase
from factortool.exit_status import ExitStatus
from factortool.model import Estimate
from factortool.runs import cpu_model

from .test_model import REALISTIC_SIZES, realistic_runs, siqs_cost

DIGITS = 60


def write_config(tmp_path: Path, settings: Mapping[str, object] | None = None) -> Path:
    """Write a configuration keeping its state in tmp_path.

    Returns:
        Path: The configuration file.
    """
    config = {"backend": "factordb", "max_threads": 1, "state_path": str(tmp_path), "yafu_path": "yafu"}
    path = tmp_path / "config.json"
    _ = path.write_text(json.dumps({**config, **(settings or {})}), encoding="utf-8")

    return path


def record_tuning(
    tmp_path: Path, *, siqs: bool = True, sizes: range = REALISTIC_SIZES, siqs_sizes: Collection[int] | None = None
) -> None:
    """Record realistic tuning runs of each step, but SIQS only if asked, at the given sizes, made on this machine."""
    database = StateDatabase(tmp_path / "factortool.db")
    runs = [
        run
        for run in realistic_runs()
        if run.digits in sizes
        and (run.step.method != "siqs" or (siqs and (siqs_sizes is None or run.digits in siqs_sizes)))
    ]

    try:
        with database.transaction() as db:
            _ = db.execute(
                "INSERT INTO sessions (id, started_at, backend, factoring_mode, cpu_model, yafu_version) "
                "VALUES (1, 0, 'tune', 'standard', ?, '3')",
                (cpu_model(),),
            )
            _ = db.executemany(
                "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, tuning, "
                "outcome, ecm_b1, ecm_curves) VALUES (1, ?, ?, ?, 0, ?, 1, 1, 'no_factor', ?, ?)",
                [
                    (
                        run.step.method,
                        "1" + "0" * (run.digits - 2) + "1",
                        run.digits,
                        run.cost,
                        run.step.b1,
                        run.units if run.step.method == "ecm" else None,
                    )
                    for run in runs
                ],
            )
    finally:
        database.close()


def analyze(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    *arguments: str,
    settings: Mapping[str, object] | None = None,
) -> list[str]:
    """Run the analyzer for DIGITS against the state in tmp_path, with any extra arguments and settings.

    Returns:
        list[str]: The lines of the output, without their leading and trailing whitespace.
    """
    config_path = write_config(tmp_path, settings)
    monkeypatch.setattr(
        sys, "argv", ["analyzer", "--config-path", str(config_path), "--digits", str(DIGITS), *arguments]
    )
    monkeypatch.setattr("factortool.analyzer.main.setup_logger", Mock(), raising=True)

    main()

    return [line.strip() for line in capsys.readouterr().out.splitlines()]


def analyze_failing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, *arguments: str
) -> tuple[int | str | None, list[str]]:
    """Run the analyzer expecting it to exit, capturing what it logged.

    Returns:
        tuple[int | str | None, list[str]]: The exit status, and the messages logged.
    """
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        with pytest.raises(SystemExit) as raised:
            _ = analyze(monkeypatch, capsys, tmp_path, *arguments)
    finally:
        logger.remove(sink)

    return raised.value.code, [message.rstrip("\n") for message in messages]


def test_without_a_state_database_there_is_nothing_to_analyze(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer reports no data, rather than creating a state database to read nothing from."""
    status, messages = analyze_failing(monkeypatch, capsys, tmp_path)

    assert status == NO_DATA_EXIT_STATUS
    assert messages == [f"No tuning or production runs near {DIGITS} digits."]
    assert not (tmp_path / "factortool.db").exists()


def test_runs_far_from_the_size_are_nothing_to_analyze(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that runs only at sizes far from the one asked about leave nothing to analyze."""
    record_tuning(tmp_path, sizes=range(90, 100, 5))

    status, _ = analyze_failing(monkeypatch, capsys, tmp_path)

    assert status == NO_DATA_EXIT_STATUS


def test_the_steps_and_final_methods_are_shown_as_factortool_decides_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that each step is shown with its cost, chance and decision, and each final method with its status.

    CADO-NFS, never run, is explored at this size, where a first run is short, though it may cost far more than SIQS.
    """
    record_tuning(tmp_path)

    lines = analyze(monkeypatch, capsys, tmp_path, settings={"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True})

    assert lines[0] == f"Factoring a {DIGITS}-digit composite from factordb:"
    steps = lines[lines.index("Steps, for a fresh composite whose earlier steps found nothing:") + 2 :]
    assert steps[0].split()[:4] == ["TF", "0.002s", "12", "runs"]
    assert steps[0].endswith("run")
    # A level of ECM rests on the runs of ECM near both its B1 and the size, of every B1 near its own.
    b1 = ECM_CURVES[ECM_MIN_LEVEL][1]
    near = sum(
        1
        for run in realistic_runs()
        if run.step.method == "ecm"
        and abs(run.digits - DIGITS) <= NEAR_DIGITS
        and abs(math.log((run.step.b1 or 1) / b1)) < ECM_B1_WINDOW
    )
    ecm = next(line for line in steps if line.startswith(f"ECM t{ECM_MIN_LEVEL} "))
    assert ecm.split()[2:5] == [f"({ECM_CURVES[ECM_MIN_LEVEL][0]}", "x", f"B1={b1})"]
    assert ecm.split()[6:8] == [str(near), "runs"]
    assert near > len(REALISTIC_SIZES)

    finals = lines[lines.index("Final factoring methods:") + 2 :]
    assert finals[0].split()[2:4] == ["12", "runs"]
    assert finals[0].endswith("selected")
    assert float(finals[0].split()[1].removesuffix("s")) == pytest.approx(siqs_cost(DIGITS), rel=0.25)
    assert finals[0].split()[5] == "1"
    assert finals[0].split()[6] == finals[0].split()[1]
    assert finals[1] == f"CADO-NFS          N/A  none        {'-':<23}        1  {'-':>11}  explored (no runs at all)"
    assert finals[2] == (
        f"YAFU NFS          N/A  none        {'-':<23}        -  {'-':>11}  not used (use_nfs_yafu is disabled)"
    )
    assert finals[3] == (
        "A final method runs on the fewest threads, of 1, on which it is estimated to take at most 600s, its cost the "
        "CPU time it holds them for."
    )
    low, high = (float(x.removesuffix("s")) for x in finals[0].split()[4].split("-"))
    assert low < float(finals[0].split()[1].removesuffix("s")) < high
    assert any(line.startswith("Expected cost of completing a fresh composite:") for line in lines)
    assert "Pretesting elsewhere, fitted to factordb's composites: none 100.0%" in lines


def test_a_final_method_with_no_runs_selected_is_measured_as_it_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a final method with no cost near the size, which is selected, isn't explored, as it runs anyway."""
    record_tuning(tmp_path, siqs=False)

    lines = analyze(monkeypatch, capsys, tmp_path)

    assert f"SIQS              N/A  none        {'-':<23}        1  {'-':>11}  selected" in lines
    assert any(line.startswith("ECM t2") and line.endswith("run") for line in lines)
    assert "No final method has a cost near this size, so the built-in policy decides the steps." in lines
    assert any(line.startswith("Production explores nothing at this size: what is uncertain there (") for line in lines)


def test_a_final_method_to_be_explored_is_shown_with_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a final method production explores at a size is shown as explored, with why."""
    record_tuning(tmp_path)

    lines = analyze(
        monkeypatch, capsys, tmp_path, "--digits", "90", settings={"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True}
    )

    assert f"CADO-NFS          N/A  none        {'-':<23}        1  {'-':>11}  explored (no runs at all)" in lines
    assert (
        "Production explores CADO-NFS at this size in place of the method selected (no runs at all), within 5% of a "
        "batch's expected CPU time."
    ) in lines


def test_nothing_is_explored_with_no_share(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer says production explores nothing where explore_share is zero."""
    record_tuning(tmp_path)

    lines = analyze(
        monkeypatch,
        capsys,
        tmp_path,
        "--digits",
        "90",
        settings={"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True, "explore_share": 0.0},
    )

    assert f"CADO-NFS          N/A  none        {'-':<23}        1  {'-':>11}  eligible" in lines
    assert "Production explores nothing, as explore_share is 0 or the factoring mode is yafu." in lines


def test_a_cofactor_with_no_final_cost_is_given_as_the_reason_for_the_built_in_policy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer names a cofactor with no final method's cost as why the built-in policy decides.

    CADO-NFS has runs near the size, but SIQS, the only method for a cofactor below CADO-NFS's minimum, has none at or
    above such a cofactor.
    """
    record_tuning(tmp_path, siqs_sizes={40})
    database = StateDatabase(tmp_path / "factortool.db")

    try:
        with database.transaction() as db:
            _ = db.execute("UPDATE sessions SET cado_nfs_version = 'abc'")
            _ = db.executemany(
                "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, tuning, "
                "outcome) VALUES (1, 'nfs_cado', ?, ?, 0, 30.0, 1, 1, 'split')",
                [("1" + "0" * (d - 2) + "1", d) for d in (58, 60, 62) for _ in range(2)],
            )
    finally:
        database.close()

    lines = analyze(monkeypatch, capsys, tmp_path, settings={"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True})

    assert (
        "A cofactor its steps may leave has no final method's cost near its size, so the built-in policy decides "
        "the steps." in lines
    )


def test_theory_alone_is_noted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer says when the chances are from theory alone."""
    record_tuning(tmp_path)

    lines = analyze(monkeypatch, capsys, tmp_path, settings={"theoretical_chances": True})

    assert lines[-1] == "Chances are from theory alone, as theoretical_chances is set."


def test_another_backend_can_be_analyzed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that --backend analyzes another backend's composites, without that backend's settings, as it isn't used."""
    record_tuning(tmp_path)

    lines = analyze(monkeypatch, capsys, tmp_path, "--backend", "mersenne_ca")

    assert lines[0] == f"Factoring a {DIGITS}-digit composite from mersenne_ca:"


def test_a_composite_with_a_reported_pretest_can_be_analyzed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that --pretest-ratio analyzes a composite the backend reports pretested, from the first stage it leaves.

    A ratio of 0.25 is t15 at 60 digits, which reaches the schedule's first level of ECM, t15, so it starts at t16,
    after trial factoring, which always runs first.
    """
    record_tuning(tmp_path)

    lines = analyze(monkeypatch, capsys, tmp_path, "--pretest-ratio", "0.25")

    assert lines[0] == f"Factoring a {DIGITS}-digit composite from factordb, reported pretested to t15.0:"
    steps = lines[lines.index("Steps, for a composite pretested as reported whose earlier steps found nothing:") + 2 :]
    assert steps[0].startswith("TF ")
    assert steps[1].startswith(f"ECM t{ECM_MIN_LEVEL + 1} ")
    assert any(line.startswith("Expected cost of completing a composite pretested as reported:") for line in lines)


@pytest.mark.parametrize("ratio", ["0", "-0.1", "abc", "nan", "inf", "1.5"])
def test_a_pretest_ratio_must_be_positive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, ratio: str
) -> None:
    """Test that a pretest ratio that isn't a positive number is an invalid argument."""
    status, _ = analyze_failing(monkeypatch, capsys, tmp_path, "--pretest-ratio", ratio)

    assert status == ExitStatus.INVALID_INPUT


def test_the_threads_option_is_gone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that --threads, which chose among statistics no longer kept, is rejected."""
    status, _ = analyze_failing(monkeypatch, capsys, tmp_path, "--threads", "2")

    assert status == ExitStatus.INVALID_INPUT


def test_an_unusable_state_database_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a state database that can't be opened ends the analyzer as invalid input."""
    _ = (tmp_path / "factortool.db").write_bytes(b"not a database" * 100)

    status, _ = analyze_failing(monkeypatch, capsys, tmp_path)

    assert status == ExitStatus.INVALID_INPUT


def test_the_state_database_is_read_without_being_changed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the analyzer leaves the state database as it was, and refuses one of an older schema to upgrade."""
    record_tuning(tmp_path)
    path = tmp_path / "factortool.db"
    before = path.read_bytes()

    _ = analyze(monkeypatch, capsys, tmp_path)

    assert path.read_bytes() == before

    connection = sqlite3.connect(path)
    _ = connection.execute("PRAGMA user_version = 1")
    connection.close()

    status, messages = analyze_failing(monkeypatch, capsys, tmp_path)

    assert status == ExitStatus.INVALID_INPUT
    assert "an older version of factortool" in messages[0]


def test_yafu_modes_cost_is_shown_alongside(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the cost of YAFU's factor() in yafu mode, from production runs, is shown to compare with."""
    record_tuning(tmp_path)
    database = StateDatabase(tmp_path / "factortool.db")

    try:
        with database.transaction() as db:
            _ = db.executemany(
                "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, tuning, "
                "outcome) VALUES (1, 'yafu', ?, ?, 0, 4.0, 1, 0, 'split')",
                [("1" + "0" * (d - 2) + "1", d) for d in (58, 62) for _ in range(2)],
            )
    finally:
        database.close()

    lines = analyze(monkeypatch, capsys, tmp_path)

    assert any(
        line.startswith("YAFU's factor() in yafu mode, from production runs: 4.0") and "on 1 thread, taking 4.0" in line
        for line in lines
    )

    # Its runs include composites with no reported pretest, which YAFU's -work would let it skip.
    pretested = analyze(monkeypatch, capsys, tmp_path, "--pretest-ratio", "0.25")

    assert not any(line.startswith("YAFU's factor()") for line in pretested)


def test_runs_that_cant_be_fitted_are_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a failure to fit the costs ends the analyzer with a message, rather than a traceback."""
    record_tuning(tmp_path)
    monkeypatch.setattr("factortool.analyzer.main.FactoringModel.load", Mock(side_effect=ValueError("singular")))

    status, messages = analyze_failing(monkeypatch, capsys, tmp_path)

    assert status == ExitStatus.INVALID_INPUT
    assert "Unable to fit the costs" in messages[0]


def test_the_expected_cost_says_what_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that steps the built-in policy runs with no cost, which the expected cost can't include, are pointed out."""
    record_tuning(tmp_path)
    database = StateDatabase(tmp_path / "factortool.db")

    try:
        with database.transaction() as db:
            _ = db.execute("DELETE FROM runs WHERE method = 'rho'")
    finally:
        database.close()

    lines = analyze(monkeypatch, capsys, tmp_path)

    assert any(line.startswith("Rho") and line.endswith("run (built-in policy)") and "N/A" in line for line in lines)
    assert "It leaves out 1 step the built-in policy runs with no cost near this size." in lines


def test_a_first_step_with_no_cost_is_named_as_why_the_built_in_policy_decides(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that where the first step has no cost but a final method has, the step is named as the reason."""
    record_tuning(tmp_path)
    database = StateDatabase(tmp_path / "factortool.db")

    try:
        with database.transaction() as db:
            _ = db.execute("DELETE FROM runs WHERE method = 'tf'")
    finally:
        database.close()

    lines = analyze(monkeypatch, capsys, tmp_path)

    assert any(line.startswith("TF") and line.endswith("run (built-in policy)") for line in lines)
    assert "TF has no cost near this size, so the built-in policy decides the steps." in lines
    assert not any(line.startswith("No final method") for line in lines)


def test_a_cost_too_wide_for_its_column_is_shortened() -> None:
    """Test that a cost of a million seconds or more is shown to three significant digits, to fit its column."""
    format_range = analyzer_main._format_range

    assert format_range(Estimate(2.0, run_range=(1.5, 2.5))) == "1.500s-2.500s"
    assert format_range(Estimate(2e6, run_range=(1.5e6, 2.5e6))) == "1.5e+06s-2.5e+06s"
    assert format_range(None) == "-"


def test_a_final_method_too_long_for_the_job_limit_is_shown_on_more_threads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a final method estimated to outlast the job limit on one thread is costed on the threads it needs.

    --max-job-duration overrides the setting, and the cost includes what running on them loses, at the default serial
    share of 10%, while its time is the cost spread over them.
    """
    record_tuning(tmp_path)
    single = siqs_cost(DIGITS)

    lines = analyze(
        monkeypatch,
        capsys,
        tmp_path,
        "--max-job-duration",
        str(single * 0.75),
        settings={"max_threads": 4, "max_job_duration": 1000.0},
    )

    finals = lines[lines.index("Final factoring methods:") + 2 :]
    cost, threads, wall = (float(x.removesuffix("s")) for x in (finals[0].split()[i] for i in (1, 5, 6)))
    assert threads == 2
    assert cost == pytest.approx(single * 1.1, rel=0.25)
    assert wall == pytest.approx(cost / 2, rel=0.01)
    assert f"on which it is estimated to take at most {single * 0.75:.0f}s" in finals[3]


def test_a_final_method_with_no_runs_above_95_digits_is_shown_on_every_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a final method that has never run is shown needing every CPU where the built-in policy runs NFS.

    Production doesn't explore it here, which would size its job by its rough cost.
    """
    record_tuning(tmp_path)
    monkeypatch.setattr("tests.test_analyzer.DIGITS", 100)

    lines = analyze(
        monkeypatch,
        capsys,
        tmp_path,
        settings={"max_threads": 4, "cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True, "explore_share": 0.0},
    )

    finals = lines[lines.index("Final factoring methods:") + 2 :]
    assert finals[1].startswith("CADO-NFS          N/A  none")
    assert finals[1].split()[4] == "4"
