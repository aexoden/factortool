# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the record of each factoring run."""

from __future__ import annotations

import subprocess
import time

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from pathlib import Path

    from factortool.database import StateDatabase

import pytest

from factortool import number as number_module
from factortool import runs as runs_module
from factortool.constants import ECM_CURVES
from factortool.database import DatabaseError
from factortool.interrupt import Interrupted
from factortool.jobs import CpuPool
from factortool.number import Number
from factortool.progress import CompositeProgress, EcmWork
from factortool.runs import RunEntry, RunLog, SessionInfo, format_cpu_set, logged_run, start_session
from factortool.stats import FactoringStats
from factortool.tools import CompletedTool, ToolDeadlineExceeded, ToolFailure, ToolResult, YafuError

from .helpers import fake_time, make_config

# The columns of a run that the tests compare.
RUN_COLUMNS = "method, n, digits, threads, cpu_time, outcome, ecm_b1, ecm_b2, ecm_curves"


@pytest.fixture
def run_log(database: StateDatabase) -> RunLog:
    """Provide a run log for a fresh session.

    Returns:
        RunLog: The run log.
    """
    return RunLog(database, start_session(database, SessionInfo(backend="factordb", factoring_mode="standard")))


def stored_runs(database: StateDatabase) -> list[tuple[object, ...]]:
    """Read the compared columns of every recorded run, in the order they were recorded.

    Returns:
        list[tuple[object, ...]]: The runs.
    """
    with database.transaction() as db:
        return cast(
            "list[tuple[object, ...]]",
            db.execute(f"SELECT {RUN_COLUMNS} FROM runs ORDER BY id").fetchall(),  # ruff: ignore[hardcoded-sql-expression] (A fixed list of columns)
        )


def stored_factors(database: StateDatabase) -> list[tuple[str, int]]:
    """Read the factors of every recorded run.

    Returns:
        list[tuple[str, int]]: Each factor with its multiplicity.
    """
    with database.transaction() as db:
        return cast(
            "list[tuple[str, int]]",
            db.execute("SELECT factor, multiplicity FROM run_factors ORDER BY factor").fetchall(),
        )


@pytest.mark.parametrize(
    ("cpus", "expected"), [({0}, "0"), ({0, 1, 2, 3}, "0-3"), ({12, 13, 14, 15, 28, 29, 30, 31, 5}, "5,12-15,28-31")]
)
def test_a_cpu_set_is_given_as_ranges(cpus: set[int], expected: str) -> None:
    """Test that a set of CPUs is written compactly, as ranges in ascending order."""
    assert format_cpu_set(cpus) == expected


def test_a_session_records_what_it_fetches_and_where_it_runs(database: StateDatabase) -> None:
    """Test that a session records its fetch options and the machine's CPU."""
    info = SessionInfo(
        backend="factordb", factoring_mode="standard", min_digits=60, max_digits=70, skip_count=5, sequential=True
    )
    session_id = start_session(database, info)

    with database.transaction() as db:
        row = cast(
            "tuple[object, ...]",
            db.execute(
                "SELECT backend, factoring_mode, min_digits, max_digits, skip_count, sequential, cpu_model "
                "FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone(),
        )

    assert row == ("factordb", "standard", 60, 70, 5, 1, runs_module.cpu_model())


def test_a_session_records_the_versions_of_its_tools(database: StateDatabase) -> None:
    """Test that a session records YAFU's version as it starts, and the first CADO-NFS version its runs report."""
    session_id = start_session(database, SessionInfo(backend="factordb", factoring_mode="standard", yafu_version="3"))
    run_log = RunLog(database, session_id)

    run_log.record_cado_nfs_version("381dd22fd+")
    run_log.record_cado_nfs_version("later")

    with database.transaction() as db:
        versions = db.execute("SELECT yafu_version, cado_nfs_version FROM sessions").fetchall()

    assert versions == [("3", "381dd22fd+")]


def test_cado_nfs_records_its_revision_with_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that a run of CADO-NFS records the revision it reported on the session."""
    result = ToolResult([3, 5], 1.0, "3 5\n", 2.0, "381dd22fd+")
    monkeypatch.setattr("factortool.number.run_cado_nfs", Mock(return_value=result), raising=True)
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    _ = number_module.factor_nfs_cado(10**56 + 1, tmp_path / "cado-nfs.py", tmp_path, stats, run_log)

    with database.transaction() as db:
        assert db.execute("SELECT cado_nfs_version FROM sessions").fetchall() == [("381dd22fd+",)]


def test_cado_nfs_records_its_revision_before_its_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that the revision is on the session by the time the run is recorded, so no run is ever seen without it."""
    result = ToolResult([3, 5], 1.0, "3 5\n", 2.0, "381dd22fd+")
    monkeypatch.setattr("factortool.number.run_cado_nfs", Mock(return_value=result), raising=True)
    record = run_log.record
    seen: list[object] = []

    def check_and_record(entry: RunEntry) -> None:
        with database.transaction() as db:
            seen.append(cast("tuple[str | None]", db.execute("SELECT cado_nfs_version FROM sessions").fetchone()))

        record(entry)

    monkeypatch.setattr(run_log, "record", check_and_record)

    _ = number_module.run_nfs_cado(10**56 + 1, tmp_path / "cado-nfs.py", tmp_path, run_log)

    assert seen == [("381dd22fd+",)]


def test_a_run_that_splits_its_composite_records_its_factors(database: StateDatabase, run_log: RunLog) -> None:
    """Test that a split is recorded with each distinct factor once, along with its multiplicity."""
    work = EcmWork(b1=11000, curves=16, b2=1784474)

    with logged_run(run_log, "ecm", 3 * 3 * 1001, 4) as run:
        run.finish([3, 3, 1001], 1.5, 5.5, work)

    assert stored_runs(database) == [("ecm", "9009", 4, 4, 5.5, "split", 11000, 1784474, 16)]
    assert stored_factors(database) == [("1001", 1), ("3", 2)]


def stored_layouts(database: StateDatabase) -> list[tuple[object, ...]]:
    """Read the layout of every recorded run, in the order they were recorded.

    Returns:
        list[tuple[object, ...]]: The CPUs and concurrent jobs of each run.
    """
    with database.transaction() as db:
        return cast(
            "list[tuple[object, ...]]", db.execute("SELECT cpus, concurrent_jobs FROM runs ORDER BY id").fetchall()
        )


def test_a_run_outside_a_job_leaves_its_layout_unmeasured(database: StateDatabase, run_log: RunLog) -> None:
    """Test that a run made outside of any job has no CPUs or concurrent jobs recorded."""
    with logged_run(run_log, "rho", 1001, 1) as run:
        run.finish([1001], 0.1, None)

    assert stored_layouts(database) == [(None, None)]


def test_a_run_in_a_job_records_its_layout(database: StateDatabase, run_log: RunLog) -> None:
    """Test that a run records its job's CPUs and the most jobs running at once during it, including a later one."""
    pool = CpuPool(4)

    with pool.job(3), logged_run(run_log, "ecm", 1001, 3) as run:
        with pool.job(1):
            pass

        run.finish([1001], 0.1, None)

    assert stored_layouts(database) == [(3, 2)]


def test_a_run_layout_is_taken_as_it_ends(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that a job starting while a run's record waits to be written isn't counted as running alongside it."""
    pool = CpuPool(4)
    record = run_log.record

    def record_late(entry: RunEntry) -> None:
        with pool.job(1):
            record(entry)

    monkeypatch.setattr(run_log, "record", record_late, raising=True)

    with pool.job(1), logged_run(run_log, "rho", 1001, 1) as run:
        run.finish([1001], 0.1, None)

    assert stored_layouts(database) == [(1, 1)]


def test_a_run_that_finds_nothing_records_no_factors(database: StateDatabase, run_log: RunLog) -> None:
    """Test that a run that found no factor is recorded as such, without the composite as a factor."""
    with logged_run(run_log, "rho", 1001, 1) as run:
        run.finish([1001], 0.1, None)

    assert stored_runs(database) == [("rho", "1001", 4, 1, None, "no_factor", None, None, None)]
    assert stored_factors(database) == []


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (ToolFailure("broken"), "tool_failure"),
        (YafuError("broken again"), "tool_failure"),
        (Interrupted(), "abandoned"),
        (ToolDeadlineExceeded("too slow"), "abandoned"),
    ],
)
def test_a_run_that_does_not_finish_is_recorded_with_its_time(
    database: StateDatabase, run_log: RunLog, error: Exception, outcome: str
) -> None:
    """Test that a failed or abandoned run is recorded as such, with the time it ran for, and the error goes on."""

    def fail() -> None:
        with logged_run(run_log, "siqs", 1001, 2):
            raise error

    with pytest.raises(type(error)):
        fail()

    assert stored_runs(database) == [("siqs", "1001", 4, 2, None, outcome, None, None, None)]

    with database.transaction() as db:
        (wall_time,) = cast("tuple[float]", db.execute("SELECT wall_time FROM runs").fetchone())

    assert wall_time >= 0


def test_a_bug_in_a_run_leaves_no_record(database: StateDatabase, run_log: RunLog) -> None:
    """Test that an exception that isn't the outcome of a run, such as a bug, records nothing."""

    def fail() -> None:
        with logged_run(run_log, "siqs", 1001, 2):
            message = "a bug"
            raise ValueError(message)

    with pytest.raises(ValueError, match="a bug"):
        fail()

    assert stored_runs(database) == []


def test_a_run_that_cannot_be_recorded_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that failing to record runs neither stops the factoring nor floods the log."""
    error = Mock()
    monkeypatch.setattr("factortool.runs.logger.error", error, raising=True)
    monkeypatch.setattr(database, "transaction", Mock(side_effect=DatabaseError("disk full")))

    for _ in range(3):
        with logged_run(run_log, "rho", 1001, 1) as run:
            run.finish([7, 11, 13], 0.1, None)

    assert error.call_count == 1


def test_a_number_records_each_method_it_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that each method a number runs is recorded, with the composite it was given and the CPU time it used."""
    output = "\n\n***factors found***\nP2 = 11\nP2 = 13\n\nans = 1\n"
    run_tool = Mock(return_value=CompletedTool([], 0, output, "", 0.25))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)
    number = Number(7 * 11 * 13 * 10007, config, FactoringStats(tmp_path / "stats.json", read_only=True), None)
    number._runs = run_log
    number.composite_factors = [11 * 13]
    number.prime_factors = [7, 10007]

    number.factor_rho()

    assert stored_runs(database) == [("rho", "143", 3, 1, 0.25, "split", None, None, None)]
    assert stored_factors(database) == [("11", 1), ("13", 1)]


# A composite of 90 digits, large enough for every method, and a split of it.
C90 = 10**89 + 7 * 13
C90_SPLIT = [101, C90 // 101]


@pytest.mark.parametrize(
    ("method", "recorded"),
    [
        ("rho", "rho"),
        ("pm1", "pm1"),
        ("siqs", "siqs"),
        ("nfs", "nfs_yafu"),
        ("ecm", "ecm"),
        ("yafu", "yafu"),
        ("nfs_cado", "nfs_cado"),
    ],
)
def test_each_method_is_recorded_under_its_statistics_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: StateDatabase,
    run_log: RunLog,
    method: str,
    recorded: str,
) -> None:
    """Test that a run is recorded under the method's statistics key, so that runs and statistics can be compared."""
    factors = "".join(f"P{len(str(x))} = {x}\n" for x in C90_SPLIT)
    nfs = f"nfs: commencing nfs on c90: {C90}\n" if method == "nfs" else ""
    output = " ".join(map(str, C90_SPLIT)) if method == "nfs_cado" else f"{nfs}\n***factors found***\n{factors}"
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    config = make_config(work_path=tmp_path)
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final("siqs", 90, 1, 1.0)

    if method == "ecm":
        _ = number_module.factor_ecm(C90, 2, config.final_methods, config.yafu_paths, stats, run_log)
    elif method == "yafu":
        _ = number_module.factor_yafu_direct(C90, config.yafu_paths, stats, run_log)
    elif method == "nfs_cado":
        _ = number_module.factor_nfs_cado(C90, tmp_path / "cado-nfs.py", tmp_path, stats, run_log)
    else:
        _ = number_module.factor_yafu(C90, method, config.yafu_paths, stats, run_log)

    assert [run[0] for run in stored_runs(database)] == [recorded]
    assert stored_factors(database) == sorted((str(x), 1) for x in C90_SPLIT)


def test_trial_factoring_is_recorded_from_its_start(database: StateDatabase, run_log: RunLog, tmp_path: Path) -> None:
    """Test that trial factoring records when it started, not when it finished."""
    before = time.time()

    _ = number_module.factor_tf(
        2 * 3 * 1000003 * 1000033, FactoringStats(tmp_path / "stats.json", read_only=True), run_log
    )

    with database.transaction() as db:
        started_at, wall_time = cast(
            "tuple[float, float]", db.execute("SELECT started_at, wall_time FROM runs").fetchone()
        )

    assert before <= started_at <= time.time() - wall_time + 0.01


def test_trial_factoring_records_the_cpu_time_of_its_thread(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, run_log: RunLog, tmp_path: Path
) -> None:
    """Test that trial factoring, which runs in factortool itself, records the CPU time its thread used."""
    clock = iter([5_000_000_000, 7_500_000_000])
    monkeypatch.setattr("factortool.number.time", fake_time(thread_time_ns=lambda: next(clock)))

    _ = number_module.factor_tf(2 * 1000003, FactoringStats(tmp_path / "stats.json", read_only=True), run_log)

    with database.transaction() as db:
        (cpu_time,) = cast("tuple[float]", db.execute("SELECT cpu_time FROM runs").fetchone())

    assert cpu_time == pytest.approx(2.5)


def stored_parameters(database: StateDatabase) -> list[tuple[object, ...]]:
    """Read the method, parameters and parameter set of every recorded run, in the order they were recorded.

    Returns:
        list[tuple[object, ...]]: The runs.
    """
    with database.transaction() as db:
        return cast(
            "list[tuple[object, ...]]",
            db.execute("SELECT method, parameters, parameter_set FROM runs ORDER BY id").fetchall(),
        )


def test_the_pretests_record_the_parameters_they_are_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that the pretests are given their parameters explicitly, and record them, as YAFU doesn't report them."""
    run_tool = Mock(return_value=CompletedTool([], 0, "\n\n***factors found***\nC4 = 1001\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    _ = number_module.factor_tf(1009 * 1013, stats, run_log)
    _ = number_module.factor_yafu(1001, "rho", config.yafu_paths, stats, run_log)
    rho_command = cast("list[str]", run_tool.call_args.args[0])
    _ = number_module.factor_yafu(1001, "pm1", config.yafu_paths, stats, run_log)
    pm1_command = cast("list[str]", run_tool.call_args.args[0])

    assert stored_parameters(database) == [
        ("tf", '{"bound": 1000000}', None),
        ("rho", '{"iterations": 1000}', None),
        ("pm1", '{"b1": 100000, "b2": 14897226}', None),
    ]
    assert rho_command[-2:] == ["-rhomax", "1000"]
    assert pm1_command[-4:] == ["-B1pm1", "100000", "-B2pm1", "10000000"]


def test_the_nfs_methods_record_the_parameter_sets_they_chose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that YAFU's NFS records its large prime bounds, and CADO-NFS its parameter file, as their parameter sets."""
    yafu = (
        f"nfs: commencing nfs on c90: {C90}\nnfs: lpbr = 26, lpba = 27, min_rels is set to 1360000\n"
        f"\n\n***factors found***\nP3 = {C90_SPLIT[0]}\nP88 = {C90_SPLIT[1]}\n"
    )
    cado_log = "\x1b[32;1mInfo\x1b[0m:root: Using default parameter file /My Tools/cado/parameters/factor/params.c90\n"
    run_tool = Mock(
        side_effect=[CompletedTool([], 0, yafu, ""), CompletedTool([], 0, " ".join(map(str, C90_SPLIT)), cado_log)]
    )
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)

    _ = number_module.factor_yafu(C90, "nfs", config.yafu_paths, stats, run_log)
    _ = number_module.factor_nfs_cado(C90, tmp_path / "cado-nfs.py", tmp_path, stats, run_log)

    assert stored_parameters(database) == [("nfs_yafu", None, "lpbr=26,lpba=27"), ("nfs_cado", None, "c90")]


def test_trial_factoring_too_quick_for_the_thread_clock_leaves_its_cpu_time_unknown(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, run_log: RunLog, tmp_path: Path
) -> None:
    """Test that a CPU time the thread's clock is too coarse to measure is left unknown, not recorded as zero."""
    wall = iter([1_000_000_000, 1_004_000_000])
    monkeypatch.setattr(
        "factortool.number.time", fake_time(thread_time_ns=lambda: 7, perf_counter_ns=lambda: next(wall))
    )

    _ = number_module.factor_tf(2 * 1000003, FactoringStats(tmp_path / "stats.json", read_only=True), run_log)

    with database.transaction() as db:
        assert db.execute("SELECT wall_time, cpu_time FROM runs").fetchone() == (pytest.approx(0.004), None)


def test_a_failed_run_of_ecm_records_the_curves_it_was_asked_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that ECM that fails is recorded with its B1 and curves, so that its time can be put down to its level."""
    monkeypatch.setattr("factortool.tools.run_tool", Mock(side_effect=OSError("no yafu")), raising=True)
    config = make_config(work_path=tmp_path)
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    stats.update_final("siqs", 90, 1, 1.0)

    with pytest.raises(ToolFailure):
        _ = number_module.factor_ecm(C90, 3, config.final_methods, config.yafu_paths, stats, run_log)

    curves, b1 = ECM_CURVES[3]
    assert stored_runs(database) == [("ecm", str(C90), 90, 1, None, "tool_failure", b1, None, curves)]


def test_a_failure_to_record_runs_is_raised_at_the_end(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that losing a run's record is reported once the run ends, as its factors may be recorded nowhere else."""
    run_log.raise_if_failed()
    monkeypatch.setattr(database, "transaction", Mock(side_effect=DatabaseError("disk full")))

    with logged_run(run_log, "rho", 1001, 1) as run:
        run.finish([7, 11, 13], 0.1, None)

    with pytest.raises(DatabaseError, match="could not be recorded"):
        run_log.raise_if_failed()


@pytest.mark.parametrize(
    ("sysctl", "expected"),
    [
        (Mock(return_value=subprocess.CompletedProcess([], 0, "Apple M4\n", "")), "Apple M4"),
        (Mock(side_effect=subprocess.TimeoutExpired("sysctl", runs_module.SYSCTL_TIMEOUT)), "arm"),
    ],
    ids=["named", "hung"],
)
def test_macos_names_the_cpu_with_sysctl(monkeypatch: pytest.MonkeyPatch, sysctl: Mock, expected: str) -> None:
    """Test that macOS names the CPU through sysctl, falling back to the architecture if sysctl doesn't answer."""

    def unreadable(*_args: object, **_kwargs: object) -> str:
        raise OSError

    monkeypatch.setattr("pathlib.Path.read_text", unreadable, raising=True)
    monkeypatch.setattr("factortool.runs.sys.platform", "darwin", raising=True)
    monkeypatch.setattr("factortool.runs.subprocess.run", sysctl, raising=True)
    monkeypatch.setattr("factortool.runs.platform.processor", Mock(return_value="arm"), raising=True)

    assert runs_module.cpu_model() == expected
    assert sysctl.call_args.kwargs["timeout"] == runs_module.SYSCTL_TIMEOUT


def test_each_run_function_records_its_run_without_statistics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that the run functions, which take no statistics, record each run with what it found and ran."""
    yafu = (
        "ecm: 8/8 curves on C90 @ B1=11000, B2=1784474\n"
        f"\n\n***factors found***\nP3 = {C90_SPLIT[0]}\nP88 = {C90_SPLIT[1]}\n"
    )

    def run_tool(_cmd: list[str], work_dir: Path, _threads: int, **_kwargs: object) -> CompletedTool:
        if "--workdir" not in _cmd:
            return CompletedTool([], 0, yafu, "", 1.5)

        _ = (work_dir / "c90.purge.stdout.1").write_text("# (abc123) purge\n", encoding="utf-8")
        log = "Using default parameter file /cado/params.c90\n"

        return CompletedTool([], 0, " ".join(map(str, C90_SPLIT)), log, 2.5)

    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)

    tf = number_module.run_tf(2 * 1000003, run_log)
    rho = number_module.run_yafu_method(C90, "rho", config.yafu_paths, run_log)
    ecm, work = number_module.run_ecm(C90, *ECM_CURVES[16], config.yafu_paths, run_log)
    cado = number_module.run_nfs_cado(C90, tmp_path / "cado-nfs.py", tmp_path, run_log)

    assert tf.factors == [2, 1000003]
    assert rho.factors == ecm.factors == cado.factors == C90_SPLIT
    assert (rho.threads, ecm.threads, cado.threads) == (1, 1, 1)
    assert work == EcmWork(b1=11100, curves=8, b2=1784474, stage1_engine="avx-ecm", stage2_engine="avx-ecm")

    with database.transaction() as db:
        rows = cast(
            "list[tuple[object, ...]]",
            db.execute("SELECT method, cpu_time, outcome, ecm_b1, parameter_set FROM runs ORDER BY id").fetchall(),
        )
        version = cast("tuple[str]", db.execute("SELECT cado_nfs_version FROM sessions").fetchone())

    assert [row[0] for row in rows] == ["tf", "rho", "ecm", "nfs_cado"]
    assert rows[1:] == [
        ("rho", 1.5, "split", None, None),
        ("ecm", 1.5, "split", 11100, None),
        ("nfs_cado", 2.5, "split", None, "c90"),
    ]
    assert version == ("abc123",)


def stored_freshness(database: StateDatabase) -> list[tuple[str, int | None]]:
    """Read the composite of every recorded run, with whether it was fresh.

    Returns:
        list[tuple[str, int | None]]: The composites and their freshness.
    """
    with database.transaction() as db:
        return cast("list[tuple[str, int | None]]", db.execute("SELECT n, fresh FROM runs ORDER BY id").fetchall())


def test_a_run_records_whether_its_composite_inherited_work(database: StateDatabase, run_log: RunLog) -> None:
    """Test that a composite is fresh until noted as a factor of one that factortool's own work split."""

    def record(n: int) -> None:
        entry = RunEntry(method="rho", n=n, threads=1)
        entry.finish([n], 0.5, 0.5)
        run_log.record(entry)

    record(1001)
    run_log.note_inherited(1001)
    record(1001)
    record(1003)

    assert stored_freshness(database) == [("1001", 1), ("1001", 0), ("1003", 1)]


def test_a_tuning_run_records_no_freshness(database: StateDatabase) -> None:
    """Test that a tuning run's composite, which comes from no backend, is recorded with no freshness."""
    tuning = RunLog(
        database, start_session(database, SessionInfo(backend="tune", factoring_mode="standard")), tuning=True
    )
    entry = RunEntry(method="rho", n=1001, threads=1)
    entry.finish([1001], 0.5, 0.5)
    tuning.record(entry)

    assert stored_freshness(database) == [("1001", None)]


def test_a_number_notes_the_composites_that_inherited_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: StateDatabase, run_log: RunLog
) -> None:
    """Test that the factors a split leaves, and every composite a resumed number was split into, aren't fresh."""
    a, b, c = 1001, 1003, 1007
    splits = {a * b: [a, b]}

    def run_yafu_method(n: int, *_args: object) -> number_module.MethodRun:
        return number_module.MethodRun(splits.get(n, [n]), 0.5, 1)

    def never_prime(_n: int) -> bool:
        return False

    monkeypatch.setattr("factortool.number.run_yafu_method", run_yafu_method, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)
    progress = [CompositeProgress(n=c)]
    stats = FactoringStats(tmp_path / "stats.json", read_only=True)
    number = Number(a * b * c, make_config(work_path=tmp_path), stats, None, [a * b, c], progress, runs=run_log)
    entry = RunEntry(method="pm1", n=a * b, threads=1)
    entry.finish([a, b], 0.5, 0.5)
    run_log.record(entry)
    number.factor_rho()

    for n in (a, b, c):
        entry = RunEntry(method="pm1", n=n, threads=1)
        entry.finish([n], 0.5, 0.5)
        run_log.record(entry)

    assert stored_freshness(database)[0] == (str(a * b), 0)
    assert stored_freshness(database)[-3:] == [(str(a), 0), (str(b), 0), (str(c), 0)]


def test_a_resumed_numbers_own_composite_is_fresh(tmp_path: Path, database: StateDatabase, run_log: RunLog) -> None:
    """Test that a number resumed whole, with its own progress, is still fresh."""
    progress = [CompositeProgress(n=1001, completed=frozenset({"tf"}))]
    _ = Number(
        1001,
        make_config(work_path=tmp_path),
        FactoringStats(tmp_path / "stats.json", read_only=True),
        None,
        (),
        progress,
        runs=run_log,
    )
    entry = RunEntry(method="rho", n=1001, threads=1)
    entry.finish([1001], 0.5, 0.5)
    run_log.record(entry)

    assert stored_freshness(database) == [("1001", 1)]
