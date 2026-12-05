# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running the external factoring tools."""

from __future__ import annotations

import subprocess
import sys
import time

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from factortool import tools
from factortool.constants import MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.tools import (
    CadoNfsError,
    CompletedTool,
    ToolDeadlineExceeded,
    ToolFailure,
    ToolFailures,
    YafuError,
    parse_yafu_ecm_found,
    parse_yafu_factors,
    parse_yafu_version,
    read_cado_nfs_revision,
    run_cado_nfs,
    run_tool,
    run_yafu,
    tool_deadline,
    tool_failures,
    yafu_version,
)

if TYPE_CHECKING:
    from factortool.database import StateDatabase

from .helpers import TOOL_STOP_TIMEOUT, heartbeat_stopped, make_config, make_tool_with_helper


def test_yafu_factors_are_read_whatever_their_primality_label() -> None:
    """Test that factors YAFU labels as probable primes or of unknown primality are not dropped."""
    output = "***factors found***\nP1 = 7\nPRP2 = 11\nC2 = 15\nU2 = 13\n\nans = 1\n"

    assert parse_yafu_factors(output) == [7, 11, 13, 15]


def test_only_the_last_list_of_yafu_factors_is_read() -> None:
    """Test that a list of factors YAFU printed earlier in its output is not counted a second time."""
    output = "***factors found***\nP1 = 7\nC2 = 15\n\n***factors found***\nP1 = 3\nP1 = 5\nP1 = 7\n"

    assert parse_yafu_factors(output) == [3, 5, 7]


def test_yafu_output_without_factors_has_none() -> None:
    """Test that output from a YAFU that ignored its expression yields no factors."""
    assert parse_yafu_factors("no variable indicator (@)\n\n\neof; done processing batchfile\n") == []


def test_yafu_is_given_its_expression_on_standard_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the expression is also passed on standard input, where YAFU looks when not run from a terminal."""
    run_tool = Mock(return_value=CompletedTool([], 0, "***factors found***\nP1 = 3\nP1 = 5\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    factors = run_yafu("Rho", 15, "rho(15)", 1, make_config(work_path=tmp_path).yafu_paths).factors

    assert factors == [3, 5]
    assert run_tool.call_args.args[0][1] == "rho(15)"
    assert run_tool.call_args.kwargs["stdin"] == "rho(15)\n"


def test_the_curves_yafu_ran_are_read_from_its_last_progress_report() -> None:
    """Test that the curves of ECM run are those YAFU last reported, which AVX-ECM may raise above those asked for."""
    output = (
        "ecm: 8/16 curves on C80 @ B1=50000, B2=9510269\recm: 32/16 curves on C80 @ B1=50000, B2=9510269\n"
        "ecm: process took 0.0571 seconds.\n"
    )

    assert tools.parse_yafu_ecm_curves(output) == 32
    assert tools.parse_yafu_ecm_curves("***factors found***\nC2 = 15\n") is None


# YAFU's progress through ECM on each of its paths, as yafu.ini's terse setting leaves it.
AVX_ECM_REPORT = "ecm: 16/16 curves on C100 @ B1=11000, B2=1784474ecm: 16/16 curves on C100 @ B1=11000, B2=1784474\n"
GMP_ECM_STAGE2_REPORT = (
    "ecm: prefer_gmpecm_stg2 specified... stage 2 curves will run after all stage 1 curves have completed\n"
    "ecm: 8/8 curves on C60 @ B1=11000, B2=11000\necm: using internal single threaded ECM\n"
    "ecm: 1/8 curves on C60, B1=11k, B2=gmp-ecm default\recm: 8/8 curves on C60, B1=11k, B2=gmp-ecm default\n"
)
GMP_ECM_REPORT = "ecm: using internal single threaded ECM\necm: 8/8 curves on C60, B1=3M, B2=gmp-ecm default\n"
GMP_ECM_B2_REPORT = "ecm: 8/8 curves on C60, B1=3M, B2=300M\n"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            AVX_ECM_REPORT,
            tools.EcmStages(b2=1784474, default_b2=False, stage1_engine="avx-ecm", stage2_engine="avx-ecm"),
        ),
        (
            GMP_ECM_STAGE2_REPORT,
            tools.EcmStages(b2=None, default_b2=True, stage1_engine="avx-ecm", stage2_engine="gmp-ecm"),
        ),
        (GMP_ECM_REPORT, tools.EcmStages(b2=None, default_b2=True, stage1_engine="gmp-ecm", stage2_engine="gmp-ecm")),
        (
            GMP_ECM_B2_REPORT,
            tools.EcmStages(b2=300_000_000, default_b2=False, stage1_engine="gmp-ecm", stage2_engine="gmp-ecm"),
        ),
        (
            "ecm: 8/8 curves on C60 @ B1=11000, B2=11000\n",
            tools.EcmStages(b2=None, default_b2=False, stage1_engine="avx-ecm", stage2_engine="gmp-ecm"),
        ),
        (
            "ecm: process took 0.1 seconds.\n",
            tools.EcmStages(b2=None, default_b2=False, stage1_engine=None, stage2_engine=None),
        ),
    ],
    ids=["avx-ecm", "gmp-ecm-stage-2", "gmp-ecm", "gmp-ecm-given-b2", "stage-2-left-to-gmp-ecm", "silent"],
)
def test_the_engines_and_b2_of_ecm_are_read_from_yafus_progress(output: str, expected: tools.EcmStages) -> None:
    """Test that the engine of each stage of ECM is told from YAFU's progress, along with B2 where YAFU reports it."""
    assert tools.parse_yafu_ecm_stages(output) == expected


@pytest.mark.parametrize(("problem", "expected"), [(None, None), ("it ran 32 curves", "it ran 32 curves")])
def test_yafu_output_is_checked_as_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, problem: str | None, expected: str | None
) -> None:
    """Test that a problem check_output finds in YAFU's output fails the run, and is given in the message."""
    output = "ecm: 32/16 curves\n***factors found***\nC2 = 15\n"
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    check = Mock(return_value=problem)
    yafu = make_config(work_path=tmp_path).yafu_paths

    if expected is None:
        assert run_yafu("ECM", 15, "ecm(15, 16)", 2, yafu, check_output=check)[0] == [15]
    else:
        with pytest.raises(ToolFailure, match=f"YAFU failed for ecm\\(15, 16\\): {expected}"):
            _ = run_yafu("ECM", 15, "ecm(15, 16)", 2, yafu, check_output=check)

    check.assert_called_once_with(output)


def test_a_problem_in_yafu_output_is_not_counted_towards_a_broken_installation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that failures check_output finds don't add up to the error that ends factoring, as YAFU itself worked."""
    monkeypatch.setattr(
        "factortool.tools.run_tool",
        Mock(return_value=CompletedTool([], 0, "C2 = 15\n", "")),
        raising=True,
    )
    yafu = make_config(work_path=tmp_path).yafu_paths

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES + 1):
        with pytest.raises(ToolFailure, match="wrong"):
            _ = run_yafu("ECM", 15, "ecm(15, 16)", 2, yafu, check_output=lambda _output: "wrong")


def test_yafu_factors_are_checked_before_its_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that factors that don't multiply back to the number are reported, without checking the output."""
    output = "***factors found***\nP1 = 7\n"
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    check = Mock(return_value="wrong")

    with pytest.raises(ToolFailure, match="do not multiply back"):
        _ = run_yafu("ECM", 15, "ecm(15, 16)", 2, make_config(work_path=tmp_path).yafu_paths, check_output=check)

    check.assert_not_called()


def test_cado_nfs_works_in_the_managed_working_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that CADO-NFS is told to use its working directory, as it otherwise creates one of its own elsewhere.

    CADO-NFS refuses a relative path, so the directory is given as an absolute one even when work_path is relative.
    """
    run_tool = Mock(return_value=CompletedTool([], 0, "3 5\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    monkeypatch.chdir(tmp_path)

    factors = run_cado_nfs("CADO-NFS", 15, 2, Path("cado-nfs.py"), Path("work")).factors

    cmd = cast("list[str]", run_tool.call_args.args[0])
    work_dir = Path(cmd[cmd.index("--workdir") + 1])

    assert factors == [3, 5]
    assert work_dir.is_absolute()
    assert work_dir == cast("Path", run_tool.call_args.args[1]).absolute()
    assert work_dir.parent == tmp_path / "work"
    assert "stdin" not in run_tool.call_args.kwargs


def test_cado_nfs_picks_a_free_port(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that CADO-NFS's server isn't given the fixed port in its parameter files, so two can run at once.

    CADO-NFS accepts a parameter only next to the number, as it parses them together as one list of arguments.
    """
    run_tool = Mock(return_value=CompletedTool([], 0, "3 5\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    _ = run_cado_nfs("CADO-NFS", 15, 2, Path("cado-nfs.py"), tmp_path)

    assert cast("list[str]", run_tool.call_args.args[0])[1:3] == ["15", "server.port=0"]


def test_a_tool_given_no_input_reads_from_the_null_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool given no input doesn't inherit the terminal, which it would be stopped for reading."""
    popen = Mock(wraps=tools._ToolProcess)
    monkeypatch.setattr("factortool.tools._ToolProcess", popen, raising=True)

    result = run_tool([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"], tmp_path, 1)

    assert popen.call_args.kwargs["stdin"] == subprocess.DEVNULL
    assert result.stdout.strip() == "''"


def test_a_tool_exiting_with_an_error_raises_with_its_output(tmp_path: Path) -> None:
    """Test that a tool's non-zero exit status is raised along with what it printed."""
    script = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"

    with pytest.raises(subprocess.CalledProcessError) as raised:
        _ = run_tool([sys.executable, "-c", script], tmp_path, 1)

    assert raised.value.returncode == 3
    assert cast("tuple[str, str]", (raised.value.stdout, raised.value.stderr)) == ("out\n", "err\n")


def fail(failures: ToolFailures, method: str, tool: type[YafuError | CadoNfsError] = YafuError) -> None:
    """Record a failure that is expected to be an isolated one."""
    with pytest.raises(ToolFailure, match="it broke"):
        failures.failed(tool, method, "it broke")


def test_a_success_ends_a_run_of_failures() -> None:
    """Test that failures only count toward a broken installation while nothing succeeds in between."""
    failures = ToolFailures()

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES):
        fail(failures, "ECM")
        fail(failures, "ECM")
        failures.succeeded("ECM")


def test_failures_are_counted_separately_for_each_method() -> None:
    """Test that a method that always fails is noticed even while the same tool's other methods succeed."""
    failures = ToolFailures()

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        fail(failures, "YAFU NFS")
        failures.succeeded("SIQS")

    with pytest.raises(YafuError, match=r"it broke \(YAFU NFS has failed 3 times in a row"):
        failures.failed(YafuError, "YAFU NFS", "it broke")


def test_a_run_of_failures_continues_from_one_run_to_the_next(database: StateDatabase) -> None:
    """Test that a tool run too rarely to fail repeatedly within a batch is still noticed across batches."""
    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        failures = ToolFailures()
        failures.load(database)
        failures.succeeded("ECM")
        fail(failures, "CADO-NFS", CadoNfsError)
        failures.save(database)

    failures = ToolFailures()
    failures.load(database)

    with pytest.raises(CadoNfsError, match="CADO-NFS has failed 3 times in a row"):
        failures.failed(CadoNfsError, "CADO-NFS", "it broke")


def test_a_broken_tool_is_reported_again_on_its_next_failure(database: StateDatabase) -> None:
    """Test that a method reported as broken gets no fresh allowance of failures in the next run."""
    failures = ToolFailures()

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        fail(failures, "ECM")

    with pytest.raises(YafuError):
        failures.failed(YafuError, "ECM", "it broke")

    failures.save(database)
    failures = ToolFailures()
    failures.load(database)

    with pytest.raises(YafuError, match="ECM has failed 4 times in a row"):
        failures.failed(YafuError, "ECM", "it broke")


def test_a_success_in_a_later_run_ends_a_saved_run_of_failures(database: StateDatabase) -> None:
    """Test that a method that works again is forgiven the failures saved by earlier runs."""
    failures = ToolFailures()

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        fail(failures, "ECM")

    failures.save(database)
    failures = ToolFailures()
    failures.load(database)
    failures.succeeded("ECM")
    failures.save(database)

    with database.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM tool_failure_streaks").fetchone() == (0,)

    failures = ToolFailures()
    failures.load(database)
    fail(failures, "ECM")


def test_resetting_forgets_earlier_failures() -> None:
    """Test that a reset clears every run of failures."""
    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        fail(tool_failures, "ECM")

    tool_failures.reset()

    fail(tool_failures, "ECM")


def test_a_tool_still_running_at_its_deadline_is_killed_with_its_helpers(tmp_path: Path) -> None:
    """Test that the deadline kills the whole process tree, rather than waiting for the tool to finish."""
    heartbeat = tmp_path / "heartbeat"
    start = time.monotonic()

    with tool_deadline(start + 1.0), pytest.raises(ToolDeadlineExceeded, match="the tool"):
        _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1, description="the tool")

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(heartbeat)


def test_a_tool_that_finishes_before_its_deadline_is_unaffected(tmp_path: Path) -> None:
    """Test that a deadline does not disturb the input or output of a tool that finishes in time."""
    script = "import sys; print(sys.stdin.read().upper())"

    with tool_deadline(time.monotonic() + TOOL_STOP_TIMEOUT):
        result = run_tool([sys.executable, "-c", script], tmp_path, 1, stdin="factors")

    assert result.stdout.strip() == "FACTORS"


def test_a_deadline_only_applies_inside_its_block(tmp_path: Path) -> None:
    """Test that a tool started after the block has ended is not held to the block's deadline."""
    with tool_deadline(time.monotonic() - 1.0):
        pass

    assert run_tool([sys.executable, "-c", "print(1)"], tmp_path, 1).stdout.strip() == "1"


# Code that keeps a CPU busy for the given seconds of its own CPU time.
BURN_CPU = "import time\nstart = time.process_time()\nwhile time.process_time() - start < {seconds}:\n    pass\n"


def test_a_tool_reports_the_cpu_time_of_itself_and_the_helpers_it_waited_for(tmp_path: Path) -> None:
    """Test that a tool's CPU time includes that of a helper process it started and waited for, as CADO-NFS does."""
    helper = BURN_CPU.format(seconds=0.3)
    script = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {helper!r}], check=True)\n"
    script += BURN_CPU.format(seconds=0.3)

    result = run_tool([sys.executable, "-c", script], tmp_path, 1)

    assert result.cpu_time is not None
    assert result.cpu_time >= 0.55


def test_the_cpu_time_of_a_run_of_yafu_or_cado_nfs_is_returned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the CPU time of a tool's run is passed on with its factors."""
    monkeypatch.setattr(
        "factortool.tools.run_tool",
        Mock(return_value=CompletedTool([], 0, "***factors found***\nP1 = 3\nP1 = 5\n", "", 2.5)),
        raising=True,
    )

    assert run_yafu("Rho", 15, "rho(15)", 1, make_config(work_path=tmp_path).yafu_paths).cpu_time == pytest.approx(2.5)

    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, "3 5\n", "", 4.0)))

    assert run_cado_nfs("CADO-NFS", 15, 2, Path("cado-nfs.py"), tmp_path).cpu_time == pytest.approx(4.0)


YAFU_BANNER = (
    "\n\nYAFU Version 3.1.9\nBuilt with GCC 16\nUsing GMP-ECM 7.0.6, Powered by GMP 6.3.0\n"
    "Detected AMD Ryzen 9 9950X 16-Core Processor\n"
)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (YAFU_BANNER, "3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)"),
        ("YAFU Version 2.11\n", "2.11"),
        ("YAFU Version 2.11\nUsing GMP-ECM 7.0.5, Powered by MPIR 3.0.0\n", "2.11 (GMP-ECM 7.0.5, MPIR 3.0.0)"),
        ("\nans = 1\n", None),
    ],
    ids=["with-libraries", "without-libraries", "with-mpir", "silent"],
)
def test_yafus_version_is_read_from_its_banner(output: str, expected: str | None) -> None:
    """Test that YAFU's version comes with the GMP-ECM and GMP it was built with, which affect how ECM runs."""
    assert parse_yafu_version(output) == expected


def test_yafu_is_asked_for_its_version_verbosely(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that YAFU is run with -v, as it reports its version only when verbose."""
    run_tool = Mock(return_value=CompletedTool([], 0, YAFU_BANNER, ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    assert yafu_version(make_config(work_path=tmp_path).yafu_paths) == "3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)"
    assert "-v" in run_tool.call_args.args[0]
    assert run_tool.call_args.kwargs["stdin"] == "1\n"


def test_a_yafu_that_cannot_give_its_version_is_not_counted_as_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that YAFU failing to give its version leaves it unknown, without counting towards YAFU's failures."""
    monkeypatch.setattr("factortool.tools.run_tool", Mock(side_effect=OSError("no yafu")), raising=True)

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES):
        assert yafu_version(make_config(work_path=tmp_path).yafu_paths) is None

    assert tool_failures._streaks == {}


def test_cado_nfs_reports_the_revision_its_programs_give(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that CADO-NFS's revision is read from the output its programs leave in its working directory."""

    def run_tool(_cmd: list[str], work_dir: Path, _threads: int, **_kwargs: object) -> CompletedTool:
        _ = (work_dir / "c60.freerel.stderr.1").write_text("# (0123456) not the output\n", encoding="utf-8")
        _ = (work_dir / "c60.purge.stdout.1").write_text("# (381dd22fd+) /cado/filter/purge -t 1\n", encoding="utf-8")
        _ = (work_dir / "c60.bwc.stdout.1").write_text("no revision here\n", encoding="utf-8")

        return CompletedTool([], 0, "3 5\n", "")

    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    assert run_cado_nfs("CADO-NFS", 15, 1, Path("cado-nfs.py"), tmp_path).version == "381dd22fd+"


def test_a_cado_nfs_whose_programs_give_no_revision_has_none(tmp_path: Path) -> None:
    """Test that a working directory without a program's output gives no revision."""
    _ = (tmp_path / "c60.log").write_text("# (381dd22fd+) not a program's output\n", encoding="utf-8")

    assert read_cado_nfs_revision(tmp_path) is None


def test_a_long_running_tool_is_warned_about_until_it_finishes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool that keeps running is reported periodically, so that a hung tool can be noticed."""
    warning = Mock()
    monkeypatch.setattr("factortool.tools.STILL_RUNNING_INTERVAL", 0.2, raising=True)
    monkeypatch.setattr("factortool.tools.logger.warning", warning, raising=True)
    script = "import sys, time; time.sleep(0.7); print(sys.stdin.read())"

    result = run_tool([sys.executable, "-c", script], tmp_path, 1, stdin="factors", description="SIQS on 15")

    assert result.stdout.strip() == "factors"
    assert len(warning.call_args_list) >= 2
    assert warning.call_args.args[1] == "SIQS on 15"


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows places tools in jobs")
@pytest.mark.parametrize(("terminated", "taskkill_runs"), [(1, False), (0, True)])
def test_a_tool_whose_job_cannot_be_ended_is_killed_by_its_process_tree(
    monkeypatch: pytest.MonkeyPatch, *, terminated: int, taskkill_runs: bool
) -> None:
    """Test that taskkill kills a tool only when ending its job fails."""
    terminate = Mock(return_value=terminated)
    run = Mock()
    monkeypatch.setattr("factortool.tools._kernel32.TerminateJobObject", terminate)
    monkeypatch.setattr("factortool.tools.subprocess.run", run)

    tools._kill_tool(Mock(spec=subprocess.Popen, pid=1234), job=42)

    terminate.assert_called_once_with(42, 1)
    assert run.called == taskkill_runs


def test_the_factors_ecm_found_are_read_apart_from_the_cofactor() -> None:
    """Test that the factors YAFU says ECM's curves found are read, but not the cofactor it reports apart."""
    output = (
        "ecm: 3/8 curves on C40 @ B1=11000, B2=1100000\n"
        "ecm: found prp5 factor = 10007\n"
        "ecm: found c10 factor = 1000300009\n"
        "ecm: found prp20 (co)factor = 12345678901234567891\n"
    )

    assert parse_yafu_ecm_found(output) == (10007, 1000300009)
    assert parse_yafu_ecm_found("") is None
