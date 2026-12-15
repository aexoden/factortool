# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for running the external factoring tools."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from factortool import tools
from factortool.chances import GMP_ECM_PM1, Pm1Method
from factortool.constants import MAX_CONSECUTIVE_TOOL_FAILURES, PP1_EFFECTIVE_B2
from factortool.interrupt import Interrupted
from factortool.runaway import MIN_CPU_LIMIT
from factortool.tools import (
    CadoNfsError,
    CompletedTool,
    ToolDeadlineExceeded,
    ToolFailure,
    ToolFailures,
    ToolGroup,
    ToolRunaway,
    ToolStopped,
    YafuBuild,
    YafuError,
    parse_avx_ecm_zero_result,
    parse_yafu_ecm_found,
    parse_yafu_factors,
    parse_yafu_pm1,
    parse_yafu_rho_polynomials,
    parse_yafu_version,
    probe_yafu,
    read_cado_nfs_revision,
    run_cado_nfs,
    run_tool,
    run_yafu,
    stop_tools,
    time_left,
    tool_cpu_limit,
    tool_deadline,
    tool_failures,
    tool_group,
)

if TYPE_CHECKING:
    from factortool.database import StateDatabase

from .helpers import (
    TOOL_STOP_TIMEOUT,
    heartbeat_stopped,
    make_config,
    make_heartbeat,
    make_tool_with_detached_helper,
    make_tool_with_helper,
    wait_for_heartbeat,
)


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


@pytest.mark.parametrize(
    ("problem", "expected"), [(None, None), ("yafu.ini silences its output", "yafu.ini silences its output")]
)
def test_yafu_output_is_checked_as_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, problem: str | None, expected: str | None
) -> None:
    """Test that a problem check_tool finds in YAFU's output fails the run, and is given in the message."""
    output = "ecm: process took 0.1 seconds.\n***factors found***\nC2 = 15\n"
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    check = Mock(return_value=problem)
    yafu = make_config(work_path=tmp_path).yafu_paths

    if expected is None:
        assert run_yafu("ECM", 15, "ecm(15, 16)", 2, yafu, check_tool=check)[0] == [15]
    else:
        with pytest.raises(ToolFailure, match=f"YAFU failed for ecm\\(15, 16\\): {expected}"):
            _ = run_yafu("ECM", 15, "ecm(15, 16)", 2, yafu, check_tool=check)

    check.assert_called_once_with(output)


def test_yafu_factors_are_checked_before_its_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that factors that don't multiply back to the number are reported, without checking the output."""
    output = "***factors found***\nP1 = 7\n"
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    check = Mock(return_value="wrong")

    with pytest.raises(ToolFailure, match="do not multiply back"):
        _ = run_yafu("ECM", 15, "ecm(15, 16)", 2, make_config(work_path=tmp_path).yafu_paths, check_tool=check)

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


@pytest.mark.parametrize("threads", [1, 3, 4])
def test_cado_nfs_runs_a_client_of_one_thread_for_each(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, threads: int
) -> None:
    """Test that CADO-NFS runs a client of one thread for each of its threads, so that it uses exactly them.

    Its own default, clients of two threads each, would sieve on one more than an odd number of threads, taking a CPU
    the job wasn't given.
    """
    run_tool = Mock(return_value=CompletedTool([], 0, "3 5\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    _ = run_cado_nfs("CADO-NFS", 15, threads, Path("cado-nfs.py"), tmp_path)

    cmd = cast("list[str]", run_tool.call_args.args[0])

    assert cmd[cmd.index("--client-threads") + 1] == "1"
    assert cmd[cmd.index("-t") + 1] == str(threads)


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


# The CPU time limit the tests of it set, in seconds: above the few hundredths of a second Python takes to start, and
# soon reached by a tool that keeps a CPU busy.
TEST_CPU_LIMIT = 0.5

# Code that keeps a CPU busy until it is killed.
SPIN = "while True:\n    pass\n"


@pytest.fixture
def frequent_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read a tool's CPU time against its limit every tenth of a second at most, rather than every second."""
    monkeypatch.setattr(tools, "CPU_TIME_READING_INTERVAL", 0.1, raising=True)


@pytest.mark.usefixtures("frequent_readings")
def test_a_tool_using_its_cpu_time_limit_is_killed(tmp_path: Path) -> None:
    """Test that a tool that keeps a CPU busy is killed once it has used the CPU time its limit allows."""
    start = time.monotonic()

    with tool_cpu_limit(TEST_CPU_LIMIT), pytest.raises(ToolRunaway) as raised:
        _ = run_tool([sys.executable, "-c", SPIN], tmp_path, 1, description="the tool")

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert raised.value.used >= TEST_CPU_LIMIT
    assert raised.value.limit == TEST_CPU_LIMIT
    assert raised.value.description == "the tool"
    assert "the tool" in str(raised.value)


@pytest.mark.usefixtures("frequent_readings")
def test_a_tool_idling_past_its_cpu_time_limit_is_not_killed(tmp_path: Path) -> None:
    """Test that the limit is on CPU time, not wall time: a tool that sleeps past it finishes."""
    script = f"import time\ntime.sleep({3 * TEST_CPU_LIMIT})\nprint('done')"

    with tool_cpu_limit(TEST_CPU_LIMIT):
        result = run_tool([sys.executable, "-c", script], tmp_path, 1)

    assert result.stdout.strip() == "done"


@pytest.mark.usefixtures("frequent_readings")
def test_a_helper_using_a_tools_cpu_time_limit_is_counted(tmp_path: Path) -> None:
    """Test that the CPU time of a helper process the tool is waiting for counts toward the tool's limit."""
    script = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {SPIN!r}], check=True)\n"

    with tool_cpu_limit(TEST_CPU_LIMIT), pytest.raises(ToolRunaway):
        _ = run_tool([sys.executable, "-c", script], tmp_path, 1)


@pytest.mark.usefixtures("frequent_readings")
def test_a_helper_that_ended_counts_toward_a_tools_cpu_time_limit(tmp_path: Path) -> None:
    """Test that the CPU time of a helper process that has exited and been waited for still counts toward the limit.

    The helper and then the tool each use most of the limit, the tool creating a file once the helper has exited,
    and then it sleeps, so that only both together reach it. The file shows that the tool was killed only after the
    helper had exited, rather than while it ran, as it could be on a slow machine if the helper alone reached it.
    """
    limit = 2 * TEST_CPU_LIMIT
    ready = tmp_path / "ready"
    helper = BURN_CPU.format(seconds=0.6 * limit)
    script = f"import subprocess, sys, time\nsubprocess.run([sys.executable, '-c', {helper!r}], check=True)\n"
    script += f"open({str(ready)!r}, 'w').close()\n" + BURN_CPU.format(seconds=0.6 * limit) + "time.sleep(60)\n"
    start = time.monotonic()

    with tool_cpu_limit(limit), pytest.raises(ToolRunaway):
        _ = run_tool([sys.executable, "-c", script], tmp_path, 1)

    assert ready.exists()
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT


def test_a_cpu_time_limit_only_applies_inside_its_block(tmp_path: Path) -> None:
    """Test that a tool started after the block has ended is not held to the block's limit."""
    with tool_cpu_limit(0.0):
        pass

    result = run_tool([sys.executable, "-c", BURN_CPU.format(seconds=0.1) + "print(1)"], tmp_path, 1)

    assert result.stdout.strip() == "1"


def test_a_tools_cpu_time_is_read_rarely_while_far_from_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the CPU time is read no sooner than it could reach the limit on every CPU, nor within a second.

    Wall time can only pass at one second a second.
    """
    monkeypatch.setattr("factortool.tools.os.process_cpu_count", lambda: 4, raising=True)

    assert tools._next_reading(100.0, 20.0) == pytest.approx(20.0)
    assert tools._next_reading(100.0, 20.0, wall=True) == pytest.approx(80.0)
    assert tools._next_reading(100.0, 99.0) == tools.CPU_TIME_READING_INTERVAL


def readings_meter(readings: list[float | None], *, exited: bool = False) -> tools._CpuMeter:
    """Make a meter whose tool, limited to 5 seconds, gives the readings in turn, and has exited or not.

    Returns:
        tools._CpuMeter: The meter.
    """
    values = iter(readings)

    return tools._CpuMeter("tool", "the run", lambda: next(values), 5.0, lambda: exited)


def test_a_reading_past_the_limit_is_confirmed_before_the_tool_is_killed() -> None:
    """Test that a reading that may have counted a helper twice is read again, and the tool killed only if it holds."""
    meter = readings_meter([10.0, 4.0, 10.0, 11.0])

    assert meter.check(0.0) == pytest.approx(tools.CPU_TIME_READING_INTERVAL)

    with pytest.raises(ToolRunaway) as raised:
        _ = meter.check(0.0)

    assert raised.value.cpu_time == pytest.approx(11.0)
    assert not raised.value.wall


def test_a_failed_reading_is_made_again_until_the_tool_exits() -> None:
    """Test that a reading that fails while the tool runs leaves it limited, its next reading made soon after.

    Only once its process has exited do the readings end.
    """
    meter = readings_meter([1.0, None, 10.0, 10.0])

    assert meter.check(0.0) is not None
    assert meter.check(5.0) == pytest.approx(5.0 + tools.CPU_TIME_READING_INTERVAL)

    with pytest.raises(ToolRunaway):
        _ = meter.check(6.0)

    assert readings_meter([None], exited=True).check(0.0) is None


def test_a_tool_that_has_exited_is_not_killed_past_its_limit() -> None:
    """Test that a tool whose process has exited, perhaps having done its work, isn't taken to have run away."""
    assert readings_meter([10.0, 11.0], exited=True).check(0.0) is None


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "waitid"), reason="Windows doesn't wait for a tool")
def test_a_tool_found_to_have_exited_still_gives_its_cpu_time(tmp_path: Path) -> None:
    """Test that finding a tool's process has exited doesn't wait for it, which would lose the CPU time it used."""
    with tools._ToolProcess([sys.executable, "-c", BURN_CPU.format(seconds=0.1)], cwd=tmp_path, text=True) as process:
        deadline = time.monotonic() + TOOL_STOP_TIMEOUT

        while not tools._exited(process) and time.monotonic() < deadline:
            time.sleep(0.01)

        assert tools._exited(process)
        _ = process.communicate()

    assert process.cpu_time is not None
    assert process.cpu_time >= 0.1


@pytest.mark.parametrize(
    ("platform", "detached_helpers", "in_job", "measured"),
    [
        ("linux", False, False, True),
        ("linux", True, False, True),
        ("darwin", False, False, True),
        ("darwin", True, False, False),
        ("freebsd14", True, False, False),
        ("win32", True, True, True),
        ("win32", False, False, False),
    ],
)
def test_a_tools_cpu_time_is_measured_where_its_whole_tree_can_be(
    platform: str, *, detached_helpers: bool, in_job: bool, measured: bool
) -> None:
    """Test that a tool's CPU time is measured, but not where helpers leave its tree off Linux, nor without a job."""
    assert tools._measures_cpu(platform, detached_helpers=detached_helpers, in_job=in_job) == measured


@pytest.mark.usefixtures("frequent_readings")
def test_a_tool_whose_cpu_time_cant_be_measured_is_killed_by_its_wall_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a tool whose CPU time can't be measured is killed once it has run for its limit's share of a thread.

    It sleeps, so only wall time passes, and has two threads, so it may run for half the limit. The floor on the wall
    time is lowered below that, so that the test needn't wait for it.
    """

    def unmeasured(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(tools, "_measures_cpu", unmeasured, raising=True)
    monkeypatch.setattr(tools, "MIN_CPU_LIMIT", 0.0, raising=True)
    start = time.monotonic()

    with tool_cpu_limit(TEST_CPU_LIMIT), pytest.raises(ToolRunaway) as raised:
        _ = run_tool([sys.executable, "-c", "import time\ntime.sleep(60)"], tmp_path, 2, description="the tool")

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert raised.value.wall
    assert raised.value.limit == pytest.approx(TEST_CPU_LIMIT / 2)
    assert raised.value.used >= TEST_CPU_LIMIT / 2
    assert raised.value.cpu_time is None
    assert "of wall time" in str(raised.value)


@pytest.mark.parametrize(("limit", "threads", "expected"), [(120.0, 32, MIN_CPU_LIMIT), (3200.0, 32, 100.0)])
def test_a_wall_time_limit_is_never_under_the_least_cpu_time_limit(
    monkeypatch: pytest.MonkeyPatch, limit: float, threads: int, expected: float
) -> None:
    """Test that a tool's wall time limit, where its CPU time can't be measured, is no less than any run's CPU time.

    Its CPU time limit's share of each of its many threads would be under it.
    """

    def unmeasured(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(tools, "_measures_cpu", unmeasured, raising=True)

    with tool_cpu_limit(limit):
        meter = tools._meter(["cado-nfs.py"], "CADO-NFS", Mock(), None, threads, detached_helpers=True)

    assert meter is not None
    assert meter.wall
    assert meter.limit == pytest.approx(expected)


def test_a_tool_running_away_is_not_a_failure_of_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a run of YAFU killed for running away neither adds to nor clears its method's streak of failures."""
    yafu = make_config(work_path=tmp_path).yafu_paths
    failing = Mock(side_effect=subprocess.CalledProcessError(1, "yafu"))
    monkeypatch.setattr("factortool.tools.run_tool", failing, raising=True)

    with pytest.raises(ToolFailure):
        _ = run_yafu("SIQS", 15, "siqs(15)", 1, yafu)

    runaway = Mock(side_effect=ToolRunaway("yafu", "SIQS on 15", 120.0, 100.0))
    monkeypatch.setattr("factortool.tools.run_tool", runaway, raising=True)

    with pytest.raises(ToolRunaway, match="against its limit of"):
        _ = run_yafu("SIQS", 15, "siqs(15)", 1, yafu)

    assert tool_failures.streaks() == {"SIQS": 1}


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


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Only Linux can reap a tool's detached helpers")


@linux_only
def test_a_tools_detached_helpers_are_counted_in_its_cpu_time(tmp_path: Path) -> None:
    """Test that the CPU time of helpers that leave the tool's process tree, as CADO-NFS's workers do, is counted."""
    done = tmp_path / "done"
    helper = BURN_CPU.format(seconds=0.5) + f"open({str(done)!r}, 'w').close()\n"
    cmd = make_tool_with_detached_helper([sys.executable, "-c", helper], done)

    assert (run_tool(cmd, tmp_path, 1).cpu_time or 0.0) < 0.45
    done.unlink()

    result = run_tool(cmd, tmp_path, 1, detached_helpers=True)

    assert result.cpu_time is not None
    assert result.cpu_time >= 0.45


@linux_only
@pytest.mark.parametrize("nested", [False, True], ids=["helper", "helpers-child"])
def test_a_tools_detached_helpers_are_killed_when_it_ends(tmp_path: Path, *, nested: bool) -> None:
    """Test that helpers a tool leaves running are killed once it has ended, rather than running on unwatched.

    A detached helper may run its own child, as CADO-NFS's client runs las.
    """
    heartbeat = tmp_path / "heartbeat"
    script = "import sys; print(sys.stdin.read().upper())"
    helper = make_tool_with_helper(heartbeat) if nested else make_heartbeat(heartbeat)
    cmd = make_tool_with_detached_helper(helper, heartbeat)

    result = run_tool(cmd, tmp_path, 1, detached_helpers=True)
    assert result.returncode == 0
    assert heartbeat_stopped(heartbeat)

    piped = run_tool([sys.executable, "-c", script], tmp_path, 1, stdin="factors", detached_helpers=True)
    assert piped.stdout.strip() == "FACTORS"


@linux_only
def test_a_tools_detached_helpers_are_killed_at_its_deadline(tmp_path: Path) -> None:
    """Test that the deadline kills the helpers that left the tool's process tree, too."""
    heartbeat = tmp_path / "heartbeat"
    cmd = make_tool_with_detached_helper(make_heartbeat(heartbeat), tmp_path / "never")
    start = time.monotonic()

    with tool_deadline(start + 1.0), pytest.raises(ToolDeadlineExceeded):
        _ = run_tool(cmd, tmp_path, 1, detached_helpers=True)

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(heartbeat)


@linux_only
def test_an_abandoned_tools_detached_helpers_are_killed(tmp_path: Path) -> None:
    """Test that abandoning the running tools kills the helpers that left a tool's process tree."""
    heartbeat = tmp_path / "heartbeat"
    cmd = make_tool_with_detached_helper(make_heartbeat(heartbeat), tmp_path / "never")

    def abandon() -> None:
        wait_for_heartbeat(heartbeat)
        tools.abandon_tools()

    thread = threading.Thread(target=abandon)
    thread.start()
    start = time.monotonic()

    with pytest.raises(Interrupted):
        _ = run_tool(cmd, tmp_path, 1, detached_helpers=True)

    thread.join()
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(heartbeat)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a tool's job instead")
@pytest.mark.parametrize("killed_by", ["abandonment", "deadline"])
def test_a_helper_that_escapes_killing_its_tools_group_is_killed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, killed_by: str
) -> None:
    """Test that a helper a tool's group kill missed, as macOS's may miss one being forked, is killed by the next.

    It is killed whether the run waits for it, as when the tool is abandoned, or ends without it, at its deadline.
    """
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        heartbeat = tmp_path / "heartbeat"
        killpg = os.killpg
        missed: list[int] = []

        def kill_only_the_tool_first(pgid: int, signum: int) -> None:
            if not missed:
                missed.append(pgid)
                os.kill(pgid, signum)
            else:
                killpg(pgid, signum)

        def abandon() -> None:
            wait_for_heartbeat(heartbeat)
            tools.abandon_tools()

        monkeypatch.setattr(os, "killpg", kill_only_the_tool_first, raising=True)
        start = time.monotonic()

        if killed_by == "abandonment":
            thread = threading.Thread(target=abandon)
            thread.start()

            with pytest.raises(Interrupted):
                _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)

            thread.join()
        else:
            with tool_deadline(start + 1.0), pytest.raises(ToolDeadlineExceeded):
                _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)

        assert missed
        assert time.monotonic() - start < TOOL_STOP_TIMEOUT
        assert heartbeat_stopped(heartbeat)


def test_stopping_a_group_of_runs_kills_its_tools_and_those_started_in_it_later(tmp_path: Path) -> None:
    """Test that stopping a group kills its running tool and any it starts later, each raising ToolStopped.

    A tool run outside the group isn't stopped with it, and the stopped runs aren't counted as failing.
    """
    heartbeat = tmp_path / "heartbeat"
    group = ToolGroup()

    def stop() -> None:
        wait_for_heartbeat(heartbeat)
        stop_tools(group)

    thread = threading.Thread(target=stop)
    thread.start()
    start = time.monotonic()

    with tool_group(group), pytest.raises(ToolStopped):
        _ = run_tool(make_tool_with_helper(heartbeat), tmp_path, 1)

    thread.join()
    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert heartbeat_stopped(heartbeat)

    with tool_group(group), pytest.raises(ToolStopped):
        _ = run_tool([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, 1)

    assert time.monotonic() - start < TOOL_STOP_TIMEOUT
    assert run_tool([sys.executable, "-c", "print('ok')"], tmp_path, 1).stdout.strip() == "ok"
    assert not group.processes or all(x.poll() is not None for x in group.processes)
    assert tool_failures.streaks() == {}


@pytest.mark.parametrize("seen_running", [False, True], ids=["seen-exited", "seen-running"])
def test_a_tool_that_finished_before_its_group_was_stopped_keeps_its_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, seen_running: bool
) -> None:
    """Test that a run whose tool exited successfully before its group was stopped keeps its result.

    The group is stopped once the tool has exited and been waited for, but before its run has left the group. Whether
    stop_tools sees that it has exited or, as it would just before the tool exits, takes it to be running, the run
    gives the tool's output rather than raising ToolStopped.
    """
    exited = threading.Event()
    stopped = threading.Event()
    untrack = tools._untrack

    def untrack_once_stopped(process: tools._ToolProcess, description: str) -> Interrupted | ToolStopped | None:
        exited.set()
        _ = stopped.wait(TOOL_STOP_TIMEOUT)
        return untrack(process, description)

    def exited_as_seen(process: tools._ToolProcess) -> bool:
        return False if seen_running else process.returncode is not None

    monkeypatch.setattr(tools, "_untrack", untrack_once_stopped, raising=True)
    monkeypatch.setattr(tools, "_exited", exited_as_seen, raising=True)
    group = ToolGroup()
    results: list[CompletedTool | BaseException] = []

    def run() -> None:
        with tool_group(group):
            try:
                results.append(run_tool([sys.executable, "-c", "print('found')"], tmp_path, 1))
            except BaseException as e:  # ruff: ignore[catch-exception-or-base-exception] (The test checks what the run raised)
                results.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    assert exited.wait(TOOL_STOP_TIMEOUT)
    stop_tools(group)
    stopped.set()
    thread.join()

    assert len(results) == 1
    assert isinstance(results[0], CompletedTool)
    assert results[0].stdout.strip() == "found"


@linux_only
@pytest.mark.parametrize(
    ("script", "returncode"),
    [("raise SystemExit(3)", 3), ("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", 128 + signal.SIGTERM)],
    ids=["status", "signal"],
)
def test_a_tool_with_detached_helpers_fails_as_it_exited(tmp_path: Path, script: str, returncode: int) -> None:
    """Test that a tool run by the reaper fails with its own exit status, or 128 plus the signal that killed it."""
    with pytest.raises(subprocess.CalledProcessError) as error:
        _ = run_tool([sys.executable, "-c", script], tmp_path, 1, detached_helpers=True)

    assert error.value.returncode == returncode
    assert cast("list[str]", error.value.cmd) == [sys.executable, "-c", script]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a tool's job instead")
def test_a_reaper_that_does_not_exit_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a reaper still running a while after first being asked to end is killed, so its run isn't waited on.

    Abandonment repeats while the run goes on, but the reaper is killed once.
    """
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        monkeypatch.setattr("factortool.tools.REAPER_GRACE", 0.1, raising=True)
        process = Mock(spec=tools._ToolProcess, pid=1234, reaper=True, reaper_timer=None)

        tools._kill_tool(process, None)
        timer = cast("threading.Timer", process.reaper_timer)
        tools._kill_tool(process, None)
        tools._kill_tool(process, None)

        assert cast("threading.Timer", process.reaper_timer) is timer

        timer.join(TOOL_STOP_TIMEOUT)
        send_signal = cast("Mock", process.send_signal)

        assert [call.args for call in send_signal.call_args_list] == [(signal.SIGTERM,)] * 3 + [(signal.SIGKILL,)]


@linux_only
def test_a_tool_with_detached_helpers_does_not_inherit_ignored_signals(tmp_path: Path) -> None:
    """Test that the tool doesn't inherit the signals Python ignores, SIGPIPE among them, as subprocess ensures."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        # Python ignores them itself, so the tool is grep.
        status = run_tool(["grep", "^SigIgn:", "/proc/self/status"], tmp_path, 1, detached_helpers=True).stdout
        ignored = int(status.split()[1], 16)

        assert not ignored & (1 << (signal.SIGPIPE - 1) | 1 << (signal.SIGXFSZ - 1))


@linux_only
def test_a_tool_with_detached_helpers_that_cannot_start_fails_saying_why(tmp_path: Path) -> None:
    """Test that a tool the reaper can't start fails with the reason, as its error output."""
    with pytest.raises(subprocess.CalledProcessError) as error:
        _ = run_tool([str(tmp_path / "missing")], tmp_path, 1, detached_helpers=True)

    assert "missing" in cast("str", error.value.stderr)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows counts a job's every process")
def test_a_tool_with_detached_helpers_has_no_cpu_time_where_they_cannot_be_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that without a subreaper, as on macOS, the CPU time of a tool with detached helpers is unknown."""
    monkeypatch.setattr("factortool.tools.sys.platform", "darwin", raising=True)

    assert run_tool([sys.executable, "-c", "pass"], tmp_path, 1, detached_helpers=True).cpu_time is None
    assert run_tool([sys.executable, "-c", "pass"], tmp_path, 1).cpu_time is not None


def test_cado_nfs_is_run_as_a_tool_with_detached_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that CADO-NFS is run so that its workers, which daemonize, are counted and killed with it."""
    run = Mock(return_value=CompletedTool([], 0, "3 5\n", ""))
    monkeypatch.setattr("factortool.tools.run_tool", run, raising=True)

    _ = run_cado_nfs("CADO-NFS", 15, 1, Path("cado-nfs.py"), tmp_path)

    assert run.call_args.kwargs["detached_helpers"] is True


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


VECTOR_RHO = "rho: x^2 + {3,2,1,4,5,6,7,8} (8 lanes), starting 1000 iterations on C19\n"
SERIAL_RHO = "rho: x^2 + 3, starting 1000 iterations on C19 \n"


@pytest.mark.parametrize(
    ("output", "expected"),
    [(VECTOR_RHO, 8), (SERIAL_RHO, 3), ("rho: x^2 + {3,2,1,4} (4 lanes), starting 9 iterations\n", 4), ("", None)],
    ids=["vector", "serial", "four-lanes", "silent"],
)
def test_rhos_polynomials_are_read_from_its_start(output: str, expected: int | None) -> None:
    """Test that rho's polynomials are its vectorized rho's lanes, or its serial rho's three."""
    assert parse_yafu_rho_polynomials(output) == expected


PM1_START = "pm1: starting B1 = 100K, B2 = 10M on C40\n"
VECTOR_PM1 = PM1_START + "pm1: using vec P+/-1 with 8 bases, GMP-ECM stage 2 on 2 lanes\n"
FFT_PM1 = (
    PM1_START
    + "pm1: using vec P+/-1 with 8 bases, FFT stage 2 on all lanes (GMP-ECM-sized B2)\n"
    + "pm1: vec P+/-1 stage 1 took 0.0066 seconds.\n"
    + "pm1: FFT stage 2: B2 = 11926529, D = 4620, dF = 512 (480 baby roots), 5 blocks, 7 NTT primes\n"
)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (VECTOR_PM1, Pm1Method(8, 2, PP1_EFFECTIVE_B2)),
        (PM1_START + "pm1: using vec P+/-1 with 8 bases, GMP-ECM stage 2 on 0 lanes\n", Pm1Method(8, 0, 19_460_920)),
        (FFT_PM1, Pm1Method(8, 8, 11_926_529)),
        (FFT_PM1.split("pm1: vec")[0], None),
        (
            FFT_PM1.split("pm1: FFT")[0] + "pm1: FFT stage 2 unavailable for these parameters, using GMP-ECM stage 2\n",
            Pm1Method(8, 2, PP1_EFFECTIVE_B2),
        ),
        (PM1_START + "pm1: Process took 0.0106 seconds.\n", GMP_ECM_PM1),
        ("", None),
    ],
    ids=["vector", "no-stage-2", "fft", "fft-without-stage-2", "fft-unavailable", "gmp-ecm", "silent"],
)
def test_how_p_1_runs_is_read_from_its_start(output: str, expected: Pm1Method | None) -> None:
    """Test that P-1 is the vectorized P±1 YAFU reports, with its own stage 2 to the bound it reports, or GMP-ECM's."""
    assert parse_yafu_pm1(output) == expected


def test_yafu_is_asked_for_its_version_verbosely_while_running_rho_and_p_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that YAFU is run with -v, as it reports its version only when verbose, on rho and P-1, to see how they run.

    P-1 runs with factortool's bounds, as the bound of YAFU's own stage 2 depends on them.
    """
    run_tool = Mock(return_value=CompletedTool([], 0, YAFU_BANNER + VECTOR_RHO + VECTOR_PM1, ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    build = probe_yafu(make_config(work_path=tmp_path).yafu_paths)
    command = cast("list[str]", run_tool.call_args.args[0])
    probe = 10_000_000_000_000_000_087 * 100_000_000_000_000_000_129

    assert build == YafuBuild("3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)", 8, Pm1Method(8, 2, PP1_EFFECTIVE_B2))
    assert "-v" in command
    assert command[-6:] == ["-rhomax", "1000", "-B1pm1", "100000", "-B2pm1", "10000000"]
    assert run_tool.call_args.kwargs["stdin"] == f"pm1(rho({probe}))\n"


def test_a_yafu_that_reports_no_rho_or_p_1_leaves_them_unknown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a YAFU that reports its version but not starting rho or P-1 leaves only how they run unknown."""
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, YAFU_BANNER, "")))

    assert probe_yafu(make_config(work_path=tmp_path).yafu_paths) == YafuBuild("3.1.9 (GMP-ECM 7.0.6, GMP 6.3.0)")


def test_yafu_is_probed_under_a_cpu_limit_and_running_away_leaves_its_build_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that YAFU's probe runs under PROBE_CPU_LIMIT, and that its running away leaves its build unknown."""
    limits: list[float | None] = []

    def runaway(*_args: object, **_kwargs: object) -> CompletedTool:
        limits.append(tools._cpu_limit.get())
        runaway = ToolRunaway("yafu", "probe", tools.PROBE_CPU_LIMIT + 1.0, tools.PROBE_CPU_LIMIT)
        raise runaway

    monkeypatch.setattr("factortool.tools.run_tool", runaway, raising=True)

    assert probe_yafu(make_config(work_path=tmp_path).yafu_paths) == YafuBuild()
    assert limits == [tools.PROBE_CPU_LIMIT]
    assert tool_failures._streaks == {}


def test_a_yafu_that_cannot_give_its_version_is_not_counted_as_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that YAFU failing to give its version leaves it unknown, without counting towards YAFU's failures."""
    monkeypatch.setattr("factortool.tools.run_tool", Mock(side_effect=OSError("no yafu")), raising=True)

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES):
        assert probe_yafu(make_config(work_path=tmp_path).yafu_paths) == YafuBuild()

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


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("something failed: tid = 1, vec = 7 has zero result\n", True),
        ("ecm: 8/16 curves on C49 @ B1=250000, B2=116268589something failed: tid = 0, vec = 3 has zero result\n", True),
        ("ecm: 16/16 curves on C49 @ B1=250000, B2=116268589\n", False),
    ],
    ids=["alone", "after-progress", "none"],
)
def test_avx_ecm_reporting_a_zero_result_is_read_wherever_it_is_printed(output: str, *, expected: bool) -> None:
    """Test that AVX-ECM's report of a curve with a zero result is read, even run on from its progress."""
    assert parse_avx_ecm_zero_result(output) is expected


def test_the_time_left_is_until_the_current_deadline() -> None:
    """Test that the time left is that before the deadline set for the thread's tools, or none without one."""
    assert time_left() is None

    with tool_deadline(time.monotonic() + 100.0):
        left = time_left()

    assert left is not None
    assert 99.0 < left <= 100.0
