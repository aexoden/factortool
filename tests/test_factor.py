# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Factoring tests for factortool."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable

    from factortool.chances import PretestMethod
    from factortool.config import Config

import pytest

from loguru import logger

from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL, MAX_CONSECUTIVE_TOOL_FAILURES
from factortool.costs import Step
from factortool.ecm import gmp_ecm_default_b2
from factortool.explore import explorer_for
from factortool.interrupt import Interrupted
from factortool.jobs import CpuPool, job_cpus
from factortool.model import FIRST_ECM_STAGE, STAGES, Decision, FactoringModel, default_ecm_level, stage_position
from factortool.number import (
    EcmRun,
    Number,
    Outcome,
    check_yafu_nfs_output,
    factor_ecm,
    factor_nfs_cado,
    factor_tf,
    factor_yafu,
    factor_yafu_direct,
    resolve_composite,
    run_tf,
)
from factortool.pretesting import theoretical_weights
from factortool.progress import CompositeProgress, EcmWork
from factortool.scaling import JobSizing
from factortool.tools import (
    CadoNfsError,
    CompletedTool,
    ToolError,
    ToolFailure,
    ToolResult,
    YafuError,
    run_tool,
    tool_deadline,
)
from factortool.util import format_number

from .helpers import (
    FinishingModel,
    ScriptedModel,
    ecm_run,
    ecm_to,
    fake_time,
    flat_costs,
    ladder_curves,
    make_config,
    make_model,
    make_number,
    schedule_work,
)

# The depth weights of theory alone, which a split leaves unchanged, as it says nothing of pretesting no one did.
THEORY = tuple(cast("list[float]", theoretical_weights().tolist()))

# The stages that run rho and P-1.
RHO = 1
PM1 = 2

# The pretests run before ECM.
PRETESTED: frozenset[PretestMethod] = frozenset({"tf", "rho", "pm1"})

# A composite below the CADO-NFS minimum.
C56 = 10**55 + 1

# Composites on either side of the YAFU NFS minimum, each with a small factor.
C84 = 10**83 + 1
C84_SPLIT = [11, C84 // 11]
C90 = 10**89 + 7 * 13
C90_SPLIT = [101, C90 // 101]


def ecm_stage(level: int) -> int:
    """Give the stage of a level of ECM.

    Returns:
        int: The stage.
    """
    return FIRST_ECM_STAGE + level - ECM_MIN_LEVEL


def ecm_asked(factors: list[int], level: int, curves: int | None) -> EcmRun:
    """Build the outcome of a run of ECM at a level that ran the curves asked for, or the level's own if none were.

    Returns:
        EcmRun: The outcome.
    """
    level_curves, b1 = ECM_CURVES[level]

    return EcmRun(factors, EcmWork(b1=b1, curves=curves or level_curves))


def is_prime_unless_c90(n: int) -> bool:
    """Treat every number but C90 as prime, so that only C90 needs factoring.

    Returns:
        bool: Whether n is to be treated as prime.
    """
    return n != C90


def never_prime(_n: int) -> bool:
    """Treat every number as composite, so that test factors need not be real primes.

    Returns:
        bool: Always False.
    """
    return False


def yafu_output(factors: list[int], *, nfs: bool = False) -> str:
    """Build the part of YAFU's output that lists the given factors, after the start of a run of NFS if asked.

    Returns:
        str: The list of factors, in YAFU's format.
    """
    return (
        (f"nfs: commencing nfs on c{len(str(math.prod(factors)))}: {math.prod(factors)}\n" if nfs else "")
        + "\n\n***factors found***\n"
        + "".join(f"C{len(str(x))} = {x}\n" for x in factors)
        + "\nans = 1\n"
    )


def test_tf() -> None:
    """Test trial factoring."""
    n = 15825810
    assert factor_tf(n) == [2, 3, 5, 7, 11, 13, 17, 31]


def test_tf_time_excludes_generating_the_primes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that generating the trial factoring primes on first use doesn't count towards the time taken."""
    clock = 0

    def small_primes() -> tuple[int, ...]:
        nonlocal clock
        clock += 1_000_000_000
        return (2, 3, 5)

    monkeypatch.setattr("factortool.number.small_primes", small_primes)
    monkeypatch.setattr("factortool.number.time", fake_time(perf_counter_ns=lambda: clock))

    run = run_tf(2 * 3 * 5 * 7 * 11, None)

    assert run.factors == [2, 3, 5, 77]
    assert run.execution_time == pytest.approx(0.0)


def test_tf_splits_a_square_of_a_prime_above_its_bound() -> None:
    """Test that a cofactor that is the square of a prime too large to trial divide is split into both primes."""
    p = 1_000_003

    assert factor_tf(2 * p * p) == [2, p, p]


def resumed_number(n: int, factors: list[int]) -> Number:
    """Build a Number resuming from factors found by a previous run.

    Returns:
        Number: The resumed number.
    """
    return Number(n, make_config(), make_model(), None, factors)


def test_a_number_resumes_from_saved_factors() -> None:
    """Test that saved factors are split into primes and the composites still to be factored."""
    number = resumed_number(15015, [1001, 3, 5])

    assert (number.prime_factors, number.composite_factors) == ([3, 5], [1001])
    assert number.partially_factored
    assert number.known_factors == [3, 5, 1001]


@pytest.mark.parametrize("factors", [[3, 5], [1, 15015], [-3, -5005], []], ids=["product", "one", "negative", "none"])
def test_a_number_ignores_saved_factors_that_are_not_a_factorization(factors: list[int]) -> None:
    """Test that a number starts from scratch if its saved factors are missing or unusable."""
    number = resumed_number(15015, factors)

    assert (number.prime_factors, number.composite_factors) == ([], [15015])
    assert not number.partially_factored


@pytest.mark.parametrize("n", [1, 0, -15], ids=["one", "zero", "negative"])
def test_a_number_below_two_is_rejected(n: int) -> None:
    """Test that a number with no prime factorization is refused rather than treated as a composite."""
    with pytest.raises(ValueError, match="cannot be factored"):
        _ = make_number(n)


def test_a_number_split_into_composites_is_partially_factored() -> None:
    """Test that progress is recognized even when no prime factor has been found yet."""
    assert resumed_number(1001 * 1003, [1001, 1003]).partially_factored


def test_a_partial_result_is_reported_only_once() -> None:
    """Test that reporting a partial factorization again does not submit it a second time."""
    submit = Mock()
    number = Number(2 * 1001, make_config(), make_model(), Mock(submit=submit), [2, 1001])

    number.report_partial()
    number.report_partial()

    submit.assert_called_once_with([number])


def test_a_partial_result_without_a_prime_factor_is_not_reported() -> None:
    """Test that a number split only into composites has nothing worth reporting yet."""
    submit = Mock()
    number = Number(1001 * 1003, make_config(), make_model(), Mock(submit=submit), [1001, 1003])

    number.report_partial()

    submit.assert_not_called()


def test_each_composite_follows_its_own_decisions() -> None:
    """Test that a number needs a stage while any composite's model chooses it, or one before it."""
    small, large = 10**30 + 1, 10**50 + 1
    number = make_number(small * large)
    number._model = ecm_to(lambda digits: ECM_MIN_LEVEL + 1 if digits < 40 else ECM_MIN_LEVEL + 3)
    number.composite_factors = [small, large]
    number._progress = {
        small: CompositeProgress(n=small, completed=PRETESTED, ecm_work=schedule_work(ECM_MIN_LEVEL + 1)),
        large: CompositeProgress(n=large, completed=PRETESTED, ecm_work=schedule_work(ECM_MIN_LEVEL + 2)),
    }

    assert not number.needs(FIRST_ECM_STAGE + 2)
    assert number.needs(FIRST_ECM_STAGE + 3)
    assert number.needs_final()


def test_a_level_ecm_left_incomplete_is_not_run_again() -> None:
    """Test that a composite whose next level already ran on it, cut short, is finished instead of running it again."""
    n = 10**40 + 1
    number = make_number(n)
    number._model = ecm_to(ECM_MIN_LEVEL + 3)
    number._progress = {n: CompositeProgress(n=n, completed=PRETESTED)}

    assert number._decision(n).stage == FIRST_ECM_STAGE

    number._ecm_runs.add((n, ECM_MIN_LEVEL))

    assert number._decision(n) == Decision(final_method="siqs")


def test_yafu_nfs_forces_nfs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that YAFU NFS is forced below YAFU's QS/NFS crossover."""
    run_tool = Mock(return_value=CompletedTool([], 0, yafu_output(C90_SPLIT, nfs=True), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    factors = factor_yafu(C90, "nfs", make_config(work_path=tmp_path).yafu_paths)

    cmd = cast("list[str]", run_tool.call_args.args[0])
    assert factors == C90_SPLIT
    assert cmd[1] == f"nfs({C90})"
    assert cmd[cmd.index("-xover") + 1] == "1"


STARTED = "nfs: commencing nfs on c90: 1\n"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (STARTED, None),
        ("WARNING: could not find ggnfs sievers, reverting to siqs!\n", "GGNFS's sievers"),
        ("nfs has not been enabled\n", "built without NFS"),
        ("nfs: input of size 75 is below the GNFS polynomial-search minimum of 81 digits, using siqs\n", "SIQS"),
        (STARTED + "starting SIQS on c75: 1\n", "SIQS"),
        (STARTED + "nfs: commencing cado-msieve nfs on c90: 1\n", "sets cadoMsieve"),
        ("***factors found***\n", "silences it"),
    ],
)
def test_yafu_must_run_its_own_nfs(output: str, expected: str | None) -> None:
    """Test that YAFU falling back to SIQS, running CADO-NFS with msieve or not reporting its NFS is caught."""
    problem = check_yafu_nfs_output(output)

    if expected is None:
        assert problem is None
    else:
        assert problem is not None
        assert expected in problem


def test_yafu_nfs_falling_back_to_siqs_counts_as_a_failure_of_yafu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that YAFU running SIQS instead of NFS, as it does without GGNFS's sievers, fails as YAFU failing does.

    Three runs in a row say that YAFU's NFS is broken.
    """
    output = f"WARNING: could not find ggnfs sievers, reverting to siqs!\nstarting SIQS on c90: {C90}\n"
    run_tool = Mock(return_value=CompletedTool([], 0, output + yafu_output(C90_SPLIT), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    yafu = make_config(work_path=tmp_path).yafu_paths

    for _ in range(2):
        with pytest.raises(ToolFailure, match="couldn't find GGNFS's sievers"):
            _ = factor_yafu(C90, "nfs", yafu)

    with pytest.raises(YafuError, match="3 times in a row"):
        _ = factor_yafu(C90, "nfs", yafu)


@pytest.mark.parametrize("tool", ["nfs_yafu", "nfs_cado"])
def test_nfs_is_not_run_below_its_minimum(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool: str) -> None:
    """Test that asking for NFS on a composite too small for it is a bug, rather than a run that found nothing."""
    run_tool = Mock()
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    calls: dict[str, Callable[[], object]] = {
        "nfs_yafu": lambda: factor_yafu(C84, "nfs", make_config().yafu_paths),
        "nfs_cado": lambda: factor_nfs_cado(C56, Path("cado-nfs.py"), tmp_path),
    }

    with pytest.raises(ValueError, match="needs at least"):
        _ = calls[tool]()

    run_tool.assert_not_called()


def test_final_factoring_chooses_a_method_for_each_composite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that each remaining composite is factored with the cheapest final method eligible for its own size."""
    settings = {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True, "use_nfs_yafu": True}
    model = FinishingModel({"siqs": 100.0, "nfs_yafu": 50.0, "nfs_cado": 80.0}, **settings)
    number = Number(C84 * C90, make_config(**settings), model, None)
    number.composite_factors = [C84, C90]
    calls: list[tuple[int, str]] = []

    splits = {C84: C84_SPLIT, C90: C90_SPLIT}

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        calls.append((n, method + "_yafu"))
        return splits[n]

    def factor_nfs_cado(n: int, *_args: object) -> list[int]:
        calls.append((n, "nfs_cado"))
        return splits[n]

    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.factor_nfs_cado", factor_nfs_cado, raising=True)

    # Treat the cofactors as prime, so that only the two composites need a final method.
    def is_prime(n: int) -> bool:
        return n not in splits

    monkeypatch.setattr("factortool.number.is_prime", is_prime, raising=True)

    number.factor_final()

    assert calls == [(C84, "nfs_cado"), (C90, "nfs_yafu")]


def test_an_explored_final_method_runs_as_the_final_method(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite whose model explores a final method runs it in the final step."""
    number = make_number(C90)
    number._model = ScriptedModel(lambda _: Decision(final_method="nfs_yafu", explore=True), use_nfs_yafu=True)
    run_final = Mock(return_value=C90_SPLIT)
    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    assert number.factor_stage(FIRST_ECM_STAGE) is None
    run_final.assert_not_called()
    number.factor_final()

    run_final.assert_called_once_with(C90, "nfs_yafu", limit=False)
    assert number.factored


def test_tools_inherit_the_environment_with_their_thread_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a tool keeps the surrounding environment, with OpenMP limited to the threads it is allowed."""
    monkeypatch.setenv("FACTORTOOL_TEST", "inherited")
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    script = "import os; print(os.environ['FACTORTOOL_TEST'], os.environ['OMP_NUM_THREADS'], 'PATH' in os.environ)"

    result = run_tool([sys.executable, "-c", script], tmp_path, 3)

    assert result.stdout.split() == ["inherited", "3", "True"]


def test_tools_do_not_see_the_virtual_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool doesn't find factortool's virtual environment on PATH, as CADO-NFS would then use its Python."""
    venv_path = tmp_path / "venv"
    venv_bin = venv_path / ("Scripts" if sys.platform == "win32" else "bin")
    other_bin = tmp_path / "bin"
    monkeypatch.setattr("sys.prefix", str(venv_path), raising=True)
    monkeypatch.setattr("sys.base_prefix", str(tmp_path / "base"), raising=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv_bin), str(other_bin), str(venv_bin)]))
    monkeypatch.setenv("VIRTUAL_ENV", str(venv_path))
    script = "import os; print(os.environ['PATH']); print('VIRTUAL_ENV' in os.environ)"

    result = run_tool([sys.executable, "-c", script], tmp_path, 1)

    assert result.stdout.splitlines() == [str(other_bin), "False"]


@pytest.mark.parametrize(
    ("tool", "threads"),
    [("ecm", 4), ("rho", 1), ("pm1", 1), ("siqs", 4), ("nfs", 4), ("yafu_direct", 4), ("nfs_cado", 4)],
)
def test_tools_are_given_the_threads_their_method_can_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool: str, threads: int
) -> None:
    """Test that the single-threaded methods are limited to one thread, and every other method to its job's CPUs.

    The tool's own thread option has to agree with the budget, as OMP_NUM_THREADS only limits what uses OpenMP.
    """
    output = " ".join(map(str, C90_SPLIT)) if tool == "nfs_cado" else yafu_output(C90_SPLIT, nfs=tool == "nfs")
    run_tool = Mock(return_value=CompletedTool([], 0, output, ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)
    yafu = config.yafu_paths

    with CpuPool(4).job(4):
        if tool == "ecm":
            _ = factor_ecm(C90, ECM_MIN_LEVEL, yafu, curves=ECM_CURVES[ECM_MIN_LEVEL][0])
        elif tool == "yafu_direct":
            _ = factor_yafu_direct(C90, yafu)
        elif tool == "nfs_cado":
            _ = factor_nfs_cado(C90, Path("cado-nfs.py"), tmp_path)
        else:
            _ = factor_yafu(C90, tool, yafu)

    cmd = cast("list[str]", run_tool.call_args.args[0])
    option = "-t" if tool == "nfs_cado" else "-threads"

    # YAFU uses a single thread unless told otherwise.
    assert (int(cmd[cmd.index(option) + 1]) if option in cmd else 1) == threads
    assert run_tool.call_args.args[2] == threads

    if tool == "ecm":
        assert cmd[1] == f"ecm({C90}, {ECM_CURVES[ECM_MIN_LEVEL][0]})"
        assert cmd[cmd.index("-B1ecm") + 1] == str(ECM_CURVES[ECM_MIN_LEVEL][1])


def failing_tools(tmp_path: Path) -> dict[str, tuple[Callable[[], object], type[ToolError]]]:
    """Build a call to each tool-backed factoring function, with the error its repeated failure should give.

    Returns:
        dict[str, tuple[Callable[[], object], type[ToolError]]]: The call and error type by name.
    """
    config = make_config(work_path=tmp_path, yafu_path=tmp_path / "missing-yafu")
    yafu = config.yafu_paths

    return {
        "ecm": (lambda: factor_ecm(C90, ECM_MIN_LEVEL, yafu, curves=ECM_CURVES[ECM_MIN_LEVEL][0]), YafuError),
        "rho": (lambda: factor_yafu(C90, "rho", yafu), YafuError),
        "siqs": (lambda: factor_yafu(C90, "siqs", yafu), YafuError),
        "yafu_direct": (lambda: factor_yafu_direct(C90, yafu), YafuError),
        "nfs_cado": (lambda: factor_nfs_cado(C90, tmp_path / "missing", tmp_path), CadoNfsError),
    }


TOOLS = ["ecm", "rho", "siqs", "yafu_direct", "nfs_cado"]


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_exiting_with_an_error_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool: str) -> None:
    """Test that a tool exiting with an error is a failure carrying its output."""
    failure = subprocess.CalledProcessError(1, [], "", "something broke\n")
    monkeypatch.setattr("factortool.tools.run_tool", Mock(side_effect=failure), raising=True)

    with pytest.raises(ToolFailure, match=r"something broke$"):
        _ = failing_tools(tmp_path)[tool][0]()


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_that_cannot_be_started_fails(tmp_path: Path, tool: str) -> None:
    """Test that a missing tool binary is a failure rather than an unhandled OSError."""
    with pytest.raises(ToolFailure, match="missing"):
        _ = failing_tools(tmp_path)[tool][0]()

    assert list(tmp_path.glob("*-*/")) == []


@pytest.mark.parametrize(
    ("tool", "output", "problem"),
    [
        ("ecm", "eof; done processing batchfile\n", "no factors"),
        ("rho", yafu_output([7, 13]), "do not multiply back"),
        ("rho", yafu_output([1, C90]), "do not multiply back"),
        ("siqs", yafu_output([C90]), "did not find a factor"),
        ("yafu_direct", "", "no factors"),
        ("yafu_direct", yafu_output([C90]), "did not find a factor"),
        ("nfs_cado", "Error occurred, terminating", "could not be understood"),
        ("nfs_cado", "", "no factors"),
        ("nfs_cado", "7 13", "do not multiply back"),
        ("nfs_cado", str(C90), "did not find a factor"),
    ],
)
def test_tool_returning_an_unusable_result_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool: str, output: str, problem: str
) -> None:
    """Test that output that isn't a factorization of the number is a failure."""
    run_tool = Mock(return_value=CompletedTool([], 0, output, ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)

    with pytest.raises(ToolFailure, match=problem):
        _ = failing_tools(tmp_path)[tool][0]()


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_failing_repeatedly_raises_its_tool_error(tmp_path: Path, tool: str) -> None:
    """Test that a tool that keeps failing raises that tool's error, carrying its exit status."""
    call, error_type = failing_tools(tmp_path)[tool]

    for _ in range(MAX_CONSECUTIVE_TOOL_FAILURES - 1):
        with pytest.raises(ToolFailure):
            _ = call()

    with pytest.raises(error_type, match="broken installation"):
        _ = call()


def test_tool_start_failure_names_the_tool_when_the_platform_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a failure to start a tool names its binary, as Windows reports the error without one."""
    failure = FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setattr("factortool.tools.subprocess.Popen", Mock(side_effect=failure), raising=True)

    with pytest.raises(FileNotFoundError, match="missing-tool"):
        _ = run_tool(["missing-tool"], tmp_path, 1)


def test_a_tool_failure_sets_the_number_aside(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number a tool fails on is left as it was, with nothing further to do for it this run."""
    number = make_number(C90)
    factor_yafu = Mock(side_effect=ToolFailure("YAFU failed"))
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    number._run_stage(C90, RHO)

    assert number.tool_failed
    assert not number.active
    assert not number.needs(len(STAGES) - 1)
    assert number.composite_factors == [C90]
    assert number.started
    assert number.outcome is Outcome.FAILED


def test_a_number_no_method_was_run_on_is_not_started() -> None:
    """Test that a number is not counted as worked on merely for resuming with factors from a previous run."""
    number = resumed_number(15015, [1001, 3, 5])

    assert not number.started
    assert number.outcome is Outcome.NOT_STARTED


def test_a_method_that_finds_nothing_still_starts_the_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number is unfinished, rather than not started, once a method has run on it without success."""
    number = make_number(C90)
    monkeypatch.setattr("factortool.number.factor_yafu", Mock(return_value=[C90]), raising=True)

    number._run_stage(C90, RHO)

    assert number.methods == []
    assert number.outcome is Outcome.UNFINISHED


def test_a_factored_number_is_factored_whatever_else_happened(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number factored just before its assignment ran out is not reported as expired."""
    number = make_number(C90)
    monkeypatch.setattr("factortool.number.factor_yafu", Mock(return_value=C90_SPLIT), raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    number._run_stage(C90, RHO)
    number.expires_at = 0.0

    assert number.outcome is Outcome.FACTORED


@pytest.mark.parametrize(
    ("started", "tool_failed", "outcome"),
    [(False, False, Outcome.EXPIRED), (True, False, Outcome.EXPIRED), (True, True, Outcome.FAILED)],
    ids=["skipped", "cut short", "failed"],
)
def test_an_expired_assignment_outranks_everything_but_a_tool_failure(
    started: bool,
    tool_failed: bool,
    outcome: Outcome,
) -> None:
    """Test that an unfactored number whose assignment ran out is expired unless a tool failed on it."""
    number = make_number(C90)
    number.expires_at = 0.0
    number.started = started
    number.tool_failed = tool_failed

    assert number.outcome is outcome


def final_number(monkeypatch: pytest.MonkeyPatch, results: dict[str, list[int] | Exception]) -> Number:
    """Build a 90-digit number whose final methods give the supplied results, the cheapest last by key.

    Each costs within twice the cheapest, so that each may stand in for another that fails.

    Returns:
        Number: The number, with every final method enabled and costed.
    """
    settings = {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True, "use_nfs_yafu": True}
    costs = {method: 1.0 + 0.4 * cost for cost, method in enumerate(sorted(results, reverse=True))}

    def run_final(_self: Number, _n: int, method: str, **_kwargs: object) -> list[int]:
        if isinstance(result := results[method], Exception):
            raise result

        return result

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    return Number(C90, make_config(**settings), FinishingModel(costs, **settings), None)


def test_a_failed_final_method_falls_back_to_the_next_fastest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite a final method fails on is finished with another eligible method."""
    results: dict[str, list[int] | Exception] = {
        "siqs": ToolFailure("SIQS failed"),
        "nfs_yafu": [C90],
        "nfs_cado": C90_SPLIT,
    }
    number = final_number(monkeypatch, results)

    number.factor_final()

    assert number.factored
    assert not number.tool_failed
    assert number.methods == ["CADO-NFS"]
    assert sorted(number.prime_factors) == C90_SPLIT


def test_a_number_is_set_aside_once_every_final_method_has_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite is left unfactored only after each eligible final method has failed on it."""
    attempted: list[str] = []

    def fail(method: str) -> ToolFailure:
        return ToolFailure(f"{method} failed")

    number = final_number(monkeypatch, {x: fail(x) for x in ("siqs", "nfs_yafu", "nfs_cado")})
    run_final = Number._run_final

    def record(self: Number, n: int, method: str, *, limit: bool) -> list[int]:
        attempted.append(method)
        return run_final(self, n, method, limit=limit)

    monkeypatch.setattr("factortool.number.Number._run_final", record, raising=True)

    number.factor_final()

    assert attempted == ["siqs", "nfs_yafu", "nfs_cado"]
    assert number.tool_failed
    assert number.composite_factors == [C90]


def test_a_number_is_set_aside_when_no_final_method_splits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite every final method hands back whole is set aside, rather than silently left as it was."""
    number = final_number(monkeypatch, {x: [C90] for x in ("siqs", "nfs_yafu", "nfs_cado")})

    number.factor_final()

    assert number.tool_failed
    assert not number.factored
    assert number.composite_factors == [C90]
    assert number.started
    assert number.outcome is Outcome.FAILED


def test_composite_cofactors_left_by_a_final_method_get_their_own_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite cofactor a final method returns is warned about, and finished too if its model says so."""
    number = Number(3 * 5 * 7, make_config(), FinishingModel({"siqs": 1.0}), None)
    calls: list[int] = []

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        calls.append(n)
        return {105: [3, 35], 35: [5, 7]}[n]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        number.factor_final()
    finally:
        logger.remove(sink)

    assert calls == [105, 35]
    assert sorted(number.prime_factors) == [3, 5, 7]
    assert [message.rstrip("\n") for message in messages] == ["SIQS left the composite factor 35 <2> of 105 <3>"]


def test_every_copy_of_a_repeated_composite_is_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite a final method leaves twice is finished in both copies, not only in the first."""
    number = Number(3 * 1001 * 1001, make_config(), FinishingModel({"siqs": 1.0}), None)

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        return {3 * 1001 * 1001: [3, 1001, 1001], 1001: [11, 91], 91: [7, 13]}[n]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    number.factor_final()

    assert number.factored
    assert sorted(number.prime_factors) == [3, 7, 7, 11, 11, 13, 13]


P, Q, R = 1000003, 1000033, 1000037


@pytest.mark.parametrize(
    ("n", "primes", "expected"),
    [
        (Q * R, [P], [Q * R]),
        (P * P * Q, [P], [P, P, Q]),
        (P**2 * Q**3, [], [P**2 * Q**3]),
        (P**2, [], [P, P]),
        ((Q * R) ** 2, [], [Q * R, Q * R]),
        (P * (Q * R) ** 2, [P], [P, Q * R, Q * R]),
    ],
)
def test_resolve_composite(n: int, primes: list[int], expected: list[int]) -> None:
    """Test that a composite is divided by the known primes, and the rest, if a perfect power, split into its root."""
    assert resolve_composite(n, primes) == expected


def test_a_final_method_leaving_a_prime_power_needs_no_further_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a square of a prime a final method leaves, as YAFU's SIQS can, is split without running it again."""
    number = Number(P * P * Q, make_config(), FinishingModel({"siqs": 1.0}), None)
    calls: list[int] = []

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        calls.append(n)
        return [Q, P * P]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    number.factor_final()

    assert calls == [P * P * Q]
    assert number.factored
    assert sorted(number.prime_factors) == [P, P, Q]


def test_a_prime_found_divides_the_other_composites(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a prime found once divides the other composites it divides, so that a repeated one is found free."""
    number = Number(P * P * Q * R, make_config(), FinishingModel({"siqs": 1.0}), None)
    calls: list[int] = []

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        calls.append(n)
        return {P * P * Q * R: [P * Q, P * R], P * Q: [P, Q]}[n]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    number.factor_final()

    assert calls == [P * P * Q * R, P * Q]
    assert number.factored
    assert sorted(number.prime_factors) == [P, P, Q, R]


def test_a_number_of_only_repeated_primes_is_split_before_any_method_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a perfect power, which YAFU's SIQS reports no factor of, is split without running a final method."""
    number = Number(P**3, make_config(), FinishingModel({"siqs": 1.0}), None)
    run_final = Mock(side_effect=AssertionError("no final method should run"))
    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    number.factor_final()

    assert number.factored
    assert number.prime_factors == [P, P, P]


def test_the_root_of_a_composite_power_inherits_its_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite root split from its power keeps the power's progress, in place of the power's own."""
    number = make_number(P * (Q * R) ** 2)
    progress = CompositeProgress(n=(Q * R) ** 2, completed=frozenset({"tf", "rho"}), ecm_work=schedule_work(3))
    number.prime_factors, number.composite_factors = [P], [(Q * R) ** 2]
    number._progress = {(Q * R) ** 2: progress}
    monkeypatch.setattr("factortool.number.Number._run_final", Mock(side_effect=ToolFailure("failed")), raising=True)
    number._model = FinishingModel({"siqs": 1.0})

    number.factor_final()

    assert number.composite_factors == [Q * R, Q * R]
    assert number.progress == (progress.for_factor(Q * R),)


def final_warnings(number: Number, results: dict[int, list[int]], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Finish a number with final methods returning the given factors, capturing the warnings logged.

    Returns:
        list[str]: The warnings, without their trailing newlines.
    """

    def run_final(_self: Number, n: int, _method: str, **_kwargs: object) -> list[int]:
        return results[n]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)
    number._model = FinishingModel({"siqs": 1.0})
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        while number.active:
            number.factor_final()
    finally:
        logger.remove(sink)

    assert number.factored

    return [message.rstrip("\n") for message in messages]


def test_a_composite_left_by_a_final_method_on_a_cofactor_names_the_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the warning about a composite a final method left names the number as well as the cofactor split."""
    number = make_number(3 * 5 * 7 * 11)
    number.prime_factors, number.composite_factors = [3], [385]

    assert final_warnings(number, {385: [5, 77], 77: [7, 11]}, monkeypatch) == [
        "SIQS left the composite factor 77 <2> of 385 <3>, a factor of 1155 <4>"
    ]


def test_a_final_method_splitting_into_primes_logs_no_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that only a composite left by a final method is warned about, not an ordinary split into primes."""
    assert final_warnings(make_number(3 * 5 * 7), {105: [3, 5, 7]}, monkeypatch) == []


def test_an_exploration_does_not_rename_the_method_for_later_composites(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite split by ECM is credited to ECM, even after another was finished to explore a method."""
    number = make_number(15 * 77)
    number.composite_factors = [15, 77]

    def script(progress: CompositeProgress) -> Decision:
        if progress.n == 15:
            return Decision(final_method="siqs", explore=True)

        return Decision(stage=FIRST_ECM_STAGE) if not progress.ecm_work else Decision(final_method="siqs")

    number._model = ScriptedModel(script)

    def factor_ecm(_n: int, level: int, *_args: object, **_kwargs: object) -> EcmRun:
        return ecm_run([7, 11], level)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    def run_final(*_args: object, **_kwargs: object) -> list[int]:
        return [3, 5]

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    assert number.factor_stage(FIRST_ECM_STAGE) is None
    number.factor_final()

    assert number.methods == ["ECM", "SIQS"]
    assert sorted(number.prime_factors) == [3, 5, 7, 11]


def test_a_factor_equal_to_another_composite_keeps_the_progress_of_both(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a split producing a composite already present doesn't lose the progress recorded for it."""
    a, b = 1001, 1003
    number = make_number(a * b * b)
    number.composite_factors = [a * b, b]
    number._progress = {b: CompositeProgress(n=b, completed=frozenset({"rho"}), ecm_work=schedule_work(3))}
    factor_yafu = Mock(return_value=[a, b])
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)

    number._run_stage(a * b, PM1)

    factor_yafu.assert_called_once_with(a * b, "pm1", *number._yafu_args)
    assert sorted(number.composite_factors) == [a, b, b]
    assert number._progress_of(b) == CompositeProgress(
        n=b, completed=frozenset({"rho", "pm1"}), ecm_work=schedule_work(3), depth_weights=THEORY
    )


def test_factors_found_by_yafu_inherit_the_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that YAFU's factor() runs whatever the progress, and passes it on to any composite factors it leaves."""
    a, b = 1001, 1003
    number = make_number(a * b)
    progress = CompositeProgress(n=a * b, completed=frozenset({"tf", "rho", "pm1"}), ecm_work=schedule_work(10))
    number._progress = {a * b: progress}

    def factor_yafu_direct(n: int, *_args: object, **_kwargs: object) -> list[int]:
        # Each composite factor is handed back whole, which ends the runs.
        return [a, b] if n == a * b else [n]

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)

    number.factor_yafu_direct()

    assert [number._progress_of(n) for n in (a, b)] == [progress.for_factor(a), progress.for_factor(b)]


def test_ecm_runs_each_composite_up_to_its_own_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a small composite stops ECM where its model says rather than following the largest one."""
    small, large = 10**30 + 1, 10**50 + 1
    number = make_number(small * large)
    number.composite_factors = [small, large]
    number._progress = {n: CompositeProgress(n=n, completed=PRETESTED) for n in (small, large)}
    number._model = ecm_to(lambda digits: ECM_MIN_LEVEL + 1 if digits < 40 else ECM_MIN_LEVEL + 3)
    calls: list[tuple[int, int]] = []

    def factor_ecm(n: int, level: int, *_args: object, curves: int | None = None) -> EcmRun:
        calls.append((n, level))
        return ecm_asked([n], level, curves)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)
    needed: list[bool] = []

    first = ECM_MIN_LEVEL

    for level in range(first, first + 5):
        needed.append(number.needs(ecm_stage(level)))
        assert number.factor_stage(ecm_stage(level)) is None

    assert needed == [True, True, True, True, False]
    assert calls == [
        (small, first),
        (large, first),
        (small, first + 1),
        (large, first + 1),
        (large, first + 2),
        (large, first + 3),
    ]
    assert number.needs_final()
    assert [number._progress_of(n).ecm_level for n in (small, large)] == [first + 1, first + 3]


def test_factors_of_a_composite_inherit_its_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that composites split from another keep the work done on it, so it is not repeated on them.

    A composite factor found by ECM alongside the cofactor keeps only the work from before that run, as the run found
    its factors rather than missing them, so it runs that level again.
    """
    a, b, c = 1001, 1003, 1007
    number = make_number(a * b * c)
    splits = {a * b * c: [a, b * c], b * c: [b, c]}
    calls: list[tuple[str, int]] = []

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        calls.append((method, n))
        return [n] if method == "pm1" else splits[n]

    def factor_ecm(n: int, level: int, *_args: object, curves: int | None = None) -> EcmRun:
        calls.append((f"ecm{level}", n))
        return ecm_asked(splits.get(n, [n]), level, curves)

    def script(progress: CompositeProgress) -> Decision:
        if "rho" not in progress.completed:
            return Decision(stage=RHO)

        return Decision(stage=max(PM1, stage_position(progress))) if progress.ecm_level <= ECM_MIN_LEVEL else Decision()

    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)
    number._model = ScriptedModel(script)

    for stage in (RHO, RHO, PM1, ecm_stage(ECM_MIN_LEVEL), ecm_stage(ECM_MIN_LEVEL + 1)):
        assert number.factor_stage(stage) is None

    assert calls == [
        ("rho", a * b * c),
        ("pm1", a),
        ("pm1", b * c),
        (f"ecm{ECM_MIN_LEVEL}", a),
        (f"ecm{ECM_MIN_LEVEL}", b * c),
        (f"ecm{ECM_MIN_LEVEL}", b),
        (f"ecm{ECM_MIN_LEVEL + 1}", a),
        (f"ecm{ECM_MIN_LEVEL + 1}", c),
        (f"ecm{ECM_MIN_LEVEL + 1}", b),
    ]
    work = schedule_work(ECM_MIN_LEVEL + 1)
    assert {n: number._progress_of(n) for n in number.composite_factors} == {
        a: CompositeProgress(n=a, completed=frozenset({"rho", "pm1"}), ecm_work=work, depth_weights=THEORY),
        b: CompositeProgress(n=b, completed=frozenset({"rho", "pm1"}), ecm_work=work, depth_weights=THEORY),
        c: CompositeProgress(n=c, completed=frozenset({"rho", "pm1"}), ecm_work=work, depth_weights=THEORY),
    }


@pytest.mark.parametrize(("work", "option"), [(37.24, ["-work", "37.2"]), (0.5, []), (None, [])])
def test_yafu_is_told_the_ecm_already_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, work: float | None, option: list[str]
) -> None:
    """Test that YAFU's factor() is given the t-level already run as its work, unless below 1, a share of the digits."""
    run_tool = Mock(return_value=CompletedTool([], 0, yafu_output(C90_SPLIT), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    config = make_config(work_path=tmp_path)

    with CpuPool(4).job(4):
        _ = factor_yafu_direct(C90, config.yafu_paths, work=work)

    cmd = cast("list[str]", run_tool.call_args.args[0])

    assert cmd[2:] == ["-threads", "4", *option]


@pytest.mark.parametrize(
    ("progress", "work"),
    [
        (CompositeProgress(n=1001, reported_t_level=24.8), 24.8),
        (CompositeProgress(n=1001, reported_t_level=0.5), 0.5),
        (CompositeProgress(n=1001, ecm_work=schedule_work(25)), pytest.approx(25, abs=0.1)),
        (CompositeProgress(n=1001, ecm_work=schedule_work(25), reported_t_level=25), pytest.approx(26.3, abs=0.1)),
        (CompositeProgress(n=1001), None),
    ],
    ids=["reported", "reported-below-1", "retained", "both", "none"],
)
def test_yafu_mode_passes_on_the_t_level_of_the_ecm_recorded(
    monkeypatch: pytest.MonkeyPatch, progress: CompositeProgress, work: object
) -> None:
    """Test that YAFU's factor() is given the t-level the ECM run on a composite and reported for it amount to."""
    number = Number(15015, make_config(), make_model(), None, (3, 5, 1001), (progress,))
    factor_yafu_direct = Mock(return_value=[7, 11, 13])
    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)

    number.factor_yafu_direct()

    factor_yafu_direct.assert_called_once_with(1001, *number._yafu_args, work=work, rescue=False)
    assert number.factored


def yafu_mode_warnings(
    number: Number, results: dict[int, list[int] | ToolFailure], monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Factor a number in yafu mode with YAFU's factor() giving the given results, capturing the warnings logged.

    Returns:
        list[str]: The warnings, without their trailing newlines.
    """

    def factor_yafu_direct(n: int, *_args: object, **_kwargs: object) -> list[int]:
        result = results[n]

        if isinstance(result, ToolFailure):
            raise result

        return result

    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        number.factor_yafu_direct()
    finally:
        logger.remove(sink)

    return [message.rstrip("\n") for message in messages]


def test_yafu_mode_finishes_a_composite_yafu_leaves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite factor YAFU's factor() leaves is warned about, and factored in the same job."""
    number = make_number(3 * 5 * 7 * 11)

    warnings = yafu_mode_warnings(number, {1155: [3, 385], 385: [5, 77], 77: [7, 11]}, monkeypatch)

    assert number.factored
    assert sorted(number.prime_factors) == [3, 5, 7, 11]
    assert warnings == [
        "YAFU left the composite factor 385 <3> of 1155 <4>",
        "YAFU left the composite factor 77 <2> of 385 <3>, a factor of 1155 <4>",
    ]


def test_yafu_mode_finishes_every_copy_of_a_composite_yafu_leaves_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite YAFU's factor() leaves twice is warned about once, and both copies are factored."""
    number = make_number(3 * 1001 * 1001)

    warnings = yafu_mode_warnings(number, {3 * 1001 * 1001: [3, 1001, 1001], 1001: [7, 11, 13]}, monkeypatch)

    assert number.factored
    assert sorted(number.prime_factors) == [3, 7, 7, 11, 11, 13, 13]
    assert warnings == ["YAFU left the composite factor 1001 <4> 2 times of 3006003 <7>"]


def test_yafu_mode_sets_aside_a_number_yafu_fails_on_a_leftover(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that YAFU failing on a composite it left sets the number aside, keeping the factors found."""
    number = make_number(3 * 5 * 7)

    warnings = yafu_mode_warnings(number, {105: [3, 35], 35: ToolFailure("YAFU failed")}, monkeypatch)

    assert number.tool_failed
    assert number.prime_factors == [3]
    assert number.composite_factors == [35]
    assert warnings == ["YAFU left the composite factor 35 <2> of 105 <3>", "YAFU failed. Leaving 105 <3> unfactored"]


def test_yafu_mode_divides_a_leftover_by_a_prime_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite YAFU leaves that a prime it found divides is split without running YAFU again."""
    number = make_number(P * P * Q)

    warnings = yafu_mode_warnings(number, {P * P * Q: [P, P * Q]}, monkeypatch)

    assert number.factored
    assert sorted(number.prime_factors) == [P, P, Q]
    assert warnings == [f"YAFU left the composite factor {format_number(P * Q)} of {format_number(P * P * Q)}"]


def test_yafu_mode_splits_a_perfect_power_before_running_yafu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number that is a perfect power is split in yafu mode before YAFU runs at all."""
    number = make_number(P**2 * Q**2)

    warnings = yafu_mode_warnings(number, {P * Q: [P, Q]}, monkeypatch)

    assert number.factored
    assert sorted(number.prime_factors) == [P, P, Q, Q]
    assert warnings == []


def test_yafu_mode_ignores_but_keeps_the_saved_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that YAFU's factor() runs on composites whatever standard mode did, keeping the progress if it fails."""
    progress = (CompositeProgress(n=1001, completed=frozenset({"tf", "rho", "pm1"}), ecm_work=schedule_work(10)),)
    number = Number(15015, make_config(), make_model(), None, (3, 5, 1001), progress)
    factor_yafu_direct = Mock(side_effect=ToolFailure("YAFU failed"))
    monkeypatch.setattr("factortool.number.factor_yafu_direct", factor_yafu_direct, raising=True)

    number.factor_yafu_direct()

    factor_yafu_direct.assert_called_once_with(1001, *number._yafu_args, work=None, rescue=False)
    assert number.progress == progress


def test_progress_without_a_new_factor_is_checkpointed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a method finding nothing still records that it ran, while a stage not chosen records nothing."""
    checkpoint = Mock()
    model = ScriptedModel(lambda p: Decision(stage=RHO) if "rho" not in p.completed else Decision(final_method="siqs"))
    number = Number(1001, make_config(), model, Mock(checkpoint=checkpoint))
    monkeypatch.setattr("factortool.number.factor_yafu", Mock(return_value=[1001]), raising=True)

    assert number.factor_stage(RHO) is None
    assert number.factor_stage(RHO) is None

    checkpoint.assert_called_once_with(number)
    assert number.progress == (CompositeProgress(n=1001, completed=frozenset({"rho"})),)


# The curves and B1 of the first level of ECM.
FIRST_CURVES, FIRST_B1 = ECM_CURVES[ECM_MIN_LEVEL]


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (
            f"ecm: 32/{FIRST_CURVES} curves on C90 @ B1={FIRST_B1}, B2={FIRST_B1 * 100}\n",
            EcmWork(b1=FIRST_B1, curves=32, b2=FIRST_B1 * 100, stage1_engine="avx-ecm", stage2_engine="avx-ecm"),
        ),
        (
            f"ecm: 3/{FIRST_CURVES} curves on C90 @ B1={FIRST_B1}, B2={FIRST_B1 * 100}\n",
            EcmWork(b1=FIRST_B1, curves=3, b2=FIRST_B1 * 100, stage1_engine="avx-ecm", stage2_engine="avx-ecm"),
        ),
        (
            f"ecm: {FIRST_CURVES}/{FIRST_CURVES} curves on C90, B1={FIRST_B1}, B2=gmp-ecm default\n",
            EcmWork(
                b1=FIRST_B1,
                curves=FIRST_CURVES,
                b2=gmp_ecm_default_b2(FIRST_B1),
                stage1_engine="gmp-ecm",
                stage2_engine="gmp-ecm",
            ),
        ),
        ("", EcmWork(b1=FIRST_B1, curves=FIRST_CURVES)),
    ],
    ids=["avx-ecm", "stopped-early", "gmp-ecm-default-b2", "unreported"],
)
def test_ecm_records_the_work_as_it_ran(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: str, expected: EcmWork
) -> None:
    """Test that ECM records the curves, B2 and engines YAFU reports, or the curves asked for if it reports none.

    GMP-ECM's default B2, which YAFU doesn't report, is the one GMP-ECM chooses for the B1.
    """
    output = report + yafu_output([C90])
    monkeypatch.setattr("factortool.tools.run_tool", Mock(return_value=CompletedTool([], 0, output, "")), raising=True)
    config = make_config(work_path=tmp_path)

    run = factor_ecm(C90, ECM_MIN_LEVEL, config.yafu_paths, curves=FIRST_CURVES)

    assert run == EcmRun([C90], expected)


def test_a_composite_left_partway_through_a_level_catches_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a composite whose work stops short of a level runs the curves left of it, then the one asked for."""
    number = make_number(10**40 + 1)
    level = ECM_MIN_LEVEL + 2
    partial = (*schedule_work(level - 1), EcmWork(b1=ECM_CURVES[level][1], curves=ladder_curves(level) - 1))
    number._progress = {number.n: CompositeProgress(n=number.n, completed=PRETESTED, ecm_work=partial)}
    number._model = ecm_to(level + 2)
    runs: list[tuple[int, int | None]] = []

    def factor_ecm(n: int, level: int, *_args: object, curves: int | None = None) -> EcmRun:
        runs.append((level, curves))
        return ecm_asked([n], level, curves)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    assert number.factor_stage(ecm_stage(level + 1)) is None

    assert runs == [(level, 1), (level + 1, ladder_curves(level + 1))]
    assert number._progress_of(number.n).ecm_level == level + 1


def test_a_cofactor_of_a_factor_found_partway_through_a_level_completes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a cofactor left by ECM stopping at a factor completes the level in the same pass."""
    p, cofactor = 1009, 10**40 + 1
    number = make_number(p * cofactor)
    level = ECM_MIN_LEVEL + 2
    number._progress = {number.n: CompositeProgress(n=number.n, completed=PRETESTED, ecm_work=schedule_work(level - 1))}
    number._model = ecm_to(level + 2)
    calls: list[tuple[int, int, int | None]] = []

    def factor_ecm(n: int, level: int, *_args: object, curves: int | None = None) -> EcmRun:
        calls.append((n, level, curves))

        if n == number.n:
            return EcmRun([p, cofactor], EcmWork(b1=ECM_CURVES[level][1], curves=ladder_curves(level) - 1))

        return ecm_asked([n], level, curves)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    def is_prime(n: int) -> bool:
        return n == p

    monkeypatch.setattr("factortool.number.is_prime", is_prime, raising=True)

    assert number.factor_stage(ecm_stage(level)) is None

    # The cofactor inherits the curves run before the factor was found, and runs only those left.
    assert calls == [(number.n, level, ladder_curves(level)), (cofactor, level, 1)]
    assert number._progress_of(cofactor).ecm_level == level


def test_a_level_that_ran_short_without_a_factor_is_not_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level ECM ran too few curves of without a factor isn't run again: the composite is finished."""
    number = make_number(10**40 + 1)
    level = ECM_MIN_LEVEL + 2
    number._progress = {number.n: CompositeProgress(n=number.n, completed=PRETESTED, ecm_work=schedule_work(level - 1))}
    number._model = ecm_to(level + 2)
    short = EcmWork(b1=ECM_CURVES[level][1], curves=ladder_curves(level) - 1)
    factor_ecm = Mock(return_value=EcmRun([number.n], short))
    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    assert number.factor_stage(ecm_stage(level)) is None
    assert number.factor_stage(ecm_stage(level + 1)) is None

    factor_ecm.assert_called_once()
    assert number._progress_of(number.n).ecm_work == (*schedule_work(level - 1), short)
    assert number.needs_final()


def test_a_level_that_ran_every_curve_but_fell_short_on_b2_runs_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a level whose curves all ran with a smaller B2 than planned, short of its t-level, runs the rest.

    It isn't cut short, so the composite isn't finished, and goes on to the levels after it.
    """
    number = make_number(10**40 + 1)
    level = ECM_MIN_LEVEL + 2
    number._progress = {number.n: CompositeProgress(n=number.n, completed=PRETESTED, ecm_work=schedule_work(level - 1))}
    number._model = ecm_to(level + 1)
    calls: list[tuple[int, int]] = []

    def factor_ecm(n: int, level: int, *_args: object, curves: int, **_kwargs: object) -> EcmRun:
        calls.append((level, curves))
        b1 = ECM_CURVES[level][1]
        return EcmRun([n], EcmWork(b1=b1, curves=curves, b2=gmp_ecm_default_b2(b1) // 2))

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)

    assert number.factor_stage(ecm_stage(level + 1)) is None

    assert [x for x, _ in calls] == [level, level, level + 1, level + 1]
    assert calls[1][1] < calls[0][1]
    assert calls[3][1] < calls[2][1]
    assert number._progress_of(number.n).ecm_level >= level + 1
    assert number.needs_final()


# A 90-digit composite's progress once it has had every pretest, and the ECM the built-in policy gives it.
FINISHED = CompositeProgress(n=C90, completed=PRETESTED, ecm_work=schedule_work(default_ecm_level(90)))


def finished_number(config: Config, model: FactoringModel) -> Number:
    """Build a 90-digit number whose composite has had every step but its final method.

    Returns:
        Number: The number.
    """
    number = Number(C90, config, model, None)
    number._progress = {C90: FINISHED}

    return number


def exploring(config: Config, model: FactoringModel) -> FactoringModel:
    """Have a model explore what a batch of 90-digit composites lacks, as production does.

    Returns:
        FactoringModel: The model.
    """
    _ = explorer_for(model, config, [90] * 10)

    return model


def test_an_exploration_waits_for_the_final_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a final method to be explored doesn't replace ECM, but the final method once ECM is done.

    CADO-NFS has no runs, and its first run is short within the job limit of an hour, so it is explored.
    """
    config = make_config(work_path=tmp_path, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    model = exploring(config, FactoringModel(config, job_limit=3600.0))
    number = Number(C90, config, model, None)
    number._progress = {C90: CompositeProgress(n=C90, completed=PRETESTED)}
    factor_yafu = Mock(return_value=C90_SPLIT)
    run_yafu = Mock(return_value=ToolResult([C90], 1.0, ""))
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.run_yafu", run_yafu, raising=True)

    assert number.factor_stage(FIRST_ECM_STAGE) is None

    factor_yafu.assert_not_called()
    run_yafu.assert_called_once()
    assert model.decide(FINISHED, only="final") == Decision(final_method="nfs_cado", explore=True)


@pytest.mark.parametrize("error", [ToolFailure("CADO-NFS failed"), Interrupted(), None])
def test_an_explored_method_falls_back_if_it_fails_and_isnt_repeated(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    """Test that a final method explored falls back to the others if it fails, and its probe isn't made again."""
    config = make_config(cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    model = exploring(config, FactoringModel(config, flat_costs({"siqs": 10.0})))
    number = finished_number(config, model)
    factor_nfs_cado = Mock(side_effect=error, return_value=C90_SPLIT)
    factor_yafu = Mock(return_value=C90_SPLIT)
    monkeypatch.setattr("factortool.number.factor_nfs_cado", factor_nfs_cado, raising=True)
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    if isinstance(error, Interrupted):
        with pytest.raises(Interrupted):
            number.factor_final()
    else:
        number.factor_final()
        assert number.factored

    factor_nfs_cado.assert_called_once()
    assert factor_yafu.called == isinstance(error, ToolFailure)
    assert not model.decide(FINISHED, claim=True, only="final").explore


def test_a_method_its_job_was_sized_for_uses_every_cpu_its_job_holds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a final method with no cost, which its job was sized for, runs on the spare CPUs the job was given."""
    config = make_config(work_path=tmp_path, max_threads=4)
    number = finished_number(config, FactoringModel(config, job_limit=600.0))
    run_tool = Mock(return_value=CompletedTool([], 0, yafu_output(C90_SPLIT), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    assert number.final_cpus(None) == 1

    with CpuPool(4).job(3):
        number.factor_final()

    assert number.factored
    assert run_tool.call_args.args[2] == 3


def test_a_job_that_may_explore_is_sized_for_the_method_explored(tmp_path: Path) -> None:
    """Test that a composite whose final method may be explored sizes its job by the method explored, which it runs.

    CADO-NFS, never run, is explored here, and its job is sized by its rough cost, about SIQS's, which needs five CPUs
    within the 300s job limit, where without exploring it, at 90 digits, it would be given one.
    """
    config = make_config(work_path=tmp_path, max_threads=8, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    model = FactoringModel(config, flat_costs({"siqs": 1000.0}), job_limit=300.0)
    number = finished_number(config, model)

    assert model.job_threads([("nfs_cado", 90)]) == 1

    _ = exploring(config, model)

    assert model.decide(FINISHED, only="final") == Decision(final_method="nfs_cado", explore=True)
    assert number.final_cpus(None) == model.job_threads([("nfs_cado", 90)]) > 1
    assert number._sized == {C90: "nfs_cado"}


def test_a_composite_left_to_run_another_method_than_its_exploration_runs_on_the_threads_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a job sized for an exploration another number claimed first runs the method chosen on its threads.

    Its job may hold more CPUs than that method needs, as spare ones, and it runs on no more than the job limit has it
    need: five for SIQS at 1000s a run within 300s.
    """
    config = make_config(work_path=tmp_path, max_threads=8, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    model = exploring(config, FactoringModel(config, flat_costs({"siqs": 1000.0}), job_limit=300.0))
    number = finished_number(config, model)
    run_tool = Mock(return_value=CompletedTool([], 0, yafu_output(C90_SPLIT), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    assert number.final_cpus(None) == model.job_threads([("nfs_cado", 90)])
    assert model.decide(FINISHED, claim=True, only="final").explore

    with CpuPool(8).job(8):
        number.factor_final()

    assert number.factored
    assert run_tool.call_args.args[2] == 5


@pytest.mark.parametrize(("deadline", "threads"), [(None, 3), (50.0, 5)])
def test_a_fallback_runs_on_the_threads_it_needs_within_its_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, deadline: float | None, threads: int
) -> None:
    """Test that a method falling back from one that failed runs on the threads it needs itself, up to its job's.

    The job is sized for SIQS, five CPUs at 1000s a run within the 300s job limit. CADO-NFS, at 600s, needs three, and
    to end before a deadline 50s away, more than the job holds, so it runs on all five.
    """
    model = ScriptedModel(
        lambda _: Decision(final_method="siqs"),
        flat_costs({"siqs": 1000.0, "nfs_cado": 600.0}),
        max_threads=8,
        cado_nfs_path="cado-nfs.py",
        use_nfs_cado=True,
    )
    model._sizing = JobSizing(8, 300.0)
    number = Number(C90, make_config(work_path=tmp_path, max_threads=8), model, None)
    held: dict[str, int] = {}

    def factor_yafu(_n: int, method: str, *_args: object) -> list[int]:
        held[method] = job_cpus()
        raise ToolFailure(method)

    def factor_nfs_cado(_n: int, *_args: object) -> list[int]:
        held["nfs_cado"] = job_cpus()
        return C90_SPLIT

    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)
    monkeypatch.setattr("factortool.number.factor_nfs_cado", factor_nfs_cado, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    assert number.final_cpus(None) == 5

    with CpuPool(8).job(5), tool_deadline(None if deadline is None else time.monotonic() + deadline):
        number.factor_final()

    assert number.factored
    assert held == {"siqs": 5, "nfs_cado": threads}


def test_a_final_job_needs_the_cpus_of_its_longest_composite(tmp_path: Path) -> None:
    """Test that a number's final job needs the CPUs its longest composite's final method needs.

    In yafu mode, YAFU's factor() is costed instead, which has no runs here, so at 90 digits it needs one. The number
    can't be finished only if even the shortest likely run of its longest composite, on every CPU, is too long.
    """
    model = FinishingModel({"siqs": 1000.0}, work_path=tmp_path, max_threads=8)
    model._sizing = JobSizing(8, 300.0)
    number = Number(C90 * 10**20 + 1, make_config(work_path=tmp_path, max_threads=8), model, None)
    number.composite_factors = [C90, 10**59 + 1]
    estimate = model.step_estimate(Step("siqs"), 90)
    assert estimate is not None
    assert estimate.run_range is not None
    shortest = estimate.run_range[0] / 8

    assert number.final_cpus(None) == 5
    assert number.cannot_finish(shortest * 0.99)
    assert not number.cannot_finish(shortest * 1.01)

    number._config = number._config.model_copy(update={"factoring_mode": "yafu"})

    assert number.final_cpus(None) == 1
    assert not number.cannot_finish(1.0)


def test_a_final_method_with_a_cost_uses_every_cpu_its_job_holds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a final method with a cost, its job sized for it, is given all of its job's CPUs."""
    number = Number(C90, make_config(work_path=tmp_path), FinishingModel({"siqs": 10.0}, work_path=tmp_path), None)
    run_tool = Mock(return_value=CompletedTool([], 0, yafu_output(C90_SPLIT), ""))
    monkeypatch.setattr("factortool.tools.run_tool", run_tool, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", is_prime_unless_c90, raising=True)

    with CpuPool(4).job(3):
        number.factor_final()

    assert run_tool.call_args.args[2] == 3


def test_the_factors_ecm_reports_finding_tell_them_from_the_cofactor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the composite ECM's curves found keeps the work from before, and the cofactor gets the run's.

    The composite found is larger than the cofactor here, so the largest factor isn't taken as the cofactor.
    """
    found, cofactor = 1009 * 1013 * 1019, 1001
    number = make_number(found * cofactor)
    level = ECM_MIN_LEVEL + 2
    number._model = ecm_to(level + 2)
    number._progress = {number.n: CompositeProgress(n=number.n, completed=PRETESTED, ecm_work=schedule_work(level - 1))}

    def factor_ecm(n: int, level: int, *_args: object, curves: int | None = None) -> EcmRun:
        if n == number.n:
            return EcmRun([cofactor, found], EcmWork(b1=ECM_CURVES[level][1], curves=ladder_curves(level)), (found,))

        return ecm_asked([n], level, curves)

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    monkeypatch.setattr("factortool.number.is_prime", never_prime, raising=True)

    number._run_stage(number.n, ecm_stage(level))

    assert number._progress_of(found).ecm_level == level - 1
    assert number._progress_of(cofactor).ecm_level == level


def test_a_failed_method_doesnt_fall_back_to_one_far_dearer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a number whose final method fails is set aside rather than run with one costing far more."""
    c140 = 10**139 + 1
    settings = {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": True}
    number = Number(c140, make_config(**settings), FinishingModel({"nfs_cado": 10.0, "siqs": 1000.0}, **settings), None)
    attempted: list[str] = []

    def run_final(_self: Number, _n: int, method: str, **_kwargs: object) -> list[int]:
        attempted.append(method)
        msg = f"{method} failed"
        raise ToolFailure(msg)

    monkeypatch.setattr("factortool.number.Number._run_final", run_final, raising=True)

    number.factor_final()

    assert attempted == ["nfs_cado"]
    assert number.tool_failed


def test_with_no_costs_a_failed_method_falls_back_only_to_the_built_in_choice() -> None:
    """Test that without costs, a failed method falls back only to the built-in policy's choice, if not itself."""
    model = FactoringModel(make_config(cado_nfs_path="cado-nfs.py", use_nfs_cado=True, use_nfs_yafu=True))

    assert model.fallbacks(140, "nfs_cado") == []
    assert model.fallbacks(140, "nfs_yafu") == ["nfs_cado"]
    assert model.fallbacks(60, "siqs") == []


def test_a_final_job_is_estimated_as_its_runs_on_the_cpus_it_needs(tmp_path: Path) -> None:
    """Test that a number's final job is estimated as the model takes its runs on the threads it is given."""
    config = make_config(work_path=tmp_path, max_threads=8)
    model = FactoringModel(config, flat_costs({"siqs": 1000.0}), job_limit=300.0)
    number = finished_number(config, model)
    threads = model.job_threads([("siqs", 90)], 100.0)

    assert threads > model.job_threads([("siqs", 90)])
    assert number.final_duration(100.0) == model.job_duration([("siqs", 90)], threads)
    assert number._sized == {}

    number._config = number._config.model_copy(update={"factoring_mode": "yafu"})

    assert number.final_duration(None) is None


def test_a_step_is_estimated_to_last_the_stages_its_composites_choose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a step's job is estimated as the runs of the stages up to it its composites choose next.

    A composite choosing a later stage adds nothing, and one choosing a stage with no estimate leaves it unknown.
    """
    config = make_config(work_path=tmp_path)
    model = FactoringModel(config, flat_costs({"rho": 2.0, "pm1": 3.0}))
    # Each a multiple of 11, of 60 and 70 digits.
    first, second = 10**59 + 1, 10**69 + 1
    number = Number(first * second, config, model, None, [first, second])
    assert number.composite_factors == [first, second]
    stages = {first: 1, second: 2}

    def decision(n: int, **_kwargs: object) -> Decision:
        return Decision(stage=stages[n])

    monkeypatch.setattr(number, "_decision", decision, raising=True)
    rho, pm1 = model.stage_duration(STAGES[1], 60), model.stage_duration(STAGES[2], 70)
    assert rho is not None
    assert pm1 is not None

    assert number.stage_duration(1) == pytest.approx(rho)
    assert number.stage_duration(2) == pytest.approx((rho.likely + pm1.likely, rho.longest + pm1.longest))

    stages[second] = FIRST_ECM_STAGE
    assert number.stage_duration(FIRST_ECM_STAGE) is None
