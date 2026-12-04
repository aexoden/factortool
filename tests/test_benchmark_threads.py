# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the thread benchmark."""

from __future__ import annotations

import json
import os
import sys
import threading

from itertools import starmap
from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from factortool.config import YafuPaths

import pytest

from loguru import logger
from pydantic import ValidationError

from factortool.benchmark import threads
from factortool.benchmark.threads import (
    Arguments,
    Layout,
    Measurement,
    Measurements,
    RoundKey,
    composite,
    layout_order,
    layouts,
    load_measurements,
    main,
    parse_arguments,
    plan_rounds,
    report,
    round_composites,
    run_benchmark,
)
from factortool.exit_status import ExitStatus
from factortool.interrupt import Interrupted, InterruptState
from factortool.lock import lock_directories
from factortool.tools import ToolFailure, ToolResult, YafuError
from factortool.util import WORK_DIR_MARKER

from .helpers import make_config


def arguments(*args: str) -> Arguments:
    """Parse the benchmark's arguments, with 60 digits unless others are given.

    Returns:
        Arguments: The parsed arguments.
    """
    return parse_arguments([*(() if "--digits" in args else ("--digits", "60")), *args])


class FakeYafu:
    """Stands in for run_yafu, recording each call and reporting each composite as factored in a second."""

    def __init__(
        self,
        failures: Mapping[int, Exception] | None = None,
        before: Callable[[int], object] | None = None,
        ecm_curves: Callable[[int, int], int] | None = None,
    ) -> None:
        """Initialize the stand-in, failing on the composites given, and calling before with each call's threads.

        ECM reports running the curves asked for, or as many as ecm_curves gives for those and the threads.
        """
        self.calls: list[tuple[int, int, tuple[str, ...]]] = []
        self.failures: dict[int, Exception] = dict(failures or {})
        self.before: Callable[[int], object] | None = before
        self.ecm_curves: Callable[[int, int], int] | None = ecm_curves
        self.lock: threading.Lock = threading.Lock()
        self.work_paths: set[Path] = set()

    def __call__(
        self,
        _method: str,
        n: int,
        expression: str,
        threads: int,
        yafu: YafuPaths,
        *options: str,
        must_split: bool = False,
        check_tool: Callable[[str], str | None] | None = None,
        check_output: Callable[[str], str | None] | None = None,
    ) -> ToolResult:
        """Record the call, then fail or report the composite as factored, or for ECM as having run its curves.

        Returns:
            ToolResult: The composite as its only factor, and the time taken.

        Raises:
            Exception: The failure given for the composite.
            ToolFailure: If check_output finds a problem with the output.
        """
        if expression.startswith("ecm("):
            assert not must_split
            assert check_output is not None
            curves = int(expression.removeprefix(f"ecm({n}, ").removesuffix(")"))
            ran = self.ecm_curves(curves, threads) if self.ecm_curves is not None else curves

            if (problem := check_output(f"ecm: {ran}/{curves} curves on C{len(str(n))}\n")) is not None:
                raise ToolFailure(problem)
        else:
            assert must_split
            assert check_output is None
            assert expression.endswith(f"({n})")

            if expression.startswith("nfs("):
                assert check_tool is not None

                if (problem := check_tool(f"nfs: commencing nfs on c{len(str(n))}: {n}\n")) is not None:
                    raise ToolFailure(problem)
            else:
                assert check_tool is None

        if self.before is not None:
            _ = self.before(threads)

        with self.lock:
            self.calls.append((n, threads, (expression.partition("(")[0], *options)))
            self.work_paths.add(yafu.work)

        if n in self.failures:
            raise self.failures[n]

        return ToolResult([n], 1.0, "")

    def composites(self, threads: int) -> list[int]:
        """List the composites factored with a number of threads, in the order the calls were made.

        Returns:
            list[int]: The composites.
        """
        return [n for n, t, _ in self.calls if t == threads]


def benchmark(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    args: Arguments,
    *,
    yafu: FakeYafu | None = None,
    cpus: int = 4,
    cpu_set: str = "0-3",
    interrupts: InterruptState | None = None,
    measurements: Measurements | None = None,
) -> tuple[ExitStatus, Measurements, FakeYafu]:
    """Run the benchmark against a fake YAFU, with the given CPUs available.

    Returns:
        tuple[ExitStatus, Measurements, FakeYafu]: How it ended, the measurements and the fake YAFU.
    """
    yafu = yafu or FakeYafu()
    measurements = measurements or Measurements()
    monkeypatch.setattr(threads, "run_yafu", yafu, raising=True)
    monkeypatch.setattr(threads, "available_cpus", lambda: cpus, raising=True)
    monkeypatch.setattr(threads, "available_cpu_set", lambda: cpu_set, raising=True)

    config = make_config(state_path=tmp_path / "state", work_path=tmp_path / "work")
    status = run_benchmark(args, config, measurements, tmp_path / "results.json", interrupts or InterruptState())

    return status, measurements, yafu


def measurement(
    threads: int,
    jobs: int,
    seconds: float,
    *,
    composites: int = 4,
    composite_seconds: list[float] | None = None,
    method: str = "siqs",
    digits: int = 60,
    index: int = 0,
    cpu_set: str = "0-3",
    level: int | None = None,
    curves: int | None = None,
) -> Measurement:
    """Build a measurement of a round of a layout, its jobs busy for the whole round unless told otherwise.

    Returns:
        Measurement: The measurement.
    """
    return Measurement.model_validate(
        {
            "method": method,
            "digits": digits,
            "threads": threads,
            "jobs": jobs,
            "composites": composites,
            "seed": 0,
            "round": index,
            "seconds": seconds,
            "composite_seconds": composite_seconds or [seconds * jobs / composites] * composites,
            "cpu_set": cpu_set,
            "finished": "2026-11-29T00:00:00Z",
            **({} if level is None else {"level": level}),
            **({} if curves is None else {"curves": curves}),
        }
    )


def test_the_defaults_time_siqs_on_the_available_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that by default SIQS is timed on every available CPU, with twice as many composites a round."""
    monkeypatch.setattr(threads, "available_cpus", lambda: 12, raising=True)

    args = arguments()

    assert (args.methods, args.cpus, args.composites, args.rounds, args.seed) == (("siqs",), (12,), None, 3, 0)
    assert args.results_path is None
    assert plan_rounds(args, "0-11")[0] == RoundKey("siqs", 60, 12, 24, 0, 0, "0-11")


def test_lists_are_given_with_commas() -> None:
    """Test that each list option takes values separated by commas."""
    args = arguments("--methods", "nfs_cado,siqs", "--digits", "90,60", "--cpus", "8,4")

    assert (args.methods, args.digits, args.cpus) == (("nfs_cado", "siqs"), (90, 60), (8, 4))


@pytest.mark.parametrize(
    "args",
    [
        ["--methods", "pm1"],
        ["--ecm-levels", "1"],
        ["--ecm-levels", "71"],
        ["--curves", "0"],
        ["--cpus", "0"],
        ["--cpus", "1,,2"],
        ["--composites", "0"],
        ["--rounds", "0"],
        ["--digits", "3"],
        ["--max-threads", "4"],
        ["--threads", "4"],
    ],
)
def test_invalid_arguments_exit_with_the_invalid_input_status(args: list[str]) -> None:
    """Test that values out of range, malformed lists and options of other utilities are refused."""
    with pytest.raises(SystemExit) as e:
        _ = arguments(*args)

    assert e.value.code == ExitStatus.INVALID_INPUT


@pytest.mark.parametrize(
    ("cpus", "expected"),
    [
        (1, [(1, 1)]),
        (4, [(1, 4), (2, 2), (4, 1)]),
        (12, [(1, 12), (2, 6), (3, 4), (4, 3), (6, 2), (12, 1)]),
    ],
)
def test_the_layouts_of_a_number_of_cpus_use_them_all(cpus: int, expected: list[tuple[int, int]]) -> None:
    """Test that the layouts are every division of the CPUs into jobs of equal threads, from the most jobs down."""
    assert layouts(cpus) == list(starmap(Layout, expected))


def test_the_rounds_are_planned_by_size_method_and_cpus() -> None:
    """Test that the rounds come in order of size, then method as given, then CPUs, then round."""
    args = arguments("--methods", "siqs,nfs_cado", "--digits", "90,60", "--cpus", "4,2", "--rounds", "2")

    assert [(k.digits, k.method, k.cpus, k.composites, k.round) for k in plan_rounds(args, "0-7")] == [
        (d, m, c, 2 * c, r) for d in (60, 90) for m in ("siqs", "nfs_cado") for c in (2, 4) for r in (0, 1)
    ]
    assert {k.composites for k in plan_rounds(arguments("--cpus", "4,2", "--composites", "8"), "0-7")} == {8}


def test_ecm_is_planned_at_each_level_with_eight_curves_a_cpu_by_default() -> None:
    """Test that ECM's rounds come in order of level, after the size and method, each running a batch on every CPU."""
    args = arguments("--methods", "siqs,ecm", "--ecm-levels", "30,25", "--digits", "90", "--cpus", "4,2")

    assert [(k.method, k.level, k.cpus, k.curves) for k in plan_rounds(args, "0-3") if k.round == 0] == [
        ("siqs", None, 2, None),
        ("siqs", None, 4, None),
        ("ecm", 25, 2, 16),
        ("ecm", 25, 4, 32),
        ("ecm", 30, 2, 16),
        ("ecm", 30, 4, 32),
    ]

    given = arguments("--methods", "ecm", "--ecm-levels", "25", "--digits", "90", "--cpus", "4,2", "--curves", "8")

    assert {k.curves for k in plan_rounds(given, "0-3")} == {8}
    assert str(plan_rounds(given, "0-3")[0]) == "ECM t25 at 90 digits on 2 CPUs, round 1"


def test_the_composites_are_the_same_for_a_seed_whatever_the_order() -> None:
    """Test that a composite depends only on its seed, size and index, so a resumed run gets the same ones."""
    later = composite(0, 60, 3)

    assert [composite(0, 60, i) for i in range(4)][3] == later
    assert len({composite(0, 60, i) for i in range(4)}) == 4
    assert composite(1, 60, 3) != later
    assert len(str(later)) == 60


def test_each_round_has_composites_of_its_own() -> None:
    """Test that the rounds of a number of CPUs take consecutive composites, so no two rounds share one."""
    key = RoundKey("siqs", 60, 2, 3, 0, 1, "0-3")

    assert round_composites(key) == [composite(0, 60, i) for i in (3, 4, 5)]


def test_every_layout_of_a_round_factors_the_same_composites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that each layout factors each round's composites, starting with a different layout each round."""
    args = arguments("--cpus", "4", "--rounds", "2")

    status, measurements, yafu = benchmark(monkeypatch, tmp_path, args)

    assert status == ExitStatus.SUCCESS
    assert [(m.threads, m.jobs, m.round) for m in measurements.measurements] == [
        (1, 4, 0),
        (2, 2, 0),
        (4, 1, 0),
        (4, 1, 1),
        (2, 2, 1),
        (1, 4, 1),
    ]

    for t in (1, 2, 4):
        assert sorted(yafu.composites(t)) == sorted(composite(0, 60, i) for i in range(16))

    # A single job takes the composites in order.
    assert yafu.composites(4) == [composite(0, 60, i) for i in range(16)]
    assert all(m.composite_seconds == (1.0,) * 8 for m in measurements.measurements)


def test_the_layouts_are_ordered_so_each_is_as_often_early_as_late() -> None:
    """Test that rounds alternate the order of the layouts, rotating it every two rounds."""
    a, b, c = layouts(4)

    assert [layout_order(RoundKey("siqs", 60, 4, 8, 0, r, "0-3")) for r in range(4)] == [
        [a, b, c],
        [c, b, a],
        [b, c, a],
        [a, c, b],
    ]


def test_the_jobs_of_a_layout_run_at_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a layout of several jobs runs them concurrently, while a single job runs its composites in turn."""
    barrier = threading.Barrier(3, timeout=5)
    active = {1: 0, 3: 0}
    most = {1: 0, 3: 0}
    lock = threading.Lock()

    def before(threads: int) -> None:
        with lock:
            active[threads] += 1
            most[threads] = max(most[threads], active[threads])

        # No job of one thread can get past the barrier until all three have started.
        if threads == 1:
            _ = barrier.wait()

        with lock:
            active[threads] -= 1

    args = arguments("--cpus", "3", "--composites", "3", "--rounds", "1")

    status, measurements, _ = benchmark(monkeypatch, tmp_path, args, yafu=FakeYafu(before=before))

    assert status == ExitStatus.SUCCESS
    assert len(measurements.measurements) == 2
    assert most == {1: 3, 3: 1}


def test_each_round_is_timed_with_the_options_factortool_uses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that each round runs YAFU as factor_yafu would, in the benchmark's own working directory, and is saved."""
    args = arguments("--methods", "siqs,nfs_yafu", "--digits", "90", "--cpus", "1", "--rounds", "2")

    status, measurements, yafu = benchmark(monkeypatch, tmp_path, args)

    assert status == ExitStatus.SUCCESS
    assert [(m.method, m.round) for m in measurements.measurements] == [
        (method, index) for method in ("siqs", "nfs_yafu") for index in (0, 1)
    ]
    assert yafu.calls[0] == (composite(0, 90, 0), 1, ("siqs", "-inmem", "200", "-threads", "1"))
    assert yafu.calls[-1] == (composite(0, 90, 3), 1, ("nfs", "-inmem", "200", "-threads", "1", "-xover", "1"))
    assert yafu.work_paths == {tmp_path / "work" / "benchmark"}
    assert load_measurements(tmp_path / "results.json") == measurements


def test_ecm_runs_the_curves_of_the_round_with_the_b1_of_its_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that ECM runs as factor_ecm would, with the round's curves and its level's B1, and is saved with both."""
    args = arguments("--methods", "ecm", "--ecm-levels", "20", "--cpus", "2", "--composites", "2", "--rounds", "1")

    status, measurements, yafu = benchmark(monkeypatch, tmp_path, args)

    assert status == ExitStatus.SUCCESS
    assert sorted(yafu.calls) == sorted(
        (composite(0, 60, i), t, ("ecm", "-threads", str(t), "-B1ecm", "30200")) for i in (0, 1) for t in (1, 2)
    )
    assert {(m.level, m.curves) for m in measurements.measurements} == {(20, 16)}
    assert load_measurements(tmp_path / "results.json") == measurements


def test_ecm_running_other_curves_than_asked_fails_the_round(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a layout whose jobs ran more curves, as AVX-ECM's batches would, is left for the next run."""
    args = arguments("--methods", "ecm", "--ecm-levels", "20", "--cpus", "2", "--curves", "2", "--rounds", "1")

    def avx_ecm(curves: int, threads: int) -> int:
        return -(-curves // (8 * threads)) * 8 * threads

    status, measurements, _ = benchmark(monkeypatch, tmp_path, args, yafu=FakeYafu(ecm_curves=avx_ecm))

    assert status == ExitStatus.SUCCESS
    assert measurements.measurements == []


def test_ecm_finding_a_factor_fails_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that ECM splitting a composite fails, even with every curve reported, as the last may be cut short."""
    monkeypatch.setattr(threads, "run_yafu", Mock(return_value=ToolResult([3, 5], 1.0, "")), raising=True)
    key = RoundKey("ecm", 60, 1, 2, 0, 0, "0", 20, 8)

    with pytest.raises(ToolFailure, match="ECM found a factor of 15"):
        _ = threads.run_job(key, 15, 1, make_config(work_path=tmp_path))


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("ecm: 8/16 curves on C80\recm: 16/16 curves on C80\n", None),
        ("ecm: 8/16 curves on C80\n", "it stopped after 8 of 16 curves of ECM, which it does on finding a factor"),
        ("ecm: 32/16 curves on C80\n", "it ran 32 curves of ECM rather than 16, as AVX-ECM runs 8 curves at once"),
        ("***factors found***\n", "it reported no curves of ECM"),
    ],
)
def test_ecm_must_run_exactly_the_curves_asked_for(output: str, expected: str | None) -> None:
    """Test that a run of ECM that stopped early, ran extra curves or reported none is caught."""
    problem = threads.check_ecm_curves(16, output)

    if expected is None:
        assert problem is None
    else:
        assert problem is not None
        assert problem.startswith(expected)


def test_cado_nfs_is_run_with_the_threads_of_the_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that CADO-NFS is given the layout's threads and the benchmark's working directory."""
    cado = Mock(return_value=ToolResult([1], 2.0, ""))
    monkeypatch.setattr(threads, "run_cado_nfs", cado, raising=True)
    monkeypatch.setattr(threads, "available_cpus", lambda: 4, raising=True)
    config = make_config(work_path=tmp_path, cado_nfs_path="cado-nfs.py", use_nfs_cado=True)
    args = arguments("--methods", "nfs_cado", "--cpus", "2", "--composites", "2", "--rounds", "1")

    status = run_benchmark(args, config, measurements := Measurements(), tmp_path / "r.json", InterruptState())

    assert status == ExitStatus.SUCCESS
    assert sorted((c.args[1], c.args[2]) for c in cado.call_args_list) == sorted(
        (composite(0, 60, i), t) for i in (0, 1) for t in (1, 2)
    )
    assert {(c.args[0], c.args[3], c.args[4]) for c in cado.call_args_list} == {
        ("CADO-NFS", config.cado_nfs_path, tmp_path / "benchmark")
    }
    assert [m.composite_seconds for m in measurements.measurements] == [(2.0, 2.0)] * 2


def test_measured_rounds_are_not_repeated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a run picks up where an earlier one left off, timing only the rounds it didn't."""
    earlier = Measurements(measurements=[measurement(1, 1, 5.0, composites=2, index=1)])
    args = arguments("--cpus", "1", "--rounds", "3")

    _, measurements, yafu = benchmark(monkeypatch, tmp_path, args, measurements=earlier)

    assert [m.round for m in measurements.measurements] == [1, 0, 2]
    assert yafu.composites(1) == [composite(0, 60, i) for i in (0, 1, 4, 5)]


@pytest.mark.parametrize(
    ("args", "cpu_set"),
    [
        (["--seed", "7"], "0-3"),
        (["--composites", "3"], "0-3"),
        ([], "0-7"),
    ],
)
def test_a_round_differing_in_what_decides_it_is_timed_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str], cpu_set: str
) -> None:
    """Test that the seed, the number of composites and the CPUs available all distinguish a round."""
    earlier = Measurements(measurements=[measurement(1, 1, 5.0, composites=2)])

    _, measurements, _ = benchmark(
        monkeypatch, tmp_path, arguments("--cpus", "1", "--rounds", "1", *args), measurements=earlier, cpu_set=cpu_set
    )

    assert len(measurements.measurements) == 2


@pytest.mark.parametrize(
    ("failures", "expected"),
    [
        ([ToolFailure("one"), YafuError("broken"), None], YafuError),
        ([ToolFailure("one"), Interrupted(), None], ToolFailure),
        ([None, Interrupted(), None], Interrupted),
        ([None, ToolFailure("one"), None], ToolFailure),
    ],
)
def test_the_most_serious_failure_among_the_jobs_of_a_round_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failures: list[Exception | None], expected: type[Exception]
) -> None:
    """Test that a failure leaves the round unless another job's is repeated, and abandonment alone interrupts."""
    errors = {composite(0, 60, i): e for i, e in enumerate(failures) if e is not None}
    barrier = threading.Barrier(3, timeout=5)

    # Every job of one thread starts before any fails.
    yafu = FakeYafu(failures=errors, before=lambda t: barrier.wait() if t == 1 else None)
    args = arguments("--cpus", "3", "--composites", "3", "--rounds", "1")

    if expected is ToolFailure:
        status, measurements, _ = benchmark(monkeypatch, tmp_path, args, yafu=yafu)
        assert (status, measurements.measurements) == (ExitStatus.SUCCESS, [])
    elif expected is Interrupted:
        status, _, _ = benchmark(monkeypatch, tmp_path, args, yafu=yafu)
        assert status == ExitStatus.INTERRUPTED
    else:
        with pytest.raises(expected):
            _ = benchmark(monkeypatch, tmp_path, args, yafu=yafu)

    assert len(yafu.composites(1)) == 3


def test_a_failure_starts_no_more_composites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the composites of a layout not yet started when one fails are left alone."""
    yafu = FakeYafu(failures={composite(0, 60, 0): ToolFailure("YAFU failed")})

    status, measurements, _ = benchmark(
        monkeypatch, tmp_path, arguments("--cpus", "1", "--composites", "3", "--rounds", "1"), yafu=yafu
    )

    assert (status, measurements.measurements) == (ExitStatus.SUCCESS, [])
    assert yafu.composites(1) == [composite(0, 60, 0)]


def test_a_failed_round_is_left_for_the_next_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a round on which the tool fails isn't recorded, and the benchmark carries on."""
    yafu = FakeYafu(failures={composite(0, 60, 0): ToolFailure("YAFU failed")})

    status, measurements, _ = benchmark(
        monkeypatch, tmp_path, arguments("--cpus", "1", "--composites", "1", "--rounds", "2"), yafu=yafu
    )

    assert status == ExitStatus.SUCCESS
    assert [m.round for m in measurements.measurements] == [1]


def test_a_tool_that_keeps_failing_ends_the_benchmark(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a tool failing too many times in a row is raised, for the run to end with the tool failure status."""
    yafu = FakeYafu(failures={composite(0, 60, 0): YafuError("YAFU keeps failing")})

    with pytest.raises(YafuError):
        _ = benchmark(monkeypatch, tmp_path, arguments("--cpus", "1"), yafu=yafu)


def test_the_first_interrupt_finishes_the_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that an interrupt during a layout lets it factor all its composites, but starts no other layout."""
    interrupts = InterruptState()

    def interrupt(_threads: int) -> None:
        interrupts._level = 1

    args = arguments("--cpus", "2", "--rounds", "2")
    yafu = FakeYafu(before=interrupt)

    status, measurements, _ = benchmark(monkeypatch, tmp_path, args, yafu=yafu, interrupts=interrupts)

    assert status == ExitStatus.INTERRUPTED
    assert [(m.threads, m.round) for m in measurements.measurements] == [(1, 0)]
    assert len(yafu.calls) == 4


def test_the_second_interrupt_starts_no_more_composites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a second interrupt lets the composites started finish, but leaves the layout's round unrecorded."""
    interrupts = InterruptState()

    def interrupt(_threads: int) -> None:
        interrupts._level = 2

    yafu = FakeYafu(before=interrupt)

    status, measurements, _ = benchmark(
        monkeypatch,
        tmp_path,
        arguments("--cpus", "1", "--composites", "3", "--rounds", "2"),
        yafu=yafu,
        interrupts=interrupts,
    )

    assert status == ExitStatus.INTERRUPTED
    assert measurements.measurements == []
    assert len(yafu.calls) == 1


def test_a_failure_in_one_layout_leaves_the_others(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a layout failing leaves only its own round for the next run, and the other layouts are measured."""
    failure = ToolFailure("YAFU failed")

    def fail_single_threaded(threads: int) -> None:
        if threads == 1:
            raise failure

    messages: list[str] = []
    handler = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        status, measurements, _ = benchmark(
            monkeypatch,
            tmp_path,
            arguments("--cpus", "2", "--rounds", "1"),
            yafu=FakeYafu(before=fail_single_threaded),
        )
    finally:
        logger.remove(handler)

    assert status == ExitStatus.SUCCESS
    assert [(m.threads, m.jobs) for m in measurements.measurements] == [(2, 1)]
    assert messages[-1].strip() == "1 round failed, and will be timed by the next run"


def test_a_failure_abandons_the_other_jobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the tools of the other jobs are abandoned once one fails, as the layout's round is lost anyway."""
    abandon = Mock()
    monkeypatch.setattr(threads, "abandon_tools", abandon, raising=True)
    yafu = FakeYafu(failures={composite(0, 60, 0): ToolFailure("YAFU failed")})

    status, measurements, _ = benchmark(monkeypatch, tmp_path, arguments("--cpus", "2", "--rounds", "1"), yafu=yafu)

    assert (status, measurements.measurements) == (ExitStatus.SUCCESS, [])
    assert abandon.call_count == 2


def test_an_abandoned_round_is_not_recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that a round whose tools were abandoned ends the benchmark without being recorded."""
    yafu = FakeYafu(failures={composite(0, 60, 0): Interrupted()})

    status, measurements, _ = benchmark(monkeypatch, tmp_path, arguments("--cpus", "1"), yafu=yafu)

    assert status == ExitStatus.INTERRUPTED
    assert measurements.measurements == []


def test_a_measurement_needs_a_time_for_each_composite() -> None:
    """Test that a measurement whose composite times don't match its composites is refused."""
    with pytest.raises(ValidationError, match="1 composite times given for 4 composites"):
        _ = measurement(1, 1, 5.0, composite_seconds=[5.0])


@pytest.mark.parametrize(
    ("method", "level", "curves", "error"),
    [
        ("ecm", None, 8, "ECM needs a level and curves"),
        ("ecm", 20, None, "ECM needs a level and curves"),
        ("ecm", 1, 8, "ECM has no level 1"),
        ("siqs", 20, None, "A level and curves are given only for ECM, not siqs"),
        ("siqs", None, 8, "A level and curves are given only for ECM, not siqs"),
    ],
)
def test_a_measurement_has_a_level_and_curves_only_for_ecm(
    method: str, level: int | None, curves: int | None, error: str
) -> None:
    """Test that ECM's measurements must say what they ran, and those of other methods mustn't."""
    with pytest.raises(ValidationError, match=error):
        _ = measurement(1, 1, 5.0, method=method, level=level, curves=curves)


def test_the_report_compares_each_layout_with_a_single_job_round_by_round(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the report compares each layout's throughput with a single job's, over rounds and over busy time."""
    rounds = [
        measurement(4, 1, 40.0),
        measurement(4, 1, 20.0, index=1),
        measurement(1, 4, 20.0),
        measurement(1, 4, 20.0, index=1),
        measurement(2, 2, 40.0, composite_seconds=[10.0, 10.0, 10.0, 10.0]),
        measurement(2, 2, 20.0, index=1),
        measurement(4, 1, 99.0, digits=70),
        measurement(4, 1, 99.0, method="nfs_cado"),
        measurement(2, 1, 99.0, composites=2),
    ]

    report(rounds, ["siqs"], [60], [4])

    lines = [line.split() for line in capsys.readouterr().out.splitlines() if line.strip()]

    assert lines[0] == ["SIQS,", "60", "digits,", "4", "CPUs", "of", "0-3,", "4", "composites", "a", "round:"]
    assert lines[2:] == [
        ["1", "4", "2", "5.00s", "0.0%", "100.0%", "1.41x", "1.00-2.00", "1.41x", "1.00-2.00"],
        ["2", "2", "2", "7.50s", "47.1%", "75.0%", "1.00x", "1.00-1.00", "1.41x", "1.00-2.00"],
        ["4", "1", "2", "7.50s", "47.1%", "100.0%", "1.00x", "1.00-1.00", "1.00x", "1.00-1.00"],
    ]


def test_the_report_summarizes_only_rounds_every_layout_measured(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that rounds some layouts haven't measured yet are left out, so that every row is of the same composites."""
    report(
        [measurement(4, 1, 10.0), measurement(4, 1, 30.0, index=1), measurement(2, 2, 10.0), measurement(1, 4, 10.0)],
        ["siqs"],
        [60],
        [4],
    )

    lines = capsys.readouterr().out.splitlines()

    assert lines[4].split()[:4] == ["4", "1", "1", "2.50s"]
    assert lines[5].strip() == "Left out: 1 round not yet measured with every layout."


def test_a_layout_with_no_measurements_leaves_no_round_complete(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a layout missing altogether, as when all its rounds failed, isn't overlooked in judging the rounds."""
    report([measurement(4, 1, 10.0), measurement(1, 4, 10.0)], ["siqs"], [60], [4])

    lines = capsys.readouterr().out.splitlines()

    assert len(lines) == 6
    assert lines[4].strip() == (
        "No round has been measured with every layout yet, so the rows are of different composites."
    )


def test_the_report_leaves_out_the_comparison_without_a_single_job(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the comparison is left blank for rounds the single job didn't measure, and the rows said to differ."""
    report([measurement(1, 4, 10.0), measurement(4, 1, 10.0, index=1)], ["siqs"], [60], [4])

    lines = capsys.readouterr().out.splitlines()

    assert lines[2].split() == ["1", "4", "1", "2.50s", "-", "100.0%", "-", "-", "-", "-"]
    assert lines[4].strip() == (
        "No round has been measured with every layout yet, so the rows are of different composites."
    )


def test_the_report_gives_each_kind_of_round_its_own_table(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that rounds of other CPUs, composites or CPUs available are reported apart, each with its own baseline."""
    report(
        [
            measurement(4, 1, 10.0),
            measurement(4, 1, 20.0, cpu_set="0,2,4,6"),
            measurement(4, 1, 20.0, composites=8),
            measurement(2, 1, 20.0, composites=8),
            measurement(1, 1, 20.0, composites=8),
        ],
        ["siqs"],
        [60],
        [2, 4],
    )

    output = capsys.readouterr().out

    assert "SIQS, 60 digits, 4 CPUs of 0-3, 4 composites a round:" in output
    assert "SIQS, 60 digits, 4 CPUs of 0,2,4,6, 4 composites a round:" in output
    assert "SIQS, 60 digits, 4 CPUs of 0-3, 8 composites a round:" in output
    assert "SIQS, 60 digits, 2 CPUs of 0-3, 8 composites a round:" in output
    assert "1 CPU of" not in output
    assert output.count("1.00x") == 8


def test_the_report_gives_ecm_a_table_for_each_level_and_number_of_curves(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that ECM is reported at the levels asked for, apart for each level and number of curves."""
    report(
        [
            measurement(4, 1, 10.0, method="ecm", level=20, curves=32),
            measurement(4, 1, 10.0, method="ecm", level=20, curves=64),
            measurement(4, 1, 10.0, method="ecm", level=25, curves=32),
            measurement(4, 1, 10.0, method="ecm", level=30, curves=32),
            measurement(4, 1, 10.0),
        ],
        ["ecm"],
        [60],
        [4],
        [20, 25],
    )

    headings = [line for line in capsys.readouterr().out.splitlines() if line.endswith(":")]

    assert headings == [
        "ECM t20 (B1 = 30200), 60 digits, 4 CPUs of 0-3, 4 composites of 32 curves a round:",
        "ECM t20 (B1 = 30200), 60 digits, 4 CPUs of 0-3, 4 composites of 64 curves a round:",
        "ECM t25 (B1 = 105000), 60 digits, 4 CPUs of 0-3, 4 composites of 32 curves a round:",
    ]


def test_the_report_says_when_there_is_nothing_to_report(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the report says so when nothing was measured for the methods, sizes and CPUs asked for."""
    report([measurement(1, 1, 10.0, digits=70)], ["siqs"], [60], [1])

    assert (
        capsys.readouterr().out.strip() == "No measurements for the methods, digit counts, ECM levels and CPUs given."
    )


def test_the_available_cpus_are_described_by_their_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the CPUs available are given as ranges of their numbers, or by their count where those aren't known."""
    monkeypatch.setattr(sys, "platform", "linux")

    def affinity(_pid: int) -> set[int]:
        return {11, 0, 1, 2, 3, 8, 10}

    monkeypatch.setattr(os, "sched_getaffinity", affinity, raising=False)

    assert threads.available_cpu_set() == "0-3,8,10-11"

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(threads, "available_cpus", lambda: 8, raising=True)

    assert threads.available_cpu_set() == "8 CPUs"


def run_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    *args: str,
    settings: Mapping[str, object] | None = None,
    yafu: Callable[..., ToolResult] | None = None,
) -> tuple[int, str]:
    """Run the benchmark's entry point against a stand-in for YAFU, with its configuration and directories in tmp_path.

    Returns:
        tuple[int, str]: The exit status and the output.
    """
    yafu_path = tmp_path / "yafu"
    _ = yafu_path.write_text("", encoding="utf-8")
    yafu_path.chmod(0o755)

    config = {
        "backend": "factordb",
        "max_threads": 1,
        "state_path": str(tmp_path / "state"),
        "work_path": str(tmp_path / "work"),
        "yafu_path": str(yafu_path),
        **(settings or {}),
    }
    config_path = tmp_path / "config.json"
    _ = config_path.write_text(json.dumps(config), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["benchmark-threads", "--config-path", str(config_path), *args])
    monkeypatch.setattr(threads, "setup_logger", Mock(), raising=True)
    monkeypatch.setattr(threads, "run_yafu", yafu or FakeYafu(), raising=True)
    monkeypatch.setattr(threads, "available_cpus", lambda: 4, raising=True)
    monkeypatch.setattr(threads, "available_cpu_set", lambda: "0-3", raising=True)

    try:
        main()
    except SystemExit as e:
        status = e.code
    else:
        status = ExitStatus.SUCCESS

    assert isinstance(status, int)

    return status, capsys.readouterr().out


def test_ecm_at_the_largest_level_its_composites_allow_is_timed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that composites exactly as large as a level needs are accepted, their factors 10 digits beyond it."""
    status, output = run_main(
        monkeypatch, capsys, tmp_path, "--methods", "ecm", "--ecm-levels", "20", "--digits", "60", "--cpus", "1"
    )

    assert status == ExitStatus.SUCCESS
    assert "ECM t20 (B1 = 30200), 60 digits, 1 CPU of 0-3, 2 composites of 8 curves a round:" in output


def test_a_run_saves_its_measurements_and_reports_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a run keeps its measurements under the state directory, and a repeated run only reports them."""
    status, output = run_main(monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1,2", "--rounds", "1")

    assert status == ExitStatus.SUCCESS
    assert "SIQS, 60 digits, 1 CPU of 0-3, 2 composites a round:" in output
    assert len(load_measurements(tmp_path / "state" / "benchmark" / "threads.json").measurements) == 3

    again_yafu = Mock(side_effect=AssertionError("timed again"))
    status, again = run_main(
        monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1,2", "--rounds", "1", yafu=again_yafu
    )

    assert (status, again) == (ExitStatus.SUCCESS, output)


def test_the_results_path_can_be_given(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that --results-path replaces the default results file."""
    results = tmp_path / "elsewhere" / "results.json"

    status, _ = run_main(
        monkeypatch,
        capsys,
        tmp_path,
        "--digits",
        "60",
        "--cpus",
        "1",
        "--rounds",
        "1",
        "--results-path",
        str(results),
    )

    assert status == ExitStatus.SUCCESS
    assert len(load_measurements(results).measurements) == 1
    assert not (tmp_path / "state" / "benchmark" / "threads.json").exists()


@pytest.mark.parametrize(
    ("args", "settings"),
    [
        (["--methods", "nfs_yafu", "--digits", "84,90"], {}),
        (["--methods", "nfs_cado", "--digits", "90"], {}),
        (["--methods", "nfs_cado", "--digits", "90"], {"cado_nfs_path": "cado-nfs.py", "use_nfs_cado": False}),
        (["--digits", "60"], {"yafu_path": "missing-yafu"}),
        (["--digits", "60", "--cpus", "2,8"], {}),
        (["--digits", "60", "--cpus", "4", "--composites", "3"], {}),
        (["--digits", "60", "--cpus", "2,4", "--composites", "6"], {}),
        (["--methods", "ecm", "--digits", "60"], {}),
        (["--digits", "60", "--ecm-levels", "20"], {}),
        (["--digits", "60", "--curves", "8"], {}),
        (["--methods", "ecm", "--ecm-levels", "20,21", "--digits", "61"], {}),
        (["--methods", "ecm", "--ecm-levels", "20", "--digits", "60", "--cpus", "2,4", "--curves", "6"], {}),
    ],
)
def test_a_run_that_cannot_be_made_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    args: list[str],
    settings: dict[str, object],
) -> None:
    """Test that unusable methods, CPUs that aren't available or composites jobs can't share end the run at once."""
    status, _ = run_main(monkeypatch, capsys, tmp_path, *args, settings=settings)

    assert status == ExitStatus.INVALID_INPUT
    assert not (tmp_path / "state" / "benchmark" / "threads.json").exists()


def test_an_unreadable_results_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a results file that isn't valid is left alone, rather than replaced by new measurements."""
    results = tmp_path / "state" / "benchmark" / "threads.json"
    results.parent.mkdir(parents=True)
    _ = results.write_text("{", encoding="utf-8")

    status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60")

    assert status == ExitStatus.INVALID_INPUT
    assert results.read_text(encoding="utf-8") == "{"


def test_a_measurement_that_cannot_be_saved_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that failing to save a measurement ends the run with the status for failing to save state."""
    monkeypatch.setattr(threads, "safe_write", Mock(side_effect=OSError("disk full")), raising=True)

    status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1")

    assert status == ExitStatus.CLEANUP_FAILED


def test_a_tool_that_keeps_failing_ends_the_run_with_the_tool_failure_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a tool failing too many times in a row ends the run with its own status, after the report."""
    status, output = run_main(monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1", "--rounds", "1")
    assert status == ExitStatus.SUCCESS

    broken = Mock(side_effect=YafuError("broken"))
    status, again = run_main(
        monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1", "--rounds", "2", yafu=broken
    )

    assert status == ExitStatus.TOOL_FAILURE
    assert again == output


def test_a_benchmark_already_running_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a second benchmark refuses to run, without removing the first one's working directories."""
    stale = tmp_path / "work" / "benchmark" / "yafu-abc"
    stale.mkdir(parents=True)
    (stale / WORK_DIR_MARKER).touch()

    with lock_directories([tmp_path / "work" / "benchmark"]):
        status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60")

    assert status == ExitStatus.ALREADY_RUNNING
    assert stale.is_dir()

    status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1", "--rounds", "1")

    assert status == ExitStatus.SUCCESS
    assert not stale.exists()


def test_factortool_holding_its_own_directories_does_not_stop_a_benchmark(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that the benchmark locks only its own working directory, so it can run alongside factortool."""
    with lock_directories([tmp_path / "state", tmp_path / "work"]):
        status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60", "--cpus", "1", "--rounds", "1")

    assert status == ExitStatus.SUCCESS


def test_the_available_cpus_are_counted() -> None:
    """Test that the CPUs available to the benchmark are a positive count no greater than the machine has."""
    assert 1 <= threads.available_cpus() <= (os.cpu_count() or 1)


def test_an_unusable_working_directory_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that a working directory that can't be created ends the run with the invalid input status."""
    (tmp_path / "work").mkdir()
    _ = (tmp_path / "work" / "benchmark").write_text("", encoding="utf-8")

    status, _ = run_main(monkeypatch, capsys, tmp_path, "--digits", "60")

    assert status == ExitStatus.INVALID_INPUT


def test_an_interrupt_during_the_last_round_still_ends_the_run_as_interrupted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Test that an interrupt that leaves nothing to stop still gives the interrupted status, after the report."""
    interrupts = InterruptState()
    monkeypatch.setattr(interrupts, "install", Mock(), raising=True)
    monkeypatch.setattr(interrupts, "uninstall", Mock(), raising=True)
    monkeypatch.setattr(threads, "InterruptState", lambda: interrupts, raising=True)

    def interrupt(_threads: int) -> None:
        interrupts._level = 1

    status, output = run_main(
        monkeypatch,
        capsys,
        tmp_path,
        "--digits",
        "60",
        "--cpus",
        "1",
        "--rounds",
        "1",
        yafu=FakeYafu(before=interrupt),
    )

    assert status == ExitStatus.INTERRUPTED
    assert "SIQS, 60 digits, 1 CPU of 0-3, 2 composites a round:" in output
