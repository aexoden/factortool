# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Shared helpers for factortool tests."""

from __future__ import annotations

import contextlib
import math
import sys
import time

from functools import cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from pathlib import Path

    from factortool.model import ExploreKind
    from factortool.progress import CompositeProgress

from factortool.config import Config
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.costs import CostRun, Step
from factortool.database import StateDatabase
from factortool.interrupt import InterruptState
from factortool.model import FIRST_ECM_STAGE, STAGES, CostSource, Decision, FactoringModel, stage_position
from factortool.number import EcmRun, Number
from factortool.progress import EcmWork, curves_to_reach, ecm_expected


@cache
def ladder_curves(level: int) -> int:
    """Give the curves of a level of ECM left once each level of the schedule below it has run its curves left in turn.

    Returns:
        int: The curves.
    """
    work = tuple(EcmWork(b1=ECM_CURVES[x][1], curves=ladder_curves(x)) for x in ECM_CURVES if x < level)

    return curves_to_reach(ecm_expected(work), level)


def schedule_work(level: int) -> tuple[EcmWork, ...]:
    """Give the work of the ECM schedule's levels up to and including one, run in turn, with B2 and the engines unknown.

    Each level runs the curves left once those below it have run (ladder_curves), so the work reaches the level.

    Returns:
        tuple[EcmWork, ...]: The work of each level in turn.
    """
    return tuple(EcmWork(b1=ECM_CURVES[x][1], curves=ladder_curves(x)) for x in range(ECM_MIN_LEVEL, level + 1))


def flat(text: str) -> str:
    """Join the lines of printed text with single spaces, so that what it says can be found however it was wrapped.

    Returns:
        str: The text.
    """
    return " ".join(text.split())


def fake_time(**overrides: object) -> SimpleNamespace:
    """Build a stand-in for the time module, for one module under test to use in place of the shared one.

    Patching a function of the time module itself would change it for every thread, pytest's own included.

    Returns:
        SimpleNamespace: The time module's public functions and constants, with the given ones replaced.

    Raises:
        AttributeError: If an override names nothing in the time module, which would leave the real one in use.
    """
    public = {name: getattr(time, name) for name in dir(time) if not name.startswith("_")}

    if unknown := overrides.keys() - public.keys():
        msg = f"The time module has no {', '.join(sorted(unknown))}"
        raise AttributeError(msg)

    return SimpleNamespace(**(public | overrides))


def make_config(**overrides: object) -> Config:
    """Build a configuration the way the application does, via pydantic, so validation and defaults match.

    Returns:
        Config: The validated configuration.
    """
    return Config.model_validate({"backend": "factordb", "max_threads": 1, "yafu_path": "yafu", **overrides})


# The databases opened by state_database, closed after each test.
_databases: dict[Path, StateDatabase] = {}


def state_database(config: Config) -> StateDatabase:
    """Open the state database of a configuration, sharing one connection for the duration of the test.

    Returns:
        StateDatabase: The database.
    """
    path = config.database_path.absolute()

    if path not in _databases:
        _databases[path] = StateDatabase(path)

    return _databases[path]


def close_state_databases() -> None:
    """Close the databases opened by state_database."""
    for database in _databases.values():
        database.close()

    _databases.clear()


def ecm_run(factors: list[int], level: int) -> EcmRun:
    """Build the outcome of a run of ECM at a level of the schedule, as if it ran exactly the level's curves.

    Returns:
        EcmRun: The outcome.
    """
    curves, b1 = ECM_CURVES[level]

    return EcmRun(factors, EcmWork(b1=b1, curves=curves))


def make_model(**overrides: object) -> FactoringModel:
    """Build a model with no costs, which decides by the built-in policy.

    Returns:
        FactoringModel: The model.
    """
    return FactoringModel(make_config(**overrides))


# The sizes flat_costs gives steps runs at.
FLAT_COST_SIZES = range(40, 121, 5)


def flat_costs(costs: Mapping[str, float]) -> CostSource:
    """Give steps tuned costs that are the same at every size of FLAT_COST_SIZES, and near them.

    Args:
        costs: The cost of each step, in seconds of a CPU, by method.

    Returns:
        CostSource: The costs.
    """
    runs = [
        CostRun(Step(method), digits, (digits - 0.5) * math.log(10), None, cost)
        for method, cost in costs.items()
        for digits in FLAT_COST_SIZES
        for _ in range(2)
    ]

    return CostSource.from_runs(runs)


def scaled_costs(costs: Mapping[str, tuple[float, float]], threads: Sequence[int] = (1, 8)) -> CostSource:
    """Give steps runs on several threads at every size of FLAT_COST_SIZES, scaling by Amdahl's law.

    Args:
        costs: The cost of a single-threaded run of each step, in seconds of a CPU, and its serial share, by method.
        threads: The threads the runs at each size have, two runs on each.

    Returns:
        CostSource: The costs.
    """
    runs = [
        CostRun(Step(method), digits, (digits - 0.5) * math.log(10), None, cost * (1 + serial * (t - 1)), threads=t)
        for method, (cost, serial) in costs.items()
        for digits in FLAT_COST_SIZES
        for t in threads
        for _ in range(2)
    ]

    return CostSource.from_runs(runs)


class ScriptedModel(FactoringModel):
    """A model whose decisions a test gives, as a function of a composite's work."""

    def __init__(
        self, script: Callable[[CompositeProgress], Decision], costs: CostSource | None = None, **overrides: object
    ) -> None:
        """Initialize the model with the function deciding each composite's next step, and any costs."""
        super().__init__(make_config(**overrides), costs)
        self._script: Callable[[CompositeProgress], Decision] = script

    @override
    def decide(
        self,
        progress: CompositeProgress,
        *,
        claim: bool = False,
        time_left: float | None = None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision:
        """Decide by the script.

        Returns:
            Decision: The decision.
        """
        return self._script(progress)


def ecm_to(target: int | Callable[[int], int], final_method: str = "siqs") -> ScriptedModel:
    """Build a model that runs every pretest, then ECM up to a level, then a final method.

    Args:
        target: The last level of ECM, or a function giving it from the composite's digits.
        final_method: The final method.

    Returns:
        ScriptedModel: The model.
    """

    def script(progress: CompositeProgress) -> Decision:
        position = stage_position(progress)
        level = target if isinstance(target, int) else target(len(str(progress.n)))

        if position < FIRST_ECM_STAGE or (position < len(STAGES) and (STAGES[position].level or 0) <= level):
            return Decision(stage=position)

        return Decision(final_method=final_method)

    return ScriptedModel(script)


class FinishingModel(FactoringModel):
    """A model that finishes every composite with its cheapest final method, given the methods' costs."""

    def __init__(self, costs: Mapping[str, float], **overrides: object) -> None:
        """Initialize the model with the cost of each final method."""
        super().__init__(make_config(**overrides), flat_costs(costs))

    @override
    def decide(
        self,
        progress: CompositeProgress,
        *,
        claim: bool = False,
        time_left: float | None = None,
        only: ExploreKind = None,
        job: tuple[int, str | None] | None = None,
    ) -> Decision:
        """Finish the composite.

        Returns:
            Decision: The decision.
        """
        return Decision(final_method=self.final_order(len(str(progress.n)))[0])


def make_number(n: int, config: Config | None = None) -> Number:
    """Build a Number detached from any backend.

    Args:
        n: The number.
        config: Its configuration, by default `make_config()`'s.

    Returns:
        Number: The constructed Number instance.
    """
    return Number(n, config or make_config(), make_model(), None)


@contextlib.contextmanager
def installed_interrupts() -> Generator[InterruptState]:
    """Provide an interrupt state that is responding to signals, for the duration of the block.

    Yields:
        InterruptState: The installed interrupt state.
    """
    interrupts = InterruptState()
    interrupts.install()

    try:
        yield interrupts
    finally:
        interrupts.uninstall()


# Generous upper bound on how long a killed tool's helper may take to stop.
TOOL_STOP_TIMEOUT = 5.0

# How long a heartbeat file must stay unchanged before its writer is considered stopped.
HEARTBEAT_QUIET = 0.3

# Gives up on its own after half a minute, so we don't wait indefinitely.
_HEARTBEAT = """
import sys, time
for _ in range(600):
    with open(sys.argv[1], "a") as f:
        f.write(".")
    time.sleep(0.05)
"""

_TOOL = f"""
import subprocess, sys
subprocess.Popen([sys.executable, "-c", {_HEARTBEAT!r}, sys.argv[1]]).wait()
"""


def make_tool_with_helper(heartbeat_path: Path) -> list[str]:
    """Build a command for a stand-in tool that starts a helper process, as YAFU and CADO-NFS do.

    The helper appends to heartbeat_path until it is killed, so a test can tell whether it outlived the tool.

    Returns:
        list[str]: The command to run the stand-in tool with the helper.
    """
    return [sys.executable, "-c", _TOOL, str(heartbeat_path)]


# Starts a helper in a session of its own and exits, leaving it orphaned, as cado-nfs-client.py daemonizes.
_LAUNCHER = """
import subprocess, sys
_ = subprocess.Popen(
    sys.argv[1:],
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
"""

# Starts a detached helper through the launcher, then waits for the given file to appear, or exits at once without one.
_DETACHING_TOOL = """
import os, subprocess, sys, time
done = sys.argv[1]
subprocess.run([sys.executable, "-c", sys.argv[2], *sys.argv[3:]], check=True)
for _ in range(600):
    if not done or os.path.exists(done):
        break
    time.sleep(0.05)
"""


def make_tool_with_detached_helper(helper: list[str], done_path: Path | None = None) -> list[str]:
    """Build a command for a stand-in tool whose helper leaves its process tree and process group, as CADO-NFS's do.

    Args:
        helper: The helper's command.
        done_path: A file the tool waits to appear before exiting, as CADO-NFS waits for its workers' results, or None
            for it to exit once the helper has started.

    Returns:
        list[str]: The command to run the stand-in tool.
    """
    return [sys.executable, "-c", _DETACHING_TOOL, str(done_path or ""), _LAUNCHER, *helper]


def make_heartbeat(heartbeat_path: Path) -> list[str]:
    """Build a command for a helper that appends to heartbeat_path until it is killed or half a minute passes.

    Returns:
        list[str]: The command.
    """
    return [sys.executable, "-c", _HEARTBEAT, str(heartbeat_path)]


def wait_for_heartbeat(heartbeat_path: Path) -> None:
    """Wait until a stand-in tool's helper has started."""
    deadline = time.monotonic() + TOOL_STOP_TIMEOUT

    while not heartbeat_path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)


def heartbeat_stopped(heartbeat_path: Path) -> bool:
    """Wait for a stand-in tool's helper to stop.

    Returns:
        bool: True if the helper stopped writing its heartbeat within TOOL_STOP_TIMEOUT.
    """
    deadline = time.monotonic() + TOOL_STOP_TIMEOUT
    size = heartbeat_path.stat().st_size

    while time.monotonic() < deadline:
        time.sleep(HEARTBEAT_QUIET)
        previous, size = size, heartbeat_path.stat().st_size

        if size == previous:
            return True

    return False
