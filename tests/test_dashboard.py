# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for factortool's dashboard."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import queue

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from rich.console import Console

from factortool import dashboard as dashboard_module
from factortool.cli.main import Session, parse_arguments, show_dashboard
from factortool.dashboard import (
    KEPT_TAIL,
    MIN_LOG_LINES,
    ROOMY_LOG_LINES,
    SPLITS_KEPT,
    SPLITS_SHOWN,
    Backlog,
    Board,
    Header,
    MethodSummary,
    Replay,
    Snapshot,
    Split,
    StateReader,
    draw,
)
from factortool.database import DatabaseError
from factortool.display import LATE_AFTER, LATE_SHOWN, JobsTable, LogLine, Screen, Stop
from factortool.live import Job, JobList, LiveState
from factortool.number import Outcome
from factortool.retention import prune_factored_numbers
from factortool.runs import RunEntry, RunLog, SessionInfo, start_session

from .helpers import make_config, make_model, make_number

if TYPE_CHECKING:
    import multiprocessing

    from collections.abc import Callable, Generator
    from pathlib import Path

    from factortool.backends.base import Backend
    from factortool.database import StateDatabase
    from factortool.display import Lines

# The composites the jobs of a busy run work on, of 95 and 110 digits.
C95 = "1234567890" * 9 + "12345"
C110 = "9876543210" * 11

HEADER = Header("factordb", "standard", 60, 120, 4, continuous=True, start=1000.0, time_limit=7200.0)

# The jobs of a busy run.
RUNNING = (
    Job("CADO-NFS", int(C110), (1, 2), 1600.0, None),
    Job("SIQS", int(C95), (0,), 1500.0, 245.0),
    Job("fetching more numbers", None, (3,), 1650.0, None),
)


def console(width: int = 120, height: int = 40) -> Console:
    """Make a console of the given size to draw the dashboard on, without colors.

    The console is never a legacy Windows one, which Rich makes a column narrower than asked, so that the dashboard is
    drawn alike everywhere.

    Returns:
        Console: The console.
    """
    return Console(width=width, height=height, color_system=None, file=io.StringIO(), legacy_windows=False)


def plain(lines: Lines) -> str:
    """Give lines drawn as their text, one to a line of the text.

    Returns:
        str: The text.
    """
    return "".join("".join(x.text for x in line) + "\n" for line in lines)


def text(
    snapshot: Snapshot,
    now: float,
    log: list[str] | None = None,
    height: int = 40,
    width: int = 120,
    header: Header = HEADER,
    running: tuple[Job, ...] = RUNNING,
) -> str:
    """Draw the dashboard as plain text on a console of the given size, with the jobs given running.

    Returns:
        str: The dashboard's text.
    """
    board = Board(header)
    board.read(snapshot, now)
    board.running = running

    for message in log or []:
        board.log(message)

    return plain(board.lines(console(width, height), now))


def busy() -> Snapshot:
    """Build the state of a run with numbers ended, runs made, splits found and a backlog.

    Its factoring started five minutes after the run, once it had fetched its numbers.

    Returns:
        Snapshot: The state.
    """
    return Snapshot(
        numbers={None: 3, "factored": 12, "failed": 1},
        recent_factored=10,
        in_hand_digits=(62, 118),
        methods=(MethodSummary("ecm", 40, 3, 0, 1800.0, 30), MethodSummary("siqs", 5, 5, 1, 900.0, 2)),
        splits=(Split(1690.0, "ecm", 95, (31, 64)),),
        backlog=Backlog(2, 3, 2800.0, 1750.0, (("siqs", 1),)),
        factoring_started=1300.0,
    )


def test_the_dashboard_gives_the_run_its_jobs_numbers_methods_backlog_and_splits() -> None:
    """Test that the dashboard sums up the run, and gives each job, the numbers, the methods, the backlog and splits."""
    drawn = text(busy(), 1700.0)
    lines = [x.rstrip() for x in drawn.splitlines()]

    heading = "factortool · factordb · standard · 60\u2013120 digits · 4 CPUs · continuous · 11m 40s · 1h 53m left"
    assert lines[0].startswith(heading)
    assert lines[1].startswith("Jobs · 4 of 4 CPUs busy")
    assert lines[3].startswith("1 ")
    assert lines[3].split()[1:3] == ["SIQS", "C95"]
    assert "3m 20s / ~4m 05s" in lines[3]
    assert lines[4].startswith("2 ")
    assert lines[4].split()[1:3] == ["CADO-NFS", "C110"]
    assert "time unknown" in lines[4]
    assert lines[5].split()[:4] == ["3", "\u21b3", "CADO-NFS", "C110"]
    assert "time unknown" not in lines[5]
    assert any(x.startswith("4 ") and "fetching more numbers" in x for x in lines)
    assert "3 in hand (62\u2013118 digits) · 12 factored (10 in the last hour) · 1 failed" in drawn
    assert "12 factored (48/h, 10 in the last hour)" in text(busy(), 2200.0)
    assert any(x.split() == ["ECM", "40", "3", "8%", "0", "30m", "00s", "45s", "30"] for x in lines)
    assert any(x.split() == ["SIQS", "5", "5", "100%", "1", "15m", "00s", "3m", "00s", "2"] for x in lines)
    assert "Results to send: 2 · Assignments: 3, the first expiring in 18m 20s · Rate limited for 50s" in drawn
    assert "Tools failing in a row: SIQS 1" in text(busy(), 1700.0, width=140)
    assert any("C95 into 31 · 64 digits" in x and x.endswith("ECM") for x in lines)


def test_a_job_holding_no_cpu_is_named_in_the_rule_rather_than_given_a_row() -> None:
    """Test that a refill that gave its CPU back is named beside the CPUs busy, the table's rows unchanged by it."""
    waiting = (*RUNNING[:2], Job("fetching more numbers", None, (), 1650.0, None))
    holding = text(busy(), 1700.0, running=RUNNING).splitlines()
    drawn = text(busy(), 1700.0, running=waiting).splitlines()

    assert drawn[1].startswith("Jobs · 3 of 4 CPUs busy · fetching more numbers ")
    assert "fetching more numbers" not in "".join(drawn[2:])
    assert len(drawn) == len(holding)
    assert drawn[6].split() == ["4", "free"]


def test_a_jobs_composite_is_shown_whole_where_it_fits_and_cut_in_its_middle_where_not() -> None:
    """Test that each job's method, size and composite line up, the composite cut in its middle on a narrow console."""
    wide = [x for x in text(busy(), 1700.0, width=224).splitlines() if C95 in x or C110 in x]
    narrow = text(busy(), 1700.0).splitlines()[3:5]

    assert len(wide) == 3
    assert wide[0].index(C95) == wide[1].index(C110) == wide[2].index(C110) - len("\u21b3 ")
    assert wide[0].index("SIQS") == wide[1].index("CADO-NFS")
    assert all(C95 not in x and C110 not in x for x in narrow)
    assert narrow[0].index(C95[:10]) == narrow[1].index(C110[:10])
    assert C95[-10:] + "  " in narrow[0]
    assert "\u2026" in narrow[0]


@pytest.mark.parametrize(
    ("digits", "expected"),
    [((62, 118), "3 in hand (62\u2013118 digits) · "), ((95, 95), "3 in hand (95 digits) · "), (None, "3 in hand · ")],
    ids=["range", "one-size", "none-read"],
)
def test_the_numbers_in_hand_are_given_with_their_sizes(digits: tuple[int, int] | None, expected: str) -> None:
    """Test that the numbers in hand are given with the range of their digits, a single size alone, if any is read."""
    assert expected in text(dataclasses.replace(busy(), in_hand_digits=digits), 1700.0)


def test_a_wide_dashboard_lays_the_numbers_beside_the_backlog() -> None:
    """Test that on a wide console the numbers and methods go beside the backlog and splits, else above them."""
    wide = text(busy(), 1700.0, width=224).splitlines()
    narrow = text(busy(), 1700.0).splitlines()

    beside = next(x for x in wide if x.startswith("Numbers "))
    assert "Backlog " in beside
    assert any(x.startswith("3 in hand") and "Results to send: 2" in x for x in wide)
    assert any(x.split()[:1] in (["ECM"], ["SIQS"]) and "C95 into 31 · 64 digits" in x for x in wide)
    assert not any("Backlog " in x for x in narrow if x.startswith("Numbers "))


def test_the_numbers_go_beside_the_backlog_only_where_half_the_width_holds_the_methods() -> None:
    """Test that a console too narrow for the methods' table in half its width stacks them, however wide it is."""
    methods = tuple(
        MethodSummary(x, 123_456, 12_345, 1_234, 9_000_000.0, 12_345) for x in ("yafu", "ecm", "pm1", "nfs_cado")
    )
    snapshot = dataclasses.replace(busy(), methods=methods)

    def beside(width: int) -> bool:
        drawn = text(snapshot, 1700.0, width=width).splitlines()
        return "Backlog " in next(x for x in drawn if x.startswith("Numbers "))

    assert not beside(149)
    assert not beside(150)
    assert beside(224)
    assert "Backlog " in next(x for x in text(busy(), 1700.0, width=150).splitlines() if x.startswith("Numbers "))


def test_a_dashboard_widened_is_laid_out_as_one_drawn_that_wide_from_the_start() -> None:
    """Test that the methods' table, measured on a narrower console, is measured whole, not as that console allowed.

    Half of the wider console is a column narrower than the table, so the numbers stay above the backlog.
    """
    methods = tuple(
        MethodSummary(x, 123_456, 12_345, 1_234, 9_000_000.0, 12_345) for x in ("yafu", "ecm", "pm1", "nfs_cado")
    )
    snapshot = dataclasses.replace(busy(), methods=methods)
    widened = Board(HEADER)
    widened.snapshot = snapshot
    _ = widened.lines(console(80), 1700.0)
    fresh = Board(HEADER)
    fresh.snapshot = snapshot

    assert plain(widened.lines(console(164), 1700.0)) == plain(fresh.lines(console(164), 1700.0))


def test_more_splits_are_shown_beside_taller_methods_however_little_room_the_log_has() -> None:
    """Test that on a wide console splits beside a taller methods' table are shown, as they take no more lines."""
    methods = tuple(MethodSummary(str(x), 10, 1, 0, 60.0, 1) for x in range(SPLITS_KEPT))
    splits = tuple(Split(1690.0 - x, "ecm", 95, (31, 64)) for x in range(SPLITS_KEPT))
    snapshot = dataclasses.replace(busy(), methods=methods, splits=splits)

    drawn = text(snapshot, 1700.0, [f"line {x}" for x in range(100)], height=30, width=224).splitlines()

    assert sum(x.startswith("line ") for x in drawn) < ROOMY_LOG_LINES
    assert sum("into" in x for x in drawn) > SPLITS_SHOWN


@pytest.mark.parametrize("width", [120, 224], ids=["stacked", "wide"])
def test_more_splits_are_shown_where_the_log_keeps_room_enough(width: int) -> None:
    """Test that the splits kept beyond those always shown are shown only while the log keeps its room."""
    splits = tuple(Split(1690.0 - x, "ecm", 95, (31, 64)) for x in range(SPLITS_KEPT))
    snapshot = dataclasses.replace(busy(), splits=splits)

    def shown(height: int) -> tuple[int, int]:
        drawn = text(snapshot, 1700.0, [f"line {x}" for x in range(100)], height=height, width=width).splitlines()
        return sum("into" in x for x in drawn), sum(x.startswith("line ") for x in drawn)

    each = [shown(height) for height in range(15, 61)]

    assert (SPLITS_SHOWN, MIN_LOG_LINES) in each
    assert each[-1][0] == SPLITS_KEPT

    for splits_shown, log_lines in each:
        assert splits_shown <= SPLITS_KEPT
        assert splits_shown <= SPLITS_SHOWN or log_lines >= ROOMY_LOG_LINES


def test_the_logs_pane_takes_what_the_rest_leaves_of_the_height() -> None:
    """Test that the latest log lines fill the foot of the dashboard, as many as fit, and no fewer than a few."""
    log = [f"line {x}" for x in range(100)]

    tall = text(busy(), 1700.0, log, height=60).rstrip().splitlines()
    short = text(busy(), 1700.0, log, height=10).rstrip().splitlines()

    assert len(tall) == 60
    assert tall[-1].rstrip() == "line 99"
    assert [x.rstrip() for x in short[-3:]] == ["line 97", "line 98", "line 99"]
    assert "line 96" not in "\n".join(short)


def test_a_message_of_several_lines_takes_a_row_for_each() -> None:
    """Test that a message of several lines, such as a traceback, takes a row for each, leaving the latest last."""
    log = ["earlier\n", "Traceback:\n" + "".join(f"  frame {x}\n" for x in range(20)), "newest\n"]

    drawn = text(busy(), 1700.0, log, height=30).rstrip().splitlines()

    assert len(drawn) == 30
    assert "earlier" not in "\n".join(drawn)
    assert drawn[-2].rstrip() == "  frame 19"
    assert drawn[-1].rstrip() == "newest"


def test_the_time_left_is_all_of_it_until_factoring_starts() -> None:
    """Test that the heading gives all of each time limit as left while the run fetches its first numbers."""
    drawn = text(Snapshot(), 1700.0)

    assert drawn.splitlines()[0].startswith(
        "factortool · factordb · standard · 60\u2013120 digits · 4 CPUs · continuous · 11m 40s · 2h 00m left"
    )


def test_a_state_never_read_is_said_so_with_the_jobs_and_the_log() -> None:
    """Test that a dashboard whose state has never been read says why at once, and still shows the jobs and the log.

    Once a second read has failed, the heading says how long since the first.
    """
    board = Board(HEADER)
    board.running = RUNNING
    board.log("a log line")
    board.read("database is locked", 50.0)
    once = plain(board.lines(console(), 1700.0, at=51.0))
    board.read("database is locked", 51.0)
    drawn = plain(board.lines(console(), 1700.0, at=60.0))

    assert "Unable to read the state: database is locked" in once
    assert "unread" not in once.splitlines()[0]
    assert "Unable to read the state: database is locked" in drawn
    assert "state unread for 10s" in drawn.splitlines()[0]
    assert "SIQS" in drawn
    assert "a log line" in drawn
    assert "in hand" not in drawn


def test_a_state_that_cant_be_read_now_is_shown_as_last_read_and_marked_stale() -> None:
    """Test that where the state can't be read, the state last read is shown, the heading saying since it was read.

    A single read that failed isn't marked, and once the state is read again, the mark goes. The time is counted by
    the monotonic clock, whatever the wall clock does.
    """
    board = Board(HEADER)
    board.read(busy(), 50.0)
    board.read("database is locked", 51.0)
    blip = plain(board.lines(console(), 1700.0, at=51.5))
    board.read("disk I/O error", 52.0)
    stale = plain(board.lines(console(), 100.0, at=55.0))
    board.read(busy(), 56.0)
    fresh = plain(board.lines(console(), 1701.0, at=56.0))

    assert "unread" not in blip.splitlines()[0]
    assert "state unread for 5s" in stale.splitlines()[0]
    assert "3 in hand" in stale
    assert "Unable to read" not in stale
    assert "unread" not in fresh


def test_a_tick_that_came_late_is_marked_for_a_while() -> None:
    """Test that a frame drawn notably late says so in the heading for LATE_SHOWN, and a slightly late one doesn't."""
    board = Board(HEADER)
    board.read(busy(), 50.0)
    board.lateness.note(LATE_AFTER / 2, 50.0)
    on_time = plain(board.lines(console(), 1700.0, at=50.0)).splitlines()[0]
    board.lateness.note(4.0, 51.0)
    late = plain(board.lines(console(), 1701.0, at=51.0)).splitlines()[0]
    later = plain(board.lines(console(), 1701.0, at=51.0 + LATE_SHOWN)).splitlines()[0]

    assert "drawn" not in on_time
    assert "drawn 4s late" in late
    assert "drawn" not in later


def test_a_tick_that_came_late_is_marked_on_the_screen() -> None:
    """Test that the dashboard's view, told a tick came late, draws the mark in its heading."""
    file = io.StringIO()
    screen = Screen(file)
    view = dashboard_module._View(Board(HEADER), console(), screen, Replay(), lambda _now: busy())

    view.tick(4.0)
    view.draw()

    assert "drawn 4s late" in file.getvalue()


def test_a_run_with_no_time_limit_or_maximum_size_has_none_in_its_heading() -> None:
    """Test that the heading leaves out the limits a run hasn't, and gives an unbounded range of sizes as such.

    With no run ended, the methods say so.
    """
    header = Header("mersenne_ca", "yafu", 1, None, 1, continuous=False, start=1000.0)
    drawn = text(Snapshot(), 1030.0, height=30, header=header, running=())
    assert drawn.splitlines()[0].startswith("factortool · mersenne_ca · yafu · 1+ digits · 1 CPU · 30s ")
    assert "No runs have ended yet" in drawn


@pytest.fixture
def session_id(database: StateDatabase) -> int:
    """Record a factoring session.

    Returns:
        int: Its id.
    """
    return start_session(database, SessionInfo(backend="factordb", factoring_mode="standard"))


def test_the_state_is_read_from_what_the_session_recorded(database: StateDatabase, session_id: int) -> None:
    """Test that a snapshot reads the session's numbers, runs and splits, and its backend's backlog.

    A run that failed or ran away counts as a failure of its method.
    """
    live = LiveState(database, session_id)
    factored, going, larger = make_number(1001), make_number(1003), make_number(123459)
    live.take_on([factored, going, larger])
    factored.prime_factors, factored.composite_factors = [7, 11, 13], []
    live._flush()

    runs = RunLog(database, session_id)
    split = RunEntry(method="ecm", n=1001, threads=1, started_at=2000.0)
    split.finish([7, 143], 2.0, 1.5)
    failed = RunEntry(method="siqs", n=1003, threads=2, started_at=100.0, wall_time=3.0, outcome="tool_failure")
    ran_away = RunEntry(
        method="yafu", n=1003, threads=1, started_at=200.0, wall_time=5.0, cpu_time=4.0, outcome="runaway"
    )
    runs.record(split)
    runs.record(failed)
    runs.record(ran_away)

    with database.transaction() as db:
        _ = db.execute("INSERT INTO submissions (backend, n, expires_at) VALUES ('factordb', '1001', 9e9)")
        _ = db.execute("INSERT INTO submissions (backend, n, expires_at) VALUES ('mersenne_ca', '1003', 9e9)")
        _ = db.execute("INSERT INTO rate_limits (backend, until) VALUES ('factordb', 2500.0)")
        _ = db.execute("INSERT INTO tool_failure_streaks (method, streak) VALUES ('siqs', 2)")
        _ = db.execute("INSERT INTO assignments (backend, n, expires_at) VALUES ('factordb', '1003', 7000.0)")
        _ = db.execute("INSERT INTO assignments (backend, n, expires_at) VALUES ('factordb', '1001', 6000.0)")
        _ = db.execute(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (?, '100000007', 9, 0.0, 100.0, 'factored')",
            (session_id,),
        )

    live.factoring_started()
    snapshot = StateReader(session_id, "factordb").read(database, 5000.0)

    assert snapshot.numbers == {None: 2, "factored": 2}
    assert snapshot.recent_factored == 1
    assert snapshot.in_hand_digits == (4, 6)
    assert snapshot.methods == (
        MethodSummary("ecm", 1, 1, 0, 1.5, 1),
        MethodSummary("siqs", 1, 0, 1, 6.0, 0),
        MethodSummary("yafu", 1, 0, 1, 4.0, 0),
    )
    assert snapshot.splits == (Split(2002.0, "ecm", 4, (1, 3)),)
    assert snapshot.backlog == Backlog(1, 2, 6000.0, 2500.0, (("siqs", 2),))
    assert snapshot.factoring_started is not None


def test_each_read_adds_only_the_runs_recorded_since_the_last(database: StateDatabase, session_id: int) -> None:
    """Test that the runs are summed up as they are read, the recent ones dropped as they age, and splits kept."""
    reader = StateReader(session_id, "factordb")
    runs = RunLog(database, session_id)

    def record(started_at: float, *, split: bool) -> None:
        entry = RunEntry(method="ecm", n=1001, threads=1, started_at=started_at)
        entry.finish([7, 143] if split else [1001], 2.0, 1.5)
        runs.record(entry)

    record(1000.0, split=True)
    first = reader.read(database, 2000.0)
    record(4000.0, split=False)
    second = reader.read(database, 5000.0)

    assert first.methods == (MethodSummary("ecm", 1, 1, 0, 1.5, 1),)
    assert second.methods == (MethodSummary("ecm", 2, 1, 0, 3.0, 1),)
    assert second.splits == first.splits == (Split(1002.0, "ecm", 4, (1, 3)),)


def test_the_numbers_are_counted_as_they_are_taken_on_and_end(database: StateDatabase, session_id: int) -> None:
    """Test that each read counts the numbers taken on since the last, and their outcomes as they now stand.

    Another session's numbers aren't counted, and a number whose outcome is corrected is counted under the new one.
    """
    other = start_session(database, SessionInfo(backend="factordb", factoring_mode="standard"))
    reader = StateReader(session_id, "factordb")

    def take(session: int, digits: int) -> int:
        with database.transaction() as db:
            row = db.execute(
                "INSERT INTO session_numbers (session_id, n, digits, taken_at) VALUES (?, ?, ?, 0)",
                (session, "9" * digits, digits),
            ).lastrowid

        assert row is not None

        return row

    def end(row: int, outcome: str) -> None:
        with database.transaction() as db:
            _ = db.execute("UPDATE session_numbers SET ended_at = 1, outcome = ? WHERE id = ?", (outcome, row))

    a, b = take(session_id, 70), take(session_id, 75)
    first = reader.read(database, 2000.0)
    end(a, "expired")
    _ = take(other, 80)
    c = take(session_id, 72)
    end(b, "failed")
    second = reader.read(database, 2000.0)
    end(a, "factored")
    end(c, "factored")
    third = reader.read(database, 2000.0)

    assert (first.numbers, first.in_hand_digits) == ({None: 2}, (70, 75))
    assert (second.numbers, second.in_hand_digits) == ({None: 1, "expired": 1, "failed": 1}, (72, 72))
    assert (third.numbers, third.in_hand_digits) == ({"factored": 2, "failed": 1}, None)
    assert reader._last_number == c


def test_the_numbers_factored_are_counted_once_deleted(database: StateDatabase, session_id: int) -> None:
    """Test that the numbers factored long ago are still counted once deleted, as are those taken on after."""
    reader = StateReader(session_id, "factordb")

    def take(ended_at: float | None) -> None:
        with database.transaction() as db:
            _ = db.execute(
                "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
                "VALUES (?, '91', 2, 0, ?, ?)",
                (session_id, ended_at, None if ended_at is None else "factored"),
            )

    take(1.0)
    take(1.0)
    take(None)
    first = reader.read(database, 5000.0)

    assert prune_factored_numbers(database, 5000.0) == 2

    second = reader.read(database, 5000.0)
    take(4999.0)
    third = reader.read(database, 5000.0)

    assert first.numbers == second.numbers == {"factored": 2, None: 1}
    assert third.numbers == {"factored": 3, None: 1}


def test_every_outcome_is_counted_as_itself(database: StateDatabase, session_id: int) -> None:
    """Test that each outcome a number may end with is counted under its own name, none taken for factored."""
    with database.transaction() as db:
        _ = db.executemany(
            "INSERT INTO session_numbers (session_id, n, digits, taken_at, ended_at, outcome) "
            "VALUES (?, '91', 2, 0, 1, ?)",
            [(session_id, outcome.value) for outcome in Outcome],
        )

    assert StateReader(session_id, "factordb").read(database, 2000.0).numbers == {x.value: 1 for x in Outcome}


def test_a_read_starts_past_the_runs_of_other_sessions(database: StateDatabase, session_id: int) -> None:
    """Test that the runs of other sessions are passed over once, rather than read through on each read."""
    other = start_session(database, SessionInfo(backend="factordb", factoring_mode="standard"))
    entry = RunEntry(method="ecm", n=1001, threads=1, started_at=1000.0)
    entry.finish([1001], 2.0, 1.5)
    RunLog(database, other).record(entry)
    reader = StateReader(session_id, "factordb")

    snapshot = reader.read(database, 2000.0)

    assert snapshot.methods == ()
    assert reader._last_run > 0


def test_the_log_kept_is_every_warning_and_the_end_in_order() -> None:
    """Test that what the dashboard prints as it ends is every warning and error and the last lines, as logged."""
    replay = Replay()
    replay.add(LogLine("first warning\n", 30))

    for x in range(KEPT_TAIL + 5):
        replay.add(LogLine(f"info {x}\n", 20))

    replay.add(LogLine("an error\n", 40))
    replay.add(LogLine("the summary\n", 20))

    lines = replay.lines()

    assert lines[0] == "first warning"
    assert "info 0" not in lines
    assert lines[-2:] == ["an error", "the summary"]
    assert len(lines) == KEPT_TAIL + 1


def test_warnings_beyond_those_kept_are_noted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the warnings left out once too many were logged are counted in a note before the rest."""
    monkeypatch.setattr(dashboard_module, "KEPT_WARNINGS", 2)
    monkeypatch.setattr(dashboard_module, "KEPT_TAIL", 1)
    replay = Replay()

    for x in range(5):
        replay.add(LogLine(f"warning {x}", 30))

    assert replay.lines() == ["(3 earlier warnings and errors not shown)", "warning 3", "warning 4"]


def recording(
    monkeypatch: pytest.MonkeyPatch, messages: queue.Queue[JobList | LogLine | Stop]
) -> list[tuple[Snapshot | None, str | None]]:
    """Have the dashboard record each state it draws in place of drawing it, and then be told to stop.

    Returns:
        list[tuple[Snapshot | None, str | None]]: The states drawn, if read, and why they couldn't be, filled in as
            they are.
    """
    drawn: list[tuple[Snapshot | None, str | None]] = []

    def lines(board: Board, *_: object) -> Lines:
        drawn.append((board.snapshot, board.unread))
        messages.put(Stop())
        return []

    monkeypatch.setattr(Board, "lines", lines)

    return drawn


def test_the_dashboard_prints_the_log_kept_as_it_ends(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], database: StateDatabase, session_id: int
) -> None:
    """Test that the dashboard draws the state it reads, and once told to stop, prints the warnings and the log end."""
    messages: queue.Queue[JobList | LogLine | Stop] = queue.Queue()
    drawn = recording(monkeypatch, messages)

    for message in (LogLine("\x1b[33mwatch out\x1b[0m\n", 30), LogLine("all done\n", 20)):
        messages.put(message)

    draw(
        cast("multiprocessing.Queue[JobList | LogLine | Stop]", cast("object", messages)),
        header=HEADER,
        database_path=database.path,
        session_id=session_id,
    )

    err = capsys.readouterr().err
    assert err.index("watch out") < err.index("all done")
    assert drawn
    assert drawn[0][0] is not None
    assert drawn[0][1] is None


def test_the_jobs_sent_are_drawn(monkeypatch: pytest.MonkeyPatch, database: StateDatabase, session_id: int) -> None:
    """Test that the jobs running, as put on the dashboard's queue, reach the board it draws."""
    messages: queue.Queue[JobList | LogLine | Stop] = queue.Queue()
    running: list[tuple[Job, ...]] = []

    def lines(board: Board, *_: object) -> Lines:
        running.append(board.running)
        messages.put(Stop())
        return []

    monkeypatch.setattr(Board, "lines", lines)
    messages.put(JobList(RUNNING))

    draw(
        cast("multiprocessing.Queue[JobList | LogLine | Stop]", cast("object", messages)),
        header=HEADER,
        database_path=database.path,
        session_id=session_id,
    )

    assert running == [RUNNING]


def test_the_log_kept_is_printed_even_if_drawing_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], database: StateDatabase, session_id: int
) -> None:
    """Test that the warnings kept are printed as the dashboard ends, even where drawing it raised."""

    def fail(*_: object) -> Lines:
        message = "drawing failed"
        raise RuntimeError(message)

    monkeypatch.setattr(Board, "lines", fail)
    messages: queue.Queue[JobList | LogLine | Stop] = queue.Queue()
    messages.put(LogLine("watch out\n", 30))

    with pytest.raises(RuntimeError, match="drawing failed"):
        draw(
            cast("multiprocessing.Queue[JobList | LogLine | Stop]", cast("object", messages)),
            header=HEADER,
            database_path=database.path,
            session_id=session_id,
        )

    assert "watch out" in capsys.readouterr().err


def test_the_dashboard_draws_why_the_state_cant_be_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that the dashboard draws why the state can't be read, where its database can't be opened."""
    messages: queue.Queue[JobList | LogLine | Stop] = queue.Queue()
    drawn = recording(monkeypatch, messages)
    messages.put(LogLine("a line\n", 20))

    draw(
        cast("multiprocessing.Queue[JobList | LogLine | Stop]", cast("object", messages)),
        header=HEADER,
        database_path=tmp_path / "missing.db",
        session_id=1,
    )

    assert drawn
    assert drawn[0][0] is None
    assert drawn[0][1] is not None


def test_a_read_that_fails_is_given_as_why(monkeypatch: pytest.MonkeyPatch, database: StateDatabase) -> None:
    """Test that a failure to read the state is given as why, rather than ending the dashboard."""

    def fail(*_: object) -> Snapshot:
        message = "database is locked"
        raise DatabaseError(message)

    monkeypatch.setattr(StateReader, "read", fail)
    reader = StateReader(1, "factordb")

    assert dashboard_module._read(database, reader, 0.0) == "database is locked"
    assert dashboard_module._read("no database", reader, 0.0) == "no database"


def test_the_dashboard_ends_once_the_process_that_started_it_has(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that the dashboard ends by itself once the run has ended without telling it to, even with no state."""
    monkeypatch.setattr("factortool.display.parent_ended", lambda: True, raising=True)
    messages: queue.Queue[JobList | LogLine | Stop] = queue.Queue()

    draw(
        cast("multiprocessing.Queue[JobList | LogLine | Stop]", cast("object", messages)),
        header=HEADER,
        database_path=tmp_path / "missing.db",
        session_id=1,
    )


def make_session(database: StateDatabase, session_id: int | None) -> Session:
    """Build a session of a factordb run on the database.

    Returns:
        Session: The session.
    """
    backend = cast("Backend", cast("object", Mock(assigns_work=False)))

    return Session(make_config(), make_model(), database, backend, Mock(), session_id=session_id)


def test_the_dashboard_is_shown_only_if_asked_for_and_standard_error_is_a_terminal(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, session_id: int
) -> None:
    """Test that the dashboard is shown only where asked for and it can be, with the run's header, or warned of.

    While it is shown, the session's jobs are fed to it, and once it closes, no longer.
    """
    shown: list[tuple[Header, int]] = []

    @contextlib.contextmanager
    def fake(header: Header, _path: Path, session: int, _level: object) -> Generator[Mock]:
        shown.append((header, session))
        yield Mock()

    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.dashboard", fake, raising=True)
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)
    monkeypatch.setattr("factortool.cli.main.dashboard_available", lambda: False, raising=True)
    session = make_session(database, session_id)

    with show_dashboard(parse_arguments([]), session) as jobs:
        assert jobs is None

    with show_dashboard(parse_arguments(["--dashboard"]), session) as jobs:
        assert jobs is None

    warning.assert_called_once()
    assert not shown

    monkeypatch.setattr("factortool.cli.main.dashboard_available", lambda: True, raising=True)

    with show_dashboard(parse_arguments(["--dashboard", "--continuous", "--max-digits", "90"]), session) as jobs:
        assert jobs is not None
        feed = jobs

    assert not feed._thread.is_alive()
    assert len(shown) == 1
    header, shown_session = shown[0]
    assert (header.backend, header.max_digits, header.continuous, header.cpus) == ("factordb", 90, True, 1)
    assert shown_session == session_id


def test_the_run_carries_on_with_the_log_alone_if_the_dashboards_process_cant_start(
    monkeypatch: pytest.MonkeyPatch, database: StateDatabase, session_id: int
) -> None:
    """Test that a dashboard whose process can't be started is warned of, and the run goes on.

    Raises:
        RuntimeError: As the run does, which the test expects.
    """

    def failing(*_args: object) -> contextlib.AbstractContextManager[None]:
        message = "no processes left"
        raise OSError(message)

    warning = Mock()
    monkeypatch.setattr("factortool.cli.main.dashboard", failing, raising=True)
    monkeypatch.setattr("factortool.cli.main.dashboard_available", lambda: True, raising=True)
    monkeypatch.setattr("factortool.cli.main.logger.warning", warning, raising=True)

    with show_dashboard(parse_arguments(["--dashboard"]), make_session(database, session_id)) as jobs:
        assert jobs is None

    warning.assert_called_once()

    # What the run raises is its own, not raised while handling the dashboard's failure.
    message = "the run failed"

    with (
        pytest.raises(RuntimeError, match=message) as raised,
        show_dashboard(parse_arguments(["--dashboard"]), make_session(database, session_id)),
    ):
        raise RuntimeError(message)

    assert raised.value.__context__ is None


def test_the_dashboards_process_starts_and_ends(database: StateDatabase, session_id: int) -> None:
    """Test that the dashboard's process starts, and ends once closed."""
    with dashboard_module.dashboard(HEADER, database.path, session_id, "WARNING") as board:
        started = board.alive

    assert started
    assert not board.alive


def test_each_part_is_rendered_again_only_once_what_it_shows_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a redraw renders again only the parts whose state or width changed, the rest as kept.

    The jobs' labels too are rendered once, and only their times drawn afresh.
    """
    made: list[str] = []

    def counting[**P, R](name: str, make: Callable[P, R]) -> Callable[P, R]:
        def made_once(*args: P.args, **kwargs: P.kwargs) -> R:
            made.append(name)
            return make(*args, **kwargs)

        return made_once

    monkeypatch.setattr(dashboard_module, "_methods", counting("_methods", dashboard_module._methods))
    monkeypatch.setattr(dashboard_module, "_splits", counting("_splits", dashboard_module._splits))
    monkeypatch.setattr(dashboard_module, "_log_pane", counting("_log_pane", dashboard_module._log_pane))

    monkeypatch.setattr(JobsTable, "_label", staticmethod(counting("label", JobsTable._label)))
    board = Board(HEADER)
    board.read(busy(), 1700.0)
    board.log("a line")
    first = plain(board.lines(console(), 1700.0))

    assert sorted(set(made)) == ["_log_pane", "_methods", "_splits", "label"]

    made.clear()
    later = plain(board.lines(console(), 1701.0))

    assert not made
    assert later != first

    board.log("another line")
    board.read(dataclasses.replace(busy(), methods=busy().methods[:1]), 1702.0)
    _ = board.lines(console(), 1702.0)

    assert sorted(made) == ["_log_pane", "_methods", "_methods"]

    made.clear()
    _ = board.lines(console(width=100), 1702.0)

    assert {"_log_pane", "_methods", "_splits", "label"} <= set(made)


def test_the_jobs_go_in_two_columns_only_where_one_would_leave_the_log_too_little() -> None:
    """Test that the jobs keep to one column while they fit, their composites whole, and go in two only where not.

    In two, the jobs on the first half of the CPUs go on the left, the others on the right, each in the order of its
    CPUs, each CPU free in its place, and each column keeps the most rows it has had. The columns change only as the
    terminal is resized, not as a job holding a long list of CPUs starts, and one too narrow for two keeps to one.
    """
    header = dataclasses.replace(HEADER, cpus=8)
    running = tuple(Job(f"ECM t{30 + x}", int(C95), (x,), 1650.0, 100.0) for x in (6, 0, 5, 1, 3))
    board = Board(header)
    board.read(Snapshot(), 1700.0)
    board.running = running
    short = plain(board.lines(console(178, 30), 1700.0)).splitlines()
    board.running = running[:1]
    fewer = plain(board.lines(console(178, 30), 1700.0)).splitlines()
    board.running = (*running, Job("CADO-NFS", int(C110), (2, 4, 7), 1650.0, None))
    spread = plain(board.lines(console(178, 30), 1700.0)).splitlines()
    tall = plain(board.lines(console(178, 60), 1700.0)).splitlines()
    narrow = Board(header)
    narrow.read(Snapshot(), 1700.0)
    narrow.running = running
    single = plain(narrow.lines(console(160, 30), 1700.0)).splitlines()

    # The right column starts past the left's half of the width and the gap between them.
    left, right = [x[:87] for x in short[2:7]], [x[91:] for x in short[2:7]]

    assert [x.split()[:2] for x in left] == [["CPU", "Job"], ["1", "ECM"], ["2", "ECM"], ["3", "free"], ["4", "ECM"]]
    assert "ECM t31" in left[2]
    assert [x.split()[:2] for x in right] == [["CPU", "Job"], ["5", "free"], ["6", "ECM"], ["7", "ECM"], ["8", "free"]]
    assert short[7].startswith("Numbers")
    assert fewer[7].startswith("Numbers")
    assert spread[2].count("CPU") == 2
    assert [x.split()[:2] for x in spread[3:7]] == [["1", "ECM"], ["2", "ECM"], ["3", "CADO-NFS"], ["4", "ECM"]]
    assert [x[91:].split()[:2] for x in spread[3:7]] == [["5", "\u21b3"], ["6", "ECM"], ["7", "ECM"], ["8", "\u21b3"]]
    assert tall[2].count("CPU") == 1
    assert [x.split()[0] for x in tall[3:11]] == [str(x) for x in range(1, 9)]
    assert any(C95 in x for x in tall)
    assert single[2].count("CPU") == 1
    assert [x.split()[:2] for x in single[3:11]] == [
        ["1", "ECM"],
        ["2", "ECM"],
        ["3", "free"],
        ["4", "ECM"],
        ["5", "free"],
        ["6", "ECM"],
        ["7", "ECM"],
        ["8", "free"],
    ]
