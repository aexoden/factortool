# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for what tune prints: the report on each size and the reasons a size isn't settled."""

from __future__ import annotations

import dataclasses
import itertools
import math

from typing import TYPE_CHECKING

import pytest

from factortool.costs import Step
from factortool.tune.planner import (
    Assessment,
    PlanNote,
    Setup,
    SizeSummary,
    Term,
    Unsettled,
    unsettled_reasons,
)
from factortool.tune.report import (
    SEE_BELOW,
    TIME_LIMIT_ADVICE,
    explain,
    explain_note,
    final_summary,
    format_cost,
    format_sizes,
    format_table,
    group_reasons,
    print_forecast,
    report,
    status,
)

from .helpers import flat

if TYPE_CHECKING:
    from collections.abc import Sequence

# A half-width in the log of about 20%.
WIDE = math.log1p(0.2)


def summary(
    digits: int,
    reasons: Sequence[Unsettled] = (),
    *,
    cost: float | None = 1.0,
    final_method: str = "siqs",
    production_threads: int = 1,
) -> SizeSummary:
    """Build a size's summary: by default SIQS on one thread, costing a second, known to 5% unless it has reasons.

    Returns:
        SizeSummary: The summary.
    """
    uncertainty = math.inf if reasons else 0.05

    return SizeSummary(digits, ("TF",), 0, final_method, 1, production_threads, cost, uncertainty, tuple(reasons))


def assessment(sizes: Sequence[SizeSummary], terms: Sequence[Term] = (), notes: Sequence[PlanNote] = ()) -> Assessment:
    """Build an assessment of some sizes, with what tuning measured near them as terms.

    Returns:
        Assessment: The assessment.
    """
    setup = Setup(min(x.digits for x in sizes), max(x.digits for x in sizes), frozenset({"tf", "siqs"}), 4)

    return Assessment(setup, tuple(terms), (), tuple(sizes), notes=tuple(notes))


def table(output: str) -> list[str]:
    """Give the lines of the report's table: its headings, then a row a size.

    Returns:
        list[str]: The lines.
    """
    lines = output.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("Digits"))
    rows = itertools.takewhile(lambda x: x[:1] in set(" 0123456789") and bool(x.strip()), lines[start + 1 :])

    return [lines[start], *rows]


def printed(capsys: pytest.CaptureFixture[str]) -> str:
    """Give what was printed, its lines joined.

    Returns:
        str: The text.
    """
    return flat(capsys.readouterr().out)


#
# Formatting
#


def test_sizes_are_collapsed_to_ranges() -> None:
    """Test that consecutive sizes are given as a range, in order, each once."""
    assert format_sizes([70, 57, 58, 59, 60, 61, 62, 62]) == "57\u201362, 70 digits"
    assert format_sizes([70]) == "70 digits"
    assert format_sizes([20, 21, 23], unit=False) == "20\u201321, 23"


def test_a_table_is_laid_out_in_full() -> None:
    """Test that a table's lines are never cut, its columns as wide as their contents."""
    rows = [["Digits", "Why"], ["60", "a long reason that doesn't fit"]]

    assert format_table(rows) == ["  Digits  Why", "      60  a long reason that doesn't fit"]


def test_a_tables_numbers_are_aligned_on_their_decimal_points() -> None:
    """Test that a column's numbers line up on their points, a whole number's after it, other cells at its end."""
    rows = [["Cost", "Run"], ["0.0126", "a"], ["11.4", "b"], ["12,300", "c"], ["built-in", "d"], ["-", "e"]]

    assert format_table(rows, "") == [
        "       Cost  Run",
        "     0.0126  a",
        "    11.4     b",
        "12,300       c",
        "   built-in  d",
        "          -  e",
    ]


def test_the_reports_costs_line_up_on_their_points_and_how_closely_known_on_its_edge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the report's costs align on their points, and its Known column, where it ends the table, right."""
    sizes = [summary(60, cost=0.0126), dataclasses.replace(summary(61, cost=11.4), uncertainty=0.1)]
    report(assessment(sizes), width=200)
    lines = table(capsys.readouterr().out)

    assert [x.index(".") for x in lines[1:]] == [lines[1].index(".")] * 2
    assert [x.rstrip()[-4:] for x in lines] == ["nown", " \u00b15%", "\u00b110%"]


def test_a_table_may_right_align_its_last_column() -> None:
    """Test that a table whose last column isn't text right-aligns it, as the others."""
    rows = [["Digits", "Known"], ["60", "\u00b18%"], ["61", "\u00b110%"]]

    assert format_table(rows, "", text_last=False) == ["Digits  Known", "    60    \u00b18%", "    61   \u00b110%"]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.00989, "0.00989"),
        (0.0000123, "0.0000123"),
        (0.5, "0.500"),
        (2.04, "2.04"),
        (2.0, "2.00"),
        (0.013, "0.0130"),
        (412.0, "412"),
        (999.5, "1,000"),
        (12345.0, "12,300"),
        (0.0, "0"),
    ],
)
def test_costs_are_given_to_three_significant_figures(seconds: float, expected: str) -> None:
    """Test that a cost is given to three significant figures, its zeros included, with no exponent however large."""
    assert format_cost(seconds) == expected


#
# The table
#


def test_a_settled_size_has_no_status() -> None:
    """Test that a size with no reasons has an empty status, and one with several gives the one that matters most."""
    reasons = [
        Unsettled("too_wide", "SIQS", WIDE),
        Unsettled("no_runs", "TF", effect="policy"),
        Unsettled("no_runs", "YAFU NFS", effect="unchosen"),
        Unsettled("time_limit", ""),
    ]

    assert not status(())
    assert status(reasons) == "TF not measured (+2)"
    assert status(reasons[:1]) == "SIQS ±20%"


def test_a_status_that_doesnt_fit_is_shortened_never_cut() -> None:
    """Test that a status too long for its room is given more shortly, then without the count, then as "see below"."""
    reasons = [Unsettled("no_runs", "CADO-NFS", effect="policy"), Unsettled("no_runs", "SIQS", effect="unchosen")]
    wide = [Unsettled("too_wide", "SIQS", math.log1p(2.45))]

    assert status(reasons, 30) == "CADO-NFS not measured (+1)"
    assert status(reasons, 21) == "no CADO-NFS runs (+1)"
    assert status(reasons, 17) == "no CADO-NFS runs"
    assert status(reasons, 12) == SEE_BELOW
    assert status(wide, 10) == "SIQS ±245%"
    assert status(wide, 9) == SEE_BELOW


def test_every_size_settled_says_only_that(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that where every size is settled, the table has no column for reasons, no legend, and no explanations."""
    report(assessment([summary(60), summary(61)]), width=200)
    output = capsys.readouterr().out
    lines = output.splitlines()
    rows = table(output)

    assert rows[0].split() == ["Digits", "Pretests", "ECM", "Final", "Thr", "Cost", "Known"]
    assert all(x.endswith("±5%") for x in rows[1:])
    assert "built-in" not in output
    assert "Final method: SIQS at 60\u201361 digits (1 thread)." in output
    assert lines[-1] == "Every size is settled."


def test_the_ecm_column_gives_the_levels_run(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a plan's ECM is given by the levels it runs, consecutive ones as a range, as it may skip some."""
    sizes = [
        summary(60),
        dataclasses.replace(summary(61), ecm_level=23, ecm_levels=(23,)),
        dataclasses.replace(summary(62), ecm_level=26, ecm_levels=(16, 17, 18, 23, 25, 26)),
    ]
    report(assessment(sizes), width=200)
    rows = table(capsys.readouterr().out)[1:]

    assert [x.split()[2] for x in rows[:2]] == ["-", "t23"]
    assert "t16\u2013t18, t23, t25\u2013t26" in rows[2]


def test_an_unsettled_size_has_a_short_status_and_an_explanation_below(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that an unsettled size's row gives its status in a few words, and its reason is explained below."""
    sizes = [summary(60), summary(61, [Unsettled("no_runs", "SIQS", effect="policy")], cost=None)]
    report(assessment(sizes), width=200)
    output = capsys.readouterr().out
    rows = table(output)[1:]

    assert rows[0].endswith("±5%")
    assert rows[1].endswith("built-in      ?  SIQS not measured")
    assert "built-in: factortool plans the size by its built-in policy" in output
    assert "1 size isn't settled (61 digits). Why, and what it means:" in flat(output)
    assert "- 61 digits: SIQS has no measured cost there, so factortool plans this size by its built-in" in flat(output)


def time_limited() -> Assessment:
    """Build an assessment like a time-limited tune's: a wide final method, then sizes lacking theirs.

    Returns:
        Assessment: The assessment.
    """
    stop = Unsettled("time_limit", "")
    wide = Unsettled("too_wide", "SIQS", math.log1p(2.45))
    yafu = Unsettled("no_runs", "YAFU NFS", effect="unchosen")
    cado = Unsettled("no_runs", "CADO-NFS", effect="policy")
    siqs = Unsettled("no_runs", "SIQS", effect="unchosen")

    return assessment(
        [
            summary(84, [wide, stop]),
            summary(85, [yafu, wide, stop]),
            *(
                summary(d, [cado, siqs, yafu, stop], cost=None, final_method="nfs_cado", production_threads=4)
                for d in (96, 97)
            ),
        ]
    )


@pytest.mark.parametrize("width", [80, 224])
def test_a_row_never_wraps_nor_is_cut(capsys: pytest.CaptureFixture[str], width: int) -> None:
    """Test that on a terminal the statuses fit its width whole, and the explanations are wrapped within it."""
    report(time_limited(), width=width)
    output = capsys.readouterr().out
    statuses = [x[len(table(output)[0]) - len("Not settled") :].strip() for x in table(output)[1:]]

    assert all(len(x) <= width for x in output.splitlines())
    assert all("\u2026" not in x for x in statuses)
    assert "SIQS ±245%" in statuses


def test_piped_output_isnt_fitted_to_a_width(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that where the output isn't a terminal, the statuses are given in full, however long the rows."""
    monkeypatch.setattr("sys.stdout.isatty", lambda: False, raising=False)
    report(time_limited())
    rows = table(capsys.readouterr().out)

    assert rows[-1].endswith("CADO-NFS not measured (+2)")


def test_a_tune_stopped_by_a_tool_failure_says_so_not_the_time_limit(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that tuning stopped as a tool failed names the failure, and doesn't blame or advise on the time limit."""
    sizes = [summary(61, [Unsettled("no_runs", "SIQS", effect="policy")], cost=None)]
    report(assessment(sizes), failure="YAFU has failed 3 times in a row", width=200)
    output = printed(capsys)

    assert "Tuning stopped early: YAFU has failed 3 times in a row. Fix that, then run tune again" in output
    assert TIME_LIMIT_ADVICE not in output
    assert "Run tune again to measure" not in output


def test_steps_left_out_alone_are_listed_as_left_out(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that where only steps --methods leaves out keep sizes from settling, the table and headline agree."""
    report(assessment([summary(60, [Unsettled("excluded", "Rho", effect="policy")])]), width=200)
    output = capsys.readouterr().out

    assert table(output)[0].endswith("Left out")
    assert "Not settled" not in output
    assert "Every size is settled, but for the steps --methods leaves out at 1 size" in flat(output)


#
# The explanations
#


def explained(reason: Unsettled, *sizes: int, timed_out: bool = False) -> str:
    """Explain a reason at some sizes, as the report does.

    Returns:
        str: The explanation.
    """
    extra = (Unsettled("time_limit", ""),) if timed_out else ()
    (group,) = group_reasons(dict.fromkeys(sizes or (60,), (reason, *extra)))

    return explain(group, 0.1)


def reason_id(value: object) -> str:
    """Name a test case of a reason by its kind, step, effect and detail.

    Returns:
        str: The name, empty for the expected words.
    """
    if not isinstance(value, Unsettled):
        return ""

    return f"{value.kind}-{value.step}-{value.effect}-{value.detail}-{value.eligible_from}-{value.spread}"


POLICY = "so factortool plans these sizes by its built-in policy instead of from measured costs."
PRECISION = "but its expected cost is known less closely than the ±10% asked for"
GIVEN_UP = "Running tune again tries again, but may not help"


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (Unsettled("no_runs", "SIQS", effect="policy"), ["SIQS has no measured cost there", POLICY, "Run tune again"]),
        (
            Unsettled("no_runs", "P-1", effect="policy"),
            ["so factortool's built-in policy, not measured costs, decides whether to run it there."],
        ),
        (
            Unsettled("no_runs", "YAFU NFS", effect="unchosen"),
            ["so factortool won't choose it there, even if", "explore_share above 0, it may run it now and then"],
        ),
        (
            Unsettled("no_runs", "ECM t30 (the next level)", effect="ecm_depth"),
            ["ECM t30, the next level beyond those planned has no measured cost there, so factortool stops ECM before"],
        ),
        (
            Unsettled("too_wide", "SIQS", WIDE),
            ["the cost of SIQS is known only to ±20%.", "The plan there is from measured costs,", PRECISION],
        ),
        (
            Unsettled("too_noisy", "SIQS", WIDE, spread=math.log1p(0.3)),
            [
                (
                    "the runs tuning made for SIQS didn't narrow its cost below ±20%, and tuning stopped making them; "
                    "its runs vary by ±30% from one number to the next."
                ),
                PRECISION,
                f"{GIVEN_UP}; otherwise accept it, or ask for less with --precision.",
            ],
        ),
        (
            Unsettled("unmeasurable", "ECM t25", detail="engines", effect="policy"),
            ["with other ECM engines than tuning's runs used", "Only factortool's own runs with those engines"],
        ),
        (
            Unsettled("unmeasurable", "SIQS", detail="given_up", effect="policy"),
            ["gave no usable measurement", POLICY, f"{GIVEN_UP}."],
        ),
        (
            Unsettled("unmeasurable", "SIQS"),
            ["no run tune can make near these sizes measures SIQS.", PRECISION],
        ),
        (
            Unsettled("always_split", "ECM t5", effect="policy"),
            ["nearly always find a factor and stop early", "decides whether to run it", "how these sizes behave"],
        ),
        (
            Unsettled("excluded", "P-1", effect="policy"),
            ["--methods leaves out P-1, which has no measured cost there", "Add pm1 to --methods to measure it."],
        ),
        (
            Unsettled("excluded", "SIQS"),
            ["SIQS is chosen there, but --methods leaves it out", "Add siqs to --methods"],
        ),
        (
            Unsettled("first_run_too_long", "CADO-NFS", seconds=3600.0, digits=120, effect="policy", eligible_from=100),
            [
                "its first run at 120 digits would take about 1h 00m",
                POLICY,
                "Tune smaller sizes first, from 100 digits",
            ],
        ),
        (
            Unsettled("first_run_too_long", "CADO-NFS", seconds=3600.0, digits=120, effect="policy", eligible_from=120),
            ["its first run at 120 digits would take about 1h 00m", POLICY, "A larger max_job_duration may let"],
        ),
        (
            Unsettled("cofactors", "Cofactors", digits=56, effect="policy"),
            ["a cofactor of up to 56 digits", POLICY, "Tune the sizes up to 56 digits first."],
        ),
    ],
    ids=reason_id,
)
def test_each_reason_says_what_is_wrong_what_it_means_and_what_to_do(reason: Unsettled, expected: list[str]) -> None:
    """Test that each kind of reason is explained in plain words, with its consequence and its remedy."""
    text = explained(reason, 57, 58, 59, 60)

    assert text.startswith("57\u201360 digits: ")
    assert all(x in text for x in expected), text
    assert "term" not in text
    assert "stall" not in text


def test_runs_variation_is_named_only_where_it_may_be_why() -> None:
    """Test that a cost given up on names its runs' variation only where it is comparable to how closely it is known."""
    noisy = explained(Unsettled("too_noisy", "SIQS", math.log1p(0.79), spread=math.log1p(0.11)))

    assert "didn't narrow its cost below ±79%" in noisy
    assert "vary" not in noisy


def test_a_plan_by_the_built_in_policy_isnt_said_to_be_from_measured_costs() -> None:
    """Test that a wide cost at a size the built-in policy plans says only how closely it is known."""
    reasons = (Unsettled("no_runs", "TF", effect="policy"), Unsettled("too_wide", "SIQS", WIDE))
    groups = group_reasons({60: reasons})
    text = explain(groups[1], 0.1)

    assert text.startswith("60 digits: the cost of SIQS is known only to ±20%.")
    assert "That leaves the expected cost there known less closely than the ±10% asked for." in text
    assert "from measured costs" not in text
    assert "plans this size by its built-in policy" in explained(Unsettled("no_runs", "SIQS", effect="policy"))


def test_the_time_limit_is_advised_on_once(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that where tuning stopped at its time limit, what to do is said once, not with each reason it lacks runs."""
    assert "Run tune again" not in explained(Unsettled("no_runs", "SIQS", effect="policy"), timed_out=True)

    sizes = [
        summary(60, [Unsettled("too_wide", "SIQS", WIDE), Unsettled("time_limit", "")]),
        summary(61, [Unsettled("no_runs", "TF", effect="policy"), Unsettled("time_limit", "")]),
    ]
    report(assessment(sizes), width=200)
    output = capsys.readouterr().out

    assert flat(output).count(TIME_LIMIT_ADVICE) == 1
    assert [x.split("  ")[-1] for x in table(output)[1:]] == ["SIQS ±20%", "TF not measured"]


def test_reasons_alike_at_the_same_sizes_share_a_sentence() -> None:
    """Test that steps lacking for the same reason at the same sizes are named together, ECM's levels joined."""
    reasons = {
        digits: (
            Unsettled("excluded", "Rho", effect="policy"),
            Unsettled("excluded", "P-1", effect="policy"),
            Unsettled("excluded", "ECM t2\u2013t21", effect="policy"),
        )
        for digits in (60, 61)
    }
    (group,) = group_reasons(reasons)

    assert explain(group, 0.1) == (
        "60\u201361 digits: --methods leaves out Rho, P-1 and ECM t2\u2013t21, which have no measured cost there, so "
        "factortool's built-in policy, not measured costs, decides whether to run them there. Add rho,pm1,ecm to "
        "--methods to measure them."
    )


def test_levels_of_ecm_that_differ_by_size_arent_overstated() -> None:
    """Test that levels of ECM differing between sizes are named by their range, and a size is counted once."""
    reasons = {
        81: (
            Unsettled("excluded", "ECM t2\u2013t5", effect="policy"),
            Unsettled("excluded", "ECM t15\u2013t16", effect="policy"),
        ),
        82: (Unsettled("excluded", "ECM t2\u2013t16", effect="policy"),),
    }
    (group,) = group_reasons(reasons)

    assert group.sizes == [81, 82]
    assert group.step == "some levels of ECM from t2 to t16, differing by size"

    (same,) = group_reasons({81: reasons[81]})

    assert same.step == "ECM t2\u2013t5, t15\u2013t16"


def test_the_next_levels_of_ecm_are_grouped_over_their_sizes() -> None:
    """Test that the next level of ECM, which differs by size, is one group over its sizes."""
    reasons = {d: (Unsettled("no_runs", f"ECM t{d - 43} (the next level)", effect="ecm_depth"),) for d in range(70, 74)}
    (group,) = group_reasons(reasons)

    assert explain(group, 0.1).startswith(
        "70\u201373 digits: the next level of ECM beyond those planned (t27 to t30, by size) has no measured cost "
        "there, so factortool stops ECM before it there"
    )


def test_reasons_are_grouped_over_their_sizes() -> None:
    """Test that a reason at several sizes is explained once, with the sizes collapsed to ranges and its widths."""
    reasons = {d: (Unsettled("too_wide", "SIQS", math.log1p(0.1 * (d - 55))),) for d in (57, 58, 59, 62, 70)}
    (group,) = group_reasons(reasons)

    assert explain(group, 0.1).startswith("57\u201359, 62, 70 digits: the cost of SIQS is known only to ±20\u2013150%.")


def test_notes_say_what_is_left_unmeasured() -> None:
    """Test that a note says what tune leaves unmeasured, what that means, and what to do."""
    first = explain_note(PlanNote("first_run_too_long", "CADO-NFS", 120, seconds=2160.0, eligible_from=95))
    lowest = explain_note(PlanNote("first_run_too_long", "CADO-NFS", 120, seconds=2160.0, eligible_from=120))
    growth = explain_note(PlanNote("growth_run_too_long", "CADO-NFS", 110, seconds=7200.0, measured=95))
    above = explain_note(PlanNote("above_range", "CADO-NFS", 130, measured=130))

    assert "its first run, at 120 digits, would take about 36m 00s" in first
    assert "Tune smaller sizes first, from 95 digits" in first
    assert "Tune smaller sizes" not in lowest
    assert "max_job_duration" in lowest
    assert "measured only at 95 digits" in growth
    assert "assumed rate of growth" in growth
    assert "Tune up to 130 digits" in above


def test_a_note_the_reasons_explain_isnt_repeated(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that a final method whose first run is too long is explained by its sizes' reasons, not again in a note."""
    reason = Unsettled("first_run_too_long", "CADO-NFS", seconds=2160.0, digits=120, effect="policy")
    note = PlanNote("first_run_too_long", "CADO-NFS", 120, seconds=2160.0)
    report(assessment([summary(120, [reason], cost=None)], notes=(note,)), width=200)

    assert printed(capsys).count("would take about 36m 00s") == 1


def test_the_forecast_explains_its_notes(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the forecast gives the notes in the report's words."""
    note = PlanNote("first_run_too_long", "CADO-NFS", 120, seconds=2160.0)
    print_forecast(assessment([summary(120)], notes=(note,)), 2, None, width=200)
    output = printed(capsys)

    assert "No runs are needed." in output
    assert "its first run, at 120 digits, would take about 36m 00s" in output


#
# The summary of the result
#


def test_the_final_method_is_summarized_by_ranges_of_sizes() -> None:
    """Test that the summary gives each final method's sizes and threads, naming a method once while it lasts."""
    sizes = [
        *(summary(d) for d in range(20, 95)),
        *(summary(d, final_method="nfs_cado") for d in range(95, 111)),
        *(summary(d, final_method="nfs_cado", production_threads=2) for d in range(111, 121)),
    ]

    assert final_summary(sizes) == (
        "Final method: SIQS at 20\u201394 digits (1 thread), CADO-NFS at 95\u2013110 (1 thread), "
        "111\u2013120 (2 threads)."
    )


#
# Costs given up on
#


def test_a_cost_given_up_on_is_a_reason_only_where_it_keeps_its_size_unsettled() -> None:
    """Test that a term given up on is a reason at an unsettled size where it is too wide, and not at a settled one."""
    term = Term(60, Step("siqs"), "SIQS", 0.8, 0.5, 5.0, known=True, cost=1.0, role="final")
    narrow = dataclasses.replace(term, half_width=0.05)
    blocked = {(60, "SIQS")}
    unsettled = summary(60, [Unsettled("too_wide", "SIQS", 0.5)])

    (reason,) = unsettled_reasons(assessment([unsettled], [term]), blocked)[60]

    assert reason.kind == "too_noisy"
    assert not unsettled_reasons(assessment([summary(60)], [narrow]), blocked)
    assert not unsettled_reasons(assessment([summary(60)], [term]), blocked)
