# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[print] (print() used for output)
"""What tune prints: the report on each size at its end, and the forecast of --plan.

The planner gives why a size isn't settled as structured reasons (planner.Unsettled) and what it leaves unmeasured as
notes (planner.PlanNote); the wording is here. The table's last column holds one short status a size, fitted to the
terminal so that a row never wraps, and the reasons are explained below it, grouped, each saying what keeps the sizes
from settling, what that means for factortool's plan there, and what to do about it, if anything.
"""

from __future__ import annotations

import math
import re
import shutil
import sys
import textwrap

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

from factortool.constants import METHOD_NAMES
from factortool.tune.planner import (
    FINAL_METHODS,
    Assessment,
    CheckResult,
    PlanNote,
    SizeSummary,
    Unsettled,
    UnsettledEffect,
    UnsettledKind,
    collapse_levels,
    forecast_time,
    simulate,
    unsettled_reasons,
)
from factortool.util import format_count, format_duration, pluralize

# The widest a paragraph below a table is wrapped to, however wide the terminal, to keep it readable.
MAX_TEXT_WIDTH = 100

# The order reasons are given in, by what they do to the plan: the built-in policy deciding first.
EFFECT_ORDER: dict[UnsettledEffect, int] = {"policy": 0, "unchosen": 1, "ecm_depth": 2, "precision": 3}

# The suffix the planner gives the next level of ECM beyond those a size's plan runs.
NEXT_LEVEL = " (the next level)"

# The status of a size whose reasons don't fit the table at all.
SEE_BELOW = "see below"

# What a check of ECM's estimate is, said below a forecast that lists one.
CHECK_NOTE = (
    "check: a run of a level of ECM as factortool makes it, all its curves or, where it divides them, the first part, "
    "made once tuning's batches of a few curves have estimated it, to check that estimate. It settles nothing."
)


def terminal_width() -> int | None:
    """Give the terminal's width, or None where the output isn't a terminal, so that nothing is fitted to a width.

    Returns:
        int | None: The width, in columns.
    """
    if not sys.stdout.isatty():
        return None

    return shutil.get_terminal_size((80, 24)).columns


def format_table(rows: Sequence[Sequence[str]], indent: str = "  ", *, text_last: bool = True) -> list[str]:
    """Lay out a table in columns as wide as their contents, the last left-aligned if text and the others right-aligned.

    The numbers in a right-aligned column are aligned on their decimal points, a whole number's being after its last
    digit, and the column's other cells, such as its heading, to its right edge.

    Args:
        rows: The rows, the first being the headings.
        indent: What each line starts with.
        text_last: Whether the last column is text, left-aligned, rather than right-aligned as the others.

    Returns:
        list[str]: The lines of the table.
    """
    # The column left-aligned, if any.
    left = len(rows[0]) - 1 if text_last else None
    columns = [[row[i] for row in rows] for i in range(len(rows[0]))]
    columns = [x if i == left else _align_points(x) for i, x in enumerate(columns)]
    rows = [list(x) for x in zip(*columns, strict=True)]
    widths = [max(len(x) for x in column) for column in columns]

    return [
        (
            indent
            + "  ".join(
                x.ljust(w) if i == left else x.rjust(w) for i, (x, w) in enumerate(zip(row, widths, strict=True))
            )
        ).rstrip()
        for row in rows
    ]


# A number as a table gives one: digits, perhaps grouped by commas, and perhaps a decimal point and more digits.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _align_points(cells: Sequence[str]) -> list[str]:
    """Pad the numbers among a column's cells on the right so that, right-aligned, their decimal points line up.

    Returns:
        list[str]: The cells, the numbers padded.
    """

    def fraction(cell: str) -> int:
        return len(cell) - cell.index(".") if "." in cell else 0

    numbers = [x for x in cells if _NUMBER.fullmatch(x)]
    places = max((fraction(x) for x in numbers), default=0)

    return [x + " " * (places - fraction(x)) if _NUMBER.fullmatch(x) else x for x in cells]


def format_sizes(sizes: Iterable[int], *, unit: bool = True) -> str:
    """Give sizes as ranges of consecutive ones, "57-62, 70 digits" (with an en dash).

    Args:
        sizes: The sizes.
        unit: Whether to end with "digits", or "digit" for one size.

    Returns:
        str: The sizes.
    """
    ranges: list[list[int]] = []

    for digits in sorted(set(sizes)):
        if ranges and digits == ranges[-1][-1] + 1:
            ranges[-1].append(digits)
        else:
            ranges.append([digits])

    text = ", ".join(str(x[0]) if len(x) == 1 else f"{x[0]}\u2013{x[-1]}" for x in ranges)

    return f"{text} digits" if unit else text


def format_cost(seconds: float) -> str:
    """Give a cost in seconds of a CPU to three significant figures, its zeros included, never with an exponent.

    Returns:
        str: The cost, "0.00989", "2.00", "412" or "12,300".
    """
    if seconds <= 0:
        return "0"

    rounded = round(seconds, 2 - math.floor(math.log10(seconds)))
    places = max(0, 2 - math.floor(math.log10(rounded)))

    return f"{rounded:,.{places}f}"


def format_width(half_width: float) -> str:
    """Give the half-width of an interval in the log as a percentage, "±18%".

    Returns:
        str: The percentage.
    """
    return f"±{math.expm1(half_width):.0%}"


def format_uncertainty(summary: SizeSummary) -> str:
    """Format how closely a size's expected cost is known, for the report.

    Returns:
        str: The interval as a percentage, or "?" where a step has no runs near the size.
    """
    if math.isinf(summary.uncertainty):
        return "?"

    return f"±{summary.uncertainty * 100:.0f}%"


def format_threads(summary: SizeSummary) -> str:
    """Format the threads a size's final method is measured on, and production's where it gives it more.

    Returns:
        str: The threads.
    """
    if summary.production_threads > summary.threads:
        return f"{summary.threads} ({summary.production_threads})"

    return str(summary.threads)


def threads_note(assessment: Assessment, *, table: bool = True) -> str | None:
    """Say where production would run a final method on more threads than tuning measured it on, if anywhere.

    Args:
        assessment: The assessment.
        table: Whether the note follows the report's table, which gives production's threads in brackets.

    Returns:
        str | None: The note, or None if nowhere.
    """
    more = [x.digits for x in assessment.sizes if x.production_threads > x.threads]

    if not more:
        return None

    brackets = " (given in brackets)" if table else ""

    return (
        f"At {format_sizes(more)}, factortool would run the final method on more threads{brackets} than tuning's "
        f"{format_count(assessment.setup.cpus, 'CPU')}: its cost is measured on tuning's, and beyond them it is "
        "taken to scale as it does on them, which isn't measured."
    )


def step_name(label: str) -> str:
    """Give the name of the step a reason or term is about, without the planner's note that it is the next level.

    Returns:
        str: The name.
    """
    return label.removesuffix(NEXT_LEVEL)


def method_option(label: str) -> str:
    """Give the --methods value that tunes the step a label names, "pm1" for P-1 and "ecm" for any level of ECM.

    Returns:
        str: The value.
    """
    if "ECM" in label:
        return "ecm"

    return next((key for key, name in METHOD_NAMES.items() if name == label), label)


def ranked(reasons: Iterable[Unsettled]) -> list[Unsettled]:
    """Order a size's reasons by what they do to the plan, the built-in policy deciding first.

    The time limit is left out: it is why runs are lacking, which the reasons it goes with say (explain).

    Returns:
        list[Unsettled]: The reasons.
    """
    return sorted((x for x in reasons if x.kind != "time_limit"), key=lambda x: EFFECT_ORDER[x.effect])


def short_reasons(reason: Unsettled) -> tuple[str, str]:
    """Describe a reason in a few words for the table, and in fewer where those don't fit.

    Returns:
        tuple[str, str]: The descriptions.
    """
    step = step_name(reason.step)
    width = format_width(reason.half_width or 0.0)
    texts: dict[UnsettledKind, tuple[str, str]] = {
        "no_runs": (f"{step} not measured", f"no {step} runs"),
        "too_wide": (f"{step} {width}", f"{step} {width}"),
        "too_noisy": (f"{step} {width}, noisy", f"{step} {width}"),
        "unmeasurable": (f"{step} can't be measured", f"{step} unmeasurable"),
        "always_split": (f"{step} can't be measured", f"{step} unmeasurable"),
        "excluded": (f"{step} not tuned", f"{step} not tuned"),
        "first_run_too_long": (f"{step} too slow to start", f"{step} too slow"),
        "cofactors": (f"cofactors ≤{reason.digits} not tuned", f"cofactors ≤{reason.digits}"),
        "time_limit": ("time limit", "time limit"),
    }

    return texts[reason.kind]


def status(reasons: Iterable[Unsettled], room: int | None = None) -> str:
    """Give a size's status for the table: the reason that matters most, and how many more there are.

    Where it doesn't fit the room, it is given more shortly, then without the count of the others, and failing those,
    as SEE_BELOW, so that nothing is cut short, least of all a number.

    Args:
        reasons: The size's reasons.
        room: The columns the status may take, or None for any.

    Returns:
        str: The status, empty for a settled size.
    """
    if not (reasons := ranked(reasons)):
        return ""

    full, short = short_reasons(reasons[0])
    more = f" (+{len(reasons) - 1})" if len(reasons) > 1 else ""
    candidates = [full + more, short + more, short]

    return next((x for x in candidates if room is None or len(x) <= room), SEE_BELOW)


@dataclass
class ReasonGroup:
    """The sizes one reason keeps from settling: the same kind, step, effect and detail, and its numbers at each.

    Groups of reasons about different steps whose words don't depend on the step's numbers, at the same sizes, are
    joined into one (joined), so that one sentence names the steps together.
    """

    reason: Unsettled
    sizes: list[int] = field(default_factory=list[int])
    widths: list[float] = field(default_factory=list[float])
    spreads: list[float] = field(default_factory=list[float])
    digits: int = 0

    # Whether tuning stopped before making the runs the group's sizes need: at its time limit at any of them, or as a
    # tool failed, which is said once (TIME_LIMIT_ADVICE, failure).
    stopped: bool = False

    # Whether the plan at each of its sizes is from measured costs, no reason there having the built-in policy decide.
    measured: bool = True

    # The levels of ECM of a reason about levels, each size's, as their labels differ from size to size.
    levels: list[frozenset[int]] = field(default_factory=list[frozenset[int]])

    joined: list[ReasonGroup] = field(default_factory=list["ReasonGroup"])

    @property
    def next_level(self) -> bool:
        """Whether the group is about the next level of ECM beyond those planned."""
        return self.reason.step.endswith(NEXT_LEVEL)

    @property
    def name(self) -> str:
        """The name of the step the group's own reason is about, or of the levels of ECM.

        Levels of ECM that differ between the group's sizes are named by the range they lie in, which claims no level
        at a size that isn't there.
        """
        if not self.levels:
            return step_name(self.reason.step)

        every = set[int]().union(*self.levels)
        low, high = min(every), max(every)

        if self.next_level:
            if low == high:
                return f"ECM t{low}, the next level beyond those planned"

            return f"the next level of ECM beyond those planned (t{low} to t{high}, by size)"

        if len(set(self.levels)) > 1:
            return f"some levels of ECM from t{low} to t{high}, differing by size"

        labels = collapse_levels(f"ECM t{x}" for x in sorted(every))

        return ", ".join(x if not i else x.removeprefix("ECM ") for i, x in enumerate(labels))

    @property
    def names(self) -> list[str]:
        """The names of the steps of the group and those joined to it."""
        return [self.name, *(x.name for x in self.joined)]

    @property
    def step(self) -> str:
        """The steps the group is about, named together, "TF, Rho and P-1"."""
        names = self.names

        return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"

    @property
    def plural(self) -> bool:
        """Whether the group is about several steps."""
        if len(self.names) > 1:
            return True

        return not self.next_level and (len(set(self.levels)) > 1 or any(x in self.name for x in ("\u2013", ",")))

    @property
    def options(self) -> str:
        """The --methods values that tune the group's steps."""
        return ",".join(dict.fromkeys(method_option(x) for x in self.names))

    @property
    def final(self) -> bool:
        """Whether a final method is among the group's steps, or it is about cofactors, which lack one."""
        return self.reason.kind == "cofactors" or any(method_option(x) in FINAL_METHODS for x in self.names)

    @property
    def these(self) -> str:
        """The group's sizes, referred to: "this size" or "these sizes"."""
        return "this size" if len(self.sizes) == 1 else "these sizes"


# The kinds of reason whose words name the step but none of its numbers, so that steps may share a sentence.
JOINABLE: frozenset[UnsettledKind] = frozenset({"no_runs", "excluded", "unmeasurable", "always_split"})


def group_reasons(reasons: Mapping[int, Sequence[Unsettled]], *, failed: bool = False) -> list[ReasonGroup]:
    """Group the sizes' reasons by kind, step, effect and detail, in order of effect, then of their smallest size.

    The levels of ECM a size's plan runs are grouped as one step, as are the next levels beyond them. A group has
    stopped if tuning stopped at its time limit at any of its sizes, or failed. Groups of a kind in JOINABLE that differ
    only in their step, at the same sizes, are joined into one.

    Args:
        reasons: The reasons, by size.
        failed: Whether tuning stopped as a tool failed.

    Returns:
        list[ReasonGroup]: The groups.
    """
    groups: dict[tuple[str, str, str, str | None], ReasonGroup] = {}

    for digits, size in sorted(reasons.items()):
        stopped = failed or any(x.kind == "time_limit" for x in size)
        policy = any(x.effect == "policy" for x in size)
        levels: dict[tuple[str, str, str, str | None], set[int]] = {}

        for reason in ranked(size):
            step = reason.step
            ecm = _levels(step)
            kind = ("ECM next" if step.endswith(NEXT_LEVEL) else "ECM") if ecm else step
            key = (reason.kind, kind, reason.effect, reason.detail)
            group = groups.setdefault(key, ReasonGroup(reason))
            group.stopped |= stopped
            group.measured &= not policy
            group.digits = max(group.digits, reason.digits or 0)

            if ecm:
                levels.setdefault(key, set()).update(ecm)

            if not group.sizes or group.sizes[-1] != digits:
                group.sizes.append(digits)

            if reason.half_width is not None:
                group.widths.append(reason.half_width)

            if reason.spread is not None:
                group.spreads.append(reason.spread)

        for grouped, size_levels in levels.items():
            groups[grouped].levels.append(frozenset(size_levels))

    joined: dict[tuple[object, ...], ReasonGroup] = {}
    result: list[ReasonGroup] = []

    for group in groups.values():
        reason = group.reason
        alike = (reason.kind, reason.effect, reason.detail, tuple(group.sizes), group.stopped, group.next_level)

        if reason.kind in JOINABLE and (first := joined.get(alike)) is not None:
            first.joined.append(group)
            continue

        joined[alike] = group
        result.append(group)

    return sorted(result, key=lambda x: (EFFECT_ORDER[x.reason.effect], x.sizes[0]))


def _levels(label: str) -> set[int]:
    """Give the levels of ECM a label names, as "ECM t2", "ECM t2-t5" or "ECM t30 (the next level)", or none.

    Returns:
        set[int]: The levels.
    """
    label = label.removesuffix(NEXT_LEVEL)

    if not label.startswith("ECM t"):
        return set()

    low, _, high = label.removeprefix("ECM t").partition("\u2013t")

    if not low.isdigit() or not (high or low).isdigit():
        return set()

    return set(range(int(low), int(high or low) + 1))


def _span(widths: Sequence[float]) -> str:
    """Give the range of some half-widths in the log as percentages, "±18%" or "±18-40%" (with an en dash).

    Returns:
        str: The range.
    """
    low, high = format_width(min(widths)), format_width(max(widths))

    return low if low == high else f"{low.removesuffix('%')}\u2013{high.removeprefix('±')}"


# What to do where tuning stopped at its time limit before making the runs some sizes need, said once after the reasons.
TIME_LIMIT_ADVICE = (
    "Tuning stopped at its time limit before making all the runs these sizes need: run tune again to carry on "
    "from the runs made, or with a longer --time-limit."
)


def _problem(group: ReasonGroup) -> str:  # ruff: ignore[too-many-return-statements] (One a kind)
    """Say what keeps a group's sizes from settling, in terms of what tune did or can do.

    Returns:
        str: The clause.
    """
    reason = group.reason
    step = group.step
    has = "have" if group.plural else "has"

    match reason.kind:
        case "no_runs" | "time_limit":
            return f"{step} {has} no measured cost there"
        case "too_wide":
            return f"the cost of {step} is known only to {_span(group.widths)}"
        case "too_noisy":
            text = (
                f"the runs tuning made for {step} didn't narrow its cost below {_span(group.widths)}, and tuning "
                "stopped making them"
            )

            # The runs' own variation is said only where it may be why, being comparable to how closely it is known.
            if group.spreads and max(group.spreads) >= max(group.widths) / 2:
                text += f"; its runs vary by {_span(group.spreads)} from one number to the next"

            return text
        case "unmeasurable":
            return _unmeasurable(group)
        case "always_split":
            its = "their" if group.plural else "its"
            return f"runs of {step} there nearly always find a factor and stop early, leaving {its} cost unmeasured"
        case "excluded":
            return f"--methods leaves out {step}, which {has} no measured cost there"
        case "first_run_too_long":
            duration = format_duration(reason.seconds or 0.0)
            at = f" at {reason.digits} digits" if reason.digits else ""
            return f"{step} has no runs, and its first run{at} would take about {duration}, too long for tune to make"
        case "cofactors":
            return (
                f"a factor found there can leave a cofactor of up to {group.digits} digits, a size where no final "
                "method has a measured cost"
            )


def _unmeasurable(group: ReasonGroup) -> str:
    """Say why no run tuning may make measures a group's steps at its sizes.

    Returns:
        str: The clause.
    """
    step = group.step

    match group.reason.detail:
        case "engines":
            return f"factortool plans {step} with other ECM engines than tuning's runs used"
        case "model":
            return f"tuning's runs give {step} an estimate there, but not one factortool can use"
        case "given_up":
            return (
                f"the runs tuning made for {step} there gave no usable measurement (they found the factor and stopped "
                "early, or failed), and tuning stopped making them"
            )
        case None:
            return f"no run tune can make near {group.these} measures {step}"


def _consequence(group: ReasonGroup, precision: float) -> str:
    """Say what a reason does to factortool's plan at its sizes.

    Returns:
        str: A clause beginning "so", to follow the problem, or where the plan is from measured costs, a sentence.
    """
    it = "them" if group.plural else "it"

    match group.reason.effect:
        case "policy":
            if group.final:
                return f"so factortool plans {group.these} by its built-in policy instead of from measured costs"

            return f"so factortool's built-in policy, not measured costs, decides whether to run {it} there"
        case "unchosen":
            would = "they would" if group.plural else "it would"
            return (
                f"so factortool won't choose {it} there, even if {would} be cheaper than the method it chooses (with "
                f"explore_share above 0, it may run {it} now and then to measure {it})"
            )
        case "ecm_depth":
            return f"so factortool stops ECM before {it} there, without knowing whether running {it} would pay off"
        case "precision":
            if not group.measured:
                return f"That leaves the expected cost there known less closely than the ±{precision:.0%} asked for."

            return (
                f"The plan there is from measured costs, but its expected cost is known less closely than the "
                f"±{precision:.0%} asked for, so where two choices cost about the same, it may not pick the cheaper."
            )


# What to do about a cost tuning gave up on, as the runs made for it didn't narrow it: the guard forgets at the end of
# a session, so running tune again tries again.
GIVEN_UP_ADVICE = "Running tune again tries again, but may not help"


def _remedy(group: ReasonGroup) -> str:  # ruff: ignore[too-many-return-statements] (One a kind)
    """Say what to do about a reason, if anything.

    Returns:
        str: The sentence, or nothing where nothing is certain to help, or tuning stopped before making the runs, which
            is said once (TIME_LIMIT_ADVICE, failure).
    """
    reason = group.reason
    it = "them" if group.plural else "it"

    match reason.kind:
        case "no_runs" | "too_wide" | "time_limit":
            return "" if group.stopped else f"Run tune again to measure {it}."
        case "too_noisy":
            return f"{GIVEN_UP_ADVICE}; otherwise accept it, or ask for less with --precision."
        case "unmeasurable":
            if reason.detail == "engines":
                return f"Only factortool's own runs with those engines can measure {it}."

            return f"{GIVEN_UP_ADVICE}." if reason.detail == "given_up" else ""
        case "always_split":
            return "There is nothing to do: it is how these sizes behave."
        case "excluded":
            return f"Add {group.options} to --methods to measure {it}."
        case "first_run_too_long":
            return _first_run_advice(reason.digits, reason.eligible_from)
        case "cofactors":
            return f"Tune the sizes up to {group.digits} digits first."


def _first_run_advice(digits: int | None, eligible_from: int | None) -> str:
    """Say what would let tune make a final method's first run, too long at the smallest size it is eligible in range.

    Where the method is eligible below that size, its first run there is shorter. Otherwise nothing in tune's range
    would shorten it: only a longer job limit, which production's job sizing uses too, may let tune make it.

    Returns:
        str: The advice.
    """
    if digits is not None and eligible_from is not None and eligible_from < digits:
        return (
            f"Tune smaller sizes first, from {eligible_from} digits, where it becomes eligible and its first run is "
            "shorter."
        )

    return (
        "A larger max_job_duration may let tune make it, though factortool then also gives its final methods fewer "
        "threads."
    )


def explain(group: ReasonGroup, precision: float) -> str:
    """Explain a group of reasons in a sentence or two: what keeps its sizes from settling, what it means, what to do.

    Args:
        group: The group.
        precision: The precision asked for, as a share of the cost.

    Returns:
        str: The explanation, beginning with the sizes.
    """
    reason = group.reason
    where = format_sizes(group.sizes)

    if reason.kind == "excluded" and reason.effect == "precision":
        return (
            f"{where}: {group.step} is chosen there, but --methods leaves it out, so this tune doesn't check its cost: "
            f"the plan rests on what earlier runs measured. {_remedy(group)}"
        )

    consequence = _consequence(group, precision)

    if reason.effect == "precision":
        text = f"{where}: {_problem(group)}. {consequence}"
    else:
        text = f"{where}: {_problem(group)}, {consequence}."

    return f"{text} {_remedy(group)}".rstrip()


def explain_note(note: PlanNote) -> str:
    """Explain a note of what tuning leaves unmeasured.

    Returns:
        str: The explanation.
    """
    duration = format_duration(note.seconds or 0.0)

    match note.kind:
        case "first_run_too_long":
            return (
                f"{note.step} isn't measured: its first run, at {note.digits} digits, would take about {duration}, too "
                f"long for tune to make, so factortool can't weigh {note.step} against the final methods it has costs "
                f"for. {_first_run_advice(note.digits, note.eligible_from)}"
            )
        case "growth_run_too_long":
            return (
                f"{note.step} is measured only at {note.measured} digits, and the run at {note.digits} digits that "
                f"would show how its cost grows would take about {duration}, so its cost at other sizes is projected "
                "at an assumed rate of growth."
            )
        case "above_range":
            return (
                f"{note.step} is measured only at {note.measured} digits, above this range, so its cost here is "
                f"projected at an assumed rate of growth. Tune up to {note.measured} digits to measure how it grows."
            )


def explain_unrun(methods: Sequence[str]) -> str:
    """Explain the final methods tuning leaves out that have no runs where they are eligible.

    Returns:
        str: The explanation.
    """
    names = " and ".join(METHOD_NAMES[x] for x in methods)
    them = pluralize(len(methods), "it", "them")
    have = pluralize(len(methods), "has", "have")

    return (
        f"{names} {have} no runs and --methods leaves {them} out, so factortool can't weigh {them} against the final "
        f"methods it has costs for, where {them} {'is' if len(methods) == 1 else 'are'} eligible. Add "
        f"{','.join(methods)} to --methods to measure {them}."
    )


def final_summary(sizes: Sequence[SizeSummary]) -> str:
    """Summarize the final method chosen and the threads factortool gives it, by ranges of sizes.

    Returns:
        str: The summary, "Final method: SIQS at 20-94 digits (1 thread), CADO-NFS at 95-110 (2 threads)".
    """
    runs: list[tuple[str, int, list[int]]] = []

    for size in sorted(sizes, key=lambda x: x.digits):
        method, threads = size.final_method, size.production_threads

        if runs and runs[-1][:2] == (method, threads) and runs[-1][2][-1] == size.digits - 1:
            runs[-1][2].append(size.digits)
        else:
            runs.append((method, threads, [size.digits]))

    parts: list[str] = []

    for i, (method, threads, digits) in enumerate(runs):
        name = "" if i and runs[i - 1][0] == method else f"{METHOD_NAMES[method]} at "
        parts.append(f"{name}{format_sizes(digits, unit=not i)} ({format_count(threads, 'thread')})")

    return "Final method: " + ", ".join(parts) + "."


def _paragraph(text: str, width: int | None, *, bullet: bool = False) -> str:
    """Wrap a paragraph to the width, at most MAX_TEXT_WIDTH, as a list item if a bullet.

    Returns:
        str: The paragraph.
    """
    width = max(min(width or MAX_TEXT_WIDTH, MAX_TEXT_WIDTH), 40)

    if bullet:
        return textwrap.fill(text, width, initial_indent="  - ", subsequent_indent="    ", break_on_hyphens=False)

    return textwrap.fill(text, width, break_on_hyphens=False)


def report(
    assessment: Assessment | None,
    blocked: Collection[tuple[int, str]] = (),
    *,
    timed_out: bool = False,
    failure: str | None = None,
    width: int | None = None,
) -> None:
    """Print, for each size, the plan for a fresh composite and its expected cost, then what keeps any from settling.

    Args:
        assessment: The assessment, if any was made.
        blocked: The terms given up on, by size and label, as runs didn't narrow them (StallGuard).
        timed_out: Whether tuning stopped at its time limit.
        failure: Why tuning stopped as a tool failed, if it did.
        width: The width to fit the table's statuses and wrap the text to, by default the terminal's, and where the
            output isn't a terminal, none (the text wrapped to MAX_TEXT_WIDTH).
    """
    if assessment is None:
        return

    width = width or terminal_width()
    precision = assessment.setup.precision
    reasons = unsettled_reasons(assessment, blocked, timed_out=timed_out)
    headings = ["Digits", "Pretests", "ECM", "Final", "Thr", "Cost", "Known"]
    rows = [
        [
            str(x.digits),
            ", ".join(x.pretests) or "-",
            _ecm_levels(x),
            METHOD_NAMES[x.final_method],
            format_threads(x),
            "built-in" if x.cost is None else format_cost(x.cost),
            format_uncertainty(x),
        ]
        for x in assessment.sizes
    ]

    if reasons:
        # The status takes what the other columns leave of the width.
        room = None if width is None else width - len(format_table([headings, *rows], "")[0]) - 2
        headings.append("Left out" if _excluded_only(reasons) else "Not settled")

        for row, size in zip(rows, assessment.sizes, strict=True):
            row.append(status(reasons.get(size.digits, ()), None if room is None else max(room, len(SEE_BELOW))))

    print(
        _paragraph(
            "The plan for a fresh composite of each size: the pretests it runs, the highest level of ECM, the final "
            "method and its threads (Thr), the expected cost in seconds of a CPU, and how closely that is known (95% "
            f"interval, ±{precision:.0%} asked for).",
            width,
        )
    )

    for line in format_table([headings, *rows], "", text_last=bool(reasons)):
        print(line)

    if any(x.cost is None for x in assessment.sizes):
        print(_paragraph("built-in: factortool plans the size by its built-in policy, as explained below.", width))

    if (note := threads_note(assessment)) is not None:
        print(_paragraph(note, width))

    print()
    print(_paragraph(final_summary(assessment.sizes), width))
    _print_unsettled(assessment, reasons, failure, width)


def _ecm_levels(summary: SizeSummary) -> str:
    """Name the levels of ECM a size's plan runs, consecutive ones as a range, as it may skip some.

    A summary that doesn't list them gives its highest level alone.

    Returns:
        str: The levels, or "-" for none.
    """
    if not summary.ecm_level:
        return "-"

    levels = summary.ecm_levels or (summary.ecm_level,)
    ranges: list[list[int]] = []

    for level in levels:
        if ranges and level == ranges[-1][-1] + 1:
            ranges[-1].append(level)
        else:
            ranges.append([level])

    return ", ".join(f"t{x[0]}" if len(x) == 1 else f"t{x[0]}\u2013t{x[-1]}" for x in ranges)


def _excluded_only(reasons: Mapping[int, Sequence[Unsettled]]) -> bool:
    """Whether only steps --methods leaves out keep the sizes from settling.

    Returns:
        bool: True if so.
    """
    return all(r.kind == "excluded" for x in reasons.values() for r in x)


def _print_unsettled(
    assessment: Assessment, reasons: Mapping[int, Sequence[Unsettled]], failure: str | None, width: int | None
) -> None:
    """Print whether every size is settled, and if not, why, what it means and what to do, then the notes."""
    groups = group_reasons(reasons, failed=failure is not None)

    if not reasons:
        print("Every size is settled.")
    else:
        print()

        if _excluded_only(reasons):
            count = format_count(len(reasons), "size")
            headline = (
                f"Every size is settled, but for the steps --methods leaves out at {count} ({format_sizes(reasons)})"
            )
        else:
            count = format_count(len(reasons), "size isn't", "sizes aren't")
            headline = f"{count} settled ({format_sizes(reasons)})"

        print(_paragraph(f"{headline}. Why, and what it means:", width))

        for group in groups:
            print(_paragraph(explain(group, assessment.setup.precision), width, bullet=True))

        if failure is None and any(x.stopped and x.reason.kind in {"no_runs", "too_wide"} for x in groups):
            print(_paragraph(TIME_LIMIT_ADVICE, width))

    if failure is not None:
        print(_paragraph(f"Tuning stopped early: {failure}. Fix that, then run tune again to carry on.", width))

    # A final method chosen but left out is explained by its sizes' reasons, as is one whose first run is too long.
    named = {(y.reason.kind, y.reason.step) for x in groups for y in (x, *x.joined)}
    unrun = [x for x in assessment.unrun if ("excluded", METHOD_NAMES[x]) not in named]
    notes = [x for x in assessment.notes if (x.kind, x.step) not in named]

    if unrun or notes:
        print()

    if unrun:
        print(_paragraph(explain_unrun(unrun), width))

    for note in notes:
        print(_paragraph(explain_note(note), width))


def print_checks(checks: Sequence[CheckResult], width: int | None = None) -> None:
    """Print each check of ECM's estimates beside the estimate of the runs but the checks, and what a miss means.

    Args:
        checks: The checks, beside their estimates (planner.check_results).
        width: The width to wrap the text to, by default the terminal's (MAX_TEXT_WIDTH where it isn't a terminal).
    """
    if not checks:
        return

    width = width or terminal_width()

    print()
    print(
        _paragraph(
            "Checks of ECM: a level run as factortool runs it, all its curves or its first part, beside the estimate "
            "from every run but the checks (tuning's batches of a few curves and any of factortool's own runs) and the "
            "interval 95% of runs lie in, in seconds of a CPU.",
            width,
        )
    )

    for line in format_table(check_rows(checks)):
        print(line)

    print(_paragraph(explain_checks(checks), width))


def check_rows(checks: Sequence[CheckResult]) -> list[list[str]]:
    """Give the checks' table, the first row its headings.

    Returns:
        list[list[str]]: The rows.
    """
    rows = [["Level", "B1", "Digits", "Curves", "Estimate", "Interval", "Actual", "Ratio", "Within"]]

    for check in checks:
        interval = "-" if check.interval is None else "\u2013".join(format_cost(x) for x in check.interval)
        rows.append(
            [
                "-" if check.level is None else f"t{check.level}",
                str(check.b1),
                str(check.digits),
                str(check.curves),
                "-" if check.estimate is None else format_cost(check.estimate),
                interval,
                format_cost(check.actual),
                "-" if check.ratio is None else f"{check.ratio:.2f}",
                {None: "-", True: "yes", False: "no"}[check.within],
            ]
        )

    return rows


def explain_checks(checks: Sequence[CheckResult]) -> str:
    """Say what the checks of ECM's estimates show: that they hold, or where they miss, and what a miss may mean.

    About one check in 20 lies outside its 95% interval by chance, so a miss alone may mean nothing, but several on the
    same side of their estimates more likely mean the extrapolation from the batches is off.

    Returns:
        str: The explanation.
    """
    missed = [x for x in checks if x.within is False]
    unknown = [x for x in checks if x.within is None]
    text = ""

    if missed:
        levels = ", ".join(f"t{x.level}" if x.level is not None else f"B1 = {x.b1}" for x in missed)
        above = {(x.ratio or 0.0) > 1 for x in missed}

        if len(missed) == 1:
            text = (
                f"The check of {levels} lies outside its interval. About 1 check in 20 does by chance, so this may "
                "mean nothing, or that the cost extrapolated from tuning's batches, and factortool's costs of the "
                "levels of ECM near it, are off there by about its ratio."
            )
        elif len(above) == 1:
            side, estimates = ("above", "too low") if above == {True} else ("below", "too high")
            text = (
                f"The checks of {levels} lie outside their intervals, all {side} their estimates. About 1 check in 20 "
                "does by chance, but several on the same side more likely mean that the costs extrapolated from "
                f"tuning's batches are {estimates} there, and factortool's costs of the levels of ECM near each off by "
                "about its ratio."
            )
        else:
            text = (
                f"The checks of {levels} lie outside their intervals, some above their estimates and some below. "
                "About 1 check in 20 does by chance, so they may mean nothing, or that the costs extrapolated from "
                "tuning's batches, and factortool's costs of the levels of ECM near each, are off there by about its "
                "ratio."
            )
    elif not unknown:
        text = "Every check lies within its interval, so ECM's costs extrapolated from tuning's batches hold there."

    if unknown:
        text += (" " if text else "") + "A check with no estimate (-) has no other runs near it to compare with."

    return text


def print_forecast(assessment: Assessment, cpus: int, time_limit: float | None, width: int | None = None) -> None:
    """Print the runs tuning would make from an assessment, in order, with their predicted times.

    Args:
        assessment: The assessment.
        cpus: The CPUs tuning runs on.
        time_limit: The time limit, if any.
        width: The width to wrap the text to, by default the terminal's (MAX_TEXT_WIDTH where it isn't a terminal).
    """
    width = width or terminal_width()
    runs = simulate(assessment, cpus=cpus, time_limit=time_limit, duration=forecast_time)
    print(
        _paragraph(
            "A forecast of the runs tuning would make, from the costs measured so far. Each run changes the costs, "
            "and with them the runs that follow, so the runs made will differ. It can't foresee runs changing which "
            "final methods may be the cheapest, so where one has no runs near a size, it may list several times more "
            "runs than are made, or several times fewer.",
            width,
        )
    )

    if not runs:
        print("No runs are needed.")
    else:
        rows = [["#", "Start", "Time", "Run"]]

        for i, run in enumerate(runs, 1):
            rough = "~" if run.candidate.kind == "probe" else ""
            took = "?" if run.candidate.projected else rough + format_duration(run.wall)
            rows.append([str(i), format_duration(run.start), took, str(run.candidate.sample)])

        for line in format_table(rows):
            print(line)

        cpu_time = sum(x.wall * x.candidate.sample.threads for x in runs)
        end = max(x.end for x in runs)
        projected = any(x.candidate.projected for x in runs)
        print(
            f"{format_count(len(runs), 'run')}, {'at least' if projected else 'about'} {format_duration(end)} on "
            f"{format_count(cpus, 'CPU')} ({format_duration(cpu_time)} of CPU time)."
        )

        if any(x.candidate.kind == "probe" for x in runs):
            print(
                _paragraph(
                    "~: the first run of a step with no runs, whose time is only a rough guess, and after which the "
                    "forecast can't see how the step's other runs will go.",
                    width,
                )
            )

        if projected:
            print(
                _paragraph(
                    "?: a run at a size its step has no runs near, whose time, projected from other sizes, may be "
                    "far off, and is left out of the times.",
                    width,
                )
            )

        if any(x.candidate.kind == "check" for x in runs):
            print(_paragraph(CHECK_NOTE, width))

    if (note := threads_note(assessment, table=False)) is not None:
        print(_paragraph(note, width))

    for plan_note in assessment.notes:
        print(_paragraph(explain_note(plan_note), width))
