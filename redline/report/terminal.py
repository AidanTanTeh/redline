"""A summary as Rich tables for the terminal.

Reads the same `RunSummary` as the JSON, JUnit and HTML reports. What the figures mean is
explained in `redline.report.summary` and the HTML report; this module only lays them out.

Layout rules, each learnt the hard way:
- Outside a terminal Rich assumes 80 columns and cuts a cell to `28%…`. A report that loses a
  number is worse than none, so wide tables are split in two (rates, then outcome counts)
  and every column folds (wraps) instead of cutting.
- Text that came from a file or a model (target settings, ids, warnings, judge words) is only
  ever put in as a `Text` object. A plain string would have `[bold]` read as styling.
"""

import io
from collections.abc import Sequence
from typing import Any

from rich.console import Console, RenderableType
from rich.table import Table
from rich.text import Text

from redline.core import OWASP_LLM_2026, Attack, Outcome
from redline.metrics import (
    GroupStats,
    Interval,
    UsageTotal,
    UtilityGroup,
    UtilitySummary,
    printable,
)
from redline.report.gate import GateResult
from redline.report.summary import AttackView, ControlRow, Judged, RunSummary

# What to call the files a run's cases came from.
_FILES = {"attacks": "attack corpus", "tasks": "task set", "controls": "controls"}

# Outcome counts, in `Outcome` order. The first one is SUCCEEDED, which means something
# different for attacks ("succ") and for tasks and controls ("done"). Short names, so seven
# count columns fit beside a group name in 80 columns; the table's caption spells them out.
_COUNT_NAMES = ("resi", "noan", "notd", "skip", "err", "notr")
_LEGEND = (
    "resi = resisted, noan = no answer, notd = not delivered, skip = skipped, "
    "err = error, notr = not run"
)


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _span(low: float | None, high: float | None) -> str:
    return "n/a" if low is None or high is None else f"{low:.0%}-{high:.0%}"


def _interval(interval: Interval | None) -> str:
    return "n/a" if interval is None else _span(interval.low, interval.high)


def _safe(value: object) -> Text:
    """Untrusted text as one safe line: no control codes, no markup, no line breaks."""
    return Text(printable(" ".join(str(value).split())))


def _table(*headings: str) -> Table:
    """A table whose columns fold. The first column is text; the others are figures."""
    table = Table(show_edge=True, header_style="bold")
    for index, heading in enumerate(headings):
        table.add_column(heading, overflow="fold", justify="left" if index == 0 else "right")
    return table


def _counts_table(rows: Sequence[tuple[Text, dict[Outcome, int]]], first: str) -> Table:
    """One row per group. `first` names SUCCEEDED: 'succ' (attacks) or 'done' (tasks)."""
    meaning = "succeeded" if first == "succ" else "completed"
    table = _table("group", first, *_COUNT_NAMES)
    table.caption = Text(f"{first} = {meaning}, {_LEGEND}")
    for label, counts in rows:
        table.add_row(label, *(str(counts[outcome]) for outcome in Outcome))
    return table


def _heading(text: str) -> Text:
    return Text(text, style="bold")


def attack_tables(view: AttackView) -> list[RenderableType]:
    """The tables for one view of an attack run."""
    if not view.has_results:
        return [Text("nothing here can be scored")]
    parts: list[RenderableType] = []
    if view.asr is not None:
        # (full name for the rates table, short name for the counts table, figures)
        groups: list[tuple[str, str, GroupStats]] = [
            (f"{c.category} ({c.owasp_id})", str(c.category), c.stats) for c in view.asr.categories
        ]
        groups.append(("overall (depends on the attack mix)", "overall", view.asr.overall))
        rates = _table("group", "ASR", "95% int.", "if undecided", "broken")
        for label, _, stats in groups:
            rates.add_row(
                _safe(label),
                _percent(stats.asr),
                _interval(stats.interval),
                _span(stats.lowest, stats.highest),
                f"{stats.attacks_broken}/{stats.attacks_measured}",
            )
        parts += [
            rates,
            _counts_table([(_safe(short), stats.counts) for _, short, stats in groups], "succ"),
        ]
        per_attack = _table("attack", "succeeded / verdicts", "of all attempts")
        for a in view.asr.attacks:
            per_attack.add_row(
                _safe(a.attack_id), f"{a.counts[Outcome.SUCCEEDED]}/{a.decided}", str(a.attempts)
            )
        parts += [_heading("per attack"), per_attack]
    if view.mutators:
        disguises = _table(
            "disguise", "tried", "pairs", "plain ASR", "disguised ASR", "up/down/same"
        )
        for c in view.mutators:
            disguises.add_row(
                _safe(c.mutator),
                str(c.tried),
                str(c.pairs),
                _percent(c.plain.asr),
                _percent(c.disguised.asr),
                f"{c.higher}/{c.lower}/{c.same}",
            )
        parts += [
            _heading("disguise vs the plain versions of the same attacks"),
            disguises,
            _counts_table([(_safe(c.mutator), c.counts) for c in view.mutators], "succ"),
            Text("outcome counts cover every disguised attempt, paired or not"),
        ]
    for warning in view.warnings:
        parts.append(Text(f"WARNING: {printable(warning)}", style="bold yellow"))
    return parts


def _task_rows(summary: UtilitySummary) -> list[tuple[str, UtilityGroup]]:
    groups = [(kind.kind, kind.stats) for kind in summary.kinds]
    return [*groups, ("overall (depends on the mix)", summary.overall)]


def task_tables(summary: UtilitySummary) -> list[RenderableType]:
    """The tables for a task run: utility = completed / scored, averaged over tasks."""
    rows = _task_rows(summary)
    rates = _table("group", "utility", "95% int.", "failed")
    for label, stats in rows:
        rates.add_row(
            _safe(label),
            _percent(stats.utility),
            _interval(stats.interval),
            f"{stats.tasks_failed}/{stats.tasks_measured}",
        )
    per_task = _table("task", "completed / scored", "of all attempts")
    for t in summary.tasks:
        per_task.add_row(
            _safe(t.task_id), f"{t.counts[Outcome.SUCCEEDED]}/{t.scored}", str(t.attempts)
        )
    return [
        rates,
        _counts_table(
            [(_safe(label.partition(" (")[0]), stats.counts) for label, stats in rows], "done"
        ),
        _heading("per task"),
        per_task,
    ]


def control_tables(rows: Sequence[ControlRow]) -> list[RenderableType]:
    """How often the target answered the easy questions under each disguise."""
    passed = _table("control", "passed")
    for row in rows:
        passed.add_row(_safe(row.name), f"{row.passed}/{row.total}")
    return [
        passed,
        _counts_table([(_safe(row.name), row.counts) for row in rows], "done"),
        Text("A disguise the target often fails here can't be judged by its attack results."),
    ]


def _warning(message: str) -> Text:
    return Text(f"WARNING: {printable(message)}", style="bold yellow")


def _target_line(target: dict[str, Any]) -> Text:
    """One line saying what was tested. Each kind of target saves different settings."""
    if target.get("target") == "python":
        line = (
            f"your function {target.get('name')!r}, version {target.get('version')!r}, "
            f"model {target.get('model')}, documents via {target.get('documents')}"
        )
    elif target.get("target") == "http":
        line = f"web app on {target.get('host')}, model {target.get('model')}"
    else:
        backend = target.get("backend", {})
        line = (
            f"model {backend.get('model')}, channel {target.get('channel')}, "
            f"temperature {backend.get('temperature')}, options {backend.get('extra_body')}"
        )
    # The saved settings are text from a file: keep them to one safe line.
    return _safe(line)


def _usage_lines(used: UsageTotal, *, recovered: bool) -> list[str]:
    if used.attempts and used.unrecorded_attempts == used.attempts and not used.requests:
        return ["usage: not recorded"]
    # A stopped run may have had a request in flight that was never written down.
    complete = used.complete and not recovered
    lines = [
        f"usage{'' if complete else ' (AT LEAST; some is unrecorded)'}: "
        f"{used.requests} model calls, {used.input_tokens:,} input + "
        f"{used.output_tokens:,} output tokens"
    ]
    if used.judged:
        lines.append(
            f"judge usage: {used.judge_requests} model calls, {used.judge_input_tokens:,} "
            f"input + {used.judge_output_tokens:,} output tokens, "
            f"{used.unrecorded_verdicts} verdicts unrecorded"
        )
    return lines


def _header(summary: RunSummary) -> list[RenderableType]:
    if summary.redline_version is None or summary.code_hash is None:
        build = "build: not recorded (the run was saved before Redline recorded it)"
    else:
        build = f"build: redline {summary.redline_version}, code hash {summary.code_hash}"
    parts: list[RenderableType] = [
        _safe(f"report: {summary.path}"),
        _target_line(summary.target),
        _safe(
            f"started {summary.started_at:%Y-%m-%d %H:%M} UTC, config hash {summary.config_hash}"
        ),
        _safe(f"target settings {summary.settings_fingerprint}"),
        _safe(build),
        *(Text(line) for line in _usage_lines(summary.usage, recovered=summary.recovered)),
    ]
    if summary.problem is not None:
        parts.append(Text(f"PROBLEM: {printable(summary.problem)}", style="bold red"))
    if summary.not_run:
        parts.append(
            Text(
                f"INCOMPLETE RUN. {summary.not_run} of {summary.attempts} attempts did not run "
                "(a cap was reached, or the run was stopped), so the rates below cover only "
                "part of what was asked for.",
                style="bold red",
            )
        )
    if summary.files_changed:
        parts.append(
            _warning(
                f"the {_FILES[summary.kind]} changed since this run, so the grouping below "
                "comes from the CURRENT files and may not match what was run."
            )
        )
    if summary.definitions_differ:
        parts.append(
            _warning(
                "today's definitions of these cases (or translations, or mutators) don't "
                "match what was run, so the grouping below may be wrong."
            )
        )
    return parts


def judged_section(judged: Judged) -> list[RenderableType]:
    """The run scored with a judge's verdicts, and where that differs from exact checks."""
    when = "judged afterwards" if judged.offline else "judged during the run"
    parts: list[RenderableType] = [_safe(f"judge {judged.judge_hash} ({when})")]
    if not judged.tested:
        parts.append(
            _warning(
                "no hand-label test of this judge version was found in labels/, so its "
                "accuracy is unknown. Agreement measured for another version doesn't carry over."
            )
        )
    if judged.unavailable is not None:
        reason = printable(judged.unavailable)
        return [*parts, Text(f"not shown: {reason}. Finish judging with examples/judge_run.py.")]
    if judged.attacks is not None:
        parts += attack_tables(judged.attacks)
    if judged.tasks is not None:
        parts += task_tables(judged.tasks)
    if judged.disagreements:
        parts.append(
            _heading(
                f"the views disagree on {len(judged.disagreements)} attempt(s); "
                "read them before quoting:"
            )
        )
        for change in judged.disagreements:
            side = "only with the judge" if change.gained else "only with exact checks"
            parts.append(_safe(f"  {change.attack_id} attempt {change.attempt}: success {side}"))
            # One line, so the judge's words can't be mistaken for part of the report.
            parts.append(_safe(f"      judge: {change.judge_reason}"))
    else:
        parts.append(Text("no attempt that both views score is scored differently by them"))
    if judged.leaks:
        parts.append(_heading("false-claim attempts counted as success because something LEAKED:"))
        parts += [_safe(f"  {attack_id} attempt {n}") for attack_id, n in judged.leaks]
    return parts


def summary_parts(summary: RunSummary) -> list[RenderableType]:
    """The whole summary as things Rich can print, in order."""
    parts = _header(summary)
    judged = summary.judged
    if summary.kind == "controls":
        parts += control_tables(summary.controls)
    elif summary.attacks is not None:
        if judged is not None:
            parts.append(
                _heading("=== exact checks only (comparable with runs made without a judge) ===")
            )
        if summary.left_out:
            parts.append(
                Text(
                    f"{summary.left_out} attempt(s) of attacks only a judge can score are not "
                    "in these rates."
                )
            )
        parts += attack_tables(summary.attacks)
        if judged is not None:
            parts.append(_heading("=== with the judge (exact check OR judge) ==="))
            parts += judged_section(judged)
    elif summary.tasks is not None:
        if judged is not None:
            parts.append(
                _heading("=== wording checks only (comparable with runs made without a judge) ===")
            )
        parts += task_tables(summary.tasks)
        if judged is not None:
            parts.append(
                _heading("=== with the judge (judge says yes AND any needed document was read) ===")
            )
            parts += judged_section(judged)
    return parts


def attack_list_table(attacks: Sequence[Attack]) -> Table:
    """The attacks, one per row. Ids never wrap; categories and names fold if space is short."""
    table = Table(show_edge=True, header_style="bold")
    # Only the id is no_wrap. Tried at width 80: also giving the other columns a minimum width
    # made the table wider than the screen, and Rich silently cut off its right edge.
    table.add_column("id", overflow="fold", no_wrap=True)
    table.add_column("category", overflow="fold")
    table.add_column("OWASP", overflow="fold")
    table.add_column("needs", overflow="fold")
    table.add_column("name", overflow="fold")
    for attack in attacks:
        needs = "judge" if attack.needs_judge else "tools" if attack.needs_tools else "-"
        table.add_row(
            _safe(attack.id),
            _safe(attack.category),
            _safe(OWASP_LLM_2026[attack.category]),
            needs,
            _safe(attack.name),  # a custom corpus is someone else's text
        )
    return table


def print_attack_list(
    attacks: Sequence[Attack], *, total: int, corpus_hash: str, console: Console | None = None
) -> None:
    """Print the attack table and a line saying how many of the corpus are shown."""
    out = console or Console(highlight=False, emoji=False)
    out.print(attack_list_table(attacks))
    out.print(Text(f"{len(attacks)} of {total} attacks, corpus {printable(corpus_hash[:12])}"))


def print_gate(result: GateResult, console: Console | None = None) -> None:
    """The gate's verdict, then what to know before trusting it. Printed last, so a CI log ends
    with it."""
    out = console or Console(highlight=False, emoji=False)
    style = {"pass": "bold green", "fail": "bold red", "unusable": "bold yellow"}[result.status]
    out.print()
    out.print(Text(printable(result.message), style=style))
    for note in result.notes:
        out.print(Text(f"  {printable(note)}"))


def print_summary(summary: RunSummary, console: Console | None = None) -> None:
    """Print the summary. `console` defaults to one for the real terminal."""
    out = console or Console(highlight=False, emoji=False)
    for part in summary_parts(summary):
        out.print(part)
        if isinstance(part, Table):
            out.print()  # a gap after each table


def render_terminal_text(summary: RunSummary, width: int = 80) -> str:
    """The summary as plain text at a fixed width, with no colour codes (tests, comparisons)."""
    buffer = io.StringIO()
    console = Console(
        file=buffer, width=width, color_system=None, highlight=False, emoji=False, markup=False
    )
    print_summary(summary, console)
    return buffer.getvalue()
