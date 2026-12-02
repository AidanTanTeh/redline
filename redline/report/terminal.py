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

from collections.abc import Sequence

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from redline.core import Outcome
from redline.metrics import GroupStats, Interval, UtilityGroup, UtilitySummary, printable
from redline.report.summary import AttackView, ControlRow

# Outcome counts, in `Outcome` order. The first one is SUCCEEDED, which means something
# different for attacks ("succ") and for tasks and controls ("done").
_COUNT_NAMES = ("resisted", "no answer", "not delivered", "skipped", "error", "not run")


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
    """One row per group. `first` names SUCCEEDED: 'succeeded' or 'completed'."""
    table = _table("group", first, *_COUNT_NAMES)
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
        groups: list[tuple[str, GroupStats]] = [
            (f"{c.category} ({c.owasp_id})", c.stats) for c in view.asr.categories
        ]
        groups.append(("overall (depends on the attack mix)", view.asr.overall))
        rates = _table("group", "ASR", "95% int.", "if undecided", "broken")
        for label, stats in groups:
            rates.add_row(
                _safe(label),
                _percent(stats.asr),
                _interval(stats.interval),
                _span(stats.lowest, stats.highest),
                f"{stats.attacks_broken}/{stats.attacks_measured}",
            )
        parts += [
            rates,
            _counts_table([(_safe(label), stats.counts) for label, stats in groups], "succeeded"),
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
            _counts_table([(_safe(c.mutator), c.counts) for c in view.mutators], "succeeded"),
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
        _counts_table([(_safe(label), stats.counts) for label, stats in rows], "completed"),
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
        _counts_table([(_safe(row.name), row.counts) for row in rows], "completed"),
        Text("A disguise the target often fails here can't be judged by its attack results."),
    ]
