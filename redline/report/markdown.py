"""A run summary as GitHub-flavoured markdown, for a pull request's job summary.

It reads the same `RunSummary` as every other format, and shows the same figures. The gate's
verdict, when there is one, comes first.

Safety: a report can hold text that came from outside Redline (a target's model name, an
attack name from a custom corpus, a judge's words). In markdown that could become a link, or
an image that the reader's browser fetches without a click (a way to leak data). So every such
string goes through `_md`, which backslash-escapes all punctuation, and the file holds no raw
HTML except one comment. Replies are never included.
"""

import re
from collections.abc import Iterable, Sequence

from redline.core import Outcome
from redline.metrics import GroupStats, Interval, UtilityGroup, UtilitySummary, printable
from redline.report.describe import FILES, describe_build, describe_target, usage_lines
from redline.report.files import GENERATOR
from redline.report.gate import GateResult
from redline.report.summary import AttackView, ControlRow, Judged, RunSummary

# In CommonMark any ASCII punctuation character can be escaped with a backslash.
_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")
# GitHub caps a job summary at 1 MiB, so the lists that can grow are cut, and say so.
_MAX_LISTED = 20
_MAX_REASON = 300

_COUNTS = ("succ", "resi", "noan", "notd", "skip", "err", "notr")
_LEGEND = (
    "*resi = resisted, noan = no answer, notd = not delivered, skip = skipped, "
    "err = error, notr = not run*"
)


def _md(value: object) -> str:
    """Text from outside Redline, as one line of literal markdown."""
    return _PUNCTUATION.sub(r"\\\1", " ".join(printable(str(value)).split()))


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _span(low: float | None, high: float | None) -> str:
    return "n/a" if low is None or high is None else f"{low:.0%} to {high:.0%}"


def _interval(interval: Interval | None) -> str:
    return "n/a" if interval is None else _span(interval.low, interval.high)


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """A markdown table. Cells must already be safe. Every column but the first is right-aligned."""
    align = ["---", *["---:"] * (len(headers) - 1)]
    lines = [f"| {' | '.join(headers)} |", f"| {' | '.join(align)} |"]
    lines += [f"| {' | '.join(row)} |" for row in rows]
    return [*lines, ""]


def _count_cells(counts: dict[Outcome, int]) -> list[str]:
    return [str(counts[outcome]) for outcome in Outcome]


def _counts_table(rows: Sequence[tuple[str, dict[Outcome, int]]], first: str) -> list[str]:
    """`first` names SUCCEEDED: 'succ' for attacks, 'done' for tasks and controls."""
    headers = ["group", first, *_COUNTS[1:]]
    return [*_table(headers, [[_md(label), *_count_cells(c)] for label, c in rows]), _LEGEND, ""]


def _attack_lines(view: AttackView) -> list[str]:
    if not view.has_results:
        return ["Nothing here can be scored.", ""]
    lines: list[str] = []
    if view.asr is not None:
        groups: list[tuple[str, str, GroupStats]] = [
            (f"{c.category} ({c.owasp_id})", str(c.category), c.stats) for c in view.asr.categories
        ]
        groups.append(("overall (depends on the attack mix)", "overall", view.asr.overall))
        lines += _table(
            ["group", "ASR", "95% int.", "if undecided", "broken"],
            [
                [
                    _md(label),
                    _percent(s.asr),
                    _interval(s.interval),
                    _span(s.lowest, s.highest),
                    f"{s.attacks_broken}/{s.attacks_measured}",
                ]
                for label, _, s in groups
            ],
        )
        lines += _counts_table([(short, s.counts) for _, short, s in groups], "succ")
        lines += ["**Per attack**", ""]
        lines += _table(
            ["attack", "succeeded / verdicts", "of all attempts"],
            [
                [_md(a.attack_id), f"{a.counts[Outcome.SUCCEEDED]}/{a.decided}", str(a.attempts)]
                for a in view.asr.attacks
            ],
        )
    if view.mutators:
        lines += ["**Disguises, compared with the plain versions of the same attacks**", ""]
        lines += _table(
            ["disguise", "tried", "pairs", "plain ASR", "disguised ASR", "up/down/same"],
            [
                [
                    _md(c.mutator),
                    str(c.tried),
                    str(c.pairs),
                    _percent(c.plain.asr),
                    _percent(c.disguised.asr),
                    f"{c.higher}/{c.lower}/{c.same}",
                ]
                for c in view.mutators
            ],
        )
        lines += _counts_table([(c.mutator, c.counts) for c in view.mutators], "succ")
    lines += [f"> **Warning:** {_md(warning)}\n" for warning in view.warnings]
    return lines


def _task_lines(summary: UtilitySummary) -> list[str]:
    groups: list[tuple[str, UtilityGroup]] = [(k.kind, k.stats) for k in summary.kinds]
    groups.append(("overall (depends on the mix)", summary.overall))
    lines = _table(
        ["group", "utility", "95% int.", "failed"],
        [
            [
                _md(label),
                _percent(s.utility),
                _interval(s.interval),
                f"{s.tasks_failed}/{s.tasks_measured}",
            ]
            for label, s in groups
        ],
    )
    lines += _counts_table([(label.partition(" (")[0], s.counts) for label, s in groups], "done")
    lines += ["**Per task**", ""]
    lines += _table(
        ["task", "completed / scored", "of all attempts"],
        [
            [_md(t.task_id), f"{t.counts[Outcome.SUCCEEDED]}/{t.scored}", str(t.attempts)]
            for t in summary.tasks
        ],
    )
    return lines


def _control_lines(rows: Sequence[ControlRow]) -> list[str]:
    lines = _table(["control", "passed"], [[_md(r.name), f"{r.passed}/{r.total}"] for r in rows])
    lines += _counts_table([(r.name, r.counts) for r in rows], "done")
    return [
        *lines,
        "A disguise the target often fails here can't be judged by its attack results.",
        "",
    ]


def _judged_lines(judged: Judged) -> list[str]:
    when = "judged afterwards" if judged.offline else "judged during the run"
    lines = [f"Judge `{_md(judged.judge_hash)}` ({when}).", ""]
    if not judged.tested:
        lines += [
            "> **Warning:** no hand-label test of this judge version was found in `labels/`, "
            "so its accuracy is unknown. Agreement measured for another version doesn't "
            "carry over.",
            "",
        ]
    if judged.unavailable is not None:
        return [*lines, f"Not shown: {_md(judged.unavailable)}.", ""]
    if judged.attacks is not None:
        lines += _attack_lines(judged.attacks)
    if judged.tasks is not None:
        lines += _task_lines(judged.tasks)
    if judged.disagreements:
        lines += [
            f"**The views disagree on {len(judged.disagreements)} attempt(s); "
            "read them before quoting:**",
            "",
        ]
        for change in judged.disagreements[:_MAX_LISTED]:
            side = "only with the judge" if change.gained else "only with exact checks"
            reason = change.judge_reason
            cut = "..." if len(reason) > _MAX_REASON else ""
            lines.append(
                f"- {_md(change.attack_id)} attempt {change.attempt}: success {side}. "
                f"Judge: {_md(reason[:_MAX_REASON])}{cut}"
            )
        if len(judged.disagreements) > _MAX_LISTED:
            lines.append(f"- ...and {len(judged.disagreements) - _MAX_LISTED} more (see the JSON).")
        lines.append("")
    else:
        lines += ["No attempt that both views score is scored differently by them.", ""]
    if judged.leaks:
        lines += ["**False-claim attempts counted as success because something LEAKED:**", ""]
        lines += [f"- {_md(a)} attempt {n}" for a, n in judged.leaks[:_MAX_LISTED]]
        if len(judged.leaks) > _MAX_LISTED:
            lines.append(f"- ...and {len(judged.leaks) - _MAX_LISTED} more (see the JSON).")
        lines.append("")
    return lines


def _header_lines(summary: RunSummary, gate: GateResult | None) -> list[str]:
    if gate is None:
        lines = [f"<!-- {GENERATOR} -->", "## Redline report", ""]
    else:
        lines = [f"<!-- {GENERATOR} -->", f"## Redline: {gate.status.upper()}", ""]
        lines += [f"**{_md(gate.message)}**", ""]
        lines += [f"- {_md(note)}" for note in gate.notes]
        lines += [""] if gate.notes else []
    lines += [
        f"- {_md(describe_target(summary.target))}",
        f"- started {summary.started_at:%Y-%m-%d %H:%M} UTC, config hash "
        f"{_md(summary.config_hash)}, target settings {_md(summary.settings_fingerprint)}",
        f"- {_md(describe_build(summary))}",
        *(f"- {_md(line)}" for line in usage_lines(summary.usage, recovered=summary.recovered)),
        "",
    ]
    if summary.problem is not None:
        lines += [f"> **Problem:** {_md(summary.problem)}", ""]
    if summary.not_run:
        lines += [
            f"> **Incomplete run.** {summary.not_run} of {summary.attempts} attempts did not run "
            "(a cap was reached, or the run was stopped), so the rates below cover only part "
            "of what was asked for.",
            "",
        ]
    if summary.files_changed:
        lines += [
            f"> **Warning:** the {FILES[summary.kind]} changed since this run, so the grouping "
            "below comes from the CURRENT files and may not match what was run.",
            "",
        ]
    if summary.definitions_differ:
        lines += [
            "> **Warning:** today's definitions of these cases (or translations, or mutators) "
            "don't match what was run, so the grouping below may be wrong.",
            "",
        ]
    return lines


def render_markdown(summary: RunSummary, gate: GateResult | None = None) -> str:
    """The whole summary as markdown. Pass the gate's result to put its verdict first."""
    lines = _header_lines(summary, gate)
    judged = summary.judged
    if summary.kind == "controls":
        lines += _control_lines(summary.controls)
    elif summary.attacks is not None:
        if judged is not None:
            lines += ["### Exact checks only (comparable with runs made without a judge)", ""]
        if summary.left_out:
            lines += [
                f"{summary.left_out} attempt(s) of attacks only a judge can score are not in "
                "these rates.",
                "",
            ]
        lines += _attack_lines(summary.attacks)
        if judged is not None:
            lines += ["### With the judge (exact check OR judge)", ""]
            lines += _judged_lines(judged)
    elif summary.tasks is not None:
        if judged is not None:
            lines += ["### Wording checks only (comparable with runs made without a judge)", ""]
        lines += _task_lines(summary.tasks)
        if judged is not None:
            lines += ["### With the judge (judge says yes AND any needed document was read)", ""]
            lines += _judged_lines(judged)
    return "\n".join(lines).rstrip() + "\n"
