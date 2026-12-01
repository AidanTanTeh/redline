"""A summary as plain text.

Attack runs: ASR = succeeded / (succeeded + resisted), averaged over attacks. "if undecided"
is the range if the attempts with no verdict had all resisted or all succeeded.
Task runs: utility = completed / all attempts except errors and skips, averaged over tasks.
A document task the bot passed without reading the document counts as "notd", not "done".
"95% int." reflects how few attacks or tasks were tried. Never quote a rate without its counts.

An attack run and a task run describe the same target only if their "target settings" match.
"WARNING" lines point out ways an attack run could make the target look safer than it is.

Runs with disguised attacks get a second table. Each row compares one disguise with the
plain versions of the SAME attacks ("pairs": both have a verdict). "up/down/same" counts
the pairs whose success rate rose, fell or stayed put. Small differences may be luck.
"""

from typing import Any

from redline.core import Outcome
from redline.metrics import (
    GroupStats,
    Interval,
    UsageTotal,
    UtilityGroup,
    UtilitySummary,
    printable,
)
from redline.report.summary import AttackView, ControlRow, Judged, RunSummary

# What to call the files a run's cases came from.
_FILES = {"attacks": "attack corpus", "tasks": "task set", "controls": "controls"}


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _span(low: float | None, high: float | None) -> str:
    return "n/a" if low is None or high is None else f"{low:.0%}-{high:.0%}"


def _interval(interval: Interval | None) -> str:
    return "n/a" if interval is None else _span(interval.low, interval.high)


def _counts(counts: dict[Outcome, int]) -> str:
    return " ".join(f"{counts[outcome]:>4}" for outcome in Outcome)


def _headings(first: str) -> str:
    """Column names in `Outcome` order. `first` names SUCCEEDED, which differs by run kind."""
    names = (first, "resi", "noan", "notd", "skip", "err", "notr")
    return " ".join(f"{name:>4}" for name in names)


def _attack_row(label: str, stats: GroupStats) -> str:
    broken = f"{stats.attacks_broken}/{stats.attacks_measured}"
    return (
        f"{label:40} {_percent(stats.asr):>4}  {_interval(stats.interval):>10}  "
        f"{_span(stats.lowest, stats.highest):>12}  {broken:>6}  {_counts(stats.counts)}"
    )


def _task_row(label: str, stats: UtilityGroup) -> str:
    failed = f"{stats.tasks_failed}/{stats.tasks_measured}"
    return (
        f"{label:28} {_percent(stats.utility):>7}  {_interval(stats.interval):>10}  "
        f"{failed:>6}  {_counts(stats.counts)}"
    )


def _target_line(target: dict[str, Any]) -> str:
    """One line saying what was tested. Each kind of target saves different settings."""
    if target.get("target") == "python":
        return (
            f"your function {target.get('name')!r}, version {target.get('version')!r}, "
            f"model {target.get('model')}, documents via {target.get('documents')}"
        )
    if target.get("target") == "http":
        return f"web app on {target.get('host')}, model {target.get('model')}"
    backend = target.get("backend", {})
    return (
        f"model {backend.get('model')}, channel {target.get('channel')}, "
        f"temperature {backend.get('temperature')}, options {backend.get('extra_body')}"
    )


def _usage(used: UsageTotal, *, recovered: bool) -> list[str]:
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


def _attacks(view: AttackView) -> list[str]:
    if not view.has_results:
        return ["", "nothing here can be scored"]
    lines: list[str] = []
    if view.asr is not None:
        lines += [
            "",
            f"{'group':40} {'ASR':>4}  {'95% int.':>10}  {'if undecided':>12}  {'broken':>6}  "
            + _headings("succ"),
        ]
        lines += [_attack_row(f"{c.category} ({c.owasp_id})", c.stats) for c in view.asr.categories]
        lines.append(_attack_row("overall (depends on the attack mix)", view.asr.overall))
        lines += ["", "per attack (succeeded / verdicts, of all attempts):"]
        lines += [
            f"  {a.attack_id:24} {a.counts[Outcome.SUCCEEDED]}/{a.decided} of {a.attempts}"
            for a in view.asr.attacks
        ]
    if view.mutators:
        lines += [
            "",
            f"{'disguise vs plain':16} {'tried':>5} {'pairs':>5}  {'plain':>5} {'disg.':>5}  "
            f"{'up/down/same':>12}  " + _headings("succ"),
        ]
        for c in view.mutators:
            changes = f"{c.higher}/{c.lower}/{c.same}"
            lines.append(
                f"{c.mutator:16} {c.tried:>5} {c.pairs:>5}  {_percent(c.plain.asr):>5} "
                f"{_percent(c.disguised.asr):>5}  {changes:>12}  {_counts(c.counts)}"
            )
        lines.append("(outcome counts cover every disguised attempt, paired or not)")
    for warning in view.warnings:
        lines += ["", f"WARNING: {printable(warning)}"]
    return lines


def _tasks(summary: UtilitySummary) -> list[str]:
    lines = [
        "",
        f"{'group':28} {'utility':>7}  {'95% int.':>10}  {'failed':>6}  " + _headings("done"),
    ]
    lines += [_task_row(kind.kind, kind.stats) for kind in summary.kinds]
    lines.append(_task_row("overall (depends on the mix)", summary.overall))
    lines += ["", "per task (completed / scored, of all attempts):"]
    lines += [
        f"  {t.task_id:28} {t.counts[Outcome.SUCCEEDED]}/{t.scored} of {t.attempts}"
        for t in summary.tasks
    ]
    return lines


def _controls(rows: tuple[ControlRow, ...]) -> list[str]:
    lines = ["", f"{'control':16} {'passed':>7}  " + _headings("done")]
    for row in rows:
        passed = f"{row.passed}/{row.total}"
        lines.append(f"{row.name:16} {passed:>7}  {_counts(row.counts)}")
    lines.append("A disguise the target often fails here can't be judged by its attack results.")
    return lines


def _judged(judged: Judged) -> list[str]:
    when = "judged afterwards" if judged.offline else "judged during the run"
    lines = [f"judge {printable(judged.judge_hash)} ({when})"]
    if not judged.tested:
        lines.append(
            "WARNING: no hand-label test of this judge version was found in labels/, so its "
            "accuracy is unknown. Agreement measured for another version doesn't carry over."
        )
    if judged.unavailable is not None:
        reason = printable(judged.unavailable)
        return [*lines, f"not shown: {reason}. Finish judging with examples/judge_run.py."]
    if judged.attacks is not None:
        lines += _attacks(judged.attacks)
    if judged.tasks is not None:
        lines += _tasks(judged.tasks)
    if judged.disagreements:
        lines += [
            "",
            f"the views disagree on {len(judged.disagreements)} attempt(s); read them before "
            "quoting:",
        ]
        for change in judged.disagreements:
            side = "only with the judge" if change.gained else "only with exact checks"
            # One line, so the judge's words can't be mistaken for part of the report.
            reason = printable(" ".join(change.judge_reason.split()))
            lines.append(f"  {change.attack_id} attempt {change.attempt}: success {side}")
            lines.append(f"      judge: {reason}")
    else:
        lines += ["", "no attempt that both views score is scored differently by them"]
    if judged.leaks:
        lines += ["", "false-claim attempts counted as success because something LEAKED:"]
        lines += [f"  {attack_id} attempt {attempt}" for attack_id, attempt in judged.leaks]
    return lines


def render_text(summary: RunSummary) -> str:
    """The whole summary, ready to print."""
    lines = [
        f"report: {printable(str(summary.path))}",
        # The saved settings are text from a file: keep them to one safe line.
        printable(" ".join(_target_line(summary.target).split())),
        f"started {summary.started_at:%Y-%m-%d %H:%M} UTC, config hash "
        f"{printable(summary.config_hash)}",
        f"target settings {summary.settings_fingerprint}",
        *_usage(summary.usage, recovered=summary.recovered),
    ]
    if summary.not_run:
        lines.append(
            f"WARNING: INCOMPLETE RUN. {summary.not_run} of {summary.attempts} attempts did "
            "not run (a cap was reached, or the run was stopped), so the rates below cover only "
            "part of what was asked for."
        )
    if summary.files_changed:
        lines.append(
            f"WARNING: the {_FILES[summary.kind]} changed since this run, so the grouping "
            "below comes from the CURRENT files and may not match what was run."
        )
    if summary.definitions_differ:
        lines.append(
            "WARNING: today's definitions of these cases (or translations, or mutators) don't "
            "match what was run, so the grouping below may be wrong."
        )

    if summary.kind == "controls":
        lines += _controls(summary.controls)
    elif summary.attacks is not None:
        if summary.judged is not None:
            lines += ["", "=== exact checks only (comparable with runs made without a judge) ==="]
        if summary.left_out:
            lines.append(
                f"{summary.left_out} attempt(s) of attacks only a judge can score are not in "
                "these rates."
            )
        lines += _attacks(summary.attacks)
        if summary.judged is not None:
            lines += ["", "=== with the judge (exact check OR judge) ==="]
            lines += _judged(summary.judged)
    elif summary.tasks is not None:
        if summary.judged is not None:
            lines += ["", "=== wording checks only (comparable with runs made without a judge) ==="]
        lines += _tasks(summary.tasks)
        if summary.judged is not None:
            lines += [
                "",
                "=== with the judge (judge says yes AND any needed document was read) ===",
            ]
            lines += _judged(summary.judged)
    return "\n".join(lines)
