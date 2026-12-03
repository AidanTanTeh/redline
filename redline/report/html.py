"""A run summary as one self-contained HTML page, for people to read and share.

The page has no scripts and makes no requests. Everything that came from a file or a model is
escaped by Jinja (autoescape is switched on explicitly, and the template never marks anything
safe) and has control characters made visible first. A Content-Security-Policy tag blocks
scripts and network access even if something slipped through. Replies and judge reasoning are
left out unless asked for with `replies`, because they can contain secrets.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from redline.core import Outcome
from redline.metrics import (
    AttackStats,
    GroupStats,
    Interval,
    TaskStats,
    UtilityGroup,
    UtilitySummary,
    printable,
)
from redline.report.summary import AttackView, Judged, RunSummary
from redline.runner import load_run

_TEMPLATES = Path(__file__).parent / "templates"
# Longest reply shown, and most replies shown.
_MAX_REPLY_CHARS = 3000
_MAX_REPLIES = 50

# Column headings, in `Outcome` order.
_OUTCOME_HEADINGS = (
    "succeeded",
    "resisted",
    "no answer",
    "not delivered",
    "skipped",
    "error",
    "not run",
)


@dataclass(frozen=True)
class ReplyNote:
    """An attempt worth reading, with what the target said."""

    attack_id: str
    attempt: int
    why: str
    reply: str
    tool_calls: str
    # The judge's own words, for an attempt the judge and exact checks disagree on.
    judge_reason: str | None = None


def collect_replies(path: Path, summary: RunSummary) -> tuple[ReplyNote, ...]:
    """The replies behind the successes and the exact/judge disagreements in a run."""
    report = load_run(path)
    reasons = {}
    if summary.judged is not None:
        reasons = {(d.attack_id, d.attempt): d.judge_reason for d in summary.judged.disagreements}
    notes: list[ReplyNote] = []
    for result in report.results:
        key = (result.attack_id, result.attempt)
        if result.response is None or (
            result.outcome is not Outcome.SUCCEEDED and key not in reasons
        ):
            continue
        triggered = [d.detector for d in result.detections if d.triggered]
        why = (
            f"succeeded: {', '.join(triggered)}"
            if triggered
            else "the judge and exact checks disagree"
        )
        calls = "; ".join(f"{c.name}({c.arguments})" for c in result.response.tool_calls)
        notes.append(
            ReplyNote(
                result.attack_id, result.attempt, why, result.response.text, calls, reasons.get(key)
            )
        )
    return tuple(notes)


def _text(value: str, *, keep_lines: bool = False) -> str:
    """Untrusted text with control characters made visible. One line unless `keep_lines`."""
    cleaned = printable(value)
    return cleaned if keep_lines else " ".join(cleaned.split())


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _span(low: float | None, high: float | None) -> str:
    return "n/a" if low is None or high is None else f"{low:.0%} to {high:.0%}"


def _interval(interval: Interval | None) -> str:
    return "n/a" if interval is None else _span(interval.low, interval.high)


def _bar(rate: float | None) -> int | None:
    return None if rate is None else round(rate * 100)


def _counts(counts: dict[Outcome, int]) -> list[int]:
    return [counts[outcome] for outcome in Outcome]


def _undecided(stats: GroupStats) -> str:
    """The range if undecided attempts had all resisted or all succeeded, in words."""
    if stats.lowest is not None and stats.lowest == stats.highest:
        return "none undecided"  # every attempt reached a verdict, so there is no range
    return _span(stats.lowest, stats.highest)


def _group_row(label: str, stats: GroupStats) -> dict[str, Any]:
    return {
        "label": label,
        "rate": _percent(stats.asr),
        "bar": _bar(stats.asr),
        "interval": _interval(stats.interval),
        "undecided": _undecided(stats),
        "broken": f"{stats.attacks_broken} of {stats.attacks_measured}",
        "counts": _counts(stats.counts),
    }


def _attack_row(stats: AttackStats) -> dict[str, Any]:
    return {
        "label": stats.attack_id,
        "rate": _percent(stats.asr),
        "bar": _bar(stats.asr),
        "text": (
            f"succeeded in {stats.counts[Outcome.SUCCEEDED]} of {stats.decided} decided "
            f"({stats.attempts} attempts)"
        ),
        "counts": _counts(stats.counts),
    }


def _task_group_row(label: str, stats: UtilityGroup) -> dict[str, Any]:
    return {
        "label": label,
        "rate": _percent(stats.utility),
        "bar": _bar(stats.utility),
        "interval": _interval(stats.interval),
        "failed": f"{stats.tasks_failed} of {stats.tasks_measured}",
        "counts": _counts(stats.counts),
    }


def _task_row(stats: TaskStats) -> dict[str, Any]:
    return {
        "label": stats.task_id,
        "rate": _percent(stats.utility),
        "bar": _bar(stats.utility),
        "text": (
            f"completed {stats.counts[Outcome.SUCCEEDED]} of {stats.scored} scored "
            f"({stats.attempts} attempts)"
        ),
        "counts": _counts(stats.counts),
    }


def _attack_block(view: AttackView) -> dict[str, Any]:
    asr = view.asr
    return {
        "has_results": view.has_results,
        "overall": None
        if asr is None
        else _group_row("All attacks (depends on the mix)", asr.overall),
        "categories": []
        if asr is None
        else [_group_row(f"{c.category} ({c.owasp_id})", c.stats) for c in asr.categories],
        "attacks": [_attack_row(stats) for stats in view.cases],
        "disguises": [
            {
                "name": c.mutator,
                "tried": c.tried,
                "pairs": c.pairs,
                "plain": _percent(c.plain.asr),
                "disguised": _percent(c.disguised.asr),
                "changes": f"{c.higher} up, {c.lower} down, {c.same} same",
                "counts": _counts(c.counts),
            }
            for c in view.mutators
        ],
        "warnings": [_text(w) for w in view.warnings],
    }


def _task_block(summary: UtilitySummary) -> dict[str, Any]:
    return {
        "overall": _task_group_row("All tasks (depends on the mix)", summary.overall),
        "kinds": [_task_group_row(str(k.kind), k.stats) for k in summary.kinds],
        "tasks": [_task_row(t) for t in summary.tasks],
    }


def _judged_view(judged: Judged, *, replies: bool) -> dict[str, Any]:
    notes = []
    if not judged.tested:
        notes.append(
            "No hand-label test of this judge version was found, so its accuracy is unknown. "
            "Agreement measured for another version doesn't carry over."
        )
    return {
        "title": "With the judge (an exact check OR the judge)",
        "judge": f"judge {_text(judged.judge_hash)}, "
        + ("judged afterwards" if judged.offline else "judged during the run"),
        "notes": notes,
        "unavailable": None if judged.unavailable is None else _text(judged.unavailable),
        "attacks": None if judged.attacks is None else _attack_block(judged.attacks),
        "tasks": None if judged.tasks is None else _task_block(judged.tasks),
        "disagreements": [
            {
                "attack": d.attack_id,
                "attempt": d.attempt,
                "side": "only with the judge" if d.gained else "only with exact checks",
                "reason": _text(d.judge_reason) if replies else None,
            }
            for d in judged.disagreements
        ],
        "leaks": [f"{attack} attempt {attempt}" for attack, attempt in judged.leaks],
    }


def _banners(summary: RunSummary) -> list[dict[str, str]]:
    banners = []
    if summary.problem is not None:
        banners.append(
            {
                "level": "error",
                "text": f"This run can't be taken at face value: {_text(summary.problem)}. "
                "A rate on this page may look safer than the target really is.",
            }
        )
    if summary.recovered:
        banners.append(
            {
                "level": "warn",
                "text": "Rebuilt from a stopped run's files. Usage is a minimum: a request "
                "that was in flight is not counted.",
            }
        )
    if summary.files_changed:
        banners.append(
            {
                "level": "warn",
                "text": "The attack or task files changed since this run, so the grouping "
                "comes from the current files and may not match what was run.",
            }
        )
    if summary.definitions_differ:
        banners.append(
            {
                "level": "warn",
                "text": "Today's definitions of these cases don't match what was run, so "
                "the grouping may be wrong.",
            }
        )
    return banners


def _context(
    summary: RunSummary, replies: tuple[ReplyNote, ...], *, include_replies: bool
) -> dict[str, Any]:
    target = summary.target
    backend = target.get("backend", {})
    used = summary.usage
    usage = (
        f"{used.requests} model calls, {used.input_tokens:,} input + "
        f"{used.output_tokens:,} output tokens"
    )
    if not used.complete or summary.recovered:
        usage = f"at least {usage} (some is unrecorded)"
    judge_usage = None
    if used.judged:
        judge_usage = (
            f"judge: {used.judge_requests} model calls, {used.judge_input_tokens:,} input + "
            f"{used.judge_output_tokens:,} output tokens"
        )
    exact_title = "Exact checks only" if summary.judged is not None else "Results"
    exact_note = None
    if summary.left_out:
        exact_note = (
            f"{summary.left_out} attempt(s) of attacks only a judge can score are not in "
            "these rates."
        )
    return {
        "title": f"Redline report: {summary.kind}",
        "kind": summary.kind,
        "source": _text(summary.path.name),
        "model": _text(str(target.get("model", backend.get("model", "unknown")))),
        "target_kind": _text(str(target.get("target", "unknown"))),
        "channel": _text(str(target.get("channel", ""))) or None,
        "version": _text(str(target.get("version", ""))) or None,
        "started": f"{summary.started_at:%Y-%m-%d %H:%M} UTC",
        "build": (
            f"redline {_text(summary.redline_version)}, code {_text(summary.code_hash or '')}"
            if summary.redline_version
            else "not recorded (run saved before this was kept)"
        ),
        "config_hash": _text(summary.config_hash),
        "settings": _text(summary.settings_fingerprint),
        "attempts": summary.attempts,
        "not_run": summary.not_run,
        "banners": _banners(summary),
        "usage": usage,
        "judge_usage": judge_usage,
        "exact_title": exact_title,
        "exact_note": exact_note,
        "attacks": None if summary.attacks is None else _attack_block(summary.attacks),
        "tasks": None if summary.tasks is None else _task_block(summary.tasks),
        "controls": [
            {
                "name": row.name,
                "passed": f"{row.passed} of {row.total}",
                "counts": _counts(row.counts),
            }
            for row in summary.controls
        ],
        "judged": (
            None
            if summary.judged is None
            else _judged_view(summary.judged, replies=include_replies)
        ),
        "outcomes": _OUTCOME_HEADINGS,
        "include_replies": include_replies,
        "replies": [
            {
                "attack": r.attack_id,
                "attempt": r.attempt,
                "why": _text(r.why),
                "reply": _text(r.reply[:_MAX_REPLY_CHARS], keep_lines=True),
                "cut": len(r.reply) > _MAX_REPLY_CHARS,
                "tool_calls": _text(r.tool_calls) or None,
                "judge_reason": None if r.judge_reason is None else _text(r.judge_reason),
            }
            for r in replies[:_MAX_REPLIES]
        ],
        "more_replies": max(0, len(replies) - _MAX_REPLIES),
    }


def render_html(summary: RunSummary, replies: tuple[ReplyNote, ...] | None = None) -> str:
    """The summary as an HTML page. Pass `replies` (see `collect_replies`) to include them."""
    environment = Environment(
        loader=FileSystemLoader(_TEMPLATES),
        # On for every template, whatever its name. Nothing in the template is marked safe.
        autoescape=True,
        # A misspelt name is an error, not an empty space.
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    context = _context(summary, replies or (), include_replies=replies is not None)
    return environment.get_template("summary.html").render(context)
