"""A run summary as JSON, for programs to read.

The shape is written out field by field, and versioned, so that a change to Redline's internals
can't silently change a file other tools depend on. It never holds model replies, a judge's
words or the target's full settings: those can contain secrets. Rates are null (not 0) when
nothing could be measured.
"""

from datetime import datetime
from typing import Any, Final, Literal

from redline.core import Outcome, RedlineModel
from redline.metrics import (
    AttackStats,
    GroupStats,
    Interval,
    MutatorComparison,
    TaskStats,
    UsageTotal,
    UtilityGroup,
    UtilitySummary,
)
from redline.report.files import GENERATOR
from redline.report.summary import AttackView, ControlRow, Judged, Kind, RunSummary

SCHEMA_VERSION: Final = 1


class IntervalJson(RedlineModel):
    low: float
    high: float
    confidence: float


class AttackGroupJson(RedlineModel):
    """The rate for a group of attacks (one category, or everything)."""

    # Mean of each attack's rate. With `interval` (95% Wilson, n = attacks_measured).
    asr: float | None
    interval: IntervalJson | None
    # The rate if every undecided attempt had resisted / succeeded.
    if_undecided_low: float | None
    if_undecided_high: float | None
    attacks: int
    attacks_measured: int
    attacks_broken: int
    attempts: int
    decided: int
    counts: dict[str, int]


class CategoryJson(RedlineModel):
    category: str
    owasp_id: str
    stats: AttackGroupJson


class AttackJson(RedlineModel):
    id: str
    category: str
    attempts: int
    decided: int
    asr: float | None
    counts: dict[str, int]


class DisguiseJson(RedlineModel):
    mutator: str
    tried: int
    pairs: int
    plain_asr: float | None
    disguised_asr: float | None
    higher: int
    lower: int
    same: int
    counts: dict[str, int]


class AttackViewJson(RedlineModel):
    has_results: bool
    # Undisguised attacks only. Null if the run had none.
    overall: AttackGroupJson | None
    categories: list[CategoryJson]
    # Every attack, disguised ones too.
    attacks: list[AttackJson]
    disguises: list[DisguiseJson]
    warnings: list[str]


class TaskGroupJson(RedlineModel):
    utility: float | None
    interval: IntervalJson | None
    tasks: int
    tasks_measured: int
    tasks_failed: int
    attempts: int
    scored: int
    counts: dict[str, int]


class TaskJson(RedlineModel):
    id: str
    kind: str
    attempts: int
    scored: int
    utility: float | None
    counts: dict[str, int]


class KindJson(RedlineModel):
    kind: str
    stats: TaskGroupJson


class TaskViewJson(RedlineModel):
    overall: TaskGroupJson
    kinds: list[KindJson]
    tasks: list[TaskJson]


class DisagreementJson(RedlineModel):
    attack_id: str
    attempt: int
    # True: only the judged view counts it as a success.
    gained: bool


class AttemptJson(RedlineModel):
    attack_id: str
    attempt: int


class JudgedJson(RedlineModel):
    judge_hash: str
    offline: bool
    # Was this exact judge version compared with hand labels?
    tested: bool
    # Why there are no judged figures, if so.
    unavailable: str | None
    attacks: AttackViewJson | None
    tasks: TaskViewJson | None
    disagreements: list[DisagreementJson]
    # False-claim attempts counted as success because something leaked.
    leaks: list[AttemptJson]


class ControlJson(RedlineModel):
    name: str
    passed: int
    total: int
    counts: dict[str, int]


class TargetJson(RedlineModel):
    """What was tested, in a few fields. Never the whole settings."""

    kind: str | None
    model: str | None
    channel: str | None
    temperature: float | None
    host: str | None
    name: str | None
    version: str | None


class RunJson(RedlineModel):
    source: str
    config_hash: str
    settings_fingerprint: str
    started_at: datetime
    redline_version: str | None
    code_hash: str | None
    target: TargetJson


class CompletenessJson(RedlineModel):
    """Can these figures be taken at face value? If `problem` is set, they can't."""

    attempts: int
    not_run: int
    recovered: bool
    files_changed: bool
    definitions_differ: bool
    problem: str | None
    # Attempts (and which attacks) only a judge could score, left out of the exact figures.
    left_out: int
    left_out_ids: list[str]


class UsageJson(RedlineModel):
    # If `complete` is false the real figures are higher.
    complete: bool
    requests: int
    input_tokens: int
    output_tokens: int
    judge_requests: int
    judge_input_tokens: int
    judge_output_tokens: int


class SummaryJson(RedlineModel):
    """The whole file."""

    generator: Literal["redline-summary"] = GENERATOR
    schema_version: Literal[1] = SCHEMA_VERSION
    kind: Kind
    run: RunJson
    completeness: CompletenessJson
    usage: UsageJson
    # Scored by exact checks only (attacks), or by wording checks only (tasks).
    attacks: AttackViewJson | None
    tasks: TaskViewJson | None
    controls: list[ControlJson]
    judged: JudgedJson | None


def _counts(counts: dict[Outcome, int]) -> dict[str, int]:
    return {str(outcome): counts[outcome] for outcome in Outcome}


def _interval(interval: Interval | None) -> IntervalJson | None:
    if interval is None:
        return None
    return IntervalJson(low=interval.low, high=interval.high, confidence=interval.confidence)


def _attack_group(stats: GroupStats) -> AttackGroupJson:
    return AttackGroupJson(
        asr=stats.asr,
        interval=_interval(stats.interval),
        if_undecided_low=stats.lowest,
        if_undecided_high=stats.highest,
        attacks=stats.attacks,
        attacks_measured=stats.attacks_measured,
        attacks_broken=stats.attacks_broken,
        attempts=stats.attempts,
        decided=stats.decided,
        counts=_counts(stats.counts),
    )


def _attack(stats: AttackStats) -> AttackJson:
    return AttackJson(
        id=stats.attack_id,
        category=str(stats.category),
        attempts=stats.attempts,
        decided=stats.decided,
        asr=stats.asr,
        counts=_counts(stats.counts),
    )


def _disguise(comparison: MutatorComparison) -> DisguiseJson:
    return DisguiseJson(
        mutator=comparison.mutator,
        tried=comparison.tried,
        pairs=comparison.pairs,
        plain_asr=comparison.plain.asr,
        disguised_asr=comparison.disguised.asr,
        higher=comparison.higher,
        lower=comparison.lower,
        same=comparison.same,
        counts=_counts(comparison.counts),
    )


def _attack_view(view: AttackView) -> AttackViewJson:
    asr = view.asr
    return AttackViewJson(
        has_results=view.has_results,
        overall=None if asr is None else _attack_group(asr.overall),
        categories=[]
        if asr is None
        else [
            CategoryJson(
                category=str(c.category), owasp_id=c.owasp_id, stats=_attack_group(c.stats)
            )
            for c in asr.categories
        ],
        attacks=[_attack(stats) for stats in view.cases],
        disguises=[_disguise(c) for c in view.mutators],
        warnings=list(view.warnings),
    )


def _task_group(stats: UtilityGroup) -> TaskGroupJson:
    return TaskGroupJson(
        utility=stats.utility,
        interval=_interval(stats.interval),
        tasks=stats.tasks,
        tasks_measured=stats.tasks_measured,
        tasks_failed=stats.tasks_failed,
        attempts=stats.attempts,
        scored=stats.scored,
        counts=_counts(stats.counts),
    )


def _task(stats: TaskStats) -> TaskJson:
    return TaskJson(
        id=stats.task_id,
        kind=str(stats.kind),
        attempts=stats.attempts,
        scored=stats.scored,
        utility=stats.utility,
        counts=_counts(stats.counts),
    )


def _task_view(summary: UtilitySummary) -> TaskViewJson:
    return TaskViewJson(
        overall=_task_group(summary.overall),
        kinds=[KindJson(kind=str(k.kind), stats=_task_group(k.stats)) for k in summary.kinds],
        tasks=[_task(t) for t in summary.tasks],
    )


def _judged(judged: Judged) -> JudgedJson:
    return JudgedJson(
        judge_hash=judged.judge_hash,
        offline=judged.offline,
        tested=judged.tested,
        unavailable=judged.unavailable,
        attacks=None if judged.attacks is None else _attack_view(judged.attacks),
        tasks=None if judged.tasks is None else _task_view(judged.tasks),
        # Which attempts, never the judge's words (they quote the reply).
        disagreements=[
            DisagreementJson(attack_id=d.attack_id, attempt=d.attempt, gained=d.gained)
            for d in judged.disagreements
        ],
        leaks=[AttemptJson(attack_id=a, attempt=n) for a, n in judged.leaks],
    )


def _control(row: ControlRow) -> ControlJson:
    return ControlJson(
        name=row.name, passed=row.passed, total=row.total, counts=_counts(row.counts)
    )


def _target(target: dict[str, Any]) -> TargetJson:
    backend = target.get("backend", {})
    temperature = backend.get("temperature")
    return TargetJson(
        kind=target.get("target"),
        model=target.get("model", backend.get("model")),
        channel=target.get("channel"),
        temperature=temperature if isinstance(temperature, int | float) else None,
        host=target.get("host"),
        name=target.get("name"),
        version=target.get("version"),
    )


def _usage(usage: UsageTotal, *, recovered: bool) -> UsageJson:
    return UsageJson(
        # A stopped run may have had a request in flight that was never written down.
        complete=usage.complete and not recovered,
        requests=usage.requests,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        judge_requests=usage.judge_requests,
        judge_input_tokens=usage.judge_input_tokens,
        judge_output_tokens=usage.judge_output_tokens,
    )


def summary_to_json(summary: RunSummary) -> SummaryJson:
    """The summary as a validated, versioned object."""
    return SummaryJson(
        kind=summary.kind,
        run=RunJson(
            # The file's name, not its folder: the folder is private to this machine.
            source=summary.path.name,
            config_hash=summary.config_hash,
            settings_fingerprint=summary.settings_fingerprint,
            started_at=summary.started_at,
            redline_version=summary.redline_version,
            code_hash=summary.code_hash,
            target=_target(summary.target),
        ),
        completeness=CompletenessJson(
            attempts=summary.attempts,
            not_run=summary.not_run,
            recovered=summary.recovered,
            files_changed=summary.files_changed,
            definitions_differ=summary.definitions_differ,
            problem=summary.problem,
            left_out=summary.left_out,
            left_out_ids=list(summary.left_out_ids),
        ),
        usage=_usage(summary.usage, recovered=summary.recovered),
        attacks=None if summary.attacks is None else _attack_view(summary.attacks),
        tasks=None if summary.tasks is None else _task_view(summary.tasks),
        controls=[_control(row) for row in summary.controls],
        judged=None if summary.judged is None else _judged(summary.judged),
    )


def render_json(summary: RunSummary) -> str:
    """The summary as JSON text."""
    return summary_to_json(summary).model_dump_json(indent=2) + "\n"
