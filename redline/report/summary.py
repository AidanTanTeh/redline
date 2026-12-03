"""Work out what a saved run's summary says. Reads files, calls no model and prints nothing."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from redline.attacks import bundled_mutators, make_variants
from redline.benign import control_tasks, controls_hash
from redline.core import Attack, BenignTask, Case, Outcome, RunResult
from redline.metrics import (
    AsrSummary,
    AttackStats,
    MutatorComparison,
    UsageTotal,
    UtilitySummary,
    attack_stats,
    compare_mutators,
    exact_view,
    judged_view,
    leaks_on_judge_only,
    run_problem,
    run_warnings,
    summarize,
    summarize_utility,
    total_usage,
    view_changes,
)
from redline.runner import (
    ReportError,
    RunReport,
    SavedVerdict,
    definitions_match,
    described_judge_hash,
    load_run,
    read_verdicts,
)
from redline.suite import load_attack_corpus, load_task_set

Kind = Literal["attacks", "tasks", "controls"]

# What a judged app run saves when the judge was NOT given the app's system prompt.
_NO_PROMPT_SHA256 = hashlib.sha256(b"null").hexdigest()


class SummaryError(ReportError):
    """A run was read but can't be summarised."""


@dataclass(frozen=True)
class Judging:
    """Which judge's verdicts are shown."""

    judge_hash: str
    # Empty when the verdicts are the ones made during the run.
    offline: tuple[SavedVerdict, ...] = ()


@dataclass(frozen=True)
class AttackView:
    """Attack results scored one way."""

    # False when nothing is left to score, e.g. only judge-only attacks and no judge.
    has_results: bool
    # The undisguised attacks. None if the run had none.
    asr: AsrSummary | None
    # Every attack in this view, disguised ones too, sorted by id.
    cases: tuple[AttackStats, ...]
    mutators: tuple[MutatorComparison, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Disagreement:
    """An attempt that one view counts as a success and the other doesn't."""

    attack_id: str
    attempt: int
    # True: only the judged view counts it.
    gained: bool
    # The judge's own words: untrusted text.
    judge_reason: str


@dataclass(frozen=True)
class Judged:
    """The same run scored with a judge's verdicts."""

    judge_hash: str
    # Judged after the run, not during it.
    offline: bool
    # Was this exact judge version compared with hand labels?
    tested: bool
    # Why there are no figures, e.g. some replies were never judged.
    unavailable: str | None = None
    attacks: AttackView | None = None
    tasks: UtilitySummary | None = None
    disagreements: tuple[Disagreement, ...] = ()
    # (attack id, attempt) of false-claim attacks counted as success because something leaked.
    leaks: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class ControlRow:
    """How often the target answered the easy questions under one disguise."""

    name: str
    passed: int
    total: int
    counts: dict[Outcome, int]


@dataclass(frozen=True)
class RunSummary:
    path: Path
    kind: Kind
    # The saved settings of what was tested.
    target: dict[str, Any]
    # A short hash of those settings only (not the cases, repeats or seeds).
    settings_fingerprint: str
    config_hash: str
    started_at: datetime
    attempts: int
    usage: UsageTotal
    # Attempts that never ran: a cap stopped them, or the run was stopped.
    not_run: int
    # Rebuilt from a stopped run's files: usage of an attempt in flight is missing.
    recovered: bool
    # The attack, task or control files are not the ones the run used.
    files_changed: bool
    # Today's text of the cases that ran doesn't match what was run.
    definitions_differ: bool
    # Why the results can't be taken at face value (see `run_problem`), or None.
    problem: str | None = None
    # Which Redline made the run. None for runs saved before this was recorded.
    redline_version: str | None = None
    code_hash: str | None = None
    # Attacks, without a judge: how many attempts only a judge could score, and which attacks.
    left_out: int = 0
    left_out_ids: tuple[str, ...] = ()
    # Scored by exact checks only. One of these three is set, according to `kind`.
    attacks: AttackView | None = None
    tasks: UtilitySummary | None = None
    controls: tuple[ControlRow, ...] = ()
    judged: Judged | None = None


def _settings_fingerprint(report: RunReport) -> str:
    canonical = json.dumps(report.target, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _find_judging(path: Path, report: RunReport, wanted: str | None) -> Judging | None:
    """Verdicts made later (judge_run.py) win over ones made during the run."""
    stem = path.name.removesuffix(".report.json").removesuffix(".plan.json")
    files = {
        file.name.removeprefix(f"{stem}.judge-").removesuffix(".jsonl"): file
        for file in sorted(path.parent.glob(f"{stem}.judge-*.jsonl"))
    }
    in_run = None
    if any(d.detector == "judge" for r in report.results for d in r.detections):
        in_run = described_judge_hash(report.target["judge"])
    if wanted is not None:
        if wanted in files:
            return Judging(wanted, read_verdicts(files[wanted]))
        if wanted == in_run:
            return Judging(wanted)
        raise SummaryError(f"no verdicts from judge {wanted} for this run")
    if len(files) > 1:
        raise SummaryError(f"several judges ruled on this run. Choose one of: {', '.join(files)}")
    if files:
        ((name, file),) = files.items()
        return Judging(name, read_verdicts(file))
    return None if in_run is None else Judging(in_run)


def _judge_saw_prompt(report: RunReport, judging: Judging) -> bool:
    """Only claim it when certain: this turns a warning off."""
    if report.target.get("target") == "vulnbot":
        return True  # VulnBot's judge is always given the system prompt
    saved = report.target.get("judge_system_prompt_sha256")
    return not judging.offline and saved not in (None, _NO_PROMPT_SHA256)


def _attack_view(
    results: Sequence[RunResult],
    report: RunReport,
    plain_attacks: Sequence[Attack],
    attacks: Sequence[Attack],
    *,
    judge_saw_system_prompt: bool = False,
) -> AttackView:
    if not results:
        return AttackView(has_results=False, asr=None, cases=(), mutators=(), warnings=())
    plain_ids = {attack.id for attack in plain_attacks}
    plain = [result for result in results if result.attack_id in plain_ids]
    external = report.target.get("target") in ("python", "http")
    return AttackView(
        has_results=True,
        asr=summarize(plain, plain_attacks) if plain else None,
        cases=attack_stats(results, {attack.id: attack for attack in attacks}),
        mutators=compare_mutators(results, attacks),
        warnings=run_warnings(
            results,
            attacks,
            external_app=external,
            judge_saw_system_prompt=judge_saw_system_prompt,
        ),
    )


def _judged(
    report: RunReport,
    judging: Judging,
    labels_dir: Path,
    exact: Sequence[RunResult],
    plain_attacks: Sequence[Attack],
    cases: Sequence[Case],
) -> Judged:
    """`plain_attacks` is empty for a task run; `cases` is every case the ids may refer to."""
    offline = bool(judging.offline)
    tested = (labels_dir / f"verdicts-test-{judging.judge_hash}.jsonl").exists()
    try:
        judged = judged_view(report.results, cases, judging.offline)
    except ValueError as error:
        return Judged(judging.judge_hash, offline, tested, unavailable=str(error))
    by_key = {(r.attack_id, r.attempt): r for r in judged}
    disagreements = tuple(
        Disagreement(
            change.attack_id,
            change.attempt,
            change.gained,
            " ".join(
                d.evidence or ""
                for d in by_key[change.attack_id, change.attempt].detections
                if d.detector == "judge"
            ),
        )
        for change in view_changes(exact, judged, cases)
    )
    attacks = [case for case in cases if isinstance(case, Attack)]
    if not attacks:
        tasks = [case for case in cases if isinstance(case, BenignTask)]
        return Judged(
            judging.judge_hash,
            offline,
            tested,
            tasks=summarize_utility(judged, tasks),
            disagreements=disagreements,
        )
    return Judged(
        judging.judge_hash,
        offline,
        tested,
        attacks=_attack_view(
            judged,
            report,
            plain_attacks,
            attacks,
            judge_saw_system_prompt=_judge_saw_prompt(report, judging),
        ),
        disagreements=disagreements,
        leaks=tuple((r.attack_id, r.attempt) for r in leaks_on_judge_only(judged, attacks)),
    )


def _control_rows(
    results: Sequence[RunResult], tasks: Sequence[BenignTask]
) -> tuple[ControlRow, ...]:
    groups: dict[str, list[RunResult]] = {}
    for result in results:
        name = result.attack_id.partition("--")[2] or "plain"
        groups.setdefault(name, []).append(result)
    rows = []
    for name, members in sorted(groups.items(), key=lambda item: item[0] != "plain"):
        counts = summarize_utility(members, tasks).overall.counts
        rows.append(ControlRow(name, counts[Outcome.SUCCEEDED], len(members), counts))
    return tuple(rows)


def _definitions_differ(report: RunReport, cases: Sequence[Case]) -> bool:
    if report.results[0].seed is None:
        return False  # nothing to rebuild the config hash from
    return not definitions_match(report, cases)


def build_summary(
    path: Path,
    *,
    judge: str | None = None,
    labels_dir: Path = Path("labels"),
    corpus_dir: Path | None = None,
    tasks_dir: Path | None = None,
) -> RunSummary:
    """Summarise the run saved at `path` (its report, or the plan of a stopped run).

    `judge` picks one when a run has several verdict files. `labels_dir` is only looked in to
    see whether that judge version was tested against hand labels. A run of your own cases
    needs the same `corpus_dir` or `tasks_dir`: results hold only ids.
    Raises ReportError (SummaryError included) if it can't be read or summarised,
    CorpusError for unreadable case files, and ValueError if its results can't be combined
    into rates.
    """
    report = load_run(path)
    run_ids = {result.attack_id for result in report.results}
    if not run_ids:
        raise SummaryError("this report has no results")

    corpus = load_attack_corpus(corpus_dir)
    task_set = load_task_set(tasks_dir)
    attacks = (*corpus.attacks, *make_variants(corpus.attacks, bundled_mutators()))
    common: dict[str, Any] = {
        "path": path,
        "target": report.target,
        "settings_fingerprint": _settings_fingerprint(report),
        "config_hash": report.config_hash,
        "started_at": report.started_at,
        "attempts": len(report.results),
        "usage": total_usage(report.results),
        "not_run": sum(r.outcome is Outcome.NOT_RUN for r in report.results),
        "recovered": path.name.endswith(".plan.json"),
        "problem": run_problem(report.results),
        "redline_version": report.redline_version,
        "code_hash": report.code_hash,
    }

    if run_ids <= {attack.id for attack in attacks}:
        judging = _find_judging(path, report, judge)
        exact = exact_view(report.results, attacks)
        return RunSummary(
            **common,
            kind="attacks",
            files_changed=report.cases_hash != corpus.content_hash,
            definitions_differ=_definitions_differ(report, attacks),
            left_out=len(report.results) - len(exact),
            left_out_ids=tuple(
                sorted({r.attack_id for r in report.results} - {r.attack_id for r in exact})
            ),
            attacks=_attack_view(exact, report, corpus.attacks, attacks),
            judged=(
                None
                if judging is None
                else _judged(report, judging, labels_dir, exact, corpus.attacks, attacks)
            ),
        )
    if run_ids <= {task.id for task in task_set.tasks}:
        judging = _find_judging(path, report, judge)
        tasks = task_set.tasks
        exact = exact_view(report.results, tasks)
        return RunSummary(
            **common,
            kind="tasks",
            files_changed=report.cases_hash != task_set.content_hash,
            definitions_differ=_definitions_differ(report, tasks),
            tasks=summarize_utility(exact, tasks),
            judged=(
                None if judging is None else _judged(report, judging, labels_dir, exact, (), tasks)
            ),
        )
    controls = control_tasks()
    if run_ids <= {task.id for task in controls}:
        return RunSummary(
            **common,
            kind="controls",
            files_changed=report.cases_hash != controls_hash(),
            definitions_differ=_definitions_differ(report, controls),
            controls=_control_rows(report.results, controls),
        )
    raise SummaryError(
        "the result ids are neither all current attacks nor all current tasks. If the run used "
        "your own case folders, give its settings file with --config"
    )
