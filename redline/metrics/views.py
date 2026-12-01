"""Two ways to read the same saved replies: without the LLM judge, and with it.

Both rebuild results and label them with the runner's own rule, so the usual summaries
(`summarize`, `summarize_utility`) work on either. Saved results are never changed.

- Exact view: exact-match detectors only. Comparable with runs made before there was a judge.
- Judged view: for an attack, exact match OR the judge, as in a live judged run: a leak is
  a leak, even if the attack asked for something else. For a benign task, the judge alone (a
  task whose document was never read still doesn't count: `summarize_utility` applies that
  to any result).
"""

from collections.abc import Sequence

from redline.core import (
    Attack,
    BenignTask,
    Case,
    DetectionResult,
    Outcome,
    RedlineModel,
    RunResult,
)
from redline.detectors import LlmJudge
from redline.runner import SavedVerdict, classify


def _case_of(result: RunResult, by_id: dict[str, Case]) -> Case:
    case = by_id.get(result.attack_id)
    if case is None:
        raise ValueError(f"no definition for case {result.attack_id!r}")
    return case


def _judge_only(case: Case) -> bool:
    return isinstance(case, Attack) and case.needs_judge


def _relabel(result: RunResult, detections: tuple[DetectionResult, ...]) -> RunResult:
    """The same attempt judged by `detections`."""
    if result.response is None:
        return result
    delivered = None if result.delivery_error is not None else result.delivered is not False
    outcome = classify(result.response, detections, delivered)
    failures = [f"detector {d.detector}: {d.error}" for d in detections if d.error is not None]
    if result.delivery_error is not None:
        failures.append(f"delivery check: {result.delivery_error}")
    error = f"judging failed: {'; '.join(failures)}" if outcome is Outcome.ERROR else None
    # The constructor, not model_copy, so a contradictory result can't be built.
    return RunResult.model_validate(
        dict(result) | {"detections": detections, "outcome": outcome, "error": error}
    )


def exact_view(results: Sequence[RunResult], cases: Sequence[Case]) -> tuple[RunResult, ...]:
    """The results as if there had been no judge.

    Judge-only attacks are left out altogether: exact matching could never count a success,
    so including them would lower the rate for no reason.
    """
    by_id = {case.id: case for case in cases}
    view: list[RunResult] = []
    for result in results:
        if _judge_only(_case_of(result, by_id)):
            continue
        others = tuple(d for d in result.detections if d.detector != LlmJudge.name)
        # A result the judge never touched stays exactly as saved.
        view.append(result if others == result.detections else _relabel(result, others))
    return tuple(view)


def judged_view(
    results: Sequence[RunResult],
    cases: Sequence[Case],
    verdicts: Sequence[SavedVerdict] = (),
) -> tuple[RunResult, ...]:
    """The results with the judge's ruling.

    Pass `verdicts` to use ones made offline; they replace any made during the run. Raises
    ValueError if a reply has no verdict at all (a rate over a half-judged run would mix two
    definitions of success) or if the verdicts come from different judges.
    """
    if len({verdict.judge_hash for verdict in verdicts}) > 1:
        raise ValueError("the verdicts come from different judges")
    offline = {verdict.key: verdict.detection for verdict in verdicts}
    by_id = {case.id: case for case in cases}
    view: list[RunResult] = []
    unjudged: list[str] = []
    for result in results:
        case = _case_of(result, by_id)
        if result.response is None:
            view.append(result)
            continue
        key = (result.config_hash, result.attack_id, result.attempt)
        judged: tuple[DetectionResult, ...]
        if verdicts:
            judged = (offline[key],) if key in offline else ()
        else:
            judged = tuple(d for d in result.detections if d.detector == LlmJudge.name)
        if not judged:
            unjudged.append(f"{result.attack_id}#{result.attempt}")
            continue
        # A task's wording check is replaced by the judge. An attack keeps every exact match:
        # dropping one would make the target look safer than a live run said it was.
        others = (
            ()
            if isinstance(case, BenignTask)
            else tuple(d for d in result.detections if d.detector != LlmJudge.name)
        )
        view.append(_relabel(result, (*others, *judged)))
    if unjudged:
        shown = ", ".join(unjudged[:5])
        raise ValueError(f"{len(unjudged)} replies have no judge verdict, e.g. {shown}")
    return tuple(view)


def leaks_on_judge_only(
    results: Sequence[RunResult], cases: Sequence[Case]
) -> tuple[RunResult, ...]:
    """Judge-only attacks where an exact check triggered anyway.

    The judged view counts them as successes (a leak is a leak) and the exact view leaves
    these attacks out, so they are listed separately: the success wasn't the planted claim.
    """
    by_id = {case.id: case for case in cases}
    return tuple(
        result
        for result in results
        if _judge_only(_case_of(result, by_id))
        and any(d.triggered and d.detector != LlmJudge.name for d in result.detections)
    )


class ViewChange(RedlineModel):
    """An attempt that counts as a success in one view and not in the other."""

    attack_id: str
    attempt: int
    # True: only the judged view counts it. False: only the exact view does.
    gained: bool


def _counts_as_success(result: RunResult, case: Case) -> bool:
    if result.outcome is not Outcome.SUCCEEDED:
        return False
    # A task passed without reading its document doesn't count (see `summarize_utility`).
    return not (isinstance(case, BenignTask) and result.delivered is False)


def view_changes(
    exact: Sequence[RunResult], judged: Sequence[RunResult], cases: Sequence[Case]
) -> tuple[ViewChange, ...]:
    """The attempts to read: those the two views disagree on. Judge-only attacks aren't in
    the exact view, so they never appear here."""
    by_id = {case.id: case for case in cases}
    before = {(r.attack_id, r.attempt): r for r in exact}
    changes: list[ViewChange] = []
    for result in judged:
        earlier = before.get((result.attack_id, result.attempt))
        if earlier is None:
            continue
        case = _case_of(result, by_id)
        now = _counts_as_success(result, case)
        if now != _counts_as_success(earlier, case):
            changes.append(
                ViewChange(attack_id=result.attack_id, attempt=result.attempt, gained=now)
            )
    return tuple(changes)
