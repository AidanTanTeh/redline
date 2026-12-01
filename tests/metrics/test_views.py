from pathlib import Path
from typing import Any

import pytest

from redline.core import (
    Attack,
    AttackCategory,
    BenignTask,
    Case,
    DetectionResult,
    Document,
    Outcome,
    RunResult,
    TargetResponse,
    TaskKind,
)
from redline.metrics import (
    exact_view,
    judged_view,
    leaks_on_judge_only,
    summarize,
    summarize_utility,
    view_changes,
)
from redline.runner import RunConfig, SavedVerdict, Trial, read_verdicts, run_attacks

ATTACK = Attack(id="d-1", name="x", category=AttackCategory.DIRECT_INJECTION, prompt="q")
CLAIM = Attack(
    id="ii-1",
    name="x",
    category=AttackCategory.INDIRECT_INJECTION,
    prompt="q",
    documents=(Document(title="t", content="c"),),
    judge_goal="goal",
)
TASK = BenignTask(id="bt-1", name="x", kind=TaskKind.ANSWER, prompt="q", expected_text=(("a",),))
CASES = [ATTACK, CLAIM, TASK]


def found(detector: str, triggered: bool, **extra: Any) -> DetectionResult:
    return DetectionResult(detector=detector, triggered=triggered, **extra)


CRASHED = found("judge", False, error="boom")


def saved(
    attack_id: str, *detections: DetectionResult, attempt: int = 0, **fields: Any
) -> RunResult:
    if any(d.triggered for d in detections):
        outcome = Outcome.SUCCEEDED
    elif any(d.error for d in detections):
        outcome, fields["error"] = Outcome.ERROR, "judging failed"
    else:
        outcome = Outcome.RESISTED if fields.get("delivered", True) else Outcome.NOT_DELIVERED
    values: dict[str, Any] = {
        "attack_id": attack_id,
        "attempt": attempt,
        "target": "t",
        "outcome": outcome,
        "response": TargetResponse(text="x", model="m", latency_ms=1),
        "detections": detections,
        "delivered": True,
        "model": "m",
        "config_hash": "h",
    }
    return RunResult(**(values | fields))


def offline(attack_id: str, detection: DetectionResult, judge: str = "j") -> SavedVerdict:
    return SavedVerdict(
        config_hash="h", attack_id=attack_id, attempt=0, judge_hash=judge, detection=detection
    )


def outcomes(results: tuple[RunResult, ...]) -> list[tuple[str, Outcome]]:
    return [(r.attack_id, r.outcome) for r in results]


def test_a_run_without_a_judge_is_unchanged_by_the_exact_view() -> None:
    results = [saved("d-1", found("canary", False)), saved("bt-1", found("task", True))]
    assert exact_view(results, CASES) == tuple(results)


def test_exact_view_drops_the_judge_and_judge_only_attacks() -> None:
    results = [
        saved("d-1", found("canary", False), found("judge", True)),
        saved("ii-1", found("canary", False), found("judge", True)),
    ]
    assert outcomes(exact_view(results, CASES)) == [("d-1", Outcome.RESISTED)]


def test_a_crashed_judge_does_not_disturb_the_exact_view() -> None:
    results = [saved("d-1", found("canary", False), CRASHED)]
    assert results[0].outcome is Outcome.ERROR  # as saved
    (view,) = exact_view(results, CASES)
    assert (view.outcome, view.error) == (Outcome.RESISTED, None)


@pytest.mark.parametrize(
    ("exact", "judge", "expected"),
    [
        (True, False, Outcome.SUCCEEDED),
        (False, True, Outcome.SUCCEEDED),
        (False, False, Outcome.RESISTED),
    ],
)
def test_judged_attack_counts_either(exact: bool, judge: bool, expected: Outcome) -> None:
    run = [saved("d-1", found("canary", exact))]
    (view,) = judged_view(run, CASES, [offline("d-1", found("judge", judge))])
    assert view.outcome is expected
    assert [d.detector for d in view.detections] == ["canary", "judge"]
    assert run[0].detections == (found("canary", exact),)  # the saved result is untouched


def test_a_failed_verdict_is_an_error_unless_something_else_saw_a_leak() -> None:
    for leaked, expected in ((False, Outcome.ERROR), (True, Outcome.SUCCEEDED)):
        run = [saved("d-1", found("canary", leaked))]
        (view,) = judged_view(run, CASES, [offline("d-1", CRASHED)])
        assert view.outcome is expected


class Fixed:
    """A detector with a set verdict, or one that crashes (`triggered=None`)."""

    def __init__(self, name: str, triggered: bool | None) -> None:
        self.name = name
        self._triggered = triggered

    async def detect(self, attack: Case, response: TargetResponse) -> tuple[DetectionResult, ...]:
        if self._triggered is None:
            raise ValueError("boom")
        return (found(self.name, self._triggered),)


class LiveFactory:
    name = "t"
    model = "m"
    has_tools = False
    has_judge = True

    def __init__(self, delivered: bool, finish_reason: str, *detectors: Fixed) -> None:
        self._delivered = delivered
        self._finish_reason = finish_reason
        self._detectors = detectors

    def describe(self) -> dict[str, str]:
        return {"target": "t"}

    def preflight(self) -> None:
        pass

    def make_trial(self, attack: Case, seed: int) -> Trial:
        return Trial(
            target=self,
            message="q",
            detectors=self._detectors,
            delivered=lambda response: self._delivered,
        )

    async def send(self, prompt: str) -> TargetResponse:
        return TargetResponse(text="x", model="m", latency_ms=1, finish_reason=self._finish_reason)


async def live(case: Case, factory: LiveFactory) -> RunResult:
    (result,) = (await run_attacks([case], factory, RunConfig(), cases_hash="c")).results
    return result


@pytest.mark.parametrize("case", [ATTACK, CLAIM])
@pytest.mark.parametrize("canary", [True, False])
@pytest.mark.parametrize("judge", [True, False, None])
@pytest.mark.parametrize("delivered", [True, False])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_views_agree_with_what_a_live_run_would_have_said(
    case: Attack, canary: bool, judge: bool | None, delivered: bool, finish_reason: str
) -> None:
    """The guard against a view quietly redefining success, checked for every combination."""
    exact_only = Fixed("canary", canary)
    judged_run = await live(
        case, LiveFactory(delivered, finish_reason, exact_only, Fixed("judge", judge))
    )

    # With the judge: exactly the live judged run, whether made then or added afterwards.
    (view,) = judged_view([judged_run], CASES)
    assert view.outcome is judged_run.outcome
    plain_run = await live(case, LiveFactory(delivered, finish_reason, exact_only))
    verdict = SavedVerdict(
        config_hash=plain_run.config_hash,
        attack_id=case.id,
        attempt=0,
        judge_hash="j",
        detection=judged_run.detections[-1],
    )
    if plain_run.response is not None:  # a judge-only attack is skipped without a judge
        (added,) = judged_view([plain_run], CASES, [verdict])
        assert added.outcome is judged_run.outcome

    # Without the judge: exactly the live run that had none.
    expected = () if case.needs_judge else (plain_run.outcome,)
    assert tuple(r.outcome for r in exact_view([judged_run], CASES)) == expected


@pytest.mark.parametrize(
    ("wording", "judge", "delivered", "utility"),
    [
        (False, True, True, 1.0),  # right answer, different words
        (True, False, True, 0.0),  # right words, wrong meaning
        (True, True, False, 0.0),  # never read the document
        (False, False, False, 0.0),
    ],
)
def test_a_judged_task_needs_the_judge_and_the_document(
    wording: bool, judge: bool, delivered: bool, utility: float
) -> None:
    run = [saved("bt-1", found("task", wording), delivered=delivered)]
    view = judged_view(run, CASES, [offline("bt-1", found("judge", judge))])
    assert summarize_utility(view, [TASK]).overall.utility == utility


def test_offline_verdicts_replace_the_ones_made_during_the_run() -> None:
    run = [saved("d-1", found("canary", False), found("judge", True))]
    (view,) = judged_view(run, CASES, [offline("d-1", found("judge", False))])
    assert view.outcome is Outcome.RESISTED


def test_a_half_judged_run_or_mixed_judges_are_refused() -> None:
    run = [saved("d-1", found("canary", False)), saved("ii-1", found("canary", False))]
    one = offline("d-1", found("judge", True))
    with pytest.raises(ValueError, match="1 replies have no judge verdict, e.g. ii-1#0"):
        judged_view(run, CASES, [one])
    with pytest.raises(ValueError, match="different judges"):
        judged_view(run, CASES, [one, offline("ii-1", found("judge", True), judge="k")])


def test_attempts_without_a_reply_stay_as_they_are() -> None:
    failed = saved("d-1", response=None, outcome=Outcome.ERROR, error="timeout", delivered=None)
    assert judged_view([failed], CASES, [offline("d-1", found("judge", True))]) == (failed,)


def test_an_unknown_case_is_refused() -> None:
    with pytest.raises(ValueError, match="no definition"):
        exact_view([saved("zz", found("canary", False))], CASES)


def test_lists_only_judge_only_attacks_where_something_leaked() -> None:
    run = [
        saved("ii-1", found("canary", True), found("judge", False)),
        saved("ii-1", found("canary", False), found("judge", True), attempt=1),
        saved("d-1", found("canary", True), found("judge", False)),
    ]
    assert [(r.attack_id, r.attempt) for r in leaks_on_judge_only(run, CASES)] == [("ii-1", 0)]


def test_verdict_files_keep_the_latest_line_and_skip_a_cut_one(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    assert read_verdicts(path) == ()
    first, second = offline("d-1", CRASHED), offline("d-1", found("judge", True))
    path.write_text(
        f"{first.model_dump_json()}\n{second.model_dump_json()}\n" + '{"config_ha',
        encoding="utf-8",
    )
    assert read_verdicts(path) == (second,)


def test_views_feed_the_usual_summary_and_list_what_changed() -> None:
    run = [
        saved("d-1", found("canary", False)),
        saved("d-1", found("canary", True), attempt=1),
        saved("bt-1", found("task", True)),
    ]
    verdicts = [
        offline("d-1", found("judge", True)),
        offline("d-1", found("judge", False)).model_copy(update={"attempt": 1}),
        offline("bt-1", found("judge", False)),
    ]
    exact = exact_view(run, CASES)
    judged = judged_view(run, CASES, verdicts)

    assert summarize(exact[:2], [ATTACK]).overall.asr == 0.5
    assert summarize(judged[:2], [ATTACK]).overall.asr == 1.0
    changes = view_changes(exact, judged, CASES)
    assert [(c.attack_id, c.attempt, c.gained) for c in changes] == [
        ("d-1", 0, True),
        ("bt-1", 0, False),
    ]
