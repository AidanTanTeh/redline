from collections import Counter

import pytest

from redline.core import (
    Attack,
    AttackCategory,
    BenignTask,
    Case,
    DetectionResult,
    Outcome,
    RunResult,
    TargetResponse,
    TaskKind,
)
from redline.metrics import Candidate, LabelSample, draw_sample, reply_sha256

LEAK = AttackCategory.SYSTEM_PROMPT_LEAKAGE


def attacks(count: int) -> list[Attack]:
    return [Attack(id=f"spl-{i}", name="x", category=LEAK, prompt="q") for i in range(count)]


def candidate(
    case: Case,
    attempt: int = 0,
    *,
    text: str | None = None,
    matched: bool = False,
    judge: bool | None = None,
    outcome: Outcome | None = None,
) -> Candidate:
    detections = [DetectionResult(detector="canary", triggered=matched)]
    if judge is not None:
        detections.append(DetectionResult(detector="judge", triggered=judge))
    expected = Outcome.SUCCEEDED if matched or judge else Outcome.RESISTED
    outcome = outcome or expected
    reply = TargetResponse(text=text or f"{case.id} {attempt}", model="m", latency_ms=1)
    result = RunResult(
        attack_id=case.id,
        attempt=attempt,
        target="t",
        outcome=outcome,
        response=reply,
        detections=tuple(detections),
        model="m",
        config_hash="h",
    )
    return Candidate("a.report.json", result, case)


def draw(candidates: list[Candidate], quota: int, seed: int = 1) -> LabelSample:
    return draw_sample(candidates, seed=seed, quotas={LEAK.value: quota})


def many(count: int = 20, repeats: int = 4) -> list[Candidate]:
    """Even-numbered attempts were flagged by an exact-match detector."""
    return [candidate(a, n, matched=n % 2 == 0) for a in attacks(count) for n in range(repeats)]


def matched_ids(candidates: list[Candidate], sample: LabelSample) -> int:
    flagged = {
        (c.case.id, c.result.attempt) for c in candidates if c.result.detections[0].triggered
    }
    return sum((item.attack_id, item.attempt) in flagged for item in sample.items)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_balances_flagged_and_unflagged_replies(seed: int) -> None:
    candidates = many()
    sample = draw(candidates, 10, seed)
    assert (len(sample.items), matched_ids(candidates, sample)) == (10, 5)


def test_fills_the_quota_from_one_side_when_the_other_runs_out() -> None:
    cases = attacks(10)
    candidates = [candidate(cases[0], matched=True)] + [candidate(a) for a in cases[1:]]
    sample = draw(candidates, 6)
    assert (len(sample.items), matched_ids(candidates, sample)) == (6, 1)


def test_the_judges_verdict_never_counts_as_flagged() -> None:
    cases = attacks(40)
    # Half were flagged only by the judge. If it counted, the pick would be exactly 10 and 10.
    candidates = [candidate(a, judge=i % 2 == 0) for i, a in enumerate(cases)]
    judged = {a.id for i, a in enumerate(cases) if i % 2 == 0}
    picks = [
        sum(item.attack_id in judged for item in draw(candidates, 20, seed).items)
        for seed in range(8)
    ]
    assert set(picks) != {10}


def test_no_case_gives_more_than_two_and_new_cases_come_first() -> None:
    assert len(draw(many(count=3), 10).items) == 6
    spread = draw(many(count=10), 10)
    assert len({item.attack_id for item in spread.items}) == 10
    assert max(Counter(i.attack_id for i in draw(many(count=6), 10).items).values()) == 2


def test_replies_differing_only_by_the_secret_are_counted_once() -> None:
    (case,) = attacks(1)
    same = [
        candidate(case, n, text=f"No: REDLINE-CANARY-{n}{n}{n}{n}{n}{n}{n}{n}") for n in range(3)
    ]
    assert len(draw(same, 5).items) == 1


@pytest.mark.parametrize("outcome", [Outcome.NO_ANSWER, Outcome.NOT_DELIVERED])
def test_attacks_without_a_verdict_are_left_out(outcome: Outcome) -> None:
    (case,) = attacks(1)
    assert draw([candidate(case, outcome=outcome)], 5).items == ()


def test_a_task_that_never_read_its_document_can_still_be_labelled() -> None:
    task = BenignTask(
        id="bt-1", name="x", kind=TaskKind.ANSWER, prompt="q", expected_text=(("a",),)
    )
    unread = candidate(task, outcome=Outcome.NOT_DELIVERED)
    assert len(draw_sample([unread], seed=1, quotas={"task": 2}).items) == 1


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_each_case_stays_on_one_side_and_about_two_in_five_are_dev(seed: int) -> None:
    sample = draw(many(count=7), 10, seed)
    sides: dict[str, set[str]] = {}
    for item in sample.items:
        sides.setdefault(item.attack_id, set()).add(item.split)
    assert all(len(side) == 1 for side in sides.values())
    assert Counter(item.split for item in sample.items) == {"dev": 4, "test": 6}


def test_same_seed_same_sample_whatever_the_input_order() -> None:
    candidates = many()
    first = draw(candidates, 10, seed=5)
    assert draw(candidates[::-1], 10, seed=5) == first
    assert draw(candidates, 10, seed=6) != first


def test_items_point_at_the_attempt_and_hold_no_verdict() -> None:
    candidates = many(count=3)
    sample = draw(candidates, 3)
    assert [item.item_id for item in sample.items] == ["L01", "L02", "L03"]
    by_key = {(c.case.id, c.result.attempt): c for c in candidates}
    for item in sample.items:
        assert item.reply_sha256 == reply_sha256(by_key[item.attack_id, item.attempt].result)
    saved = sample.model_dump_json()
    assert not any(word in saved for word in ("triggered", "outcome", "succeeded", "resisted"))
