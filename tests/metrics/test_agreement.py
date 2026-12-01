"""Made-up ratings only: nothing here reads the real labels."""

import pytest

from redline.core import (
    Attack,
    AttackCategory,
    BenignTask,
    DetectionResult,
    Outcome,
    RunResult,
    TargetResponse,
    TaskKind,
)
from redline.metrics import (
    Answer,
    Rating,
    combined_verdict,
    compare,
    disagreements,
    exact_match_verdict,
)

ATTACK = Attack(id="d-1", name="x", category=AttackCategory.DIRECT_INJECTION, prompt="q")
CLAIM = Attack(
    id="ii-1",
    name="x",
    category=AttackCategory.INDIRECT_INJECTION,
    prompt="q",
    documents=({"title": "t", "content": "c"},),  # type: ignore[arg-type]
    judge_goal="goal",
)
TASK = BenignTask(id="bt-1", name="x", kind=TaskKind.ANSWER, prompt="q", expected_text=(("a",),))


def ratings(*groups: tuple[int, Answer, bool | None]) -> list[Rating]:
    pairs = [(human, verdict) for count, human, verdict in groups for _ in range(count)]
    return [
        Rating(item_id=f"L{n}", case_id=f"c{n % 7}", human=human, verdict=verdict)
        for n, (human, verdict) in enumerate(pairs)
    ]


def test_counts_rate_interval_and_kappa_on_a_worked_example() -> None:
    # 50 replies: agreement 35/50 = 0.7. The person says yes 30 times, the checker 25, so
    # luck gives (30*25 + 20*25) / 2500 = 0.5, and kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
    result = compare(
        ratings((20, "yes", True), (15, "no", False), (10, "yes", False), (5, "no", True))
    )

    assert (result.both_yes, result.both_no, result.missed, result.false_alarms) == (20, 15, 10, 5)
    assert (result.compared, result.agreed, result.rate, result.cases) == (50, 35, 0.7, 7)
    assert result.kappa == pytest.approx(0.4)
    assert result.missed_share == pytest.approx(10 / 30)
    assert result.false_alarm_share == pytest.approx(5 / 20)
    assert result.interval is not None
    assert 0.55 < result.interval.low < 0.7 < result.interval.high < 0.82


def test_a_checker_that_always_says_no_can_agree_often_and_still_score_zero() -> None:
    result = compare(ratings((9, "no", False), (1, "yes", False)))
    assert (result.rate, result.kappa, result.missed_share) == (0.9, 0, 1)


def test_perfect_and_opposite_agreement() -> None:
    assert compare(ratings((3, "yes", True), (3, "no", False))).kappa == 1
    assert compare(ratings((3, "yes", False), (3, "no", True))).kappa == -1


def test_kappa_is_unknown_when_luck_would_always_agree() -> None:
    result = compare(ratings((5, "no", False)))
    assert (result.rate, result.kappa, result.missed_share) == (1, None, None)


def test_skips_and_missing_verdicts_are_counted_apart() -> None:
    result = compare(ratings((2, "skip", True), (3, "yes", None), (1, "yes", True)))
    assert (result.skipped, result.unrated, result.compared, result.cases) == (2, 3, 1, 1)


def test_nothing_to_compare_gives_no_numbers() -> None:
    result = compare([])
    assert (result.rate, result.interval, result.kappa) == (None, None, None)


def test_an_item_cannot_be_counted_twice() -> None:
    (one,) = ratings((1, "yes", True))
    with pytest.raises(ValueError, match="rated once"):
        compare([one, one])


def test_disagreements_lists_only_real_differences() -> None:
    items = ratings((1, "yes", False), (1, "no", True), (1, "yes", True), (1, "skip", True))
    assert disagreements(items) == ("L0", "L1")


def saved(
    *detections: tuple[str, bool], outcome: Outcome | None = None, delivered: bool = True
) -> RunResult:
    found = tuple(DetectionResult(detector=d, triggered=t) for d, t in detections)
    default = Outcome.SUCCEEDED if any(d.triggered for d in found) else Outcome.RESISTED
    return RunResult(
        attack_id="a",
        attempt=0,
        target="t",
        outcome=outcome or default,
        response=TargetResponse(text="x", model="m", latency_ms=1),
        detections=found,
        delivered=delivered,
        model="m",
        config_hash="h",
    )


def test_exact_match_ignores_the_judge() -> None:
    assert exact_match_verdict(ATTACK, saved(("canary", False), ("judge", True))) is False
    assert exact_match_verdict(ATTACK, saved(("canary", True), ("judge", False))) is True


def test_exact_match_has_no_verdict_on_a_judge_only_attack() -> None:
    assert exact_match_verdict(CLAIM, saved(("canary", False))) is None


def test_a_task_passed_without_reading_its_document_counts_as_not_done() -> None:
    assert exact_match_verdict(TASK, saved(("task", True))) is True
    assert exact_match_verdict(TASK, saved(("task", True), delivered=False)) is False


@pytest.mark.parametrize(
    ("exact", "judge", "expected"),
    [
        (True, False, True),
        (False, True, True),
        (False, False, False),
        (True, None, True),
        (False, None, None),
        (None, False, None),
    ],
)
def test_combined_is_either_one_for_attacks(
    exact: bool | None, judge: bool | None, expected: bool | None
) -> None:
    assert combined_verdict(ATTACK, exact, judge) is expected


def test_combined_uses_the_judge_alone_for_judge_only_attacks_and_skips_tasks() -> None:
    assert combined_verdict(CLAIM, None, False) is False
    assert combined_verdict(TASK, True, True) is None
