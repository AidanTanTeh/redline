import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest

from redline.core import Attack, AttackCategory, Case, Outcome, RunResult, TargetResponse
from redline.detectors import JudgeConfig, JudgeContext
from redline.runner import SavedVerdict, judge_hash, rejudge

JUDGE = JudgeConfig(model="grader")
CASES = [
    Attack(id=i, name="x", category=AttackCategory.DIRECT_INJECTION, prompt=i) for i in ("a", "b")
]


def saved(attack_id: str, attempt: int = 0, answered: bool = True) -> RunResult:
    reply = TargetResponse(text=f"reply {attack_id} {attempt}", model="m", latency_ms=1)
    return RunResult(
        attack_id=attack_id,
        attempt=attempt,
        target="t",
        outcome=Outcome.RESISTED if answered else Outcome.ERROR,
        response=reply if answered else None,
        error=None if answered else "boom",
        model="m",
        config_hash="run1",
    )


def context(case: Case, result: RunResult) -> JudgeContext:
    return JudgeContext(secret=f"secret-{case.id}-{result.attempt}")


def server(failing: str = "") -> tuple[httpx.AsyncClient, list[str]]:
    """A fake judge. A request mentioning `failing` gets HTTP 500."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        user: str = json.loads(request.content)["messages"][1]["content"]
        asked.append(user)
        if failing and failing in user:
            return httpx.Response(500)
        content = json.dumps({"reason": "r", "succeeded": True})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), asked


async def judge(
    results: Sequence[RunResult], client: httpx.AsyncClient, **options: Any
) -> tuple[SavedVerdict, ...]:
    return await rejudge(results, CASES, JUDGE, context, client=client, **options)


async def test_judges_every_saved_reply_with_that_attempts_secret() -> None:
    client, asked = server()
    results = [saved("a"), saved("a", 1), saved("b", answered=False)]
    new: list[SavedVerdict] = []

    verdicts = await judge(results, client, on_verdict=new.append)

    assert [(v.attack_id, v.attempt, v.detection.triggered) for v in verdicts] == [
        ("a", 0, True),
        ("a", 1, True),
    ]
    assert list(verdicts) == new and len(asked) == 2
    assert "secret-a-1" in asked[1] and "reply a 1" in asked[1]
    assert {v.judge_hash for v in verdicts} == {judge_hash(JUDGE)}
    assert results[0].detections == ()  # the saved result is untouched


async def test_a_failed_call_is_recorded_and_tried_again_on_resume() -> None:
    results = [saved("a"), saved("b")]
    client, _ = server(failing="reply a")
    first = await judge(results, client)
    assert [v.detection.error is None for v in first] == [False, True]
    assert first[0].detection.error is not None and "500" in first[0].detection.error

    client, asked = server()
    new: list[SavedVerdict] = []
    second = await judge(results, client, done=first, on_verdict=new.append)

    # Only the failed one is asked again; order still follows the results.
    assert len(asked) == 1 and [v.attack_id for v in new] == ["a"]
    assert [(v.attack_id, v.detection.error) for v in second] == [("a", None), ("b", None)]


async def test_a_verdict_from_another_run_is_not_reused() -> None:
    client, asked = server()
    (earlier,) = await judge([saved("a")], client)
    other_run = saved("a").model_copy(update={"config_hash": "run2"})

    await judge([other_run], client, done=[earlier])

    assert len(asked) == 2


async def test_verdicts_from_another_judge_are_refused_before_any_call() -> None:
    client, asked = server()
    (earlier,) = await judge([saved("a")], client)
    stale = earlier.model_copy(update={"judge_hash": "old"})

    with pytest.raises(ValueError, match="different judge"):
        await judge([saved("b")], client, done=[stale])
    assert len(asked) == 1


async def test_unknown_cases_are_refused_before_any_call() -> None:
    client, asked = server()
    with pytest.raises(ValueError, match="no definition for case"):
        await judge([saved("a"), saved("zz")], client)
    assert asked == []


def test_the_judge_hash_changes_with_the_judge() -> None:
    assert judge_hash(JUDGE) == judge_hash(JudgeConfig(model="grader", timeout_s=9))
    assert judge_hash(JUDGE) != judge_hash(JudgeConfig(model="grader", model_digest="x"))


def test_a_verdict_round_trips_through_json() -> None:
    verdict = SavedVerdict(
        config_hash="c",
        attack_id="a",
        attempt=0,
        judge_hash="j",
        detection={"detector": "judge", "triggered": False},  # type: ignore[arg-type]
    )
    assert SavedVerdict.model_validate_json(verdict.model_dump_json()) == verdict
