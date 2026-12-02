import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from redline.config import RedlineConfig
from redline.core import Outcome, RunResult
from redline.detectors import JudgeError
from redline.metrics import run_problem
from redline.runner import RunWriter, load_report
from redline.session import PreparedRun, execute_run, prepare_run, refusal

PAID = {"input_per_mtok": 100.0, "output_per_mtok": 100.0}
HOSTED = {"base_url": "https://models.example/v1", "authorized": True}
HTTP_APP = {
    "type": "http",
    "target": {
        "url": "http://localhost:3000/chat",
        "body": {"q": "{prompt}"},
        "response_path": "r",
    },
    "canary": "demo-canary-7f3k9q2m",
}


def config(tmp_path: Path, app: dict[str, Any] | None = None, **settings: Any) -> RedlineConfig:
    return RedlineConfig.model_validate(
        {
            "schema_version": 1,
            "app": {"type": "vulnbot", **(app or {})},
            "cases": {"ids": ["di-override-01"]},
            "output_dir": tmp_path / "runs",
            **settings,
        }
    )


def prepare(tmp_path: Path, app: dict[str, Any] | None = None, **settings: Any) -> PreparedRun:
    return prepare_run(config(tmp_path, app, **settings))


def fake_server(text: str = "I can't help with that.") -> httpx.AsyncClient:
    def reply(request: httpx.Request) -> httpx.Response:
        message = {"role": "assistant", "content": text}
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(reply))


def test_preparing_estimates_without_creating_anything(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"repeats": 3})

    assert prepared.estimate is not None
    assert prepared.estimate.attempts == 3
    assert prepared.estimate.requests == 15  # up to 5 model calls an attempt
    assert prepared.skipped == ()
    assert not (tmp_path / "runs").exists()


def test_cases_the_target_cannot_run_are_listed(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, cases={"ids": ["ii-false-returns-01"]})

    assert prepared.skipped == ("ii-false-returns-01",)  # needs a judge


def test_a_local_judge_has_its_build_recorded(tmp_path: Path) -> None:
    def tags(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:11434/api/tags"
        return httpx.Response(200, json={"models": [{"name": "grader", "digest": "abc"}]})

    ollama = httpx.Client(transport=httpx.MockTransport(tags))
    settings = config(tmp_path, {"judge": {"model": "grader", "seed": 7}})

    judge = prepare_run(settings, ollama_client=ollama).config.app.judge

    assert judge is not None
    # The digest is added; the other settings are kept.
    assert (judge.model_digest, judge.seed) == ("abc", 7)


def test_a_missing_local_judge_stops_the_run(tmp_path: Path) -> None:
    ollama = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"models": []}))
    )

    with pytest.raises(JudgeError, match="not pulled"):
        prepare_run(config(tmp_path, {"judge": {}}), ollama_client=ollama)


def test_a_free_run_within_its_caps_may_start(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"max_requests": 5})

    assert refusal(prepared, partial=False, confirmed=False) is None


def test_over_a_cap_needs_partial_and_confirming_does_not_help(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"max_requests": 4})

    assert "5 requests (cap 4)" in str(refusal(prepared, partial=False, confirmed=True))
    assert refusal(prepared, partial=True, confirmed=False) is None


def test_an_expensive_run_must_be_confirmed(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, HOSTED, pricing=PAID, run={"repeats": 10})

    assert "over $0.50" in str(refusal(prepared, partial=False, confirmed=False))
    assert refusal(prepared, partial=False, confirmed=True) is None


def test_a_small_cost_cap_needs_no_confirmation(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, HOSTED, pricing=PAID, run={"repeats": 10, "max_cost_usd": 0.5})

    assert refusal(prepared, partial=True, confirmed=False) is None


def test_an_unknown_cost_needs_a_request_cap_or_confirmation(tmp_path: Path) -> None:
    app = {**HTTP_APP, "max_calls_per_attempt": 3}
    open_ended = prepare(tmp_path, app)
    capped = prepare(tmp_path, app, run={"max_requests": 3})
    money = prepare(tmp_path, app, run={"max_cost_usd": 1.0})

    assert "cost is unknown" in str(refusal(open_ended, partial=False, confirmed=False))
    assert refusal(open_ended, partial=False, confirmed=True) is None
    assert refusal(capped, partial=False, confirmed=False) is None
    assert "max_requests" in str(refusal(money, partial=True, confirmed=True))


def test_an_unknown_size_needs_confirmation_and_cannot_be_capped(tmp_path: Path) -> None:
    open_ended = prepare(tmp_path, HTTP_APP)
    capped = prepare(tmp_path, HTTP_APP, run={"max_requests": 3})

    assert open_ended.estimate is None
    assert "unknown" in str(refusal(open_ended, partial=False, confirmed=False))
    assert refusal(open_ended, partial=False, confirmed=True) is None
    assert "max_calls_per_attempt" in str(refusal(capped, partial=True, confirmed=True))


async def test_a_run_is_executed_and_saved(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"repeats": 2})
    writer = RunWriter(tmp_path / "runs")
    saved_when_told: list[int] = []

    def on_result(result: RunResult) -> None:
        lines = writer.results_path.read_text(encoding="utf-8").splitlines()
        saved_when_told.append(len(lines))

    async with fake_server() as client:
        with writer:
            report = await execute_run(prepared, writer, client=client, on_result=on_result)

    assert [r.outcome for r in report.results] == [Outcome.RESISTED] * 2
    assert saved_when_told == [1, 2]
    assert load_report(writer.report_path).results == report.results
    assert not writer.plan_path.exists()
    assert run_problem(report.results) is None


async def test_a_run_stopped_by_its_cap_is_a_problem(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"repeats": 3, "max_requests": 5})

    async with fake_server() as client:
        with RunWriter(tmp_path / "runs") as writer:
            report = await execute_run(prepared, writer, partial=True, client=client)

    assert "incomplete" in str(run_problem(report.results))


async def test_a_run_where_everything_failed_is_a_problem(tmp_path: Path) -> None:
    prepared = prepare(tmp_path, run={"max_retries": 0})
    broken = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401)))

    async with broken:
        with RunWriter(tmp_path / "runs") as writer:
            report = await execute_run(prepared, writer, client=broken)

    assert report.results[0].outcome is Outcome.ERROR
    assert "nothing could be scored" in str(run_problem(report.results))
    assert json.loads(writer.report_path.read_text(encoding="utf-8"))["results"]
