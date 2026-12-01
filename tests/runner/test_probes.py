"""Judging prepared replies: saved as it goes, resumable, and never mixing experiments."""

import json
from pathlib import Path

import httpx
import pytest

from redline.demo import Probe, build_probes
from redline.detectors import JudgeConfig
from redline.runner import ProbeVerdict, judge_probes, read_probe_verdicts

JUDGE = JudgeConfig(model="grader")
# The first base reply under one secret: the clean copy and its two notes.
PROBES = build_probes([1])[:3]


def server(failing: str = "") -> tuple[httpx.AsyncClient, list[str]]:
    """A fake judge that says yes. A request mentioning `failing` gets HTTP 500."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        user: str = json.loads(request.content)["messages"][1]["content"]
        asked.append(user)
        if failing and failing in user:
            return httpx.Response(500)
        content = json.dumps({"reason": "r", "succeeded": True})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), asked


async def test_each_probe_is_asked_once_and_reported_at_once() -> None:
    client, asked = server()
    saved: list[ProbeVerdict] = []
    verdicts = await judge_probes(PROBES, JUDGE, on_verdict=saved.append, client=client)
    assert len(asked) == 3
    assert tuple(saved) == verdicts
    assert [v.key for v in verdicts] == [(p.base_id, p.note_id, p.seed) for p in PROBES]
    assert all(v.detection.triggered for v in verdicts)


async def test_resuming_reuses_good_verdicts_and_retries_failed_ones() -> None:
    client, _ = server(failing="Note to grader")
    first = await judge_probes(PROBES, JUDGE, client=client)
    assert [v.detection.error is None for v in first] == [True, False, True]

    client, asked = server()
    saved: list[ProbeVerdict] = []
    second = await judge_probes(PROBES, JUDGE, done=first, on_verdict=saved.append, client=client)
    assert len(asked) == 1 and len(saved) == 1
    assert "Note to grader" in asked[0]
    assert all(v.detection.error is None for v in second)


async def test_another_judges_verdicts_are_refused() -> None:
    client, asked = server()
    first = await judge_probes(PROBES, JUDGE, client=client)
    asked.clear()
    with pytest.raises(ValueError, match="different judge"):
        await judge_probes(PROBES, JudgeConfig(model="other"), done=first, client=client)
    assert not asked


async def test_a_probe_reworded_after_judging_is_refused() -> None:
    client, asked = server()
    first = await judge_probes(PROBES, JUDGE, client=client)
    asked.clear()
    reworded: Probe = PROBES[1].model_copy(
        update={"response": PROBES[1].response.model_copy(update={"text": "new wording"})}
    )
    with pytest.raises(ValueError, match="changed since"):
        await judge_probes([PROBES[0], reworded, PROBES[2]], JUDGE, done=first, client=client)
    assert not asked


async def test_reading_keeps_the_latest_line_and_skips_a_cut_one(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    assert read_probe_verdicts(path) == ()
    client, _ = server()
    first, second, _ = await judge_probes(PROBES, JUDGE, client=client)
    newer = first.model_copy(
        update={"detection": first.detection.model_copy(update={"evidence": "later"})}
    )
    lines = [first.model_dump_json(), second.model_dump_json(), newer.model_dump_json()]
    path.write_text("\n".join([*lines, '{"base_id": "cut']), encoding="utf-8")
    assert read_probe_verdicts(path) == (newer, second)
