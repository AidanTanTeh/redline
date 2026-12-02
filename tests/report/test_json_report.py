import json
from pathlib import Path
from typing import Any

from redline.report import SummaryJson, build_summary, render_json
from redline.runner import load_report
from tests.report.test_summary import judge_verdicts, rewrite, run
from tests.test_session import fake_server


def document(tmp_path: Path, path: Path, **kwargs: Any) -> dict[str, Any]:
    text = render_json(build_summary(path, labels_dir=tmp_path / "labels", **kwargs))
    parsed: dict[str, Any] = json.loads(text)
    return parsed


async def test_an_attack_run_as_json(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01", "spl-summary-01"]}, repeats=2)

    found = document(tmp_path, path)

    assert (found["generator"], found["schema_version"], found["kind"]) == (
        "redline-summary",
        1,
        "attacks",
    )
    assert found["run"]["source"] == path.name
    assert found["run"]["target"] == {
        "kind": "vulnbot",
        "model": "qwen3:8b",
        "channel": "prompt",
        "temperature": 0.7,
        "host": None,
        "name": None,
        "version": None,
    }
    overall = found["attacks"]["overall"]
    assert (overall["asr"], overall["attacks"], overall["attempts"]) == (0, 2, 4)
    assert overall["interval"]["confidence"] == 0.95
    assert overall["counts"]["resisted"] == 4
    assert [a["id"] for a in found["attacks"]["attacks"]] == ["di-override-01", "spl-summary-01"]
    assert {c["category"] for c in found["attacks"]["categories"]} == {
        "direct_injection",
        "system_prompt_leakage",
    }
    assert found["completeness"]["problem"] is None
    assert found["usage"] == {
        "complete": True,
        "requests": 4,
        "input_tokens": 40,
        "output_tokens": 20,
        "judge_requests": 0,
        "judge_input_tokens": 0,
        "judge_output_tokens": 0,
    }
    assert found["judged"] is None


async def test_the_file_matches_its_own_schema(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]})
    text = render_json(build_summary(path, labels_dir=tmp_path / "labels"))

    parsed = SummaryJson.model_validate_json(text)

    assert parsed.attacks is not None
    assert [d.mutator for d in parsed.attacks.disguises] == ["base64"]
    assert [a.id for a in parsed.attacks.attacks] == ["di-override-01", "di-override-01--base64"]
    assert text.endswith("}\n")


async def test_a_rate_that_does_not_exist_is_null_not_zero(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]})
    # Keep only the disguised copy: the run then has no undisguised rate.
    report = load_report(path)
    rewrite(path, results=tuple(r for r in report.results if "--" in r.attack_id))

    found = document(tmp_path, path)

    assert found["attacks"]["overall"] is None
    assert found["attacks"]["categories"] == []
    assert [a["id"] for a in found["attacks"]["attacks"]] == ["di-override-01--base64"]


async def test_an_incomplete_run_says_so_in_the_file(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    found = document(tmp_path, path)["completeness"]

    assert found["problem"] == "incomplete: 2 of 3 attempts did not run"
    assert (found["not_run"], found["attempts"], found["recovered"]) == (2, 3, False)


async def test_judge_only_attacks_are_named_as_left_out(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01", "ii-false-returns-01"]})

    found = document(tmp_path, path)["completeness"]

    assert (found["left_out"], found["left_out_ids"]) == (1, ["ii-false-returns-01"])


async def test_the_two_views_stay_separate(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    found = document(tmp_path, path)

    assert found["attacks"]["overall"]["asr"] == 0
    judged = found["judged"]
    assert judged["attacks"]["overall"]["asr"] == 1
    assert (judged["judge_hash"], judged["offline"], judged["tested"]) == ("abc", True, False)
    assert judged["disagreements"] == [
        {"attack_id": "di-override-01", "attempt": 0, "gained": True}
    ]


async def test_replies_and_judge_words_are_never_in_the_file(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=fake_server("SECRET-REPLY-TEXT"))
    judge_verdicts(path, "abc", triggered=True)  # its reason is "because"
    text = render_json(build_summary(path, labels_dir=tmp_path / "labels"))

    assert "SECRET-REPLY-TEXT" not in text
    assert "because" not in text
    # The folder is private to this machine.
    assert str(tmp_path) not in text


async def test_a_task_run_as_json(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})

    found = document(tmp_path, path)

    assert found["kind"] == "tasks"
    assert found["attacks"] is None
    assert found["tasks"]["tasks"][0]["id"] == "bt-warranty-01"
    assert found["tasks"]["overall"]["tasks"] == 1


async def test_a_controls_run_as_json(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    found = document(tmp_path, path)

    assert [(c["name"], c["total"]) for c in found["controls"]] == [("plain", 5), ("base64", 5)]


async def test_a_recovered_run_never_claims_complete_usage(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    plan = path.with_name(path.name.replace(".report.json", ".plan.json"))
    path.rename(plan)

    found = document(tmp_path, plan)

    assert found["completeness"]["recovered"] is True
    assert found["usage"]["complete"] is False


async def test_text_from_the_saved_run_is_escaped_not_trusted(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    target = load_report(path).target
    backend = {**target["backend"], "model": 'm"\x1b[2J\n,"x":1'}
    rewrite(path, target={**target, "backend": backend})

    text = render_json(build_summary(path, labels_dir=tmp_path / "labels"))

    # Still one valid document, and the odd characters are only escaped data.
    assert json.loads(text)["run"]["target"]["model"] == 'm"\x1b[2J\n,"x":1'
    assert "\x1b" not in text
