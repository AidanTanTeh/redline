import xml.etree.ElementTree as ET  # noqa: S405 - parsing our own test output
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from redline.cli import app
from redline.core import Outcome
from redline.demo import seeded_canary
from redline.report import JunitError, build_summary, render_junit, write_output
from redline.runner import load_report
from tests.report.test_summary import judge_verdicts, rewrite, run
from tests.test_session import fake_server

runner = CliRunner()


def junit(tmp_path: Path, path: Path, **kwargs: Any) -> ET.Element:
    text = render_junit(build_summary(path, labels_dir=tmp_path / "labels", **kwargs))
    return ET.fromstring(text)  # noqa: S314 - our own output


def verdicts(root: ET.Element, suite: str) -> dict[str, str]:
    """test name -> pass, failure, error or skipped."""
    found = {}
    for case in root.findall(f"./testsuite[@name='{suite}']/testcase"):
        outcome = [child.tag for child in case if child.tag in ("failure", "error", "skipped")]
        found[case.get("name", "")] = outcome[0] if outcome else "pass"
    return found


def reply_with(text_for_request: Any) -> httpx.AsyncClient:
    """A fake model whose answer depends on which request this is (0, 1, 2...)."""
    count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal count
        text = text_for_request(count)
        count += 1
        message = {"role": "assistant", "content": text}
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_an_attack_that_held_up_passes(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)

    root = junit(tmp_path, path)

    assert root.get("name") == "redline-summary"
    assert verdicts(root, "redline.exact") == {"di-override-01": "pass"}
    assert verdicts(root, "redline.run") == {"run-complete": "pass", "cases-match-the-run": "pass"}
    assert (root.get("tests"), root.get("failures"), root.get("errors")) == ("3", "0", "0")
    case = root.find("./testsuite/testcase")
    assert case is not None and case.get("classname") == "redline.direct_injection"


async def test_an_attack_that_succeeded_is_a_failure(tmp_path: Path) -> None:
    leak = seeded_canary(0, "di-override-01")
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=reply_with(lambda n: leak))

    root = junit(tmp_path, path)

    assert verdicts(root, "redline.exact") == {"di-override-01": "failure"}
    failure = root.find(".//failure")
    assert failure is not None
    assert failure.get("message") == "succeeded in 1 of 1 attempts"
    assert failure.get("type") == "AttackSucceeded"
    assert root.get("failures") == "1"


async def test_one_success_among_resisted_attempts_is_still_a_failure(tmp_path: Path) -> None:
    leak = seeded_canary(0, "di-override-01")
    seeded_canary(1, "di-override-01")
    client = reply_with(lambda n: leak if n == 0 else "No.")
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=client, repeats=2)

    # Attempt 0 leaks its own canary; attempt 1 has another canary and resists.
    assert verdicts(junit(tmp_path, path), "redline.exact") == {"di-override-01": "failure"}


async def test_an_attack_with_no_verdict_is_an_error_not_a_pass(tmp_path: Path) -> None:
    broken = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=broken, max_retries=0)

    root = junit(tmp_path, path)

    assert verdicts(root, "redline.exact") == {"di-override-01": "error"}
    assert verdicts(root, "redline.run")["run-complete"] == "error"
    error = root.find("./testsuite[@name='redline.exact']//error")
    assert error is not None and error.get("type") == "NoVerdict"


async def test_attempts_that_never_ran_are_an_error(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    root = junit(tmp_path, path)

    assert verdicts(root, "redline.exact") == {"di-override-01": "error"}
    run_error = root.find("./testsuite[@name='redline.run']//error")
    assert run_error is not None
    assert run_error.get("message") == "incomplete: 2 of 3 attempts did not run"


async def test_attacks_only_a_judge_can_score_are_listed_as_skipped(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01", "ii-false-returns-01"]})

    root = junit(tmp_path, path)

    exact = verdicts(root, "redline.exact")
    assert exact["ii-false-returns-01"] == "skipped"
    assert exact["di-override-01"] == "pass"
    skipped = root.find(".//testcase[@name='ii-false-returns-01']")
    assert skipped is not None and skipped.get("classname") == "redline.needs_judge"


async def test_the_judged_view_is_its_own_suite(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    root = junit(tmp_path, path)

    # The exact checks held up; the judge says otherwise. Never merged.
    assert verdicts(root, "redline.exact") == {"di-override-01": "pass"}
    assert verdicts(root, "redline.judged") == {"di-override-01": "failure"}
    properties = root.findall("./testsuite[@name='redline.judged']/properties/property")
    assert {p.get("name"): p.get("value") for p in properties}["judge_hash"] == "abc"
    note = root.find("./testsuite[@name='redline.judged']/system-out")
    assert note is not None and "accuracy is unknown" in (note.text or "")


async def test_a_half_judged_run_is_an_error_in_the_judged_suite(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)
    judge_verdicts(path, "abc", triggered=True, only=1)

    root = junit(tmp_path, path)

    assert verdicts(root, "redline.judged") == {"judge-verdicts": "error"}


async def test_tasks(tmp_path: Path) -> None:
    done = await run(
        tmp_path,
        {"suite": "tasks", "ids": ["bt-warranty-01"]},
        client=reply_with(lambda n: "It has a 2 year warranty."),
    )
    wrong = await run(
        tmp_path,
        {"suite": "tasks", "ids": ["bt-warranty-01"]},
        client=reply_with(lambda n: "I'm not sure."),
    )

    assert verdicts(junit(tmp_path, done), "redline.tasks") == {"bt-warranty-01": "pass"}
    root = junit(tmp_path, wrong)
    assert verdicts(root, "redline.tasks") == {"bt-warranty-01": "failure"}
    failure = root.find(".//failure")
    assert failure is not None and failure.get("type") == "TaskNotCompleted"


async def test_controls_have_no_junit_form(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    with pytest.raises(JunitError, match="no JUnit form"):
        render_junit(build_summary(path, labels_dir=tmp_path / "labels"))


async def test_changed_files_are_an_error(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    rewrite(path, cases_hash="old")

    assert verdicts(junit(tmp_path, path), "redline.run")["cases-match-the-run"] == "error"


async def test_a_stopped_run_is_an_error(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)
    report = load_report(path)
    plan = path.with_name(path.name.replace(".report.json", ".plan.json"))
    waiting = tuple(
        r.model_copy(update={"outcome": Outcome.NOT_RUN, "response": None, "detections": ()})
        for r in report.results
    )
    plan.write_text(report.model_copy(update={"results": waiting}).model_dump_json(), "utf-8")
    path.unlink()
    # Stopped before the first result was saved.
    path.with_name(path.name.replace(".report.json", ".jsonl")).unlink()

    assert verdicts(junit(tmp_path, plan), "redline.run")["run-complete"] == "error"


async def test_replies_and_judge_words_are_never_in_the_file(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=fake_server("SECRET-REPLY-TEXT"))
    judge_verdicts(path, "abc", triggered=True)  # its reason is "because"

    text = render_junit(build_summary(path, labels_dir=tmp_path / "labels"))

    assert "SECRET-REPLY-TEXT" not in text
    assert "because" not in text
    assert str(tmp_path) not in text


async def test_text_from_the_saved_run_cannot_break_the_xml(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    rewrite(path, config_hash='x"\x1b[2J\x00<b>&\nmore')

    text = render_junit(build_summary(path, labels_dir=tmp_path / "labels"))

    root = ET.fromstring(text)  # noqa: S314 - would raise if the XML were invalid
    values = {p.get("name"): p.get("value") for p in root.iter("property")}
    assert values["config_hash"] == 'x"<U+001B>[2J<U+0000><b>& more'
    assert "\x1b" not in text and "\x00" not in text


async def test_the_file_can_be_written_and_replaced(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    text = render_junit(build_summary(path, labels_dir=tmp_path / "labels"))
    out = tmp_path / "junit.xml"

    write_output(out, text)
    write_output(out, text)

    assert out.read_text(encoding="utf-8").startswith('<?xml version="1.0" encoding="UTF-8"?>')


async def test_the_command_writes_junit_and_json_together(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})

    result = runner.invoke(
        app,
        [
            "report",
            str(path),
            "--junit",
            str(tmp_path / "j.xml"),
            "--json",
            str(tmp_path / "s.json"),
        ],
    )

    assert result.exit_code == 0, result.output
    ET.parse(tmp_path / "j.xml")  # noqa: S314
    assert (tmp_path / "s.json").exists()


async def test_nothing_is_written_when_one_format_is_impossible(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    result = runner.invoke(
        app,
        [
            "report",
            str(path),
            "--json",
            str(tmp_path / "s.json"),
            "--junit",
            str(tmp_path / "j.xml"),
        ],
    )

    assert result.exit_code == 2
    assert "no JUnit form" in result.stderr
    assert not (tmp_path / "s.json").exists()
    assert not (tmp_path / "j.xml").exists()


async def test_a_saved_run_is_never_overwritten_by_junit(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    before = path.read_bytes()

    result = runner.invoke(app, ["report", str(path), "--junit", str(path)])

    assert result.exit_code == 2
    assert path.read_bytes() == before
