from pathlib import Path

from typer.testing import CliRunner

from redline.cli import app
from redline.report import render_text
from redline.runner import load_report
from tests.report.test_summary import judge_verdicts, rewrite, run, summary

runner = CliRunner()


async def test_an_attack_run_as_text(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)

    text = render_text(summary(tmp_path, path))

    assert "model qwen3:8b, channel prompt" in text
    assert "usage: 2 model calls, 20 input + 10 output tokens" in text
    assert "direct_injection (LLM01:2026)" in text
    assert "di-override-01           0/2 of 2" in text
    assert "INCOMPLETE" not in text and "===" not in text


async def test_tasks_and_controls_as_text(tmp_path: Path) -> None:
    tasks = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})
    controls = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    assert "per task (completed / scored" in render_text(summary(tmp_path, tasks))
    assert "base64               0/5" in render_text(summary(tmp_path, controls))


async def test_an_incomplete_run_says_so(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    assert "INCOMPLETE RUN. 2 of 3 attempts did not run" in render_text(summary(tmp_path, path))


async def test_a_recovered_run_gives_usage_as_a_minimum(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    plan = path.with_name(path.name.replace(".report.json", ".plan.json"))
    path.rename(plan)

    assert "usage (AT LEAST" in render_text(summary(tmp_path, plan))


async def test_both_views_are_shown_and_labelled(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    text = render_text(summary(tmp_path, path))

    assert text.index("exact checks only") < text.index("with the judge (exact check OR judge)")
    assert "no hand-label test of this judge version" in text
    assert "success only with the judge" in text


async def test_text_from_files_cannot_control_the_terminal(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    target = load_report(path).target
    backend = {**target["backend"], "model": "m\x1b[2J\nfake line"}
    rewrite(path, target={**target, "backend": backend})

    text = render_text(summary(tmp_path, path))

    assert "\x1b" not in text
    assert "m<U+001B>[2J fake line" in text


async def test_the_report_command_reads_the_newest_run(tmp_path: Path) -> None:
    await run(tmp_path, {"ids": ["di-override-01"]})
    newest = await run(tmp_path, {"ids": ["spl-summary-01"]})

    result = runner.invoke(app, ["report", "--runs", str(tmp_path / "runs")])

    assert result.exit_code == 0, result.output
    assert newest.name in result.stdout
    assert "spl-summary-01" in result.stdout


def test_the_report_command_explains_what_is_wrong(tmp_path: Path) -> None:
    nothing = runner.invoke(app, ["report", "--runs", str(tmp_path)])
    broken = tmp_path / "x.report.json"
    broken.write_text("{", encoding="utf-8")
    unreadable = runner.invoke(app, ["report", str(broken)])

    assert (nothing.exit_code, unreadable.exit_code) == (2, 2)
    assert "no runs" in nothing.stderr
    assert "can't read" in unreadable.stderr
