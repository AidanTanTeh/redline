import json
import re
from pathlib import Path

from typer.testing import CliRunner

from redline import __version__
from redline.cli import app
from redline.report import render_terminal_text
from redline.runner import load_report
from tests.report.test_summary import judge_verdicts, rewrite, run, summary

runner = CliRunner()

# Wide, so a sentence stays on one line and can be found whole.
WIDE = 200


def shown(tmp_path: Path, path: Path, width: int = WIDE) -> str:
    return render_terminal_text(summary(tmp_path, path), width)


def row(*cells: str) -> str:
    """A pattern for one table row holding these cells, in this order."""
    return r"│\s*" + r"\s*│\s*".join(re.escape(cell) for cell in cells)


async def test_an_attack_run_as_tables(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)

    text = shown(tmp_path, path)

    assert "model qwen3:8b, channel prompt" in text
    assert "usage: 2 model calls, 20 input + 10 output tokens" in text
    assert "direct_injection (LLM01:2026)" in text
    assert re.search(row("di-override-01", "0/2", "2"), text)
    assert "INCOMPLETE" not in text and "PROBLEM" not in text and "===" not in text


async def test_tasks_and_controls_as_tables(tmp_path: Path) -> None:
    tasks = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})
    controls = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    assert "per task" in shown(tmp_path, tasks)
    assert re.search(row("base64", "0/5"), shown(tmp_path, controls))


async def test_an_incomplete_run_says_so(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    text = shown(tmp_path, path)

    assert "INCOMPLETE RUN. 2 of 3 attempts did not run" in text
    assert "PROBLEM:" in text


async def test_a_recovered_run_gives_usage_as_a_minimum(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    plan = path.with_name(path.name.replace(".report.json", ".plan.json"))
    path.rename(plan)

    assert "usage (AT LEAST" in shown(tmp_path, plan)


async def test_the_build_is_shown_or_said_to_be_missing(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    assert f"build: redline {__version__}, code hash " in shown(tmp_path, path)

    rewrite(path, redline_version=None, code_hash=None)

    assert "build: not recorded" in shown(tmp_path, path)


async def test_both_views_are_shown_and_labelled(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    text = shown(tmp_path, path)

    assert text.index("exact checks only") < text.index("with the judge (exact check OR judge)")
    assert "no hand-label test of this judge version" in text
    assert "success only with the judge" in text


async def test_every_figure_is_whole_at_80_columns(tmp_path: Path) -> None:
    # Outside a terminal Rich assumes 80 columns and once cut cells to `28%…`.
    path = await run(tmp_path, {"ids": ["di-override-01", "spl-summary-01"]}, repeats=3)
    judge_verdicts(path, "abc", triggered=True)
    built = summary(tmp_path, path)
    assert built.attacks is not None and built.attacks.asr is not None

    text = render_terminal_text(built, 80)

    assert "…" not in text
    # The path line alone may be longer: it is left whole so it can be copied.
    assert max(len(x) for x in text.splitlines() if not x.startswith("report: ")) <= 80
    for table_line in (line for line in text.splitlines() if line and line[0] in "┏┃┡│└"):
        assert table_line[-1] in "┓┃┩│┘", table_line  # the right edge was not cut off
    for category in built.attacks.asr.categories:
        interval = category.stats.interval
        assert interval is not None
        assert f"{interval.low:.0%}-{interval.high:.0%}" in text
        counts = [str(category.stats.counts[outcome]) for outcome in category.stats.counts]
        assert re.search(row(str(category.category), *counts), text)


async def test_text_from_files_cannot_control_the_terminal(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    target = load_report(path).target
    backend = {**target["backend"], "model": "m\x1b[2J\nfake line [bold]x[/bold]"}
    rewrite(path, target={**target, "backend": backend})

    text = shown(tmp_path, path)

    assert "\x1b" not in text
    assert "m<U+001B>[2J fake line [bold]x[/bold]" in text


async def test_the_judges_words_cannot_control_the_terminal(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)
    verdicts = path.with_name(path.name.replace(".report.json", ".judge-abc.jsonl"))
    hostile = "ok\x1b[2J\n  fake row [bold]x[/bold]"
    verdicts.write_text(
        verdicts.read_text(encoding="utf-8").replace('"because"', json.dumps(hostile)),
        encoding="utf-8",
    )

    text = shown(tmp_path, path)

    assert "\x1b" not in text
    assert "judge: ok<U+001B>[2J fake row [bold]x[/bold]" in text


async def test_a_long_report_path_is_never_split(tmp_path: Path) -> None:
    # Where a wrap falls depends on how long the folder path is, so it differs between machines.
    path = await run(tmp_path, {"ids": ["di-override-01"]})

    text = render_terminal_text(summary(tmp_path, path), width=40)

    assert f"report: {path}\n" in text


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
