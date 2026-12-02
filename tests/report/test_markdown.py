import json
import re
from pathlib import Path

from typer.testing import CliRunner

from redline.cli import app
from redline.demo import seeded_canary
from redline.report import evaluate_gate, render_markdown
from redline.report.files import GENERATOR
from redline.runner import load_report
from tests.report.test_summary import judge_verdicts, rewrite, run, summary
from tests.test_session import fake_server

runner = CliRunner()
ATTACK = "di-override-01"

# Text that would become a link, an image (fetched without a click), a tag or a heading.
HOSTILE = (
    "![x](https://evil.example/p.png?d=1) [click](https://evil.example/a) "
    "<script>alert(1)</script> <img src=https://evil.example/i.png> "
    "https://evil.example/bare\n# fake heading\n| a | b |"
)


def no_live_markup(text: str) -> None:
    """Every `!`, `[`, `<` and URL scheme from outside Redline must be backslash-escaped."""
    assert not re.search(r"(?<!\\)!\[", text)
    assert not re.search(r"(?<!\\)\]\(", text)
    assert not re.search(r"(?<!\\)<(?!!-- redline-summary -->)", text)
    assert "https://evil.example" not in text  # the colon and slashes are escaped
    assert "\n# fake heading" not in text  # a line break can't start a heading


async def test_an_attack_run_as_markdown(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, repeats=2)

    text = render_markdown(summary(tmp_path, path))

    assert text.startswith(f"<!-- {GENERATOR} -->\n## Redline report")
    assert "| direct\\_injection \\(LLM01\\:2026\\) | 0% |" in text
    assert "| di\\-override\\-01 | 0/2 | 2 |" in text
    assert "usage\\: 2 model calls\\, 20 input \\+ 10 output tokens" in text


async def test_the_gate_verdict_comes_first(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, client=fake_server(seeded_canary(0, ATTACK)))
    built = summary(tmp_path, path)

    text = render_markdown(built, evaluate_gate(built, 0.5))

    assert "## Redline: FAIL" in text
    assert text.index("FAIL") < text.index("| group |")


async def test_a_run_that_cannot_be_trusted_says_so(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, repeats=3, max_requests=5)
    built = summary(tmp_path, path)

    text = render_markdown(built, evaluate_gate(built, 1.0))

    assert "## Redline: UNUSABLE" in text
    assert "> **Problem:** incomplete\\: 2 of 3 attempts did not run" in text
    assert "> **Incomplete run.** 2 of 3 attempts did not run" in text


async def test_settings_from_a_file_cannot_become_markup(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]})
    target = load_report(path).target
    rewrite(path, target={**target, "backend": {**target["backend"], "model": HOSTILE}})

    text = render_markdown(summary(tmp_path, path))

    no_live_markup(text)
    assert "evil" in text  # still shown, as plain text


async def test_the_judges_words_cannot_become_markup(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]})
    judge_verdicts(path, "abc", triggered=True)
    verdicts = path.with_name(path.name.replace(".report.json", ".judge-abc.jsonl"))
    verdicts.write_text(
        verdicts.read_text(encoding="utf-8").replace('"because"', json.dumps(HOSTILE)),
        encoding="utf-8",
    )

    text = render_markdown(summary(tmp_path, path))

    assert "success only with the judge" in text
    no_live_markup(text)


async def test_a_long_list_of_disagreements_is_cut_and_says_so(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, repeats=25)
    judge_verdicts(path, "abc", triggered=True)

    text = render_markdown(summary(tmp_path, path))

    assert "The views disagree on 25 attempt(s)" in text
    assert text.count("success only with the judge") == 20
    assert "...and 5 more (see the JSON)." in text


async def test_both_views_are_labelled_and_replies_never_appear(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, client=fake_server("SECRET-REPLY-TEXT"))
    judge_verdicts(path, "abc", triggered=True)

    text = render_markdown(summary(tmp_path, path))

    first = text.index("Exact checks only")
    assert first < text.index("With the judge (exact check OR judge)")
    assert "no hand-label test of this judge version" in text
    assert "SECRET-REPLY-TEXT" not in text


async def test_tasks_and_controls_as_markdown(tmp_path: Path) -> None:
    tasks = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})
    controls = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    assert "**Per task**" in render_markdown(summary(tmp_path, tasks))
    assert "| base64 | 0/5 |" in render_markdown(summary(tmp_path, controls))


async def test_the_command_writes_a_file_github_can_show(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]}, client=fake_server(seeded_canary(0, ATTACK)))
    out = tmp_path / "summary.md"
    args = ["report", str(path), "--labels", str(tmp_path / "labels")]

    result = runner.invoke(app, [*args, "--max-asr", "0.5", "--markdown", str(out)])

    assert result.exit_code == 1  # the gate failed, and the file is there all the same
    written = out.read_text(encoding="utf-8")
    assert GENERATOR in written[:4096]  # so a later run may replace it
    assert "## Redline: FAIL" in written


async def test_the_command_will_not_overwrite_a_file_that_is_not_a_report(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": [ATTACK]})
    notes = tmp_path / "notes.md"
    notes.write_text("my own notes", encoding="utf-8")

    result = runner.invoke(
        app, ["report", str(path), "--labels", str(tmp_path / "labels"), "--markdown", str(notes)]
    )

    assert result.exit_code == 2
    assert notes.read_text(encoding="utf-8") == "my own notes"
