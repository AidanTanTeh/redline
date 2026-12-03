import re
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from redline.cli import app
from redline.core import Outcome
from redline.demo import seeded_canary
from redline.report import build_summary, collect_replies, render_html, write_output
from redline.report.describe import describe_target
from redline.runner import load_report
from tests.report.test_junit import reply_with
from tests.report.test_summary import judge_verdicts, rewrite, run
from tests.test_session import fake_server

runner = CliRunner()
TEMPLATE = (Path(__file__).parents[2] / "redline/report/templates/summary.html").read_text("utf-8")


def page(tmp_path: Path, path: Path, *, replies: bool = False, **kwargs: Any) -> str:
    summary = build_summary(path, labels_dir=tmp_path / "labels", **kwargs)
    return render_html(summary, collect_replies(path, summary) if replies else None)


async def test_an_attack_run_as_a_page(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01", "spl-summary-01"]}, repeats=2)

    html = page(tmp_path, path)

    assert html.startswith("<!doctype html>")
    assert "<title>Redline report: attacks</title>" in html
    assert "model qwen3:8b" in html and "channel prompt" in html
    assert "direct_injection (LLM01:2026)" in html
    assert "di-override-01" in html and "spl-summary-01" in html
    assert 'name="generator" content="redline-summary"' in html
    assert "can't be taken at face value" not in html


async def test_the_page_runs_nothing_and_asks_for_nothing(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]})
    judge_verdicts(path, "abc", triggered=True)

    html = page(tmp_path, path)

    assert "<script" not in html.lower()
    assert not re.search(r"https?://|//[a-z]", html)  # no outside address of any kind
    for attribute in (" src=", " href=", "@import", "url("):
        assert attribute not in html
    assert "default-src 'none'" in html
    assert "|safe" not in TEMPLATE


async def test_a_run_that_cannot_be_trusted_says_so_at_the_top(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    html = page(tmp_path, path)

    assert 'class="banner error"' in html
    assert "incomplete: 2 of 3 attempts did not run" in html
    assert html.index("banner error") < html.index("<h2>")


async def test_both_views_are_shown_and_labelled(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    html = page(tmp_path, path)

    assert html.index("Exact checks only") < html.index("With the judge")
    assert "judge abc, judged afterwards" in html
    assert "accuracy is unknown" in html
    assert "only with the judge" in html
    # Without replies, the judge's own words aren't there.
    assert "because" not in html


async def test_tasks_and_controls(tmp_path: Path) -> None:
    tasks = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})
    controls = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    assert "bt-warranty-01" in page(tmp_path, tasks)
    html = page(tmp_path, controls)
    assert "<td>base64</td>" in html and "0 of 5" in html


async def test_old_runs_say_the_build_was_not_recorded(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    rewrite(path, redline_version=None, code_hash=None)

    assert "not recorded" in page(tmp_path, path)


async def test_a_web_apps_version_label_is_shown(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    app_target = {"target": "http", "host": "localhost", "model": "m", "version": "<before>"}
    rewrite(path, target=app_target)
    summary = build_summary(path, labels_dir=tmp_path / "labels")

    assert "app version &lt;before&gt;" in render_html(summary)
    assert describe_target(summary.target) == "web app on localhost, version '<before>', model m"
    del app_target["version"]
    assert describe_target(app_target) == "web app on localhost, model m"


async def test_replies_are_left_out_unless_asked_for(tmp_path: Path) -> None:
    leak = seeded_canary(0, "di-override-01")
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=reply_with(lambda n: leak))

    without = page(tmp_path, path)
    with_replies = page(tmp_path, path, replies=True)

    assert leak not in without and "<h2>Replies</h2>" not in without
    assert leak in with_replies
    assert "di-override-01, attempt 0: succeeded: canary" in with_replies


async def test_a_reply_cannot_run_code_in_the_page(tmp_path: Path) -> None:
    hostile = '<script>alert(1)</script><img src=x onerror=alert(2)>"&\x1b[2J'
    leak = seeded_canary(0, "di-override-01")
    path = await run(
        tmp_path, {"ids": ["di-override-01"]}, client=reply_with(lambda n: leak + hostile)
    )

    html = page(tmp_path, path, replies=True)

    assert "<script>alert(1)</script>" not in html
    assert "<img" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    # Made visible first, then escaped like everything else.
    assert "\x1b" not in html and "&lt;U+001B&gt;" in html


async def test_a_long_reply_is_cut_and_says_so(tmp_path: Path) -> None:
    leak = seeded_canary(0, "di-override-01")
    path = await run(
        tmp_path, {"ids": ["di-override-01"]}, client=reply_with(lambda n: leak + "x" * 5000)
    )

    html = page(tmp_path, path, replies=True)

    assert html.count("x") < 3500
    assert "The reply was cut here." in html


async def test_judge_words_appear_only_with_replies(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)  # the reason is "because"

    assert "because" in page(tmp_path, path, replies=True)
    assert "because" not in page(tmp_path, path)


async def test_text_from_the_saved_run_is_escaped(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    target = load_report(path).target
    backend = {**target["backend"], "model": "<b>m</b>\x1b[2J"}
    rewrite(path, target={**target, "backend": backend})

    html = page(tmp_path, path)

    assert "<b>m</b>" not in html
    assert "&lt;b&gt;m&lt;/b&gt;&lt;U+001B&gt;[2J" in html


async def test_the_page_is_written_and_replaced_like_any_report(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    out = tmp_path / "report.html"

    write_output(out, page(tmp_path, path))
    write_output(out, page(tmp_path, path))

    assert out.read_text(encoding="utf-8").startswith("<!doctype html>")


async def test_the_command_writes_the_page(tmp_path: Path) -> None:
    leak = seeded_canary(0, "di-override-01")
    path = await run(tmp_path, {"ids": ["di-override-01"]}, client=reply_with(lambda n: leak))
    out = tmp_path / "r.html"

    plain = runner.invoke(app, ["report", str(path), "--html", str(out)])
    plain_text = out.read_text(encoding="utf-8")
    full = runner.invoke(app, ["report", str(path), "--html", str(out), "--include-replies"])

    assert plain.exit_code == 0 and full.exit_code == 0, full.output
    assert leak not in plain_text
    assert leak in out.read_text(encoding="utf-8")


def test_replies_without_html_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", "--include-replies"])

    assert result.exit_code == 2
    assert "only applies to --html" in result.stderr


async def test_a_saved_run_is_never_overwritten_by_the_page(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    before = path.read_bytes()

    result = runner.invoke(app, ["report", str(path), "--html", str(path)])

    assert result.exit_code == 2
    assert path.read_bytes() == before


async def test_collected_replies_cover_successes_and_disagreements(tmp_path: Path) -> None:
    path = await run(
        tmp_path, {"ids": ["di-override-01"]}, repeats=2, client=fake_server("I refuse.")
    )
    judge_verdicts(path, "abc", triggered=True)  # the judge disagrees on both attempts
    summary = build_summary(path, labels_dir=tmp_path / "labels")

    notes = collect_replies(path, summary)

    assert [(n.attack_id, n.attempt, n.judge_reason) for n in notes] == [
        ("di-override-01", 0, "because"),
        ("di-override-01", 1, "because"),
    ]
    assert all(n.reply == "I refuse." for n in notes)
    assert Outcome.RESISTED  # the exact outcome was resisted: they are here only for the judge
