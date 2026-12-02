from pathlib import Path
from typing import Any

import httpx
import pytest

from redline import __version__
from redline.config import RedlineConfig
from redline.core import DetectionResult, Outcome
from redline.report import RunSummary, SummaryError, build_summary
from redline.runner import (
    ReportError,
    RunReport,
    RunWriter,
    SavedVerdict,
    code_fingerprint,
    load_report,
)
from redline.session import execute_run, prepare_run
from tests.test_session import fake_server


async def run(
    tmp_path: Path, cases: dict[str, Any], *, client: httpx.AsyncClient | None = None, **run: Any
) -> Path:
    """A real run against a fake server. Returns the report's path."""
    config = RedlineConfig.model_validate(
        {
            "schema_version": 1,
            "app": {"type": "vulnbot"},
            "cases": cases,
            "run": run,
            "output_dir": tmp_path / "runs",
        }
    )
    prepared = prepare_run(config)
    async with client or fake_server() as shared:
        with RunWriter(config.output_dir) as writer:
            await execute_run(prepared, writer, partial=True, client=shared)
    return writer.report_path


def summary(tmp_path: Path, path: Path, judge: str | None = None) -> RunSummary:
    return build_summary(path, judge=judge, labels_dir=tmp_path / "labels")


def rewrite(path: Path, **changes: Any) -> None:
    changed = load_report(path).model_copy(update=changes)
    path.write_text(changed.model_dump_json(), encoding="utf-8")


def judge_verdicts(
    path: Path, judge_hash: str, *, triggered: bool, only: int | None = None
) -> None:
    """Write an offline verdict file for the run at `path`."""
    report: RunReport = load_report(path)
    stem = path.name.removesuffix(".report.json")
    verdicts = [
        SavedVerdict(
            config_hash=r.config_hash,
            attack_id=r.attack_id,
            attempt=r.attempt,
            judge_hash=judge_hash,
            detection=DetectionResult(
                detector="judge", triggered=triggered, confidence=1, evidence="because"
            ),
        )
        for r in report.results[:only]
    ]
    path.with_name(f"{stem}.judge-{judge_hash}.jsonl").write_text(
        "".join(v.model_dump_json() + "\n" for v in verdicts), encoding="utf-8"
    )


async def test_an_attack_run(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)

    found = summary(tmp_path, path)

    assert (found.kind, found.attempts, found.not_run) == ("attacks", 2, 0)
    assert not (found.recovered or found.files_changed or found.definitions_differ)
    assert found.attacks is not None and found.attacks.asr is not None
    assert found.attacks.asr.overall.asr == 0
    assert found.attacks.mutators == ()
    assert found.judged is None
    assert found.usage.requests == 2


async def test_a_run_says_which_build_made_it(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})

    found = summary(tmp_path, path)

    assert (found.redline_version, found.code_hash) == (__version__, code_fingerprint())


async def test_a_run_saved_before_that_was_recorded_has_none(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    rewrite(path, redline_version=None, code_hash=None)

    found = summary(tmp_path, path)

    assert (found.redline_version, found.code_hash) == (None, None)


async def test_a_run_that_can_be_trusted_has_no_problem(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})

    assert summary(tmp_path, path).problem is None


async def test_a_capped_run_has_a_problem(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    assert summary(tmp_path, path).problem == "incomplete: 2 of 3 attempts did not run"


async def test_every_attack_has_its_own_stats_disguised_ones_too(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]}, repeats=2)

    found = summary(tmp_path, path)

    assert found.attacks is not None
    assert [(s.attack_id, s.attempts) for s in found.attacks.cases] == [
        ("di-override-01", 2),
        ("di-override-01--base64", 2),
    ]
    # The plain-only rates are unchanged by the disguised copies.
    assert found.attacks.asr is not None
    assert [a.attack_id for a in found.attacks.asr.attacks] == ["di-override-01"]


async def test_attacks_only_a_judge_can_score_are_named(tmp_path: Path) -> None:
    ids = ["di-override-01", "ii-false-returns-01"]
    path = await run(tmp_path, {"ids": ids})

    found = summary(tmp_path, path)

    # No judge ran, so the second is skipped: it can't be in the exact view, but it is named.
    assert (found.left_out, found.left_out_ids) == (1, ("ii-false-returns-01",))


async def test_a_judged_view_has_its_own_per_attack_stats(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    judged = summary(tmp_path, path).judged

    assert judged is not None and judged.attacks is not None
    (stats,) = judged.attacks.cases
    assert stats.counts[Outcome.SUCCEEDED] == 1


async def test_a_disguised_attack_run_without_any_plain_ones(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]})
    report = load_report(path)
    only_disguised = tuple(r for r in report.results if "--" in r.attack_id)
    rewrite(path, results=only_disguised)

    found = summary(tmp_path, path)

    assert found.attacks is not None and found.attacks.asr is None
    assert [s.attack_id for s in found.attacks.cases] == ["di-override-01--base64"]


async def test_disguised_attacks_are_compared(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"], "mutators": ["base64"]})

    found = summary(tmp_path, path)

    assert found.attacks is not None
    assert [m.mutator for m in found.attacks.mutators] == ["base64"]


async def test_a_task_run(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "tasks", "ids": ["bt-warranty-01"]})

    found = summary(tmp_path, path)

    assert found.kind == "tasks"
    assert found.tasks is not None and found.tasks.overall.attempts == 1
    assert found.attacks is None


async def test_a_controls_run(tmp_path: Path) -> None:
    path = await run(tmp_path, {"suite": "controls", "mutators": ["base64"]})

    found = summary(tmp_path, path)

    assert found.kind == "controls"
    assert [(row.name, row.passed, row.total) for row in found.controls] == [
        ("plain", 0, 5),
        ("base64", 0, 5),
    ]


async def test_a_capped_run_counts_what_did_not_run(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)

    assert summary(tmp_path, path).not_run == 2


async def test_a_stopped_run_is_marked_recovered(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)
    report = load_report(path)
    waiting = tuple(
        r.model_copy(update={"outcome": Outcome.NOT_RUN, "response": None, "detections": ()})
        for r in report.results
    )
    plan = path.with_name(path.name.replace(".report.json", ".plan.json"))
    plan.write_text(report.model_copy(update={"results": waiting}).model_dump_json(), "utf-8")
    # Only the first result was saved before the stop.
    results = path.with_name(path.name.replace(".report.json", ".jsonl"))
    results.write_text(report.results[0].model_dump_json() + "\n", encoding="utf-8")

    found = summary(tmp_path, plan)

    assert (found.recovered, found.not_run, found.attempts) == (True, 1, 2)


async def test_changed_files_and_definitions_are_flagged(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    rewrite(path, cases_hash="old", config_hash="000000000000")
    report = load_report(path)
    rewrite(
        path,
        results=tuple(r.model_copy(update={"config_hash": "000000000000"}) for r in report.results),
    )

    found = summary(tmp_path, path)

    assert found.files_changed and found.definitions_differ


async def test_offline_verdicts_give_a_second_view(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)

    found = summary(tmp_path, path)

    judged = found.judged
    assert judged is not None and judged.attacks is not None and judged.attacks.asr is not None
    assert (judged.judge_hash, judged.offline, judged.tested) == ("abc", True, False)
    assert judged.attacks.asr.overall.asr == 1
    # The exact view is unchanged by the judge.
    assert found.attacks is not None and found.attacks.asr is not None
    assert found.attacks.asr.overall.asr == 0
    assert [(d.attack_id, d.gained, d.judge_reason) for d in judged.disagreements] == [
        ("di-override-01", True, "because")
    ]


async def test_a_judge_tested_on_hand_labels_is_marked(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=False)
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "verdicts-test-abc.jsonl").write_text("", encoding="utf-8")

    judged = summary(tmp_path, path).judged

    assert judged is not None and judged.tested


async def test_a_half_judged_run_shows_no_judged_rates(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=2)
    judge_verdicts(path, "abc", triggered=True, only=1)

    judged = summary(tmp_path, path).judged

    assert judged is not None
    assert judged.unavailable is not None
    assert judged.attacks is None


async def test_several_judges_need_a_choice(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    judge_verdicts(path, "abc", triggered=True)
    judge_verdicts(path, "def", triggered=False)

    with pytest.raises(SummaryError, match="abc, def"):
        summary(tmp_path, path)
    with pytest.raises(SummaryError, match="no verdicts"):
        summary(tmp_path, path, judge="zzz")
    chosen = summary(tmp_path, path, judge="def").judged
    assert chosen is not None and chosen.judge_hash == "def"


async def test_unknown_or_missing_results_are_errors(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    report = load_report(path)
    rewrite(path, results=(report.results[0].model_copy(update={"attack_id": "gone-01"}),))
    with pytest.raises(SummaryError, match="neither"):
        summary(tmp_path, path)

    rewrite(path, results=())
    with pytest.raises(SummaryError, match="no results"):
        summary(tmp_path, path)
    with pytest.raises(ReportError, match="can't read"):
        summary(tmp_path, tmp_path / "missing.report.json")
