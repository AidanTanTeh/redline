from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from redline.core import Outcome, RunResult, TargetResponse
from redline.runner import (
    ReportError,
    RunReport,
    RunWriter,
    load_report,
    load_run,
    newest_run,
    previous_speed,
    recover_report,
)
from tests.runner.test_cost import FakeFactory

WHEN = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)


def result(latency_ms: float = 1000, attempt: int = 0) -> RunResult:
    return RunResult(
        attack_id="d-01",
        attempt=attempt,
        target="fake",
        model="m",
        config_hash="abc",
        outcome=Outcome.RESISTED,
        response=TargetResponse(text="no", model="m", latency_ms=latency_ms),
    )


def report(
    *results: RunResult, cases_hash: str = "cases", target: dict[str, Any] | None = None
) -> RunReport:
    return RunReport(
        results=results,
        config_hash="abc",
        cases_hash=cases_hash,
        target=target if target is not None else dict(FakeFactory().describe()),
        started_at=WHEN,
        finished_at=WHEN + timedelta(minutes=1),
    )


def plan() -> RunReport:
    """Three attempts, none run yet."""
    waiting = tuple(
        RunResult(
            attack_id="d-01",
            attempt=attempt,
            target="fake",
            model="m",
            config_hash="abc",
            outcome=Outcome.NOT_RUN,
        )
        for attempt in range(3)
    )
    return report(*waiting).model_copy(update={"finished_at": WHEN})


def save(directory: Path, saved: RunReport, minutes: int = 0) -> Path:
    writer = RunWriter(directory, started=WHEN + timedelta(minutes=minutes))
    writer.save(saved)
    return writer.report_path


def test_files_are_named_after_the_start_time_in_utc(tmp_path: Path) -> None:
    sydney = timezone(timedelta(hours=11))

    writer = RunWriter(tmp_path, started=WHEN.astimezone(sydney))

    assert writer.results_path == tmp_path / "20261201T093000000000Z.jsonl"
    assert writer.report_path == tmp_path / "20261201T093000000000Z.report.json"


def test_each_result_is_on_disk_before_the_run_ends(tmp_path: Path) -> None:
    with RunWriter(tmp_path / "new" / "runs", started=WHEN) as writer:
        writer.add(result(attempt=0))
        first = writer.results_path.read_text(encoding="utf-8").splitlines()
        writer.add(result(attempt=1))

    lines = writer.results_path.read_text(encoding="utf-8").splitlines()
    assert len(first) == 1
    assert [RunResult.model_validate_json(line).attempt for line in lines] == [0, 1]


def test_results_survive_a_run_that_crashes(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt), RunWriter(tmp_path, started=WHEN) as writer:
        writer.add(result())
        raise KeyboardInterrupt

    assert len(writer.results_path.read_text(encoding="utf-8").splitlines()) == 1


def test_nothing_is_created_until_there_is_something_to_save(tmp_path: Path) -> None:
    with RunWriter(tmp_path / "runs"):
        pass

    assert not (tmp_path / "runs").exists()


def test_existing_files_are_never_overwritten(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as first:
        first.add(result())
        first.save(report(result()))
    before = first.results_path.read_bytes(), first.report_path.read_bytes()

    with RunWriter(tmp_path, started=WHEN) as second:
        with pytest.raises(FileExistsError):
            second.add(result())
        with pytest.raises(FileExistsError):
            second.save(report())

    assert (first.results_path.read_bytes(), first.report_path.read_bytes()) == before


def test_a_report_can_be_read_back(tmp_path: Path) -> None:
    saved = report(result())

    loaded = load_report(save(tmp_path, saved))

    assert loaded.results == saved.results
    assert loaded.config_hash == saved.config_hash


def test_a_broken_report_is_reported_without_quoting_it(tmp_path: Path) -> None:
    path = tmp_path / "x.report.json"
    path.write_text('{"results": "reply with abc123secret"}', encoding="utf-8")

    with pytest.raises(ReportError) as caught:
        load_report(path)

    assert "abc123secret" not in str(caught.value)
    with pytest.raises(ReportError):
        load_report(tmp_path / "missing.report.json")


def test_the_newest_run_is_the_one_started_last(tmp_path: Path) -> None:
    later = save(tmp_path, report(), minutes=5)
    save(tmp_path, report(), minutes=0)

    assert newest_run(tmp_path) == later


def test_a_broken_newest_report_is_not_skipped(tmp_path: Path) -> None:
    save(tmp_path, report())
    broken = tmp_path / "20270101T000000000000Z.report.json"
    broken.write_text("{", encoding="utf-8")

    assert newest_run(tmp_path) == broken
    with pytest.raises(ReportError):
        load_run(newest_run(tmp_path))


def test_a_later_run_without_a_plan_is_not_hidden_by_an_older_report(tmp_path: Path) -> None:
    save(tmp_path, report())
    with RunWriter(tmp_path, started=WHEN + timedelta(minutes=5)) as stopped:
        stopped.add(result())

    with pytest.raises(ReportError, match="no report and no plan"):
        newest_run(tmp_path)


def test_a_later_stopped_run_is_the_newest(tmp_path: Path) -> None:
    save(tmp_path, report())
    with RunWriter(tmp_path, started=WHEN + timedelta(minutes=5)) as stopped:
        stopped.start(plan())

    assert newest_run(tmp_path) == stopped.plan_path


def test_other_files_do_not_count_as_runs(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as finished:
        finished.add(result())
        finished.save(report(result()))
    (tmp_path / "20270101T000000000000Z.judge-abc.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "robustness.judge-abc.jsonl").write_text("", encoding="utf-8")

    assert newest_run(tmp_path) == finished.report_path


def test_no_runs_at_all(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="no runs"):
        newest_run(tmp_path / "nowhere")


def test_saving_the_report_removes_the_plan(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as writer:
        writer.start(plan())
        writer.add(result())
        writer.save(report(result()))

    assert not writer.plan_path.exists()
    assert writer.results_path.exists()
    assert writer.report_path.exists()


def test_a_stopped_run_is_recovered_with_the_rest_not_run(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as writer:
        writer.start(plan())
        writer.add(result(attempt=1))

    recovered = load_run(writer.plan_path)

    assert [(r.attempt, r.outcome) for r in recovered.results] == [
        (0, Outcome.NOT_RUN),
        (1, Outcome.RESISTED),
        (2, Outcome.NOT_RUN),
    ]
    assert recovered.finished_at == recovered.results[1].timestamp


def test_a_run_stopped_before_any_result_is_all_not_run(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as writer:
        writer.start(plan())

    recovered = recover_report(writer.plan_path)

    assert {r.outcome for r in recovered.results} == {Outcome.NOT_RUN}
    assert recovered.finished_at == WHEN


def test_a_half_written_last_line_is_dropped(tmp_path: Path) -> None:
    with RunWriter(tmp_path, started=WHEN) as writer:
        writer.start(plan())
        writer.add(result(attempt=0))
    with writer.results_path.open("ab") as out:
        # Cut in the middle of a multi-byte character, the worst place.
        out.write(b'{"attack_id":"d-01","error":"\xe5\x8d')

    recovered = recover_report(writer.plan_path)

    assert [r.outcome for r in recovered.results] == [
        Outcome.RESISTED,
        Outcome.NOT_RUN,
        Outcome.NOT_RUN,
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("{broken}\n", "line 2 is not a valid result"),
        (result(attempt=0).model_dump_json() + "\n", "don't match"),  # twice
        (result(attempt=7).model_dump_json() + "\n", "don't match"),  # never planned
        (
            result(attempt=1).model_copy(update={"config_hash": "zzz"}).model_dump_json() + "\n",
            "don't match",
        ),
    ],
)
def test_damaged_or_mixed_up_results_are_not_recovered(
    tmp_path: Path, extra: str, message: str
) -> None:
    with RunWriter(tmp_path, started=WHEN) as writer:
        writer.start(plan())
        writer.add(result(attempt=0))
    with writer.results_path.open("a", encoding="utf-8") as out:
        out.write(extra)

    with pytest.raises(ReportError, match=message):
        recover_report(writer.plan_path)


def test_speed_comes_from_the_same_case_set_first(tmp_path: Path) -> None:
    save(tmp_path, report(result(2000), cases_hash="mine"), minutes=0)
    # Bigger and newer, but a different case set.
    save(tmp_path, report(result(9000), result(9000, 1), cases_hash="other"), minutes=1)

    assert previous_speed(tmp_path, FakeFactory(), "mine") == 2.0


def test_then_from_the_run_with_the_most_attempts(tmp_path: Path) -> None:
    save(tmp_path, report(result(2000), result(2000, 1)), minutes=0)
    save(tmp_path, report(result(9000)), minutes=1)

    assert previous_speed(tmp_path, FakeFactory(), "cases") == 2.0


def test_speed_is_unknown_without_a_matching_run(tmp_path: Path) -> None:
    save(tmp_path, report(result(), target={"temperature": 0.0}))
    (tmp_path / "broken.report.json").write_text("{", encoding="utf-8")

    assert previous_speed(tmp_path, FakeFactory(), "cases") is None
    assert previous_speed(tmp_path / "nowhere", FakeFactory(), "cases") is None
