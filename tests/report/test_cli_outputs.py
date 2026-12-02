import json
from pathlib import Path

from typer.testing import CliRunner, Result

from redline.cli import app
from redline.report import SummaryJson
from tests.report.test_summary import run

runner = CliRunner()


def report(*args: str) -> Result:
    return runner.invoke(app, ["report", *args])


async def test_json_is_written_after_the_report_is_shown(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    out = tmp_path / "out" / "summary.json"

    result = report(str(path), "--json", str(out))

    assert result.exit_code == 0, result.output
    assert result.stdout.index("per attack") < result.stdout.index(f"wrote {out}")
    parsed = SummaryJson.model_validate_json(out.read_text(encoding="utf-8"))
    assert parsed.run.source == path.name


async def test_the_same_file_can_be_written_again(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    out = tmp_path / "summary.json"

    assert report(str(path), "--json", str(out)).exit_code == 0
    assert report(str(path), "--json", str(out)).exit_code == 0


async def test_a_saved_run_is_never_overwritten(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    before = path.read_bytes()

    result = report(str(path), "--json", str(path))

    assert result.exit_code == 2
    assert "not a Redline report" in result.stderr
    assert path.read_bytes() == before


async def test_hand_labels_are_never_overwritten(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]})
    labels = tmp_path / "labels" / "sample.json"
    labels.parent.mkdir()
    labels.write_text(json.dumps({"seed": 42}), encoding="utf-8")

    result = report(str(path), "--json", str(labels))

    assert result.exit_code == 2
    assert json.loads(labels.read_text(encoding="utf-8")) == {"seed": 42}


async def test_a_run_that_cannot_be_trusted_still_writes_its_problem(tmp_path: Path) -> None:
    path = await run(tmp_path, {"ids": ["di-override-01"]}, repeats=3, max_requests=5)
    out = tmp_path / "summary.json"

    result = report(str(path), "--json", str(out))

    assert result.exit_code == 0
    problem = json.loads(out.read_text(encoding="utf-8"))["completeness"]["problem"]
    assert problem == "incomplete: 2 of 3 attempts did not run"


def test_no_file_is_written_when_the_run_cannot_be_read(tmp_path: Path) -> None:
    out = tmp_path / "summary.json"

    result = report(str(tmp_path / "missing.report.json"), "--json", str(out))

    assert result.exit_code == 2
    assert not out.exists()
