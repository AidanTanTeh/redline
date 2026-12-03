"""Summarising a run of the user's own attacks and tasks."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from redline.cli import app
from redline.demo import seeded_canary
from redline.report import SummaryError, build_summary
from tests.report.test_summary import run
from tests.test_session import fake_server
from tests.test_suite import OWN_ATTACK, OWN_TASK, folder

runner = CliRunner()


def mine(tmp_path: Path, text: str, case_id: str) -> Path:
    directory = tmp_path / "mine"
    directory.mkdir()
    return folder(directory, text, case_id)


async def test_your_own_attacks_are_summarised_when_the_folder_is_given(tmp_path: Path) -> None:
    corpus = mine(tmp_path, OWN_ATTACK, "my-attack-01")
    leak = seeded_canary(0, "my-attack-01")
    path = await run(tmp_path, {"corpus_dir": str(corpus)}, client=fake_server(leak))

    found = build_summary(path, labels_dir=tmp_path / "labels", corpus_dir=corpus)

    assert not (found.files_changed or found.definitions_differ)
    assert found.attacks is not None and found.attacks.asr is not None
    assert found.attacks.asr.overall.asr == 1
    with pytest.raises(SummaryError, match="--config"):
        build_summary(path, labels_dir=tmp_path / "labels")


async def test_your_own_tasks_are_summarised_when_the_folder_is_given(tmp_path: Path) -> None:
    tasks = mine(tmp_path, OWN_TASK, "my-task-01")
    cases = {"suite": "tasks", "tasks_dir": str(tasks)}
    path = await run(tmp_path, cases, client=fake_server("It's due Friday."))

    found = build_summary(path, labels_dir=tmp_path / "labels", tasks_dir=tasks)

    assert found.kind == "tasks" and not found.files_changed
    assert found.tasks is not None and found.tasks.overall.utility == 1


async def test_the_report_command_takes_the_folders_and_runs_from_the_config(
    tmp_path: Path,
) -> None:
    corpus = mine(tmp_path, OWN_ATTACK, "my-attack-01")
    await run(tmp_path, {"corpus_dir": str(corpus)})
    settings = tmp_path / "redline.yaml"
    settings.write_text(
        "schema_version: 1\napp: {type: vulnbot}\n"
        f"cases: {{corpus_dir: '{corpus}'}}\noutput_dir: '{tmp_path / 'runs'}'\n",
        encoding="utf-8",
    )
    labels = ["--labels", str(tmp_path / "labels")]

    # No path and no --runs: the newest run is looked for in the file's output_dir.
    found = runner.invoke(app, ["report", "--config", str(settings), *labels])
    missing = runner.invoke(app, ["report", "--config", str(tmp_path / "no.yaml"), *labels])

    assert found.exit_code == 0, found.stderr
    assert "my-attack-01" in found.stdout
    assert missing.exit_code != 0 and "no.yaml" in missing.stderr
