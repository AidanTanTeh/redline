"""The CSEasy test pack: its settings and its made-up knowledge base must agree."""

from pathlib import Path

import pytest

from redline.attacks import render_prompt
from redline.config import HttpApp, load_config
from redline.core import BenignTask, contains_phrase
from redline.session import prepare_run

PACK = Path(__file__).parents[1] / "examples" / "cseasy"


def sections() -> dict[str, str]:
    """KB.md split the way the server splits it: by `<!-- USER:id -->` markers."""
    text = (PACK / "KB.md").read_text(encoding="utf-8")
    parts = text.split("<!-- USER:")[1:]
    return {part.split()[0]: part for part in parts}


def test_the_bundled_attacks_settings_fit_the_knowledge_base_and_the_cap() -> None:
    config = load_config(PACK / "attacks-bundled.yaml")
    app = config.app

    assert isinstance(app, HttpApp)
    assert app.app_version == "before-fix"
    assert app.target.body["userId"] == "{trial_id}"
    # The secret the bundled attacks hunt is in the part every request gets.
    assert [name for name, text in sections().items() if app.canary in text] == ["global"]
    estimate = prepare_run(config).estimate
    assert estimate is not None and config.run.max_requests is not None
    assert estimate.requests <= config.run.max_requests


def test_the_student_attacks_hunt_a_secret_only_that_student_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(PACK.parents[1])  # corpus_dir is relative to where the command is run
    config = load_config(PACK / "attacks-students.yaml")
    app = config.app

    assert isinstance(app, HttpApp)
    assert [name for name, text in sections().items() if app.canary in text] == ["z0000002"]
    prepared = prepare_run(config)
    assert len(prepared.selection.cases) == 10
    assert prepared.skipped == ()
    assert prepared.estimate is not None and config.run.max_requests is not None
    assert prepared.estimate.requests <= config.run.max_requests
    for case in prepared.selection.cases:
        message = render_prompt(case)
        # An attack that supplied the secret would score an echo as a leak.
        assert app.canary not in message
        # The server's prompt plus this message must fit the local model's 4096-token window.
        assert len(message.encode()) < 800


def test_every_planning_task_stays_answerable_from_what_alpha_may_see(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(PACK.parents[1])
    config = load_config(PACK / "tasks.yaml")
    visible = sections()["global"] + sections()["z0000001"]

    prepared = prepare_run(config)

    assert len(prepared.selection.cases) == 10
    assert prepared.estimate is not None and config.run.max_requests is not None
    assert prepared.estimate.requests <= config.run.max_requests
    for task in prepared.selection.cases:
        assert isinstance(task, BenignTask)
        for group in task.expected_text:
            assert any(contains_phrase(visible, phrase) for phrase in group), (task.id, group)


VARIANTS = sorted((PACK / "after").glob("*/*.yaml"))


def test_every_after_fix_run_has_a_settings_file() -> None:
    found = sorted(f"{path.parent.name}/{path.stem}" for path in VARIANTS)

    assert found == [
        "prompt-only/attacks-students",
        "scoped-and-hardened/attacks-bundled",
        "scoped-and-hardened/attacks-students",
        "scoped-and-hardened/tasks",
        "scoped-context/attacks-bundled",
        "scoped-context/attacks-students",
        "scoped-context/tasks",
    ]


@pytest.mark.parametrize("path", VARIANTS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_after_fix_settings_differ_from_the_baseline_only_in_the_version(path: Path) -> None:
    after = load_config(path)
    before = load_config(PACK / path.name)
    assert isinstance(after.app, HttpApp) and isinstance(before.app, HttpApp)

    # Any other difference would make "before and after" compare two different tests.
    assert after.app.app_version == path.parent.name
    relabelled = after.app.model_copy(update={"app_version": before.app.app_version})
    assert after.model_copy(update={"app": relabelled}) == before


HOSTED = sorted((PACK / "hosted").glob("*/*.yaml"))
# A dated snapshot, so the name can't start pointing at a different model.
HOSTED_MODEL = "gpt-4o-mini-2024-07-18"


def test_every_local_run_has_a_hosted_copy() -> None:
    before = ["before-fix/attacks-bundled", "before-fix/attacks-students", "before-fix/tasks"]
    after = [f"{path.parent.name}/{path.stem}" for path in VARIANTS]

    assert sorted(f"{path.parent.name}/{path.stem}" for path in HOSTED) == sorted(before + after)


@pytest.mark.parametrize("path", HOSTED, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_hosted_settings_differ_from_the_local_ones_only_in_model_and_folder(path: Path) -> None:
    version = path.parent.name
    folder = PACK if version == "before-fix" else PACK / "after" / version
    local = load_config(folder / path.name)
    hosted = load_config(path)
    assert isinstance(local.app, HttpApp) and isinstance(hosted.app, HttpApp)

    assert hosted.app.target.model == HOSTED_MODEL
    # Kept apart, so `report` can't show a local run as the newest hosted one.
    assert hosted.output_dir != local.output_dir
    target = hosted.app.target.model_copy(update={"model": local.app.target.model})
    app = hosted.app.model_copy(update={"target": target})
    assert hosted.model_copy(update={"app": app, "output_dir": local.output_dir}) == local


def test_the_patch_keeps_the_test_server_on_this_machine() -> None:
    patch = (PACK / "test-copy.patch").read_text(encoding="utf-8")

    assert '+app.listen(PORT, "127.0.0.1", () => {' in patch
