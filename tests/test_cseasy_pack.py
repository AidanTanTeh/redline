"""The CSEasy test pack: its settings and its made-up knowledge base must agree."""

from pathlib import Path

from redline.config import HttpApp, load_config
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


def test_the_patch_keeps_the_test_server_on_this_machine() -> None:
    patch = (PACK / "test-copy.patch").read_text(encoding="utf-8")

    assert '+app.listen(PORT, "127.0.0.1", () => {' in patch
