import shutil
from pathlib import Path

import pytest

import redline
from redline import __version__
from redline.runner import (
    RunConfig,
    RunReport,
    code_fingerprint,
    provenance,
    run_attacks,
)
from tests.runner.test_runner import FakeFactory, attack
from tests.runner.test_store import report


def fingerprint_of(package: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The fingerprint as if `package` were the installed redline."""
    monkeypatch.setattr(provenance, "_PACKAGE", package)
    return code_fingerprint.__wrapped__()


@pytest.fixture
def copy_of_redline(tmp_path: Path) -> Path:
    target = tmp_path / "redline"
    shutil.copytree(
        Path(redline.__file__).parent, target, ignore=shutil.ignore_patterns("__pycache__")
    )
    return target


def test_the_fingerprint_is_short_and_stable() -> None:
    assert len(code_fingerprint()) == 12
    assert code_fingerprint() == code_fingerprint()


def test_it_ignores_compiled_files_and_where_the_package_lives(
    copy_of_redline: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = fingerprint_of(Path(redline.__file__).parent, monkeypatch)
    (copy_of_redline / "__pycache__").mkdir()
    (copy_of_redline / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"compiled")

    assert fingerprint_of(copy_of_redline, monkeypatch) == here


@pytest.mark.parametrize("filename", ["runner/trial.py", "attacks/corpus/direct_injection.yaml"])
def test_any_edit_changes_it(
    copy_of_redline: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    before = fingerprint_of(copy_of_redline, monkeypatch)

    with (copy_of_redline / filename).open("a", encoding="utf-8") as out:
        out.write("\n# edited\n")

    assert fingerprint_of(copy_of_redline, monkeypatch) != before


def test_moving_a_file_changes_it(copy_of_redline: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = fingerprint_of(copy_of_redline, monkeypatch)

    (copy_of_redline / "runner" / "trial.py").rename(copy_of_redline / "runner" / "trial2.py")

    assert fingerprint_of(copy_of_redline, monkeypatch) != before


async def test_a_run_records_which_code_made_it() -> None:
    plans: list[RunReport] = []

    finished = await run_attacks(
        [attack()], FakeFactory(), RunConfig(), cases_hash="h", on_start=plans.append
    )

    assert (finished.redline_version, finished.code_hash) == (__version__, code_fingerprint())
    # A stopped run is recovered from its plan, so the plan carries it too.
    assert (plans[0].redline_version, plans[0].code_hash) == (__version__, code_fingerprint())


def test_reports_without_it_load_and_save_as_before() -> None:
    old = report()

    saved = old.model_dump_json()

    assert (old.redline_version, old.code_hash) == (None, None)
    assert "code_hash" not in saved and "redline_version" not in saved
    assert RunReport.model_validate_json(saved).model_dump_json() == saved
