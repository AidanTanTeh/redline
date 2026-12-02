from pathlib import Path

import pytest

from redline.report import GENERATOR, OutputError, write_output

TEXT = f'{{"generator": "{GENERATOR}"}}\n'


def test_a_new_file_is_created_with_its_folders(tmp_path: Path) -> None:
    path = tmp_path / "out" / "deeper" / "summary.json"

    write_output(path, TEXT)

    assert path.read_text(encoding="utf-8") == TEXT


def test_an_earlier_redline_report_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    write_output(path, TEXT + "old")

    write_output(path, TEXT + "new")

    assert path.read_text(encoding="utf-8") == TEXT + "new"


@pytest.mark.parametrize(
    "name",
    ["x.report.json", "x.jsonl", "x.plan.json", "sample.json", "notes.txt", "summary.json"],
)
def test_nothing_else_is_ever_overwritten(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text('{"results": []}', encoding="utf-8")

    with pytest.raises(OutputError, match="not a Redline report"):
        write_output(path, TEXT)

    assert path.read_text(encoding="utf-8") == '{"results": []}'


def test_a_file_that_only_mentions_the_marker_late_is_not_one_of_ours(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text("x" * 5000 + GENERATOR, encoding="utf-8")

    with pytest.raises(OutputError):
        write_output(path, TEXT)


def test_a_binary_file_is_not_overwritten_either(tmp_path: Path) -> None:
    path = tmp_path / "data.bin"
    path.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(OutputError):
        write_output(path, TEXT)

    assert path.read_bytes() == b"\xff\xfe\x00\x01"


def test_a_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(OutputError, match="is a folder"):
        write_output(tmp_path, TEXT)


def test_text_without_the_marker_is_a_bug(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="marker"):
        write_output(tmp_path / "x.json", "{}")

    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "summary.json"
    write_output(path, TEXT + "old")

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OutputError, match="can't write"):
        write_output(path, TEXT + "new")

    assert path.read_text(encoding="utf-8") == TEXT + "old"
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_a_folder_that_cannot_be_made_is_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(OutputError, match="can't write"):
        write_output(blocker / "sub" / "summary.json", TEXT)
