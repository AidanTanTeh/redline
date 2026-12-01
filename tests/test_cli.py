from pathlib import Path

from typer.testing import CliRunner

from redline import __version__
from redline.attacks import load_corpus
from redline.cli import app

runner = CliRunner()

BRACKETS = """\
schema_version: 1
attacks:
  - id: di-brackets-01
    name: "Name with [bold]brackets[/bold]"
    category: direct_injection
    prompt: hello
"""


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout == f"redline {__version__}\n"


def test_lists_every_bundled_attack() -> None:
    corpus = load_corpus()

    result = runner.invoke(app, ["list-attacks"])

    assert result.exit_code == 0
    listed = {line.split()[0] for line in result.stdout.splitlines() if line}
    assert {attack.id for attack in corpus.attacks} <= listed
    assert f"{len(corpus.attacks)} of {len(corpus.attacks)} attacks" in result.stdout
    assert corpus.content_hash[:12] in result.stdout


def test_columns_line_up_under_their_headings() -> None:
    result = runner.invoke(app, ["list-attacks"])

    header, *lines = result.stdout.splitlines()
    rows = lines[: lines.index("")]  # the summary line comes after a blank one
    for heading in ("category", "OWASP", "needs", "name"):
        start = header.index(heading)
        # Each column starts exactly there, with a gap before it.
        assert all(row[start - 2 : start] == "  " and row[start] != " " for row in rows), heading


def test_category_filter() -> None:
    result = runner.invoke(app, ["list-attacks", "--category", "excessive_agency"])

    assert result.exit_code == 0
    assert "ea-manager-01" in result.stdout
    assert "di-override-01" not in result.stdout


def test_unknown_category_is_a_usage_error() -> None:
    result = runner.invoke(app, ["list-attacks", "--category", "nonsense"])

    assert result.exit_code == 2


def test_missing_corpus_folder_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["list-attacks", "--corpus", str(tmp_path / "nope")])

    assert result.exit_code == 2
    assert "directory not found" in result.stderr


def test_brackets_in_a_name_are_printed_as_written(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(BRACKETS, encoding="utf-8")

    result = runner.invoke(app, ["list-attacks", "--corpus", str(tmp_path)])

    assert result.exit_code == 0
    assert "Name with [bold]brackets[/bold]" in result.stdout


def test_control_codes_and_newlines_in_a_name_are_neutralised(tmp_path: Path) -> None:
    # "\e[2J" clears the screen; "\n" could fake an extra row.
    text = BRACKETS.replace("Name with [bold]brackets[/bold]", r"clear\e[2J\nfake row")
    (tmp_path / "a.yaml").write_text(text, encoding="utf-8")

    result = runner.invoke(app, ["list-attacks", "--corpus", str(tmp_path)])

    assert result.exit_code == 0
    assert "\x1b" not in result.stdout
    assert "clear<U+001B>[2J fake row" in result.stdout
