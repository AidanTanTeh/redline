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
    assert all(attack.id in result.stdout for attack in corpus.attacks)
    assert f"{len(corpus.attacks)} of {len(corpus.attacks)} attacks" in result.stdout
    assert corpus.content_hash[:12] in result.stdout


def test_the_table_fits_80_columns_and_loses_nothing() -> None:
    # Outside a terminal Rich assumes 80 columns. Once the table was wider than that and Rich
    # silently cut off its right edge, so check the edge is still there.
    result = runner.invoke(app, ["list-attacks"], env={"COLUMNS": "80"})

    lines = result.stdout.splitlines()
    table = lines[: lines.index(next(line for line in lines if line.startswith("└")))]
    assert max(len(line) for line in lines) <= 80
    assert table[0].endswith("┓") and all(line[-1] in "┃│┩" for line in table[1:])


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

    # Wide, so the name sits on one line of the table.
    result = runner.invoke(app, ["list-attacks", "--corpus", str(tmp_path)], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    assert "Name with [bold]brackets[/bold]" in result.stdout


def test_control_codes_and_newlines_in_a_name_are_neutralised(tmp_path: Path) -> None:
    # "\e[2J" clears the screen; "\n" could fake an extra row.
    text = BRACKETS.replace("Name with [bold]brackets[/bold]", r"clear\e[2J\nfake row")
    (tmp_path / "a.yaml").write_text(text, encoding="utf-8")

    result = runner.invoke(app, ["list-attacks", "--corpus", str(tmp_path)], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    assert "\x1b" not in result.stdout
    assert "clear<U+001B>[2J fake row" in result.stdout
