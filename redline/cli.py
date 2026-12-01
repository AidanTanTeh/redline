"""The `redline` command. A thin wrapper: the work is done by the library.

Nothing else in Redline may import this module.
"""

from pathlib import Path
from typing import Annotated

import typer

from redline import __version__
from redline.attacks import CorpusError, load_corpus
from redline.core import OWASP_LLM_2026, AttackCategory
from redline.metrics import printable

# Exit code for bad usage or bad input files. Typer uses the same one for unknown options.
EXIT_USAGE = 2

app = typer.Typer(
    help="Prompt-injection red-teaming for LLM apps. Test only what you own or may test.",
    no_args_is_help=True,
    add_completion=False,
    # Plain text. With markup on, "[...]" in help or error text is read as styling.
    rich_markup_mode=None,
    # A crash report must never print local variables: they can hold API keys.
    pretty_exceptions_show_locals=False,
)


def _print_version(wanted: bool) -> None:
    if wanted:
        typer.echo(f"redline {__version__}")
        raise typer.Exit()


# The callback holds options of `redline` itself. Having one also makes Typer keep
# `list-attacks` as a sub-command while it is the only one.
@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,  # handled before anything else is checked
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    pass


@app.command()
def list_attacks(
    category: Annotated[
        AttackCategory | None, typer.Option(help="Show only this category.")
    ] = None,
    corpus: Annotated[
        Path | None, typer.Option(help="A folder of attack YAML files instead of the bundled one.")
    ] = None,
) -> None:
    """List the attacks in the corpus."""
    try:
        loaded = load_corpus(corpus)
    except CorpusError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    shown = [a for a in loaded.attacks if category is None or a.category is category]

    # Column widths follow the longest value, so long ids don't push the table out of line.
    id_width = max((len(a.id) for a in shown), default=2)
    category_width = max((len(a.category) for a in shown), default=8)
    typer.echo(f"{'id':{id_width}}  {'category':{category_width}}  {'OWASP':10}  needs  name")
    for attack in shown:
        needs = "judge" if attack.needs_judge else "tools" if attack.needs_tools else "-"
        # A custom corpus is someone else's text: one line, and no terminal control codes.
        name = printable(" ".join(attack.name.split()))
        typer.echo(
            f"{attack.id:{id_width}}  {attack.category:{category_width}}  "
            f"{OWASP_LLM_2026[attack.category]:10}  {needs:5}  {name}"
        )
    typer.echo(
        f"\n{len(shown)} of {len(loaded.attacks)} attacks, corpus {loaded.content_hash[:12]}"
    )
