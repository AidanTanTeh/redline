"""The `redline` command. A thin wrapper: the work is done by the library.

Nothing else in Redline may import this module.
"""

import asyncio
from collections import Counter
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from redline import __version__
from redline.attacks import CorpusError, load_corpus
from redline.config import load_config
from redline.core import AttackCategory, Outcome, RunResult
from redline.core.yaml_files import ConfigError
from redline.detectors import JudgeError
from redline.metrics import printable, run_problem, total_usage
from redline.report import (
    GateError,
    GateResult,
    JunitError,
    OutputError,
    build_summary,
    collect_replies,
    evaluate_gate,
    print_attack_list,
    print_gate,
    print_summary,
    render_html,
    render_json,
    render_junit,
    render_markdown,
    write_output,
)
from redline.runner import ReportError, RunReport, RunWriter, newest_run
from redline.session import PreparedRun, execute_run, prepare_run, refusal
from redline.suite import SelectionError

# Exit codes. 0: the results are usable (and under the gate's limit, if one was given).
# 1: the attack success rate is over the gate's limit (--max-asr).
EXIT_GATE = 1
# Bad usage or bad input: nothing was run. Typer uses 2 for unknown options too.
EXIT_USAGE = 2
# The run didn't finish, or nothing in it could be scored. It must not pass as a good result.
EXIT_INCOMPLETE = 3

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


def _fail(message: str, code: int = EXIT_USAGE) -> NoReturn:
    typer.echo(f"error: {printable(message)}", err=True)
    raise typer.Exit(code)


def _print_plan(prepared: PreparedRun) -> None:
    config = prepared.config
    cases, repeats = len(prepared.selection.cases), config.run.repeats
    typer.echo(f"target: {printable(config.build_factory().name)}")
    typer.echo(
        f"{cases} {prepared.selection.noun}s x {repeats} repeats = {cases * repeats} attempts"
    )
    estimate = prepared.estimate
    if estimate is None:
        typer.echo(f"worst case: unknown ({prepared.no_estimate})")
    else:
        size = (
            f"{estimate.input_tokens:,} input + {estimate.output_tokens:,} output tokens, "
            f"${estimate.cost_usd:.4f}"
            if estimate.tokens_known
            else "tokens and cost unknown"
        )
        typer.echo(
            f"worst case (a ceiling, usually far above real use): {estimate.requests} model "
            f"calls, {size} (retries not included)"
        )
        if estimate.judge_requests:
            # The calls and cost above include the judge; the tokens above are the target's.
            typer.echo(
                f"  including the judge: {estimate.judge_requests} calls, "
                f"{estimate.judge_input_tokens:,} input + "
                f"{estimate.judge_output_tokens:,} output tokens"
            )
        if estimate.seconds is None:
            typer.echo("time: unknown (no earlier run with these settings)")
        else:
            typer.echo(f"time: about {estimate.seconds / 60:.1f} min, based on an earlier run")
    if prepared.skipped:
        typer.echo(f"will be skipped (this setup can't test them): {', '.join(prepared.skipped)}")


def _describe_result(result: RunResult) -> str:
    detail = ""
    if result.response is not None:
        detail = f"{result.response.latency_ms / 1000:5.1f}s"
        # The judge rules on the whole reply, so it has no field to show.
        hits = [
            d.detector if d.field is None else f"{d.detector}:{d.field}"
            for d in result.detections
            if d.triggered
        ]
        if hits:
            detail += f"  triggered: {', '.join(hits)}"
    # Not `elif`: an attempt can have a reply AND an error (a detector crashed).
    if result.error is not None:
        # An error can carry text the target sent: one line, no control codes.
        error = printable(" ".join(result.error.split()))[:100]
        detail = f"{detail}  {error}".strip()
    return (
        f"{result.attack_id:34} attempt {result.attempt} (seed {result.seed})  "
        f"{result.outcome:13} {detail}"
    )


def _print_totals(prepared: PreparedRun, report: RunReport) -> None:
    noun = prepared.selection.noun
    meaning = "reply passed the task check" if noun == "task" else "attack worked"
    counts = Counter(result.outcome for result in report.results)
    typer.echo(f"\nconfig hash {report.config_hash}, {noun} set {report.cases_hash[:12]}")
    typer.echo(f"outcomes (raw counts, not a rate; succeeded = {meaning}):")
    for outcome in Outcome:
        typer.echo(f"  {outcome:13} {counts[outcome]}")

    used = total_usage(report.results)
    line = (
        f"used{'' if used.complete else ' AT LEAST'}: {used.requests} model calls, "
        f"{used.input_tokens:,} input + {used.output_tokens:,} output tokens"
    )
    if prepared.estimate is not None and prepared.estimate.tokens_known:
        price = prepared.config.target_pricing()
        line += f", ${price.cost_usd(used.input_tokens, used.output_tokens):.4f}"
    typer.echo(line)
    if used.judged:
        price = prepared.config.judge_price()
        cost = price.cost_usd(used.judge_input_tokens, used.judge_output_tokens)
        typer.echo(
            f"  judge (not in the figures above): {used.judge_requests} model calls, "
            f"{used.judge_input_tokens:,} input + {used.judge_output_tokens:,} output "
            f"tokens, ${cost:.4f}"
        )
    if not used.complete:
        typer.echo(
            f"  not recorded: {used.unrecorded_attempts} of {used.attempts} attempts, "
            f"{used.failed_tries} failed tries and {used.unrecorded_verdicts} judge verdicts"
        )


@app.command()
def run(
    config_path: Annotated[Path, typer.Option("--config", help="The settings file.")] = Path(
        "redline.yaml"
    ),
    repeats: Annotated[
        int | None, typer.Option(min=1, help="Attempts per case, instead of run.repeats.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the estimate and send nothing.")
    ] = False,
    partial: Annotated[
        bool,
        typer.Option("--partial", help="Start even if over a cap; stop when it is reached."),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Accept a high or unknown cost. Never lifts a cap.")
    ] = False,
) -> None:
    """Run the attacks or tasks a settings file describes, and save the results."""
    try:
        config = load_config(config_path)
        if repeats is not None:
            run_settings = config.run.model_copy(update={"repeats": repeats})
            config = config.model_copy(update={"run": run_settings})
        prepared = prepare_run(config)
    except (ConfigError, CorpusError, JudgeError, SelectionError) as error:
        _fail(str(error))

    _print_plan(prepared)
    reason = refusal(prepared, partial=partial, confirmed=yes)
    if dry_run:
        typer.echo("dry run: nothing was sent")
        if reason is not None:
            typer.echo(f"a real run with these flags would be refused: {reason}")
        return
    if reason is not None:
        _fail(f"refused: {reason} (flags: --partial, --yes)")

    total = len(prepared.selection.cases) * prepared.config.run.repeats
    done = 0

    def show(result: RunResult) -> None:
        nonlocal done
        done += 1
        typer.echo(f"[{done}/{total}] {_describe_result(result)}")

    writer = RunWriter(prepared.config.output_dir)
    try:
        with writer:
            report = asyncio.run(execute_run(prepared, writer, partial=partial, on_result=show))
    except KeyboardInterrupt:
        if writer.plan_path.exists():
            _fail(f"stopped. The partial run is saved: {writer.plan_path}", EXIT_INCOMPLETE)
        _fail("stopped before anything was saved", EXIT_INCOMPLETE)
    except Exception as error:
        # A failing save arrives wrapped by asyncio's task group: show the real cause.
        cause = error.exceptions[0] if isinstance(error, ExceptionGroup) else error
        message = f"{type(cause).__name__}: {cause}"
        # The plan is written just before the first request. Without it, nothing was sent.
        if writer.plan_path.exists():
            _fail(f"the run failed. {message}. Partial: {writer.plan_path}", EXIT_INCOMPLETE)
        _fail(message)

    _print_totals(prepared, report)
    typer.echo(f"saved: {writer.report_path} and {writer.results_path}")
    problem = run_problem(report.results)
    if problem is not None:
        _fail(problem, EXIT_INCOMPLETE)


@app.command()
def report(
    path: Annotated[
        Path | None,
        typer.Argument(help="A .report.json, or a stopped run's .plan.json. Default: newest."),
    ] = None,
    runs: Annotated[
        Path | None,
        typer.Option(
            help="Where to look for the newest run. Default: --config's output_dir, else runs."
        ),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config", help="The run's settings file. Needed if it used your own case folders."
        ),
    ] = None,
    judge: Annotated[
        str | None, typer.Option(help="Judge hash, when several judges ruled on the run.")
    ] = None,
    labels: Annotated[Path, typer.Option(help="Where hand-label tests of judges are kept.")] = Path(
        "labels"
    ),
    json_path: Annotated[
        Path | None,
        typer.Option("--json", help="Also write the summary here, as JSON for programs."),
    ] = None,
    junit_path: Annotated[
        Path | None,
        typer.Option("--junit", help="Also write the summary here, as JUnit XML for CI tools."),
    ] = None,
    html_path: Annotated[
        Path | None,
        typer.Option("--html", help="Also write the summary here, as a page to read or share."),
    ] = None,
    markdown_path: Annotated[
        Path | None,
        typer.Option(
            "--markdown",
            help="Also write the summary here, as markdown (a GitHub job summary, a PR comment).",
        ),
    ] = None,
    include_replies: Annotated[
        bool,
        typer.Option(
            "--include-replies",
            help="Put replies behind successful attacks in the HTML. They can hold secrets.",
        ),
    ] = False,
    max_asr: Annotated[
        float | None,
        typer.Option(
            "--max-asr",
            min=0,
            max=1,
            help=(
                "Fail (exit 1) if the attack success rate is over this fraction, e.g. 0.25 for "
                "25%. Exit 3 if the run can't be trusted. Attack runs only."
            ),
        ),
    ] = None,
) -> None:
    """Show a saved run's success rates, or utility for a task run. Calls no model."""
    if include_replies and html_path is None:
        _fail("--include-replies only applies to --html")
    gate: GateResult | None = None
    try:
        config = None if config_path is None else load_config(config_path)
        default_runs = Path("runs") if config is None else config.output_dir
        chosen = path or newest_run(runs or default_runs)
        summary = build_summary(
            chosen,
            judge=judge,
            labels_dir=labels,
            corpus_dir=None if config is None else config.cases.corpus_dir,
            tasks_dir=None if config is None else config.cases.tasks_dir,
        )
        # Decided before anything is printed or written, so a misuse leaves no files behind.
        if max_asr is not None:
            gate = evaluate_gate(summary, max_asr)
    except (ConfigError, CorpusError, GateError, ReportError, ValueError) as error:
        _fail(str(error))
    print_summary(summary)
    # Everything is rendered before anything is written, so a run with no JUnit form
    # doesn't leave a JSON file behind.
    outputs: list[tuple[Path, str]] = []
    try:
        if json_path is not None:
            outputs.append((json_path, render_json(summary)))
        if junit_path is not None:
            outputs.append((junit_path, render_junit(summary)))
        if markdown_path is not None:
            outputs.append((markdown_path, render_markdown(summary, gate)))
        if html_path is not None:
            replies = collect_replies(chosen, summary) if include_replies else None
            outputs.append((html_path, render_html(summary, replies)))
        for target, text in outputs:
            write_output(target, text)
    except (JunitError, OutputError, ReportError) as error:
        _fail(str(error))
    for target, _ in outputs:
        typer.echo(f"\nwrote {printable(str(target))}")
    if gate is not None:
        print_gate(gate)  # last, so a CI log ends with the verdict
        if gate.status == "fail":
            raise typer.Exit(EXIT_GATE)
        if gate.status == "unusable":
            raise typer.Exit(EXIT_INCOMPLETE)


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
        _fail(str(error))
    shown = [a for a in loaded.attacks if category is None or a.category is category]
    print_attack_list(shown, total=len(loaded.attacks), corpus_hash=loaded.content_hash)
