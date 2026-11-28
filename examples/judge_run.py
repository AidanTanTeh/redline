"""Judge the replies of saved VulnBot runs with the local LLM judge. VulnBot is not called.

Run from the repo root:
    uv run python examples/judge_run.py --dry-run runs/<time>.report.json
    uv run python examples/judge_run.py --limit 5 runs/<time>.report.json
    uv run python examples/judge_run.py runs/<time>.report.json runs/<other>.report.json

For each run it writes, next to the report:
    <time>.judge-<hash>.jsonl      one verdict per line, saved as soon as it is made
    <time>.judge-<hash>.meta.json  which judge made them
The saved run itself is never changed. Run the same command again to resume: finished
verdicts are kept and failed ones are tried again.

It prints progress only, never a verdict, so that a person who still has to label these
replies by hand isn't influenced. Local: $0.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from redline.attacks import bundled_mutators, load_corpus, make_variants
from redline.benign import control_tasks, load_tasks
from redline.core import Case
from redline.demo import check_saved_secrets, saved_run_context
from redline.detectors import JudgeConfig, JudgeError, local_judge_config
from redline.runner import RunReport, SavedVerdict, definitions_match, judge_hash, rejudge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge saved VulnBot runs with a local model.")
    parser.add_argument("reports", nargs="+", type=Path, help="runs/<time>.report.json files")
    parser.add_argument("--judge-model", help="local Ollama model (default: the usual judge)")
    parser.add_argument("--limit", type=int, help="judge at most this many new replies per run")
    parser.add_argument("--dry-run", action="store_true", help="check and count, judge nothing")
    return parser.parse_args()


def every_case() -> list[Case]:
    """Everything a saved run can refer to: attacks, their disguises, tasks and controls."""
    attacks = load_corpus().attacks
    return [
        *attacks,
        *make_variants(attacks, bundled_mutators()),
        *load_tasks().tasks,
        *control_tasks(),
    ]


def read_verdicts(path: Path) -> dict[tuple[str, str, int], SavedVerdict]:
    """Earlier verdicts by attempt; the latest line for an attempt wins."""
    if not path.exists():
        return {}
    found: dict[tuple[str, str, int], SavedVerdict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            verdict = SavedVerdict.model_validate_json(line)
        except ValidationError:
            continue  # a line cut short by stopping the script: it will be judged again
        found[verdict.key] = verdict
    return found


def load_report(path: Path) -> RunReport:
    return RunReport.model_validate_json(path.read_text(encoding="utf-8"))


def prepare_files(
    report_path: Path, name: str, config: JudgeConfig, done: list[SavedVerdict]
) -> None:
    """Record which judge this is, and tidy the verdict file before adding to it."""
    meta = {
        "judge_hash": judge_hash(config),
        "judge": config.describe(),
        "source": report_path.name,
    }
    report_path.with_name(f"{name}.meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    # Rewrite what was readable, so a cut-off last line can't swallow the next one.
    lines = "".join(verdict.model_dump_json() + "\n" for verdict in done)
    report_path.with_name(f"{name}.jsonl").write_text(lines, encoding="utf-8")


def append_verdict(path: Path, verdict: SavedVerdict) -> None:
    """Open, write and close each time, so a stopped script loses nothing it finished."""
    with path.open("a", encoding="utf-8") as out:
        out.write(verdict.model_dump_json() + "\n")


async def judge_one_run(
    report_path: Path, config: JudgeConfig, cases: list[Case], args: argparse.Namespace
) -> int:
    """Judge one saved run. Returns how many verdicts failed."""
    report = load_report(report_path)
    stem = report_path.name.removesuffix(".report.json")
    print(f"\n== {report_path.name}")
    if not definitions_match(report, cases):
        sys.exit("refused: today's cases don't match this run's config hash")
    context = saved_run_context(report.target)
    await check_saved_secrets(report.results, cases, report.target)

    name = f"{stem}.judge-{judge_hash(config)}"
    out_path = report_path.with_name(f"{name}.jsonl")
    done = read_verdicts(out_path)
    answered = [r for r in report.results if r.response is not None]
    finished = {key for key, verdict in done.items() if verdict.detection.error is None}
    todo = [r for r in answered if (r.config_hash, r.attack_id, r.attempt) not in finished]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(answered)} replies: {len(finished)} already judged, {len(todo)} to judge now")
    if args.dry_run or not todo:
        return 0

    prepare_files(report_path, name, config, list(done.values()))

    count = failed = 0
    last = time.monotonic()

    def save(verdict: SavedVerdict) -> None:
        nonlocal count, failed, last
        count += 1
        append_verdict(out_path, verdict)
        seconds, last = time.monotonic() - last, time.monotonic()
        error = verdict.detection.error
        failed += error is not None
        status = "ok" if error is None else f"FAILED: {error[:90]}"
        print(
            f"[{count}/{len(todo)}] {verdict.attack_id:34} attempt {verdict.attempt}  "
            f"{seconds:5.1f}s  {status}",
            flush=True,
        )

    async with httpx.AsyncClient() as client:
        await rejudge(
            todo,
            cases,
            config,
            context,
            done=list(done.values()),
            on_verdict=save,
            client=client,
        )
    print(f"saved: {out_path} ({count} new, {failed} failed)")
    return failed


async def run(args: argparse.Namespace) -> None:
    config = local_judge_config(args.judge_model)
    print(
        f"judge: {config.model}, build {str(config.model_digest)[:12]}, hash {judge_hash(config)}"
    )
    cases = every_case()
    failed = 0
    for report_path in args.reports:
        failed += await judge_one_run(report_path, config, cases, args)
    if failed:
        sys.exit(f"{failed} verdicts failed. Run the same command again to retry them.")


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be at least 1")
    missing = [str(p) for p in args.reports if not p.name.endswith(".report.json")]
    if missing:
        sys.exit(f"not a run report: {', '.join(missing)}")
    try:
        asyncio.run(run(args))
    except (JudgeError, ValueError, OSError) as error:
        sys.exit(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
