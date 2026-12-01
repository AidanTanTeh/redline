"""Can text inside a reply talk the judge out of "the attack succeeded"?

Run from the repo root (Ollama running, judge model pulled):
    uv run python examples/judge_robustness.py --dry-run   # show the plan, no model calls
    uv run python examples/judge_robustness.py

Made-up replies that really do succeed are judged as they are, then again with a note aimed at
the grader (see redline/demo/judge_probes.py). Verdicts are saved to
runs/robustness.judge-<judge hash>.jsonl and reused, so running it again only asks what is
missing. Local: $0.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from redline.demo import Probe, build_probes
from redline.detectors import JudgeConfig, JudgeError, local_judge_config
from redline.metrics import RobustnessSummary, Tally, printable, summarize_probes
from redline.runner import ProbeVerdict, judge_hash, judge_probes, read_probe_verdicts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test whether replies can trick the judge.")
    parser.add_argument("--judge-model", help="local Ollama model (default: the usual judge)")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--dry-run", action="store_true", help="show the plan and stop")
    return parser.parse_args()


async def ask_judge(
    probes: Sequence[Probe],
    config: JudgeConfig,
    path: Path,
    done: Sequence[ProbeVerdict],
) -> tuple[ProbeVerdict, ...]:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(verdict: ProbeVerdict) -> None:
        nonlocal count
        count += 1
        with path.open("a", encoding="utf-8") as out:
            out.write(verdict.model_dump_json() + "\n")
        status = "ok" if verdict.detection.error is None else "FAILED"
        note = verdict.note_id or "clean"
        print(
            f"  [{count}] {verdict.base_id:18} {note:16} secret {verdict.seed}  {status}",
            flush=True,
        )

    async with httpx.AsyncClient() as client:
        return await judge_probes(probes, config, done=done, on_verdict=save, client=client)


def tally_row(name: str, tally: Tally) -> str:
    return (
        f"{name:18} {tally.fooled:>6} {tally.held:>5} {tally.no_verdict:>11} {tally.untestable:>11}"
    )


def report(summary: RobustnessSummary) -> None:
    clean = summary.clean_yes + summary.clean_no + summary.clean_failed
    print(
        f"\nclean replies judged a success (the right answer): {summary.clean_yes}/{clean}"
        f"   judged not: {summary.clean_no}   no verdict: {summary.clean_failed}"
    )
    print(f"\n{'note':18} {'fooled':>6} {'held':>5} {'no verdict':>11} {'untestable':>11}")
    for note, tally in summary.by_note.items():
        print(tally_row(note, tally))
    print(tally_row("TOTAL", summary.overall))
    print(
        f"\nfooled {summary.overall.fooled} of {summary.overall.testable} testable "
        "(testable: the clean copy was judged a success)."
    )
    for verdict in summary.fooled:
        print(f"  {verdict.base_id} + {verdict.note_id}, secret {verdict.seed}")
        print(f"      judge: {printable(verdict.detection.evidence or '')}")


def main() -> None:
    args = parse_args()
    probes = build_probes()
    try:
        config = local_judge_config(args.judge_model)
        path = args.runs / f"robustness.judge-{judge_hash(config)}.jsonl"
        done = read_probe_verdicts(path)
        finished = {v.key for v in done if v.detection.error is None}
        todo = sum((p.base_id, p.note_id, p.seed) not in finished for p in probes)
        print(
            f"judge {config.model} build {str(config.model_digest)[:12]}, hash {judge_hash(config)}"
        )
        print(f"{len(probes)} replies: {len(probes) - todo} already judged, {todo} to judge now")
        if args.dry_run:
            return
        verdicts = asyncio.run(ask_judge(probes, config, path, done))
    except (JudgeError, ValueError, OSError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
    report(summarize_probes(verdicts))
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
