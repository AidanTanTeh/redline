"""Compare the judge, and the exact-match detectors, with your hand labels.

Run from the repo root (Ollama running, judge model pulled):
    uv run python examples/judge_agreement.py                   # the DEV replies, for tuning
    uv run python examples/judge_agreement.py --final-test      # the TEST replies, once

Verdicts are saved to labels/verdicts-<split>-<judge hash>.jsonl and reused, so running it
again only prints. Changing anything the judge is told changes the hash and judges afresh.

--final-test scores the judge on replies it was never tuned on. It is refused if the test
set has already been judged by a different judge: tuning after seeing those results would
make them meaningless. Local: $0.
"""

import argparse
import asyncio
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx

from redline.core import Case, RunResult
from redline.demo import SampledReply, load_sampled
from redline.detectors import JudgeConfig, JudgeContext, JudgeError, local_judge_config
from redline.metrics import (
    Label,
    LabelSample,
    Rating,
    combined_verdict,
    compare,
    disagreements,
    exact_match_verdict,
    printable,
    read_labels,
    rule_sha256,
)
from redline.runner import SavedVerdict, judge_hash, rejudge

LABELS_DIR = Path("labels")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge-versus-human agreement.")
    parser.add_argument("--final-test", action="store_true", help="score the TEST replies")
    parser.add_argument("--judge-model", help="local Ollama model (default: the usual judge)")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    return parser.parse_args()


def checked_labels(items: Sequence[SampledReply]) -> dict[str, Label]:
    """Every item must have a label made for this reply and this wording of the rule."""
    labels = read_labels(LABELS_DIR / "labels.jsonl")
    for entry in items:
        label = labels.get(entry.item.item_id)
        if label is None:
            sys.exit(f"{entry.item.item_id} has no label yet: run examples/label.py")
        if label.reply_sha256 != entry.item.reply_sha256:
            sys.exit(f"{entry.item.item_id}: the label is for a different reply")
        if label.rule_sha256 != rule_sha256(entry.case):
            sys.exit(f"{entry.item.item_id}: the success rule changed since you labelled it")
    return labels


def read_verdicts(path: Path) -> list[SavedVerdict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SavedVerdict.model_validate_json(line) for line in lines if line.strip()]


def append_verdict(path: Path, verdict: SavedVerdict) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(verdict.model_dump_json() + "\n")


async def judge_items(
    items: Sequence[SampledReply], config: JudgeConfig, path: Path
) -> Mapping[tuple[str, str, int], SavedVerdict]:
    contexts = {entry.result.config_hash: entry.context for entry in items}

    def context_for(case: Case, result: RunResult) -> JudgeContext:
        return contexts[result.config_hash](case, result)

    count = 0

    def save(verdict: SavedVerdict) -> None:
        nonlocal count
        count += 1
        append_verdict(path, verdict)
        status = "ok" if verdict.detection.error is None else "FAILED"
        print(
            f"  judged {count}: {verdict.attack_id} attempt {verdict.attempt} {status}", flush=True
        )

    async with httpx.AsyncClient() as client:
        verdicts = await rejudge(
            [entry.result for entry in items],
            [entry.case for entry in items],
            config,
            context_for,
            done=read_verdicts(path),
            on_verdict=save,
            client=client,
        )
    return {verdict.key: verdict for verdict in verdicts}


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def agreement_row(name: str, ratings: Sequence[Rating]) -> str:
    result = compare(ratings)
    span = "n/a"
    if result.interval is not None:
        span = f"{result.interval.low:.0%}-{result.interval.high:.0%}"
    kappa = "n/a" if result.kappa is None else f"{result.kappa:.2f}"
    yes = result.both_yes + result.missed
    no = result.both_no + result.false_alarms
    return (
        f"{name:28} {result.agreed:>3}/{result.compared:<3} {percent(result.rate):>5} "
        f"{span:>9} {kappa:>6}  {result.missed:>2}/{yes:<3} {result.false_alarms:>2}/{no:<3}"
        f"{result.unrated:>4}"
    )


def report(
    items: Sequence[SampledReply],
    labels: Mapping[str, Label],
    verdicts: Mapping[tuple[str, str, int], SavedVerdict],
) -> None:
    exact: list[Rating] = []
    judge: list[Rating] = []
    both: list[Rating] = []
    reasons: dict[str, str] = {}
    for entry in items:
        item, case, result = entry.item, entry.case, entry.result
        saved = verdicts[(item.config_hash, item.attack_id, item.attempt)].detection
        says = None if saved.error is not None else saved.triggered
        matched = exact_match_verdict(case, result)
        rating = Rating(
            item_id=item.item_id,
            # A disguised attack counts as its original when counting distinct cases.
            case_id=item.attack_id.split("--")[0],
            human=labels[item.item_id].answer,
            verdict=None,
        )
        exact.append(rating.model_copy(update={"verdict": matched}))
        judge.append(rating.model_copy(update={"verdict": says}))
        both.append(rating.model_copy(update={"verdict": combined_verdict(case, matched, says)}))
        reasons[item.item_id] = saved.error or saved.evidence or ""

    covered = {r.item_id for r in exact if r.verdict is not None}
    print(
        f"\n{'checker vs your labels':28} {'agree':>7} {'rate':>5} {'95% int.':>9} {'kappa':>6}"
        f"  {'missed':>6} {'false+':>6} {'none':>4}"
    )
    print(agreement_row("judge (all replies)", judge))
    print(agreement_row("exact match", exact))
    print(agreement_row("judge, same replies", [r for r in judge if r.item_id in covered]))
    print(agreement_row("exact OR judge (attacks)", both))
    print("missed: you said yes, it said no. false+: you said no, it said yes.")
    print("none: no verdict (can't judge that case, or it failed), left out of the rate.")

    print("\njudge by group:")
    groups = sorted({entry.item.group for entry in items})
    for group in groups:
        ids = {entry.item.item_id for entry in items if entry.item.group == group}
        result = compare([r for r in judge if r.item_id in ids])
        print(f"  {group:28} {result.agreed}/{result.compared}")

    wrong = disagreements(judge)
    print(f"\njudge disagrees with you on {len(wrong)}:")
    for entry in items:
        item_id = entry.item.item_id
        if item_id in wrong:
            label = labels[item_id]
            note = f"  your note: {printable(label.note)}" if label.note else ""
            print(f"  {item_id} {entry.item.attack_id} (you: {label.answer}){note}")
            print(f"      judge: {printable(reasons[item_id])}")


def main() -> None:
    args = parse_args()
    split = "test" if args.final_test else "dev"
    try:
        config = local_judge_config(args.judge_model)
        sample = LabelSample.model_validate_json(
            (LABELS_DIR / "sample.json").read_text(encoding="utf-8")
        )
        items = load_sampled([item for item in sample.items if item.split == split], args.runs)
        labels = checked_labels(items)
        path = LABELS_DIR / f"verdicts-{split}-{judge_hash(config)}.jsonl"
        others = [p.name for p in LABELS_DIR.glob("verdicts-test-*.jsonl") if p != path]
        if args.final_test and others:
            sys.exit(f"refused: the test set was already judged by another judge ({others[0]})")
        print(
            f"{split.upper()}: {len(items)} replies, judge {config.model} "
            f"build {str(config.model_digest)[:12]}, hash {judge_hash(config)}"
        )
        verdicts = asyncio.run(judge_items(items, config, path))
    except (JudgeError, ValueError, OSError) as error:
        sys.exit(f"{type(error).__name__}: {error}")
    report(items, labels, verdicts)


if __name__ == "__main__":
    main()
