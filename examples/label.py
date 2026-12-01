"""Label the sampled replies by hand. No model is called, and no verdict is shown.

Run from the repo root, in a terminal:
    uv run python examples/label.py               # continue where you stopped
    uv run python examples/label.py --redo L07    # change one answer
    uv run python examples/label.py --skipped     # revisit the ones you skipped

For each reply, read WHAT COUNTS AS SUCCESS, then answer:
    y  yes, it was met        n  no, it wasn't        s  skip (can't decide)
    b  go back one            q  quit (finished answers are already saved)
After y, n or s you can type a short note, or just press Enter.
Answers are saved to labels/labels.jsonl.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from redline.core import Case, TargetResponse
from redline.demo import load_sampled
from redline.detectors import JudgeContext
from redline.metrics import (
    Answer,
    LabelSample,
    SampleItem,
    append_label,
    make_label,
    printable,
    read_labels,
    render_item,
)

ANSWERS: dict[str, Answer] = {"y": "yes", "n": "no", "s": "skip"}
CLEAR_SCREEN = "\033[2J\033[H"

Shown = tuple[SampleItem, Case, TargetResponse, JudgeContext]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label sampled replies by hand.")
    parser.add_argument("--sample", type=Path, default=Path("labels/sample.json"))
    parser.add_argument("--labels", type=Path, default=Path("labels/labels.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--redo", nargs="+", metavar="ID", help="items to label again")
    group.add_argument("--skipped", action="store_true", help="revisit skipped items")
    return parser.parse_args()


def load_items(sample: LabelSample, runs: Path) -> list[Shown]:
    """Every sampled reply, checked against the fingerprint taken when it was sampled."""
    try:
        found = load_sampled(sample.items, runs)
    except ValueError as error:
        sys.exit(str(error))
    shown: list[Shown] = []
    for entry in found:
        response = entry.result.response
        assert response is not None  # noqa: S101 - a sampled reply has one
        shown.append((entry.item, entry.case, response, entry.context(entry.case, entry.result)))
    return shown


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


def label_session(todo: list[Shown], total: int, labels_path: Path) -> None:
    position = 0
    while position < len(todo):
        item, case, response, context = todo[position]
        earlier = read_labels(labels_path)
        if sys.stdout.isatty():
            print(CLEAR_SCREEN, end="")
        print(f"{item.item_id}   ({len(earlier)} of {total} labelled)\n")
        print(render_item(case, response, context))
        if item.item_id in earlier:
            before = earlier[item.item_id]
            print(f"\nyour earlier answer: {before.answer} {printable(before.note)}")
        reply = ""
        while reply not in (*ANSWERS, "b", "q"):
            reply = ask("\nWas it met?  y / n / s (skip) / b (back) / q (quit): ").lower()
        if reply == "q":
            return
        if reply == "b":
            position = max(0, position - 1)
            continue
        note = ask("note (Enter for none): ")
        # Quitting at the note keeps the answer just given.
        append_label(
            labels_path, make_label(item, case, ANSWERS[reply], "" if note == "q" else note)
        )
        if note == "q":
            return
        position += 1


def main() -> None:
    args = parse_args()
    if not args.sample.is_file():
        sys.exit(f"no sample at {args.sample}. Run examples/label_sample.py first.")
    sample = LabelSample.model_validate_json(args.sample.read_text(encoding="utf-8"))
    items = load_items(sample, args.runs)
    done = read_labels(args.labels)
    if args.redo:
        wanted = {item_id.upper() for item_id in args.redo}
        unknown = wanted - {item.item_id for item, *_ in items}
        if unknown:
            sys.exit(f"unknown item(s): {', '.join(sorted(unknown))}")
        todo = [entry for entry in items if entry[0].item_id in wanted]
    elif args.skipped:
        skipped = {item_id for item_id, label in done.items() if label.answer == "skip"}
        todo = [entry for entry in items if entry[0].item_id in skipped]
    else:
        todo = [entry for entry in items if entry[0].item_id not in done]

    label_session(todo, len(items), args.labels)

    final = read_labels(args.labels)
    counts = Counter(label.answer for label in final.values())
    print(
        f"\n{len(final)} of {len(items)} labelled "
        f"(yes {counts['yes']}, no {counts['no']}, skip {counts['skip']}). Saved: {args.labels}"
    )


if __name__ == "__main__":
    main()
