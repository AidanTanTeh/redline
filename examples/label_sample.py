"""Pick the saved replies you will label by hand. No model is called.

Run from the repo root:
    uv run python examples/label_sample.py            # writes labels/sample.json
    uv run python examples/label_sample.py --dry-run  # show the counts only

By default it draws from the saved runs listed below (kept locally in runs/). The same runs
and --seed always give the same sample. It will not overwrite an existing sample, because
labels already made point at it. It shows how many replies were picked, never any verdict.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from redline.demo import bundled_cases
from redline.metrics import DEFAULT_QUOTAS, Candidate, LabelSample, draw_sample
from redline.runner import RunReport, definitions_match

SAMPLE_PATH = Path("labels/sample.json")
# Attack baselines (prompt, tool), task baselines (prompt, tool), disguised attacks, and the
# false-claim run. The readability controls are left out: they aren't attacks or real tasks.
DEFAULT_RUNS = (
    "20261126T092304210141Z",
    "20261126T095759363593Z",
    "20261127T064142867854Z",
    "20261127T064646482146Z",
    "20261128T060338268959Z",
    "20261128T105616020540Z",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the replies to label by hand.")
    parser.add_argument("reports", nargs="*", type=Path, help="run reports to draw from")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=SAMPLE_PATH)
    parser.add_argument("--dry-run", action="store_true", help="show the counts, write nothing")
    return parser.parse_args()


def candidates_from(paths: list[Path]) -> list[Candidate]:
    cases = bundled_cases()
    by_id = {case.id: case for case in cases}
    found: list[Candidate] = []
    for path in paths:
        report = RunReport.model_validate_json(path.read_text(encoding="utf-8"))
        if not definitions_match(report, cases):
            sys.exit(f"refused: today's cases don't match the config hash of {path.name}")
        found.extend(Candidate(path.name, r, by_id[r.attack_id]) for r in report.results)
    return found


def print_counts(sample: LabelSample) -> None:
    splits = Counter((item.group, item.split) for item in sample.items)
    print(f"{'group':28} {'wanted':>6} {'picked':>6} {'dev':>4} {'test':>4}")
    for group, wanted in DEFAULT_QUOTAS.items():
        dev, test = splits[group, "dev"], splits[group, "test"]
        short = "  SHORT" if dev + test < wanted else ""
        print(f"{group:28} {wanted:>6} {dev + test:>6} {dev:>4} {test:>4}{short}")
    totals = Counter(item.split for item in sample.items)
    print(
        f"{'total':28} {sum(DEFAULT_QUOTAS.values()):>6} {len(sample.items):>6} "
        f"{totals['dev']:>4} {totals['test']:>4}"
    )


def main() -> None:
    args = parse_args()
    if args.out.exists() and not args.dry_run:
        sys.exit(f"{args.out} already exists. Labels point at it, so it is not overwritten.")
    paths = args.reports or [Path("runs") / f"{stem}.report.json" for stem in DEFAULT_RUNS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        sys.exit(f"missing run report(s): {', '.join(missing)}")
    sample = draw_sample(candidates_from(paths), seed=args.seed)
    print_counts(sample)
    if args.dry_run:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(sample.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"saved: {args.out} (seed {sample.seed})")


if __name__ == "__main__":
    main()
