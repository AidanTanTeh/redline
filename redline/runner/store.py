"""Save runs to a folder and read them back.

A run's files are named after its start time:
- `<time>.plan.json`: the settings and every planned attempt, written before anything is sent
- `<time>.jsonl`: one result per line, written as each attempt finishes
- `<time>.report.json`: the whole report, written at the end (the plan is then removed)

A stopped run has no report, but one can be recovered from the other two files.
"""

import contextlib
import re
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Self

from redline.core import RunResult
from redline.runner.cost import measured_seconds_per_attempt
from redline.runner.report import RunReport
from redline.runner.trial import TrialFactory

_REPORT_SUFFIX = ".report.json"
_PLAN_SUFFIX = ".plan.json"
_RESULTS_SUFFIX = ".jsonl"
# The three files of a run. Other files (such as judge verdicts) don't match.
_RUN_FILE = re.compile(r"(\d{8}T\d{12}Z)(\.report\.json|\.plan\.json|\.jsonl)")


class ReportError(Exception):
    """A saved report is missing or can't be read."""


class RunWriter:
    """Writes one run's files. Use it in a `with` block, so the file is always closed.

    Nothing is created until something is saved, so a run refused before it starts leaves no
    empty files. Existing files are never overwritten.
    """

    def __init__(self, directory: Path, *, started: datetime | None = None) -> None:
        stem = (started or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.plan_path = directory / f"{stem}{_PLAN_SUFFIX}"
        self.results_path = directory / f"{stem}{_RESULTS_SUFFIX}"
        self.report_path = directory / f"{stem}{_REPORT_SUFFIX}"
        self._out: IO[str] | None = None
        self._wrote_plan = False

    def start(self, plan: RunReport) -> None:
        """Save the plan. Pass this as `run_attacks`'s `on_start`."""
        _write_new(self.plan_path, plan)
        self._wrote_plan = True

    def add(self, result: RunResult) -> None:
        """Append one result and push it to disk straight away."""
        if self._out is None:
            self.results_path.parent.mkdir(parents=True, exist_ok=True)
            # "x" creates the file and fails if it already exists.
            self._out = self.results_path.open("x", encoding="utf-8")
        self._out.write(result.model_dump_json() + "\n")
        self._out.flush()

    def save(self, report: RunReport) -> None:
        """Write the whole report: settings, hashes, times and results."""
        _write_new(self.report_path, report)
        if self._wrote_plan:
            # The report holds everything the plan did. Only a plan this writer made is removed.
            self.plan_path.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Returning None lets any error carry on after the file is closed.
        if self._out is not None:
            self._out.close()


def _write_new(path: Path, report: RunReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(report.model_dump_json(indent=2))


def load_report(path: Path) -> RunReport:
    """Read one saved report. Raises ReportError if it is missing or not a valid report."""
    try:
        return RunReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        # Not str(error): a validation error can quote whole replies from the file.
        raise ReportError(f"can't read report {path}: {type(error).__name__}") from None


def _read_results(path: Path) -> list[RunResult]:
    """The results saved so far. A last line cut off mid-write is dropped."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []  # stopped before the first attempt finished
    except OSError as error:
        raise ReportError(f"can't read {path}: {type(error).__name__}") from None
    # `tail` is what follows the last newline: empty, unless a write was interrupted.
    *lines, tail = data.split(b"\n")
    results: list[RunResult] = []
    for number, line in enumerate(lines, start=1):
        try:
            results.append(RunResult.model_validate_json(line))
        except ValueError:
            # A damaged line that WAS finished is not an interrupted write: don't guess.
            raise ReportError(f"{path}: line {number} is not a valid result") from None
    if tail:
        # Half written means invalid: that attempt then stays "not run".
        with contextlib.suppress(ValueError):
            results.append(RunResult.model_validate_json(tail))
    return results


def recover_report(plan_path: Path) -> RunReport:
    """Rebuild a report for a stopped (or still running) run from its plan and results.

    Attempts with no saved result stay NOT_RUN, so the report shows it is incomplete.
    Raises ReportError if the files are damaged or don't belong together.
    """
    plan = load_report(plan_path)
    stem = plan_path.name.removesuffix(_PLAN_SUFFIX)
    results_path = plan_path.with_name(f"{stem}{_RESULTS_SUFFIX}")
    merged = {(r.attack_id, r.attempt): r for r in plan.results}
    seen: set[tuple[str, int]] = set()
    finished_at = plan.started_at
    for result in _read_results(results_path):
        key = (result.attack_id, result.attempt)
        if key not in merged or key in seen or result.config_hash != plan.config_hash:
            raise ReportError(f"{results_path}: its results don't match the plan")
        seen.add(key)
        merged[key] = result  # replacing a value keeps the plan's order
        finished_at = max(finished_at, result.timestamp)
    return plan.model_copy(update={"results": tuple(merged.values()), "finished_at": finished_at})


def load_run(path: Path) -> RunReport:
    """Read a run from its report, or recover it from its plan file."""
    return recover_report(path) if path.name.endswith(_PLAN_SUFFIX) else load_report(path)


def newest_run(directory: Path) -> Path:
    """The file to `load_run` for the most recently started run.

    That is its report, or its plan if it never finished. Raises ReportError if there are no
    runs, or the latest one left only results. It never falls back to an older run, which
    would present old results as the latest.
    """
    files: dict[str, dict[str, Path]] = {}  # start time -> kind of file -> path
    for path in directory.glob("*"):
        if match := _RUN_FILE.fullmatch(path.name):
            files.setdefault(match[1], {})[match[2]] = path
    if not files:
        raise ReportError(f"no runs in {directory}")
    newest = files[max(files)]  # names start with the time
    found = newest.get(_REPORT_SUFFIX) or newest.get(_PLAN_SUFFIX)
    if found is None:
        raise ReportError(
            f"the latest run ({newest[_RESULTS_SUFFIX].name}) has no report and no plan. "
            "Name an earlier report to read that one."
        )
    return found


def previous_speed(directory: Path, factory: TrialFactory, cases_hash: str) -> float | None:
    """Seconds per attempt from the most useful saved run with exactly these settings.

    Prefers a run of the same case set (tasks answer faster than attacks), then the one with
    the most attempts (a tiny run is mostly model loading), then the newest. None if no saved
    run fits.
    """
    found: list[tuple[bool, int, str, float]] = []
    for path in directory.glob(f"*{_REPORT_SUFFIX}"):
        try:
            report = load_report(path)
        except ReportError:
            continue  # an unreadable report only means one fewer measurement
        seconds = measured_seconds_per_attempt(report, factory)
        if seconds is not None:
            same_set = report.cases_hash == cases_hash
            found.append((same_set, len(report.results), path.name, seconds))
    return max(found)[3] if found else None
