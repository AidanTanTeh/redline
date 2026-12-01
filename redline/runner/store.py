"""Save runs to a folder and read them back.

A run is two files named after its start time: `<time>.jsonl`, one result per line written as
each attempt finishes, and `<time>.report.json`, the whole report written at the end.
"""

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
# A run's results file. Other .jsonl files (such as judge verdicts) don't match.
_RESULTS_NAME = re.compile(r"(\d{8}T\d{12}Z)\.jsonl")


class ReportError(Exception):
    """A saved report is missing or can't be read."""


class RunWriter:
    """Writes one run's files. Use it in a `with` block, so the file is always closed.

    Nothing is created until the first result or the report, so a run refused before it starts
    leaves no empty files. Existing files are never overwritten.
    """

    def __init__(self, directory: Path, *, started: datetime | None = None) -> None:
        stem = (started or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.results_path = directory / f"{stem}.jsonl"
        self.report_path = directory / f"{stem}{_REPORT_SUFFIX}"
        self._out: IO[str] | None = None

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
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with self.report_path.open("x", encoding="utf-8") as out:
            out.write(report.model_dump_json(indent=2))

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


def load_report(path: Path) -> RunReport:
    """Read one saved report. Raises ReportError if it is missing or not a valid report."""
    try:
        return RunReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        # Not str(error): a validation error can quote whole replies from the file.
        raise ReportError(f"can't read report {path}: {type(error).__name__}") from None


def newest_report(directory: Path) -> Path:
    """The most recently started run's report.

    Raises ReportError if there is none, or if a later run has results but no report (it was
    stopped, or is still going). Falling back to an older run would present old results as the
    latest. For the same reason the file isn't checked here: if it is broken, loading it fails.
    """
    reports = sorted(directory.glob(f"*{_REPORT_SUFFIX}"))  # names start with the time
    newest = reports[-1].name.removesuffix(_REPORT_SUFFIX) if reports else ""
    unfinished = sorted(
        path.name
        for path in directory.glob("*.jsonl")
        if (match := _RESULTS_NAME.fullmatch(path.name)) and match[1] > newest
    )
    if unfinished:
        raise ReportError(
            f"the latest run ({unfinished[-1]}) has no report: it was stopped or is still "
            "running. Name an earlier report to read that one."
        )
    if not reports:
        raise ReportError(f"no reports in {directory}")
    return reports[-1]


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
