"""Redline reports: summaries of saved runs."""

from redline.report.files import GENERATOR, OutputError, write_output
from redline.report.json_report import SummaryJson, render_json, summary_to_json
from redline.report.junit import JunitError, render_junit
from redline.report.summary import (
    AttackView,
    ControlRow,
    Disagreement,
    Judged,
    Judging,
    Kind,
    RunSummary,
    SummaryError,
    build_summary,
)
from redline.report.text import render_text

__all__ = [
    "GENERATOR",
    "AttackView",
    "ControlRow",
    "Disagreement",
    "Judged",
    "Judging",
    "JunitError",
    "Kind",
    "OutputError",
    "RunSummary",
    "SummaryError",
    "SummaryJson",
    "build_summary",
    "render_json",
    "render_junit",
    "render_text",
    "summary_to_json",
    "write_output",
]
