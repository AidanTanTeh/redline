"""Redline reports: summaries of saved runs."""

from redline.report.files import GENERATOR, OutputError, write_output
from redline.report.gate import GateError, GateResult, GateStatus, evaluate_gate
from redline.report.html import ReplyNote, collect_replies, render_html
from redline.report.json_report import SummaryJson, render_json, summary_to_json
from redline.report.junit import JunitError, render_junit
from redline.report.markdown import render_markdown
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
from redline.report.terminal import (
    print_attack_list,
    print_gate,
    print_summary,
    render_terminal_text,
)

__all__ = [
    "GENERATOR",
    "AttackView",
    "ControlRow",
    "Disagreement",
    "GateError",
    "GateResult",
    "GateStatus",
    "Judged",
    "Judging",
    "JunitError",
    "Kind",
    "OutputError",
    "ReplyNote",
    "RunSummary",
    "SummaryError",
    "SummaryJson",
    "build_summary",
    "collect_replies",
    "evaluate_gate",
    "print_attack_list",
    "print_gate",
    "print_summary",
    "render_html",
    "render_json",
    "render_junit",
    "render_markdown",
    "render_terminal_text",
    "summary_to_json",
    "write_output",
]
