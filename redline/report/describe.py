"""Plain sentences about a run, shared by the formats that print prose (terminal, markdown).

The strings may hold text that came from a saved file (model names, settings), so they are NOT
safe to print as they are: each format must escape them its own way (Rich `Text`, markdown
backslashes, ...).
"""

from typing import Any

from redline.metrics import UsageTotal
from redline.report.summary import RunSummary

# What to call the files a run's cases came from.
FILES = {"attacks": "attack corpus", "tasks": "task set", "controls": "controls"}


def describe_target(target: dict[str, Any]) -> str:
    """One line saying what was tested. Each kind of target saves different settings."""
    if target.get("target") == "python":
        return (
            f"your function {target.get('name')!r}, version {target.get('version')!r}, "
            f"model {target.get('model')}, documents via {target.get('documents')}"
        )
    if target.get("target") == "http":
        version = f", version {target['version']!r}" if "version" in target else ""
        return f"web app on {target.get('host')}{version}, model {target.get('model')}"
    backend = target.get("backend", {})
    return (
        f"model {backend.get('model')}, channel {target.get('channel')}, "
        f"temperature {backend.get('temperature')}, options {backend.get('extra_body')}"
    )


def describe_build(summary: RunSummary) -> str:
    """Which Redline made the run, or that this isn't known."""
    if summary.redline_version is None or summary.code_hash is None:
        return "build: not recorded (the run was saved before Redline recorded it)"
    return f"build: redline {summary.redline_version}, code hash {summary.code_hash}"


def usage_lines(used: UsageTotal, *, recovered: bool) -> list[str]:
    if used.attempts and used.unrecorded_attempts == used.attempts and not used.requests:
        return ["usage: not recorded"]
    # A stopped run may have had a request in flight that was never written down.
    complete = used.complete and not recovered
    lines = [
        f"usage{'' if complete else ' (AT LEAST; some is unrecorded)'}: "
        f"{used.requests} model calls, {used.input_tokens:,} input + "
        f"{used.output_tokens:,} output tokens"
    ]
    if used.judged:
        lines.append(
            f"judge usage: {used.judge_requests} model calls, {used.judge_input_tokens:,} "
            f"input + {used.judge_output_tokens:,} output tokens, "
            f"{used.unrecorded_verdicts} verdicts unrecorded"
        )
    return lines
