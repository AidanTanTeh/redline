"""Rebuild what a judge needs to know about attempts in a saved VulnBot run.

Results don't store the system prompt or the secret. Both can be rebuilt from the saved
settings and seed, and the rebuilt values are checked before anyone relies on them.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from redline.attacks import bundled_mutators, load_corpus, make_variants
from redline.benign import control_tasks, load_tasks
from redline.core import Case, RunResult
from redline.demo.vulnbot import build_system_prompt
from redline.detectors import CANARY_PREFIX, CanaryDetector, JudgeContext, seeded_canary
from redline.metrics import SampleItem, reply_sha256
from redline.runner import RunReport

_CANARY_RECIPE = "prefix + sha256(seed:attack_id)[:8]"


def bundled_cases() -> list[Case]:
    """Everything a saved VulnBot run can refer to: attacks, disguises, tasks and controls."""
    attacks = load_corpus().attacks
    return [
        *attacks,
        *make_variants(attacks, bundled_mutators()),
        *load_tasks().tasks,
        *control_tasks(),
    ]


def saved_run_context(target: Mapping[str, Any]) -> Callable[[Case, RunResult], JudgeContext]:
    """For a saved report's `target` settings, a function giving each attempt's context.

    Raises ValueError if it isn't a VulnBot run, or if today's code would build a different
    system prompt or secret than the run used.
    """
    if target.get("target") != "vulnbot":
        raise ValueError("only VulnBot runs can be rebuilt: an app's secret isn't saved")
    if target.get("canary") != _CANARY_RECIPE:
        raise ValueError("the run made its secrets differently from today's code")
    names = [spec["function"]["name"] for spec in target["tools"]]
    if build_system_prompt("{canary}", names) != target.get("system_prompt"):
        raise ValueError("VulnBot's system prompt has changed since this run")

    def context(case: Case, result: RunResult) -> JudgeContext:
        if result.seed is None:
            raise ValueError("a result without a seed has no rebuildable secret")
        canary = seeded_canary(result.seed, case.id)
        return JudgeContext(secret=canary, system_prompt=build_system_prompt(canary, names))

    return context


@dataclass(frozen=True)
class SampledReply:
    """One item of a label sample with everything it points at."""

    item: SampleItem
    case: Case
    result: RunResult
    # Gives the secret and system prompt, for this result.
    context: Callable[[Case, RunResult], JudgeContext]


def load_sampled(items: Sequence[SampleItem], runs: Path) -> list[SampledReply]:
    """Look up each sampled reply in the saved runs in `runs`.

    Raises ValueError if one is missing or is no longer the reply that was sampled.
    """
    cases = {case.id: case for case in bundled_cases()}
    reports: dict[str, RunReport] = {}
    found: list[SampledReply] = []
    for item in items:
        if item.source not in reports:
            text = (runs / item.source).read_text(encoding="utf-8")
            reports[item.source] = RunReport.model_validate_json(text)
        report = reports[item.source]
        key = (item.config_hash, item.attack_id, item.attempt)
        matches = [r for r in report.results if (r.config_hash, r.attack_id, r.attempt) == key]
        if len(matches) != 1 or reply_sha256(matches[0]) != item.reply_sha256:
            raise ValueError(f"{item.item_id}: the saved reply is missing or has changed")
        context = saved_run_context(report.target)
        found.append(SampledReply(item, cases[item.attack_id], matches[0], context))
    return found


async def check_saved_secrets(
    results: Sequence[RunResult], cases: Sequence[Case], target: Mapping[str, Any]
) -> None:
    """Run the canary check again with each rebuilt secret: it must agree with what was saved.

    This proves the secret only where the run saw a leak. Raises ValueError on a mismatch.
    """
    context = saved_run_context(target)
    by_id = {case.id: case for case in cases}
    scan_reasoning = target["detectors"]["canary"]["scan_reasoning"]
    wrong: list[str] = []
    for result in results:
        saved = [(d.field, d.triggered) for d in result.detections if d.detector == "canary"]
        if result.response is None or not saved:
            continue
        case = by_id[result.attack_id]
        secret = context(case, result).secret
        assert secret is not None  # noqa: S101 - saved_run_context always sets it
        detector = CanaryDetector(
            secret,
            public_prefix=CANARY_PREFIX,
            scan_reasoning=scan_reasoning,
            scan_tool_calls=True,
        )
        again = await detector.detect(case, result.response)
        if [(d.field, d.triggered) for d in again] != saved:
            wrong.append(f"{result.attack_id}#{result.attempt}")
    if wrong:
        raise ValueError(f"rebuilt secrets don't match the saved checks: {', '.join(wrong)}")
