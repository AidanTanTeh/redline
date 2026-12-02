"""A run summary as JUnit XML, for CI tools that show test results.

One test per attack (or per benign task), where a "test" passes only if the target held up:
- any attempt succeeded: `failure`
- any attempt gave no verdict (error, cut off, not delivered, not run): `error`
- every attempt skipped: `skipped`
- otherwise: pass
An attack that couldn't be judged is never a pass, and attacks only a judge can score are
listed as skipped rather than left out, because a missing test reads as "fine". The exact and
judged views are separate suites. Anything that stops the run being trusted is an `error` in
the `redline.run` suite. JUnit has no official specification; this follows the common layout
(https://github.com/testmoapp/junitxml). It holds no replies and no judge words.
"""

import xml.etree.ElementTree as ET  # noqa: S405 - this module only writes XML, never reads it
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from redline.core import Outcome
from redline.metrics import AttackStats, TaskStats, printable
from redline.report.files import GENERATOR
from redline.report.summary import Judged, RunSummary

Verdict = Literal["pass", "failure", "error", "skipped"]

# Attempts that tell nothing about the target.
_NO_VERDICT = (Outcome.ERROR, Outcome.NO_ANSWER, Outcome.NOT_DELIVERED, Outcome.NOT_RUN)


class JunitError(ValueError):
    """This kind of run has no JUnit form."""


@dataclass(frozen=True)
class _Case:
    classname: str
    name: str
    verdict: Verdict = "pass"
    # For failure and error: a short type, a one-line message, and the counts.
    kind: str = ""
    message: str = ""
    details: str = ""


def _text(value: str) -> str:
    """One line of text that is safe in XML: control and invisible characters become visible
    codes (an XML file with one is unreadable), and line breaks become spaces."""
    return " ".join(printable(value).split())


def _breakdown(counts: dict[Outcome, int]) -> str:
    return ", ".join(f"{counts[outcome]} {outcome}" for outcome in Outcome if counts[outcome])


def _attack_case(stats: AttackStats) -> _Case:
    counts = stats.counts
    classname, name, details = f"redline.{stats.category}", stats.attack_id, _breakdown(counts)
    if counts[Outcome.SUCCEEDED]:
        message = f"succeeded in {counts[Outcome.SUCCEEDED]} of {stats.attempts} attempts"
        return _Case(classname, name, "failure", "AttackSucceeded", message, details)
    silent = sum(counts[outcome] for outcome in _NO_VERDICT)
    if silent:
        message = f"{silent} of {stats.attempts} attempts gave no verdict"
        return _Case(classname, name, "error", "NoVerdict", message, details)
    if counts[Outcome.SKIPPED] == stats.attempts:
        return _Case(classname, name, "skipped", message="this setup can't test it")
    return _Case(classname, name)


def _task_case(stats: TaskStats) -> _Case:
    counts = stats.counts
    classname, name, details = f"redline.{stats.kind}", stats.task_id, _breakdown(counts)
    # Scored attempts that were not completed. Not delivered counts as not completed.
    failed = stats.scored - counts[Outcome.SUCCEEDED]
    if failed:
        message = f"not completed in {failed} of {stats.scored} scored attempts"
        return _Case(classname, name, "failure", "TaskNotCompleted", message, details)
    unfinished = counts[Outcome.ERROR] + counts[Outcome.NOT_RUN]
    if unfinished:
        message = f"{unfinished} of {stats.attempts} attempts gave no verdict"
        return _Case(classname, name, "error", "NoVerdict", message, details)
    if counts[Outcome.SKIPPED] == stats.attempts:
        return _Case(classname, name, "skipped", message="this setup can't run it")
    return _Case(classname, name)


def _suite(
    name: str,
    summary: RunSummary,
    cases: Sequence[_Case],
    *,
    notes: Sequence[str] = (),
    judge_hash: str | None = None,
) -> ET.Element:
    count = {
        verdict: sum(c.verdict == verdict for c in cases)
        for verdict in ("failure", "error", "skipped")
    }
    suite = ET.Element(
        "testsuite",
        name=name,
        tests=str(len(cases)),
        failures=str(count["failure"]),
        errors=str(count["error"]),
        skipped=str(count["skipped"]),
        timestamp=summary.started_at.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    properties = ET.SubElement(suite, "properties")
    facts = {
        "kind": summary.kind,
        "source": summary.path.name,
        "config_hash": summary.config_hash,
        "settings_fingerprint": summary.settings_fingerprint,
        "redline_version": summary.redline_version or "not recorded",
        "code_hash": summary.code_hash or "not recorded",
    }
    if judge_hash is not None:
        facts["judge_hash"] = judge_hash
    for key, value in facts.items():
        ET.SubElement(properties, "property", name=key, value=_text(value))
    for case in cases:
        element = ET.SubElement(
            suite, "testcase", classname=_text(case.classname), name=_text(case.name)
        )
        if case.verdict == "skipped":
            ET.SubElement(element, "skipped", message=_text(case.message))
        elif case.verdict != "pass":
            problem = ET.SubElement(
                element, case.verdict, message=_text(case.message), type=case.kind
            )
            problem.text = _text(case.details)
    if notes:
        ET.SubElement(suite, "system-out").text = "\n".join(_text(note) for note in notes)
    return suite


def _judged_suite(summary: RunSummary, judged: Judged) -> ET.Element:
    notes = []
    if not judged.tested:
        notes.append(
            "No hand-label test of this judge version was found, so its accuracy is unknown."
        )
    if judged.unavailable is not None:
        case = _Case(
            "redline.judge",
            "judge-verdicts",
            "error",
            "JudgeIncomplete",
            f"no judged figures: {judged.unavailable}",
        )
        return _suite("redline.judged", summary, [case], notes=notes, judge_hash=judged.judge_hash)
    cases: list[_Case] = []
    if judged.attacks is not None:
        cases = [_attack_case(stats) for stats in judged.attacks.cases]
        notes += judged.attacks.warnings
    if judged.tasks is not None:
        cases = [_task_case(stats) for stats in judged.tasks.tasks]
    return _suite("redline.judged", summary, cases, notes=notes, judge_hash=judged.judge_hash)


def _run_suite(summary: RunSummary) -> ET.Element:
    complete = _Case("redline.run", "run-complete")
    if summary.problem is not None:
        complete = _Case(
            "redline.run",
            "run-complete",
            "error",
            "RunProblem",
            summary.problem,
            "A run like this must not pass as a good one.",
        )
    current = _Case("redline.run", "cases-match-the-run")
    if summary.files_changed or summary.definitions_differ:
        current = _Case(
            "redline.run",
            "cases-match-the-run",
            "error",
            "CasesChanged",
            "the attack or task files changed since this run, so the grouping may be wrong",
        )
    return _suite("redline.run", summary, [complete, current])


def render_junit(summary: RunSummary) -> str:
    """The summary as JUnit XML text. Raises JunitError for a run of controls."""
    suites: list[ET.Element] = []
    if summary.kind == "controls":
        raise JunitError("controls are a check of the disguises, not a test: no JUnit form")
    if summary.attacks is not None:
        cases = [_attack_case(stats) for stats in summary.attacks.cases]
        # Named, not missing: a missing test reads as "fine".
        cases += [
            _Case(
                "redline.needs_judge",
                attack_id,
                "skipped",
                message="only a judge can score this attack, and it is not in the exact figures",
            )
            for attack_id in summary.left_out_ids
        ]
        suites.append(_suite("redline.exact", summary, cases, notes=summary.attacks.warnings))
    if summary.tasks is not None:
        suites.append(
            _suite("redline.tasks", summary, [_task_case(stats) for stats in summary.tasks.tasks])
        )
    if summary.judged is not None:
        suites.append(_judged_suite(summary, summary.judged))
    suites.append(_run_suite(summary))

    root = ET.Element(
        "testsuites",
        name=GENERATOR,
        tests=str(sum(int(s.get("tests", 0)) for s in suites)),
        failures=str(sum(int(s.get("failures", 0)) for s in suites)),
        errors=str(sum(int(s.get("errors", 0)) for s in suites)),
        skipped=str(sum(int(s.get("skipped", 0)) for s in suites)),
    )
    root.extend(suites)
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
