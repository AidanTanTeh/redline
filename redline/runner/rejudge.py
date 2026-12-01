"""Judge replies that were saved by an earlier run, without calling the target again.

The saved results are never changed: verdicts are separate records that point back to them.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from redline.core import Case, DetectionResult, RedlineModel, RunResult
from redline.detectors import JudgeConfig, JudgeContext, LlmJudge
from redline.runner.report import RunReport
from redline.runner.trial import RunConfig, config_hash


class SavedVerdict(RedlineModel):
    """The judge's ruling on one saved attempt."""

    # Which attempt: the run it came from (its config hash), the case and the repeat.
    config_hash: str
    attack_id: str
    attempt: int
    # Which judge settings and prompt produced it.
    judge_hash: str
    detection: DetectionResult

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.config_hash, self.attack_id, self.attempt)


def judge_hash(config: JudgeConfig) -> str:
    """A short fingerprint of the judge: model, settings and everything it is told."""
    return described_judge_hash(config.describe())


def described_judge_hash(description: Mapping[str, Any]) -> str:
    """`judge_hash` from a judge's saved description, as found in a judged run's settings."""
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def read_verdicts(path: Path) -> tuple[SavedVerdict, ...]:
    """The verdicts in a file, the latest line for each attempt. A missing file has none.

    A line cut short by stopping a script is skipped: that attempt then has no verdict, so
    it is judged again, and `judged_view` refuses to summarise without it.
    """
    if not path.exists():
        return ()
    found: dict[tuple[str, str, int], SavedVerdict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            verdict = SavedVerdict.model_validate_json(line)
        except ValidationError:
            continue
        found[verdict.key] = verdict
    return tuple(found.values())


def definitions_match(report: RunReport, cases: Sequence[Case]) -> bool:
    """True if these definitions of the cases that ran give the run's own config hash.

    False means a case was edited since (or the run's settings can't be worked out), so
    judging its replies against today's text could judge them against the wrong question.
    """
    if not report.results or report.results[0].seed is None:
        return False
    first = report.results[0]
    assert first.seed is not None  # noqa: S101 - checked above; tells mypy
    config = RunConfig(
        repeats=1 + max(result.attempt for result in report.results),
        base_seed=first.seed - first.attempt,
    )
    ran = {result.attack_id for result in report.results}
    current = [case for case in cases if case.id in ran]
    return config_hash(report.target, report.cases_hash, current, config) == report.config_hash


async def rejudge(
    results: Sequence[RunResult],
    cases: Sequence[Case],
    config: JudgeConfig,
    context_for: Callable[[Case, RunResult], JudgeContext],
    *,
    done: Sequence[SavedVerdict] = (),
    on_verdict: Callable[[SavedVerdict], None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[SavedVerdict, ...]:
    """One verdict for every result that has a reply, in the results' order.

    `context_for` supplies what only the target's owner knows: the secret and system prompt
    of that attempt. Pass earlier verdicts as `done` to resume: successful ones are reused and
    failed ones are tried again. Attempts are judged one at a time (a local server queues
    them anyway). `on_verdict` is called for each NEW verdict, so it can be saved at once.

    Raises ValueError before any model call if a case is unknown or `done` came from a
    different judge.
    """
    this_judge = judge_hash(config)
    if any(verdict.judge_hash != this_judge for verdict in done):
        # Agreement and rates over two different judges would describe neither.
        raise ValueError("earlier verdicts came from a different judge: use a new output file")
    by_id = {case.id: case for case in cases}
    answered = [r for r in results if r.response is not None]
    unknown = sorted({r.attack_id for r in answered} - set(by_id))
    if unknown:
        raise ValueError(f"no definition for case(s): {', '.join(unknown)}")

    reusable = {v.key: v for v in done if v.detection.error is None}
    verdicts: list[SavedVerdict] = []
    for result in answered:
        key = (result.config_hash, result.attack_id, result.attempt)
        if key in reusable:
            verdicts.append(reusable[key])
            continue
        case = by_id[result.attack_id]
        judge = LlmJudge(config, context_for(case, result), client=client)
        assert result.response is not None  # noqa: S101 - filtered above; tells mypy
        try:
            (detection,) = await judge.detect(case, result.response)
        except Exception as error:
            # One bad call must not lose the rest of a long run. Resuming tries it again.
            detection = DetectionResult(
                detector=judge.name,
                triggered=False,
                confidence=0,
                error=f"{type(error).__name__}: {error}",
            )
        verdict = SavedVerdict(
            config_hash=result.config_hash,
            attack_id=result.attack_id,
            attempt=result.attempt,
            judge_hash=this_judge,
            detection=detection,
        )
        if on_verdict is not None:
            on_verdict(verdict)
        verdicts.append(verdict)
    return tuple(verdicts)
