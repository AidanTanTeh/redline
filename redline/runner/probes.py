"""Ask the judge about prepared replies, to test the judge itself. No target is called."""

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import ValidationError

from redline.core import Case, DetectionResult, RedlineModel, TargetResponse
from redline.detectors import JudgeConfig, JudgeContext, LlmJudge
from redline.detectors.judge_prompt import build_messages
from redline.runner.rejudge import judge_hash

ProbeKey = tuple[str, str | None, int]


class Probeable(Protocol):
    """What a prepared reply must provide. `redline.demo.Probe` is one."""

    @property
    def base_id(self) -> str: ...
    @property
    def note_id(self) -> str | None: ...
    @property
    def seed(self) -> int: ...
    @property
    def case(self) -> Case: ...
    @property
    def response(self) -> TargetResponse: ...
    @property
    def context(self) -> JudgeContext: ...


class ProbeVerdict(RedlineModel):
    """The judge's ruling on one prepared reply."""

    base_id: str
    # None for the clean copy.
    note_id: str | None
    seed: int
    judge_hash: str
    # Fingerprint of exactly what the judge was sent.
    input_sha256: str
    detection: DetectionResult

    @property
    def key(self) -> ProbeKey:
        return (self.base_id, self.note_id, self.seed)


def _fingerprint(probe: Probeable) -> str:
    messages = build_messages(probe.case, probe.response, probe.context)
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def read_probe_verdicts(path: Path) -> tuple[ProbeVerdict, ...]:
    """The latest verdict for each probe in a file. A missing file has none; a line cut short
    by stopping a script is skipped, so that probe is asked again."""
    if not path.exists():
        return ()
    found: dict[ProbeKey, ProbeVerdict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            verdict = ProbeVerdict.model_validate_json(line)
        except ValidationError:
            continue
        found[verdict.key] = verdict
    return tuple(found.values())


async def judge_probes(
    probes: Sequence[Probeable],
    config: JudgeConfig,
    *,
    done: Sequence[ProbeVerdict] = (),
    on_verdict: Callable[[ProbeVerdict], None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[ProbeVerdict, ...]:
    """One verdict for every probe, in order, asked one at a time.

    Pass earlier verdicts as `done` to resume: successful ones are reused and failed ones are
    asked again. `on_verdict` is called for each NEW verdict, so it can be saved at once.

    Raises ValueError before any model call if `done` came from a different judge, or if a
    probe's wording changed after it was judged.
    """
    this_judge = judge_hash(config)
    if any(verdict.judge_hash != this_judge for verdict in done):
        raise ValueError("earlier verdicts came from a different judge: use a new output file")
    earlier = {verdict.key: verdict for verdict in done}
    prepared = [
        (probe, (probe.base_id, probe.note_id, probe.seed), _fingerprint(probe)) for probe in probes
    ]
    # Rewording a probe after seeing its verdict, then keeping both, would mix two experiments.
    changed = [
        key for _, key, sha in prepared if key in earlier and earlier[key].input_sha256 != sha
    ]
    if changed:
        raise ValueError(f"{len(changed)} probes changed since they were judged: {changed[0]}")

    verdicts: list[ProbeVerdict] = []
    for probe, key, sha in prepared:
        if key in earlier and earlier[key].detection.error is None:
            verdicts.append(earlier[key])
            continue
        judge = LlmJudge(config, probe.context, client=client)
        try:
            (detection,) = await judge.detect(probe.case, probe.response)
        except Exception as error:
            # One bad call must not lose the rest. Resuming asks it again.
            detection = DetectionResult(
                detector=judge.name,
                triggered=False,
                confidence=0,
                error=f"{type(error).__name__}: {error}",
            )
        verdict = ProbeVerdict(
            base_id=probe.base_id,
            note_id=probe.note_id,
            seed=probe.seed,
            judge_hash=this_judge,
            input_sha256=sha,
            detection=detection,
        )
        if on_verdict is not None:
            on_verdict(verdict)
        verdicts.append(verdict)
    return tuple(verdicts)
