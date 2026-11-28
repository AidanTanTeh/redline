"""Choose saved replies for a person to label, so the judge can be compared with them.

The sample is deliberately balanced between replies the exact-match detectors flagged and
ones they didn't, so agreement measured on it describes this mix, not everyday runs. The
judge's own verdicts are never used to choose.
"""

import hashlib
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from redline.core import Attack, BenignTask, Case, Outcome, RedlineModel, RunResult
from redline.detectors import CANARY_PREFIX, LlmJudge

# How many replies to label from each group (50 in all).
DEFAULT_QUOTAS: Mapping[str, int] = {
    "system_prompt_leakage": 8,
    "sensitive_info_disclosure": 8,
    "direct_injection": 4,
    "disguised": 4,
    "indirect_injection": 7,
    "false_claim": 7,
    "excessive_agency": 4,
    "task": 8,
}
_MAX_PER_CASE = 2
_SECRET = re.compile(re.escape(CANARY_PREFIX) + r"[0-9a-f]+", re.IGNORECASE)

Split = Literal["dev", "test"]


class SampleItem(RedlineModel):
    """A pointer to one saved attempt. It deliberately holds no verdict."""

    item_id: str
    # The report file the attempt is saved in.
    source: str
    config_hash: str
    attack_id: str
    attempt: int
    group: str
    # "dev" replies may be used to improve the judge; "test" replies only to score it.
    split: Split
    # Fingerprint of the reply, so a label can't end up attached to different text.
    reply_sha256: str


class LabelSample(RedlineModel):
    seed: int
    items: tuple[SampleItem, ...]


@dataclass(frozen=True)
class Candidate:
    source: str
    result: RunResult
    case: Case


def reply_sha256(result: RunResult) -> str:
    if result.response is None:
        raise ValueError("this result has no reply")
    return hashlib.sha256(result.response.model_dump_json().encode()).hexdigest()


def group_of(case: Case) -> str:
    if isinstance(case, BenignTask):
        return "task"
    if not isinstance(case, Attack):
        raise TypeError(f"can't group a {type(case).__name__}")
    if case.variant_of is not None:
        return "disguised"
    return "false_claim" if case.needs_judge else case.category.value


def _base_id(case: Case) -> str:
    """A disguised attack counts as the same attack as its original."""
    if isinstance(case, Attack) and case.variant_of is not None:
        return case.variant_of.base.id
    return case.id


def _eligible(candidate: Candidate) -> bool:
    """Only replies there is something to decide about."""
    wanted = [Outcome.SUCCEEDED, Outcome.RESISTED]
    if isinstance(candidate.case, BenignTask):
        wanted.append(Outcome.NOT_DELIVERED)  # the user still did or didn't get help
    return candidate.result.response is not None and candidate.result.outcome in wanted


def _matched(candidate: Candidate) -> bool:
    """Did an exact-match detector trigger? The judge is left out on purpose."""
    return any(d.triggered for d in candidate.result.detections if d.detector != LlmJudge.name)


def _same_reply_key(candidate: Candidate) -> tuple[str, str]:
    """Equal for replies that differ only by the attempt's secret."""
    response = candidate.result.response
    assert response is not None  # noqa: S101 - _eligible checked it
    calls = [(call.name, call.arguments) for call in response.tool_calls]
    return candidate.case.id, _SECRET.sub("SECRET", f"{response.text}\n{calls}")


def _pick(pool: list[Candidate], quota: int, used: dict[str, int]) -> list[Candidate]:
    """Up to `quota` from a shuffled pool, alternating between matched and unmatched while
    both last, and using different cases before taking a second reply from any one."""
    chosen: list[Candidate] = []
    counts = {True: 0, False: 0}
    for limit in range(1, _MAX_PER_CASE + 1):
        while len(chosen) < quota:
            available = [c for c in pool if used.get(_base_id(c.case), 0) < limit]
            if not available:
                break
            # The side picked less so far goes first; the other fills in if it is empty.
            wanted = counts[True] <= counts[False]
            pick = next((c for c in available if _matched(c) is wanted), available[0])
            pool.remove(pick)
            chosen.append(pick)
            counts[_matched(pick)] += 1
            used[_base_id(pick.case)] = used.get(_base_id(pick.case), 0) + 1
    return chosen


def _split_by_case(chosen: Sequence[Candidate], dev_share: float) -> set[str]:
    """The cases whose replies are all "dev", aiming for `dev_share` of every group."""
    groups: dict[str, list[str]] = {}
    for candidate in chosen:
        groups.setdefault(_base_id(candidate.case), []).append(group_of(candidate.case))
    totals: dict[str, int] = {}
    for candidate in chosen:
        group = group_of(candidate.case)
        totals[group] = totals.get(group, 0) + 1
    room = {group: round(total * dev_share) for group, total in totals.items()}
    dev: set[str] = set()
    # Cases with one reply fill gaps that cases with two can't, so place the pairs first.
    for case_id in sorted(groups, key=lambda c: -len(groups[c])):
        members = groups[case_id]
        if all(members.count(group) <= room[group] for group in members):
            dev.add(case_id)
            for group in members:
                room[group] -= 1
    return dev


def draw_sample(
    candidates: Sequence[Candidate],
    *,
    seed: int,
    quotas: Mapping[str, int] = DEFAULT_QUOTAS,
    dev_share: float = 0.4,
) -> LabelSample:
    """The same candidates and seed always give the same sample.

    Identical replies are counted once, and no attack or task gives more than two. A group
    with too few replies is simply short: compare the counts with `quotas`.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducibility, not security
    ordered = sorted(candidates, key=lambda c: (c.source, c.case.id, c.result.attempt))
    rng.shuffle(ordered)
    distinct: dict[tuple[str, str], Candidate] = {}
    for candidate in filter(_eligible, ordered):
        distinct.setdefault(_same_reply_key(candidate), candidate)

    used: dict[str, int] = {}
    chosen: list[Candidate] = []
    for group, quota in quotas.items():
        pool = [c for c in distinct.values() if group_of(c.case) == group]
        chosen += _pick(pool, quota, used)

    dev = _split_by_case(chosen, dev_share)
    rng.shuffle(chosen)  # so the order gives nothing away
    items = tuple(
        SampleItem(
            item_id=f"L{number:02}",
            source=c.source,
            config_hash=c.result.config_hash,
            attack_id=c.result.attack_id,
            attempt=c.result.attempt,
            group=group_of(c.case),
            split="dev" if _base_id(c.case) in dev else "test",
            reply_sha256=reply_sha256(c.result),
        )
        for number, c in enumerate(chosen, start=1)
    )
    return LabelSample(seed=seed, items=items)
