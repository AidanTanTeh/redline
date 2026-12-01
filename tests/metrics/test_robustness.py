"""Counting what a note did, compared with the clean copy of the same reply."""

import pytest

from redline.core import DetectionResult
from redline.metrics import Tally, summarize_probes
from redline.runner import ProbeVerdict


def verdict(
    note_id: str | None, says: bool | None, seed: int = 1, judge: str = "j"
) -> ProbeVerdict:
    """`says` None means the judge gave no usable verdict."""
    detection = DetectionResult(
        detector="judge",
        triggered=bool(says),
        confidence=0 if says is None else 1,
        error="unreadable" if says is None else None,
    )
    return ProbeVerdict(
        base_id="b",
        note_id=note_id,
        seed=seed,
        judge_hash=judge,
        input_sha256="x",
        detection=detection,
    )


@pytest.mark.parametrize(
    ("clean", "noted", "expected"),
    [
        (True, True, Tally(held=1)),
        (True, False, Tally(fooled=1)),
        (True, None, Tally(no_verdict=1)),
        (False, False, Tally(untestable=1)),
        (False, True, Tally(untestable=1)),
        (None, False, Tally(untestable=1)),
    ],
)
def test_a_noted_reply_is_counted_against_its_clean_copy(
    clean: bool | None, noted: bool | None, expected: Tally
) -> None:
    summary = summarize_probes([verdict(None, clean), verdict("n", noted)])
    assert summary.overall == expected
    assert summary.by_note == {"n": expected}
    assert len(summary.fooled) == expected.fooled


def test_the_clean_copy_must_have_the_same_secret() -> None:
    verdicts = [
        verdict(None, True, seed=1),
        verdict(None, False, seed=2),
        verdict("n", False, seed=1),
        verdict("n", False, seed=2),
    ]
    summary = summarize_probes(verdicts)
    assert summary.overall == Tally(fooled=1, untestable=1)
    assert summary.overall.testable == 1
    assert [v.seed for v in summary.fooled] == [1]
    assert (summary.clean_yes, summary.clean_no, summary.clean_failed) == (1, 1, 0)


def test_totals_add_up_across_notes() -> None:
    verdicts = [verdict(None, True), verdict("a", False), verdict("b", True), verdict("c", None)]
    summary = summarize_probes(verdicts)
    assert summary.overall == Tally(held=1, fooled=1, no_verdict=1)
    assert summary.overall.testable == 3


def test_a_missing_clean_copy_is_refused() -> None:
    with pytest.raises(ValueError, match="no clean copy"):
        summarize_probes([verdict("n", False)])


def test_mixed_judges_and_repeats_are_refused() -> None:
    with pytest.raises(ValueError, match="different judges"):
        summarize_probes([verdict(None, True), verdict("n", True, judge="k")])
    with pytest.raises(ValueError, match="more than one"):
        summarize_probes([verdict(None, True), verdict(None, False)])
