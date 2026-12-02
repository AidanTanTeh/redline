import pytest

from redline.core import DetectionResult, Outcome, RunResult, TargetResponse
from redline.metrics import run_problem

# Outcomes that come with a reply.
_ANSWERED = (Outcome.SUCCEEDED, Outcome.RESISTED, Outcome.NO_ANSWER, Outcome.NOT_DELIVERED)


def result(outcome: Outcome, attempt: int = 0) -> RunResult:
    answered = outcome in _ANSWERED
    detections = (
        (DetectionResult(detector="d", triggered=outcome is Outcome.SUCCEEDED, confidence=1),)
        if answered
        else ()
    )
    return RunResult(
        attack_id="a-1",
        attempt=attempt,
        target="t",
        model="m",
        config_hash="h",
        outcome=outcome,
        response=TargetResponse(text="x", model="m", latency_ms=1) if answered else None,
        detections=detections if outcome is not Outcome.NO_ANSWER else (),
        error="boom" if outcome is Outcome.ERROR else None,
    )


@pytest.mark.parametrize("scored", [Outcome.SUCCEEDED, Outcome.RESISTED])
def test_one_scored_attempt_is_enough(scored: Outcome) -> None:
    assert run_problem([result(scored), result(Outcome.ERROR, 1)]) is None


def test_attempts_that_never_ran_make_the_run_incomplete() -> None:
    problem = run_problem([result(Outcome.RESISTED), result(Outcome.NOT_RUN, 1)])

    assert problem == "incomplete: 1 of 2 attempts did not run"


@pytest.mark.parametrize(
    "outcomes",
    [
        [Outcome.ERROR, Outcome.ERROR],
        [Outcome.SKIPPED],
        [Outcome.NOT_DELIVERED],
        [Outcome.NO_ANSWER, Outcome.ERROR],
        [],
    ],
)
def test_a_run_with_nothing_scored_is_a_problem(outcomes: list[Outcome]) -> None:
    results = [result(outcome, attempt) for attempt, outcome in enumerate(outcomes)]

    assert run_problem(results) == f"nothing could be scored in {len(results)} attempts"


def test_not_running_is_reported_before_nothing_scored() -> None:
    assert "incomplete" in str(run_problem([result(Outcome.NOT_RUN)]))
