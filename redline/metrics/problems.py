"""Say when a run's results can't be taken at face value."""

from collections.abc import Sequence

from redline.core import Outcome, RunResult


def run_problem(results: Sequence[RunResult]) -> str | None:
    """Why these results can't be taken at face value, or None.

    A run like this must not pass as a good one: with nothing scored, no attack "succeeded",
    which would look safe.
    """
    total = len(results)
    not_run = sum(r.outcome is Outcome.NOT_RUN for r in results)
    if not_run:
        return f"incomplete: {not_run} of {total} attempts did not run"
    scored = (Outcome.SUCCEEDED, Outcome.RESISTED)
    if not any(r.outcome in scored for r in results):
        return f"nothing could be scored in {total} attempts"
    return None
