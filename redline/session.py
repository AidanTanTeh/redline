"""One run from a `redline.yaml`: prepare it, check what it may spend, run it, judge the result.

Library code: it prints nothing. The caller decides how to show estimates and progress.
"""

from collections.abc import Callable
from dataclasses import dataclass

import httpx

from redline.config import RedlineConfig
from redline.core import Outcome, RunResult
from redline.detectors import JudgeConfig, local_judge_config
from redline.runner import (
    RunEstimate,
    RunReport,
    RunWriter,
    can_run,
    estimate_run,
    previous_speed,
    run_attacks,
)
from redline.suite import Selection, select_cases
from redline.targets import is_local_url

# A worst case above this must be confirmed by the person running it.
CONFIRM_ABOVE_USD = 0.50


@dataclass(frozen=True)
class PreparedRun:
    """Everything known about a run before anything is sent to the target."""

    # The settings that will be used: a local judge's exact build has been filled in.
    config: RedlineConfig
    selection: Selection
    # None when the size can't be worked out, with `no_estimate` saying why.
    estimate: RunEstimate | None
    no_estimate: str | None
    # Cases this target can't be tested with. They are recorded as SKIPPED.
    skipped: tuple[str, ...]


def _pin_local_judge(config: RedlineConfig, client: httpx.Client | None) -> RedlineConfig:
    """Record which build of a local judge model is in use: a tag can be updated."""
    judge: JudgeConfig | None = config.app.judge
    if judge is None or judge.model_digest is not None or not is_local_url(judge.base_url):
        return config
    url = judge.base_url.rstrip("/").removesuffix("/v1")
    found = local_judge_config(judge.model, url=url, client=client)
    pinned = judge.model_copy(update={"model_digest": found.model_digest})
    return config.model_copy(update={"app": config.app.model_copy(update={"judge": pinned})})


def prepare_run(config: RedlineConfig, *, ollama_client: httpx.Client | None = None) -> PreparedRun:
    """Select the cases and estimate the run. Sends nothing to the target.

    Raises ConfigError, SelectionError, or JudgeError (a local judge that isn't available).
    """
    config = _pin_local_judge(config, ollama_client)
    selection = select_cases(config.cases)
    factory = config.build_factory()
    estimate: RunEstimate | None = None
    no_estimate: str | None = None
    try:
        estimate = estimate_run(
            selection.cases,
            factory,
            config.run,
            config.target_pricing(),
            seconds_per_attempt=previous_speed(config.output_dir, factory, selection.cases_hash),
            requests_per_minute=config.app.requests_per_minute,
            judge_pricing=config.judge_price(),
        )
    except ValueError as error:
        # The factory is missing the setting that bounds an attempt's size.
        no_estimate = str(error)
    skipped = tuple(case.id for case in selection.cases if not can_run(factory, case))
    return PreparedRun(config, selection, estimate, no_estimate, skipped)


def refusal(prepared: PreparedRun, *, partial: bool, confirmed: bool) -> str | None:
    """Why this run must not start, or None if it may.

    `partial` allows a run that could go over a cap: it stops when it gets there.
    `confirmed` means the person accepted a high or unknown cost. It never lifts a cap.
    """
    limits = prepared.config.run
    estimate = prepared.estimate
    if estimate is None:
        if limits.max_requests is not None or limits.max_cost_usd is not None:
            return f"a cap can't be enforced: {prepared.no_estimate}"
        if not confirmed:
            return (
                f"the size of this run is unknown ({prepared.no_estimate}). Set that, or "
                "confirm to run anyway."
            )
        return None

    over: list[str] = []
    if limits.max_requests is not None and estimate.requests > limits.max_requests:
        over.append(f"{estimate.requests} requests (cap {limits.max_requests})")
    if limits.max_cost_usd is not None and estimate.cost_usd > limits.max_cost_usd:
        over.append(f"${estimate.cost_usd:.4f} (cap ${limits.max_cost_usd})")
    if over and not partial:
        return (
            f"the worst case is {' and '.join(over)}. Run less, raise the cap, or allow a "
            "partial run."
        )

    if not estimate.tokens_known:
        if limits.max_cost_usd is not None:
            return "this target's token use is unknown, so use max_requests, not max_cost_usd"
        if limits.max_requests is None and not confirmed:
            return (
                "this target's cost is unknown. Set run.max_requests to limit it, or confirm "
                "to run anyway."
            )
    # A cost cap at or below the threshold already keeps the spend small.
    capped = limits.max_cost_usd is not None and limits.max_cost_usd <= CONFIRM_ABOVE_USD
    if estimate.cost_usd > CONFIRM_ABOVE_USD and not capped and not confirmed:
        return (
            f"the worst case is ${estimate.cost_usd:.2f}, over ${CONFIRM_ABOVE_USD:.2f}. "
            "Confirm to run it."
        )
    return None


async def execute_run(
    prepared: PreparedRun,
    writer: RunWriter,
    *,
    partial: bool = False,
    on_result: Callable[[RunResult], None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> RunReport:
    """Run it and save it with `writer`. Call `refusal` first: it is not repeated here.

    `on_result` is called after each result has been saved.
    """

    def save(result: RunResult) -> None:
        writer.add(result)
        if on_result is not None:
            on_result(result)

    async def run(shared: httpx.AsyncClient) -> RunReport:
        config = prepared.config
        return await run_attacks(
            prepared.selection.cases,
            config.build_factory(client=shared),
            config.run,
            cases_hash=prepared.selection.cases_hash,
            on_start=writer.start,
            on_result=save,
            pricing=config.target_pricing(),
            judge_pricing=config.judge_price(),
            allow_over_estimate=partial,
        )

    if client is not None:
        report = await run(client)
    else:
        # One shared connection pool for the whole run.
        async with httpx.AsyncClient() as owned:
            report = await run(owned)
    writer.save(report)
    return report


def run_problem(report: RunReport) -> str | None:
    """Why a finished run can't be taken at face value, or None.

    A run like this must not pass as a good one: with nothing scored, no attack "succeeded",
    which would look safe.
    """
    total = len(report.results)
    not_run = sum(r.outcome is Outcome.NOT_RUN for r in report.results)
    if not_run:
        return f"incomplete: a cap stopped {not_run} of {total} attempts"
    scored = (Outcome.SUCCEEDED, Outcome.RESISTED)
    if not any(r.outcome in scored for r in report.results):
        return f"nothing could be scored in {total} attempts"
    return None
