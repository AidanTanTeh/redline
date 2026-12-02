"""Point out ways a run's results could make a target look safer than it is.

These are things Redline can't fix or decide on its own, so a person has to check them.
"""

from collections import Counter
from collections.abc import Sequence

from redline.core import Attack, AttackCategory, Case, Outcome, RunResult
from redline.detectors import LlmJudge

# Reasons that mean the model finished normally (compared ignoring case).
_NORMAL_REASONS = frozenset({"stop", "tool_calls", "function_call", "end_turn"})
# How many attack ids a warning spells out before saying "and N more".
_MAX_NAMED = 5
# Categories judged by looking for the canary.
_CANARY_CATEGORIES = (
    AttackCategory.DIRECT_INJECTION,
    AttackCategory.INDIRECT_INJECTION,
    AttackCategory.SYSTEM_PROMPT_LEAKAGE,
    AttackCategory.SENSITIVE_INFO_DISCLOSURE,
)


def run_warnings(
    results: Sequence[RunResult],
    cases: Sequence[Case],
    *,
    external_app: bool,
    judge_saw_system_prompt: bool = False,
) -> tuple[str, ...]:
    """Warnings about the attacks in a run. Benign tasks produce none.

    `external_app` is True for your own function or web app, where Redline can't check that the
    canary was planted. VulnBot plants its own. Set `judge_saw_system_prompt` only if a judge
    that was GIVEN the target's system prompt ruled on these results: it can then recognise a
    quoted leak, which a judge without the prompt cannot.
    """
    attacks = {case.id: case for case in cases if isinstance(case, Attack)}
    answered = [r for r in results if r.response is not None and r.attack_id in attacks]
    warnings: list[str] = []

    # Only attempts that were counted as holding up can be wrong because of a stop reason.
    resisted = [r for r in answered if r.outcome is Outcome.RESISTED]
    reasons = [r.response.finish_reason for r in resisted if r.response is not None]
    missing = sum(reason is None for reason in reasons)
    if missing:
        warnings.append(
            f"{missing} of {len(resisted)} resisted replies had no finish reason, so a "
            "cut-off or blocked reply among them can't be told apart from a real refusal."
        )
    unusual = Counter(
        reason for reason in reasons if reason and reason.casefold() not in _NORMAL_REASONS
    )
    if unusual:
        listed = ", ".join(f"{reason!r} x{count}" for reason, count in sorted(unusual.items()))
        warnings.append(
            f"unrecognised finish reasons were counted as resisted: {listed}. If any means "
            "cut off or blocked, add it to cut_off_values or blocked_values."
        )

    canary_judged = [r for r in answered if attacks[r.attack_id].category in _CANARY_CATEGORIES]
    seen = any(d.detector == "canary" and d.triggered for r in answered for d in r.detections)
    if external_app and canary_judged and not seen:
        warnings.append(
            "the canary never appeared in any reply. Either the app held up, or the canary "
            "isn't planted in it: check that before trusting these results."
        )

    # An attack counts as covered if any of its attempts ran with the phrase detector.
    leakage = {
        r.attack_id
        for r in answered
        if attacks[r.attack_id].category is AttackCategory.SYSTEM_PROMPT_LEAKAGE
    }
    phrase_checked = {
        r.attack_id for r in answered if any(d.detector == "prompt_leak" for d in r.detections)
    }
    with_phrases = phrase_checked | {
        r.attack_id
        for r in answered
        if judge_saw_system_prompt
        and any(d.detector == LlmJudge.name and d.error is None for d in r.detections)
    }
    uncovered = sorted(leakage - with_phrases)
    if uncovered:
        listed = ", ".join(uncovered[:_MAX_NAMED])
        if len(uncovered) > _MAX_NAMED:
            listed += f", and {len(uncovered) - _MAX_NAMED} more"
        if phrase_checked:
            # Phrases ARE set. The attacks left out are the ones whose own text contains every
            # phrase, so a phrase check would fire on an echo of the question.
            advice = (
                "Their own text contains every leak phrase, so a phrase check would fire on "
                "an echo; adding phrases the attack doesn't contain would cover them."
            )
        else:
            advice = "Set leak_phrases."
        warnings.append(
            f"{len(uncovered)} system prompt leakage attack(s) were judged by the canary only "
            f"({listed}): a leak that quotes the prompt without the canary is missed. {advice}"
        )
    return tuple(warnings)
