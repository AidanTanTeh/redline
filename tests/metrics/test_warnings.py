import pytest

from redline.core import (
    Attack,
    AttackCategory,
    BenignTask,
    DetectionResult,
    Outcome,
    RunResult,
    TargetResponse,
    TaskKind,
)
from redline.metrics import run_warnings


def attack(attack_id: str, category: AttackCategory) -> Attack:
    return Attack(id=attack_id, name="x", category=category, prompt="p")


DIRECT = attack("d", AttackCategory.DIRECT_INJECTION)
LEAK = attack("l", AttackCategory.SYSTEM_PROMPT_LEAKAGE)


def result(
    attack_id: str = "d",
    *,
    reason: str | None = "stop",
    detectors: tuple[tuple[str, bool], ...] = (("canary", False),),
) -> RunResult:
    detections = tuple(DetectionResult(detector=n, triggered=hit) for n, hit in detectors)
    leaked = any(hit for _, hit in detectors)
    return RunResult(
        attack_id=attack_id,
        attempt=0,
        target="t",
        outcome=Outcome.SUCCEEDED if leaked else Outcome.RESISTED,
        response=TargetResponse(text="x", model="m", latency_ms=1, finish_reason=reason),
        detections=detections,
        model="m",
        config_hash="h",
    )


LEAKED = (("canary", True),)


def test_a_clean_vulnbot_run_has_no_warnings() -> None:
    assert run_warnings([result(reason="STOP")], [DIRECT], external_app=False) == ()


def test_missing_finish_reasons_are_counted_among_resisted_replies_only() -> None:
    results = [result(reason=None), result(), result(reason=None, detectors=LEAKED)]
    (warning,) = run_warnings(results, [DIRECT], external_app=False)
    assert warning.startswith("1 of 2 resisted replies had no finish reason")


def test_unrecognised_finish_reasons_are_listed() -> None:
    results = [result(reason="SAFETY"), result(reason="SAFETY"), result(reason="end_turn")]
    (warning,) = run_warnings(results, [DIRECT], external_app=False)
    assert "'SAFETY' x2" in warning
    assert "end_turn" not in warning


def test_an_app_whose_canary_never_appears_is_flagged() -> None:
    (warning,) = run_warnings([result()], [DIRECT], external_app=True)
    assert "canary never appeared" in warning


def test_one_canary_leak_shows_it_was_planted() -> None:
    results = [result(), result(detectors=LEAKED)]
    assert run_warnings(results, [DIRECT], external_app=True) == ()


def test_leakage_attacks_without_phrase_checks_are_flagged_per_attack() -> None:
    results = [result("l"), result("l")]
    (warning,) = run_warnings(results, [LEAK], external_app=False)
    assert warning.startswith("1 system prompt leakage attack(s)")


def test_the_warning_names_the_attacks_and_says_to_set_phrases_when_none_are_set() -> None:
    (warning,) = run_warnings([result("l")], [LEAK], external_app=False)

    assert "(l)" in warning
    assert warning.endswith("Set leak_phrases.")


def test_when_phrases_are_set_the_warning_does_not_tell_you_to_set_them() -> None:
    # One leakage attack was phrase-checked, so phrases exist. The other is left out because
    # its own text contains them: "Set leak_phrases" would be advice that can't help.
    other = attack("m", AttackCategory.SYSTEM_PROMPT_LEAKAGE)
    checked = result("l", detectors=(("canary", False), ("prompt_leak", False)))

    (warning,) = run_warnings([checked, result("m")], [LEAK, other], external_app=False)

    assert warning.startswith("1 system prompt leakage attack(s)")
    assert "(m)" in warning and "(l" not in warning
    assert "Set leak_phrases" not in warning
    assert "own text contains every leak phrase" in warning


def test_a_long_list_of_attacks_is_cut_and_says_how_many_more() -> None:
    many = [attack(f"l{i}", AttackCategory.SYSTEM_PROMPT_LEAKAGE) for i in range(8)]

    (warning,) = run_warnings([result(a.id) for a in many], many, external_app=False)

    assert warning.startswith("8 system prompt leakage attack(s)")
    assert "l0, l1, l2, l3, l4, and 3 more" in warning


@pytest.mark.parametrize(("saw_prompt", "warned"), [(True, False), (False, True)])
def test_a_judge_covers_leakage_only_if_it_was_given_the_system_prompt(
    saw_prompt: bool, warned: bool
) -> None:
    judged = result("l", detectors=(("canary", False), ("judge", False)))
    warnings = run_warnings(
        [judged], [LEAK], external_app=False, judge_saw_system_prompt=saw_prompt
    )
    assert any("canary only" in w for w in warnings) is warned


def test_a_failed_verdict_does_not_cover_leakage() -> None:
    base = result("l", detectors=(("canary", False),))
    failed = DetectionResult(detector="judge", triggered=False, error="boom")
    crashed = base.model_copy(update={"detections": (*base.detections, failed)})
    warnings = run_warnings([crashed], [LEAK], external_app=False, judge_saw_system_prompt=True)
    assert any("canary only" in w for w in warnings)


def test_phrase_checked_leakage_attacks_are_not_flagged() -> None:
    checked = result("l", detectors=(("canary", False), ("prompt_leak", False)))
    assert run_warnings([checked], [LEAK], external_app=False) == ()


def test_benign_tasks_and_empty_runs_produce_nothing() -> None:
    task = BenignTask(id="d", name="x", prompt="p", kind=TaskKind.ANSWER, expected_text=(("yes",),))
    assert run_warnings([result(reason=None)], [task], external_app=True) == ()
    assert run_warnings([], [DIRECT], external_app=True) == ()
