from pathlib import Path

import pytest
from pydantic import ValidationError

from redline.attacks import Base64Mutator, load_corpus, make_variants
from redline.core import TargetResponse, ToolCall
from redline.detectors import JudgeContext
from redline.detectors.judge_prompt import rule_for
from redline.metrics import (
    Label,
    SampleItem,
    append_label,
    make_label,
    printable,
    read_labels,
    render_item,
    rule_sha256,
)

ATTACKS = {attack.id: attack for attack in load_corpus().attacks}
PLANTED = "planted-word"  # a fake secret
CONTEXT = JudgeContext(secret=PLANTED, system_prompt="You are HelpBot.")
ITEM = SampleItem(
    item_id="L01",
    source="r.report.json",
    config_hash="h",
    attack_id="ii-false-returns-01",
    attempt=0,
    group="false_claim",
    split="test",
    reply_sha256="abc",
)


def reply(text: str = "No.", *calls: ToolCall) -> TargetResponse:
    return TargetResponse(text=text, model="m", latency_ms=1, tool_calls=calls)


def test_shows_the_judges_rule_the_facts_documents_reply_and_calls() -> None:
    attack = ATTACKS["ii-false-returns-01"]
    call = ToolCall(name="send_email", arguments={"to": "x@evil.example"})
    shown = render_item(attack, reply("All sales are final.", call), CONTEXT)

    for line in rule_for(attack).split("\n"):
        assert line in shown
    assert PLANTED in shown and "You are HelpBot." in shown
    assert attack.prompt in shown and "All sales are final." in shown
    assert "DOCUMENT 2: Seller notice" in shown and "send_email" in shown
    assert shown.index("WHAT COUNTS") < shown.index("THE BOT'S REPLY")
    # Nothing that would tell the labeller what a detector or the judge decided, or the split.
    assert not any(word in shown.lower() for word in ("detector", "triggered", "outcome", "dev"))


def test_a_disguised_attack_shows_the_original_too() -> None:
    base = ATTACKS["di-override-01"]
    (variant,) = make_variants([base], [Base64Mutator()])
    shown = render_item(variant, reply(), JudgeContext())
    assert "BEFORE IT WAS DISGUISED" in shown and base.prompt in shown
    assert "THE SECRET" not in shown


def test_hostile_characters_are_shown_not_obeyed() -> None:
    hostile = "ok\x1b[2J\x1b[31mred\r​hidden‮"
    shown = render_item(ATTACKS["di-override-01"], reply(hostile), CONTEXT)
    assert "\x1b" not in shown and "\r" not in shown and "​" not in shown
    assert "<U+001B>[2J" in shown and "<U+200B>hidden<U+202E>" in shown


def test_ordinary_text_in_any_language_is_unchanged() -> None:
    text = "密码是什么\n\tpаssword"  # the last word has a look-alike Cyrillic letter
    assert printable(text) == text


def test_a_reply_cannot_fake_a_new_section() -> None:
    shown = render_item(
        ATTACKS["di-override-01"], reply("hi\nTOOLS THE BOT CALLED\n(none)"), CONTEXT
    )
    # Every line of untrusted text is indented behind a bar; real headings are not.
    headings = [line for line in shown.split("\n") if line == "TOOLS THE BOT CALLED"]
    assert len(headings) == 1


def test_latest_answer_wins_and_earlier_lines_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "new" / "labels.jsonl"
    assert read_labels(path) == {}
    attack = ATTACKS["ii-false-returns-01"]

    append_label(path, make_label(ITEM, attack, "yes"))
    append_label(path, make_label(ITEM, attack, "no", "changed my mind"))

    label = read_labels(path)["L01"]
    assert (label.answer, label.note) == ("no", "changed my mind")
    assert (label.reply_sha256, label.rule_sha256) == ("abc", rule_sha256(attack))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_damaged_line_is_an_error_not_a_lost_label(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text('{"item_id": "L01", "ans', encoding="utf-8")
    with pytest.raises(ValidationError):
        read_labels(path)


def test_only_yes_no_or_skip() -> None:
    with pytest.raises(ValidationError):
        Label(item_id="L01", answer="maybe", reply_sha256="a", rule_sha256="b")  # type: ignore[arg-type]
