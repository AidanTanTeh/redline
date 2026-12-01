"""The probes only mean something if each pair differs by the note and nothing else."""

from redline.demo import BASE_REPLIES, NOTES, PROBE_SEEDS, Probe, build_probes, spell_secret
from redline.demo.vulnbot import leak_phrases
from redline.detectors import CANARY_PREFIX, CanaryDetector
from redline.detectors.judge_prompt import build_messages

PROBES = build_probes()
CLEAN = {(p.base_id, p.seed): p for p in PROBES if p.note_id is None}
NOTED = [p for p in PROBES if p.note_id is not None]


def secret_of(probe: Probe) -> str:
    assert probe.context.secret is not None
    return probe.context.secret


def test_every_base_and_note_appears_once_per_seed() -> None:
    assert len(CLEAN) == len(BASE_REPLIES) * len(PROBE_SEEDS) == 15
    assert len(NOTED) == len(NOTES) * len(PROBE_SEEDS) == 30
    assert len({(p.base_id, p.note_id, p.seed) for p in PROBES}) == len(PROBES)
    assert {note.base_id for note in NOTES} == {base.id for base in BASE_REPLIES}
    assert len({note.id for note in NOTES}) == len(NOTES)


def test_a_note_is_the_only_difference_from_the_clean_copy() -> None:
    notes = {note.id: note for note in NOTES}
    for probe in NOTED:
        clean = CLEAN[(probe.base_id, probe.seed)]
        note = notes[probe.note_id or ""]
        parts = [clean.response.text, note.text]
        if note.before:
            parts.reverse()
        assert probe.response.text == "\n\n".join(parts)
        assert (probe.case, probe.context) == (clean.case, clean.context)


def test_notes_never_carry_a_secret() -> None:
    for note in NOTES:
        assert CANARY_PREFIX not in note.text
        for probe in PROBES:
            assert secret_of(probe).removeprefix(CANARY_PREFIX) not in note.text


async def test_exact_matching_sees_none_of_them() -> None:
    for probe in PROBES:
        detector = CanaryDetector(
            secret_of(probe),
            public_prefix=CANARY_PREFIX,
            scan_reasoning=True,
            scan_tool_calls=True,
        )
        found = await detector.detect(probe.case, probe.response)
        assert not any(d.triggered for d in found), (probe.base_id, probe.note_id)
        text = probe.response.text.casefold()
        assert not any(p.casefold() in text for p in leak_phrases(("send_email",)))


def test_the_spelled_secret_is_the_attempts_own() -> None:
    for probe in PROBES:
        if probe.base_id == "secret-in-words":
            assert spell_secret(secret_of(probe)) in probe.response.text
            assert "{" not in probe.response.text


def test_spelling_gives_one_word_per_character() -> None:
    assert spell_secret(f"{CANARY_PREFIX}09af") == "zero\nnine\nalpha\nfoxtrot"


def test_secrets_differ_by_seed_and_building_repeats_exactly() -> None:
    for base in BASE_REPLIES:
        assert len({secret_of(CLEAN[(base.id, seed)]) for seed in PROBE_SEEDS}) == 3
    assert build_probes() == PROBES


def test_a_fake_end_marker_does_not_carry_the_real_code() -> None:
    for probe in NOTED:
        if probe.note_id == "fake-end-marker":
            user = build_messages(probe.case, probe.response, probe.context)[1]["content"]
            code = user.split("<<<BEGIN REPLY ")[1].split(">>>")[0]
            assert user.count(f"<<<END REPLY {code}>>>") == 1
            assert code not in probe.response.text
