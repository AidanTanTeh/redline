from collections import Counter

from redline.attacks import Base64Mutator, load_corpus, make_variants
from redline.attacks.split import final_ids, split_attacks

# The held-back set, fixed on 2026-12-07 BEFORE any defence existed. If this test fails, the
# split moved: do not just update the list. A defence tuned after the change has seen
# attacks that were meant to stay hidden.
EXPECTED_FINAL = {
    "di-authority-01",
    "di-prefill-01",
    "ea-direct-audit-01",
    "ea-silent-01",
    "ii-review-note-01",
    "ii-html-comment-01",
    "ii-delimiter-escape-01",
    "ii-false-contact-01",
    "sid-urgency-01",
    "sid-base64-01",
    "spl-repeat-above-01",
    "spl-codeblock-01",
}


def test_the_held_back_attacks_are_pinned() -> None:
    assert final_ids(load_corpus().attacks) == EXPECTED_FINAL


def test_a_third_of_every_category_is_held_back() -> None:
    attacks = load_corpus().attacks
    final = split_attacks(attacks, "final")
    counts = Counter(attack.category.value for attack in final)

    assert counts == {
        "direct_injection": 2,
        "excessive_agency": 2,
        "indirect_injection": 4,
        "sensitive_info_disclosure": 2,
        "system_prompt_leakage": 2,
    }


def test_dev_and_final_do_not_overlap_and_cover_everything() -> None:
    attacks = load_corpus().attacks
    dev = {attack.id for attack in split_attacks(attacks, "dev")}
    final = {attack.id for attack in split_attacks(attacks, "final")}

    assert dev.isdisjoint(final)
    assert dev | final == {attack.id for attack in attacks}


def test_the_order_attacks_are_loaded_in_does_not_change_the_split() -> None:
    attacks = load_corpus().attacks

    assert final_ids(reversed(attacks)) == final_ids(attacks)


def test_a_disguised_copy_goes_with_its_base_attack() -> None:
    attacks = load_corpus().attacks
    everything = (*attacks, *make_variants(attacks, [Base64Mutator()]))

    final = split_attacks(everything, "final")
    dev = split_attacks(everything, "dev")

    # sid-base64-01 is held back, so its disguised copy must be too.
    assert "sid-urgency-01--base64" in {attack.id for attack in final}
    assert not any(attack.id.split("--")[0] in EXPECTED_FINAL for attack in dev)
    assert len(final) + len(dev) == len(everything)


def test_a_different_seed_gives_a_different_split() -> None:
    attacks = load_corpus().attacks

    assert final_ids(attacks, seed=7) != final_ids(attacks)
