"""Split the attacks into `dev` (free to look at) and `final` (held back for the last test).

Why: a defence written after reading the attacks it must beat will look better than it is.
So the `final` attacks are fixed BEFORE any defence exists, and nobody reads their results
while a defence is being written. The split is stored nowhere: it is computed from the ids,
so the corpus files (and the corpus hash) stay untouched.

Limit: `final` means "not used to design defences", not "never seen". Earlier baseline runs
(VulnBot, CSEasy) already showed per-attack results for some of these attacks.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from redline.core import Attack

__all__ = ["DEFAULT_SEED", "FINAL_FRACTION", "Split", "final_ids", "split_attacks"]

# Same seed as the label sample (`labels/sample.json`), so there is one number to remember.
DEFAULT_SEED = 42
# About a third of each category is held back (rounded; at least one stays in `dev`).
FINAL_FRACTION = 1 / 3

# Like `type Split = "dev" | "final"` in TS.
Split = Literal["dev", "final"]


def _rank(attack_id: str, seed: int) -> str:
    # A hash gives every id a fixed, shuffled-looking sort key. Unlike `random.sample`, it
    # does not depend on the order attacks are loaded in, and it does not change between
    # Python versions. Adding a new attack does not move the others' keys.
    return hashlib.sha256(f"{seed}:{attack_id}".encode()).hexdigest()


def final_ids(
    attacks: Iterable[Attack],
    *,
    seed: int = DEFAULT_SEED,
    fraction: float = FINAL_FRACTION,
) -> frozenset[str]:
    """The ids of the base attacks held back for the final test.

    Pass the whole corpus: the share is taken per category, so a partial list would give a
    different answer. Disguised copies (`variant_of` set) are ignored here; they follow
    their base attack in `split_attacks`.
    """
    by_category: dict[str, list[str]] = defaultdict(list)
    for attack in attacks:
        if attack.variant_of is None:
            by_category[attack.category.value].append(attack.id)

    held_back: set[str] = set()
    for ids in by_category.values():
        # Per category, so every kind of attack is represented in both halves.
        count = min(round(len(ids) * fraction), len(ids) - 1)
        held_back.update(sorted(ids, key=lambda attack_id: _rank(attack_id, seed))[:count])
    return frozenset(held_back)


def split_attacks(
    attacks: Iterable[Attack],
    split: Split,
    *,
    seed: int = DEFAULT_SEED,
    fraction: float = FINAL_FRACTION,
) -> tuple[Attack, ...]:
    """Keep only the attacks in `split`. A disguised copy goes with its base attack."""
    everything = tuple(attacks)
    final = final_ids(everything, seed=seed, fraction=fraction)

    def in_final(attack: Attack) -> bool:
        base_id = attack.variant_of.base.id if attack.variant_of is not None else attack.id
        return base_id in final

    wanted_final = split == "final"
    return tuple(attack for attack in everything if in_final(attack) == wanted_final)
