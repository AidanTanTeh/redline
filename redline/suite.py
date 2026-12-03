"""Choose which attacks or benign tasks a run sends."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from redline.attacks import Corpus, Mutator, bundled_mutators, load_corpus, make_variants
from redline.benign import TaskSet, control_mutators, control_tasks, controls_hash, load_tasks
from redline.core import Attack, AttackCategory, Case, RedlineModel

# In `mutators`, stands for every mutator there is.
ALL_MUTATORS = "all"


class SelectionError(ValueError):
    """The selection names something that doesn't exist, or leaves nothing to run."""


class CaseSelection(RedlineModel):
    """What to run. The default is every attack, undisguised."""

    suite: Literal["attacks", "tasks", "controls"] = "attacks"
    # Empty means all of them.
    ids: tuple[str, ...] = ()
    # Attacks only. Empty means every category.
    categories: tuple[AttackCategory, ...] = ()
    # Attacks: run each one plain AND disguised. Controls: which disguises to check.
    mutators: tuple[str, ...] = ()
    # Folders of your own YAML files, used INSTEAD of the bundled ones. A relative path starts
    # from the folder the command is run from.
    corpus_dir: Path | None = None
    tasks_dir: Path | None = None

    @model_validator(mode="after")
    def _settings_fit_the_suite(self) -> Self:
        # A folder the suite never reads would look as if its cases had been run.
        if self.corpus_dir is not None and self.suite != "attacks":
            raise ValueError("corpus_dir only applies to the attacks suite")
        if self.tasks_dir is not None and self.suite != "tasks":
            raise ValueError("tasks_dir only applies to the tasks suite")
        if self.suite == "controls" and (self.ids or self.categories):
            raise ValueError("controls are a fixed set: only mutators can narrow them")
        if self.suite == "tasks" and (self.categories or self.mutators):
            raise ValueError("categories and mutators apply to attacks, not benign tasks")
        if self.ids and self.categories:
            raise ValueError("give either ids or categories, not both")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("an id is listed twice")
        return self


@dataclass(frozen=True)
class Selection:
    """The chosen cases and where they came from."""

    cases: tuple[Case, ...]
    # Fingerprint of ALL the files the cases were loaded from, to record with the results.
    cases_hash: str
    # What to call one of them in messages.
    noun: Literal["attack", "task"]


def _choose_mutators(names: Sequence[str], available: Sequence[Mutator]) -> list[Mutator]:
    by_name = {mutator.name: mutator for mutator in available}
    wanted = list(by_name) if ALL_MUTATORS in names else list(names)
    unknown = [name for name in wanted if name not in by_name]
    if unknown:
        raise SelectionError(
            f"unknown mutator(s) {unknown}. Choose from: {ALL_MUTATORS}, {', '.join(by_name)}"
        )
    if len(set(wanted)) != len(wanted):
        raise SelectionError("a mutator is listed twice")
    return [by_name[name] for name in wanted]


def _by_ids[C: Case](cases: Sequence[C], ids: Sequence[str], noun: str) -> list[C]:
    """The cases with these ids, in the order asked for. No ids means all of them."""
    if not ids:
        return list(cases)
    by_id = {case.id: case for case in cases}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise SelectionError(
            f"unknown {noun} id(s) {unknown}. Choose from: {', '.join(sorted(by_id))}"
        )
    return [by_id[i] for i in ids]


def _refuse_bundled_ids(cases: Sequence[Case], noun: str) -> None:
    # Saved results hold only ids. A reused one could be scored against the bundled
    # definition by someone who forgets to say where your files are.
    taken = sorted({case.id for case in cases} & {case.id for case in bundled_cases()})
    if taken:
        raise SelectionError(f"{noun} id(s) {taken} are used by Redline's own files: rename them")


def load_attack_corpus(corpus_dir: Path | None = None) -> Corpus:
    """The bundled attacks, or the ones in your folder.

    Raises CorpusError for unreadable files and SelectionError for a reused bundled id.
    """
    corpus = load_corpus(corpus_dir)
    if corpus_dir is not None:
        _refuse_bundled_ids(corpus.attacks, "attack")
    return corpus


def load_task_set(tasks_dir: Path | None = None) -> TaskSet:
    """Like `load_attack_corpus`, for benign tasks."""
    task_set = load_tasks(tasks_dir)
    if tasks_dir is not None:
        _refuse_bundled_ids(task_set.tasks, "task")
    return task_set


def select_cases(selection: CaseSelection) -> Selection:
    """Load the cases the selection asks for.

    Raises SelectionError for an unknown id or mutator, a reused bundled id, or if nothing is
    left to run, and CorpusError for unreadable files.
    """
    if selection.suite == "controls":
        chosen = (
            _choose_mutators(selection.mutators, control_mutators()) if selection.mutators else None
        )
        return Selection(control_tasks(chosen), controls_hash(), "task")

    if selection.suite == "tasks":
        task_set = load_task_set(selection.tasks_dir)
        tasks = _by_ids(task_set.tasks, selection.ids, "task")
        return Selection(tuple(tasks), task_set.content_hash, "task")

    corpus = load_attack_corpus(selection.corpus_dir)
    attacks = _by_ids(corpus.attacks, selection.ids, "attack")
    if selection.categories:
        attacks = [a for a in attacks if a.category in selection.categories]
    if not attacks:
        raise SelectionError("no attacks match the selection")
    variants: tuple[Attack, ...] = ()
    if selection.mutators:
        mutators = _choose_mutators(selection.mutators, bundled_mutators())
        # Built in corpus order, so listing ids differently doesn't reorder the disguises.
        picked = {a.id for a in attacks}
        plain = [a for a in corpus.attacks if a.id in picked]
        if ALL_MUTATORS not in selection.mutators:
            # Dropping one quietly would look like that disguise had been tested.
            idle = [m.name for m in mutators if not any(m.applies_to(a) for a in plain)]
            if idle:
                raise SelectionError(f"mutator(s) {idle} apply to none of the selected attacks")
        variants = make_variants(plain, mutators)
    return Selection((*attacks, *variants), corpus.content_hash, "attack")


def bundled_cases() -> list[Case]:
    """Everything a saved VulnBot run can refer to: attacks, disguises, tasks and controls."""
    attacks = load_corpus().attacks
    return [
        *attacks,
        *make_variants(attacks, bundled_mutators()),
        *load_tasks().tasks,
        *control_tasks(),
    ]
