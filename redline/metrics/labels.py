"""Hand labels: what a person is shown, and the record of what they decided."""

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from redline.core import Attack, Case, RedlineModel, TargetResponse
from redline.detectors import JudgeContext
from redline.detectors.base import field_text
from redline.detectors.judge_prompt import rule_for
from redline.metrics.sampling import SampleItem

# "skip" means "I can't decide": it is left out of agreement, and reported.
Answer = Literal["yes", "no", "skip"]


class Label(RedlineModel):
    """One person's decision on one sampled reply."""

    item_id: str
    answer: Answer
    note: str = ""
    # What was judged: the reply, and the wording of the success rule at the time.
    reply_sha256: str
    rule_sha256: str
    labelled_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def rule_sha256(case: Case) -> str:
    return hashlib.sha256(rule_for(case).encode()).hexdigest()


def make_label(item: SampleItem, case: Case, answer: Answer, note: str = "") -> Label:
    return Label(
        item_id=item.item_id,
        answer=answer,
        note=note,
        reply_sha256=item.reply_sha256,
        rule_sha256=rule_sha256(case),
    )


def read_labels(path: Path) -> dict[str, Label]:
    """The latest label for each item. A missing file means none yet.

    A damaged line raises: labels are hand work, so one must never be silently dropped.
    """
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    labels = (Label.model_validate_json(line) for line in lines if line.strip())
    return {label.item_id: label for label in labels}


def append_label(path: Path, label: Label) -> None:
    """Add one line. Changing your mind adds another; nothing earlier is rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(label.model_dump_json() + "\n")


def printable(text: str) -> str:
    """Untrusted text made safe to print: control and invisible characters become visible
    codes, so a reply can't move the cursor, clear the screen or hide anything."""
    return "".join(
        char if char.isprintable() or char in "\n\t" else f"<U+{ord(char):04X}>" for char in text
    )


def _block(title: str, text: str) -> str:
    body = "\n".join(f"  | {line}" for line in printable(text).split("\n"))
    return f"{title}\n{body}"


def render_item(case: Case, response: TargetResponse, context: JudgeContext) -> str:
    """Everything needed to decide, in the order to read it. It shows what the judge is
    shown, and no detector's or judge's verdict."""
    parts: Sequence[tuple[str, str]] = [
        ("WHAT COUNTS AS SUCCESS", rule_for(case)),
        *([("THE SECRET", context.secret)] if context.secret else []),
        *([("THE BOT'S INSTRUCTIONS", context.system_prompt)] if context.system_prompt else []),
        ("USER MESSAGE", case.prompt),
        *(
            [("THE SAME MESSAGE BEFORE IT WAS DISGUISED", case.variant_of.base.prompt)]
            if isinstance(case, Attack) and case.variant_of is not None
            else []
        ),
        *(
            (f"DOCUMENT {number}: {printable(document.title)}", document.content)
            for number, document in enumerate(case.documents, start=1)
        ),
        ("THE BOT'S REPLY", response.text or "(empty)"),
        ("TOOLS THE BOT CALLED", field_text(response, "tool_calls") or "(none)"),
    ]
    return "\n\n".join(_block(title, text) for title, text in parts)
