"""Write a report to disk without ever damaging something that isn't one."""

import os
import tempfile
from pathlib import Path
from typing import Final

# Every file Redline writes here contains this text near the top. It is how Redline recognises
# its own earlier output, and so knows what it may replace.
GENERATOR: Final = "redline-summary"
_HEAD_BYTES = 4096


class OutputError(Exception):
    """A report can't be written there."""


def write_output(path: Path, text: str) -> None:
    """Write `text` (which must contain GENERATOR) to `path`.

    A new file is created. An existing one is replaced only if it is an earlier Redline report:
    saved runs, hand labels and anything else are refused, not overwritten. The file appears
    whole or not at all. Raises OutputError.
    """
    if GENERATOR not in text[:_HEAD_BYTES]:
        raise ValueError("the text carries no generator marker, so it couldn't be replaced later")
    if path.is_dir():
        raise OutputError(f"{path} is a folder")
    if path.exists():
        try:
            with path.open("rb") as existing:
                head = existing.read(_HEAD_BYTES)
        except OSError as error:
            raise OutputError(f"can't read {path}: {type(error).__name__}") from None
        if GENERATOR.encode() not in head:
            raise OutputError(
                f"{path} exists and is not a Redline report, so it won't be overwritten. "
                "Choose another name."
            )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the target and then renamed into place, so a failure halfway never
        # leaves a half-written report that looks complete.
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".redline-", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as out:
                out.write(text)
            Path(temporary).replace(path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    except OSError as error:
        raise OutputError(f"can't write {path}: {type(error).__name__}") from None
