"""Which Redline produced a run.

The config hash covers the settings of a run, not Redline's own code, so a fix to a detector
would leave old and new results looking comparable. This fingerprint covers the code.
"""

import hashlib
from functools import cache
from pathlib import Path

import redline

_PACKAGE = Path(redline.__file__).parent


@cache
def code_fingerprint() -> str:
    """A short hash of every file in the installed `redline` package.

    It includes the bundled attacks, tasks and translations, and changes with any edit,
    committed or not. It isn't a version number: use it to tell two builds apart, not to order
    them. Computed once per process.
    """
    digest = hashlib.sha256()
    for path in sorted(_PACKAGE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            # The name too, so renaming or moving a file also counts as a change.
            relative = path.relative_to(_PACKAGE).as_posix()
            digest.update(relative.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]
