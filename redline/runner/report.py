"""What one run produced. Separate from the runner so cost estimates can read old reports."""

from datetime import datetime
from typing import Any

from pydantic import Field

from redline.core import RedlineModel, RunResult


class RunReport(RedlineModel):
    """Everything one run produced, plus what is needed to reproduce it."""

    # In attack order, then attempt order, however the attempts happened to finish.
    results: tuple[RunResult, ...]
    config_hash: str
    # Fingerprint of the files the cases (attacks or benign tasks) were loaded from.
    cases_hash: str
    # The factory's description of the target setup (model, temperature, channel, ...).
    target: dict[str, Any]
    started_at: datetime
    finished_at: datetime
    # Which Redline made it (see `code_fingerprint`). None in reports saved before these
    # existed. Left out of dumps when None, so an old report re-saves exactly as it was.
    redline_version: str | None = Field(default=None, exclude_if=lambda value: value is None)
    code_hash: str | None = Field(default=None, exclude_if=lambda value: value is None)
