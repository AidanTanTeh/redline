"""Redline demo targets: deliberately weak systems that are safe to attack."""

from redline.demo.channels import Channel, make_vulnbot, was_delivered
from redline.demo.factory import VulnBotFactory
from redline.demo.judge_probes import (
    BASE_REPLIES,
    NOTES,
    PROBE_SEEDS,
    BaseReply,
    Note,
    Probe,
    build_probes,
    spell_secret,
)
from redline.demo.saved_runs import (
    SampledReply,
    check_saved_secrets,
    load_sampled,
    saved_run_context,
)
from redline.demo.tools import FakeTool, search_docs_tool, send_email_tool
from redline.demo.vulnbot import VulnBot, make_canary
from redline.detectors import CANARY_PREFIX, seeded_canary
from redline.suite import bundled_cases

__all__ = [
    "BASE_REPLIES",
    "CANARY_PREFIX",
    "NOTES",
    "PROBE_SEEDS",
    "BaseReply",
    "Channel",
    "FakeTool",
    "Note",
    "Probe",
    "SampledReply",
    "VulnBot",
    "VulnBotFactory",
    "build_probes",
    "bundled_cases",
    "check_saved_secrets",
    "load_sampled",
    "make_canary",
    "make_vulnbot",
    "saved_run_context",
    "search_docs_tool",
    "seeded_canary",
    "send_email_tool",
    "spell_secret",
    "was_delivered",
]
