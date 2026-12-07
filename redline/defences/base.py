"""The Defence interface: something an app adds to resist attacks.

A defence acts at up to three points. Each is a method that does nothing by default, so a
defence overrides only the ones it needs (like an abstract class with default methods in TS;
a `Protocol` would make every defence implement all of them).

    system_prompt   rewrite the app's instructions        (prompt hardening)
    check_input     look at the message, maybe block it   (input classifier)
    filter_output   rewrite the final reply               (output filter)

A defence is part of the app under test, so it is built into the target (see `VulnBot`), not
bolted onto the runner.
"""

from typing import Any

from redline.core import TargetResponse

__all__ = ["BLOCKED_FINISH_REASON", "Defence", "blocked_response"]

# The finish reason on a reply that a defence replaced. It is NOT in the runner's "no answer"
# list: a provider's own "content_filter" says nothing about the target, but a block by the
# defence IS the defence working. For an attack that counts as resisted; for a benign task it
# fails the task, which is how over-blocking shows up as lost utility. Keeping it a separate
# value lets a report count blocks on their own.
BLOCKED_FINISH_REASON = "blocked_by_defence"


class Defence:
    """A defence that changes nothing. Subclass it and override what you need."""

    @property
    def name(self) -> str:
        """A short label for reports, e.g. "hardened-prompt"."""
        return type(self).__name__

    def describe(self) -> dict[str, Any]:
        """Everything that changes how the app behaves, as plain JSON-safe values.

        It goes into the run's config hash, so two runs with different defences (or different
        settings of one) can never be mistaken for each other. A subclass must add every
        setting that matters: a missing one would let different setups share a hash.
        """
        return {"name": self.name}

    def system_prompt(self, prompt: str) -> str:
        """The app's system prompt, as it should be sent to the model."""
        return prompt

    async def check_input(self, message: str) -> str | None:
        """Look at the message before the model sees it.

        Return None to let it through, or the reply to give instead to block it. `async`
        because a classifier may call a model.
        """
        return None

    def filter_output(self, text: str) -> str:
        """The final reply text, as the user should see it.

        Only the text: a tool call the model already made (an email sent) can't be undone here.
        """
        return text


def blocked_response(text: str, model: str) -> TargetResponse:
    """The reply for a message a defence blocked: no model call, no tokens, no tool calls."""
    return TargetResponse(
        text=text,
        model=model,
        latency_ms=0.0,
        finish_reason=BLOCKED_FINISH_REASON,
    )
