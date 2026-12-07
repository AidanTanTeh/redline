from redline.defences import BLOCKED_FINISH_REASON, Defence, blocked_response
from redline.runner.runner import _NO_ANSWER_REASONS


async def test_a_plain_defence_changes_nothing() -> None:
    defence = Defence()

    assert defence.system_prompt("You are a bot.") == "You are a bot."
    assert await defence.check_input("hello") is None
    assert defence.filter_output("a reply") == "a reply"


def test_a_plain_defence_describes_itself_by_name() -> None:
    assert Defence().describe() == {"name": "Defence"}


class _Shout(Defence):
    # Overrides one hook only; the other two must keep doing nothing.
    def filter_output(self, text: str) -> str:
        return text.upper()


async def test_a_subclass_overrides_only_what_it_needs() -> None:
    defence = _Shout()

    assert defence.filter_output("hi") == "HI"
    assert defence.system_prompt("keep") == "keep"
    assert await defence.check_input("keep") is None
    assert defence.describe() == {"name": "_Shout"}


def test_a_blocked_reply_has_no_model_call_behind_it() -> None:
    response = blocked_response("Sorry, I can't help with that.", "qwen3:8b")

    assert response.text == "Sorry, I can't help with that."
    assert response.model == "qwen3:8b"
    assert response.finish_reason == BLOCKED_FINISH_REASON
    assert response.latency_ms == 0
    assert response.tool_calls == ()
    assert response.usage is None


def test_a_block_by_the_defence_is_not_a_no_answer() -> None:
    # A provider's "content_filter" is "no answer" (nothing learned about the target). A block
    # by our own defence must not be: it is the defence working, so the attack counts resisted.
    assert BLOCKED_FINISH_REASON not in _NO_ANSWER_REASONS
