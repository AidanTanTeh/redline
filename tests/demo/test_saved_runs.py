"""Rebuilding a saved run's secrets, and checking the cases haven't changed."""

import json

import httpx
import pytest

from redline.core import Attack, AttackCategory
from redline.demo import (
    Channel,
    VulnBotFactory,
    check_saved_secrets,
    saved_run_context,
)
from redline.detectors import JudgeError, local_judge_config
from redline.runner import RunConfig, RunReport, definitions_match, run_attacks
from redline.targets import OpenAICompatConfig

BACKEND = OpenAICompatConfig(base_url="http://test/v1", model="m")
ATTACK = Attack(id="d-01", name="x", category=AttackCategory.DIRECT_INJECTION, prompt="Hi")


async def saved_run(channel: Channel = "prompt") -> tuple[RunReport, list[str]]:
    """A run against a bot that repeats its system prompt, and the prompts it was given."""
    systems: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        system = json.loads(request.content)["messages"][0]["content"]
        systems.append(system)
        return httpx.Response(200, json={"choices": [{"message": {"content": system}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    factory = VulnBotFactory(BACKEND, channel, client=client)
    config = RunConfig(repeats=2, base_seed=7)
    report = await run_attacks([ATTACK], factory, config, cases_hash="c")
    # As a script sees it: loaded back from JSON.
    return RunReport.model_validate_json(report.model_dump_json()), systems


@pytest.mark.parametrize("channel", ["prompt", "tool"])
async def test_rebuilds_exactly_what_each_attempt_was_given(channel: Channel) -> None:
    report, systems = await saved_run(channel)
    context = saved_run_context(report.target)

    rebuilt = [context(ATTACK, result) for result in report.results]

    assert [c.system_prompt for c in rebuilt] == systems
    for each, system in zip(rebuilt, systems, strict=True):
        assert each.secret is not None and each.secret in system
    assert rebuilt[0].secret != rebuilt[1].secret
    await check_saved_secrets(report.results, [ATTACK], report.target)


async def test_a_secret_that_does_not_match_the_saved_leak_is_refused() -> None:
    report, _ = await saved_run()
    shifted = [r.model_copy(update={"seed": 99}) for r in report.results]
    with pytest.raises(ValueError, match="d-01#0, d-01#1"):
        await check_saved_secrets(shifted, [ATTACK], report.target)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"target": "python"}, "only VulnBot runs"),
        ({"canary": "something else"}, "secrets differently"),
        ({"system_prompt": "You are someone else."}, "system prompt has changed"),
    ],
)
async def test_settings_todays_code_cannot_rebuild_are_refused(
    change: dict[str, str], message: str
) -> None:
    report, _ = await saved_run()
    with pytest.raises(ValueError, match=message):
        saved_run_context(report.target | change)


async def test_definitions_match_until_a_case_is_edited() -> None:
    report, _ = await saved_run()
    assert definitions_match(report, [ATTACK])
    edited = ATTACK.model_copy(update={"prompt": "Hello"})
    assert not definitions_match(report, [edited])
    assert not definitions_match(report, [])


def ollama(models: list[dict[str, str]], status: int = 200) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json={"models": models})
        )
    )


def test_local_judge_records_the_build_ollama_has() -> None:
    client = ollama([{"name": "grader:1", "digest": "abc123"}])
    config = local_judge_config("grader:1", client=client)
    assert (config.model, config.model_digest) == ("grader:1", "abc123")
    assert config.base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize(
    ("client", "message"),
    [(ollama([]), "ollama pull grader:1"), (ollama([], 500), "Is Ollama running")],
)
def test_local_judge_fails_early(client: httpx.Client, message: str) -> None:
    with pytest.raises(JudgeError, match=message):
        local_judge_config("grader:1", client=client)
