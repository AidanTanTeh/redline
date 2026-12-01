import traceback
from pathlib import Path

import pytest

from redline.attacks import load_corpus
from redline.config import HttpApp, RedlineConfig, VulnBotApp, load_config
from redline.core.yaml_files import ConfigError
from redline.demo import VulnBotFactory
from redline.runner import HttpFactory, Pricing, RunConfig, config_hash
from redline.session import prepare_run, refusal
from redline.suite import select_cases
from tests.demo.test_baseline_hashes import ATTACK_IDS, CONFIG, CORPUS_HASH, pick

MINIMAL = """\
schema_version: 1
app:
  type: vulnbot
"""

HTTP = """\
schema_version: 1
app:
  type: http
  target:
    url: http://localhost:3000/chat
    body: {q: "{prompt}"}
    response_path: reply
  canary: demo-canary-7f3k9q2m
"""

HOSTED = MINIMAL + "  base_url: https://models.example/v1\n  authorized: true\n"
PRICES = "{input_per_mtok: 0.3, output_per_mtok: 2.5}"


def load(tmp_path: Path, text: str) -> RedlineConfig:
    path = tmp_path / "redline.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


@pytest.mark.parametrize(
    ("channel", "expected"), [("prompt", "951440fb2de2"), ("tool", "979607b402fb")]
)
def test_a_default_vulnbot_config_matches_the_saved_baseline(
    tmp_path: Path, channel: str, expected: str
) -> None:
    config = load(tmp_path, MINIMAL + f"  channel: {channel}\n")

    description = config.build_factory().describe()

    attacks = pick(load_corpus().attacks, ATTACK_IDS)
    assert config_hash(description, CORPUS_HASH, attacks, CONFIG) == expected


def test_the_example_config_runs_the_baseline_setup_within_its_cap() -> None:
    config = load_config(Path(__file__).parents[1] / "examples" / "redline.yaml")

    prepared = prepare_run(config)

    attacks = pick(load_corpus().attacks, ATTACK_IDS)
    description = config.build_factory().describe()
    assert config_hash(description, CORPUS_HASH, attacks, CONFIG) == "951440fb2de2"
    assert (config.run.repeats, config.run.base_seed) == (CONFIG.repeats, CONFIG.base_seed)
    assert refusal(prepared, partial=False, confirmed=False) is None


def test_defaults(tmp_path: Path) -> None:
    config = load(tmp_path, MINIMAL)

    assert isinstance(config.app, VulnBotApp)
    assert config.run == RunConfig()
    assert config.output_dir == Path("runs")
    assert config.target_pricing() == Pricing.free()


def test_an_http_app_builds_an_http_factory(tmp_path: Path) -> None:
    config = load(tmp_path, HTTP + "run: {repeats: 3, max_requests: 40}\n")

    assert isinstance(config.app, HttpApp)
    assert isinstance(config.build_factory(), HttpFactory)
    assert config.run.max_requests == 40


def test_a_cases_section_is_read(tmp_path: Path) -> None:
    text = MINIMAL + "cases: {suite: attacks, ids: [di-override-01], mutators: [base64]}\n"

    selected = select_cases(load(tmp_path, text).cases)

    assert [case.id for case in selected.cases] == ["di-override-01", "di-override-01--base64"]


def test_a_local_judge_needs_no_price(tmp_path: Path) -> None:
    factory = load(tmp_path, MINIMAL + "  judge: {}\n").build_factory()

    assert isinstance(factory, VulnBotFactory)
    assert factory.has_judge


def test_a_priced_hosted_model_is_accepted(tmp_path: Path) -> None:
    config = load(tmp_path, HOSTED + f"pricing: {PRICES}\n")

    assert config.target_pricing().output_per_mtok == 2.5


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (MINIMAL.replace("schema_version: 1", "schema_version: 2"), "schema_version"),
        (MINIMAL.replace("vulnbot", "telnet"), "unknown type"),
        (MINIMAL + "  chanel: tool\n", "chanel"),
        (MINIMAL + "  channel: email\n", "channel"),
        (MINIMAL + "run: {repeats: 0}\n", "repeats"),
        (MINIMAL + "  base_url: localhost:11434\n", "full http or https"),
        (MINIMAL + "  base_url: http://localhost/v1?key=x\n", "query"),
        (MINIMAL + "  base_url: https://models.example/v1\n", "authorized"),
        (HOSTED, "set pricing"),
        (MINIMAL + "  api_key_env: PROXY_KEY\n", "set pricing"),
        (MINIMAL + "  judge: {base_url: 'https://judge.example/v1'}\n", "set judge_pricing"),
        (HTTP + "  judge: {api_key_env: JUDGE_KEY}\n", "set judge_pricing"),
        (HTTP.replace("localhost:3000", "app.example"), "authorized"),
    ],
)
def test_mistakes_are_reported(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, text)


def test_settings_that_clash_are_reported_when_building(tmp_path: Path) -> None:
    config = load(tmp_path, HTTP + "  tool_names: [send_email]\n")

    with pytest.raises(ConfigError, match="tool_calls_path"):
        config.build_factory()


@pytest.mark.parametrize(
    "text",
    [
        MINIMAL.replace("vulnbot", "abc123secret"),
        MINIMAL + "  api_key: abc123secret\n",
        MINIMAL + "  base_url: https://user:abc123secret@localhost/v1\n",
        MINIMAL + "  temperature: abc123secret\n",
        HTTP + "  max_calls_per_attempt: abc123secret\n",
        # A key pasted where a variable's name belongs.
        MINIMAL + "  api_key_env: abc123secret\n",
        MINIMAL + "  judge: {api_key_env: abc123secret}\n",
    ],
)
def test_errors_never_quote_a_value(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError) as caught:
        load(tmp_path, text)
    shown = "".join(traceback.format_exception(caught.value))
    assert "abc123secret" not in shown
