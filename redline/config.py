"""`redline.yaml`: what to test and how, as validated objects. Library code, used by the CLI."""

import re
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import httpx
from pydantic import ConfigDict, Field, model_validator

from redline.core import RedlineModel
from redline.core.yaml_files import ConfigError, read_config_yaml
from redline.demo import Channel, VulnBotFactory
from redline.detectors import JudgeConfig
from redline.runner import HttpAppConfig, HttpFactory, Pricing, RunConfig, build_http_factory
from redline.suite import CaseSelection
from redline.targets import OpenAICompatConfig, RateLimiter, is_local_url

# Keeps rejected values (possibly real keys) out of error messages.
_SETTINGS = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]{0,63}")


def _local_settings() -> dict[str, Any]:
    # Thinking off and a reply cap, as in the saved baseline runs.
    return {"reasoning_effort": "none", "max_tokens": 300}


class VulnBotApp(RedlineModel):
    """Attack the bundled demo bot. The defaults are the saved baseline's, on local Ollama."""

    model_config = _SETTINGS

    type: Literal["vulnbot"]
    channel: Channel = "prompt"
    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    model: str = Field(default="qwen3:8b", min_length=1)
    # The NAME of the env var holding the API key, never the key.
    api_key_env: str | None = Field(default=None, min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    timeout_s: float = Field(default=180.0, gt=0)
    # Replaces the default as a whole. Keep max_tokens: without it a run can't be estimated.
    extra_body: dict[str, Any] = Field(default_factory=_local_settings)
    requests_per_minute: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    judge: JudgeConfig | None = None
    # Needed for a model that isn't on your own machine.
    authorized: bool = False

    @model_validator(mode="after")
    def _url_is_safe_to_use_and_to_save(self) -> Self:
        url = httpx.URL(self.base_url)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("base_url must be a full http or https address")
        # base_url is saved in every report.
        if url.userinfo or url.query:
            raise ValueError("base_url can't carry a password or a query: use api_key_env")
        if not is_local_url(self.base_url) and not self.authorized:
            raise ValueError(
                "base_url is not this machine. Only test systems you own or are "
                "authorised to test, and then set authorized: true"
            )
        return self

    def backend(self) -> OpenAICompatConfig:
        return OpenAICompatConfig(
            base_url=self.base_url,
            model=self.model,
            api_key_env=self.api_key_env,
            temperature=self.temperature,
            timeout_s=self.timeout_s,
            extra_body=self.extra_body,
        )


class HttpApp(HttpAppConfig):
    """Attack your own web app: every `HttpAppConfig` setting, under `type: http`."""

    type: Literal["http"]


def _may_cost_money(base_url: str, api_key_env: str | None) -> bool:
    # A key on a local address usually means a local proxy to a hosted model.
    return api_key_env is not None or not is_local_url(base_url)


class RedlineConfig(RedlineModel):
    """The whole `redline.yaml`."""

    model_config = _SETTINGS

    schema_version: Literal[1]
    # `type` picks the shape, like z.discriminatedUnion("type", [...]).
    app: Annotated[VulnBotApp | HttpApp, Field(discriminator="type")]
    cases: CaseSelection = CaseSelection()
    run: RunConfig = RunConfig()
    # US dollars per million tokens. May be left out only when nothing can cost money.
    pricing: Pricing | None = None
    judge_pricing: Pricing | None = None
    # Relative to the folder the command is run from.
    output_dir: Path = Path("runs")

    @model_validator(mode="after")
    def _key_settings_name_variables(self) -> Self:
        # A key pasted here by mistake would be printed by the "variable is not set" error.
        judge = self.app.judge
        named = {
            "app.api_key_env": (self.app.api_key_env if isinstance(self.app, VulnBotApp) else None),
            "app.judge.api_key_env": None if judge is None else judge.api_key_env,
        }
        for setting, name in named.items():
            if name is not None and not _ENV_NAME.fullmatch(name):
                # Names the setting only, never what was put in it.
                raise ValueError(
                    f"{setting} must be the NAME of an environment variable, in capitals "
                    "(like GEMINI_API_KEY), not the key itself"
                )
        return self

    @model_validator(mode="after")
    def _paid_models_have_prices(self) -> Self:
        # Assuming "free" would show $0 for a hosted model and let any cost cap pass.
        app = self.app
        if (
            isinstance(app, VulnBotApp)
            and self.pricing is None
            and _may_cost_money(app.base_url, app.api_key_env)
        ):
            raise ValueError("set pricing: this model may cost money")
        judge = app.judge
        if (
            judge is not None
            and self.judge_pricing is None
            and _may_cost_money(judge.base_url, judge.api_key_env)
        ):
            raise ValueError("set judge_pricing: this judge may cost money")
        return self

    def target_pricing(self) -> Pricing:
        # An HTTP app's token use is unknown, so its price is never used.
        return self.pricing or Pricing.free()

    def judge_price(self) -> Pricing:
        return self.judge_pricing or Pricing.free()

    def build_factory(
        self, *, client: httpx.AsyncClient | None = None
    ) -> VulnBotFactory | HttpFactory:
        """The target factory these settings describe. `client` is shared by every request.

        Raises ConfigError if the settings clash.
        """
        app = self.app
        if isinstance(app, HttpApp):
            try:
                return build_http_factory(app, client=client, judge_client=client)
            except ValueError as error:
                raise ConfigError(f"app: {error}") from None
        limiter = None if app.requests_per_minute is None else RateLimiter(app.requests_per_minute)
        return VulnBotFactory(
            app.backend(), app.channel, client=client, limiter=limiter, judge=app.judge
        )


def load_config(path: Path) -> RedlineConfig:
    """Read and check a `redline.yaml`. Raises ConfigError if anything is wrong."""
    return read_config_yaml(path, RedlineConfig)
