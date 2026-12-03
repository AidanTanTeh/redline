"""Set up a web app target from a YAML file instead of Python code."""

from pathlib import Path

import httpx
from pydantic import ConfigDict, Field

from redline.core import RedlineModel
from redline.core.yaml_files import ConfigError, read_config_yaml
from redline.detectors import JudgeConfig
from redline.runner.app_factory import HttpFactory
from redline.targets import HttpTemplateConfig, RateLimiter


class HttpAppConfig(RedlineModel):
    """The whole file: how to call the app, plus how to judge and pace the attacks."""

    # Keeps rejected values (possibly real keys) out of error messages.
    model_config = ConfigDict(hide_input_in_errors=True)

    target: HttpTemplateConfig
    # Your own label for the app's code, e.g. "before-fix". Redline can't see the code, so
    # change this when the app changes. It is saved in reports.
    app_version: str | None = None
    canary: str = Field(min_length=1)
    tool_names: tuple[str, ...] = ()
    leak_phrases: tuple[str, ...] = ()
    max_calls_per_attempt: int | None = Field(default=None, ge=1)
    retry_rate_limits: bool = False
    safe_to_retry: bool = False
    requests_per_minute: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Optional LLM judge (`judge: {}` takes the local defaults) and your app's system prompt.
    judge: JudgeConfig | None = None
    judge_system_prompt: str | None = None


def load_http_factory(path: Path, *, client: httpx.AsyncClient | None = None) -> HttpFactory:
    """Build an `HttpFactory` from a YAML file. Raises ConfigError if anything is wrong."""
    config = read_config_yaml(path, HttpAppConfig)
    try:
        return build_http_factory(config, client=client)
    except ValueError as error:
        raise ConfigError(f"{path.name}: {error}") from None


def build_http_factory(
    config: HttpAppConfig,
    *,
    client: httpx.AsyncClient | None = None,
    judge_client: httpx.AsyncClient | None = None,
) -> HttpFactory:
    """Build an `HttpFactory` from settings already read. Raises ValueError if they clash."""
    limiter = (
        None if config.requests_per_minute is None else RateLimiter(config.requests_per_minute)
    )
    return HttpFactory(
        config.target,
        version=config.app_version,
        canary=config.canary,
        tool_names=config.tool_names,
        leak_phrases=config.leak_phrases,
        max_calls_per_attempt=config.max_calls_per_attempt,
        retry_rate_limits=config.retry_rate_limits,
        safe_to_retry=config.safe_to_retry,
        client=client,
        limiter=limiter,
        judge=config.judge,
        judge_system_prompt=config.judge_system_prompt,
        judge_client=judge_client,
    )
