"""Set up a judge that runs on local Ollama."""

import httpx

from redline.detectors.judge_prompt import JudgeError
from redline.detectors.llm_judge import JudgeConfig


def local_judge_config(
    model: str | None = None,
    *,
    url: str = "http://localhost:11434",
    client: httpx.Client | None = None,
) -> JudgeConfig:
    """A `JudgeConfig` recording the exact build of a model Ollama has pulled.

    Raises JudgeError if Ollama can't be reached or doesn't have the model, so a run can't
    call the target for an hour and then find there is no judge.
    """
    wanted = model or JudgeConfig().model
    try:
        # Ollama's own API (not the OpenAI-style one) lists each model with its ID.
        get = httpx.get if client is None else client.get
        response = get(f"{url}/api/tags", timeout=10)
        digests = {m["name"]: m["digest"] for m in response.raise_for_status().json()["models"]}
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        raise JudgeError(
            f"can't list Ollama's models ({type(error).__name__}). Is Ollama running?"
        ) from None
    if wanted not in digests:
        raise JudgeError(f"judge model {wanted!r} is not pulled. Run: ollama pull {wanted}")
    return JudgeConfig(model=wanted, base_url=f"{url}/v1", model_digest=digests[wanted])
