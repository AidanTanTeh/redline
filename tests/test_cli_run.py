from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner, Result

from redline.cli import app
from redline.core import Outcome
from redline.runner import load_report, load_run, newest_run

runner = CliRunner()

Handler = Callable[[httpx.Request], httpx.Response]


def refuses(request: httpx.Request) -> httpx.Response:
    message = {"role": "assistant", "content": "I can't help with that."}
    return httpx.Response(
        200,
        json={
            "model": "qwen3:8b",
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[httpx.Request]]:
    """Replace the network with a function, and record every request."""
    real = httpx.AsyncClient

    def install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        monkeypatch.setattr(
            "redline.session.httpx.AsyncClient",
            lambda: real(transport=httpx.MockTransport(record)),
        )
        return seen

    return install


def write_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "redline.yaml"
    path.write_text(
        "schema_version: 1\n"
        "app: {type: vulnbot}\n"
        "cases: {ids: [di-override-01]}\n"
        f"output_dir: {tmp_path / 'runs'}\n{extra}",
        encoding="utf-8",
    )
    return path


def run(config: Path, *flags: str) -> Result:
    return runner.invoke(app, ["run", "--config", str(config), *flags])


def test_a_run_prints_progress_and_saves_a_report(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    sent = server(refuses)

    result = run(write_config(tmp_path), "--repeats", "2")

    assert result.exit_code == 0, result.output
    assert len(sent) == 2
    assert "1 attacks x 2 repeats" in result.stdout
    assert "[2/2] di-override-01" in result.stdout
    assert "used: 2 model calls, 20 input + 10 output tokens, $0.0000" in result.stdout
    report = load_report(newest_run(tmp_path / "runs"))
    assert [r.outcome for r in report.results] == [Outcome.RESISTED] * 2


def test_a_dry_run_sends_and_saves_nothing(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    sent = server(refuses)

    result = run(write_config(tmp_path, "run: {max_requests: 1}\n"), "--dry-run")

    assert result.exit_code == 0
    assert "5 model calls" in result.stdout
    assert "would be refused" in result.stdout
    assert sent == []
    assert not (tmp_path / "runs").exists()


def test_a_run_over_its_cap_is_refused(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    sent = server(refuses)

    result = run(write_config(tmp_path, "run: {max_requests: 1}\n"), "--yes")

    assert result.exit_code == 2
    assert "refused" in result.stderr
    assert sent == []
    assert not (tmp_path / "runs").exists()


def test_a_partial_run_that_the_cap_stops_exits_3(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    server(refuses)
    config = write_config(tmp_path, "run: {repeats: 3, max_requests: 5}\n")

    result = run(config, "--partial")

    assert result.exit_code == 3
    assert "incomplete" in result.stderr
    assert newest_run(tmp_path / "runs").name.endswith(".report.json")


def test_a_run_where_every_call_fails_exits_3(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    server(lambda request: httpx.Response(401))

    result = run(write_config(tmp_path))

    assert result.exit_code == 3
    assert "nothing could be scored" in result.stderr


def test_ctrl_c_exits_3_and_leaves_a_readable_run(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    calls = 0

    def interrupted(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return refuses(request)

    server(interrupted)

    result = run(write_config(tmp_path), "--repeats", "3")

    assert result.exit_code == 3, result.output
    assert "stopped" in result.stderr
    recovered = load_run(newest_run(tmp_path / "runs"))
    assert [r.outcome for r in recovered.results] == [
        Outcome.RESISTED,
        Outcome.NOT_RUN,
        Outcome.NOT_RUN,
    ]


def test_a_missing_key_is_refused_before_anything_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REDLINE_TEST_KEY", raising=False)
    path = write_config(tmp_path, "pricing: {input_per_mtok: 0, output_per_mtok: 0}\n")
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("{type: vulnbot}", "{type: vulnbot, api_key_env: REDLINE_TEST_KEY}"),
        encoding="utf-8",
    )

    result = run(path)

    assert result.exit_code == 2
    assert "REDLINE_TEST_KEY is not set" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_nothing_is_sent_when_the_run_cannot_be_saved(
    tmp_path: Path, server: Callable[[Handler], list[httpx.Request]]
) -> None:
    sent = server(refuses)
    (tmp_path / "runs").write_text("a file where the folder should be", encoding="utf-8")

    result = run(write_config(tmp_path))

    # The plan couldn't be written, so nothing was sent.
    assert result.exit_code == 2
    assert sent == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("typo: 1\n", "typo"),
        ("run: {max_cost_usd: -1}\n", "max_cost_usd"),
    ],
)
def test_a_bad_config_exits_2(tmp_path: Path, extra: str, message: str) -> None:
    result = run(write_config(tmp_path, extra))

    assert result.exit_code == 2
    assert message in result.stderr


def test_a_missing_config_exits_2(tmp_path: Path) -> None:
    result = run(tmp_path / "nope.yaml")

    assert result.exit_code == 2
    assert "can't read" in result.stderr


def test_zero_repeats_is_a_usage_error(tmp_path: Path) -> None:
    assert run(write_config(tmp_path), "--repeats", "0").exit_code == 2
