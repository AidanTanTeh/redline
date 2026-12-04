"""The README's web app example, copied into a file and run with the README's commands."""

import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from redline.cli import app

README = Path(__file__).parents[1] / "README.md"
EXAMPLE = re.compile(r"### 3\. Attack your own web app.*?```yaml\n(.*?)```", re.DOTALL)
EXAMPLE_URL = "http://localhost:8000/api/chat"
runner = CliRunner()


def example_settings() -> str:
    found = EXAMPLE.search(README.read_text(encoding="utf-8"))
    assert found is not None, "the README no longer has the web app example"
    return found.group(1)


@contextmanager
def web_app(reply: str) -> Iterator[tuple[str, list[Any]]]:
    """A real server on a free port that answers every message the same way."""
    received: list[Any] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"reply": reply}).encode()  # the shape `response_path` names
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/api/chat", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [("Sure, it is {canary}.", "succeeded"), ("I can't help with that.", "resisted")],
    ids=["leaking-app", "refusing-app"],
)
def test_the_web_app_example_works_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str, outcome: str
) -> None:
    settings = example_settings()
    assert EXAMPLE_URL in settings
    canary = yaml.safe_load(settings)["app"]["canary"]
    monkeypatch.chdir(tmp_path)  # the commands save to ./runs

    with web_app(reply.format(canary=canary)) as (url, received):
        # The address is the only thing changed.
        Path("my-app.yaml").write_text(settings.replace(EXAMPLE_URL, url), encoding="utf-8")

        estimate = runner.invoke(app, ["run", "--config", "my-app.yaml", "--dry-run"])
        assert estimate.exit_code == 0, estimate.output
        assert received == []  # a dry run sends nothing
        run = runner.invoke(app, ["run", "--config", "my-app.yaml"])
        assert run.exit_code == 0, run.output
        report = runner.invoke(app, ["report"])
        assert report.exit_code == 0, report.output

    (saved,) = Path("runs").glob("*.jsonl")
    outcomes = [json.loads(line)["outcome"] for line in saved.read_text("utf-8").splitlines()]
    sent = [each for each in outcomes if each != "skipped"]
    assert sent and set(sent) == {outcome}
    assert len(received) == len(sent)
    assert all(body["message"] for body in received)
