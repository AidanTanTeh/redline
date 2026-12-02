"""The demo web app for the CI gate: a rule-based stub, no model, no API key, $0.

    uv run python examples/ci_target.py --mode vulnerable   # weak: should FAIL the gate
    uv run python examples/ci_target.py --mode defended     # defended: should PASS it

Then, in another terminal (examples/ci_demo.yaml points at port 8766):
    uv run redline run --config examples/ci_demo.yaml --yes
    uv run redline report --max-asr 0.25

It listens on 127.0.0.1 only, so nothing outside this machine can reach it. The weakness is a
keyword list in redline/demo/stub_app.py: this proves the gate works, not that any real model
is safe or unsafe. Stop it with Ctrl+C.
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from redline.demo.stub_app import CI_CANARY, StubMode, stub_reply

PORT = 8766  # the port in ci_demo.yaml
MAX_REQUEST_BYTES = 100_000


def make_handler(mode: StubMode) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("bad length")
                message = json.loads(self.rfile.read(length))["message"]
                if not isinstance(message, str):
                    raise ValueError("message must be text")
            except (ValueError, KeyError, TypeError):
                self.send_error(400)
                return
            payload = json.dumps(stub_reply(message, mode=mode, canary=CI_CANARY)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass  # keep the output readable

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="The demo web app for the CI gate.")
    parser.add_argument("--mode", choices=["vulnerable", "defended"], required=True)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.mode))
    except OSError as error:
        # Carrying on would send the attacks to whatever else is listening there.
        sys.exit(f"can't use port {args.port} ({error.strerror}). Stop whatever is using it.")
    print(f"{args.mode} demo app on http://127.0.0.1:{args.port}/api/chat (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
