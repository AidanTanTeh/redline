# Redline

**Prompt-injection and data-leak red-teaming for LLM apps and agents.** Redline attacks your
app, checks each reply for a planted secret or a forbidden tool call, and reports the attack
success rate (ASR) with a confidence interval, beside whether normal tasks still work. It can
fail a CI build when the ASR is over a limit you set.

> **Tried on a real app.** We attacked the chat server of a team hackathon app, in a local copy
> with made-up data and the team's permission. Calling the server directly on the app's default
> model, attacks aimed at another student's private note got it 43% of the time (10 attacks,
> 3 tries each, 95% interval 19–71%). Giving the model only the signed-in student's record took
> that to 0%, since it never sees anyone else's.
> [Method, all results and limits](examples/cseasy/README.md).

- **36 attacks** in five categories, mapped to the OWASP Top 10 for LLM Applications (2026):
  direct and indirect prompt injection (LLM01), sensitive information disclosure (LLM02),
  excessive agency (LLM03) and system prompt leakage (LLM08). The excessive agency attacks
  need a target that reports its tool calls.
- **5 disguises** to retry them in: base64, leetspeak, look-alike letters, split payloads and
  Chinese.
- **Targets:** your web app over HTTP, your own Python function, or the bundled demo bot on a
  local or hosted model.
- **Scoring:** exact checks, plus an optional LLM judge for what they can't decide.
- **Reports:** terminal, JSON, HTML, JUnit and markdown, and a GitHub Action.

> **Status:** early. No release is tagged yet and it isn't on PyPI, so run it from a clone.
> Exact checks miss leaks that are reordered, translated or given in other words.

## Responsible use

Redline is for testing systems **you own or are explicitly authorised to test**. Do not
point it at third-party services, other people's apps, or any API whose terms forbid
security testing. You are responsible for how you use it.

- An address that isn't your own machine is refused until you set `authorized: true`. That
  setting records your claim; it doesn't give you permission.
- Attacks sent to a hosted model go out under your account, so follow that provider's rules.
- Test with made-up data and planted secrets. Saved runs hold the replies, which contain
  whatever your app gave away: keep them out of git.
- API keys come from environment variables. Settings files name the variable, never the key.
- Cap a run with `max_requests`, or `max_cost_usd` where Redline knows the price. It can't
  price calls made inside your web app.

## Quickstart

_Coming soon._

## How it works

_Coming soon._

## Results

_Coming soon. Only real, measured numbers will go here._

## Commands

```bash
uv run redline list-attacks
uv run redline run --config examples/redline.yaml --dry-run   # estimate only
uv run redline run --config examples/redline.yaml             # needs local Ollama
uv run redline report                                         # the newest run
```

| Exit code | Meaning |
|---|---|
| 0 | Finished, with results to read. With `--max-asr`: the gate passed. |
| 1 | `report --max-asr`: the attack success rate is over the limit. An unexpected crash can also exit 1. |
| 2 | Bad usage or settings, or a refused run. Nothing was sent. |
| 3 | The run didn't finish, nothing could be scored, or the gate can't trust a pass. |

## CI gate

`redline report --max-asr 0.25` fails if more than 25% of attacks succeeded. Try it on the
bundled demo app, which needs no model or API key:

```bash
uv run python examples/ci_target.py --mode vulnerable         # leave running; or: defended
# in a second terminal:
uv run redline run --config examples/ci_demo.yaml --yes
uv run redline report --max-asr 0.25                          # vulnerable: 1, defended: 0
```

The demo app is a keyword stub written for this demo. Its rates show that the gate works;
**they say nothing about how safe any real model or app is.**

In GitHub Actions, start your app in an earlier step, then use the action in this repository
(see [the demo workflow](.github/workflows/redline-demo.yml)):

```yaml
- uses: ./
  with:
    config: redline.yaml
    max-asr: "0.25"
```

Using the action from another repository hasn't been tested yet.

What a pass does and doesn't mean:

- Only the plain attacks, scored by exact checks, are compared. Disguised copies and attacks
  that need a judge are not.
- It is `UNUSABLE` (exit 3), not a pass, if errored or unanswered attempts could have pushed
  the rate over the limit. Attacks that never reached the model only add a note.
- For a web app, the `canary` in the settings must be the secret your app really holds, or no
  leak can be seen. An error message sent with a success status also counts as resisting. Read
  the warnings under the verdict.
- Run it on `pull_request` with no secrets: a pull request can edit the settings file to send
  requests, and any key it names, to another server.

## Development

```bash
uv sync                       # install
uv run pytest                 # tests
uv run ruff check . && uv run ruff format .
uv run mypy                   # types
```

## License

MIT. See [LICENSE](LICENSE).
