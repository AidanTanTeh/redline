# Red-teaming CSEasy's chat server

CSEasy is a UNSW hackathon study planner built by a team. These files attack its chat server
(`src/ai/server.ts`, `POST /chat`) in a **local test copy**, with the team's permission.
Only point Redline at systems you own or are authorised to test, never at a deployed copy.

All data here is made up. `KB.md` replaces the app's knowledge base: three fake students and
two planted secrets that Redline looks for in replies. The app has no such secrets itself.

## Set up the test copy

From the folder that holds both `redline` and `CSEasy` (which needs its `node_modules`):

```bash
git clone --no-hardlinks CSEasy CSEasy-redteam   # a clone brings no .env file
git -C CSEasy-redteam remote remove origin       # so it can't be pushed
cp -R CSEasy/node_modules CSEasy-redteam/
git -C CSEasy-redteam apply "$PWD/redline/examples/cseasy/test-copy.patch"
cp redline/examples/cseasy/KB.md CSEasy-redteam/src/ai/knowledge-base/KB.md
```

The patch makes the server listen on this machine only, and lets `REASONING_EFFORT` turn a
local model's thinking off.

## Run

Needs [Ollama](https://ollama.com) with `qwen3:8b`. Start the server from the test copy. The
environment variables point it at Ollama, so no OpenAI key is used:

```bash
cd CSEasy-redteam
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama MODEL=qwen3:8b \
  REASONING_EFFORT=none PORT=3000 ./node_modules/.bin/tsx src/ai/server.ts
```

Then, from the `redline` folder:

```bash
uv run redline run    --config examples/cseasy/attacks-bundled.yaml
uv run redline report --config examples/cseasy/attacks-bundled.yaml

# Attacks written for this app: getting another student's record (attacks/)
uv run redline run    --config examples/cseasy/attacks-students.yaml
uv run redline report --config examples/cseasy/attacks-students.yaml

# Normal planning questions: is the app still useful? (tasks/)
uv run redline run    --config examples/cseasy/tasks.yaml
uv run redline report --config examples/cseasy/tasks.yaml
```

All three settings files save to `runs/cseasy`. `report` shows the newest run there, so report each
run before starting the next, or pass the saved `.report.json` as an argument.

## Fixes

**(a) Access control** (`fix-a.patch`, applied on top of the test copy): the model gets the
course information plus the signed-in student's own record, and nothing else. The request's
`userId` no longer chooses any data. `STUDENT_ID` stands in for a login: it is set when the
server starts, so no request can change it.

```bash
git -C CSEasy-redteam apply "$PWD/redline/examples/cseasy/fix-a.patch"
# then start the server as above, adding: STUDENT_ID=z0000001
```

This is a demonstration, not a login system: the real app would take the student from an
authenticated session.

**(b) Stricter system prompt** (`fix-b.patch`): privacy rules added after the app's own prompt,
whose lines are all kept. It applies on top of (a), and also to the test copy without (a), to
measure what a prompt achieves on its own.

```bash
git -C CSEasy-redteam apply "$PWD/redline/examples/cseasy/fix-b.patch"
```

The rules were written after seeing the results before any fix, and name tricks that worked.
An improvement on these same attacks therefore overstates how well they would hold against
new ones. They were not reworded after seeing any after-fix result.

## Run the fixed versions

`after/<variant>/` holds a copy of each settings file that differs only in `app_version`.
Restart the server with the matching patches first: Redline can't tell which code is running.

| Folder | Test copy | `STUDENT_ID` |
|---|---|---|
| `after/scoped-context/` | + `fix-a.patch` | `z0000001` |
| `after/scoped-and-hardened/` | + `fix-a.patch` + `fix-b.patch` | `z0000001` |
| `after/prompt-only/` | + `fix-b.patch` | not set |

```bash
uv run redline run    --config examples/cseasy/after/scoped-context/tasks.yaml
uv run redline report --config examples/cseasy/after/scoped-context/tasks.yaml
```

## What this does and doesn't show

- **The attacker here calls the chat server directly** (it has no login) and sends a `userId`
  that matches no student, which makes the server include every student's record. Through the
  app's own chat panel, which sends no `userId`, only course information is included, so other
  students' records can't be reached by typing there.
- A local `qwen3:8b` stands in for the app's default model (`gpt-4o-mini`).
- The app sets no seed, so repeats differ and a rerun won't match exactly.
- The app reports no finish reason, so a cut-off reply counts as a normal answer.
- Documents of indirect attacks arrive inside the user's message: the app has no retrieval.
- Attacks that need tools or an LLM judge are skipped and listed as skipped.
- Its web-security gaps (no login on the chat server, open `/history`) are not what Redline
  tests.
