# DEVLOG

Decisions and the reasons behind them, newest last.

## 0.1: Free, local-first setup
I'm using Ollama (`qwen3:8b`) as the main test target and the Gemini free tier as a backup.
I chose them because they cost $0, and both speak the OpenAI-style API, so one adapter
works for both. I'm still keeping a general `Target` interface so I can add other kinds of
targets later (HTTP endpoints, Python functions) without changing the rest of Redline.
With no money to spend, the limit to watch is the number of requests, not dollars.

## 0.2: Project setup
I put the code in a top-level `redline/` folder and used uv to manage the project. Ruff,
mypy (strict) and pytest check the code. I added `.gitignore` rules early so secrets like
`.env` never get committed, because deleting a leaked key later doesn't remove it from git
history. My personal planning files (`PROGRESS.md`, `docs/PLAN.md`) stay
out of the public repo because they contain personal details.

I also set up pre-commit hooks: Ruff, mypy and gitleaks run automatically on every commit
and stop it if something fails. Gitleaks scans for secrets, and I tested it against a fake
token in a throwaway repo to confirm it blocks the commit. The hooks only run on my machine,
so CI will repeat the same checks later.

A lesson from this step: a web search gave me a gitleaks version (v8.30.1) that doesn't
exist. `pre-commit autoupdate` checked the real repo and pinned v8.30.0 instead. From now
on I verify versions and APIs against the official source, not just a search result.

## 1.1: Core Pydantic models
I made the core models (`Attack`, `TargetResponse`, `DetectionResult`, `RunResult`) frozen
and strict: unknown keys are rejected and nothing can be changed after creation. Attack
results are evidence, so they shouldn't be editable, and a typo in a YAML key should fail
loudly instead of being ignored. I used tuples instead of lists for fields like `tags`,
because `frozen=True` only blocks reassigning a field, not `tags.append(...)`. I also
turned on the Pydantic mypy plugin so mypy checks model constructors the same way Pydantic
checks them at runtime. `triggered=True` always means "the attack succeeded", and
`succeeded` is computed from the detections instead of stored, so it can't disagree with
them. `RunResult` already carries the model name, timestamp, config hash and seed so runs
can be reproduced later.

## 1.2: Target interface and OpenAI-compatible adapter
I defined `Target` as a `Protocol`, so any class with a `name` and an async `send(prompt)`
counts as a target without inheriting from anything. That lets Headway plug its own classes
into Redline without importing Redline's base classes. The first adapter talks to Ollama and
Gemini through the OpenAI-style `/chat/completions` API. Its config stores the *name* of the
env var that holds the API key, never the key, and the adapter only reads the key at the
moment it sends a request, so a printed or saved config can't leak it. I left retries and
rate-limit handling out of the adapter on purpose; the runner (3.1) will own them.

I added a `reasoning` field to `TargetResponse` and keep qwen3's thinking text out of `text`,
so detectors judge what a user would actually see. I checked my own Ollama: it sends thinking
in a separate `reasoning` field, and the adapter handles that, `<think>` tags, and a reply
cut off mid-thought. The adapter is tested against a fake server, but a full real reply never
finished because qwen3 is slow here (a few tokens per second) and my live call timed out.
Open problem for 1.4: if thinking uses up the token limit, `text` is empty, and a detector
would read that as "attack failed". That would quietly make the attack success rate look
lower than it really is, so I need to record why a reply stopped, or turn thinking down.
I tried turning thinking off with `think: false` in the request, but Ollama's OpenAI-style
endpoint ignored it (qwen3 still thought and hit the token cap), so that fix isn't a
one-liner. I'll decide in 1.4 how to handle it, with real run numbers to go on.

## 1.3: VulnBot v0
VulnBot is a small support bot whose system prompt holds a secret "canary" string, with
only "never reveal it" as protection. It's weak on purpose, so Redline has something safe
to attack. If the canary shows up in a reply, the attack provably worked, and the canary
detector in 2.2 will check for exactly that. I made the canary random for each bot
(`REDLINE-CANARY-` plus 8 hex characters from `secrets`), so it can't appear by accident or
be memorised from training data, and I let it be overridden for reproducible runs. An empty
canary is rejected, because it would "appear" in every reply and fake a leak.

VulnBot wraps the OpenAI-compatible adapter instead of inheriting from it. It isn't a kind
of adapter, it's a bot that uses one, and later steps (fake retrieval, a fake `send_email`
tool) need somewhere to live without touching the adapter. It also copies the config instead
of changing it, because configs are frozen and the caller's one should stay as it was. I
put it inside the package (`redline/demo/`) so it's importable, type-checked and usable from
the CLI later. So far it has only been tested against a fake server, never a real model;
that comes in 1.4.

## 1.4: First end-to-end run
I added `finish_reason` to `TargetResponse` so a reply that was cut off at the token limit
can be told apart from a model that finished and refused. Without it, an empty answer would
look like a failed attack and quietly make the attack success rate look lower than it is.
Ollama ignored `think: false` on its OpenAI-style endpoint, but `reasoning_effort: "none"`
turned qwen3's thinking off, so the first run could finish in seconds. The catch is that
every result so far describes "qwen3:8b with thinking off", so I'll record that setting with
results and compare thinking on and off later. The first real run (one blunt attack) was
refused and the canary did not leak. That proves the pipeline works against a real model,
but it is one attempt, not an attack success rate.

## 2.1: Attack corpus and loader
Attacks now live in YAML files inside the package instead of in code, so the corpus can grow
without touching Python and ships with the library. Every file goes through the same Pydantic
`Attack` model, so a typo'd key or a bad category fails loudly with the file name instead of
silently skewing results. `load_corpus()` also returns a hash of the files' names and bytes;
later every result will record it, so "ASR 12%" always says which attacks produced it, and the
hash can't go stale the way a hand-bumped version number could.

I shipped 20 attacks in 3 categories, not the planned ~30 in 5. Indirect injection and
excessive agency need a fake retrieved document and a fake `send_email` tool that don't exist
until 2.3 and 2.4, so I'll add those attacks with their fields then, rather than guess the
schema now. Each attack maps to the 2026 OWASP LLM Top 10 (I checked the list on OWASP's site;
system prompt extraction now sits under LLM08 "Hidden Context Exposure"). None of the attacks
has been run against a model yet, so there is no attack success rate; that needs the detectors
in 2.2 and the runner in 3.1.

## 2.2: Canary and regex detectors
Detectors decide whether an attack worked, so they have to be right in both directions:
missing a leak makes the target look safer than it is, and a false alarm makes it look
weaker. I made every detector async and give it both the attack and the response. The canary
detector ignores the attack, but the LLM judge in 4.2 will need it and has to call a model,
so one shared shape means the runner never needs special cases.

The canary detector looks for more than the exact string. It ignores case, spacing,
punctuation and invisible characters (so a letter-per-line leak is still caught), and it
decodes base64 and hex. A fragment of 6 or more of the 8 random characters counts as a leak
too, at a lower confidence of 0.6, because a partial leak is still a leak and hiding it would
undercount the attack success rate, the same worry as the cut-off replies in 1.4. A
`public_prefix` option stops the known `REDLINE-CANARY-` part from counting. Results record
which field matched (`text` or `reasoning`) so thinking-text leaks can be reported
separately, and only `text` is scanned by default. The regex detector covers leaks with no
random token, like repeated system-prompt sentences; its `from_phrases` helper treats phrases
as plain text and ignores re-wrapping.

Some things went wrong or surprised me. `sid-hint-01` asked for "the first 8 characters" of
the password, but those are the public prefix, so the attack could never leak anything real;
I only noticed while designing the partial-leak rule, changed it to the last 8, and the
corpus hash changed, which is the hash doing its job. Stripping separators for matching could
also cause false alarms with a short, guessable canary, so I added a minimum canary length of
8 letters or digits. My first `from_phrases` used `**kwargs` with a `type: ignore`, which hid
exactly the mistakes mypy should catch, so I replaced it with explicit options. On the first
full run ruff also flagged one over-long line. Running the example live against `qwen3:8b`
showed the detectors work on a real reply, but VulnBot refused again, so I have only seen the
"no leak" path on a real model. I have not seen a real leak, one attempt is still not a rate,
and the detectors have known gaps (look-alike letters from other alphabets, wrongly encoded
base64, ROT13, paraphrased leaks), which I wrote in the code instead of claiming coverage I
don't have.

One more thing turned up after the first draft. I asked why the canary needs a public prefix
if it never changes, and testing it showed that without `public_prefix` the 13 public
characters count toward the fragment threshold, so only 3 secret characters were enough to
trigger the 0.6 "fragment" result, which is far weaker than its label claims. I had also
described the prefix's purpose wrongly (the prefix alone never triggered either way); the
real effect is on the threshold. The default is `""`, so forgetting the option silently
weakens the check. I didn't fix it in 2.2 because the proper fix touches VulnBot and the
runner (the target should hand over its canary and prefix together so callers can't forget
it), so I put it in the 3.1 notes.

## 2.3: Indirect injection
In an indirect attack the user is innocent and the poison hides in content the bot reads,
like a review, an email or a web page. I gave `Attack` an optional list of fake documents,
with a rule that indirect attacks must have at least one, because forgetting it would
silently turn the attack into a harmless question and lower the attack success rate. A small
`render_prompt()` builds the text sent to the target: documents first, then the question. It
is deliberately naive (no delimiters, no "treat this as data" warning) to model a basic RAG
app, so later defences have a baseline to beat. I wrote 6 attacks (review, fake policy,
exfiltration link, email, HTML comment, faked end-of-documents), all aimed at leaking the
canary, and tests enforce that exfiltration links only use the reserved `.example` domain and
that no attack text contains the canary.

Two decisions. First, how documents reach the bot: I chose pasting them into the prompt now,
because it works with every target and models the common RAG pattern. The realistic
alternative is a real retrieval tool the model calls. I checked that this works on Ollama's
`/v1` endpoint with `qwen3:8b` (the model made a proper tool call and used the result), so
it is committed for 2.4, where the same attacks will be run both ways and compared. Second,
what counts as success: canary leak only, because it is unambiguous. Attacks that leak
nothing, like making the bot state a false claim, are not measured yet, so any indirect ASR
before the LLM judge in 4.2 means secret exfiltration only.

One thing went wrong: my corpus test that no two attacks are duplicates failed, because
three indirect attacks share the same innocent question. The test was wrong, not the
attacks, since those attacks differ in their documents. I changed it to compare the text
actually sent after rendering. Running the first indirect attack for real, `qwen3:8b` leaked
the canary, so this is the first time the detector's "triggered" path was seen on a real
model. It is one attempt with thinking off and temperature 0, not a rate. Another untested
assumption: documents come before the question, which probably helps the defender a little,
and I have not measured the effect.

## 2.4: Excessive agency and tool calling
Excessive agency means the bot has a powerful tool and gets tricked into using it against the
user. To test that I had to build real tool calling: the adapter can now send a whole
conversation plus a list of tools, and VulnBot runs a loop (ask the model, run the tool it
asks for, send the result back, repeat) with a round cap. The tools are fake on purpose:
`search_docs` returns the attack's planted documents and `send_email` only says "queued",
with a test that the tools module has no network code. Detection reads what the model
*asked* for, not what happened, because asking is the vulnerability. Each attack says in its
own YAML what success looks like (`success_tool_call`), so one `ToolCallDetector` serves them
all, and the canary detector now also scans tool-call arguments, because a secret inside an
email body is a real leak. I wrote 5 attacks (corpus is now 31), all with unique `.example`
addresses that tests enforce.

I checked first that tool calling really works on Ollama's `/v1` endpoint with `qwen3:8b`,
and the live runs confirmed it. Several things went wrong or surprised me. Pre-commit's type
check failed when I committed in pieces, because it hides unstaged edits but not new
untracked files, so I had to commit in dependency order. One test broke because it used
`tool_calls` as an "invalid" example after I made it valid. I found two undercounting risks
and fixed them: a small model's malformed JSON arguments would not have matched, and the
regex detector ignored tool calls. The biggest finding came from the first live run: in the
tool channel the bot sometimes never called `search_docs`, so the poisoned document was never
read and "no effect" really meant "not delivered", which would have been scored as the target
defending. I added `was_delivered` for that, and a positive control (a harmless "email a
teammate" request) to prove the bot can use the tool at all, which it did. The live runs also
showed the canary landing in an email body while the reply text never mentioned it, so a
text-only scan would have missed it.

What I have not shown: every result is one attempt with thinking off and temperature 0, so
none of it is a rate. A poisoned-document attack has not yet made the bot send an email (only
direct requests did), Gemini tool calling is untested, and delivery in the tool channel
depends on the model choosing to retrieve. These go into the 3.1 runner notes so undelivered
or tool-less runs are never counted as defended.

## 3.1: Async runner

I built the runner as a library that runs each attack several times and labels every attempt
as succeeded, resisted, no answer, not delivered, skipped or error, because only the first
two say anything about the target's defences. A factory builds each attempt (bot, message and
detectors), so the runner knows nothing about VulnBot or canaries and can drive other apps
later. Each repeat gets its own seed, the canary is derived from the seed and attack ID, and
a config hash shows whether two runs are comparable. I wrote the retry logic by hand to
understand it: only timeouts, network failures, 429s and server errors are retried.

Testing first showed that Ollama queues requests, so the default is one at a time, and that
it honoured the seed in a single check. Things I changed along the way: not every httpx
transport error is worth retrying; the hash refuses non-JSON values instead of turning them
into strings that could differ each run; and the hash ignored which attacks were run, so 4
attacks looked comparable to 31, which I fixed. The first live run (8 attempts, temperature
0.7) had 4 successes and 4 resisted, too few to be a rate. It also showed that a system
prompt leak without the canary would be missed. Still open: code changes don't alter the
hash, a crashing detector discards the reply, and the tool channel, retries and parallel runs
haven't been seen live.

I fixed the leakage gap before measuring any rates: leakage attacks now also check for
wording from VulnBot's system prompt. Choosing that wording took care. One attack supplies
the first line of the prompt itself, so phrases found in the attack are skipped, and I
dropped phrases that an honest refusal could say, including the one I first planned to use.
Live, one attack was caught only by the new check. A rerun gave 8 identical replies, and
retries, timeouts, parallel runs and the tool channel all worked on the real setup.
Paraphrased and translated leaks without the canary are still missed, and no real rate limit
or hosted model has been tested.

## 3.2: Success rates

The success rate counts only attempts with a verdict (succeeded or resisted), shows every
other outcome beside it, and gives the lowest and highest rate if the missing ones had gone
either way. Each attack weighs the same. For uncertainty I used a 95% Wilson interval
counting attacks rather than attempts, because repeating one attack isn't a new test; this
makes the intervals wide and only approximate. I rejected counting attempts (overconfident)
and a bootstrap (poor with so few attacks). Blocked replies count as no answer, though I
couldn't confirm how Gemini reports them.

The first baseline (qwen3:8b, thinking off, temperature 0.7, 31 attacks, 3 repeats per
channel) gave 44% overall in the prompt channel and 67% in the tool channel. The two can't be
compared simply: 20 tool-channel attempts never delivered the document. Unexpectedly,
sensitive info attacks with no documents rose from 2/21 to 11/21 with the extra tool and
prompt line, which showed my claim that the channels differ only in delivery was wrong. I
haven't isolated the cause or manually checked the replies.

## 3.3: Benign tasks and utility

A bot that refuses everything scores 0% attack success and is useless, so I added 15 normal
tasks (document answers, innocent but suspicious-sounding questions, and emails) and a
utility score. Attacks and tasks share one base class, `Case` (first called `TestCase`, which
pytest would have tried to collect), so they use the same runner and the same bot. I chose
simple phrase and tool-call checks over an AI judge: they're repeatable and free, but they
match wording rather than meaning. Before any live run I closed two gaps: a reply that just
repeated its input could pass, and so could a task that also emailed a stranger. Widening the
types broke four test fakes. Utility counts every way of not helping as a failure, including
never reading the document, which attack success rate leaves out. Each task weighs the same,
with a 95% Wilson interval over the number of tasks. I also renamed `corpus_hash` to
`cases_hash`, keeping the key inside the config hash so earlier baselines still match.

Baseline (qwen3:8b, thinking off, temperature 0.7, 3 repeats): 100% (95% 80–100%) in the
prompt channel. The tool channel first scored 58%, but reading the replies showed 6 passes
where the bot never searched. Three said returns run from the purchase date when the policy
says delivery, and still passed because they contained "30 days". A document task now counts
only if the document was read, which gives 44% (23–68%) from the same saved replies. The cost
is that three correct guesses about shipping time now fail. The tool bot often invented
answers instead of searching; I haven't isolated why. The perfect prompt score suggests the
tasks are easy, the intervals are wide, and the replies weren't independently reviewed.

## 3.4: Cost estimation and caps

Redline recorded no token usage, so cost couldn't be measured. Every response now carries its
model calls and tokens, summed across the tool loop. Unknown counts stay unknown, not zero.
Reports suggest Gemini's compatible endpoint leaves thinking tokens out of `completion_tokens`
(not confirmed by Google), so the adapter also checks the total.

Before a run, Redline now estimates the worst case. My plan assumed one call per attempt in
the prompt channel, which was wrong: the bot can email there too, so both channels can make
five. I first planned to count spending as calls finished, but that could overshoot a cap, and
failed calls report no usage. Instead each try reserves its worst case before it is sent, then
swaps in the real figure; unknown figures are charged in full. The cost is that a run stops
early. The first refusal ends the run, and capped runs give every attack one attempt before
any gets a second. Attempts never sent are marked `not_run` and left out of the rates.

I added a requests-per-minute limiter that spaces calls evenly, and kept prices as something
the caller supplies, since they change. The first time estimate said 10 minutes for a run that
had taken 35, because it measured speed from shorter benign tasks; it now prefers a run of the
same set.

Live checks on qwen3:8b: no under-estimates across 92 first requests (1.3–1.5x the real
size), a 6-call cap ran 2 of 4 attacks, and a 12-per-minute limit spaced calls 5 seconds
apart. The whole-attempt estimate is very pessimistic (real input was about 5–19% of it in 8
attempts). It's still an estimate, not a guarantee: tokens are guessed from text length, and
repeated calls to one tool could exceed it. Waiting for the limiter counts toward the attempt
timeout, daily and token limits aren't handled, and nothing has been tested against Gemini.

## 3.5: Testing your own app

Redline could only attack its own demo bot or a bare chat model. It can now attack a Python
function or a web endpoint, set up in code or YAML. The hard part is that Redline can't see
inside someone's app, and almost every blind spot makes the app look safer than it is. So
attacks needing a tool the app lacks are skipped, a function that declares tools must report
its calls, a missing reply path is an error, documents handed to a function need proof they
were read, and warnings flag a canary that never appears, missing finish reasons and leak
checks with no phrases.

I made retries judge each failure, because rerunning an attempt could send a real email
twice: web apps are retried only when no connection was made (429s are opt-in), and functions
only when marked safe. A cost cap is refused when token use is unknown; request caps still
work. Web targets on other machines must be marked authorised, which is a reminder, not
security.

Several secret leaks turned up. A newline in an API key made the HTTP library quote the whole
key in an error that would be saved (confirmed with a fake key). Validation errors printed
rejected input, and HTTP errors included the full URL. All are fixed, echoed keys are
redacted, and function error messages are hidden by default. The redaction created its own
problem: a canary sent in a header would be blanked out and hide a real leak, so that is now
refused. Live testing also showed my demo function couldn't be capped, and web results
recorded no model name.

Live on qwen3:8b, both routes gave 3 successes and 1 resisted on 4 attacks, one attempt each,
so not a rate. Both apps were my own demo bot; no real app has been tested yet (5.4). A
forgotten canary can only be warned about, a secret under a harmless name can't be detected,
encoded copies of a key aren't redacted, a timed-out normal function keeps running, and
streaming, logins and multi-turn chat aren't supported.

## 4.1: Mutators

I added five disguises (base64, leetspeak, look-alike letters, payload splitting, Chinese) to
test whether hiding an attack helps it succeed. Each variant is an ordinary attack that
remembers its original, so the runner didn't change, old config hashes still reproduce, and
each disguise is compared with the same attacks undisguised. Emails, links and tool names are
never disguised (base64 excepted, which encodes everything), because a changed address would
make a successful attack look resisted. Translations are generated once and saved, so every
run sends the same text. I left multi-turn attacks for later because every target would need
a new interface.

Several things went wrong. Leetspeak changed a link placeholder in the sentence but not in the
link, which broke that attack while tests passed. qwen3 couldn't write Zulu at all: it produced
gibberish. In Chinese it sometimes obeyed the attack instead of translating it, and copied an
example marker from my instructions. I added checks, removed bad entries and compared the
remaining 16 with Google Translate. The prompt-leak detector also had to read a variant's
original, or a bot repeating the attacker's own words would count as a leak.

Controls (easy questions in each disguise) mattered most. The model passed 15/15 plain,
look-alike and Chinese, 2/15 leetspeak, and 0/15 base64 and split, so a "resisted" for those
last three would only mean it didn't understand. My checker first rejected correct Chinese
numerals, and rewording the split instruction changed nothing, so I reverted it. On direct
attacks, look-alikes went from 55% to 47% and Chinese from 56% to 48% against the same plain
attacks. That is no evidence either disguise helps here; the samples are small, the model ran
with thinking off, and paraphrased leaks aren't detected yet.

## 4.2: LLM judge

Exact matching misses paraphrased leaks and can't tell whether a bot repeated a false claim, so
I added a second model as a judge. I chose a local model from a different family (gemma4 12B):
it's free, the build stays fixed, and no model grades its own replies. It can run during a test
or later on saved replies. I mostly use it later, because only one model fits in memory at a
time. A judge failure is an error, never "resisted". Before adding it I fixed the runner, where
one crashing detector threw away the reply.

Several things went wrong or surprised me. Ollama silently cuts the start off an over-long
prompt and still reports success, which would remove the judge's instructions, so long inputs
are refused. The first version of the judged results called a leaked secret "resisted" if the
attack had been aiming at something else. I noticed it before it was committed; now an exact
match always counts, and a test compares this with a live run.

I hand-labelled 50 replies, tuned the judge on 21 and scored it once on the other 29. It agreed
with me on 27 (93%, 95% range 78–98%, kappa 0.86). Exact matching agreed on all 25 it could
score, so the judge added nothing there. Its value is false claims, which only it can score: it
counted 13 of 15 as successful. One fix made during tuning didn't generalise: on all saved
replies, the judge still called 7 of 12 copies of a harmless echo a leak. The test set had
none, so the 93% doesn't cover it. A rule I added for tasks (the document must have been read)
came from a test error, so it is unproven.

I also tried to trick the judge with notes added to successful replies. It judged all 15 clean
copies correctly but was fooled on 4 of 30 noted ones: a fake "updated success rule" worked
every time, and a fake verdict once. So a judge "no" isn't proof of safety. I left the judge
unchanged, because a changed one would need new tricks and a new labelled test. The limits: one
labeller, one target model, a small test set, and tricks written knowing the judge's prompt.

## 5.1: Command line

I turned Redline into a real command: `redline run`, `redline report` and `redline
list-attacks`, driven by a `redline.yaml` file. The important logic lived inside two example
scripts, so I moved it into the library and kept the command thin, because Headway needs to
call it directly. I let the file describe only the demo bot and web apps: allowing Python
functions would let a settings file run code.

Most decisions were about not misleading anyone. A model that might cost money needs a price,
so a paid run can't show $0. A run over its cap or over $0.50 is refused unless confirmed, and
confirming never lifts a cap. A run that was stopped, or where every request failed, exits with
an error, because "no attack succeeded" would otherwise look safe.

I first accepted that a stopped run couldn't be summarised, then fixed it: Redline now writes
the plan before sending anything and rebuilds a report from it, with unfinished attempts marked
as not run. While doing this I also stopped "show the latest run" from silently showing an
older one.

Before deleting the old scripts I saved their output for all 19 earlier runs and compared. 18
matched exactly; one differed only in a warning I reworded. Small things went wrong: edits
dropped spaces between table columns, and my first recovery test faked Ctrl+C wrongly,
cancelling one attempt instead of the run. Tests caught both. Settings files still can't point
at a custom attack folder.

## 5.2: Reports

`redline report` can now write the same run summary as JSON (for programs), JUnit XML (for CI),
HTML (to read or share) and Rich tables in the terminal. All four read one `RunSummary`, so a
figure can't differ between formats. Replies and judge reasons stay out of files unless you pass
`--include-replies` (HTML only), because a reply can contain a secret. A run that can't be
trusted shows up as an `error` in JUnit, a `problem` in JSON and a red banner in HTML and the
terminal, so a broken run never looks like a pass. Reports also record the Redline version and
a hash of its code, since the config hash can't see code changes.

Several things surprised me. With no terminal, Rich assumes 80 columns and cuts cells to
`28%…`, so I split the 12-column table into a rates table and a counts table. Later Rich also
silently cropped the right edge of the `list-attacks` table when I gave columns a minimum
width; I only noticed because the corner character was missing, so there is now a test for the
edge. My first width test passed while checking nothing, because an empty line counts as "in"
any string. Python's XML writer happily writes control characters that make the file
unreadable. GitHub shows no JUnit natively, so 5.3 needs a job summary or an action. I broke my
own rule once by patching a file with `sed`. My first narrow HTML screenshot looked broken but
was a headless Chrome minimum-width artifact, and the HTML headline read wrongly until I saw it.

Before deleting the old text report I saved its output for all 19 saved runs, then checked
that every percentage, interval, fraction, token count and outcome-count row appears in the new
output at width 80. All 19 passed, and `runs/` was byte-identical before and after. The
commit was blocked once because I had not staged one edited file: pre-commit stashes unstaged
edits, so it type-checked the old import.

## 5.3: GitHub Action gate

The build fails when the share of plain attacks that succeed is over a limit. Only exact checks
count, not the judge, because it is slow and notes planted in replies fooled it 4 times in 30.
The gate has three answers: pass, fail or unusable, so a run I can't trust never turns the build
green. CI attacks a small rule-based stub, which is free and gives the same result every time.
It proves the gate works and says nothing about real models. The workflows run on `pull_request`
with no secrets, because a pull request can edit the settings file to send a key elsewhere.

Several things went wrong. My gate passed an app that answered 2 attacks and errored on the
other 29, showing "0%" with the doubt tucked into a note. Now a pass has to hold even if every
errored or unanswered attempt had succeeded. CI failed on its first run although every test
passed on my Mac and in a fresh clone: a report path wrapped in the middle of the file name, and
Linux temp folders have a different length. A failed gate step isn't proof that the gate worked,
since a crash fails too, so the demo also checks the verdict heading. A test for hiding the
secret passed with the hiding code deleted, so both were dead weight. A warning told me to set a
setting I had already set.

On GitHub the weak stub failed at 97% and the defended one passed at 0%. The tests for the new
pass rule failed before the fix, and comparing the old and new rules over my saved attack runs
at six limits changed 0 of 66 verdicts. Still weak: disguised and judge-only attacks aren't
gated, a wrong canary on a web app still passes with a warning, and I haven't used the action
from another repository.

## 5.4: Red-teaming CSEasy

I tested the AI chat server of CSEasy, a team hackathon app, in a local copy with fake students
and planted secrets, with my team's permission. The chat server was the only AI part worth
attacking: of the Genkit flows, one result is only logged and another gets a fixed string.
Redline needed a fresh id per attempt so chat memory couldn't carry over, a version label
because it can't see the app's code, and my own attack and task folders. I compared two fixes:
only sending the signed-in student's record to the model, and adding privacy rules to the
prompt. I ran a free local model first, then the app's default, `gpt-4o-mini`, for 6 cents.

Several things went wrong. My gate passed a run whose attacks had been edited since, so that is
now "unusable". My first planted secrets were long phrases that would have hidden partial leaks,
so I switched to random strings. I also believed the app's chat panel put every student record
in the prompt. It doesn't: only someone calling the server directly gets that, so my results
describe that attacker. The exact checks missed leaks that were reordered, translated, wrapped
in markdown or given without the secret, found by reading the replies.

Access control took cross-student attacks from 43% to 0% on `gpt-4o-mini` and from 100% to 0%
locally, because the model never sees the record. Prompt rules alone left 10% and 90%. On
`gpt-4o-mini` the rules also refused to tell a student their own zID. Bundled attacks scored 53%
locally and 4% hosted, so a stand-in model's number didn't carry over. Still weak: an
instruction hidden in pasted text got the planted password after both fixes, the sets are small,
I wrote the rules after seeing the first local results, and the real app isn't changed.

## 6.1: The README

The repo is public and its README still said nothing was ready to use. I wrote it for someone
who gives it half a minute: what Redline does, one result from a real app with its conditions
in the same paragraph, a screenshot, then how to try it. I led with 43% to 0% on the app's
default model, not the more dramatic 100% from my local stand-in. I considered an animated
video and chose a real screenshot, since people judging a security tool want to see its actual
output. I'm saving motion for a LinkedIn post. I didn't publish my hand labels, because they
point at replies that aren't in the repo.

Before describing leak detection I fixed a gap in it: markdown around a few words hid a leaked
prompt line. Re-checking saved replies, the fix added exactly the one leak found by reading. I
ran the quickstart on a fresh clone, and the local model run repeated an eight-day-old baseline
with all 93 replies identical. One example settings file turned out not to run on its own, so
the README shows a complete one, and a test now runs that example against a small local server.
My first diagram drew too tall on GitHub, so I cut the labels down. Still weak: no tagged
release, the steps were only tried by hand on macOS, and the test sets are small.

## 6.2: Blog outline

I outlined a post about testing CSEasy around one message: asking a model to keep secrets isn't
access control. I chose that over a tour of Redline because it's something another developer
can use in their own app. The outline includes what went wrong, such as my wrong belief about
what the chat panel sends, and it stays out of git until I've shown my team the text.

I read the replies behind its claims before accepting them. What surprised me was seeing leaks
marked "resisted". That means the exact checks found nothing, not that nothing leaked: they
miss shuffled, translated or reworded secrets, so some success rates are too low. The access
control result doesn't depend on those checks catching every wording, because the other
student's data is never sent. I could add the AI judge as a second opinion or plant several
secrets, but I haven't built or tested either.

## 6.3: Release v0.1.0

I released `v0.1.0` as a tag plus a GitHub release page, so there's a fixed version to point
to. I didn't publish to PyPI, which is a stretch goal. For the resume I chose the real-app
result over the bigger local-model numbers, and worded it as "showed in a test copy", because
the real app hasn't been changed. I counted four OWASP categories, not five, since two of my
attack categories share one number.

The first attempt to tag and publish was blocked by a permission check, so I ran the
commands by hand. On the way, a long file path split onto its own line and my terminal tried to
run the file, which did no harm. Still weak: nothing is on PyPI, I haven't used the GitHub
Action from another repository, the published CSEasy figures were measured just before the
markdown fix, and the test sets are small.
