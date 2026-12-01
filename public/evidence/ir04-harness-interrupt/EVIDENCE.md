# IR-04 interrupt / gate run artifacts — 2026-11-29 (card t_733e253e)

Everything here is copied out of the disposable scratch tree
(`~/.hermes/cache/scratch/ir04`, `.../t3run`, `.../t3cli`) so the evidence
survives scratch cleanup. Times are UTC. No release tree, installed app or
user config was modified.

## Environment

- T3 Code: `t3` CLI `v0.1.14-nightly.20261129.5438`, linux-x64 release tarball
  (`t3-0.1.14-nightly.20261129.5438-linux-x64.tar.gz`), extracted to scratch.
  Server: `t3 serve --no-browser --port 4599 --base-dir <scratch>/t3run/home`,
  `T3CODE_WORKFLOWS=<scratch>/t3run/workflows`,
  `<base>/userdata/settings.json` = `{"workflowsEnabled": true}`.
  Installed desktop app remains 0.1.9 (no workflow engine) and was not touched.
- Goose: bundled CLI `v1.55.0` at `/usr/lib/goose/resources/bin/goose`,
  `env -i`, `GOOSE_PATH_ROOT` pointed into scratch, `--no-profile
  --with-builtin developer`.
- Model input for Goose: `stub_server.py` (copied here), a local
  OpenAI-compatible chat-completions fixture, because the local vLLM server
  rejects tool-enabled requests:
  `400 "auto" tool choice requires --enable-auto-tool-choice and
  --tool-call-parser to be set`. The fixture scripts the assistant turns; the
  Goose loop, the real `shell` tool and the exit-status logic are genuine.

## Runs

### T3 — failing step (`ir04-gate.ts`), run `1cf47f3db24a6208b5e48d9d455d3b0c`

1. Start 16:35:53.789Z. `prepare` completed 16:35:53.807Z.
2. `verify` failed 16:35:53.810Z (attempts 1). Run `paused`, `endedAt` null,
   `resumesAt` 16:40:53.810Z.
3. Automatic re-attempt 16:40:54.900Z (attempts 2, pauses 2), failed again,
   `resumesAt` 17:00:54.901Z — i.e. +5 min then +20 min.
4. Manual `t3 workflow resume` 16:43:30.187Z (attempts 3, pauses 3), failed
   again, `resumesAt` 18:03:30.189Z — i.e. +80 min.
5. Never completed; `t3-gate-run-show.json` is the post-resume state.

### T3 — interrupt (`ir04-interrupt.ts`), run `b916a92b9eb99160eb1b64a468174676`

1. Start 16:41:10.545Z. `stage-one` completed 16:41:10.560Z (result
   `stage-one-complete`, attempts 1).
2. `stage-two` (60 s sleep) started 16:41:10.564Z; still `running` at 16:41:26Z.
3. Server SIGKILLed 16:41:30Z, ~20 s into `stage-two`.
4. Server restarted; recovery re-ran `stage-two` at 16:41:40.963Z with
   attempts 2, completed 16:42:40.965Z.
5. Final result `{"first":"stage-one-complete",
   "second":"stage-two-ran-from-2026-11-29T16:41:40.966Z"}`; run `completed`.
   `stage-one` kept attempts 1 and its original timestamps — not recomputed.
   The paused gate run kept `pauses` 2 and `resumesAt` 17:00:54.901Z across the
   same crash.
6. See `t3-interrupt-run-show.json`.

### Goose — failed tool step (`toolfail2.json`, `toolfail3.json`)

Prompt asked for a file that never appeared. The fixture requested the real
`shell` tool with `echo stub-ran; exit 3`:

- tool result: `exit_code` 3, `isError: true`, text `Command exited with code 3`
- process exit code 0, JSON `metadata.status: "completed"`
- `ACCEPTED-ARTIFACT.txt` absent (`ARTIFACT_EXISTS=no`)
- with a session (`20261129_7`), the failure is stored in-band as a normal
  tool response and the session ends on an assistant text turn: see
  `goose-session-20261129_7-messages.txt`.

### Goose — declared recipe check (`recipe-fail-check.yaml`, `recipe.json`, `goose-recipe-check.log`)

`retry.max_retries: 1`, check `test -f …/expected-artifact.txt` (absent):

- `Success check failed: … exited with status exit status: 1` (twice)
- `on_failure` ran: `echo IR04_CHECK_FAILED: artifact missing`
- process exit 1, JSON `status:"error"`, stderr
  `Error: Maximum retry attempts (1) exceeded. Unable to complete the task successfully.`
- two model requests recorded (`goose-recipe-plus-resume-requests.jsonl`)

### Goose — interrupt and resume (`int1.json`, `resume1.json`)

- SIGINT 8 s into a 45 s model turn: exit 124, stderr
  `Error: Headless run interrupted`, JSON `status:"error"`.
- Session `20261129_5`: user turn stored 16:37:43Z, no assistant turn, no
  interrupted marker (`goose-session-20261129_5-interrupt-resume.txt`).
- `goose run --resume --session-id 20261129_5 -t "Continue the work."`:
  exit 0, `status:"completed"`; the request carried only the original user
  text plus `Continue the work.` — nothing from the interrupted attempt.

## Reproduction sketch

T3: extract the release tarball, run `t3 serve` with a scratch `--base-dir`,
put the two `.ts` fixtures in the workflows dir, then
`t3 workflow start ir04-gate --key k1` / `--show`; `kill -9` the server during
`ir04-interrupt`'s `stage-two` and restart it.

Goose: run `stub_server.py` (mode `tool_fail`, port 8111) and
`GOOSE_PROVIDER=openai GOOSE_MODEL=stub-model OPENAI_BASE_URL=http://127.0.0.1:8111/v1
goose run --no-profile --with-builtin developer -t "…"`; for the check gate use
`--recipe recipe-fail-check.yaml`; for the interrupt use `timeout --signal=INT 8`
and then `--resume --session-id <id>` against the `text_only` stub (port 8112).