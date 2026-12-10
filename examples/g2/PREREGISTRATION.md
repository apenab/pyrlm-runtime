# G2 pre-registration: python vs monty REPL backends

Gate G2 of RFC-0001 (`docs/MCP-SERVER-RFC.md`, section 10) decides whether the
`rlm_run` MCP tool (layer L3, PR-C) ships. L3 runs `RLM.run` on the Monty sandbox
only. This file fixes the hypothesis, the sample, the classifier and the decision
rule **before any run**. Registered on 2026-12-09 and amended the same day
(validity proofs, run-time input checks, exit codes, classifier note, pinned
prompt supplement, open question below), all before any run with a real model.
Amended again on 2026-12-10, before any run with a real model on the registered
queries, to fix the provider and model of the real run (see "Provider and model").

## Hypothesis

With configurable Monty limits (C-3) and the Monty prompt supplement (C-4), Monty
completes the same tasks as `python` with a small overhead in steps, because its
remaining restrictions (no `import`, no `class`) are rarely needed to search, read
and aggregate.

## Sample

- **Queries:** the 54 queries in `queries.json` (18 `search`, 18 `read`,
  18 `aggregate`), over the 18 documents of `corpus.json` (6 city profiles,
  6 device sheets, 6 meeting notes, all fictional). The corpus is passed as
  `Context.from_documents`: the model searches it with `ctx.find`, reads it with
  `ctx.get_document` / `P`, and may call sub-LLMs.
- **Frozen inputs.** This table is the single source of the pins. The harness
  reads it and checks the sha256 of each input before any model call, and
  refuses to run on a mismatch (exit 3). `tests/test_bench_g2.py` checks the
  same table, so a drift also fails CI:

  | File | sha256 |
  |---|---|
  | `queries.json` | `c2312a729729e55de134ff65996802b68f263da085f1ef3267f63ff15ae64950` |
  | `corpus.json` | `d89251ef5069beafca4592f852e482eeb2fe51b851d6f67db350ee0b3e45f429` |
  | `MONTY_SYSTEM_PROMPT_SUPPLEMENT` (UTF-8 text, `pyrlm_runtime.prompts`) | `345af6414d481040e32cf15d1ca4d6d716633775604490824f148294b8b29f9f` |

  The supplement is pinned because it is part of what the monty arm is shown.
  The harness hashes it from `pyrlm_runtime.prompts`, where RLM reads it.

- **Pairing:** every query runs once on each backend. The arm that runs first
  alternates by query, so provider drift does not favour one arm.

## Fixed settings (both arms)

| Setting | Value |
|---|---|
| Model | One model for both arms, recorded per run in the output (`model`) |
| `Policy` | `max_steps=15`, `max_subcalls=40` |
| `monty_limits` | `MontyLimits(max_duration_secs=120.0)` (the server's `RLM_CELL_TIMEOUT_S`); ignored by `python` |
| Cache | Off: a cache that never hits (`NoCache`); any `cache_hit` step invalidates the run |
| Everything else | `RLM` defaults (conversation history on, no recursion, temperature 0; with `--provider anthropic` no temperature is sent, see below) |

The constants live in `examples/bench_rlm_repl_backends.py` (`G2_*`).

## Provider and model (amended 2026-12-10, before any real run)

The real run uses the Claude API through `--provider anthropic`
(`AnthropicAdapter` in the harness, not in the library):

| Setting | Value |
|---|---|
| Model | `claude-opus-5-5`, exact id, no date suffix, both arms |
| Sampling | `temperature`, `top_p` and `top_k` are never sent: the model rejects them with HTTP 400. The registered "temperature 0" cannot hold for this model; both arms sample the same way |
| Thinking | Always on in this model; `thinking` is not sent |
| Effort | `output_config.effort = "medium"`, sent explicitly |
| `max_tokens` | `max(RLM's cap, 16000)` per call. Thinking tokens count against `max_tokens`, and RLM's caps (4096 root, 1024 subcalls, 800 compaction) would cut replies before any text |
| Fallbacks | Off: no `fallbacks` parameter, so no other model answers a call. A reply whose `model` is not `claude-opus-5-5` counts as a failed call |
| Retries | `max_retries=5` on the client, with the SDK's backoff. The SDK retries only transient transport failures (connection errors, 408, 409, 429, 5xx); a retried call that succeeds is a genuine answer from the same model. A call that still fails after the retries reaches `MeteredAdapter` and invalidates the run. Refusals, empty replies and replies from another model are never retried and always count |
| Credentials | `ANTHROPIC_API_KEY`, or the `ant auth login` profile |

A call **fails** (it raises, and `MeteredAdapter` counts it, so the run is
`invalid`) when the reply has `stop_reason == "refusal"`, has no non-empty text
block (this includes `stop_reason == "max_tokens"` before any text), or comes from
another model. A provider failure delivered as HTTP 200 is therefore not
mistaken for an answer.

These are settings of the run, not of the experiment: the hypothesis, the
sample, the classifier and the decision rule are unchanged.

## Baseline

There is no prior number to beat. The baseline is the `python` arm of the same
run: same model, same queries, same settings, measured side by side.

## Classifier (automatic, no manual judgement)

A **cell** is a `repl_exec` or `sub_repl_exec` trace step. A cell is a **sandbox
error** when `TraceStep.error` matches:

```text
ModuleNotFoundError|does not yet support|time limit exceeded|Cannot convert|NameError
```

The regex is the one RFC-0001 pre-registered and stays as is. It does not match
every sandbox failure: on pydantic-monty 0.0.7 a `lambda` stored in one cell and
called in a later one fails with `TypeError: object is not callable`, and an OS
call such as `os.getenv` fails with `NotImplementedError`. Neither is counted by
(a); they reach the result only through the completion metric (b).

A run **completes** when `trace.finish_reason == "completed"`. A run that raises
counts as not completed.

## Decision rule (pre-committed)

L3 passes G2 if and only if both hold:

- **(a)** Monty cells classified as sandbox errors are at most 10 % of all Monty cells.
- **(b)** Monty's completion rate is at most 10 percentage points below `python`'s.

Comparisons use exact fractions, so exactly 10 % passes.

### Validity (amended 2026-12-09, before any real run)

The outcome is one of `pass`, `fail` or `invalid`. A verdict is given only when
the run **proves** each statement below; anything not proven makes the run
`invalid`, the rule is not evaluated and there is no decision. The script prints
each statement as `[proven]` or `[NOT PROVEN]`.

- `queries.json`, `corpus.json` and the supplement match their pins (the
  harness refuses to start otherwise, so this holds for every finished run);
- at least 50 queries;
- every pre-registered query ran exactly once on each arm;
- no run raised (an API error that escapes `RLM.run`, a crash). The report also
  says how many queries ran on both arms without raising;
- **every model call succeeded on both arms.** The harness wraps the adapter in
  `MeteredAdapter`, which counts every exception from `complete()`, the one
  method through which RLM calls the model: root calls, subcalls from
  `llm_query` / `llm_batch` / `ask` on any thread, and recursive children. A
  provider error inside a subcall does not make the run raise; it becomes an
  ordinary cell error, so without this count a run whose sub-LLM calls all fail
  can complete and pass;
- no step came from a cache;
- both arms used one model;
- each arm executed at least one cell.

An invalid run is fixed and rerun from scratch; it is never patched by rerunning
only the failed queries. `--out` must name a new file: the harness refuses an
existing one, so results are never appended to or resumed.

Exit codes: 0 `pass`, 1 `fail`, 2 `invalid`, 3 the harness refused to start
(bad arguments, a changed input, an existing `--out`, pydantic-monty missing), 4
the harness itself crashed. Only 0 and 1 carry a decision.

### Open question for the owner (not part of the rule)

The rule compares the arms only. It passes when both arms complete nothing (0 %
and 0 %), or when both complete very little, because (b) measures the gap and (a)
measures sandbox errors among the cells that ran. There is no floor on the
`python` arm's completion rate. Adding one changes the pre-committed rule, so it
is left to the owner to decide before the real run. Until then the script prints
both arms' absolute completion rates on the line just above the verdict, so a
pass is never read without them.

If L3 does not pass, it is not published and D-9 is not relaxed. The result is
recorded whatever it is. Answer accuracy (`correct`, expected answer contained in
the output) is printed as a secondary metric and does not enter the rule.

## How to run

```bash
LLM_API_KEY=... LLM_BASE_URL=... \
  uv run python examples/bench_rlm_repl_backends.py g2 \
  --provider openai_compat --model <model-id> \
  --out examples/g2/results-<date>-<model-id>.jsonl
```

`--provider azure` uses `AzureOpenAIAdapter` and its environment variables.
The registered real run (2026-12-10 amendment) uses the Claude API. `anthropic`
is not a project dependency, so add it for the run:

```bash
uv run --with anthropic python examples/bench_rlm_repl_backends.py g2 \
  --provider anthropic --model claude-opus-5-5 \
  --out examples/g2/results-<date>-claude-opus-5-5.jsonl
```

Without the package the harness refuses to start (exit 3). To check the real
provider end to end without touching the registered queries, run one query of
your own on both arms; it prints tokens and seconds per arm and never a verdict
(exit 0 when every call succeeded, 2 otherwise; `--out` is refused):

```bash
uv run --with anthropic python examples/bench_rlm_repl_backends.py g2 \
  --provider anthropic --model claude-opus-5-5 --smoke-query "<your question>"
```

The script prints one line per run, both arms' metrics, the result of (a) and (b) and
the verdict. Check the harness without a model:

```bash
uv run python examples/bench_rlm_repl_backends.py g2 --fake --fake-sandbox-every 10
```

## Result

Run on 2026-12-10 at commit `9461879`, cache off, one model for both arms:

```bash
uv run --with anthropic python examples/bench_rlm_repl_backends.py g2 \
  --provider anthropic --model claude-opus-5-5 \
  --out examples/g2/results-2026-12-10-claude-opus-5-5.jsonl
```

| Arm | Runs | Completed | Correct | Cells | Sandbox-error cells | Raised | Failed calls | Tokens |
|---|---|---|---|---|---|---|---|---|
| python | 54 | 54 (100.0 %) | 54 | 178 | 0 | 0 | 0 | 944,589 |
| monty | 54 | 54 (100.0 %) | 54 | 189 | 0 | 0 | 0 | 1,113,259 |

All eight validity statements were proven. Condition (a): 0 of 189 Monty cells had
a sandbox error (0.0 %, limit 10 %). Condition (b): the completion drop is 0.0
points (limit 10). **Verdict: L3 passes G2** (exit code 0).

The raw records are in `results-2026-12-10-claude-opus-5-5.jsonl` (one line per
run) and the full script output is in `results-2026-12-10-claude-opus-5-5.txt`.

Limits of this result:

- Both arms completed every query, so the sample does not separate the backends
  for this model. A weaker model can give a different result.
- The records count only the cell errors that match the registered classifier.
  Other Monty cell errors, such as a `TypeError`, are not recorded. They can show
  only as a lower completion rate, and completion was 100 %.
- Monty used 11 more cells and 17.9 % more tokens than `python`.
- This is one run of one model over a fictional corpus of 18 documents.
