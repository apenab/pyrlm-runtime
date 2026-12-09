# G2 pre-registration: python vs monty REPL backends

Gate G2 of RFC-0001 (`docs/MCP-SERVER-RFC.md`, section 10) decides whether the
`rlm_run` MCP tool (layer L3, PR-C) ships. L3 runs `RLM.run` on the Monty sandbox
only. This file fixes the hypothesis, the sample, the classifier and the decision
rule **before any run**. Registered on 2026-12-09 and amended the same day
(validity rule, classifier note, pinned prompt supplement), both before any run
with a real model.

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
- **Frozen files** (`tests/test_bench_g2.py` fails if they change without this
  file changing too):

  | File | sha256 |
  |---|---|
  | `queries.json` | `c2312a729729e55de134ff65996802b68f263da085f1ef3267f63ff15ae64950` |
  | `corpus.json` | `d89251ef5069beafca4592f852e482eeb2fe51b851d6f67db350ee0b3e45f429` |
  | `MONTY_SYSTEM_PROMPT_SUPPLEMENT` (UTF-8 text, `pyrlm_runtime.prompts`) | `90d3057b8c9a4f2280fbd65e4d3b52a0692e85a351d45e18d50b8fc13b7f170a` |

  The supplement is pinned because it is part of what the monty arm is shown.

- **Pairing:** every query runs once on each backend. The arm that runs first
  alternates by query, so provider drift does not favour one arm.

## Fixed settings (both arms)

| Setting | Value |
|---|---|
| Model | One model for both arms, recorded per run in the output (`model`) |
| `Policy` | `max_steps=15`, `max_subcalls=40` |
| `monty_limits` | `MontyLimits(max_duration_secs=120.0)` (the server's `RLM_CELL_TIMEOUT_S`); ignored by `python` |
| Cache | Off: a cache that never hits (`NoCache`); any `cache_hit` step invalidates the run |
| Everything else | `RLM` defaults (conversation history on, no recursion, temperature 0) |

The constants live in `examples/bench_rlm_repl_backends.py` (`G2_*`).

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

The outcome is one of `pass`, `fail` or `invalid`. The run is **invalid**, the
rule is not evaluated and there is no decision, when any of these holds:

- a pre-registered query did not run exactly once on each arm, or there are
  fewer than 50 queries;
- **any run raised** (an API error, a timeout, a crash). The report also says
  how many queries ran on both arms without raising. A crashed run has no cells,
  so without this rule a run where every call fails would score 0/0 sandbox
  errors and pass;
- either arm executed **no cells** at all;
- any step was a cache hit, or the arms used different models.

An invalid run is fixed and rerun from scratch; it is never patched by rerunning
only the failed queries. The script exits with 0 for `pass`, 1 for `fail` and 2
for `invalid`.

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

`--provider azure` uses `AzureOpenAIAdapter` and its environment variables. The
script prints one line per run, both arms' metrics, the result of (a) and (b) and
the verdict. Check the harness without a model:

```bash
uv run python examples/bench_rlm_repl_backends.py g2 --fake --fake-sandbox-every 10
```

## Result

Pending. Record the command, model id, date, both arms' metrics and the verdict
here and in `docs/MCP-SERVER-RFC.md` (G2).
