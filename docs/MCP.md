# MCP server

`pyrlm_runtime.mcp_server` publishes the library's retrieval as tools of an
[MCP](https://modelcontextprotocol.io) server. Any MCP client (Claude Code,
Claude Desktop, Cursor, kagent, your own agent) can then search and read your
index without writing Python.

The server publishes the retrieval tools `search`, `get_document` and
`get_pages`, which call no LLM. When you also configure an LLM, it publishes
`deep_search`, which rewrites the query and reranks the results with that LLM.
When you turn them on, it also publishes `rlm_run`, `rlm_run_status` and
`rlm_run_cancel`, which hand a question to a Recursive Language Model agent
that runs in its own process (see [`rlm_run`](#rlm_run-rlm_run_status-rlm_run_cancel)).
The design is in [RFC-0001](MCP-SERVER-RFC.md).

## Install

```bash
pip install "pyrlm-runtime[mcp]"                 # custom retriever
pip install "pyrlm-runtime[mcp,elasticsearch]"   # built-in Elasticsearch retriever
```

The major version of the Elasticsearch client must match the cluster's. The
`elasticsearch` extra (`elasticsearch[async]>=8.0`) installs the latest
client, 9.x, and an 8.x cluster rejects its requests with HTTP 400
(`BadRequestError(400, 'None')`). For an 8.x cluster, pin the client:

```bash
pip install "pyrlm-runtime[mcp,elasticsearch]" "elasticsearch[async]>=8,<9"
```

Importing `pyrlm_runtime` does not import the server or the `mcp` package.
Importing `pyrlm_runtime.mcp_server` without the extra raises an `ImportError`
that names the install command.

## Run

The command is `pyrlm-mcp`, or `python -m pyrlm_runtime.mcp_server`. It reads
its configuration from `PYRLM_MCP_*` environment variables. It does not load a
`.env` file unless you pass `--env-file PATH`.

### stdio (default)

The client starts the server as a subprocess and talks to it over stdin and
stdout. Register it in Claude Code:

```bash
claude mcp add pyrlm \
  -e PYRLM_MCP_ES_HOST=https://my-cluster:9200 \
  -e PYRLM_MCP_ES_INDEX=docs \
  -e PYRLM_MCP_ES_API_KEY=... \
  -- pyrlm-mcp
```

Clients that take a JSON configuration use the same command and environment:

```json
{
  "mcpServers": {
    "pyrlm": {
      "command": "pyrlm-mcp",
      "env": {
        "PYRLM_MCP_ES_HOST": "https://my-cluster:9200",
        "PYRLM_MCP_ES_INDEX": "docs",
        "PYRLM_MCP_ES_API_KEY": "..."
      }
    }
  }
}
```

### Streamable HTTP

Set `PYRLM_MCP_TRANSPORT=streamable-http`. The server listens on
`PYRLM_MCP_HOST:PYRLM_MCP_PORT` (default `127.0.0.1:8000`), serves MCP at
`/mcp` and answers `GET /health` with `{"status": "ok"}`.

```bash
PYRLM_MCP_TRANSPORT=streamable-http \
PYRLM_MCP_BEARER_TOKEN=change-me \
PYRLM_MCP_ES_HOST=https://my-cluster:9200 PYRLM_MCP_ES_INDEX=docs \
pyrlm-mcp
```

Clients send `Authorization: Bearer change-me`. To serve on a non-loopback
address, read [Security](#security) first: the server refuses to start without
a token and a Host allowlist.

An HTTP client's read timeout must be longer than the longest a tool call
waits before it answers. With the defaults that is:

- above 25 s for the `rlm_run` tools: `rlm_run` waits `RLM_SYNC_WAIT_S`
  (20 s) before it returns a `run_id`, and `rlm_run_status` waits up to
  `RLM_STATUS_MAX_WAIT_S` (25 s);
- above 150 s for `deep_search`: `DEEP_SEARCH_TIMEOUT_S` (90 s) plus
  `LLM_CALL_TIMEOUT_S` (60 s), see [`deep_search`](#deep_search).

A shorter read timeout fails the call before the result arrives. httpx's
default of 5 s, for example, times out every `rlm_run` that does not finish
within 5 s. Raise the client's read timeout, or lower `RLM_SYNC_WAIT_S` and
`RLM_STATUS_MAX_WAIT_S` below it.

### Try it without Elasticsearch

[`examples/mcp_server_demo.py`](../examples/mcp_server_demo.py) starts the
server as a subprocess with an in-memory retriever, connects a real MCP client,
lists the tools and calls each one:

```bash
uv run python examples/mcp_server_demo.py stdio
uv run python examples/mcp_server_demo.py http
```

## Configuration

Every variable has the prefix `PYRLM_MCP_`. Lists are comma-separated. A list
set to an empty value is an empty list, which differs from leaving it unset.

| Variable | Default | Meaning |
|---|---|---|
| `TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
| `HOST` | `127.0.0.1` | HTTP bind address |
| `PORT` | `8000` | HTTP port |
| `ALLOWED_HOSTS` | none | Extra `Host` header values to accept, such as `mcp.example.com` or `mcp.example.com:*`. Required on a non-loopback host |
| `ALLOWED_ORIGINS` | none | Extra `Origin` header values to accept |
| `BEARER_TOKEN` | none | Token clients must send. Secret |
| `ALLOW_UNAUTHENTICATED` | `0` | `1` lets a non-loopback server start without a token, for a gateway that authenticates clients |
| `LOG_LEVEL` | `INFO` | Log level. All logs, including uvicorn's access log, go to stderr. Access lines omit the query string |
| `NAME` | `pyrlm-runtime` | Server name reported to clients |
| `ES_HOST`, `ES_INDEX` | none | Elasticsearch cluster URL and index. Setting `ES_HOST` selects the built-in retriever |
| `ES_API_KEY` | none | Elasticsearch API key. Secret |
| `ES_CONTENT_FIELD`, `ES_VECTOR_FIELD` | `content`, `embedding` | Index field names |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_BASE_URL` | `openai`, none, OpenAI | Query embeddings for `semantic` and `hybrid`. The OpenAI provider reads `OPENAI_API_KEY` |
| `RETRIEVER_FACTORY` | none | `pkg.module:callable` that returns a `RetrieverProtocol` object. Called once, with no arguments. Exclusive with `ES_HOST` |
| `SEARCH_MODES` | `hybrid,lexical,semantic` | Modes `search`, `deep_search` and the agent of `rlm_run` accept. The first is the default for `search` and `deep_search`; the `rlm_run` agent has no default mode. With `ES_HOST` and no `EMBEDDING_MODEL`, the default is `lexical` only |
| `MAX_TOP_K` | `50` | Upper bound for `top_k` |
| `MAX_PREVIEW_CHARS` | `1000` | Per-hit `preview` length, whatever the retriever supplies |
| `MAX_CONTENT_CHARS` | `4000` | Per-hit `content` length with `include_content=true` |
| `MAX_DOCUMENT_CHARS` | `20000` | Slice length of `get_document`, and per-page length of `get_pages` |
| `MAX_RESPONSE_CHARS` | `60000` | Size cap of one response. `search` and `get_pages` drop items from the tail; `get_document` leaves out metadata |
| `MAX_PAGES` | `20` | Pages per `get_pages` call |
| `METADATA_DENYLIST` | none | Metadata fields removed from every result and refused as filter keys. A dotted entry such as `owner.tax_id` removes a nested field |
| `FILTERABLE_FIELDS` | unset: any key | The only keys `filters` accepts. Set but empty: no key |
| `BASE_FILTERS` | none | JSON object merged into every search. The server's value wins on a shared key |

### LLM and `deep_search`

Without an LLM, `deep_search` is not published and nothing else changes.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `openai_compat` when `LLM_MODEL` is set | `openai_compat`: any OpenAI-compatible chat completions endpoint |
| `LLM_MODEL` | none | Model id. Required with `LLM_PROVIDER` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Endpoint base URL |
| `LLM_API_KEY` | none | API key, sent only to `LLM_BASE_URL`. Secret |
| `LLM_CALL_TIMEOUT_S` | `60` | Time limit of one LLM call. `openai_compat` makes one attempt per call, with no retries |
| `ADAPTER_FACTORY` | none | `pkg.module:callable` that returns a `ModelAdapter`, for any other provider (Azure OpenAI included). Called once, with no arguments. Exclusive with `LLM_PROVIDER`. The adapter owns its retries and timeouts |
| `DEEP_SEARCH_DEFAULT_EFFORT` | `low` | Effort when the client names none |
| `DEEP_SEARCH_MAX_EFFORT` | `medium` | Highest effort a client gets. A higher request runs at this level |
| `DEEP_SEARCH_TIMEOUT_S` | `90` | After this time the pipeline starts no new LLM call and returns what it has (see [`deep_search`](#deep_search)) |
| `MAX_CONCURRENT_DEEP_SEARCH` | `4` | `deep_search` calls that run at once in this process. One more is refused with "server busy", not queued |
| `REWRITE_PROMPT_FILE` | built-in prompt | File with the rewrite system prompt. `{n}` in it becomes the number of rewrites. Read once, at start-up |
| `CACHE_DIR` | unset: no cache | Directory for a file cache of rewrite and rerank answers. A repeated query with the same pool costs no LLM call |

The server reads no other secret. The built-in retriever and the embedding
provider still read the credentials they already read, such as
`OPENAI_API_KEY` and Google application default credentials.

The LLM settings are read only with the `PYRLM_MCP_` prefix. The server ignores
the unprefixed `LLM_API_KEY`, `OPENAI_API_KEY`, `LLM_BASE_URL` and
`OPENAI_BASE_URL` that `OpenAICompatAdapter` reads, so a key already in the
environment for another tool is never sent to the host `LLM_BASE_URL` names.

The command line builds the retriever and the LLM adapter at start-up. A
missing `elasticsearch` package, a factory that does not load, an unreadable
`REWRITE_PROMPT_FILE` or an invalid variable stops the process with exit code 2
and a message on stderr.

The `vertex_ai` adapter is not offered as a provider: its timeout relies on a
signal, which does not fire in the worker threads that run `deep_search`.

### `rlm_run`

The `rlm_run` tools are experimental. They have been verified with a real
model only on macOS, on a small corpus, with one client at a time and with
lexical search only; follow-ups are tracked in
[issue 55](https://github.com/apenab/pyrlm-runtime/issues/55).

The `rlm_run` tools are off by default. Set `RLM_RUN=1` to publish them. Each
run starts a worker process that builds its own `RLM` from the configuration,
so the server must be able to rebuild everything the run needs from variables:
either `RLM_FACTORY`, or an LLM (`LLM_MODEL` or `ADAPTER_FACTORY`) plus, when
the server has a retriever, `ES_HOST` or `RETRIEVER_FACTORY`. A retriever or
adapter passed to `build_server` as a live object cannot reach the worker. With
`RLM_RUN=1` the server refuses to start when the configuration cannot rebuild
it. When the configuration can (`RLM_FACTORY`, `LLM_MODEL` or `ADAPTER_FACTORY`,
and `ES_HOST` or `RETRIEVER_FACTORY`, are set as well), the server starts and runs use the object built from the configuration, not the
live one.

| Variable | Default | Meaning |
|---|---|---|
| `RLM_RUN` | `0` | `1` publishes `rlm_run`, `rlm_run_status` and `rlm_run_cancel` |
| `RLM_FACTORY` | none | `pkg.module:callable` that returns an `RLM`. Called with no arguments, once per run, in the worker. Requires `RLM_RUN=1`. Without it the worker builds `RLM(adapter=..., retriever=..., repl_backend=REPL_BACKEND)` from the LLM and retriever variables |
| `REPL_BACKEND` | `monty` | REPL of runs built from variables: `monty` or `python` |
| `ALLOW_UNSAFE_PYTHON_REPL` | `0` | `1` allows the `python` REPL, for `REPL_BACKEND` and for an `RLM_FACTORY` RLM. Without it `REPL_BACKEND=python` stops the server at start-up, and a factory RLM with `repl_backend="python"` fails its run |
| `RLM_MAX_STEPS` | `12` | Upper bound for `max_steps`, the root steps of a run |
| `RLM_MAX_SUBCALLS` | `50` | Subcalls a run may make |
| `RLM_MAX_TOTAL_TOKENS` | `200000` | Upper bound for `max_total_tokens` |
| `RLM_PARALLEL_SUBCALLS` | `0` | `1` runs a run's batched subcalls in parallel threads |
| `RLM_TIMEOUT_S` | `300` | A run still going after this time is killed (`status: "timeout"`) |
| `RLM_CELL_TIMEOUT_S` | `120` | Wall-clock limit of one Monty cell, including the LLM and retrieval calls it makes. Replaces the limit of an `RLM_FACTORY` RLM |
| `RLM_SYNC_WAIT_S` | `20` | How long `rlm_run` waits for the answer before it returns a `run_id` |
| `RLM_STATUS_MAX_WAIT_S` | `25` | Upper bound for the `wait_s` of `rlm_run_status` |
| `RUN_LEASE_S` | `60` | A run that nobody polls for this long is killed (`status: "cancelled"`) |
| `RUN_TTL_S` | `600` | How long a finished run stays readable |
| `MAX_CONTEXT_CHARS` | `200000` | Longest `context` a client may send. A longer one is refused, not truncated |
| `MAX_QUERY_CHARS` | `10000` | Longest `query` a client may send to `rlm_run`. A longer one is refused |
| `MAX_CONCURRENT_RUNS` | `2` | Runs at once in this process. One more is refused with "server busy", not queued |

The worker reads the secrets it needs (`LLM_API_KEY`, `ES_API_KEY` and the
credentials the retriever reads) from the environment it inherits. The server
removes `BEARER_TOKEN` from that environment: a worker never needs it.

## Programmatic use

```python
from pyrlm_runtime.mcp_server import ServerConfig, build_asgi_app, build_server, run_server

config = ServerConfig(search_modes=("hybrid", "lexical"), metadata_denylist=("ssn",))
server = build_server(retriever=my_retriever, config=config, adapter=my_adapter)

run_server(server, config)                                   # stdio or HTTP, per config
app = build_asgi_app(server, config, bearer_token="change-me")  # ASGI app for your own server
```

`adapter` is any `ModelAdapter` and is optional: without it, `deep_search` is
not published. `build_adapter(config, secrets)` builds the one the environment
describes, or returns `None`.

`ServerConfig` holds no secret and serialises to JSON with
`config.model_dump_json()`. `ServerConfig.from_env()` and `Secrets.from_env()`
build the two objects from the environment.

`build_asgi_app` and `run_server` apply the security checks. Calling the SDK's
`server.run()` or `server.streamable_http_app()` directly skips them and is not
supported.

To mount the app inside another Starlette or FastAPI app, run the server's
session manager in your app's lifespan, as the MCP SDK documents for mounted
servers:

```python
import contextlib

from starlette.applications import Starlette
from starlette.routing import Mount

mcp_app = build_asgi_app(server, config, bearer_token=token)


@contextlib.asynccontextmanager
async def lifespan(app):
    async with server.session_manager.run():
        yield


app = Starlette(routes=[Mount("/rag", app=mcp_app)], lifespan=lifespan)
```

## Tools

The server publishes a tool only when it can serve it. `search` and
`get_document` need a retriever. `get_pages` also needs the retriever to have a
`get_pages` method, which `ElasticsearchRetriever` has. `deep_search` needs a
retriever and an LLM. The `rlm_run` tools need `RLM_RUN=1` (see
[Configuration](#rlm_run)); with them, a server without a retriever starts and
publishes only those three, and `rlm_run` then requires `context`. With nothing
to publish the server refuses to start. The server's `instructions` mention
only the published tools.

The annotations tell clients what they may auto-approve and retry:

| Tool | Read-only | Idempotent | Why |
|---|---|---|---|
| `search`, `get_document`, `get_pages` | yes | yes | Pure reads |
| `deep_search` | yes | no | Every call spends LLM tokens; a client should not retry it on its own |
| `rlm_run` | no | no | Starts a run on the server and is the most expensive tool |
| `rlm_run_status` | yes | yes | Clients call it repeatedly by design |
| `rlm_run_cancel` | no | yes | Changes a run; cancelling twice does no harm |

Every tool returns
structured content that matches its published output schema. Numeric arguments above a
limit are clamped, and the response reports the value used (for `rlm_run`, in
`progress.max_steps` and `progress.max_total_tokens`). A failure is a tool
error (`isError: true`), never an empty success.

### `search`

| Argument | Default | Meaning |
|---|---|---|
| `query` | required | Search text. Must not be blank |
| `mode` | first of `SEARCH_MODES` | `hybrid`, `lexical` or `semantic`. The tool's input schema lists only the modes in `SEARCH_MODES`; any other value is a tool error that names the offered modes |
| `top_k` | `10` | Hits to return, clamped to `[1, MAX_TOP_K]` |
| `filters` | none | Metadata filters, in the filter syntax of `RetrieverProtocol` |
| `include_content` | `false` | Add each hit's text, truncated to `MAX_CONTENT_CHARS` |

Returns `results` (each hit has `doc_id`, `logical_doc_id`, `page_num`,
`score`, `preview`, `content`, `content_truncated` and `metadata`), `mode`,
`top_k_applied` and `truncated`. `truncated` is true when hits were dropped from
the tail to fit `MAX_RESPONSE_CHARS`.

`doc_id` identifies one indexed unit, such as a page. `logical_doc_id`
identifies the document the unit belongs to.

### `get_document`

| Argument | Default | Meaning |
|---|---|---|
| `doc_id` | required | `doc_id` of a hit |
| `offset` | `0` | First character of the slice |
| `max_chars` | `MAX_DOCUMENT_CHARS` | Slice length, clamped to `[1, MAX_DOCUMENT_CHARS]` |

Returns `content`, `offset`, `max_chars_applied`, `next_offset`, `total_chars`,
`metadata` and `truncated`. When `next_offset` is not null, call again with
that offset to read the rest. When the unit's metadata would push the response
past `MAX_RESPONSE_CHARS`, the metadata is left out and `truncated` is true; the
text is always returned. An unknown id is a tool error.

### `get_pages`

| Argument | Default | Meaning |
|---|---|---|
| `logical_doc_id` | required | `logical_doc_id` of a hit. A hit's `doc_id` finds nothing |
| `pages` | required | Page numbers to read, at most `MAX_PAGES` of them. Pages count from 1; a number below 1 or above 1,000,000 is a tool error |
| `radius` | `0` | Neighbouring pages to add on each side, clamped to `[0, MAX_PAGES]` |

Returns `pages` (each with `doc_id`, `page_num`, `content`,
`content_truncated` and `metadata`), `radius_applied`, `max_pages_applied` and
`truncated`. When no page matches, the tool error reminds the client to pass the
`logical_doc_id`.

### `deep_search`

Higher-recall search for queries that `search` answers with the right words
but the wrong meaning. It asks the LLM for rewrites of the query, searches the
original query and each rewrite in parallel, merges the hits without
duplicates, and reranks the merged pool against the original query with
`ListwiseReranker`. The original query is searched first, so cutting the pool
never drops its hits.

| Argument | Default | Meaning |
|---|---|---|
| `query` | required | Search text. Must not be blank |
| `top_k` | `10` | Hits to return, clamped to `[1, MAX_TOP_K]` |
| `effort` | `DEEP_SEARCH_DEFAULT_EFFORT` | `low`, `medium` or `high`, capped at `DEEP_SEARCH_MAX_EFFORT` |
| `mode` | first of `SEARCH_MODES` | As for `search` |
| `filters` | none | As for `search`. `BASE_FILTERS` applies to every search of the fan-out |
| `include_content` | `false` | As for `search` |

Effort sets the work the server pays for:

| `effort` | Rewrites | Hits per search | Pool cut to | LLM calls |
|---|---|---|---|---|
| `low` | 0 | 50 | 50 | up to 4 (rerank only) |
| `medium` | 5 | 25 | 150 | up to 1 + 14 |
| `high` | 10 | 50 | 400 | up to 1 + 39 |

The rerank makes one LLM call per window of 20 candidates, with a stride of
10, so a smaller pool costs fewer calls. The hits per search are set by this
table, not clamped by `MAX_TOP_K`.

The result has the fields of `search`, plus `diagnostics`:

| Field | Meaning |
|---|---|
| `rewrites` | Rewrites searched after the original query |
| `pool_size` | Distinct candidates the reranker saw |
| `llm_calls` | LLM calls made. Cache hits do not count |
| `elapsed_s` | Time the pipeline took |
| `effort_applied` | Effort after the default and the maximum were applied |
| `degraded` | `null`, `rewrite_failed` or `rerank_failed` |

`deep_search` degrades instead of failing once it has spent LLM calls:

- `rewrite_failed`: the LLM failed or returned no usable rewrite. The call
  continues with the original query alone, searched as at `low`.
- `rerank_failed`: a rerank call failed, or `DEEP_SEARCH_TIMEOUT_S` passed. The
  results are the merged pool in retrieval order: the original query's hits
  first, then each rewrite's new hits.

**Time and concurrency.** After `DEEP_SEARCH_TIMEOUT_S` the pipeline starts no
new LLM call, so it returns at most one LLM call later, which
`LLM_CALL_TIMEOUT_S` bounds. A call still running after
`DEEP_SEARCH_TIMEOUT_S + LLM_CALL_TIMEOUT_S` gets a tool error; that takes a
slow retriever or an `ADAPTER_FACTORY` adapter that ignores its own timeout.

That sum is the longest a caller waits for one `deep_search` call: 150 s with
the defaults (90 s + 60 s). This holds for every caller, including an agent
that calls `deep_search` from inside its own tool loop or from a nested
call. A caller whose own timeout is shorter, such as a client with a 30 s
limit per tool call, gives up first. Set its timeout above the sum, or lower
`DEEP_SEARCH_TIMEOUT_S` and `LLM_CALL_TIMEOUT_S` below it. When
`MAX_CONCURRENT_DEEP_SEARCH` calls are running, another one gets a "server
busy" tool error at once. When a call is cancelled, for example by the
client, the pipeline stops before its next LLM call; its slot comes back when
the LLM call in progress ends.

### `rlm_run`, `rlm_run_status`, `rlm_run_cancel`

`rlm_run` hands a question to a Recursive Language Model agent. The agent
searches and reads the index, or the `context` you send, by writing code that
runs in a sandbox, and returns a final answer. Use it for questions that need
many documents, aggregation, comparison or several reasoning hops. It is the
most expensive tool.

A run can take minutes, longer than most clients wait for one tool call. So
`rlm_run` waits up to `RLM_SYNC_WAIT_S` (20 s). If the run finishes in that
time, the result holds the answer. If not, the result has `status: "running"`
and a `run_id`, and the client calls `rlm_run_status` until the status is no
longer `running`. Every running result also carries `next_action`, the exact
call to make next, so a client model that skims the tool description still
sees it.

`rlm_run`:

| Argument | Default | Meaning |
|---|---|---|
| `query` | required | The question. Must not be blank. Refused when longer than `MAX_QUERY_CHARS` |
| `context` | none | Text the agent works on, instead of or besides the index. Refused when longer than `MAX_CONTEXT_CHARS`. Required when the server has no retriever: its published schema then marks `context` required and the description says why |
| `max_steps` | `RLM_MAX_STEPS` | Root steps, clamped to `[1, RLM_MAX_STEPS]` |
| `max_total_tokens` | `RLM_MAX_TOTAL_TOKENS` | Token budget, clamped to `[1, RLM_MAX_TOTAL_TOKENS]` |

`rlm_run_status(run_id, wait_s=20, include_trace=false)` waits up to `wait_s`
seconds (clamped to `RLM_STATUS_MAX_WAIT_S`) for the run to finish, then
returns its state. It returns as soon as the run finishes. The wait holds no
server thread. `include_trace=true` adds the last 50 steps.

`rlm_run_cancel(run_id)` kills the run and returns its final state. Cancelling
a finished run returns its state unchanged.

All three return the same result:

| Field | Meaning |
|---|---|
| `run_id` | Handle of the run |
| `status` | See below |
| `answer` | Final answer, or `null` while running or when the run produced none |
| `progress` | `root_steps`, `max_steps`, `subcalls`, `tokens_used`, `max_total_tokens`, `elapsed_s`. `subcalls` counts recursive subcalls too, as `RLM_MAX_SUBCALLS` does. Only root steps count against `max_steps`, and the summary call a run makes when it reaches `max_steps` does not count; `tokens_used` counts each model call once. `max_steps` and `max_total_tokens` are the values after clamping |
| `documents_read` | Ids the agent read by id (`es_get`, `es_get_pages` and the like) and found, in order, at most 50. An id longer than 512 characters is left out. Search hits it only looked at are not listed |
| `trace` | With `include_trace=true`: `step_id`, `kind`, `depth`, `code`, `output`, `error` (each cut to 500 characters), `tokens`, `elapsed_s` |
| `next_action` | While running: the call to make next. Otherwise `null` |
| `error` | Why a run failed, timed out or was cancelled, at most 2,000 characters. Otherwise `null` |
| `truncated` | `true` when the oldest trace steps, then the last `documents_read` ids, then the end of the answer, were dropped so the response fits `MAX_RESPONSE_CHARS`. This holds when the cap leaves room for the fields that are never cut (run id, status, progress, `next_action`, an error of up to 2,000 characters): about 2,400 characters or more. The default cap is far above that |

| `status` | Meaning | Tool error |
|---|---|---|
| `running` | Still going | no |
| `completed` | Final answer | no |
| `no_answer` | The agent finished without finding an answer | no |
| `max_steps` | Stopped at `max_steps`; `answer` is a best effort | no |
| `budget_exceeded` | Stopped at the token budget; `answer` is a best effort | no |
| `loop_collapsed` | Stopped because it kept repeating itself | yes |
| `timeout` | Killed at `RLM_TIMEOUT_S` | yes |
| `cancelled` | Killed by `rlm_run_cancel`, by an expired lease, because the client went away before it got the `run_id`, or because the server shut down | yes |
| `failed` | The worker could not build the run, raised, or died | yes |

A tool error result (`isError: true`) carries the same structured body, so the
client still sees the progress and the reason.

**Lease.** A run lives while someone polls it. When nobody calls
`rlm_run_status` for `RUN_LEASE_S` (60 s), the server kills it. A status call
that is waiting holds the lease. If the client goes away while `rlm_run` is
still waiting, before it gets the `run_id`, the server kills the run at once,
because nobody could ever ask for it.

**`run_id` is the only key.** The server has no notion of who started a run.
Whoever has the `run_id` can read and cancel the run, so share it like a
secret; anyone who shares the bearer token can use a `run_id` they obtain. The
server makes it with `secrets.token_urlsafe(32)` and never writes it to a log.
An unknown `run_id` and an expired one give the same error.

**How a run runs.** Each run is a separate Python process
(`python -m pyrlm_runtime.mcp_server._run_worker`), started with
`subprocess.Popen`, not `multiprocessing`. The server sends the configuration
and the request as one JSON line on the worker's stdin and reads JSON lines of
progress from its stdout. A timeout or a cancel kills the worker's whole
process group at once (`SIGKILL`), even in the middle of an LLM call or a
runaway regular expression; a thread could not be stopped that way. Processes
the worker started die with it, unless they moved to a session or a process
group of their own.
A run ends as soon as its result line arrives: the server then kills what is
left of the group, so a lingering thread or child cannot hold the answer back.
A run also ends when the worker exits, even when an escaped child keeps the
worker's output pipe open: when the server sees the worker exit, it reads what
is in the pipe at that moment and stops, so an escaped child cannot keep a run
running. It cannot tell who wrote those bytes, so code that runs inside the
worker as ordinary Python (a factory's `repl_extensions` or `doc_tools`, or the
unsafe `python` REPL) can forge a result line, for example from a child that
writes as the worker dies. Agent code in Monty cannot start processes or write
to the pipe. A worker line longer than the
response cap allows ends the run as `failed`. The worker:

- moves its JSON channel to a private file descriptor first and points its
  stdout at stderr, so nothing it prints reaches the channel or the MCP stream;
- logs at WARNING to the server's stderr, so the answer and the documents do
  not land in the log;
- kills itself when the server's end of its stdin closes, so a server that dies
  (out of memory, `SIGKILL`) leaves no run spending tokens;
- builds the `RLM` from the configuration or `RLM_FACTORY`, then overrides
  what the server owns: the step, subcall and token budgets, the Monty cell
  limit, `parallel_subcalls`, the cache (a fresh directory per run, created
  and deleted by the server), the event listener, the adapters and the
  retriever (see below);
- refuses a `python` REPL unless `ALLOW_UNSAFE_PYTHON_REPL=1`.

The server process itself never runs a REPL.

**What the agent can reach.** Inside a run, the agent's `es_*` functions go
through the same rules as the server's tools:

- `es_search`, `es_vector_search` and `es_hybrid_search` (and the helpers built
  on them) run only in modes listed in `SEARCH_MODES`, get `BASE_FILTERS` and
  `MAX_TOP_K`, and have their filter keys checked against `METADATA_DENYLIST`,
  `FILTERABLE_FIELDS` and the `*` rule. A refused search raises an error the
  agent can read. `es_search` runs in `lexical` mode, `es_vector_search` in
  `semantic`, and `es_hybrid_search`, `es_hybrid_doc_search` and
  `es_hybrid_search_in_doc` in `hybrid`. When `SEARCH_MODES` leaves a mode
  out, the server appends a short note to the agent's system prompt that
  names the modes on offer, the functions to search with and the ones that
  raise, so the agent does not spend its first cell on a hybrid search that
  the library's prompt recommends. With every mode on, the prompt is the
  library's own. Note that `es_hybrid_search_in_doc` filters on `doc_id`, so
  with `FILTERABLE_FIELDS` set it works only when that list names `doc_id`.
- Every hit and every read by id (`es_get`, `es_get_pages` and the like) has
  the `METADATA_DENYLIST` fields removed.
- Page reads follow the `get_pages` limits: `radius` and `max_pages` are
  clamped to `MAX_PAGES`, and a list of more than `MAX_PAGES` pages is refused.
  A logical-document read returns at most 2,000 pages and a listing at most
  10,000 ids.
- Listing and reads by id are **not** scoped by `BASE_FILTERS`, as for
  `get_document` and `get_pages`: `es_list_logical_doc_ids` lists every logical
  document in the index, and `es_get` reads any id.
- A failure of the retriever or of the LLM inside a cell reaches the agent,
  and so the trace and the answer, only as its type and a generic message,
  such as `the retrieval backend failed (ConnectionError)`; the detail goes to
  the server log. An unknown id still raises `KeyError`. Errors in the agent's
  own code stay readable to the agent.
- `repl_extensions` and `doc_tools` of an `RLM_FACTORY` RLM are operator code:
  the server neither scopes nor sanitizes them.

### Retriever contract

A custom retriever implements `RetrieverProtocol`. Search hits are dicts with
`doc_id`, `content`, `preview`, `score` and `metadata`, plus optional
`logical_doc_id` and `page_num`. `get` raises `KeyError` (or any `LookupError`)
for an unknown id, so the server can report "not found" instead of a backend
failure. `get_pages(logical_doc_id, *, pages, radius, max_pages)` is optional.

## Security

**Network exposure.** The default transport is stdio, which opens no port. Over
HTTP on a loopback host (`127.0.0.1`, `::1`, `localhost`) the server accepts
only loopback `Host` and `Origin` headers. On any other host, including
`0.0.0.0`, `::` and hostnames, the server refuses to start unless
`BEARER_TOKEN` is set (or `ALLOW_UNAUTHENTICATED=1`) and `ALLOWED_HOSTS` lists
the Host values clients use. Requests with another Host get HTTP 421. A server
bound to loopback behind a reverse proxy is exposed too: when `ALLOWED_HOSTS`
names a non-loopback host, the server also requires `BEARER_TOKEN` or
`ALLOW_UNAUTHENTICATED=1`.

**Bearer token.** The scheme is case-insensitive and the token is compared in
constant time. A request without it
gets HTTP 401 with `WWW-Authenticate: Bearer`. `/health` needs no token.
`/.well-known/*` answers 404, so OAuth-capable clients do not start an OAuth
flow. The token is a single shared secret. For OAuth, per-user identity, rate
limits or quotas, put a gateway in front of the server.

**What clients can read.** Search hits carry a preview by default; full text
needs `include_content=true` and is truncated. Previews are capped at
`MAX_PREVIEW_CHARS` whatever the retriever returns. Every response stays
within `MAX_RESPONSE_CHARS`, provided `MAX_DOCUMENT_CHARS` is below it (the
defaults are), because `get_document` always returns the text slice. An
`rlm_run` result drops its oldest trace steps, then its last `documents_read`
ids, then cuts its answer, to fit, and says so in `truncated`. `METADATA_DENYLIST` removes fields from
results and refuses them as filter keys, because a filter on a hidden field
reveals its value through which hits come back. A denied field's subfields
(such as Elasticsearch's `ssn.keyword`) and its parent object are refused as
well. A filter key that contains `*` is always refused: Elasticsearch expands
`*` in a field name (an `exists` filter on `ss*` matches `ssn`), so one key
could reach a denied field. `FILTERABLE_FIELDS` narrows the filter keys
further.

**`BASE_FILTERS` is not an access boundary.** It scopes every search, but reads
by id (`get_document`, `get_pages`, and inside a run `es_get`, `es_get_pages`
and `es_list_logical_doc_ids`) skip it. To separate tenants, use an
Elasticsearch API key with document-level security, or one index per tenant.

**Error messages.** A backend failure reaches the client as the exception type
only, such as `the retrieval backend failed (ConnectionError)`. The full error,
which can name hosts or indexes, goes to the server log on stderr. A failed
LLM call in `deep_search` reaches the client only as the `degraded` field; its
error goes to the server log. In `rlm_run`, retriever and LLM failures reach
the agent, the trace and the `error` field as the type and a generic message.

**LLM cost.** Every `deep_search` call spends the server's LLM tokens. The
server caps it with `DEEP_SEARCH_MAX_EFFORT`, `MAX_CONCURRENT_DEEP_SEARCH` and
`DEEP_SEARCH_TIMEOUT_S`. These limits are per process and per call; they are
not a quota per client. Per-client quotas belong in a gateway.

**Secrets.** `BEARER_TOKEN`, `ES_API_KEY` and the LLM API key live in
`Secrets`, never in `ServerConfig`, so the configuration can be logged and
shared without them.

**Untrusted text.** Previews and content come from your documents. A document
can contain text written to steer the client's model. The server cannot remove
it. The server instructions tell clients to treat returned text as data, and
the integrator must account for this risk, for example when the client agent
also holds tools that change systems.

**Code from documents.** Indexed documents are untrusted input. Through
`rlm_run`, a document can steer the agent into writing code. That code runs in
Monty, a sandbox interpreter, inside a separate process that a timeout
kills. Monty has no file, environment or network access: `open` is not
defined, `os.getenv` and `os.environ` raise, and `socket`, `subprocess`,
`json` and `re` cannot be imported. `import os`, `import sys` and
`import pathlib` do succeed, as stubs. Monty does not protect what the server
puts into the sandbox: the host functions (`es_*`, `llm_query`, and an
`RLM_FACTORY` RLM's `repl_extensions` and `doc_tools`) run as ordinary Python
in the worker, with arguments the agent chooses. The process isolates
resources (CPU, memory, hangs), not privileges: it runs as the server's user
with the server's environment, less `BEARER_TOKEN`. The `python` REPL is `exec()` with a whitelist, not a security
boundary, which is why it needs `ALLOW_UNSAFE_PYTHON_REPL=1`. Whenever
`ALLOW_UNSAFE_PYTHON_REPL=1` is set and `rlm_run` is published, the server logs
a warning at start-up: with `REPL_BACKEND=python`, and also with an
`RLM_FACTORY` and the Monty backend, because the factory's RLM may still use
the python REPL. See
[SECURITY-MONTY.md](SECURITY-MONTY.md).

**Run cost.** Each run stops once it has spent `RLM_MAX_TOTAL_TOKENS` of the
server's tokens. The budget is checked after each model call, so the call that
crosses it still completes and a run can end somewhat above the budget. A run
holds a slot for up to `RLM_TIMEOUT_S`. The server caps runs with
these limits, `MAX_CONCURRENT_RUNS` and the lease. As for `deep_search`, these
are limits per process, not quotas per client.

**Configuration is trusted.** `RETRIEVER_FACTORY`, `ADAPTER_FACTORY` and `RLM_FACTORY` import
and run the code they name, and `REWRITE_PROMPT_FILE` is sent to the LLM as
the system prompt. Treat the server's environment like code, for example when it comes from
a Kubernetes ConfigMap.

**stdout belongs to the protocol.** On stdio, a stray byte on stdout corrupts
the MCP stream. `pyrlm-mcp` guarantees that only protocol messages reach the
real stdout, for the whole life of the process. Before it builds the retriever,
it moves the protocol to private file descriptors that child processes do not
inherit. It then points file descriptor 1 at stderr and file descriptor 0 at
the null device. Output from `print`, `sys.stdout.write`, `os.write(1, ...)`, C
extensions and child processes therefore goes to stderr, whether it happens
while the retriever module is imported, while it is built, during a tool call
or in `close()`. Stray reads from stdin see end of file. The guarantee does not
cover output written before the command starts, such as by `sitecustomize`.
Programmatic `run_server` gives the same guarantee from the moment it is
called. Call `pyrlm_runtime.mcp_server.stdio.claim_stdio()` first to cover
start-up as well. The server does not expose `embedding_ssl_verify`, which
patches `requests` for the whole process.

## Limitations

- When the first hit alone exceeds `MAX_RESPONSE_CHARS`, which takes very large
  metadata, `search` returns no hits and `truncated=true`. Raise the cap or
  deny the large metadata fields.

- `get_document` reads one indexed unit. It does not stitch a whole logical
  document; read those with `get_pages`.
- The built-in Elasticsearch client is not closed on shutdown, because
  `ElasticsearchRetriever` has no public `close()`. A custom retriever with a
  `close()` method is closed when the command exits.
- `deep_search` slots are counted per process. Several replicas behind a load
  balancer each allow `MAX_CONCURRENT_DEEP_SEARCH` calls.
- `rlm_run` needs a single server process. Runs live in the memory of the
  process that started them, so behind a load balancer `rlm_run_status` can
  reach a replica that never heard of the `run_id` and answers "not found".
  Run one replica with one worker process, or route by `run_id`. A server
  restart loses every run.
- Each run is a Python process with its own copy of the library, the adapter
  and the retriever client. A worker with an in-memory retriever and a scripted
  adapter measured about 70 MB of resident memory; an SDK such as Vertex AI
  adds about 250 MB. Size `MAX_CONCURRENT_RUNS` with this.
- Monty checks its cell time limit when the cell takes its next step. A cell
  whose last statement is a slow LLM or retrieval call runs past
  `RLM_CELL_TIMEOUT_S` until that call returns; `RLM_TIMEOUT_S` still bounds
  the run.
- A run takes about half a second to start, mostly imports.
- Every `rlm_run_status` call is a turn of the client's model. A five-minute
  run polled with the default waits takes about 15 calls. The long poll keeps
  this low, but a client with a cap on tool calls per task can hit it.
- `CACHE_DIR` grows without limit; nothing evicts old entries.
- The built-in rewrite prompt is generic. A prompt written for your domain
  (`REWRITE_PROMPT_FILE`) can produce better rewrites. The default effort stays
  `low`, the configuration already measured, until the generic prompt is
  measured (RFC-0001 section 14).
- Each tool result carries its data twice: as structured content and, for
  clients that do not read structured content, as JSON text. This is how the
  MCP SDK builds results.
