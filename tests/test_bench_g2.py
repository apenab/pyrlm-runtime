"""The G2 harness in examples/bench_rlm_repl_backends.py, end to end with FakeAdapter."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from pyrlm_runtime.env_monty import MONTY_AVAILABLE

pytestmark = pytest.mark.skipif(not MONTY_AVAILABLE, reason="pydantic-monty not installed")

ROOT = Path(__file__).resolve().parents[1]
G2_DIR = ROOT / "examples" / "g2"


@pytest.fixture(scope="module")
def bench():
    path = ROOT / "examples" / "bench_rlm_repl_backends.py"
    spec = importlib.util.spec_from_file_location("bench_rlm_repl_backends", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def g2(bench):
    return bench.load_g2()


def test_preregistered_inputs_are_frozen(bench):
    # The harness checks the same pins at run time; this makes a drift fail CI.
    assert set(bench.read_pins()) == {
        "queries.json",
        "corpus.json",
        "MONTY_SYSTEM_PROMPT_SUPPLEMENT",
    }
    bench.load_g2()


def _tamper(bench, monkeypatch, tmp_path, name, edit):
    import shutil

    copy = tmp_path / "g2"
    shutil.copytree(G2_DIR, copy)
    data = json.loads((copy / name).read_text(encoding="utf-8"))
    edit(data)
    (copy / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    monkeypatch.setattr(bench, "G2_DIR", copy)
    monkeypatch.setattr(bench, "PREREGISTRATION", copy / "PREREGISTRATION.md")


@pytest.mark.parametrize(
    "name, edit",
    [
        ("queries.json", lambda d: d.update(queries=d["queries"][:50])),
        ("queries.json", lambda d: [q.update(query="What is 1 + 1?") for q in d["queries"]]),
        ("corpus.json", lambda d: d.update(documents=d["documents"][:1])),
    ],
    ids=["queries cut to 50", "queries replaced", "corpus cut to one document"],
)
def test_harness_refuses_changed_inputs_before_any_model_call(
    bench, monkeypatch, tmp_path, capsys, name, edit
):
    _tamper(bench, monkeypatch, tmp_path, name, edit)
    assert bench.main_g2(["--fake"]) == bench.EXIT_REFUSED
    captured = capsys.readouterr()
    assert f"{name} changed" in captured.err
    assert captured.out == ""


def test_harness_refuses_a_changed_supplement(bench, monkeypatch, capsys):
    from pyrlm_runtime import prompts

    monkeypatch.setattr(
        prompts, "MONTY_SYSTEM_PROMPT_SUPPLEMENT", prompts.MONTY_SYSTEM_PROMPT_SUPPLEMENT + "x"
    )
    assert bench.main_g2(["--fake"]) == bench.EXIT_REFUSED
    assert "MONTY_SYSTEM_PROMPT_SUPPLEMENT changed" in capsys.readouterr().err


def test_sample_meets_the_preregistration(g2):
    context, queries = g2
    assert len(queries) >= 50
    assert len({q["id"] for q in queries}) == len(queries)
    assert {q["category"] for q in queries} == {"search", "read", "aggregate"}
    assert all(q["query"] and q["expected"] for q in queries)
    assert context.num_documents() == 18


@pytest.mark.parametrize(
    "error",
    [
        "ModuleNotFoundError: No module named 're'",
        "NotImplementedError: The monty syntax parser does not yet support class definitions",
        "TimeoutError: time limit exceeded: 120.1s > 120s",
        "TypeError: Cannot convert object to Monty value",
        "NameError: name 'helper' is not defined",
    ],
)
def test_classifier_flags_sandbox_errors(bench, error):
    assert bench.is_sandbox_error(error)


@pytest.mark.parametrize("error", [None, "", "ZeroDivisionError: division by zero"])
def test_classifier_ignores_other_errors(bench, error):
    assert not bench.is_sandbox_error(error)


def _run_fake(bench, g2, sandbox_every):
    context, queries = g2
    records = bench.run_g2(
        queries, context, bench.make_fake_adapter_factory(queries, sandbox_every)
    )
    return records, *bench.verdict(records, queries, inputs_verified=True)


def test_harness_passes_a_clean_monty_arm(bench, g2):
    records, result, arms = _run_fake(bench, g2, sandbox_every=0)
    assert len(records) == 2 * len(g2[1])
    assert all(r.cache_hits == 0 and r.exception is None for r in records)
    assert arms["python"].completed == arms["monty"].completed == len(g2[1])
    assert arms["monty"].sandbox_error_cells == 0
    assert result.outcome == "pass"


def test_harness_measures_both_rules_and_fails(bench, g2):
    # Every 5th of 54 queries imports a module: 10 Monty cells fail (18.5 %)
    # and those 10 runs end with NO_ANSWER on monty only.
    records, result, arms = _run_fake(bench, g2, sandbox_every=5)
    py, mo = arms["python"], arms["monty"]
    assert (py.cells, py.sandbox_error_cells, py.completed) == (54, 0, 54)
    assert (mo.cells, mo.sandbox_error_cells, mo.completed) == (54, 10, 44)
    assert {r.finish_reason for r in records if r.sandbox_error_cells} == {"no_answer"}
    assert result.outcome == "fail"
    assert any(line.startswith("(a)") and "FAIL" in line for line in result.reasons)
    assert any(line.startswith("(b)") and "FAIL" in line for line in result.reasons)
    assert "DOES NOT PASS" in bench.format_g2_report(result, arms)


def _synthetic(bench, queries, *, mo_failed: int, mo_cells: int = 100, mo_errors: int = 0):
    records = []
    for i, q in enumerate(queries):
        base = bench.G2Record(
            query_id=q["id"],
            category=q["category"],
            backend="python",
            model="m",
            finish_reason="completed",
            correct=True,
            output="x",
            steps=2,
            cells=1,
            sandbox_error_cells=0,
            cache_hits=0,
            tokens=1,
            elapsed_s=0.0,
        )
        records.append(base)
        records.append(
            replace(
                base,
                backend="monty",
                finish_reason="no_answer" if i < mo_failed else "completed",
                cells=mo_cells if i == 0 else 0,
                sandbox_error_cells=mo_errors if i == 0 else 0,
            )
        )
    return records


def test_rule_boundaries_are_inclusive(bench):
    queries = [{"id": f"q{i}", "category": "read"} for i in range(50)]
    at_limit = _synthetic(bench, queries, mo_failed=5, mo_errors=10)
    assert bench.verdict(at_limit, queries, inputs_verified=True)[0].outcome == "pass"
    over_a = _synthetic(bench, queries, mo_failed=0, mo_errors=11)
    assert bench.verdict(over_a, queries, inputs_verified=True)[0].outcome == "fail"
    over_b = _synthetic(bench, queries, mo_failed=6)
    assert bench.verdict(over_b, queries, inputs_verified=True)[0].outcome == "fail"


def test_invalid_runs_get_no_verdict(bench):
    queries = [{"id": f"q{i}", "category": "read"} for i in range(50)]
    good = _synthetic(bench, queries, mo_failed=0)
    cases = {
        "missing run": good[:-1],
        "cache hit": [replace(good[0], cache_hits=1), *good[1:]],
        "two models": [replace(good[0], model="other"), *good[1:]],
        "one run raised": [replace(good[0], exception="RuntimeError: boom"), *good[1:]],
        "monty ran no cells": [replace(r, cells=0) if r.backend == "monty" else r for r in good],
    }
    assert bench.verdict(good, queries)[0].outcome == "invalid"  # inputs not proven
    for name, records in cases.items():
        result, _ = bench.verdict(records, queries, inputs_verified=True)
        assert result.outcome == "invalid", name
    small = queries[:49]
    result, _ = bench.verdict(_synthetic(bench, small, mo_failed=0), small, inputs_verified=True)
    assert result.outcome == "invalid"


def test_cache_is_off_even_for_a_repeated_subcall(bench, g2):
    from pyrlm_runtime.adapters import FakeAdapter
    from pyrlm_runtime.prompts import SUBCALL_SYSTEM_PROMPT

    def make(_query, _backend):
        adapter = FakeAdapter(
            script=[
                "```python\na = llm_query('same')\nb = llm_query('same')\nanswer = a\n```",
                "FINAL_VAR: answer",
            ]
        )
        adapter.add_rule(SUBCALL_SYSTEM_PROMPT[:40], "sub")
        return adapter

    context, queries = g2
    record = bench.run_g2_cell(queries[0], "monty", context, make)
    assert record.finish_reason == "completed"
    assert record.cache_hits == 0


def test_fake_run_is_labelled_a_self_check(bench, capsys):
    assert bench.main_g2(["--fake"]) == 0
    report = capsys.readouterr().out
    assert report.count(bench.SELF_CHECK_BANNER) == 2
    assert "VERDICT" not in report


def test_fake_run_refuses_an_output_file(bench, tmp_path):
    assert bench.run_g2_cli(["--fake", "--out", str(tmp_path / "r.jsonl")]) == bench.EXIT_REFUSED
    assert not (tmp_path / "r.jsonl").exists()


def test_bad_arguments_do_not_exit_with_an_outcome_code(bench):
    assert bench.run_g2_cli(["--provider", "openai_compat"]) == bench.EXIT_REFUSED


def test_an_existing_output_file_is_refused_and_kept(bench, tmp_path, capsys):
    out = tmp_path / "r.jsonl"
    out.write_text('{"partial": true}\n')
    argv = ["--provider", "openai_compat", "--model", "x", "--out", str(out)]
    assert bench.run_g2_cli(argv) == bench.EXIT_REFUSED
    assert out.read_text() == '{"partial": true}\n'
    assert "exists" in capsys.readouterr().err


def test_a_harness_crash_has_its_own_exit_code(bench, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("harness bug")

    monkeypatch.setattr(bench, "run_g2", boom)
    code = bench.run_g2_cli(["--fake"])
    assert code == bench.EXIT_CRASHED
    assert code not in bench.EXIT_CODES.values()


def test_partial_crash_leaving_fewer_than_50_pairs_is_invalid(bench, g2):
    from pyrlm_runtime.adapters import FakeAdapter

    context, queries = g2
    survivors = {q["id"] for q in queries[:10]}
    clean = bench.make_fake_adapter_factory(queries)

    def make(query, backend):
        if query["id"] in survivors:
            return clean(query, backend)
        return FakeAdapter()  # raises: no rule and no script left

    records = bench.run_g2(queries, context, make)
    result, _ = bench.verdict(records, queries, inputs_verified=True)
    assert result.outcome == "invalid"
    assert any("10 of 54 queries" in statement for statement, _ in result.proofs)
    assert result.reasons == []


ROOT_CELL = "```python\nnote = llm_query('Summarize: ' + P[:100])\nprint(note)\n```"


@pytest.fixture
def stub_endpoint(monkeypatch):
    """Start a local chat endpoint. ``deny`` picks which calls get HTTP 401."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from pyrlm_runtime.prompts import SUBCALL_SYSTEM_PROMPT

    servers = []

    def start(deny):
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = request["messages"]
                is_subcall = messages[0]["content"].startswith(SUBCALL_SYSTEM_PROMPT[:40])
                if deny == "all" or (deny == "subcalls" and is_subcall):
                    status, payload = 401, {"error": {"message": "invalid api key"}}
                else:
                    if is_subcall:
                        text = "a summary"
                    elif any("[REPL Result]" in m["content"] for m in messages):
                        text = "FINAL: done"
                    else:
                        text = ROOT_CELL
                    status, payload = (
                        200,
                        {
                            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": 9,
                                "completion_tokens": 1,
                                "total_tokens": 10,
                            },
                        },
                    )
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("LLM_API_KEY", "key")

    yield start
    for server in servers:
        server.shutdown()


def _real_cli(bench, tmp_path, capsys):
    out = tmp_path / "r.jsonl"
    code = bench.main_g2(["--provider", "openai_compat", "--model", "x", "--out", str(out)])
    return code, out, capsys.readouterr().out


def test_a_run_where_every_call_is_rejected_is_invalid(bench, stub_endpoint, tmp_path, capsys):
    stub_endpoint("all")
    code, out, report = _real_cli(bench, tmp_path, capsys)
    assert code == bench.EXIT_CODES["invalid"] != 0
    assert len(out.read_text().splitlines()) == 108
    assert bench.VERDICT_LINES["invalid"] in report
    assert "PASSES" not in report


def test_failed_subcalls_alone_make_the_run_invalid(bench, stub_endpoint, tmp_path, capsys):
    stub_endpoint("subcalls")
    code, out, report = _real_cli(bench, tmp_path, capsys)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    # No run raised and every run completed: the failures hide in cell errors.
    assert all(r["exception"] is None and r["finish_reason"] == "completed" for r in records)
    assert all(r["provider_errors"] >= 1 for r in records)
    assert code == bench.EXIT_CODES["invalid"]
    assert "[NOT PROVEN] every model call succeeded" in report
    assert "PASSES" not in report


def test_a_clean_real_run_gets_a_verdict(bench, stub_endpoint, tmp_path, capsys):
    stub_endpoint("none")
    code, _, report = _real_cli(bench, tmp_path, capsys)
    assert "NOT PROVEN" not in report
    assert code == bench.EXIT_CODES["pass"]
    *_, completion, verdict_line = report.strip().splitlines()
    assert completion == "COMPLETION: python 54/54 (100.0%), monty 54/54 (100.0%)"
    assert verdict_line == bench.VERDICT_LINES["pass"]


# --- --provider anthropic: AnthropicAdapter with a stub client, no network ---


class _StubMessages:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return self.reply(request)


class _StubClient:
    def __init__(self, reply):
        self.messages = _StubMessages(reply)


def _message(*blocks, stop_reason="end_turn", model="claude-opus-5-5", usage=None):
    from types import SimpleNamespace

    content = [
        SimpleNamespace(type=kind, **({"text": text} if kind == "text" else {"thinking": text}))
        for kind, text in blocks
    ]
    usage = usage or {"input_tokens": 9, "output_tokens": 1}
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        stop_details=None,
        model=model,
        usage=SimpleNamespace(
            cache_creation_input_tokens=None, cache_read_input_tokens=None, **usage
        ),
    )


def test_anthropic_request_maps_system_and_sends_no_sampling_parameters(bench):
    client = _StubClient(lambda _r: _message(("thinking", ""), ("text", "hi")))
    adapter = bench.AnthropicAdapter("claude-opus-5-5", client)
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q2"},
    ]
    assert adapter.complete(messages, max_tokens=1024, temperature=0.0).text == "hi"
    (request,) = client.messages.requests
    assert request == {
        "model": "claude-opus-5-5",
        "max_tokens": bench.ANTHROPIC_MAX_TOKENS_FLOOR,
        "messages": messages[1:],
        "output_config": {"effort": "medium"},
        "system": "be brief",
    }
    adapter.complete(messages, max_tokens=20000)
    assert client.messages.requests[-1]["max_tokens"] == 20000


def test_anthropic_usage_counts_cached_input_as_prompt(bench):
    usage = {
        "input_tokens": 10,
        "output_tokens": 7,
    }
    reply = _message(("text", "ok"), usage=usage)
    reply.usage.cache_creation_input_tokens = 100
    reply.usage.cache_read_input_tokens = 1000
    adapter = bench.AnthropicAdapter("claude-opus-5-5", _StubClient(lambda _r: reply))
    result = adapter.complete([{"role": "user", "content": "q"}])
    assert result.usage.to_dict() == {
        "prompt_tokens": 1110,
        "completion_tokens": 7,
        "total_tokens": 1117,
    }


@pytest.mark.parametrize(
    "reply",
    [
        _message(("thinking", ""), ("text", "  ")),
        _message(("text", "I can't help"), stop_reason="refusal"),
        _message(("thinking", ""), stop_reason="max_tokens"),
        _message(("text", "ok"), model="claude-opus-4-8"),
    ],
    ids=["empty text", "refusal", "max_tokens before any text", "another model"],
)
def test_anthropic_unusable_replies_count_as_provider_errors(bench, reply):
    metered = bench.MeteredAdapter(
        bench.AnthropicAdapter("claude-opus-5-5", _StubClient(lambda _r: reply))
    )
    with pytest.raises(bench.ProviderCallFailed):
        metered.complete([{"role": "user", "content": "q"}], max_tokens=512)
    assert metered.failures == 1


def test_anthropic_without_the_package_is_refused_before_any_call(
    bench, monkeypatch, tmp_path, capsys
):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import raises ImportError
    out = tmp_path / "r.jsonl"
    argv = ["--provider", "anthropic", "--model", "claude-opus-5-5", "--out", str(out)]
    assert bench.run_g2_cli(argv) == bench.EXIT_REFUSED
    assert not out.exists()
    captured = capsys.readouterr()
    assert "uv run --with anthropic" in captured.err
    assert captured.out == ""


def _rlm_reply(request):
    from pyrlm_runtime.prompts import SUBCALL_SYSTEM_PROMPT

    if request.get("system", "").startswith(SUBCALL_SYSTEM_PROMPT[:40]):
        return _message(("text", "a summary"))
    if any("[REPL Result]" in m["content"] for m in request["messages"]):
        return _message(("text", "FINAL: done"))
    return _message(("text", ROOT_CELL))


def test_smoke_query_runs_both_arms_and_never_gives_a_verdict(bench, monkeypatch, capsys):
    client = _StubClient(_rlm_reply)
    monkeypatch.setattr(bench, "anthropic_client", lambda: client)
    argv = ["--provider", "anthropic", "--model", "claude-opus-5-5", "--smoke-query", "Hi?"]
    assert bench.run_g2_cli(argv) == 0
    report = capsys.readouterr().out
    assert report.count(bench.SMOKE_BANNER) == 2
    assert "VERDICT" not in report and "Validity" not in report
    assert "python finish=completed" in report and "monty  finish=completed" in report
    assert all("temperature" not in r for r in client.messages.requests)


def test_smoke_query_with_refusals_exits_without_success(bench, monkeypatch, capsys):
    client = _StubClient(lambda _r: _message(("text", "no"), stop_reason="refusal"))
    monkeypatch.setattr(bench, "anthropic_client", lambda: client)
    argv = ["--provider", "anthropic", "--model", "claude-opus-5-5", "--smoke-query", "Hi?"]
    assert bench.run_g2_cli(argv) == bench.EXIT_CODES["invalid"]
    assert "VERDICT" not in capsys.readouterr().out


def test_smoke_query_refuses_an_output_file(bench, tmp_path):
    out = tmp_path / "r.jsonl"
    argv = ["--provider", "anthropic", "--model", "m", "--smoke-query", "x", "--out", str(out)]
    assert bench.run_g2_cli(argv) == bench.EXIT_REFUSED
    assert not out.exists()


def test_anthropic_client_retries_transient_failures_only_in_the_sdk(bench, monkeypatch):
    from types import ModuleType

    seen = {}
    fake = ModuleType("anthropic")
    fake.Anthropic = lambda **kwargs: seen.update(kwargs) or object()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    bench.anthropic_client()
    assert seen == {"max_retries": 5}
