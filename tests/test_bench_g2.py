"""The G2 harness in examples/bench_rlm_repl_backends.py, end to end with FakeAdapter."""

from __future__ import annotations

import hashlib
import importlib.util
import re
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


def test_preregistered_inputs_are_frozen():
    from pyrlm_runtime.prompts import MONTY_SYSTEM_PROMPT_SUPPLEMENT

    prereg = (G2_DIR / "PREREGISTRATION.md").read_text(encoding="utf-8")
    pinned = {name: (G2_DIR / name).read_bytes() for name in ("queries.json", "corpus.json")}
    pinned["MONTY_SYSTEM_PROMPT_SUPPLEMENT"] = MONTY_SYSTEM_PROMPT_SUPPLEMENT.encode("utf-8")
    for name, content in pinned.items():
        digest = hashlib.sha256(content).hexdigest()
        assert re.search(rf"`{re.escape(name)}`[^|]*\| `{digest}`", prereg), (
            f"{name} changed after pre-registration"
        )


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
    return records, *bench.verdict(records, queries)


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
    assert bench.verdict(at_limit, queries)[0].outcome == "pass"
    over_a = _synthetic(bench, queries, mo_failed=0, mo_errors=11)
    assert bench.verdict(over_a, queries)[0].outcome == "fail"
    over_b = _synthetic(bench, queries, mo_failed=6)
    assert bench.verdict(over_b, queries)[0].outcome == "fail"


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
    for name, records in cases.items():
        result, _ = bench.verdict(records, queries)
        assert result.outcome == "invalid", name
    small = queries[:49]
    result, _ = bench.verdict(_synthetic(bench, small, mo_failed=0), small)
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
    with pytest.raises(SystemExit):
        bench.main_g2(["--fake", "--out", str(tmp_path / "results.jsonl")])
    assert not (tmp_path / "results.jsonl").exists()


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
    result, _ = bench.verdict(records, queries)
    assert result.outcome == "invalid"
    assert any("10 of 54 queries" in reason for reason in result.reasons)
    assert not any(reason.startswith(("(a)", "(b)")) for reason in result.reasons)


@pytest.fixture
def unauthorized_endpoint(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Deny(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = b'{"error": {"message": "invalid api key"}}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _Deny)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_API_KEY", "wrong")
    yield
    server.shutdown()


def test_a_run_where_every_call_is_rejected_is_invalid(
    bench, unauthorized_endpoint, tmp_path, capsys
):
    out = tmp_path / "r.jsonl"
    code = bench.main_g2(["--provider", "openai_compat", "--model", "x", "--out", str(out)])
    report = capsys.readouterr().out
    assert code == bench.EXIT_CODES["invalid"] != 0
    assert len(out.read_text().splitlines()) == 108
    assert bench.VERDICT_LINES["invalid"] in report
    assert "PASSES" not in report
    assert ": pass" not in report
