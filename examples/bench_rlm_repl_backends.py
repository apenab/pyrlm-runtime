"""
Benchmark: Full RLM Loop with PythonREPL vs MontyREPL
=====================================================

PURPOSE:
    Compare the two REPL backends in a realistic end-to-end RLM execution
    using FakeAdapter (no real LLM needed). This isolates the REPL overhead
    within the actual RLM loop, including variable injection, external
    function registration, code execution, and variable capture.

WHAT IT MEASURES:
    1. Complete RLM run with Phase 0 (deterministic extract_after)
    2. Complete RLM run with multi-step (peek -> extract -> finalize)
    3. Scaling behavior: small, medium, and large contexts

    For each scenario, both PythonREPL and MontyREPL are tested.

HOW TO RUN:
    uv run python examples/bench_rlm_repl_backends.py

    # Export results to Markdown
    RLM_EXPORT=1 uv run python examples/bench_rlm_repl_backends.py

NOTE:
    This uses FakeAdapter, so no LLM server is needed. The benchmark
    measures REPL overhead within the full RLM loop.

G2 GATE (RFC-0001, section 10):
    The ``g2`` subcommand runs the pre-registered paired comparison
    python vs monty over examples/g2/queries.json with a real model and the
    cache off, then prints the verdict of the pre-committed rule. The
    hypothesis, sample and rule are in examples/g2/PREREGISTRATION.md.

    LLM_API_KEY=... uv run python examples/bench_rlm_repl_backends.py g2 \
        --provider openai_compat --model <model-id> --out g2-results.jsonl

    # The registered real run (Claude API; anthropic is not a dependency)
    uv run --with anthropic python examples/bench_rlm_repl_backends.py g2 \
        --provider anthropic --model claude-opus-5-5 --out g2-results.jsonl

    # One query of your own on both arms, tokens and seconds per arm, no verdict
    uv run --with anthropic python examples/bench_rlm_repl_backends.py g2 \
        --provider anthropic --model claude-opus-5-5 --smoke-query "..."

    # Harness check without a model (scripted FakeAdapter)
    uv run python examples/bench_rlm_repl_backends.py g2 --fake
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Literal

from pyrlm_runtime import Context, FileCache, MontyLimits, Policy, RLM
from pyrlm_runtime.adapters import (
    AzureOpenAIAdapter,
    FakeAdapter,
    ModelAdapter,
    ModelResponse,
    OpenAICompatAdapter,
    Usage,
)
from pyrlm_runtime.env_monty import MONTY_AVAILABLE
from pyrlm_runtime import prompts as runtime_prompts
from pyrlm_runtime.prompts import SUBCALL_SYSTEM_PROMPT


KEY_MARKER = "The key term is:"
KEY_VALUE = "oolong"


@dataclass
class ScenarioResult:
    name: str
    python_ms: float
    monty_ms: float
    python_output: str
    monty_output: str
    python_steps: int
    monty_steps: int

    @property
    def python_ok(self) -> bool:
        return KEY_VALUE in self.python_output.lower()

    @property
    def monty_ok(self) -> bool:
        return KEY_VALUE in self.monty_output.lower()

    @property
    def speedup(self) -> str:
        if self.monty_ms <= 0 or self.python_ms <= 0:
            return "N/A"
        ratio = self.python_ms / self.monty_ms
        if ratio > 1.1:
            return f"monty {ratio:.1f}x faster"
        if ratio < 0.9:
            return f"python {1/ratio:.1f}x faster"
        return "~tie"


def build_needle_context(doc_count: int, lines_per_doc: int = 8) -> Context:
    """Build a context with a needle at 80% position."""
    key_idx = max(0, int(doc_count * 0.8))
    filler = "alpha beta gamma delta epsilon zeta eta theta iota kappa.\n"
    docs = []
    for i in range(doc_count):
        lines = [filler] * lines_per_doc
        if i == key_idx:
            lines.insert(lines_per_doc // 2, f"{KEY_MARKER} {KEY_VALUE}.\n")
        docs.append("".join(lines))
    return Context.from_documents(docs, separator="\n\n---\n\n")


def make_phase0_adapter() -> FakeAdapter:
    """Adapter that generates Phase 0 code (deterministic extract_after)."""
    return FakeAdapter(
        script=[
            'key = extract_after("The key term is:")\nprint(f"Found: {key}")',
            "FINAL_VAR: key",
        ]
    )


def make_multistep_adapter() -> FakeAdapter:
    """Adapter that generates multi-step code (peek -> extract -> finalize)."""
    return FakeAdapter(
        script=[
            'snippet = peek(500)\nprint(f"Preview ({len(snippet)} chars): {snippet[:50]}")',
            'key = extract_after("The key term is:")\nprint(f"Key: {key}")',
            "FINAL_VAR: key",
        ]
    )


def run_single(adapter_fn, context: Context, backend: str) -> tuple[str, int, float]:
    """Run a single RLM execution with a given backend and return (output, steps, ms)."""
    adapter = adapter_fn()
    policy = Policy(max_steps=10, max_subcalls=50)
    rlm = RLM(
        adapter=adapter,
        policy=policy,
        require_repl_before_final=True,
        auto_finalize_var="key",
        repl_backend=backend,
    )
    start = time.perf_counter()
    output, trace = rlm.run("Find the key term.", context)
    elapsed = (time.perf_counter() - start) * 1000
    return output, len(trace.steps), elapsed


def run_scenario(
    name: str,
    adapter_fn,
    context: Context,
    iterations: int = 20,
) -> ScenarioResult:
    """Run a scenario with both REPL backends."""
    py_times, mo_times = [], []
    py_output, mo_output = "", ""
    py_steps, mo_steps = 0, 0

    for _ in range(iterations):
        out, steps, ms = run_single(adapter_fn, context, "python")
        py_times.append(ms)
        py_output, py_steps = out, steps

    for _ in range(iterations):
        out, steps, ms = run_single(adapter_fn, context, "monty")
        mo_times.append(ms)
        mo_output, mo_steps = out, steps

    return ScenarioResult(
        name=name,
        python_ms=sum(py_times) / len(py_times),
        monty_ms=sum(mo_times) / len(mo_times),
        python_output=py_output.strip(),
        monty_output=mo_output.strip(),
        python_steps=py_steps,
        monty_steps=mo_steps,
    )


def print_results(results: list[ScenarioResult]) -> None:
    print()
    print("=" * 110)
    print("RESULTS (average ms per full RLM run)".center(110))
    print("=" * 110)
    print()
    print(
        f"{'Scenario':<42} {'Python':>10} {'Monty':>10} {'Speedup':>22}"
        f" {'Py OK':>6} {'Mo OK':>6} {'Steps':>6}"
    )
    print("-" * 110)
    for r in results:
        print(
            f"{r.name:<42} {r.python_ms:>8.2f}ms {r.monty_ms:>8.2f}ms {r.speedup:>22}"
            f" {'yes' if r.python_ok else 'NO':>6} {'yes' if r.monty_ok else 'NO':>6}"
            f" {r.python_steps:>6}"
        )


def print_analysis(results: list[ScenarioResult]) -> None:
    print()
    print("=" * 110)
    print("ANALYSIS".center(110))
    print("=" * 110)
    print()

    all_py_ok = all(r.python_ok for r in results)
    all_mo_ok = all(r.monty_ok for r in results)
    print(f"Correctness: Python={'ALL PASS' if all_py_ok else 'SOME FAIL'}"
          f" | Monty={'ALL PASS' if all_mo_ok else 'SOME FAIL'}")

    comparable = [r for r in results if r.python_ms > 0 and r.monty_ms > 0]
    if comparable:
        avg_ratio = sum(r.python_ms / r.monty_ms for r in comparable) / len(comparable)
        winner = f"Monty is {avg_ratio:.1f}x faster" if avg_ratio > 1 else f"Python is {1/avg_ratio:.1f}x faster"
        print(f"Average speedup: {winner}")

    # Overhead analysis
    overheads = [(r.monty_ms - r.python_ms) for r in comparable]
    avg_overhead = sum(overheads) / len(overheads) if overheads else 0
    print(f"Average Monty overhead per run: {avg_overhead:+.2f}ms")

    print()
    print("KEY INSIGHT:")
    print("-" * 110)
    print("  The REPL execution time is typically <1% of total RLM wall-clock time.")
    print("  A real LLM API call takes 100-5000ms. Monty adds only a few ms of overhead.")
    print("  The security guarantees (sandbox isolation, timeout, memory limits)")
    print("  far outweigh this negligible cost in production use.")
    print("=" * 110)


class _Tee(io.TextIOBase):
    def __init__(self, *streams: io.TextIOBase) -> None:
        self._streams = streams

    def write(self, s: str) -> int:
        for stream in self._streams:
            stream.write(s)
            stream.flush()
        return len(s)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def export_results_md(path: str, transcript: str) -> None:
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    file_exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8") as handle:
        if not file_exists:
            handle.write("# Benchmark: Full RLM Loop - PythonREPL vs MontyREPL\n\n")
        handle.write(f"## Run {timestamp}\n\n")
        handle.write("```text\n")
        handle.write(transcript.rstrip() + "\n")
        handle.write("```\n\n")


def main() -> None:
    if not MONTY_AVAILABLE:
        print("ERROR: pydantic-monty is not installed.")
        print("Install with: uv pip install pydantic-monty")
        return

    export_enabled = os.getenv("RLM_EXPORT", "0") == "1"
    export_path = os.getenv("RLM_EXPORT_PATH", "").strip()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if export_enabled and not export_path:
        export_path = os.path.join(
            "examples", "exports", f"bench_rlm_repl_backends_{timestamp}.md"
        )

    transcript_buffer = None
    tee_stream = None
    if export_enabled:
        transcript_buffer = io.StringIO()
        tee_stream = _Tee(sys.stdout, transcript_buffer)
        sys.stdout = tee_stream

    print("=" * 110)
    print("BENCHMARK: Full RLM Loop - PythonREPL vs MontyREPL".center(110))
    print("=" * 110)
    print("Using FakeAdapter (no LLM server needed)")
    print()

    small_ctx = build_needle_context(5)
    medium_ctx = build_needle_context(30)
    large_ctx = build_needle_context(120)

    print(f"Small context:  {small_ctx.len_chars():>8,} chars ({small_ctx.num_documents()} docs)")
    print(f"Medium context: {medium_ctx.len_chars():>8,} chars ({medium_ctx.num_documents()} docs)")
    print(f"Large context:  {large_ctx.len_chars():>8,} chars ({large_ctx.num_documents()} docs)")
    print()

    scenarios = [
        ("Phase 0 (extract_after, 5 docs)", make_phase0_adapter, small_ctx),
        ("Phase 0 (extract_after, 30 docs)", make_phase0_adapter, medium_ctx),
        ("Phase 0 (extract_after, 120 docs)", make_phase0_adapter, large_ctx),
        ("Multi-step (peek+extract, 5 docs)", make_multistep_adapter, small_ctx),
        ("Multi-step (peek+extract, 30 docs)", make_multistep_adapter, medium_ctx),
        ("Multi-step (peek+extract, 120 docs)", make_multistep_adapter, large_ctx),
    ]

    results: list[ScenarioResult] = []
    for name, adapter_fn, ctx in scenarios:
        print(f"  Running: {name}...", end="", flush=True)
        result = run_scenario(name, adapter_fn, ctx)
        results.append(result)
        print(f" done ({result.speedup})")

    print_results(results)
    print_analysis(results)

    if tee_stream is not None:
        sys.stdout = sys.__stdout__
    if export_enabled and export_path and transcript_buffer:
        export_results_md(export_path, transcript_buffer.getvalue())
        print(f"Exported results to {export_path}")


# ---------------------------------------------------------------------------
# G2 gate: paired python vs monty over pre-registered queries
# ---------------------------------------------------------------------------

G2_DIR = Path(__file__).resolve().parent / "g2"
PREREGISTRATION = G2_DIR / "PREREGISTRATION.md"
# A pin is a table row of PREREGISTRATION.md: | `name` ... | `sha256` |
PIN_ROW = re.compile(r"^\s*\| `([^`]+)`[^|\n]*\| `([0-9a-f]{64})` \|", re.MULTILINE)
# Exit codes beyond the outcomes (pass 0, fail 1, invalid 2): the harness
# refused to start (bad arguments, changed inputs, existing --out), or crashed.
EXIT_REFUSED = 3
EXIT_CRASHED = 4
BACKENDS = ("python", "monty")

# Pre-registered in examples/g2/PREREGISTRATION.md. Change them only with a new
# pre-registration, never after seeing results.
G2_MAX_STEPS = 15
G2_MAX_SUBCALLS = 40
G2_MONTY_LIMITS = MontyLimits(max_duration_secs=120.0)
SANDBOX_ERROR = re.compile(
    r"ModuleNotFoundError|does not yet support|time limit exceeded|Cannot convert|NameError"
)
MAX_SANDBOX_ERROR_RATE = Fraction(1, 10)
MAX_COMPLETION_DROP = Fraction(1, 10)
CELL_KINDS = ("repl_exec", "sub_repl_exec")
SELF_CHECK_BANNER = "HARNESS SELF-CHECK (scripted FakeAdapter, no model)"


class NoCache(FileCache):
    """Cache that never hits. RLM always builds a FileCache when none is given,
    and even a fresh directory serves repeated subcalls within one run."""

    def __init__(self) -> None:
        pass

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, record: Any) -> None:
        return None


class MeteredAdapter:
    """Counts the exceptions raised by ``complete()``.

    ``complete()`` is the only method of the adapter protocol, and RLM reaches
    the model only through it: root calls, the max-steps summary, compaction,
    every ``llm_query`` / ``llm_batch`` / ``ask`` subcall (on any thread) and
    recursive children, which inherit this adapter. A provider error inside a
    subcall becomes an ordinary cell error in the trace, so only this count
    proves that every model call succeeded.
    """

    def __init__(self, inner: ModelAdapter) -> None:
        self.inner = inner
        self.failures = 0
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        try:
            return self.inner.complete(messages, **kwargs)
        except Exception:
            with self._lock:
                self.failures += 1
            raise


@dataclass
class G2Record:
    query_id: str
    category: str
    backend: str
    model: str
    elapsed_s: float
    finish_reason: str | None = None
    correct: bool = False
    output: str = ""
    steps: int = 0
    cells: int = 0
    sandbox_error_cells: int = 0
    cache_hits: int = 0
    tokens: int = 0
    provider_errors: int = 0
    exception: str | None = None


@dataclass
class ArmSummary:
    runs: int
    completed: int
    correct: int
    cells: int
    sandbox_error_cells: int
    exceptions: int
    provider_errors: int
    tokens: int

    @property
    def completion_rate(self) -> Fraction:
        return Fraction(self.completed, self.runs) if self.runs else Fraction(0)

    @property
    def sandbox_error_rate(self) -> Fraction:
        return Fraction(self.sandbox_error_cells, self.cells) if self.cells else Fraction(0)


Outcome = Literal["pass", "fail", "invalid"]
EXIT_CODES: dict[Outcome, int] = {"pass": 0, "fail": 1, "invalid": 2}
VERDICT_LINES: dict[Outcome, str] = {
    "pass": "VERDICT: L3 PASSES G2",
    "fail": "VERDICT: L3 DOES NOT PASS G2",
    "invalid": "VERDICT: INVALID RUN, no decision. Fix the cause and rerun from scratch.",
}


@dataclass
class G2Verdict:
    outcome: Outcome
    # (statement, proven). The rule is evaluated only when every one is proven.
    proofs: list[tuple[str, bool]]
    reasons: list[str]


class InputsChanged(Exception):
    """An input of the experiment does not match its pin in PREREGISTRATION.md."""


def read_pins() -> dict[str, str]:
    return dict(PIN_ROW.findall(PREREGISTRATION.read_text(encoding="utf-8")))


def load_g2() -> tuple[Context, list[dict[str, Any]]]:
    """Load the queries and corpus after checking every pinned input.

    The supplement is read from the module RLM reads it from at run time.
    """
    inputs = {
        "queries.json": (G2_DIR / "queries.json").read_bytes(),
        "corpus.json": (G2_DIR / "corpus.json").read_bytes(),
        "MONTY_SYSTEM_PROMPT_SUPPLEMENT": runtime_prompts.MONTY_SYSTEM_PROMPT_SUPPLEMENT.encode(),
    }
    pins = read_pins()
    if set(pins) != set(inputs):
        raise InputsChanged(f"pinned {sorted(pins)}, expected {sorted(inputs)}")
    changed = [
        name for name, data in inputs.items() if hashlib.sha256(data).hexdigest() != pins[name]
    ]
    if changed:
        raise InputsChanged(f"{', '.join(changed)} changed since pre-registration")
    queries = json.loads(inputs["queries.json"])["queries"]
    corpus = json.loads(inputs["corpus.json"])["documents"]
    return Context.from_documents([doc["text"] for doc in corpus]), queries


def is_sandbox_error(error: str | None) -> bool:
    return bool(error) and SANDBOX_ERROR.search(error) is not None


def _normalize(text: str) -> str:
    return re.sub(r"[\s,]", "", text).lower()


def run_g2_cell(
    query: dict[str, Any],
    backend: str,
    context: Context,
    make_adapter: Callable[[dict[str, Any], str], ModelAdapter],
) -> G2Record:
    inner = make_adapter(query, backend)
    model = str(getattr(inner, "model", None) or type(inner).__name__)
    adapter = MeteredAdapter(inner)
    rlm = RLM(
        adapter=adapter,
        policy=Policy(max_steps=G2_MAX_STEPS, max_subcalls=G2_MAX_SUBCALLS),
        repl_backend=backend,
        monty_limits=G2_MONTY_LIMITS,
        cache=NoCache(),
    )
    started = time.perf_counter()
    try:
        output, trace = rlm.run(query["query"], context)
    except Exception as exc:  # noqa: BLE001 - a crashed run is a data point
        return G2Record(
            query_id=query["id"],
            category=query["category"],
            backend=backend,
            model=model,
            elapsed_s=time.perf_counter() - started,
            provider_errors=adapter.failures,
            exception=f"{type(exc).__name__}: {exc}",
        )
    cells = [step for step in trace.steps if step.kind in CELL_KINDS]
    return G2Record(
        query_id=query["id"],
        category=query["category"],
        backend=backend,
        model=model,
        elapsed_s=time.perf_counter() - started,
        finish_reason=trace.finish_reason,
        correct=_normalize(query["expected"]) in _normalize(output),
        output=output,
        steps=len(trace.steps),
        cells=len(cells),
        sandbox_error_cells=sum(is_sandbox_error(step.error) for step in cells),
        cache_hits=sum(step.cache_hit for step in trace.steps),
        tokens=trace.total_tokens,
        provider_errors=adapter.failures,
    )


def run_g2(
    queries: list[dict[str, Any]],
    context: Context,
    make_adapter: Callable[[dict[str, Any], str], ModelAdapter],
    *,
    on_record: Callable[[G2Record], None] | None = None,
) -> list[G2Record]:
    records: list[G2Record] = []
    for index, query in enumerate(queries):
        # Alternate which arm goes first so provider drift does not favour one.
        order = BACKENDS if index % 2 == 0 else BACKENDS[::-1]
        for backend in order:
            record = run_g2_cell(query, backend, context, make_adapter)
            records.append(record)
            if on_record is not None:
                on_record(record)
    return records


def summarize(records: list[G2Record], backend: str) -> ArmSummary:
    arm = [r for r in records if r.backend == backend]
    return ArmSummary(
        runs=len(arm),
        completed=sum(r.finish_reason == "completed" for r in arm),
        correct=sum(r.correct for r in arm),
        cells=sum(r.cells for r in arm),
        sandbox_error_cells=sum(r.sandbox_error_cells for r in arm),
        exceptions=sum(r.exception is not None for r in arm),
        provider_errors=sum(r.provider_errors for r in arm),
        tokens=sum(r.tokens for r in arm),
    )


def validity_proofs(
    records: list[G2Record],
    queries: list[dict[str, Any]],
    arms: dict[str, ArmSummary],
    *,
    inputs_verified: bool,
) -> list[tuple[str, bool]]:
    ran = sorted((r.query_id, r.backend) for r in records)
    expected = sorted((q["id"], b) for q in queries for b in BACKENDS)
    raised = sum(arm.exceptions for arm in arms.values())
    paired = len(queries) - len({r.query_id for r in records if r.exception is not None})
    failed = {backend: arm.provider_errors for backend, arm in arms.items()}
    cache_hits = sum(r.cache_hits for r in records)
    models = sorted({r.model for r in records})
    cells = {backend: arm.cells for backend, arm in arms.items()}
    return [
        ("queries.json, corpus.json and the supplement match their pins", inputs_verified),
        (f"at least 50 queries ({len(queries)})", len(queries) >= 50),
        ("every query ran exactly once on each arm", ran == expected),
        (
            f"no run raised ({raised} did; {paired} of {len(queries)} queries"
            " ran on both arms without raising)",
            raised == 0,
        ),
        (
            f"every model call succeeded on both arms (failed: {failed})",
            not any(failed.values()),
        ),
        (f"no step came from a cache ({cache_hits} did)", cache_hits == 0),
        (f"one model for both arms ({models})", len(models) == 1),
        (f"each arm executed a cell ({cells})", all(cells.values())),
    ]


def verdict(
    records: list[G2Record],
    queries: list[dict[str, Any]],
    *,
    inputs_verified: bool = False,
) -> tuple[G2Verdict, dict[str, ArmSummary]]:
    arms = {backend: summarize(records, backend) for backend in BACKENDS}
    proofs = validity_proofs(records, queries, arms, inputs_verified=inputs_verified)
    if not all(proven for _, proven in proofs):
        return G2Verdict(outcome="invalid", proofs=proofs, reasons=[]), arms

    reasons: list[str] = []
    py, mo = arms["python"], arms["monty"]
    rule_a = mo.sandbox_error_rate <= MAX_SANDBOX_ERROR_RATE
    drop = py.completion_rate - mo.completion_rate
    rule_b = drop <= MAX_COMPLETION_DROP
    reasons.append(
        f"(a) monty sandbox-error cells {mo.sandbox_error_cells}/{mo.cells}"
        f" = {float(mo.sandbox_error_rate):.1%} <= 10%: {'pass' if rule_a else 'FAIL'}"
    )
    reasons.append(
        f"(b) completion drop {float(py.completion_rate):.1%} - {float(mo.completion_rate):.1%}"
        f" = {float(drop) * 100:.1f} points <= 10: {'pass' if rule_b else 'FAIL'}"
    )
    outcome: Outcome = "pass" if rule_a and rule_b else "fail"
    return G2Verdict(outcome=outcome, proofs=proofs, reasons=reasons), arms


def format_g2_report(
    result: G2Verdict, arms: dict[str, ArmSummary], *, self_check: bool = False
) -> str:
    lines = [
        f"{'arm':<8} {'runs':>5} {'completed':>10} {'correct':>8} {'cells':>6}"
        f" {'sandbox err':>12} {'raised':>7} {'call errors':>12} {'tokens':>10}",
    ]
    for backend, arm in arms.items():
        lines.append(
            f"{backend:<8} {arm.runs:>5} {float(arm.completion_rate):>10.1%}"
            f" {arm.correct:>8} {arm.cells:>6} {float(arm.sandbox_error_rate):>12.1%}"
            f" {arm.exceptions:>7} {arm.provider_errors:>12} {arm.tokens:>10}"
        )
    lines.append("")
    lines.append("Validity:")
    lines.extend(
        f"  [{'proven' if proven else 'NOT PROVEN'}] {statement}"
        for statement, proven in result.proofs
    )
    lines.append("")
    lines.extend(result.reasons)
    # The rule compares the arms, so it also passes when both complete little.
    # Keep the absolute rates beside the verdict so nobody reads one alone.
    lines.append(
        "COMPLETION: "
        + ", ".join(
            f"{backend} {arm.completed}/{arm.runs} ({float(arm.completion_rate):.1%})"
            for backend, arm in arms.items()
        )
    )
    if self_check:
        lines.insert(0, f"{SELF_CHECK_BANNER}\n")
        lines.append(f"{SELF_CHECK_BANNER}: outcome {result.outcome}. This is not a G2 verdict.")
    else:
        lines.append(VERDICT_LINES[result.outcome])
    return "\n".join(lines)


def make_fake_adapter_factory(
    queries: list[dict[str, Any]], sandbox_every: int = 0
) -> Callable[[dict[str, Any], str], ModelAdapter]:
    """Scripted stand-in for a model, to check the harness without spending money.

    Every query gets one cell, a subcall and a FINAL_VAR. When ``sandbox_every``
    is N > 0, the cell of every Nth query starts with ``import re``: python runs
    it, monty rejects it with ModuleNotFoundError and the run ends with NO_ANSWER.
    """
    position = {query["id"]: i + 1 for i, query in enumerate(queries)}

    def make(query: dict[str, Any], _backend: str) -> ModelAdapter:
        broken = sandbox_every > 0 and position[query["id"]] % sandbox_every == 0
        cell = (
            "```python\n"
            + ("import re\n" if broken else "")
            + "hits = ctx.find('the')\n"
            + "note = llm_query('Summarize: ' + P[:200])\n"
            + "answer = str(len(hits))\n"
            + "print(answer, note)\n```"
        )
        adapter = FakeAdapter(script=[cell, "FINAL_VAR: answer", "FINAL: NO_ANSWER"])
        adapter.add_rule(SUBCALL_SYSTEM_PROMPT[:40], "a short summary")
        return adapter

    return make


# Pre-registered for --provider anthropic (amendment of 2026-12-10).
ANTHROPIC_EFFORT = "medium"
# Thinking is always on and counts against max_tokens: RLM's caps (4096 root,
# 1024 subcalls, 800 compaction) would cut a reply before any text.
ANTHROPIC_MAX_TOKENS_FLOOR = 16000
# One transient 429/529 in ~700 calls must not void a paid run.
ANTHROPIC_MAX_RETRIES = 5


class ProviderUnavailable(Exception):
    """The provider cannot be used on this machine (a missing package)."""


class ProviderCallFailed(RuntimeError):
    """The provider answered HTTP 200 without a usable reply."""


def anthropic_client() -> Any:
    """The zero-arg client: ANTHROPIC_API_KEY, or the ``ant auth login`` profile.

    ``max_retries=ANTHROPIC_MAX_RETRIES`` with the SDK's backoff: the SDK retries
    only transient transport failures (connection errors, 408, 409, 429, 5xx).
    A retried call that succeeds is a genuine answer from the same model. A call
    that still fails after the retries raises, and ``MeteredAdapter`` counts it.
    Refusals, empty replies and replies from another model are HTTP 200, so the
    SDK never retries them; ``AnthropicAdapter`` raises on them and they count.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise ProviderUnavailable(
            "--provider anthropic needs the anthropic package, which is not a project"
            " dependency. Run with: uv run --with anthropic python"
            " examples/bench_rlm_repl_backends.py g2 ..."
        ) from exc
    return anthropic.Anthropic(max_retries=ANTHROPIC_MAX_RETRIES)


class AnthropicAdapter:
    """Claude Messages API adapter for the G2 harness only (not part of the library).

    Never sends ``temperature``, ``top_p``, ``top_k`` or ``thinking``: the model
    rejects sampling parameters and always thinks. No ``fallbacks``, so one model
    answers every call. A reply with no text, a refusal, or a reply from another
    model raises ``ProviderCallFailed``, which ``MeteredAdapter`` counts.
    """

    def __init__(self, model: str, client: Any) -> None:
        self.model = model
        self.client = client

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,  # noqa: ARG002 - the model rejects sampling parameters
    ) -> ModelResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] != "system"
        ]
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, ANTHROPIC_MAX_TOKENS_FLOOR),
            "messages": turns,
            "output_config": {"effort": ANTHROPIC_EFFORT},
        }
        if system:
            request["system"] = system
        response = self.client.messages.create(**request)
        stop = response.stop_reason
        if stop == "refusal":
            raise ProviderCallFailed(f"refusal ({getattr(response, 'stop_details', None)})")
        if response.model != self.model:
            raise ProviderCallFailed(f"answered by {response.model}, not {self.model}")
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise ProviderCallFailed(f"no text in the reply (stop_reason={stop})")
        usage = response.usage
        prompt = (
            usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0)
        )
        return ModelResponse(
            text=text,
            usage=Usage(
                prompt_tokens=prompt,
                completion_tokens=usage.output_tokens,
                total_tokens=prompt + usage.output_tokens,
            ),
            model_id=response.model,
            meta={"stop_reason": stop},
        )


PROVIDERS = {
    "openai_compat": OpenAICompatAdapter,
    "azure": AzureOpenAIAdapter,
    "anthropic": AnthropicAdapter,
}


def make_real_adapter_factory(
    provider: str, model: str
) -> Callable[[dict[str, Any], str], ModelAdapter]:
    """Raises ProviderUnavailable before any model call."""
    if provider == "anthropic":
        client = anthropic_client()
        return lambda _query, _backend: AnthropicAdapter(model, client)
    adapter_class = PROVIDERS[provider]
    return lambda _query, _backend: adapter_class(model=model)


class _G2ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(EXIT_REFUSED, f"{self.prog}: error: {message}\n")


def main_g2(argv: list[str]) -> int:
    parser = _G2ArgumentParser(prog="bench_rlm_repl_backends.py g2")
    parser.add_argument("--fake", action="store_true", help="scripted FakeAdapter, no model")
    parser.add_argument("--fake-sandbox-every", type=int, default=0)
    parser.add_argument("--provider", choices=sorted(PROVIDERS))
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path, help="new JSONL file, one record per run")
    parser.add_argument(
        "--smoke-query",
        metavar="TEXT",
        help="run TEXT (not a registered query) once on each arm over the corpus; no verdict",
    )
    args = parser.parse_args(argv)
    if args.fake and args.out:
        parser.error("--out is for real runs; a --fake run is not a G2 result")
    if args.smoke_query is not None and (args.out or args.fake):
        parser.error("--smoke-query takes --provider and --model only; it is not a G2 result")
    if args.out and args.out.exists():
        parser.error(f"--out {args.out} exists; a G2 run is never appended to or resumed")

    if not MONTY_AVAILABLE:
        print("ERROR: pydantic-monty is not installed.", file=sys.stderr)
        return EXIT_REFUSED
    if not args.fake and not (args.provider and args.model):
        parser.error("pass --fake, or --provider and --model")

    try:
        context, queries = load_g2()
    except InputsChanged as exc:
        print(f"REFUSED before any model call: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        if args.fake:
            make_adapter = make_fake_adapter_factory(queries, args.fake_sandbox_every)
        else:
            make_adapter = make_real_adapter_factory(args.provider, args.model)
    except ProviderUnavailable as exc:
        print(f"REFUSED before any model call: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if args.smoke_query is not None:
        return run_smoke(args.smoke_query, context, make_adapter)
    out = args.out.open("x", encoding="utf-8") if args.out else None

    def on_record(record: G2Record) -> None:
        print(
            f"{record.query_id} {record.backend:<6} {record.finish_reason or record.exception}"
            f" cells={record.cells} sandbox_err={record.sandbox_error_cells}",
            flush=True,
        )
        if out is not None:
            out.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            out.flush()

    try:
        records = run_g2(queries, context, make_adapter, on_record=on_record)
    finally:
        if out is not None:
            out.close()
    result, arms = verdict(records, queries, inputs_verified=True)
    print()
    print(format_g2_report(result, arms, self_check=args.fake))
    if args.fake and result.outcome != "invalid":
        return 0
    return EXIT_CODES[result.outcome]


SMOKE_BANNER = "SMOKE RUN (one unregistered query, both arms)"


class UsageTally:
    """Sums the usage of every successful ``complete()`` (smoke runs only)."""

    def __init__(self, inner: ModelAdapter) -> None:
        self.inner = inner
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        response = self.inner.complete(messages, **kwargs)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += response.usage.prompt_tokens
            self.completion_tokens += response.usage.completion_tokens
        return response


def run_smoke(
    text: str,
    context: Context,
    make_adapter: Callable[[dict[str, Any], str], ModelAdapter],
) -> int:
    """Run one unregistered query through the paired path and report each arm.

    It never computes or prints a G2 verdict. Exit 0 when both arms ran without
    raising and every model call succeeded, 2 otherwise.
    """
    query = {"id": "smoke", "category": "smoke", "query": text, "expected": ""}
    tallies: dict[str, UsageTally] = {}

    def make(q: dict[str, Any], backend: str) -> ModelAdapter:
        tallies[backend] = UsageTally(make_adapter(q, backend))
        return tallies[backend]

    print(f"{SMOKE_BANNER}\nquery: {text}\n", flush=True)
    records = run_g2([query], context, make)
    clean = True
    for record in records:
        tally = tallies[record.backend]
        clean &= record.exception is None and record.provider_errors == 0
        print(
            f"{record.backend:<6} finish={record.finish_reason or record.exception}"
            f" elapsed_s={record.elapsed_s:.1f} steps={record.steps} cells={record.cells}"
            f" sandbox_err={record.sandbox_error_cells} call_errors={record.provider_errors}"
            f" calls={tally.calls} prompt_tokens={tally.prompt_tokens}"
            f" completion_tokens={tally.completion_tokens} trace_tokens={record.tokens}"
        )
        print(f"       output: {record.output[:300]!r}")
    print(f"\n{SMOKE_BANNER}: this is not a G2 verdict.")
    return 0 if clean else EXIT_CODES["invalid"]


def run_g2_cli(argv: list[str]) -> int:
    try:
        return main_g2(argv)
    except SystemExit as exc:  # argparse: --help, or a refusal with EXIT_REFUSED
        return exc.code if isinstance(exc.code, int) else EXIT_REFUSED
    except Exception:  # noqa: BLE001 - a harness crash must not exit with an outcome code
        traceback.print_exc()
        return EXIT_CRASHED


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "g2":
        sys.exit(run_g2_cli(sys.argv[2:]))
    main()
