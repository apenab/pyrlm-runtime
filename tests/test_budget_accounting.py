"""Regression tests for budget and token accounting (issue #50)."""

from __future__ import annotations

from pyrlm_runtime import Context, Policy, RLM
from pyrlm_runtime.adapters import FakeAdapter
from pyrlm_runtime.adapters.base import ModelResponse, Usage
from pyrlm_runtime.policy import MaxTokensExceeded


class _MeteredAdapter(FakeAdapter):
    """FakeAdapter that assigns fixed token usage to every adapter call."""

    def __init__(
        self,
        *,
        script: list[str] | None = None,
        rules=None,
        tokens_per_call: int = 10,
    ) -> None:
        super().__init__(script=script, rules=rules)
        self.tokens_per_call = tokens_per_call
        self.spent = 0

    def complete(self, messages, *, max_tokens=512, temperature=0.0) -> ModelResponse:
        response = super().complete(messages, max_tokens=max_tokens, temperature=temperature)
        self.spent += self.tokens_per_call
        return ModelResponse(
            text=response.text,
            usage=Usage(
                prompt_tokens=self.tokens_per_call - 1,
                completion_tokens=1,
                total_tokens=self.tokens_per_call,
            ),
        )


def test_policy_record_tokens_and_subcall_tokens_track_overflow() -> None:
    policy = Policy(max_total_tokens=15, max_subcall_tokens=12)

    assert policy.record_tokens(10) is False
    assert policy.total_tokens == 10

    policy.reserve_subcall_tokens(5)
    sub_exc, total_exc = policy.record_subcall_tokens(8, reserved_tokens=5)
    assert sub_exc is False
    assert total_exc is True
    assert policy.subcall_tokens == 8
    assert policy.total_tokens == 18

    sub_exc2, total_exc2 = policy.record_subcall_tokens(6)
    assert sub_exc2 is True
    assert total_exc2 is True
    assert policy.subcall_tokens == 14
    assert policy.total_tokens == 24


def test_recursive_child_budget_overflow_charges_parent_and_stops(tmp_path) -> None:
    """Issue #50 (1): a child run that overflows max_total_tokens must roll its
    spent tokens into the parent policy and end the parent with budget_exceeded.
    """
    adapter = _MeteredAdapter(
        script=[
            "```python\nanswer = llm_query('sub task')\n```",
            "```python\nx = 1\n```",  # child step 1
            "FINAL: child partial",  # child step 2 (overflows child budget 15)
            "FINAL: should not run",  # parent must not make another root call
        ],
        tokens_per_call=10,
    )
    policy = Policy(max_total_tokens=25)
    rlm = RLM(
        adapter=adapter,
        policy=policy,
        recursive_subcalls=True,
        recursion_impl="child",
        cache_dir=tmp_path / "cache",
    )

    output, trace = rlm.run("q", Context.from_text("ctx"))

    assert output == "child partial"
    assert adapter.spent == 30
    assert policy.total_tokens == 30
    assert trace.total_tokens == 30
    assert trace.finish_reason == "budget_exceeded"


def test_single_shot_subcall_budget_overflow_charges_policy_and_stops(tmp_path) -> None:
    adapter = _MeteredAdapter(
        script=[
            "```python\nanswer = llm_query('sub task')\n```",
            "sub answer",
            "FINAL: should not run",
        ],
        tokens_per_call=10,
    )
    policy = Policy(max_total_tokens=15)
    rlm = RLM(
        adapter=adapter,
        policy=policy,
        recursive_subcalls=False,
        cache_dir=tmp_path / "cache",
    )

    output, trace = rlm.run("q", Context.from_text("ctx"))

    assert output == "sub answer"
    assert adapter.spent == 20
    assert policy.total_tokens == 20
    assert trace.total_tokens == 20
    assert trace.finish_reason == "budget_exceeded"


def test_trace_total_tokens_excludes_cache_hit_subcalls(tmp_path) -> None:
    """Issue #50 (3a): a cache-hit subcall did not invoke the adapter and must
    not inflate Trace.total_tokens.
    """
    adapter = _MeteredAdapter(
        script=[
            "```python\na = llm_query('same')\nb = llm_query('same')\nanswer = a + ':' + b\n```",
            "cached_val",
            "FINAL_VAR: answer",
        ],
        tokens_per_call=10,
    )
    rlm = RLM(adapter=adapter, cache_dir=tmp_path / "cache")

    output, trace = rlm.run("q", Context.from_text("ctx"))

    assert output == "cached_val:cached_val"
    assert any(step.cache_hit for step in trace.steps)
    assert adapter.spent == 30
    assert trace.total_tokens == 30


def test_whitespace_max_steps_summary_is_recorded_and_charged(tmp_path) -> None:
    """Issue #50 (3b): a whitespace-only max_steps summary call still spent
    adapter tokens and must be counted in both trace and policy.
    """
    adapter = _MeteredAdapter(
        script=[
            "```python\nprint('from stdout')\n```",
            "   \n  ",  # whitespace max_steps summary
        ],
        tokens_per_call=10,
    )
    policy = Policy(max_steps=1)
    rlm = RLM(adapter=adapter, policy=policy, cache_dir=tmp_path / "cache")

    output, trace = rlm.run("q", Context.from_text("ctx"))

    assert output == "from stdout"
    assert trace.finish_reason == "max_steps"
    assert adapter.spent == 20
    assert policy.total_tokens == 20
    assert trace.total_tokens == 20


class _ForkFailingAfterOneChildCallAdapter(_MeteredAdapter):
    """Allows the fork child's first root call to succeed, then raises
    MaxTokensExceeded on the fork child's second root call.
    """

    def complete(self, messages, *, max_tokens=512, temperature=0.0) -> ModelResponse:
        prompt = "\n".join(m.get("content", "") for m in messages)
        if "sub-RLM" in prompt and "[REPL Result]" in prompt:
            raise MaxTokensExceeded("max_total_tokens exceeded")
        return super().complete(messages, max_tokens=max_tokens, temperature=temperature)


def test_failed_fork_child_records_and_charges_spent_tokens(tmp_path) -> None:
    """Issue #50 (3c): a failed fork-path recursive subcall must record the
    tokens already spent by the child instead of recording 0.
    """
    adapter = _ForkFailingAfterOneChildCallAdapter(
        script=[
            "```python\nres = llm_query('sub task')\nanswer = 'OK:' + res\n```",
            "```python\nx = 1\n```",  # fork step 1 succeeds (10), then step 2 raises
            "FINAL_VAR: answer",
        ],
        tokens_per_call=10,
    )
    policy = Policy(max_recursion_depth=2)
    rlm = RLM(
        adapter=adapter,
        policy=policy,
        recursive_subcalls=True,
        recursion_impl="fork",
        cache_dir=tmp_path / "cache",
    )

    output, trace = rlm.run("q", Context.from_text("ctx"))

    assert output.startswith("OK:[SUBCALL_LIMIT]")
    [rec_step] = [s for s in trace.steps if s.kind == "recursive_subcall"]
    assert rec_step.error is not None
    assert rec_step.usage is not None and rec_step.usage.total_tokens == 10
    assert adapter.spent == 30
    assert trace.total_tokens == 30
    assert policy.total_tokens == 30
