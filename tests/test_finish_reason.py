"""How a run ended and what it spent (RFC-0001 C-6, fact H14)."""

from __future__ import annotations

from typing import get_args

import pytest

from pyrlm_runtime import RLM, Context, FinishReason, Policy
from pyrlm_runtime.adapters import FakeAdapter
from pyrlm_runtime.adapters.base import ModelResponse, Usage
from pyrlm_runtime.events import RLMEvent


class _Listener:
    def __init__(self) -> None:
        self.events: list[RLMEvent] = []

    def handle(self, event: RLMEvent) -> None:
        self.events.append(event)


class _MeteredAdapter(FakeAdapter):
    """FakeAdapter that answers every call with a fixed usage and adds it up."""

    def __init__(self, script: list[str], tokens_per_call: int = 10) -> None:
        super().__init__(script=script)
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


def _run(adapter, tmp_path, **kwargs):
    listener = _Listener()
    rlm = RLM(adapter=adapter, event_listener=listener, cache_dir=tmp_path / "cache", **kwargs)
    output, trace = rlm.run("q", Context.from_text("some context"))
    [finished] = [e for e in listener.events if e.kind == "run_finished"]
    return output, trace, finished


CELL = "```python\nx = 1\nprint(x)\n```"
PROSE = "I am thinking about the problem without writing code."


@pytest.mark.parametrize(
    "script, kwargs, reason, output",
    [
        (["FINAL: the answer"], {}, "completed", "the answer"),
        (["FINAL: NO_ANSWER"], {}, "no_answer", "NO_ANSWER"),
        # The run stops on the step limit even though the closing summary has text.
        ([CELL, "best effort"], {"policy": Policy(max_steps=1)}, "max_steps", "best effort"),
        ([CELL], {"policy": Policy(max_steps=1), "conversation_history": False}, "max_steps", "1"),
        (["FINAL: late"], {"policy": Policy(max_total_tokens=5)}, "budget_exceeded", "late"),
        ([PROSE, PROSE], {"loop_collapse_limit": 2}, "loop_collapsed", "LOOP_COLLAPSED"),
    ],
)
def test_each_way_a_run_ends(tmp_path, script, kwargs, reason, output):
    out, trace, finished = _run(_MeteredAdapter(script), tmp_path, **kwargs)
    assert out == output
    assert trace.finish_reason == reason
    assert finished.finish_reason == reason


def test_finish_reason_values_are_the_rfc_set():
    assert set(get_args(FinishReason)) == {
        "completed",
        "no_answer",
        "max_steps",
        "budget_exceeded",
        "loop_collapsed",
    }


def test_trace_built_outside_a_run_has_no_finish_reason():
    from pyrlm_runtime import Trace

    assert Trace(steps=[]).finish_reason is None


def test_token_total_counts_plain_subcalls_once(tmp_path):
    adapter = _MeteredAdapter(
        ["```python\nr = llm_query('sub')\nprint(r)\n```", "sub answer", "FINAL: done"]
    )
    _, trace, finished = _run(adapter, tmp_path)
    assert adapter.spent == 30
    assert trace.total_tokens == 30
    assert finished.tokens_used == 30


@pytest.mark.parametrize("recursion_impl", ["child", "fork"])
def test_token_total_counts_recursive_subcalls_once(tmp_path, recursion_impl):
    adapter = _MeteredAdapter(
        [
            "```python\nr = llm_query('sub task')\n```",  # root step 1
            CELL,  # child step 1
            "FINAL: child done",  # child step 2
            "FINAL: done",  # root step 2
        ]
    )
    _, trace, finished = _run(
        adapter, tmp_path, recursive_subcalls=True, recursion_impl=recursion_impl
    )
    assert adapter.spent == 40
    assert trace.total_tokens == 40
    assert finished.tokens_used == 40


def test_token_total_counts_nested_recursion_once(tmp_path):
    adapter = _MeteredAdapter(
        [
            "```python\nr = llm_query('level one')\n```",  # root step 1
            "```python\ns = llm_query('level two')\n```",  # depth-1 child step 1
            "FINAL: leaf",  # depth-2 child step 1
            "FINAL: middle",  # depth-1 child step 2
            "FINAL: done",  # root step 2
        ]
    )
    policy = Policy(max_recursion_depth=3)
    _, trace, finished = _run(
        adapter, tmp_path, policy=policy, recursive_subcalls=True, max_recursion_depth=3
    )
    assert adapter.spent == 50
    assert trace.total_tokens == 50
    assert finished.tokens_used == 50
    # The parent's budget is charged what the subtree spent, not the inflated sum.
    [outer] = [s for s in trace.steps if s.kind == "recursive_subcall" and s.depth == 1]
    assert outer.usage is not None and outer.usage.total_tokens == 30


def test_json_keeps_the_step_list_shape_and_drops_finish_reason(tmp_path):
    import json

    from pyrlm_runtime import Trace

    _, trace, _ = _run(_MeteredAdapter(["FINAL: the answer"]), tmp_path)
    raw = trace.to_json()
    assert isinstance(json.loads(raw), list)
    restored = Trace.from_json(raw)
    assert restored.finish_reason is None
    assert restored.total_tokens == trace.total_tokens


def _legacy_key(text: str, *, recursive: bool) -> str:
    # The on-disk key format of pyrlm-runtime <= 1.0.3, written out literally:
    # these entries exist in users' .rlm_cache directories.
    mode = "recursive" if recursive else "simple"
    return f"model=_MeteredAdapter|max_tokens=1024|mode={mode}|text={text}"


def test_recursive_entries_cached_before_the_token_fix_are_not_reused(tmp_path):
    from pyrlm_runtime import FileCache
    from pyrlm_runtime.cache import CacheRecord

    # A depth-1 subtree that really cost 30 tokens, cached with the old,
    # inflated total.
    FileCache(tmp_path / "cache").set(
        _legacy_key("level one", recursive=True),
        CacheRecord(
            text="stale", usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=40)
        ),
    )
    adapter = _MeteredAdapter(
        [
            "```python\nr = llm_query('level one')\n```",
            "```python\ns = llm_query('level two')\n```",
            "FINAL: leaf",
            "FINAL: middle",
            "FINAL: done",
        ]
    )
    _, trace, _ = _run(
        adapter,
        tmp_path,
        policy=Policy(max_recursion_depth=3),
        recursive_subcalls=True,
        max_recursion_depth=3,
    )
    assert not any(step.cache_hit for step in trace.steps)
    assert trace.total_tokens == adapter.spent == 50


def test_single_call_entries_from_before_the_token_fix_still_hit(tmp_path):
    from pyrlm_runtime import FileCache
    from pyrlm_runtime.cache import CacheRecord

    FileCache(tmp_path / "cache").set(
        _legacy_key("sub", recursive=False),
        CacheRecord(
            text="cached", usage=Usage(prompt_tokens=9, completion_tokens=1, total_tokens=10)
        ),
    )
    adapter = _MeteredAdapter(["```python\nr = llm_query('sub')\n```", "FINAL: done"])
    _, trace, _ = _run(adapter, tmp_path)
    [hit] = [step for step in trace.steps if step.cache_hit]
    assert hit.output == "cached"
