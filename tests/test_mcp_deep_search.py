from __future__ import annotations

import copy
import threading
import time

import pytest

pytest.importorskip("mcp")

from _mcp_fakes import InMemoryRetriever, ScriptedLLM, grouped_docs  # noqa: E402

from pyrlm_runtime.mcp_server.config import ConfigError, ServerConfig  # noqa: E402
from pyrlm_runtime.mcp_server.deep_search import (  # noqa: E402
    DeadlineAdapter,
    DeepSearchService,
    PipelineStopped,
)
from pyrlm_runtime.mcp_server.service import InvalidRequest  # noqa: E402

REWRITES = [f"q{group}" for group in range(1, 11)]


def _raise(_: int) -> None:
    raise RuntimeError("LLM down")


def _service(retriever, llm, **config) -> DeepSearchService:
    return DeepSearchService(retriever, llm, ServerConfig(**config))


def _searched(retriever) -> list[tuple[str, int]]:
    return sorted((call["query"], call["top_k"]) for _, call in retriever.calls)


def _ids(response) -> list[str]:
    return [hit.doc_id for hit in response.results]


class TestEffort:
    @pytest.mark.parametrize(
        "effort, rewrites, top_n, pool_size, rerank_calls",
        [
            ("low", 0, 50, 50, 4),
            ("medium", 5, 25, 150, 14),
            ("high", 10, 50, 400, 39),
        ],
    )
    def test_each_level_searches_and_spends_what_its_profile_says(
        self, effort, rewrites, top_n, pool_size, rerank_calls
    ):
        retriever = InMemoryRetriever(grouped_docs())
        llm = ScriptedLLM(rewrites=REWRITES)

        response = _service(retriever, llm, deep_search_max_effort="high").search(
            "q0", effort=effort
        )

        diagnostics = response.diagnostics
        assert diagnostics.effort_applied == effort
        assert diagnostics.rewrites == REWRITES[:rewrites]
        assert _searched(retriever) == sorted(
            (query, top_n) for query in ["q0", *REWRITES[:rewrites]]
        )
        assert diagnostics.pool_size == pool_size
        assert llm.calls.count("rerank") == rerank_calls
        assert diagnostics.llm_calls == len(llm.calls) == rerank_calls + (1 if rewrites else 0)
        assert diagnostics.degraded is None
        assert len(response.results) == 10

    def test_default_effort_is_low(self):
        llm = ScriptedLLM(rewrites=REWRITES)

        response = _service(InMemoryRetriever(grouped_docs()), llm).search("q0")

        assert response.diagnostics.effort_applied == "low"
        assert "rewrite" not in llm.calls

    def test_effort_above_the_maximum_is_clamped(self):
        llm = ScriptedLLM(rewrites=REWRITES)

        response = _service(InMemoryRetriever(grouped_docs()), llm).search("q0", effort="high")

        assert response.diagnostics.effort_applied == "medium"
        assert len(response.diagnostics.rewrites) == 5

    def test_configured_default_effort_applies_when_the_client_names_none(self):
        service = _service(
            InMemoryRetriever(grouped_docs()),
            ScriptedLLM(rewrites=REWRITES),
            deep_search_default_effort="medium",
        )

        assert service.search("q0").diagnostics.effort_applied == "medium"

    def test_unknown_effort_is_rejected_before_any_llm_call(self):
        llm = ScriptedLLM()

        with pytest.raises(InvalidRequest, match="effort"):
            _service(InMemoryRetriever(), llm).search("revenue", effort="extreme")
        assert llm.calls == []


class TestPool:
    def test_original_query_hits_lead_the_pool_and_survive_the_cut(self):
        retriever = InMemoryRetriever(grouped_docs())
        original_top = [hit["doc_id"] for hit in retriever.search("q0", top_k=50)]

        # "[1]" keeps every rerank window in place, so results show the pool order.
        response = _service(
            retriever, ScriptedLLM(rewrites=REWRITES), deep_search_max_effort="high"
        ).search("q0", effort="high", top_k=50)

        assert response.diagnostics.pool_size == 400
        assert _ids(response) == original_top

    def test_rewrites_equal_to_the_query_or_each_other_are_searched_once(self):
        retriever = InMemoryRetriever(grouped_docs())
        llm = ScriptedLLM(rewrites=["q0", "q1", "q1", "q2"])

        response = _service(retriever, llm).search("q0", effort="medium")

        assert response.diagnostics.rewrites == ["q1", "q2"]
        assert _searched(retriever) == [("q0", 25), ("q1", 25), ("q2", 25)]

    def test_retriever_hits_are_not_mutated(self):
        retriever = InMemoryRetriever(grouped_docs(groups=2))
        before = copy.deepcopy(retriever.search("q0", top_k=50))

        _service(retriever, ScriptedLLM(rerank="[2] > [1]")).search("q0", include_content=True)

        assert retriever.search("q0", top_k=50) == before

    def test_base_filters_scope_every_search_of_the_fan_out(self):
        retriever = InMemoryRetriever(grouped_docs())

        _service(retriever, ScriptedLLM(rewrites=REWRITES), base_filters={"tenant": "a"}).search(
            "q0", effort="medium", filters={"year": 2024}
        )

        assert len(retriever.calls) == 6
        assert all(call["filters"] == {"year": 2024, "tenant": "a"} for _, call in retriever.calls)

    def test_disallowed_filter_is_rejected_before_any_llm_call(self):
        llm = ScriptedLLM(rewrites=REWRITES)

        with pytest.raises(InvalidRequest, match="filter key"):
            _service(InMemoryRetriever(), llm, filterable_fields=()).search(
                "revenue", effort="medium", filters={"ssn": "1"}
            )
        assert llm.calls == []


class TestDegradation:
    @pytest.mark.parametrize(
        "llm",
        [
            pytest.param(
                ScriptedLLM(on_rewrite=_raise),
                id="rewrite-raises",
            ),
            pytest.param(ScriptedLLM(rewrite_text=""), id="rewrite-empty"),
            pytest.param(ScriptedLLM(rewrites=[]), id="rewrite-empty-list"),
        ],
    )
    def test_no_rewrites_continue_as_low(self, llm):
        retriever = InMemoryRetriever(grouped_docs())

        response = _service(retriever, llm).search("q0", effort="medium")

        diagnostics = response.diagnostics
        assert diagnostics.degraded == "rewrite_failed"
        assert diagnostics.rewrites == []
        assert diagnostics.effort_applied == "medium"
        assert _searched(retriever) == [("q0", 50)]
        assert diagnostics.pool_size == 50
        assert len(response.results) == 10

    def test_rerank_failure_returns_the_pool_in_retrieval_order(self):
        def fail_on_second(call: int) -> None:
            if call == 2:
                raise RuntimeError("rerank backend down")

        retriever = InMemoryRetriever(grouped_docs())
        original_top = [hit["doc_id"] for hit in retriever.search("q0", top_k=10)]
        llm = ScriptedLLM(rewrites=REWRITES, rerank="[2] > [1]", on_rerank=fail_on_second)

        response = _service(retriever, llm).search("q0", effort="medium")

        assert response.diagnostics.degraded == "rerank_failed"
        assert response.diagnostics.llm_calls == 3
        assert _ids(response) == original_top

    def test_llm_error_text_never_reaches_the_response(self):
        def fail(_: int) -> None:
            raise RuntimeError("401 for key sk-SECRET at https://llm-internal.corp")

        llm = ScriptedLLM(on_rewrite=fail, on_rerank=fail)

        response = _service(InMemoryRetriever(grouped_docs()), llm).search("q0", effort="medium")

        dumped = response.model_dump_json()
        assert "SECRET" not in dumped
        assert "llm-internal" not in dumped
        assert response.diagnostics.degraded == "rerank_failed"


class TestDeadlineAndCancel:
    def test_deadline_stops_new_llm_calls_and_returns_retrieval_order(self):
        llm = ScriptedLLM(rewrites=REWRITES, on_rewrite=lambda _: time.sleep(0.3))

        response = _service(
            InMemoryRetriever(grouped_docs()), llm, deep_search_timeout_s=0.2
        ).search("q0", effort="medium")

        assert llm.calls == ["rewrite"]
        assert response.diagnostics.degraded == "rerank_failed"
        assert response.diagnostics.llm_calls == 1
        assert len(response.results) == 10

    def test_cancel_during_the_rewrite_stops_before_any_search(self):
        cancel = threading.Event()
        retriever = InMemoryRetriever(grouped_docs())
        llm = ScriptedLLM(rewrites=REWRITES, on_rewrite=lambda _: cancel.set())

        with pytest.raises(PipelineStopped):
            _service(retriever, llm).search("q0", effort="medium", cancel=cancel)

        assert llm.calls == ["rewrite"]
        assert retriever.calls == []

    def test_cancel_during_the_rerank_stops_the_remaining_windows(self):
        cancel = threading.Event()
        llm = ScriptedLLM(rewrites=REWRITES, on_rerank=lambda _: cancel.set())

        _service(InMemoryRetriever(grouped_docs()), llm).search(
            "q0", effort="medium", cancel=cancel
        )

        assert llm.calls == ["rewrite", "rerank"]

    def test_deadline_adapter_counts_only_calls_it_lets_through(self):
        cancel = threading.Event()
        llm = ScriptedLLM()
        guarded = DeadlineAdapter(llm, cancel=cancel)

        guarded.complete([{"role": "user", "content": "x"}])
        cancel.set()
        with pytest.raises(PipelineStopped):
            guarded.complete([{"role": "user", "content": "x"}])

        assert guarded.calls == 1
        assert len(llm.calls) == 1


class TestRewritePrompt:
    def test_default_prompt_names_the_count_and_keeps_its_json_example(self):
        llm = ScriptedLLM(rewrites=REWRITES)

        _service(InMemoryRetriever(grouped_docs()), llm).search("q0", effort="medium")

        system, user = llm.messages[0]
        assert "exactly 5 alternative queries" in system["content"]
        assert '{"rewrites": ["...", "..."]}' in system["content"]
        assert "{n}" not in system["content"]
        assert user["content"] == "q0"

    def test_prompt_file_overrides_the_default(self, tmp_path):
        prompt = tmp_path / "rewrite.txt"
        prompt.write_text('Give {n} variants as {"rewrites": [...]}')
        llm = ScriptedLLM(rewrites=REWRITES)

        _service(InMemoryRetriever(grouped_docs()), llm, rewrite_prompt_file=str(prompt)).search(
            "q0", effort="medium"
        )

        assert llm.messages[0][0]["content"] == 'Give 5 variants as {"rewrites": [...]}'

    @pytest.mark.parametrize("content", [None, "  \n"])
    def test_missing_or_empty_prompt_file_fails_at_build(self, tmp_path, content):
        prompt = tmp_path / "rewrite.txt"
        if content is not None:
            prompt.write_text(content)

        with pytest.raises(ConfigError, match="rewrite prompt"):
            _service(InMemoryRetriever(), ScriptedLLM(), rewrite_prompt_file=str(prompt))


def test_cache_dir_answers_a_repeated_search_without_llm_calls(tmp_path):
    llm = ScriptedLLM(rewrites=REWRITES, rerank="[2] > [1]")
    service = _service(InMemoryRetriever(grouped_docs()), llm, cache_dir=str(tmp_path))

    first = service.search("q0", effort="medium")
    second = service.search("q0", effort="medium")

    assert first.diagnostics.llm_calls == 15
    assert second.diagnostics.llm_calls == 0
    assert _ids(second) == _ids(first)
