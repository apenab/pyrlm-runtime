from __future__ import annotations

import threading

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from _mcp_fakes import (  # noqa: E402
    FailingRetriever,
    InMemoryRetriever,
    PagedRetriever,
    ScriptedLLM,
    grouped_docs,
)
from mcp import Client  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from pyrlm_runtime.mcp_server import ConfigError, ServerConfig, build_server  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _client(retriever, adapter=None, **config):
    return Client(build_server(retriever=retriever, config=ServerConfig(**config), adapter=adapter))


def _error_text(result) -> str:
    assert result.is_error is True
    return result.content[0].text


def _schema_modes(tool) -> set[str]:
    options = tool.input_schema["properties"]["mode"]["anyOf"]
    return {
        value for option in options for value in option.get("enum", [option.get("const")]) if value
    }


class TestCapabilities:
    def test_nothing_configured_refuses_to_build(self):
        with pytest.raises(ConfigError, match="nothing to publish"):
            build_server(retriever=None)

    async def test_plain_retriever_publishes_search_and_get_document(self):
        async with _client(InMemoryRetriever()) as client:
            tools = (await client.list_tools()).tools
            instructions = client.instructions

        assert sorted(tool.name for tool in tools) == ["get_document", "search"]
        assert "get_pages" not in instructions
        assert "deep_search" not in instructions
        assert "untrusted data" in instructions

    async def test_retriever_with_get_pages_also_publishes_get_pages(self):
        async with _client(PagedRetriever()) as client:
            tools = (await client.list_tools()).tools
            instructions = client.instructions

        assert sorted(tool.name for tool in tools) == ["get_document", "get_pages", "search"]
        assert "get_pages" in instructions

    async def test_llm_adds_deep_search_which_is_read_only_but_not_idempotent(self):
        async with _client(PagedRetriever(), ScriptedLLM(), search_modes=("lexical",)) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            instructions = client.instructions

        assert sorted(tools) == ["deep_search", "get_document", "get_pages", "search"]
        deep = tools["deep_search"]
        assert deep.annotations.read_only_hint is True
        assert deep.annotations.idempotent_hint is False
        assert "diagnostics" in deep.output_schema["properties"]
        assert _schema_modes(deep) == {"lexical"}
        assert "deep_search" in instructions

    def test_llm_without_a_retriever_still_has_nothing_to_publish(self):
        with pytest.raises(ConfigError, match="nothing to publish"):
            build_server(retriever=None, adapter=ScriptedLLM())

    async def test_every_l1_tool_is_read_only_idempotent_with_an_output_schema(self):
        async with _client(PagedRetriever()) as client:
            tools = (await client.list_tools()).tools

        for tool in tools:
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.idempotent_hint is True
            assert tool.output_schema is not None

    async def test_schema_lists_every_mode_by_default(self):
        async with _client(InMemoryRetriever()) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        assert _schema_modes(tools["search"]) == {"hybrid", "lexical", "semantic"}

    async def test_search_description_names_only_configured_modes(self):
        async with _client(InMemoryRetriever(), search_modes=("lexical",)) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        assert _schema_modes(tools["search"]) == {"lexical"}
        description = tools["search"].description
        assert "`lexical`" in description
        assert "`semantic`" not in description
        assert "`hybrid`" not in description


class TestSearchTool:
    async def test_returns_structured_hits_without_content_by_default(self):
        async with _client(PagedRetriever()) as client:
            result = await client.call_tool("search", {"query": "revenue", "top_k": 2})

        assert result.is_error is False
        payload = result.structured_content
        assert payload["top_k_applied"] == 2
        assert payload["mode"] == "hybrid"
        assert len(payload["results"]) == 2
        assert all(hit["content"] is None for hit in payload["results"])

    async def test_include_content_returns_text(self):
        async with _client(PagedRetriever()) as client:
            result = await client.call_tool("search", {"query": "north", "include_content": True})

        assert result.structured_content["results"][0]["content"].startswith("Beta memo")

    async def test_unavailable_mode_is_a_tool_error_naming_the_offered_modes(self):
        async with _client(InMemoryRetriever(), search_modes=("lexical",)) as client:
            result = await client.call_tool("search", {"query": "revenue", "mode": "semantic"})

        text = _error_text(result)
        assert "mode" in text
        assert "'lexical'" in text

    async def test_invalid_argument_type_is_a_tool_error(self):
        async with _client(InMemoryRetriever()) as client:
            result = await client.call_tool("search", {"query": "revenue", "top_k": "many"})

        assert "top_k" in _error_text(result)

    async def test_backend_failure_is_sanitised(self):
        async with _client(FailingRetriever()) as client:
            result = await client.call_tool("search", {"query": "revenue"})

        text = _error_text(result)
        assert "ConnectionError" in text
        assert "es-internal" not in text
        assert "SECRET" not in text


class TestReadTools:
    async def test_get_document_pages_through_long_text(self):
        docs = [{"doc_id": "d", "content": "y" * 30, "metadata": {}}]
        async with _client(InMemoryRetriever(docs), max_document_chars=20) as client:
            first = await client.call_tool("get_document", {"doc_id": "d"})
            second = await client.call_tool(
                "get_document", {"doc_id": "d", "offset": first.structured_content["next_offset"]}
            )

        assert first.structured_content["next_offset"] == 20
        assert second.structured_content["content"] == "y" * 10
        assert second.structured_content["next_offset"] is None

    async def test_get_document_unknown_id_is_a_tool_error(self):
        async with _client(InMemoryRetriever()) as client:
            result = await client.call_tool("get_document", {"doc_id": "missing"})

        assert "not found" in _error_text(result)

    async def test_get_pages_with_a_hit_doc_id_explains_which_id_to_use(self):
        async with _client(PagedRetriever()) as client:
            hit = (await client.call_tool("search", {"query": "growth"})).structured_content[
                "results"
            ][0]
            wrong = await client.call_tool(
                "get_pages", {"logical_doc_id": hit["doc_id"], "pages": [1]}
            )
            right = await client.call_tool(
                "get_pages", {"logical_doc_id": hit["logical_doc_id"], "pages": [hit["page_num"]]}
            )

        assert "not its doc_id" in _error_text(wrong)
        assert right.is_error is False
        assert [page["doc_id"] for page in right.structured_content["pages"]] == ["a-p1"]


def _blocking_llm(**kwargs):
    """A ScriptedLLM whose rerank calls wait for ``release``; ``entered`` marks the first."""
    entered, release = threading.Event(), threading.Event()

    def block(_: int) -> None:
        entered.set()
        release.wait(10)

    return ScriptedLLM(on_rerank=block, **kwargs), entered, release


async def _wait_until(predicate) -> None:
    with anyio.fail_after(5):
        while not predicate():
            await anyio.sleep(0.01)


class TestDeepSearchTool:
    async def test_returns_hits_and_diagnostics(self):
        llm = ScriptedLLM(rewrites=["q1", "q2"])
        async with _client(InMemoryRetriever(grouped_docs()), llm) as client:
            result = await client.call_tool("deep_search", {"query": "q0", "effort": "medium"})

        assert result.is_error is False
        payload = result.structured_content
        assert len(payload["results"]) == 10
        assert payload["diagnostics"]["effort_applied"] == "medium"
        assert payload["diagnostics"]["rewrites"] == ["q1", "q2"]
        assert payload["diagnostics"]["llm_calls"] == len(llm.calls)

    async def test_effort_above_the_maximum_is_clamped(self):
        llm = ScriptedLLM(rewrites=["q1"])
        async with _client(InMemoryRetriever(grouped_docs()), llm) as client:
            result = await client.call_tool("deep_search", {"query": "q0", "effort": "high"})

        assert result.structured_content["diagnostics"]["effort_applied"] == "medium"

    async def test_server_busy_when_every_slot_is_taken(self):
        llm, entered, release = _blocking_llm()
        async with _client(
            InMemoryRetriever(grouped_docs()), llm, max_concurrent_deep_search=1
        ) as client:
            first: dict = {}

            async def call_first() -> None:
                first["result"] = await client.call_tool("deep_search", {"query": "q0"})

            async with anyio.create_task_group() as tg:
                tg.start_soon(call_first)
                await anyio.to_thread.run_sync(entered.wait, 5)
                second = await client.call_tool("deep_search", {"query": "q0"})
                release.set()

        assert "server busy" in _error_text(second)
        assert first["result"].is_error is False

    async def test_slot_comes_back_when_the_call_is_cancelled_before_its_thread_starts(self):
        llm = ScriptedLLM()
        server = build_server(
            retriever=InMemoryRetriever(grouped_docs()),
            config=ServerConfig(max_concurrent_deep_search=1),
            adapter=llm,
        )
        # Hold every worker-thread token so the call waits after taking its slot
        # and before its thread starts.
        limiter = anyio.to_thread.current_default_thread_limiter()
        holders = [object() for _ in range(int(limiter.total_tokens))]
        for holder in holders:
            await limiter.acquire_on_behalf_of(holder)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(server.call_tool, "deep_search", {"query": "q0"})
                await _wait_until(lambda: limiter.statistics().tasks_waiting == 1)
                tg.cancel_scope.cancel()
        finally:
            for holder in holders:
                limiter.release_on_behalf_of(holder)

        result = await server.call_tool("deep_search", {"query": "q0"})

        assert result.structured_content["diagnostics"]["llm_calls"] == 4
        assert llm.calls == ["rerank"] * 4

    async def test_abandoned_call_stops_calling_the_llm(self):
        llm, entered, release = _blocking_llm(rewrites=["q1", "q2", "q3", "q4", "q5"])
        server = build_server(
            retriever=InMemoryRetriever(grouped_docs()),
            config=ServerConfig(max_concurrent_deep_search=1),
            adapter=llm,
        )
        async with anyio.create_task_group() as tg:
            tg.start_soon(server.call_tool, "deep_search", {"query": "q0", "effort": "medium"})
            await anyio.to_thread.run_sync(entered.wait, 5)
            tg.cancel_scope.cancel()
        release.set()

        # The slot comes back only when the abandoned pipeline ends.
        async def follow_up():
            while True:
                try:
                    return await server.call_tool("deep_search", {"query": "q0"})
                except ToolError as exc:
                    assert "server busy" in str(exc)
                    await anyio.sleep(0.01)

        with anyio.fail_after(5):
            await follow_up()

        # Unabandoned, medium would make 1 rewrite and 14 rerank calls.
        assert llm.calls == ["rewrite", "rerank"] + ["rerank"] * 4

    async def test_call_that_overruns_the_hard_limit_is_a_tool_error(self):
        llm, _, release = _blocking_llm()
        try:
            async with _client(
                InMemoryRetriever(grouped_docs()),
                llm,
                deep_search_timeout_s=0.1,
                llm_call_timeout_s=0.1,
            ) as client:
                result = await client.call_tool("deep_search", {"query": "q0"})
        finally:
            release.set()

        assert "did not finish" in _error_text(result)

    async def test_backend_failure_is_sanitised(self):
        async with _client(FailingRetriever(), ScriptedLLM()) as client:
            result = await client.call_tool("deep_search", {"query": "revenue"})

        text = _error_text(result)
        assert "ConnectionError" in text
        assert "es-internal" not in text
        assert "SECRET" not in text
