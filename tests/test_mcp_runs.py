"""The rlm_run tools against real worker subprocesses (scenarios in ``_run_fakes``)."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from _mcp_fakes import PagedRetriever  # noqa: E402
from _run_fakes import (  # noqa: E402
    CHILD,
    ENV_NAMES,
    MARKER,
    RAISE,
    REPLIES,
    SCENARIO,
    SYSTEM_PROMPT,
)
from mcp import Client  # noqa: E402

from pyrlm_runtime.env_monty import MONTY_AVAILABLE  # noqa: E402
from pyrlm_runtime.mcp_server import ConfigError, ServerConfig, build_server  # noqa: E402
from pyrlm_runtime.mcp_server._run_worker import JsonlWriter, run  # noqa: E402
from pyrlm_runtime.mcp_server.runs import WORKER_ARGV, RunRegistry  # noqa: E402
from pyrlm_runtime.prompts import BASE_SYSTEM_PROMPT, build_system_prompt  # noqa: E402

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not MONTY_AVAILABLE, reason="pydantic-monty not installed"),
]

RUN_CONFIG = {
    "rlm_run_enabled": True,
    "adapter_factory": "_run_fakes:make_adapter",
    "retriever_factory": "_run_fakes:make_retriever",
}
DEADLINE_S = 15.0
STAND_IN = (sys.executable, str(Path(__file__).with_name("_stand_in_worker.py")))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def marker(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "worker.pid"
    monkeypatch.setenv(MARKER, str(path))
    return path


@pytest.fixture
def scenario(monkeypatch):
    def choose(name: str) -> None:
        monkeypatch.setenv(SCENARIO, name)

    return choose


@pytest.fixture
def run_cells(tmp_path, monkeypatch):
    """Run the worker's agent in this process on scripted model replies.

    Returns the summaries of its ``repl_exec`` steps, as a client reads them.
    """

    def go(replies: list[str], **overrides) -> list[dict]:
        monkeypatch.setenv(SCENARIO, "script")
        monkeypatch.setenv(REPLIES, json.dumps(replies))
        request = {
            "config": ServerConfig(**{**RUN_CONFIG, **overrides}).model_dump(mode="json"),
            "query": "q",
            "context": None,
            "max_steps": len(replies) + 2,
            "max_total_tokens": 1_000_000,
            "cache_dir": str(tmp_path / "cache"),
            "sys_path": [],
        }
        stream = io.StringIO()
        run(request, JsonlWriter(stream))
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        return [
            event["step"]
            for event in events
            if event["event"] == "step" and event["step"]["kind"] == "repl_exec"
        ]

    return go


def _cell(code: str) -> str:
    return f"```python\n{code}\n```"


def _client(retriever=None, **overrides) -> Client:
    config = ServerConfig(**{**RUN_CONFIG, **overrides})
    return Client(build_server(retriever=retriever, config=config))


def _payload(result) -> dict:
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


def _error_text(result) -> str:
    assert result.is_error is True
    return result.content[0].text


def _worker_pid(marker: Path) -> int | None:
    text = marker.read_text() if marker.exists() else ""
    return int(text) if text else None


@pytest.fixture
def child(tmp_path, monkeypatch):
    """Path where a ``child_*`` scenario writes its child's pid; kills that child afterwards."""
    path = tmp_path / "child.pid"
    monkeypatch.setenv(CHILD, str(path))
    yield path
    pid = _worker_pid(path)
    if pid is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _until(predicate, what: str) -> None:
    deadline = time.monotonic() + DEADLINE_S
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting until {what}")
        await anyio.sleep(0.02)


async def _worker_blocked(marker: Path) -> int:
    await _until(lambda: _worker_pid(marker) is not None, "the worker calls the model")
    pid = _worker_pid(marker)
    assert pid is not None
    return pid


class TestCapabilities:
    async def test_rlm_tools_join_the_retrieval_tools_with_their_annotations(self):
        async with _client(PagedRetriever()) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            instructions = client.instructions

        assert sorted(tools) == [
            "get_document",
            "get_pages",
            "rlm_run",
            "rlm_run_cancel",
            "rlm_run_status",
            "search",
        ]
        hints = {
            name: (
                tools[name].annotations.read_only_hint,
                tools[name].annotations.idempotent_hint,
                tools[name].annotations.open_world_hint,
            )
            for name in ("rlm_run", "rlm_run_status", "rlm_run_cancel")
        }
        assert hints == {
            "rlm_run": (False, False, False),
            "rlm_run_status": (True, True, False),
            "rlm_run_cancel": (False, True, False),
        }
        for name in hints:
            assert "next_action" in tools[name].output_schema["properties"]
        assert "rlm_run" in instructions

    async def test_llm_only_server_publishes_only_the_rlm_tools(self):
        async with _client(retriever_factory=None) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert sorted(tools) == ["rlm_run", "rlm_run_cancel", "rlm_run_status"]
        schema = tools["rlm_run"].input_schema
        assert "context" in schema["required"]
        assert schema["properties"]["context"]["type"] == "string"
        assert "no document index" in tools["rlm_run"].description
        assert "context" in _error_text(result)

    async def test_rlm_factory_alone_publishes_the_rlm_tools(self):
        async with _client(
            adapter_factory=None, retriever_factory=None, rlm_factory="_run_fakes:make_rlm"
        ) as client:
            tools = sorted(tool.name for tool in (await client.list_tools()).tools)

        assert tools == ["rlm_run", "rlm_run_cancel", "rlm_run_status"]

    def test_disabled_by_default(self):
        config = ServerConfig(**{**RUN_CONFIG, "rlm_run_enabled": False})

        with pytest.raises(ConfigError, match="nothing to publish"):
            build_server(retriever=None, config=config)

    def test_live_retriever_the_worker_cannot_rebuild_is_refused(self):
        config = ServerConfig(rlm_run_enabled=True, adapter_factory="_run_fakes:make_adapter")

        with pytest.raises(ConfigError, match="cannot rebuild the retriever"):
            build_server(retriever=PagedRetriever(), config=config)

    def test_llm_the_worker_cannot_build_is_refused(self):
        config = ServerConfig(rlm_run_enabled=True, retriever_factory="_run_fakes:make_retriever")

        with pytest.raises(ConfigError, match="needs an LLM"):
            build_server(retriever=None, config=config)

    @pytest.mark.parametrize(
        "settings, warns",
        [
            ({**RUN_CONFIG}, False),
            ({**RUN_CONFIG, "repl_backend": "python", "allow_unsafe_python_repl": True}, True),
            (
                {
                    "rlm_run_enabled": True,
                    "rlm_factory": "_run_fakes:make_rlm",
                    "repl_backend": "monty",
                    "allow_unsafe_python_repl": True,
                },
                True,
            ),
        ],
        ids=["guard-off", "guard-on-python-backend", "guard-on-factory-monty"],
    )
    def test_unsafe_repl_guard_logs_a_start_up_warning(self, caplog, settings, warns):
        with caplog.at_level(logging.WARNING, logger="pyrlm_runtime.mcp_server"):
            build_server(retriever=None, config=ServerConfig(**settings))

        assert ("ALLOW_UNSAFE_PYTHON_REPL is set" in caplog.text) is warns


class TestRequestValidation:
    @pytest.mark.parametrize(
        "arguments, message",
        [
            ({"query": "  "}, "query must not be empty"),
            ({"query": "q", "context": "123456"}, "context has 6 characters; the limit is 5"),
            ({"query": "123456"}, "query has 6 characters; the limit is 5"),
        ],
    )
    async def test_rejected_before_any_worker_starts(self, marker, arguments, message):
        async with _client(max_context_chars=5, max_query_chars=5) as client:
            result = await client.call_tool("rlm_run", arguments)

        assert message in _error_text(result)
        assert not marker.exists()


class TestRunLifecycle:
    async def test_quick_run_answers_in_the_first_call(self):
        async with _client(rlm_max_steps=5, rlm_max_total_tokens=5_000) as client:
            result = await client.call_tool(
                "rlm_run", {"query": "q", "max_steps": 50, "max_total_tokens": 10**9}
            )

        payload = _payload(result)
        assert result.is_error is False
        assert payload["status"] == "completed"
        assert payload["answer"] == "alpha"
        assert payload["documents_read"] == ["a-p1"]
        assert payload["next_action"] is None
        assert payload["error"] is None
        assert payload["trace"] is None
        progress = payload["progress"]
        assert (progress["root_steps"], progress["max_steps"], progress["subcalls"]) == (2, 5, 0)
        assert progress["tokens_used"] == 30
        assert progress["max_total_tokens"] == 5_000

    async def test_the_final_summary_call_is_not_a_root_step(self, scenario, monkeypatch):
        scenario("script")
        monkeypatch.setenv(REPLIES, json.dumps([_cell("x = 1")] * 2 + ["summed up"]))
        async with _client() as client:
            result = await client.call_tool("rlm_run", {"query": "q", "max_steps": 2})

        payload = _payload(result)
        assert payload["answer"] == "summed up"
        assert payload["progress"]["root_steps"] == 2

    async def test_progress_counts_the_subcalls_the_policy_limits(self, scenario, monkeypatch):
        scenario("script")
        replies = [_cell('a = llm_query("one")\nb = llm_query("two")\nprint(a, b)'), "x", "y"]
        monkeypatch.setenv(REPLIES, json.dumps(replies))
        async with _client() as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        payload = _payload(result)
        assert payload["status"] == "completed"
        assert payload["progress"]["subcalls"] == 2

    async def test_slow_run_hands_out_a_run_id_and_the_long_poll_returns_at_completion(
        self, scenario
    ):
        scenario("slow_answer")
        async with _client(rlm_sync_wait_s=0, rlm_status_max_wait_s=20) as client:
            first = _payload(await client.call_tool("rlm_run", {"query": "q"}))
            started = time.monotonic()
            result = await client.call_tool(
                "rlm_run_status", {"run_id": first["run_id"], "wait_s": 20, "include_trace": True}
            )
            waited = time.monotonic() - started

        assert first["status"] == "running"
        assert first["answer"] is None
        assert first["run_id"] in first["next_action"]
        assert "rlm_run_status" in first["next_action"]
        final = _payload(result)
        assert final["status"] == "completed"
        assert final["answer"] == "alpha"
        assert final["next_action"] is None
        assert waited < 10
        assert [step["kind"] for step in final["trace"]] == ["root_call", "repl_exec", "root_call"]
        assert all("cache_key" not in step for step in final["trace"])

    async def test_wait_returns_when_the_run_ends_on_the_oldest_anyio_mcp_allows(self, monkeypatch):
        # anyio 4.9's from_thread.run_sync takes no token argument.
        run_sync = anyio.from_thread.run_sync
        monkeypatch.setattr(
            anyio.from_thread, "run_sync", lambda func, *args: run_sync(func, *args)
        )
        registry = RunRegistry(ServerConfig(**RUN_CONFIG))
        try:
            run_id = registry.start(query="q", context=None, max_steps=3, max_total_tokens=1000)
            started = time.monotonic()
            await registry.wait(run_id, DEADLINE_S)
            waited = time.monotonic() - started
            status = registry.snapshot(run_id).status
        finally:
            registry.shutdown()

        assert status == "completed"
        assert waited < DEADLINE_S / 3

    async def test_a_result_already_received_wins_over_a_later_cancel(self, scenario, marker):
        scenario("answer_then_hang")
        async with _client() as client:
            answered = _payload(await client.call_tool("rlm_run", {"query": "q"}))
            pid = _worker_pid(marker)
            cancelled = await client.call_tool("rlm_run_cancel", {"run_id": answered["run_id"]})

        assert (answered["status"], answered["answer"]) == ("completed", "alpha")
        assert cancelled.is_error is False
        assert _payload(cancelled) == answered
        assert pid is not None and not _alive(pid)

    async def test_hard_timeout_kills_the_worker(self, scenario):
        scenario("block")
        started = time.monotonic()
        async with _client(rlm_timeout_s=0.5, rlm_sync_wait_s=DEADLINE_S) as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        payload = _payload(result)
        assert result.is_error is True
        assert payload["status"] == "timeout"
        assert "exceeded 0.5 s" in payload["error"]
        assert time.monotonic() - started < 10

    async def test_cancel_kills_the_worker_and_is_idempotent(self, scenario, marker):
        scenario("block")
        async with _client(rlm_sync_wait_s=0) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            pid = await _worker_blocked(marker)
            first = await client.call_tool("rlm_run_cancel", {"run_id": run_id})
            second = await client.call_tool("rlm_run_cancel", {"run_id": run_id})

        assert first.is_error is True
        assert _payload(first)["status"] == "cancelled"
        assert _payload(first)["error"] == "cancelled by the client"
        assert not _alive(pid)
        assert second.is_error is True
        assert _payload(second) == _payload(first)

    async def test_lease_expires_when_nobody_polls(self, scenario, marker):
        scenario("block")
        async with _client(rlm_sync_wait_s=0, run_lease_s=1.5) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            pid = await _worker_blocked(marker)
            await _until(lambda: not _alive(pid), "the lease kills the worker")
            result = await client.call_tool("rlm_run_status", {"run_id": run_id, "wait_s": 5})

        assert _payload(result)["status"] == "cancelled"
        assert "lease expired" in _payload(result)["error"]

    async def test_a_waiting_status_call_keeps_the_lease(self, scenario):
        scenario("block")
        async with _client(rlm_sync_wait_s=0, run_lease_s=0.4, rlm_status_max_wait_s=1.5) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            started = time.monotonic()
            result = await client.call_tool("rlm_run_status", {"run_id": run_id, "wait_s": 5})
            waited = time.monotonic() - started
            await client.call_tool("rlm_run_cancel", {"run_id": run_id})

        assert _payload(result)["status"] == "running"
        assert waited >= 1.4

    async def test_cancelled_handler_kills_the_worker_whose_id_never_left(self, scenario, marker):
        scenario("block")
        async with _client(rlm_sync_wait_s=DEADLINE_S) as client:
            async with anyio.create_task_group() as group:
                group.start_soon(client.call_tool, "rlm_run", {"query": "q"})
                pid = await _worker_blocked(marker)
                group.cancel_scope.cancel()

            await _until(lambda: not _alive(pid), "the worker is killed")

    async def test_full_slots_answer_server_busy_until_a_run_exits(self, scenario, marker):
        scenario("block")
        async with _client(rlm_sync_wait_s=0, max_concurrent_runs=1) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            busy = await client.call_tool("rlm_run", {"query": "q"})
            await _worker_blocked(marker)
            await client.call_tool("rlm_run_cancel", {"run_id": run_id})
            again = await client.call_tool("rlm_run", {"query": "q"})
            await client.call_tool("rlm_run_cancel", {"run_id": _payload(again)["run_id"]})

        assert "server busy" in _error_text(busy)
        assert _payload(again)["status"] == "running"

    @pytest.mark.parametrize("kind", ["child_exec", "child_fork"])
    async def test_cancel_kills_the_workers_children_and_frees_the_slot(
        self, scenario, child, kind
    ):
        scenario(kind)
        async with _client(rlm_sync_wait_s=0, max_concurrent_runs=1) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            await _until(lambda: _worker_pid(child) is not None, "the worker starts a child")
            cancelled = await client.call_tool("rlm_run_cancel", {"run_id": run_id})
            await _until(lambda: not _alive(_worker_pid(child)), "the child is killed")
            scenario("answer")
            again = _payload(await client.call_tool("rlm_run", {"query": "q"}))
            result = await client.call_tool(
                "rlm_run_status", {"run_id": again["run_id"], "wait_s": DEADLINE_S}
            )

        assert _payload(cancelled)["status"] == "cancelled"
        assert _payload(result)["status"] == "completed"

    async def test_a_long_answer_is_cut_to_fit_the_response_cap(self, scenario, monkeypatch):
        scenario("script")
        monkeypatch.setenv(REPLIES, json.dumps(["FINAL: " + "x" * 100_000]))
        async with _client(max_response_chars=2_000) as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        payload = _payload(result)
        assert (payload["status"], payload["truncated"]) == ("completed", True)
        assert payload["answer"] and set(payload["answer"]) == {"x"}
        assert len(result.content[0].text) <= 2_000

    async def test_the_oldest_trace_steps_go_first_to_fit_the_response_cap(
        self, scenario, monkeypatch
    ):
        scenario("script")
        monkeypatch.setenv(REPLIES, json.dumps([_cell('print("y" * 400)')] * 3))
        async with _client(max_response_chars=2_000) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            result = await client.call_tool(
                "rlm_run_status", {"run_id": run_id, "include_trace": True}
            )

        payload = _payload(result)
        assert (payload["answer"], payload["truncated"]) == ("done", True)
        assert 0 < len(payload["trace"]) < 7
        assert payload["trace"][-1]["code"] == "FINAL: done"
        assert len(result.content[0].text) <= 2_000

    async def test_worker_that_dies_without_a_result_fails(self, scenario):
        scenario("die")
        async with _client() as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert result.is_error is True
        assert _payload(result)["status"] == "failed"
        assert _payload(result)["error"] == "the run worker exited unexpectedly (exit code 7)"

    async def test_unknown_and_expired_run_ids_get_the_same_error(self):
        async with _client(run_ttl_s=0.3) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            unknown = _error_text(await client.call_tool("rlm_run_status", {"run_id": "nope"}))
            cancel_unknown = _error_text(
                await client.call_tool("rlm_run_cancel", {"run_id": "nope"})
            )
            results = []

            async def poll() -> bool:
                results.append(
                    await client.call_tool("rlm_run_status", {"run_id": run_id, "wait_s": 0})
                )
                return results[-1].is_error

            deadline = time.monotonic() + DEADLINE_S
            while not await poll():
                assert time.monotonic() < deadline, "the finished run was never forgotten"
                await anyio.sleep(0.05)

        assert unknown.endswith(": run not found or expired")
        assert cancel_unknown.endswith(": run not found or expired")
        assert _error_text(results[-1]) == unknown
        assert results[0].is_error is False


class TestWorkerRules:
    async def test_python_backend_from_a_factory_is_refused(self):
        async with _client(rlm_factory="_run_fakes:make_python_rlm") as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert _payload(result)["status"] == "failed"
        assert "PYRLM_MCP_ALLOW_UNSAFE_PYTHON_REPL" in _payload(result)["error"]

    async def test_factory_returning_something_else_fails_the_run(self):
        async with _client(rlm_factory="_run_fakes:make_not_an_rlm") as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert _payload(result)["status"] == "failed"
        assert _payload(result)["error"] == "rlm_factory did not return an RLM"

    async def test_a_failed_model_call_fails_the_run_with_a_safe_message(
        self, scenario, monkeypatch
    ):
        scenario("script")
        monkeypatch.setenv(REPLIES, json.dumps([RAISE]))
        async with _client() as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert _payload(result)["status"] == "failed"
        assert _payload(result)["error"] == (
            "the LLM call failed (RuntimeError); details are in the server log"
        )

    async def test_server_cell_timeout_overrides_the_factory_limits(self, scenario):
        scenario("nap")
        async with _client(rlm_factory="_run_fakes:make_rlm", rlm_cell_timeout_s=0.2) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q"}))["run_id"]
            result = await client.call_tool(
                "rlm_run_status", {"run_id": run_id, "include_trace": True}
            )

        payload = _payload(result)
        assert payload["answer"] == "rested"
        [cell] = [step for step in payload["trace"] if step["kind"] == "repl_exec"]
        assert "time limit exceeded" in cell["error"], payload["trace"]

    async def test_the_worker_gets_the_backend_keys_but_not_the_bearer_token(
        self, tmp_path, monkeypatch
    ):
        names_file = tmp_path / "env.json"
        monkeypatch.setenv(ENV_NAMES, str(names_file))
        monkeypatch.setenv("PYRLM_MCP_BEARER_TOKEN", "bearer-secret")
        monkeypatch.setenv("PYRLM_MCP_LLM_API_KEY", "llm-key")
        async with _client() as client:
            await client.call_tool("rlm_run", {"query": "q"})

        names = json.loads(names_file.read_text())
        assert "PYRLM_MCP_LLM_API_KEY" in names
        assert "PYRLM_MCP_BEARER_TOKEN" not in names

    async def test_worker_prints_never_reach_stdout_or_the_jsonl_channel(self, scenario, capfd):
        scenario("noisy")
        async with _client() as client:
            result = await client.call_tool("rlm_run", {"query": "q"})

        assert _payload(result)["answer"] == "alpha"
        captured = capfd.readouterr()
        assert "forged" not in captured.out
        assert "forged" in captured.err


def test_worker_exits_when_its_parent_closes_stdin(tmp_path, monkeypatch, marker):
    monkeypatch.setenv(SCENARIO, "block")
    config = ServerConfig(**RUN_CONFIG)
    request = {
        "config": config.model_dump(mode="json"),
        "query": "q",
        "context": None,
        "max_steps": 3,
        "max_total_tokens": 1000,
        "cache_dir": str(tmp_path / "cache"),
        "sys_path": sys.path,
    }
    proc = subprocess.Popen(WORKER_ARGV, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        proc.stdin.write(json.dumps(request).encode() + b"\n")
        proc.stdin.flush()
        deadline = time.monotonic() + DEADLINE_S
        while _worker_pid(marker) is None:
            assert proc.poll() is None, "the worker exited before calling the model"
            assert time.monotonic() < deadline, "the worker never called the model"
            time.sleep(0.02)
        proc.stdin.close()

        assert proc.wait(timeout=5) != 0
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


def test_agent_searches_get_the_server_scope_and_reads_are_recorded():
    from pyrlm_runtime.mcp_server._run_worker import RecordingRetriever
    from pyrlm_runtime.mcp_server.service import RetrievalService

    raw = PagedRetriever()
    read: list[str] = []
    service = RetrievalService(raw, ServerConfig(base_filters={"doc_id": "a"}, max_top_k=2))
    retriever = RecordingRetriever(service, raw, read.append)

    hits = retriever.hybrid_search("revenue", top_k=40, filters={"doc_id": "b"})
    retriever.get("a-p1")
    retriever.get_pages("a", pages=[2])

    assert raw.calls[-1] == (
        "hybrid_search",
        {"query": "revenue", "top_k": 2, "filters": {"doc_id": "a"}},
    )
    assert {hit["logical_doc_id"] for hit in hits} == {"a"}
    assert read == ["a-p1", "a"]
    assert not hasattr(retriever, "list_logical_doc_ids")


def test_agent_page_and_listing_reads_get_the_server_size_limits():
    from pyrlm_runtime.mcp_server._run_worker import RecordingRetriever
    from pyrlm_runtime.mcp_server.service import InvalidRequest, RetrievalService

    class SizeSpy(PagedRetriever):
        def get_pages(self, logical_doc_id, **kwargs):
            self.calls.append(("get_pages", kwargs))
            return super().get_pages(logical_doc_id, **kwargs)

        def get_pages_text(self, logical_doc_id, **kwargs):
            self.calls.append(("get_pages_text", kwargs))
            return "text"

        def get_logical_document(self, logical_doc_id, *, max_pages=2000):
            self.calls.append(("get_logical_document", {"max_pages": max_pages}))
            return {"doc_id": logical_doc_id, "content": "c"}

        def list_logical_doc_ids(self, *, max_docs=10000):
            self.calls.append(("list_logical_doc_ids", {"max_docs": max_docs}))
            return ["a"]

    raw = SizeSpy()
    retriever = RecordingRetriever(RetrievalService(raw, ServerConfig(max_pages=3)), raw, print)
    huge = 100_000

    retriever.get_pages("a", pages=[1], radius=huge, max_pages=huge)
    retriever.get_pages_text("a", radius=-5, max_pages=huge)
    retriever.get_logical_document("a", max_pages=huge)
    retriever.list_logical_doc_ids(max_docs=huge)
    with pytest.raises(InvalidRequest, match="between 1 and 3 page numbers"):
        retriever.get_pages("a", pages=[1, 2, 3, 4])

    assert raw.calls == [
        ("get_pages", {"pages": [1], "radius": 3, "max_pages": 3}),
        ("get_pages_text", {"pages": None, "radius": 0, "max_pages": 3}),
        ("get_logical_document", {"max_pages": 2000}),
        ("list_logical_doc_ids", {"max_docs": 10_000}),
    ]


def test_an_agent_read_that_finds_nothing_is_not_recorded():
    from pyrlm_runtime.mcp_server._run_worker import RecordingRetriever
    from pyrlm_runtime.mcp_server.service import RetrievalService

    raw = PagedRetriever()
    read: list[str] = []
    retriever = RecordingRetriever(RetrievalService(raw, ServerConfig()), raw, read.append)

    assert retriever.get_pages("nope", pages=[1]) == []
    retriever.get_pages("a", pages=[1])

    assert read == ["a"]


class TestAgentDataRules:
    def test_denied_metadata_cannot_be_filtered_on_or_read(self, run_cells):
        steps = run_cells(
            [
                _cell('es_search("revenue", filters={"ssn": "111-22-3333"})'),
                _cell('print([hit["metadata"] for hit in es_search("revenue")])'),
                _cell('print(es_get("a-p1")["metadata"])'),
                _cell('print([page["metadata"] for page in es_get_pages("a", pages=[1])])'),
            ],
            retriever_factory="_run_fakes:make_sensitive_retriever",
            metadata_denylist=("ssn",),
        )

        assert "filter key 'ssn' is not allowed" in steps[0]["error"]
        for step in steps[1:]:
            assert step["error"] is None
            assert "'doc_id': 'a'" in step["output"]
            assert "ssn" not in step["output"]

    def test_searches_follow_the_servers_filter_keys_and_modes(self, run_cells):
        steps = run_cells(
            [
                _cell('es_hybrid_search("revenue", filters={"page_num": 1})'),
                _cell('es_search("revenue")'),
                _cell('print(len(es_hybrid_search("revenue", filters={"doc_id": "a"})))'),
            ],
            search_modes=("hybrid",),
            filterable_fields=("doc_id",),
        )

        assert "filter key 'page_num' is not allowed" in steps[0]["error"]
        assert "search mode 'lexical' is not available" in steps[1]["error"]
        assert (steps[2]["error"], steps[2]["output"]) == (None, "2\n")


class TestAgentSearchModes:
    """Before its first cell the agent learns which of its searches fail on this server."""

    SEARCHES = {
        "es_search": 'es_search("revenue")',
        "es_vector_search": 'es_vector_search("revenue")',
        "es_hybrid_search": 'es_hybrid_search("revenue")',
        "es_hybrid_doc_search": 'es_hybrid_doc_search("revenue")',
        "es_hybrid_search_in_doc": 'es_hybrid_search_in_doc("a", "revenue")',
        "es_get_pages": 'es_get_pages("a", pages=[1])',
    }
    LIBRARY_PROMPT = build_system_prompt(
        BASE_SYSTEM_PROMPT, retriever_available=True, repl_backend="monty"
    )

    @pytest.mark.parametrize(
        ("modes", "note"),
        [
            pytest.param(
                ("lexical",),
                "\n\n## Search modes on this server\n\n"
                "This server allows only these search modes: lexical. Search with es_search. "
                "These functions raise an error here, so never call them, even where other "
                "instructions recommend them: es_hybrid_search, es_hybrid_doc_search, "
                "es_hybrid_search_in_doc, es_vector_search. "
                "The other es_* functions do not depend on the search mode.\n",
                id="lexical-only",
            ),
            pytest.param(
                ("lexical", "hybrid"),
                "\n\n## Search modes on this server\n\n"
                "This server allows only these search modes: lexical, hybrid. Search with "
                "es_search, es_hybrid_search, es_hybrid_doc_search, es_hybrid_search_in_doc. "
                "These functions raise an error here, so never call them, even where other "
                "instructions recommend them: es_vector_search. "
                "The other es_* functions do not depend on the search mode.\n",
                id="lexical-default-without-semantic",
            ),
            pytest.param(("hybrid", "lexical", "semantic"), "", id="every-mode"),
        ],
    )
    async def test_the_prompt_names_exactly_the_searches_that_fail(
        self, modes, note, scenario, monkeypatch, tmp_path
    ):
        prompt_file = tmp_path / "system_prompt.txt"
        monkeypatch.setenv(SYSTEM_PROMPT, str(prompt_file))
        scenario("script")
        monkeypatch.setenv(
            REPLIES, json.dumps([_cell(f"x = {call}") for call in self.SEARCHES.values()])
        )
        async with _client(search_modes=modes) as client:
            run_id = _payload(await client.call_tool("rlm_run", {"query": "q", "max_steps": 10}))[
                "run_id"
            ]
            result = await client.call_tool(
                "rlm_run_status", {"run_id": run_id, "include_trace": True}
            )

        assert prompt_file.read_text() == self.LIBRARY_PROMPT + note
        cells = [step for step in _payload(result)["trace"] if step["kind"] == "repl_exec"]
        failed = [
            name
            for name, cell in zip(self.SEARCHES, cells, strict=True)
            if cell["error"] is not None
        ]
        hybrid = ["es_hybrid_search", "es_hybrid_doc_search", "es_hybrid_search_in_doc"]
        assert (
            failed
            == {
                ("lexical",): ["es_vector_search", *hybrid],
                ("lexical", "hybrid"): ["es_vector_search"],
                ("hybrid", "lexical", "semantic"): [],
            }[modes]
        )


class TestAgentErrors:
    def test_backend_and_llm_errors_reach_the_agent_without_their_details(self, run_cells):
        steps = run_cells(
            [
                _cell('es_search("revenue")'),
                _cell('es_get("a-p1")'),
                _cell("es_list_logical_doc_ids()"),
                _cell('answer = llm_query("hi")'),
                RAISE,
                _cell("1 / 0"),
            ],
            retriever_factory="_run_fakes:make_failing_retriever",
        )

        errors = [step["error"] for step in steps]
        assert errors == [
            "RuntimeError: the retrieval backend failed (ConnectionError); "
            "details are in the server log",
            "RuntimeError: the retrieval backend failed (ConnectionError); "
            "details are in the server log",
            "RuntimeError: the retrieval backend failed (ConnectionError); "
            "details are in the server log",
            "RuntimeError: the LLM call failed (RuntimeError); details are in the server log",
            "ZeroDivisionError: division by zero",
        ]

    def test_an_unknown_id_is_still_a_key_error(self, run_cells):
        steps = run_cells(
            [_cell('try:\n    es_get("nope")\nexcept KeyError:\n    print("missing")')]
        )

        assert (steps[0]["error"], steps[0]["output"]) == (None, "missing\n")


class TestWorkerProtocol:
    """The registry against a stand-in worker that breaks the protocol."""

    @pytest.fixture
    def stand_in(self, tmp_path):
        """Start one run of the stand-in worker in ``mode``; return its registry, run id and pid."""
        registries: list[RunRegistry] = []
        pid_file = tmp_path / "stand-in.pid"

        def start(mode: str, **overrides) -> tuple[RunRegistry, str, int]:
            config = ServerConfig(**{**RUN_CONFIG, "rlm_timeout_s": 60, **overrides})
            registry = RunRegistry(config, worker_argv=[*STAND_IN, str(pid_file), mode])
            registries.append(registry)
            run_id = registry.start(query="q", context="c", max_steps=1, max_total_tokens=10)
            deadline = time.monotonic() + DEADLINE_S
            while _worker_pid(pid_file) is None:
                assert time.monotonic() < deadline, "the stand-in worker never started"
                time.sleep(0.02)
            return registry, run_id, _worker_pid(pid_file)

        yield start
        for registry in registries:
            registry.shutdown()

    @staticmethod
    def _settled(registry: RunRegistry, run_id: str):
        deadline = time.monotonic() + DEADLINE_S
        while (snapshot := registry.snapshot(run_id)).status == "running":
            assert time.monotonic() < deadline, "the run is still running"
            time.sleep(0.02)
        return snapshot

    def test_a_result_ends_the_run_even_when_the_worker_hangs(self, stand_in):
        registry, run_id, pid = stand_in("result_then_hang")

        snapshot = self._settled(registry, run_id)

        assert (snapshot.status, snapshot.answer) == ("completed", "a")
        assert not _alive(pid)

    def test_a_result_with_an_unknown_finish_reason_is_ignored(self, stand_in):
        registry, run_id, _ = stand_in("bad_result")

        snapshot = self._settled(registry, run_id)

        assert snapshot.status == "failed"
        assert snapshot.error == "the run worker exited unexpectedly (exit code 0)"
        assert snapshot.answer is None

    @pytest.mark.parametrize("mode", ["worst_answer", "worst_error"])
    def test_a_run_with_every_field_at_its_largest_fits_the_response_cap(self, stand_in, mode):
        registry, run_id, _ = stand_in(mode)

        self._settled(registry, run_id)
        snapshot = registry.snapshot(run_id, include_trace=True)

        text = json.dumps(snapshot.model_dump(mode="json"), ensure_ascii=False)
        assert len(text) <= ServerConfig().max_response_chars
        assert snapshot.truncated is True
        if mode == "worst_answer":
            assert (snapshot.status, snapshot.documents_read) == ("completed", [])
            assert snapshot.answer and len(snapshot.answer) < ServerConfig().max_response_chars
        else:
            assert (snapshot.status, snapshot.error) == ("failed", "e" * 2_000)
            assert snapshot.documents_read[0] == "001" + "d" * 509
            assert all(len(doc_id) <= 512 for doc_id in snapshot.documents_read)

    @pytest.fixture
    def escaped(self, stand_in, tmp_path):
        """Start a stand-in whose child left its group; return registry, run id, worker pid."""
        child_file = tmp_path / "stand-in.pid.child"

        def start(mode: str) -> tuple[RunRegistry, str, int]:
            registry, run_id, pid = stand_in(mode)
            deadline = time.monotonic() + DEADLINE_S
            while _worker_pid(child_file) is None:
                assert time.monotonic() < deadline, "the stand-in never forked its child"
                time.sleep(0.02)
            return registry, run_id, pid

        yield start
        child = _worker_pid(child_file)
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)

    def test_a_cancelled_run_ends_while_an_escaped_child_writes_to_its_pipe(self, escaped):
        registry, run_id, pid = escaped("escaped_chatter")

        registry.cancel(run_id)
        snapshot = self._settled(registry, run_id)
        time.sleep(1.0)  # the child forges its result half a second after the worker died

        assert (snapshot.status, snapshot.answer) == ("cancelled", None)
        assert registry.snapshot(run_id).status == "cancelled"
        assert not _alive(pid)

    def test_the_worker_group_is_never_signalled_after_the_worker_is_reaped(
        self, escaped, monkeypatch
    ):
        late: list[int] = []
        killpg = os.killpg

        def checked_killpg(pgid: int, sig: int) -> None:
            try:
                os.kill(pgid, 0)  # succeeds while the worker lives or is an unreaped zombie
            except ProcessLookupError:
                late.append(pgid)
            killpg(pgid, sig)

        monkeypatch.setattr(os, "killpg", checked_killpg)
        registry, run_id, pid = escaped("escaped_silent")

        registry.cancel(run_id)
        snapshot = self._settled(registry, run_id)
        registry.shutdown()

        assert snapshot.status == "cancelled"
        assert late == []

    def test_a_line_longer_than_the_limit_fails_the_run(self, stand_in):
        registry, run_id, pid = stand_in("long_line", max_response_chars=100)

        snapshot = self._settled(registry, run_id)

        assert snapshot.status == "failed"
        assert snapshot.error == "the run worker wrote a line longer than 66136 bytes"
        assert snapshot.answer is None
        assert not _alive(pid)


def test_final_state_prefers_a_result_then_a_kill_then_an_error():
    from pyrlm_runtime.mcp_server.runs import _final_state

    kill = ("cancelled", "cancelled by the client")
    answered = {"finish_reason": "completed", "answer": "a"}

    assert _final_state(answered, kill, "boom", -9) == ("completed", None)
    assert _final_state({"finish_reason": "bogus"}, kill, "boom", -9) == kill
    assert _final_state(None, None, "boom", 1) == ("failed", "boom")
    assert _final_state(None, None, None, 7) == (
        "failed",
        "the run worker exited unexpectedly (exit code 7)",
    )
