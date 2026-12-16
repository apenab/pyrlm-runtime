"""MCP adapter: publishes the retrieval service as MCP tools.

Tools are published by capability (see ``_TOOL_MATRIX``): a tool whose
requirements the configuration does not meet is not registered, and the
server instructions only mention registered tools.
"""

from __future__ import annotations

import enum
import json
import logging
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from pyrlm_runtime import RetrieverProtocol, __version__
from pyrlm_runtime.adapters import ModelAdapter

from . import prompts
from .config import ConfigError, ServerConfig
from .deep_search import DeepSearchService, PipelineStopped
from .runs import FAILURE_STATUSES, RunRegistry
from .schemas import (
    DeepSearchResponse,
    DocumentResponse,
    PagesResponse,
    RLMRunResponse,
    SearchResponse,
)
from .security import sanitize_error
from .service import InvalidRequest, RetrievalService, ServerBusy, ServiceError, TimedOut

logger = logging.getLogger("pyrlm_runtime.mcp_server")


class Capability(enum.Enum):
    """What the server was given, which decides the tools it publishes."""

    RETRIEVER = "retriever"
    PAGE_READER = "page_reader"
    LLM = "llm"
    RLM = "rlm"


_READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
# Each call spends LLM tokens on the server: not idempotent, so clients do not retry it.
_PAID = ToolAnnotations(read_only_hint=True, idempotent_hint=False, open_world_hint=False)
# Starts a paid agent run: a retry starts a second one.
_RUN = ToolAnnotations(read_only_hint=False, idempotent_hint=False, open_world_hint=False)
# Changes a run's state, but cancelling twice ends the same way.
_RUN_CANCEL = ToolAnnotations(read_only_hint=False, idempotent_hint=True, open_world_hint=False)


@dataclass(frozen=True)
class _ToolSpec:
    name: str
    needs: frozenset[Capability]
    annotations: ToolAnnotations
    instruction: str


_TOOL_MATRIX: tuple[_ToolSpec, ...] = (
    _ToolSpec("search", frozenset({Capability.RETRIEVER}), _READ_ONLY, prompts.SEARCH_INSTRUCTION),
    _ToolSpec(
        "get_document",
        frozenset({Capability.RETRIEVER}),
        _READ_ONLY,
        prompts.GET_DOCUMENT_INSTRUCTION,
    ),
    _ToolSpec(
        "get_pages",
        frozenset({Capability.RETRIEVER, Capability.PAGE_READER}),
        _READ_ONLY,
        prompts.GET_PAGES_INSTRUCTION,
    ),
    _ToolSpec(
        "deep_search",
        frozenset({Capability.RETRIEVER, Capability.LLM}),
        _PAID,
        prompts.DEEP_SEARCH_INSTRUCTION,
    ),
    _ToolSpec("rlm_run", frozenset({Capability.RLM}), _RUN, prompts.RLM_RUN_INSTRUCTION),
    _ToolSpec("rlm_run_status", frozenset({Capability.RLM}), _READ_ONLY, ""),
    _ToolSpec("rlm_run_cancel", frozenset({Capability.RLM}), _RUN_CANCEL, ""),
)


def build_server(
    *,
    retriever: RetrieverProtocol | None,
    config: ServerConfig | None = None,
    adapter: ModelAdapter | None = None,
) -> MCPServer:
    """Build an MCP server that publishes the tools ``retriever`` and ``adapter`` can serve.

    ``search`` and ``get_document`` need a retriever; ``get_pages`` also needs
    the retriever to have a ``get_pages`` method; ``deep_search`` needs a
    retriever and an LLM ``adapter`` (see :func:`build_adapter`). The ``rlm_run``
    tools need ``config.rlm_run_enabled`` and a configuration from which the
    worker subprocess can rebuild the agent. Serve the result with
    :func:`run_server`, or mount :func:`build_asgi_app` in an ASGI app; calling
    the SDK's ``run`` or ``streamable_http_app`` directly skips the security
    checks.

    Raises:
        ConfigError: no tool can be published, ``rewrite_prompt_file``
            cannot be read, or ``rlm_run`` is enabled but its worker could not
            rebuild the agent.
    """
    config = config or ServerConfig()
    capabilities: set[Capability] = set()
    service: RetrievalService | None = None
    if retriever is not None:
        service = RetrievalService(retriever, config)
        capabilities.add(Capability.RETRIEVER)
        if service.supports_pages:
            capabilities.add(Capability.PAGE_READER)
    if adapter is not None:
        capabilities.add(Capability.LLM)
    if config.rlm_run_enabled:
        _check_rebuildable(config, retriever)
        capabilities.add(Capability.RLM)

    published = [spec for spec in _TOOL_MATRIX if spec.needs <= capabilities]
    if not published:
        raise ConfigError(
            "nothing to publish: configure a retriever (PYRLM_MCP_ES_HOST or "
            "PYRLM_MCP_RETRIEVER_FACTORY)"
        )

    server = MCPServer(
        config.name,
        instructions=prompts.server_instructions(
            [spec.instruction for spec in published if spec.instruction]
        ),
        version=__version__,
        log_level=config.log_level,
    )
    handlers: dict[str, tuple[Callable[..., Any], str]] = {}
    if service is not None:
        handlers.update(_retrieval_handlers(service, config))
    if retriever is not None and adapter is not None:
        deep = DeepSearchService(retriever, adapter, config)
        handlers["deep_search"] = _deep_search_handler(deep, config)
    if Capability.RLM in capabilities:
        if config.allow_unsafe_python_repl:
            logger.warning(
                "ALLOW_UNSAFE_PYTHON_REPL is set: rlm_run may run generated code with exec() "
                "in the python REPL (REPL_BACKEND=python, or an RLM_FACTORY RLM with "
                "repl_backend='python'); a prompt injection in an indexed document can "
                "then run code in the worker"
            )
        handlers.update(_run_handlers(RunRegistry(config), config))
    for spec in published:
        handler, description = handlers[spec.name]
        server.add_tool(
            handler,
            name=spec.name,
            description=description,
            annotations=spec.annotations,
            structured_output=True,
        )

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    return server


def _check_rebuildable(config: ServerConfig, retriever: RetrieverProtocol | None) -> None:
    """Fail unless the ``rlm_run`` worker can rebuild the agent from ``config`` alone.

    The worker is a separate process: it cannot use the live objects passed to
    :func:`build_server`, only factories and settings named in ``config``.
    """
    if config.rlm_factory is not None:
        return
    if config.llm_provider is None and config.adapter_factory is None:
        raise ConfigError(
            "rlm_run needs an LLM its worker can build: set PYRLM_MCP_LLM_MODEL, "
            "PYRLM_MCP_ADAPTER_FACTORY or PYRLM_MCP_RLM_FACTORY"
        )
    if retriever is not None and config.elasticsearch is None and config.retriever_factory is None:
        raise ConfigError(
            "rlm_run's worker cannot rebuild the retriever passed to build_server: set "
            "PYRLM_MCP_ES_HOST, PYRLM_MCP_RETRIEVER_FACTORY or PYRLM_MCP_RLM_FACTORY"
        )


def _retrieval_handlers(
    service: RetrievalService, config: ServerConfig
) -> dict[str, tuple[Callable[..., Any], str]]:
    def search(
        query: str,
        mode: Literal["hybrid", "lexical", "semantic"] | None = None,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        include_content: bool = False,
    ) -> SearchResponse:
        with _tool_call("search"):
            return service.search(
                query, mode=mode, top_k=top_k, filters=filters, include_content=include_content
            )

    # The schema's mode enum lists only the offered modes. The annotation is
    # replaced with a type object, which the SDK uses as is.
    search.__annotations__["mode"] = Literal[tuple(config.search_modes)] | None  # ty: ignore[invalid-type-form]

    def get_document(
        doc_id: str, offset: int = 0, max_chars: int | None = None
    ) -> DocumentResponse:
        with _tool_call("get_document"):
            return service.get_document(doc_id, offset=offset, max_chars=max_chars)

    def get_pages(logical_doc_id: str, pages: list[int], radius: int = 0) -> PagesResponse:
        with _tool_call("get_pages"):
            return service.get_pages(logical_doc_id, pages=pages, radius=radius)

    return {
        "search": (search, prompts.search_description(config.search_modes)),
        "get_document": (get_document, prompts.GET_DOCUMENT_DESCRIPTION),
        "get_pages": (get_pages, prompts.GET_PAGES_DESCRIPTION),
    }


class _Slots:
    """Non-blocking counter of running ``deep_search`` pipelines.

    Full means "server busy" at once: anyio's ``CapacityLimiter`` would queue
    the request instead, and it frees its token when the waiter is cancelled,
    while the abandoned thread is still running.
    """

    def __init__(self, limit: int) -> None:
        self._lock = threading.Lock()
        self._free = limit

    def acquire(self) -> _Lease | None:
        with self._lock:
            if self._free == 0:
                return None
            self._free -= 1
        return _Lease(self)

    def _release(self) -> None:
        with self._lock:
            self._free += 1


class _Lease:
    """One slot, given back exactly once.

    The worker thread gives it back when the pipeline ends. A request
    cancelled before its thread starts never runs the thread (anyio checkpoints
    before handing the job over, and skips a job cancelled while queued), so
    the handler gives it back instead. ``start`` and ``release_if_not_started``
    decide under a lock which of the two owns the slot.
    """

    def __init__(self, slots: _Slots) -> None:
        self._slots = slots
        self._lock = threading.Lock()
        self._started = False
        self._released = False

    def start(self) -> bool:
        """Claim the slot for the thread; False when the handler already gave it back."""
        with self._lock:
            if self._released:
                return False
            self._started = True
            return True

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._slots._release()

    def release_if_not_started(self) -> None:
        with self._lock:
            if self._started or self._released:
                return
            self._released = True
        self._slots._release()


def _deep_search_handler(
    deep: DeepSearchService, config: ServerConfig
) -> tuple[Callable[..., Any], str]:
    slots = _Slots(config.max_concurrent_deep_search)
    # The pipeline stops starting LLM calls at deep_search_timeout_s; one call
    # may still be running, bounded by llm_call_timeout_s for openai_compat.
    hard_timeout_s = config.deep_search_timeout_s + config.llm_call_timeout_s

    async def deep_search(
        query: str,
        top_k: int = 10,
        effort: Literal["low", "medium", "high"] | None = None,
        mode: Literal["hybrid", "lexical", "semantic"] | None = None,
        filters: dict[str, Any] | None = None,
        include_content: bool = False,
    ) -> DeepSearchResponse:
        with _tool_call("deep_search"):
            lease = slots.acquire()
            if lease is None:
                raise ServerBusy(
                    "server busy: too many deep_search calls are running; retry in a few seconds"
                )
            cancel = threading.Event()

            def run() -> DeepSearchResponse:
                if not lease.start():
                    raise PipelineStopped("cancelled before start")
                try:
                    return deep.search(
                        query,
                        top_k=top_k,
                        effort=effort,
                        mode=mode,
                        filters=filters,
                        include_content=include_content,
                        cancel=cancel,
                    )
                finally:
                    lease.release()

            try:
                with anyio.move_on_after(hard_timeout_s):
                    return await anyio.to_thread.run_sync(run, abandon_on_cancel=True)
                raise TimedOut(f"deep_search did not finish within {hard_timeout_s:.0f} s")
            finally:
                cancel.set()
                lease.release_if_not_started()

    deep_search.__annotations__["mode"] = Literal[tuple(config.search_modes)] | None  # ty: ignore[invalid-type-form]
    return deep_search, prompts.DEEP_SEARCH_DESCRIPTION


def _run_handlers(
    registry: RunRegistry, config: ServerConfig
) -> dict[str, tuple[Callable[..., Any], str]]:
    has_retriever = (
        config.rlm_factory is not None
        or config.elasticsearch is not None
        or config.retriever_factory is not None
    )

    async def rlm_run(
        query: str,
        context: str | None = None,
        max_steps: int | None = None,
        max_total_tokens: int | None = None,
    ) -> Annotated[CallToolResult, RLMRunResponse]:
        with _tool_call("rlm_run"):
            if not query.strip():
                raise InvalidRequest("query must not be empty")
            if len(query) > config.max_query_chars:
                raise InvalidRequest(
                    f"query has {len(query)} characters; the limit is {config.max_query_chars}"
                )
            if context is not None and len(context) > config.max_context_chars:
                raise InvalidRequest(
                    f"context has {len(context)} characters; the limit is "
                    f"{config.max_context_chars}"
                )
            run_id = registry.start(
                query=query,
                context=context,
                max_steps=_clamp(max_steps, config.rlm_max_steps),
                max_total_tokens=_clamp(max_total_tokens, config.rlm_max_total_tokens),
            )
            handed = False
            try:
                await registry.wait(run_id, config.rlm_sync_wait_s)
                result = _run_result(registry.snapshot(run_id))
                handed = True
                return result
            finally:
                if not handed:
                    # Nobody can poll a run whose id never reached the client.
                    registry.cancel(
                        run_id, reason="the client disconnected before it received the run id"
                    )

    async def rlm_run_status(
        run_id: str, wait_s: float = 20, include_trace: bool = False
    ) -> Annotated[CallToolResult, RLMRunResponse]:
        with _tool_call("rlm_run_status"):
            await registry.wait(run_id, max(0.0, min(wait_s, config.rlm_status_max_wait_s)))
            return _run_result(registry.snapshot(run_id, include_trace=include_trace))

    async def rlm_run_cancel(run_id: str) -> Annotated[CallToolResult, RLMRunResponse]:
        with _tool_call("rlm_run_cancel"):
            registry.cancel(run_id)
            await registry.wait(run_id, _CANCEL_WAIT_S)
            return _run_result(registry.snapshot(run_id))

    handlers: dict[str, tuple[Callable[..., Any], str]] = {
        "rlm_run": (rlm_run, prompts.RLM_RUN_DESCRIPTION),
        "rlm_run_status": (rlm_run_status, prompts.RLM_RUN_STATUS_DESCRIPTION),
        "rlm_run_cancel": (rlm_run_cancel, prompts.RLM_RUN_CANCEL_DESCRIPTION),
    }
    if not has_retriever:

        async def rlm_run_on_context(
            query: str,
            context: str,
            max_steps: int | None = None,
            max_total_tokens: int | None = None,
        ) -> Annotated[CallToolResult, RLMRunResponse]:
            return await rlm_run(query, context, max_steps, max_total_tokens)

        handlers["rlm_run"] = (
            rlm_run_on_context,
            f"{prompts.RLM_RUN_DESCRIPTION} {prompts.RLM_RUN_CONTEXT_REQUIRED}",
        )
    return handlers


_CANCEL_WAIT_S = 10.0
"""How long ``rlm_run_cancel`` waits for the killed worker to exit, so its answer is final."""


def _clamp(value: int | None, limit: int) -> int:
    return limit if value is None else max(1, min(value, limit))


def _run_result(response: RLMRunResponse) -> CallToolResult:
    """The same body for every status; failed, timed out and cancelled runs are errors."""
    payload = response.model_dump(mode="json")
    return CallToolResult(
        content=[TextContent(text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
        is_error=response.status in FAILURE_STATUSES,
    )


@contextmanager
def _tool_call(tool: str) -> Generator[None]:
    started = time.perf_counter()
    status = "ok"
    try:
        yield
    except ServiceError as exc:
        status = "rejected"
        raise ToolError(str(exc)) from None
    except Exception as exc:
        status = "failed"
        logger.warning("tool %s failed", tool, exc_info=exc)
        raise ToolError(sanitize_error(exc)) from None
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info("tool=%s status=%s duration_ms=%.0f", tool, status, elapsed_ms)
