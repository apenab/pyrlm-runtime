"""Subprocess that runs one ``rlm_run`` agent: ``python -m pyrlm_runtime.mcp_server._run_worker``.

The parent (:class:`~pyrlm_runtime.mcp_server.runs.RunRegistry`) writes one
JSON request line on stdin and keeps stdin open as a lifeline: EOF means the
parent is gone, and the worker exits at once. The worker answers with JSONL on
stdout, one object per line:

- ``{"event": "step", "step": {...}, "progress": {...}}`` after each trace step;
- ``{"event": "document", "doc_id": "..."}`` after each read by id or by page
  that found something;
- ``{"event": "result", "finish_reason": ..., "answer": ..., "tokens_used": ...}``;
- ``{"event": "error", "message": "..."}``, whose message is safe to show a client.

Both channels sit on private descriptors (:func:`claim_stdio`), so a ``print``
in the agent's code or a library lands on stderr instead of the JSONL stream.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TextIO

from pyrlm_runtime import RLM, Context, MontyLimits, Policy, Trace, TraceStep

from .config import (
    ENV_PREFIX,
    SearchMode,
    Secrets,
    ServerConfig,
    build_adapter,
    build_retriever,
    load_object,
)
from .service import (
    MAX_LISTED_DOCS,
    MAX_STITCHED_PAGES,
    RetrievalService,
    ServiceError,
    is_not_found,
)
from .stdio import claim_stdio

if TYPE_CHECKING:
    from pyrlm_runtime.events import RLMEvent

logger = logging.getLogger("pyrlm_runtime.mcp_server.run_worker")

SUMMARY_CHARS = 500
"""Longest ``code``, ``output`` or ``error`` text in a step summary."""

_READS_BY_ID = frozenset({"get_logical_document", "get_pages", "get_pages_text"})
_PAGE_READS = frozenset({"get_pages", "get_pages_text"})
_BACKEND = "the retrieval backend"
_MAX_STEPS_SUMMARY = "[max_steps_summary]"
"""``prompt_summary`` of the answer call ``RLM`` makes after the last root step."""
_SEARCH_FUNCTIONS: dict[SearchMode, tuple[str, ...]] = {
    "hybrid": ("es_hybrid_search", "es_hybrid_doc_search", "es_hybrid_search_in_doc"),
    "lexical": ("es_search",),
    "semantic": ("es_vector_search",),
}
"""The agent's search functions by the mode :class:`RecordingRetriever` runs them in."""


class Rejected(Exception):
    """The run cannot start; the message is safe to show a client."""


class BackendError(RuntimeError):
    """A retriever or LLM call failed; the message is safe to show the agent and a client."""


@contextmanager
def _sanitized(what: str, doc_id: str | None = None) -> Iterator[None]:
    """Turn an unexpected error into a :class:`BackendError` that names only its type.

    A backend's message can carry hosts, index names or keys: it goes to the
    server log and never into the agent's REPL. A :class:`ServiceError` is
    already safe, and a missing ``doc_id`` stays a ``KeyError`` so the agent
    can catch it.
    """
    try:
        yield
    except ServiceError:
        raise
    except Exception as exc:
        if doc_id is not None and is_not_found(exc):
            raise KeyError(doc_id) from None
        logger.warning("%s failed in rlm_run", what, exc_info=exc)
        raise BackendError(
            f"{what} failed ({type(exc).__name__}); details are in the server log"
        ) from None


class SanitizingAdapter:
    """Wraps the agent's LLM so a failed call reaches the agent as a :class:`BackendError`.

    Any other attribute passes through: ``RLM`` reads ``model`` and similar.
    """

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        with _sanitized("the LLM call"):
            return self._adapter.complete(messages, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


class JsonlWriter:
    """Writes one JSON object per line, whole, from any thread."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def write(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            self._stream.write(line)
            self._stream.flush()


class RecordingRetriever:
    """Apply the server's data rules to the agent's retriever and report each id it reads.

    Searches go through :meth:`RetrievalService.scoped_hits`, like the
    ``search`` tool. ``get`` and the optional page methods of the wrapped
    retriever return their results without the denied metadata and call
    ``record`` with their id when they found something. Any other method,
    such as ``list_logical_doc_ids``, passes through unscoped. Page reads get
    the server's ``max_pages`` (:meth:`RetrievalService.page_args`), and
    ``get_logical_document`` and ``list_logical_doc_ids`` their own size
    caps. Errors of every method reach the agent as :class:`BackendError`, or
    ``KeyError`` for an unknown id. An attribute the wrapped retriever lacks
    is missing here too: ``RLM`` probes for optional methods with ``getattr``.
    """

    def __init__(
        self, service: RetrievalService, retriever: Any, record: Callable[[str], None]
    ) -> None:
        self._service = service
        self._raw = retriever
        self._record = record

    def search(
        self, query: str, *, top_k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with _sanitized(_BACKEND):
            return self._service.scoped_hits(query, mode="lexical", top_k=top_k, filters=filters)

    def vector_search(
        self, query: str, *, top_k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with _sanitized(_BACKEND):
            return self._service.scoped_hits(query, mode="semantic", top_k=top_k, filters=filters)

    def hybrid_search(
        self, query: str, *, top_k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with _sanitized(_BACKEND):
            return self._service.scoped_hits(query, mode="hybrid", top_k=top_k, filters=filters)

    def get(self, doc_id: str) -> dict[str, Any]:
        with _sanitized(_BACKEND, doc_id):
            document = self._redacted(self._raw.get(doc_id))
        if document:
            self._record(doc_id)
        return document

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._raw, name)
        if not callable(attribute):
            return attribute
        if name not in _READS_BY_ID:

            def sanitized(*args: Any, **kwargs: Any) -> Any:
                kwargs = self._bounded(name, kwargs)
                with _sanitized(_BACKEND):
                    return attribute(*args, **kwargs)

            return sanitized

        def recorded(doc_id: str, *args: Any, **kwargs: Any) -> Any:
            kwargs = self._bounded(name, kwargs)
            with _sanitized(_BACKEND, doc_id):
                result = self._redacted(attribute(doc_id, *args, **kwargs))
            if result:
                self._record(doc_id)
            return result

        return recorded

    def _bounded(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """``kwargs`` of the call to ``name`` with its sizes within the server's limits.

        Raises:
            InvalidRequest: a page read asks for more pages than the server allows.
        """
        if name in _PAGE_READS:
            return {
                **kwargs,
                **self._service.page_args(
                    pages=kwargs.get("pages"),
                    radius=kwargs.get("radius", 0),
                    max_pages=kwargs.get("max_pages"),
                ),
            }
        if name == "get_logical_document":
            return {**kwargs, "max_pages": _at_most(kwargs.get("max_pages"), MAX_STITCHED_PAGES)}
        if name == "list_logical_doc_ids":
            return {**kwargs, "max_docs": _at_most(kwargs.get("max_docs"), MAX_LISTED_DOCS)}
        return kwargs

    def _redacted(self, result: Any) -> Any:
        if isinstance(result, dict):
            return self._service.redact(result)
        if isinstance(result, list):
            return [
                self._service.redact(item) if isinstance(item, dict) else item for item in result
            ]
        return result


class ProgressListener:
    """Turns ``step_completed`` events into ``step`` lines with running totals.

    Counts and writes under one lock, so lines leave in step order with
    monotonic totals even when parallel subcalls finish on other threads.
    ``tokens_used`` is :attr:`Trace.total_tokens`, the number the final result
    reports, so recursive subcalls are not counted twice. ``root_steps``
    leaves out the summary call after the last step, so it never passes
    ``max_steps``. ``subcalls`` is the run's :attr:`Policy.subcalls`, the
    count ``max_subcalls`` limits, recursive subtrees included.
    """

    def __init__(self, writer: JsonlWriter, policy: Policy) -> None:
        self._writer = writer
        self._policy = policy
        self._trace = Trace(steps=[])
        self._lock = threading.Lock()
        self._root_steps = 0

    def handle(self, event: RLMEvent) -> None:
        step = event.step
        if event.kind != "step_completed" or step is None:
            return
        with self._lock:
            self._trace.add(step)
            if (
                step.depth == 0
                and step.kind == "root_call"
                and step.prompt_summary != _MAX_STEPS_SUMMARY
            ):
                self._root_steps += 1
            self._writer.write(
                {
                    "event": "step",
                    "step": summarize_step(step),
                    "progress": {
                        "root_steps": self._root_steps,
                        "subcalls": self._policy.subcalls,
                        "tokens_used": self._trace.total_tokens,
                    },
                }
            )


def _at_most(value: int | None, limit: int) -> int:
    return limit if value is None else max(1, min(value, limit))


def summarize_step(step: TraceStep) -> dict[str, Any]:
    """The fields of ``step`` a client may see, long text truncated, ``cache_key`` left out.

    ``output`` falls back to ``stdout``, where a REPL step keeps what the cell printed.
    """
    return {
        "step_id": step.step_id,
        "kind": step.kind,
        "depth": step.depth,
        "code": _clip(step.code),
        "output": _clip(step.output if step.output is not None else step.stdout),
        "error": _clip(step.error),
        "tokens": step.usage.total_tokens if step.usage else None,
        "elapsed_s": step.elapsed,
    }


def _clip(text: str | None) -> str | None:
    return None if text is None else text[:SUMMARY_CHARS]


def search_modes_note(modes: tuple[SearchMode, ...]) -> str:
    """System prompt text naming the agent's searches that fail in ``modes``; empty when none do.

    The library's retrieval prompt recommends the hybrid functions, so without
    this note an agent on a server without ``hybrid`` spends its first cell on
    a search that raises.
    """
    off = [name for mode, names in _SEARCH_FUNCTIONS.items() if mode not in modes for name in names]
    if not off:
        return ""
    on = [name for mode in modes for name in _SEARCH_FUNCTIONS[mode]]
    return (
        "\n\n## Search modes on this server\n\n"
        f"This server allows only these search modes: {', '.join(modes)}. "
        f"Search with {', '.join(on)}. "
        "These functions raise an error here, so never call them, even where other "
        f"instructions recommend them: {', '.join(off)}. "
        "The other es_* functions do not depend on the search mode.\n"
    )


def build_rlm(config: ServerConfig) -> RLM:
    """The RLM ``config`` describes: ``rlm_factory``, or the configured adapter and retriever.

    Raises:
        Rejected: the factory returns something that is not an RLM, or the RLM
            runs generated code with exec() and the configuration does not
            allow it.
    """
    if config.rlm_factory is not None:
        rlm = load_object(config.rlm_factory)()
        if not isinstance(rlm, RLM):
            raise Rejected("rlm_factory did not return an RLM")
    else:
        secrets = Secrets.from_env()
        rlm = RLM(
            adapter=build_adapter(config, secrets),
            retriever=build_retriever(config, secrets),
            repl_backend=config.repl_backend,
        )
    if rlm.repl_backend != "monty" and not config.allow_unsafe_python_repl:
        raise Rejected(
            f"the RLM uses repl_backend {rlm.repl_backend!r}, which runs generated code with "
            f"exec(); set {ENV_PREFIX}ALLOW_UNSAFE_PYTHON_REPL=1 to accept that"
        )
    return rlm


def run(request: dict[str, Any], writer: JsonlWriter) -> None:
    """Run the agent ``request`` describes and write its events with ``writer``.

    Raises:
        Rejected: the run cannot start.
    """
    config = ServerConfig.model_validate(request["config"])
    rlm = build_rlm(config)
    context_text = request.get("context")
    if context_text is None and rlm.retriever is None:
        raise Rejected("context is required: this server has no retriever")

    def record(doc_id: str) -> None:
        writer.write({"event": "document", "doc_id": str(doc_id)})

    # RLM.run counts on this very object, so the listener can read its subcalls.
    policy = Policy(
        max_steps=request["max_steps"],
        max_subcalls=config.rlm_max_subcalls,
        max_total_tokens=request["max_total_tokens"],
    )
    rlm = replace(
        rlm,
        policy=policy,
        adapter=SanitizingAdapter(rlm.adapter),
        subcall_adapter=None
        if rlm.subcall_adapter is None
        else SanitizingAdapter(rlm.subcall_adapter),
        cache=None,
        cache_dir=request["cache_dir"],
        monty_limits=replace(
            rlm.monty_limits or MontyLimits(), max_duration_secs=config.rlm_cell_timeout_s
        ),
        parallel_subcalls=config.rlm_parallel_subcalls,
        system_prompt_supplement=rlm.system_prompt_supplement
        + ("" if rlm.retriever is None else search_modes_note(config.search_modes)),
        retriever=None
        if rlm.retriever is None
        else RecordingRetriever(RetrievalService(rlm.retriever, config), rlm.retriever, record),
        event_listener=ProgressListener(writer, policy),
    )
    context = None if context_text is None else Context.from_text(context_text)
    answer, trace = rlm.run(request["query"], context)
    writer.write(
        {
            "event": "result",
            "finish_reason": trace.finish_reason,
            "answer": answer[: config.max_response_chars],
            "tokens_used": trace.total_tokens,
        }
    )


def _exit_when_parent_goes(fd: int) -> None:
    # Reads the raw descriptor: a daemon thread blocked inside a buffered
    # reader would hold its lock through interpreter shutdown.
    while os.read(fd, 4096):
        pass
    os._exit(3)


def main() -> int:
    wire = claim_stdio()
    logging.basicConfig(
        stream=sys.stderr, level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s"
    )
    # RLM.run logs the final answer at INFO; keep agent content out of the server log.
    logging.getLogger("pyrlm_runtime").setLevel(logging.WARNING)
    writer = JsonlWriter(wire.stdout)
    request = json.loads(wire.stdin.readline())
    missing = [entry for entry in request.get("sys_path", []) if entry not in sys.path]
    sys.path[:0] = missing
    threading.Thread(
        target=_exit_when_parent_goes, args=(wire.stdin.fileno(),), daemon=True
    ).start()
    try:
        run(request, writer)
    except (Rejected, BackendError) as exc:
        writer.write({"event": "error", "message": str(exc)})
        return 1
    except Exception as exc:
        logger.warning("rlm_run failed", exc_info=exc)
        writer.write(
            {
                "event": "error",
                "message": f"the run failed ({type(exc).__name__}); details are in the server log",
            }
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
