"""Subprocess that runs one ``rlm_run`` agent: ``python -m pyrlm_runtime.mcp_server._run_worker``.

The parent (:class:`~pyrlm_runtime.mcp_server.runs.RunRegistry`) writes one
JSON request line on stdin and keeps stdin open as a lifeline: EOF means the
parent is gone, and the worker exits at once. The worker answers with JSONL on
stdout, one object per line:

- ``{"event": "step", "step": {...}, "progress": {...}}`` after each trace step;
- ``{"event": "document", "doc_id": "..."}`` after each read by id or by page;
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
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TextIO

from pyrlm_runtime import RLM, Context, MontyLimits, Policy, Trace, TraceStep

from .config import ENV_PREFIX, Secrets, ServerConfig, build_adapter, build_retriever, load_object
from .service import ScopedRetriever
from .stdio import claim_stdio

if TYPE_CHECKING:
    from pyrlm_runtime.events import RLMEvent

logger = logging.getLogger("pyrlm_runtime.mcp_server.run_worker")

SUMMARY_CHARS = 500
"""Longest ``code``, ``output`` or ``error`` text in a step summary."""

_READS_BY_ID = frozenset({"get_logical_document", "get_pages", "get_pages_text"})
_SUBCALL_KINDS = frozenset({"subcall", "recursive_subcall"})


class Rejected(Exception):
    """The run cannot start; the message is safe to show a client."""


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
    """Scope searches like the server's tools and report each id the agent reads.

    Searches go through :class:`ScopedRetriever`. ``get`` and the optional
    page methods of the wrapped retriever call ``record`` with their id after
    they succeed. Any other attribute passes through, and an attribute the
    wrapped retriever lacks is missing here too: ``RLM`` probes for optional
    methods with ``getattr``.
    """

    def __init__(
        self,
        retriever: Any,
        config: ServerConfig,
        record: Callable[[str], None],
    ) -> None:
        self._raw = retriever
        self._scoped = ScopedRetriever(
            retriever, base_filters=config.base_filters, max_top_k=config.max_top_k
        )
        self._record = record

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._scoped.search(query, **kwargs)

    def vector_search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._scoped.vector_search(query, **kwargs)

    def hybrid_search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._scoped.hybrid_search(query, **kwargs)

    def get(self, doc_id: str) -> dict[str, Any]:
        document = self._raw.get(doc_id)
        self._record(doc_id)
        return document

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._raw, name)
        if name not in _READS_BY_ID or not callable(attribute):
            return attribute

        def recorded(doc_id: str, *args: Any, **kwargs: Any) -> Any:
            result = attribute(doc_id, *args, **kwargs)
            self._record(doc_id)
            return result

        return recorded


class ProgressListener:
    """Turns ``step_completed`` events into ``step`` lines with running totals.

    Counts and writes under one lock, so lines leave in step order with
    monotonic totals even when parallel subcalls finish on other threads.
    ``tokens_used`` is :attr:`Trace.total_tokens`, the number the final result
    reports, so recursive subcalls are not counted twice.
    """

    def __init__(self, writer: JsonlWriter) -> None:
        self._writer = writer
        self._trace = Trace(steps=[])
        self._lock = threading.Lock()
        self._root_steps = 0
        self._subcalls = 0

    def handle(self, event: RLMEvent) -> None:
        step = event.step
        if event.kind != "step_completed" or step is None:
            return
        with self._lock:
            self._trace.add(step)
            if step.depth == 0 and step.kind == "root_call":
                self._root_steps += 1
            if step.depth == 0 and step.kind in _SUBCALL_KINDS:
                self._subcalls += 1
            self._writer.write(
                {
                    "event": "step",
                    "step": summarize_step(step),
                    "progress": {
                        "root_steps": self._root_steps,
                        "subcalls": self._subcalls,
                        "tokens_used": self._trace.total_tokens,
                    },
                }
            )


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
            raise Rejected(f"{config.rlm_factory} returned {type(rlm).__name__}, not an RLM")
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

    rlm = replace(
        rlm,
        policy=Policy(
            max_steps=request["max_steps"],
            max_subcalls=config.rlm_max_subcalls,
            max_total_tokens=request["max_total_tokens"],
        ),
        cache=None,
        cache_dir=request["cache_dir"],
        monty_limits=replace(
            rlm.monty_limits or MontyLimits(), max_duration_secs=config.rlm_cell_timeout_s
        ),
        parallel_subcalls=config.rlm_parallel_subcalls,
        retriever=None
        if rlm.retriever is None
        else RecordingRetriever(rlm.retriever, config, record),
        event_listener=ProgressListener(writer),
    )
    context = None if context_text is None else Context.from_text(context_text)
    answer, trace = rlm.run(request["query"], context)
    writer.write(
        {
            "event": "result",
            "finish_reason": trace.finish_reason,
            "answer": answer,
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
    except Rejected as exc:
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
