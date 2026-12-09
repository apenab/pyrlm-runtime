"""The ``deep_search`` pipeline: rewrite the query, search each variant, merge, rerank.

This module does not import ``mcp``. :class:`DeepSearchService` is synchronous
and runs in one worker thread; the protocol adapter owns concurrency limits and
cancellation, and passes a cancel event in.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pyrlm_runtime import FileCache, ListwiseReranker, QueryRewriter, RetrieverProtocol, union_pool
from pyrlm_runtime.adapters import ModelAdapter, ModelResponse

from . import prompts
from .config import EFFORT_LEVELS, ConfigError, Effort, SearchMode, ServerConfig
from .schemas import DeepSearchDiagnostics, DeepSearchResponse, Degradation
from .service import InvalidRequest, RetrievalService, ScopedRetriever, search_with

logger = logging.getLogger("pyrlm_runtime.mcp_server")


@dataclass(frozen=True)
class EffortProfile:
    """What one effort level spends.

    ``rewrites`` LLM rewrites are searched after the original query, each for
    ``per_query_top_n`` hits. The merged pool is cut to ``pool_cap`` before the
    rerank, whose LLM calls grow with the pool size.
    """

    rewrites: int
    per_query_top_n: int
    pool_cap: int


EFFORT_PROFILES: Mapping[Effort, EffortProfile] = MappingProxyType(
    {
        "low": EffortProfile(rewrites=0, per_query_top_n=50, pool_cap=50),
        "medium": EffortProfile(rewrites=5, per_query_top_n=25, pool_cap=150),
        "high": EffortProfile(rewrites=10, per_query_top_n=50, pool_cap=400),
    }
)


class PipelineStopped(Exception):
    """The pipeline was cancelled or ran past its deadline before an LLM call."""


class DeadlineAdapter:
    """Wrap a :class:`ModelAdapter` so no call starts after cancel or deadline.

    Checks ``cancel`` and ``deadline`` (a :func:`time.monotonic` value) before
    each ``complete()`` and raises :class:`PipelineStopped` instead of calling
    the wrapped adapter. A call already running is not interrupted. ``calls``
    counts the calls passed through.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        deadline: float | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        self._adapter = adapter
        self._deadline = deadline
        self._cancel = cancel
        self.calls = 0

    def check(self) -> None:
        """Raise :class:`PipelineStopped` when cancelled or past the deadline."""
        if self._cancel is not None and self._cancel.is_set():
            raise PipelineStopped("cancelled")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise PipelineStopped("deadline exceeded")

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> ModelResponse:
        self.check()
        self.calls += 1
        return self._adapter.complete(messages, max_tokens=max_tokens, temperature=temperature)


def _load_rewrite_prompt(config: ServerConfig) -> str:
    if config.rewrite_prompt_file is None:
        return prompts.REWRITE_PROMPT
    try:
        template = Path(config.rewrite_prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read the rewrite prompt file: {exc}") from exc
    if not template.strip():
        raise ConfigError(f"the rewrite prompt file {config.rewrite_prompt_file} is empty")
    return template


class DeepSearchService:
    """Higher-recall search: LLM rewrites, parallel fan-out, merge, LLM rerank.

    The rewrite system prompt is ``rewrite_prompt_file`` when set, otherwise
    :data:`~pyrlm_runtime.mcp_server.prompts.REWRITE_PROMPT`; ``{n}`` in it
    becomes the number of rewrites.

    The original query is searched first, so cutting the merged pool to
    ``pool_cap`` never drops its hits. The rerank always ranks against the
    original query. The pipeline degrades instead of failing once LLM calls
    have been paid for: with no rewrites it runs as ``low``
    (``degraded="rewrite_failed"``), and when the rerank raises it returns the
    merged pool in retrieval order (``degraded="rerank_failed"``). The
    deadline ``deep_search_timeout_s`` stops new LLM calls, which ends in one of
    these two states.

    The fan-out searches take ``per_query_top_n`` hits each, which is not
    clamped by ``max_top_k``: the effort table, not the client, sets it.
    """

    def __init__(
        self,
        retriever: RetrieverProtocol,
        adapter: ModelAdapter,
        config: ServerConfig,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._rewrite_prompt = _load_rewrite_prompt(config)
        self._retrieval = RetrievalService(retriever, config)
        self._fanout = ScopedRetriever(
            retriever,
            base_filters=config.base_filters,
            max_top_k=max(profile.per_query_top_n for profile in EFFORT_PROFILES.values()),
        )
        self._cache = FileCache(config.cache_dir) if config.cache_dir else None
        self._cache_namespace = f"pyrlm-mcp-deep-search:{getattr(adapter, 'model', None)}"

    def clamp_effort(self, effort: str | None) -> Effort:
        """The requested effort, or the default, capped at the configured maximum.

        Raises:
            InvalidRequest: ``effort`` is not an effort level.
        """
        requested = self._config.deep_search_default_effort if effort is None else effort
        for level in EFFORT_LEVELS:
            if level == requested:
                return min(level, self._config.deep_search_max_effort, key=EFFORT_LEVELS.index)
        raise InvalidRequest(f"effort must be one of {', '.join(EFFORT_LEVELS)}")

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        effort: str | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        include_content: bool = False,
        cancel: threading.Event | None = None,
    ) -> DeepSearchResponse:
        """Run the pipeline. Setting ``cancel`` stops it before its next LLM call.

        Raises:
            InvalidRequest: the request breaks a server rule, as for ``search``.
            PipelineStopped: ``cancel`` was set; nobody waits for the result.
        """
        started = time.monotonic()
        chosen = self._retrieval.check_request(query, mode, filters)
        top_k_applied = self._retrieval.clamp_top_k(top_k)
        effort_applied = self.clamp_effort(effort)
        profile = EFFORT_PROFILES[effort_applied]
        llm = DeadlineAdapter(
            self._adapter, deadline=started + self._config.deep_search_timeout_s, cancel=cancel
        )
        degraded: Degradation | None = None

        rewrites: list[str] = []
        if profile.rewrites:
            rewrites = self._rewrite(llm, query, profile.rewrites)
            if not rewrites:
                degraded = "rewrite_failed"
                profile = EFFORT_PROFILES["low"]
        if cancel is not None and cancel.is_set():
            raise PipelineStopped("cancelled")

        pools = self._fan_out(chosen, [query, *rewrites], profile.per_query_top_n, filters)
        pool = union_pool(pools)[: profile.pool_cap]
        try:
            ranked = ListwiseReranker(
                llm, cache=self._cache, cache_namespace=self._cache_namespace
            ).rerank(query, pool, top_k=top_k_applied)
        except PipelineStopped as exc:
            logger.info("deep_search rerank stopped (%s); returning retrieval order", exc)
            ranked, degraded = pool, "rerank_failed"
        except Exception:
            logger.warning("deep_search rerank failed; returning retrieval order", exc_info=True)
            ranked, degraded = pool, "rerank_failed"

        response = self._retrieval.build_response(
            ranked, mode=chosen, top_k_applied=top_k_applied, include_content=include_content
        )
        diagnostics = DeepSearchDiagnostics(
            rewrites=rewrites,
            pool_size=len(pool),
            llm_calls=llm.calls,
            elapsed_s=round(time.monotonic() - started, 3),
            effort_applied=effort_applied,
            degraded=degraded,
        )
        logger.info(
            "deep_search effort=%s rewrites=%d pool=%d llm_calls=%d degraded=%s",
            effort_applied,
            len(rewrites),
            len(pool),
            llm.calls,
            degraded,
        )
        return DeepSearchResponse(**dict(response), diagnostics=diagnostics)

    def _rewrite(self, llm: DeadlineAdapter, query: str, n: int) -> list[str]:
        rewriter = QueryRewriter(
            llm,
            n=n,
            system_prompt=prompts.render_rewrite_prompt(self._rewrite_prompt, n),
            cache=self._cache,
            cache_namespace=self._cache_namespace,
        )
        return [text for text in dict.fromkeys(rewriter.rewrite(query)) if text != query]

    def _fan_out(
        self,
        mode: SearchMode,
        queries: list[str],
        top_n: int,
        filters: dict[str, Any] | None,
    ) -> list[list[dict[str, Any]]]:
        def run(text: str) -> list[dict[str, Any]]:
            return search_with(self._fanout, mode, text, top_k=top_n, filters=filters)

        if len(queries) == 1:
            return [run(queries[0])]
        with ThreadPoolExecutor(max_workers=len(queries)) as executor:
            return list(executor.map(run, queries))
