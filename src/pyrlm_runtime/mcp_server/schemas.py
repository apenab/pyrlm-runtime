"""Output models of the MCP tools.

These models are the stable contract with MCP clients: each tool publishes the
JSON schema of its model as ``outputSchema`` and returns an instance of it as
structured content.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Degradation = Literal["rewrite_failed", "rerank_failed"]


class SearchHit(BaseModel):
    """One ranked hit returned by the ``search`` tool."""

    doc_id: str = Field(description="Id of one indexed unit, such as a page. Pass to get_document.")
    logical_doc_id: str | None = Field(
        default=None, description="Id of the document the unit belongs to. Pass to get_pages."
    )
    page_num: int | None = None
    score: float | None = None
    preview: str
    content: str | None = Field(
        default=None, description="Full text, present only with include_content=true."
    )
    content_truncated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Result of the ``search`` tool."""

    results: list[SearchHit]
    mode: str = Field(description="Search mode that ran.")
    top_k_applied: int = Field(description="Number of hits requested after clamping.")
    truncated: bool = Field(
        default=False, description="True when hits were dropped to fit the response size cap."
    )


class DocumentResponse(BaseModel):
    """Result of the ``get_document`` tool: one slice of one indexed unit."""

    doc_id: str
    content: str
    offset: int = Field(description="Character offset of the slice after clamping.")
    max_chars_applied: int = Field(description="Slice length limit after clamping.")
    next_offset: int | None = Field(
        description="Offset of the next slice, or null when the slice reaches the end."
    )
    total_chars: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    truncated: bool = Field(
        default=False,
        description="True when metadata was left out to fit the response size cap.",
    )


class Page(BaseModel):
    """One page returned by the ``get_pages`` tool."""

    doc_id: str = Field(description="Id of the indexed page. Pass to get_document to read more.")
    page_num: int | None = None
    content: str
    content_truncated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class PagesResponse(BaseModel):
    """Result of the ``get_pages`` tool."""

    logical_doc_id: str
    pages: list[Page]
    radius_applied: int
    max_pages_applied: int
    truncated: bool = Field(
        default=False, description="True when pages were dropped to fit the response size cap."
    )


class DeepSearchDiagnostics(BaseModel):
    """How a ``deep_search`` call ran and what it cost."""

    rewrites: list[str] = Field(description="LLM rewrites searched after the original query.")
    pool_size: int = Field(description="Distinct candidates the reranker saw.")
    llm_calls: int = Field(description="LLM calls made, cache hits excluded.")
    elapsed_s: float
    effort_applied: Literal["low", "medium", "high"] = Field(
        description="Effort after the server's default and maximum were applied."
    )
    degraded: Degradation | None = Field(
        default=None,
        description="rewrite_failed: no rewrites, so only the original query was searched. "
        "rerank_failed: results are in retrieval order, not reranked.",
    )


class DeepSearchResponse(SearchResponse):
    """Result of the ``deep_search`` tool: a search response plus diagnostics."""

    diagnostics: DeepSearchDiagnostics


RunStatus = Literal[
    "running",
    "completed",
    "no_answer",
    "max_steps",
    "budget_exceeded",
    "loop_collapsed",
    "timeout",
    "cancelled",
    "failed",
]


class RunProgress(BaseModel):
    """How far an ``rlm_run`` has got."""

    root_steps: int = Field(description="Root model calls made; the run stops at max_steps.")
    max_steps: int = Field(description="Root step limit after clamping.")
    subcalls: int = Field(
        description="Subcalls made so far, recursive ones included; the run's subcall limit "
        "counts the same."
    )
    tokens_used: int
    max_total_tokens: int = Field(description="Token limit after clamping.")
    elapsed_s: float


class TraceStepSummary(BaseModel):
    """One step of an ``rlm_run`` trace, with long fields truncated."""

    step_id: int
    kind: str
    depth: int
    code: str | None = None
    output: str | None = None
    error: str | None = None
    tokens: int | None = None
    elapsed_s: float | None = None


class RLMRunResponse(BaseModel):
    """Result of ``rlm_run``, ``rlm_run_status`` and ``rlm_run_cancel``."""

    run_id: str = Field(description="Pass to rlm_run_status and rlm_run_cancel.")
    status: RunStatus = Field(
        description='"running" until the run ends; every other value is final.'
    )
    answer: str | None = None
    progress: RunProgress
    documents_read: list[str] = Field(
        description="Ids the agent read by id or by page and found, in first-read order; "
        "capped at 50, and an id longer than 512 characters is left out."
    )
    trace: list[TraceStepSummary] | None = Field(
        default=None, description="Last steps of the run, present only with include_trace=true."
    )
    next_action: str | None = Field(
        default=None, description="What to call next while the run is running."
    )
    error: str | None = Field(
        default=None, description="Why a failed, timed out or cancelled run ended."
    )
    truncated: bool = Field(
        default=False,
        description="True when trace steps, document ids or the end of the answer were "
        "dropped to fit the response size cap.",
    )
