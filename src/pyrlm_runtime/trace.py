from __future__ import annotations

import threading
from dataclasses import dataclass, asdict, field
import json
from typing import Literal

from .adapters.base import Usage

# Why a run ended. "completed" and "no_answer" are normal ends (the second one
# when the answer is NO_ANSWER or empty); the other three mean the loop was
# stopped by a limit and the output, if any, is a salvaged best effort.
FinishReason = Literal["completed", "no_answer", "max_steps", "budget_exceeded", "loop_collapsed"]


@dataclass
class TraceStep:
    step_id: int
    # Extended to support recursive subcalls and nested step types
    kind: Literal[
        "root_call",
        "repl_exec",
        "subcall",
        "recursive_subcall",
        "sub_root_call",
        "sub_repl_exec",
        "sub_subcall",
        "baseline_call",
        "compaction",
    ]
    depth: int
    prompt_summary: str | None = None
    code: str | None = None
    output: str | None = None
    stdout: str | None = None
    error: str | None = None
    usage: Usage | None = None
    model: str | None = None
    elapsed: float | None = None
    cache_hit: bool = False
    input_hash: str | None = None
    output_hash: str | None = None
    cache_key: str | None = None
    parallel_group_id: str | None = None
    parallel_index: int | None = None
    parallel_total: int | None = None


@dataclass
class Trace:
    steps: list[TraceStep]
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Set by RLM.run when the run ends; None for a trace built any other way.
    finish_reason: FinishReason | None = None

    def add(self, step: TraceStep) -> None:
        with self._lock:
            self.steps.append(step)

    @property
    def total_tokens(self) -> int:
        """Tokens the run spent, each model call counted once.

        A successful recursive subcall leaves a ``recursive_subcall`` step whose
        usage is the child's total, followed by copies of the child's steps. The
        aggregate is skipped so those calls are not counted twice. A
        ``recursive_subcall`` step with ``error`` set has no copies after it and
        is counted. Cache-hit steps carry cached ``usage`` for observability but
        make no model call and are excluded.
        """
        with self._lock:
            steps = list(self.steps)
        return sum(
            step.usage.total_tokens
            for step in steps
            if step.usage
            and not step.cache_hit
            and not (step.kind == "recursive_subcall" and step.error is None)
        )

    def to_json(self) -> str:
        """Serialize the steps as a JSON list.

        ``finish_reason`` is not serialized: the format stays a bare list of
        steps so existing readers keep working, and ``from_json`` returns a
        trace with ``finish_reason=None``. ``total_tokens`` is derived from the
        steps and survives the round trip.
        """

        def serialize(step: TraceStep) -> dict:
            data = asdict(step)
            if step.usage:
                data["usage"] = step.usage.to_dict()
            return data

        payload = [serialize(step) for step in self.steps]
        return json.dumps(payload, ensure_ascii=True, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "Trace":
        items = json.loads(raw)
        steps: list[TraceStep] = []
        for item in items:
            usage_data = item.get("usage")
            usage = Usage.from_dict(usage_data) if usage_data else None
            steps.append(
                TraceStep(
                    step_id=item["step_id"],
                    kind=item["kind"],
                    depth=item.get("depth", 0),
                    prompt_summary=item.get("prompt_summary"),
                    code=item.get("code"),
                    output=item.get("output"),
                    stdout=item.get("stdout"),
                    error=item.get("error"),
                    usage=usage,
                    model=item.get("model"),
                    elapsed=item.get("elapsed"),
                    cache_hit=item.get("cache_hit", False),
                    input_hash=item.get("input_hash"),
                    output_hash=item.get("output_hash"),
                    cache_key=item.get("cache_key"),
                    parallel_group_id=item.get("parallel_group_id"),
                    parallel_index=item.get("parallel_index"),
                    parallel_total=item.get("parallel_total"),
                )
            )
        return cls(steps=steps)
