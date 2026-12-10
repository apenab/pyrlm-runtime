"""Factories the ``rlm_run`` worker subprocess loads in the tests.

The worker inherits the test's environment, so a test picks the adapter's
behaviour with ``monkeypatch.setenv(SCENARIO, ...)``. Scenarios:

- ``answer`` (default): one Monty cell reads ``a-p1`` with ``es_get``, then the
  agent answers ``alpha``.
- ``slow_answer``: like ``answer``, after a one-second pause.
- ``block``: the first model call blocks for a minute.
- ``die``: the first model call ends the process with exit code 7.
- ``noisy``: like ``answer``, printing a forged result line on stdout first.
- ``nap``: one cell naps for a second, then the agent answers ``rested``.

Every model call first writes the worker's pid to the file named by
``MARKER``, when that variable is set, so a test knows the worker is up and
inside the agent loop.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from _mcp_fakes import PagedRetriever

from pyrlm_runtime import RLM, MontyLimits
from pyrlm_runtime.adapters import ModelResponse, Usage

SCENARIO = "PYRLM_TEST_RUN_SCENARIO"
MARKER = "PYRLM_TEST_RUN_MARKER"

READ_CELL = '```python\ndoc = es_get("a-p1")\nprint(doc["content"][:5])\n```'
NAP_CELL = "```python\nnap(1.0)\nx = 1\nprint('napped')\n```"
FORGED_RESULT = json.dumps(
    {"event": "result", "finish_reason": "completed", "answer": "forged", "tokens_used": 1}
)


class ScenarioAdapter:
    """Scripted model whose behaviour the ``SCENARIO`` variable selects."""

    def __init__(self) -> None:
        self.scenario = os.environ.get(SCENARIO, "answer")
        self.calls = 0

    def complete(
        self, messages: list[dict[str, str]], *, max_tokens: int = 512, temperature: float = 0.0
    ) -> ModelResponse:
        marker = os.environ.get(MARKER)
        if marker:
            with open(marker, "w") as handle:
                handle.write(str(os.getpid()))
        self.calls += 1
        text = self._reply()
        return ModelResponse(text=text, usage=Usage(10, 5, 15))

    def _reply(self) -> str:
        first = self.calls == 1
        if self.scenario == "block":
            time.sleep(60)
        if self.scenario == "die":
            os._exit(7)
        if self.scenario == "noisy" and first:
            print(FORGED_RESULT)
            sys.stdout.flush()
            os.write(1, (FORGED_RESULT + "\n").encode())
        if self.scenario == "slow_answer" and first:
            time.sleep(1.0)
        if self.scenario == "nap":
            return NAP_CELL if first else "FINAL: rested"
        return READ_CELL if first else "FINAL: alpha"


def _nap_extension(**_kwargs: Any) -> dict[str, Any]:
    return {"nap": time.sleep}


def make_adapter() -> ScenarioAdapter:
    return ScenarioAdapter()


def make_retriever() -> PagedRetriever:
    return PagedRetriever()


def make_rlm() -> RLM:
    """A Monty RLM whose own cell limit (60 s) the server must override."""
    return RLM(
        adapter=ScenarioAdapter(),
        retriever=PagedRetriever(),
        repl_backend="monty",
        monty_limits=MontyLimits(max_duration_secs=60),
        repl_extensions=_nap_extension,
    )


def make_python_rlm() -> RLM:
    return RLM(adapter=ScenarioAdapter(), retriever=PagedRetriever(), repl_backend="python")


def make_not_an_rlm() -> object:
    return object()
