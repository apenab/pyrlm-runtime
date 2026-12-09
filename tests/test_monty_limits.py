"""RLM.monty_limits reaches every MontyREPL the RLM builds (RFC-0001 C-3)."""

from __future__ import annotations

import time

import pytest

from pyrlm_runtime import RLM, Context, MontyLimits
from pyrlm_runtime.adapters import FakeAdapter
from pyrlm_runtime.env_monty import MONTY_AVAILABLE

pytestmark = pytest.mark.skipif(not MONTY_AVAILABLE, reason="pydantic-monty not installed")

TIMEOUT = "time limit exceeded"
NAP_CELL = "```python\nnap(0.6)\nx = 1\nprint('napped')\n```"


def _nap_extension(**_kwargs):
    # Monty's duration limit is wall-clock and counts time inside external
    # functions, so a sleeping external function trips it without burning CPU.
    return {"nap": lambda seconds: time.sleep(seconds)}


def _run(script: list[str], tmp_path, **kwargs):
    rlm = RLM(
        adapter=FakeAdapter(script=script),
        repl_extensions=_nap_extension,
        cache_dir=tmp_path / "cache",
        **kwargs,
    )
    return rlm.run("q", Context.from_text("ctx"))


def _repl_errors(trace, kind: str) -> list[str]:
    return [s.error or "" for s in trace.steps if s.kind == kind]


def test_low_limit_stops_a_cell_that_the_default_allows(tmp_path):
    _, trace = _run([NAP_CELL, "FINAL: done"], tmp_path, repl_backend="monty")
    assert _repl_errors(trace, "repl_exec") == [""]

    _, trace = _run(
        [NAP_CELL, "FINAL: done"],
        tmp_path,
        repl_backend="monty",
        monty_limits=MontyLimits(max_duration_secs=0.2),
    )
    [error] = _repl_errors(trace, "repl_exec")
    assert TIMEOUT in error


def test_recursive_child_inherits_the_limits(tmp_path):
    script = [
        "```python\nr = llm_query('sub task')\n```",  # root step 1
        NAP_CELL,  # child step 1
        "FINAL: child done",  # child step 2
        "FINAL: done",  # root step 2
    ]
    _, trace = _run(
        script,
        tmp_path,
        repl_backend="monty",
        recursive_subcalls=True,
        monty_limits=MontyLimits(max_duration_secs=0.2),
    )
    [child_error] = _repl_errors(trace, "sub_repl_exec")
    assert TIMEOUT in child_error


def test_python_backend_ignores_monty_limits(tmp_path):
    _, trace = _run(
        [NAP_CELL, "FINAL: done"],
        tmp_path,
        repl_backend="python",
        monty_limits=MontyLimits(max_duration_secs=0.2),
    )
    [step] = [s for s in trace.steps if s.kind == "repl_exec"]
    assert step.error is None
    assert "napped" in (step.stdout or "")
