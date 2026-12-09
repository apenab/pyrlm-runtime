"""The Monty prompt supplement (RFC-0001 C-4): when it is sent, and whether it is true."""

from __future__ import annotations

import time

import pytest

from pyrlm_runtime import RLM, Context, MontyLimits
from pyrlm_runtime.adapters import FakeAdapter
from pyrlm_runtime.env_monty import MONTY_AVAILABLE, MontyREPL
from pyrlm_runtime.prompts import MONTY_SYSTEM_PROMPT_SUPPLEMENT

pytestmark = pytest.mark.skipif(not MONTY_AVAILABLE, reason="pydantic-monty not installed")


def _system_prompts(adapter: FakeAdapter) -> list[str]:
    return [m["content"] for call in adapter.call_log for m in call if m["role"] == "system"]


@pytest.mark.parametrize("backend, expected", [("monty", True), ("python", False)])
def test_supplement_is_sent_only_with_monty(tmp_path, backend, expected):
    adapter = FakeAdapter(script=["FINAL: ok"])
    RLM(adapter=adapter, repl_backend=backend, cache_dir=tmp_path).run(
        "q", Context.from_text("ctx")
    )
    [system] = _system_prompts(adapter)
    assert (MONTY_SYSTEM_PROMPT_SUPPLEMENT in system) is expected


@pytest.mark.parametrize("recursion_impl", ["child", "fork"])
def test_recursive_subcall_gets_the_supplement(tmp_path, recursion_impl):
    adapter = FakeAdapter(
        script=[
            "```python\nr = llm_query('sub task')\n```",
            "FINAL: child done",
            "FINAL: done",
        ]
    )
    RLM(
        adapter=adapter,
        repl_backend="monty",
        recursive_subcalls=True,
        recursion_impl=recursion_impl,
        cache_dir=tmp_path,
    ).run("q", Context.from_text("ctx"))
    systems = _system_prompts(adapter)
    assert len(systems) == 3
    assert all(MONTY_SYSTEM_PROMPT_SUPPLEMENT in s for s in systems)


# Each rule the supplement states, run against the real interpreter. If a
# pydantic-monty upgrade lifts a restriction, the matching case fails and the
# supplement must be edited.
@pytest.mark.parametrize(
    "code, error",
    [
        *[
            (f"import {module}", "ModuleNotFoundError")
            for module in (
                "re json math collections datetime itertools functools random time"
                " socket subprocess"
            ).split()
        ],
        ("from datetime import date", "ModuleNotFoundError"),
        ("import os\nos.getenv('HOME')", "NotImplementedError"),
        ("import os\nos.environ", "NotImplementedError"),
        ("from pathlib import Path\nPath('f').read_text()", "NotImplementedError"),
        ("from pathlib import Path\nPath('f').write_text('x')", "NotImplementedError"),
        ("from pathlib import Path\nPath('f').exists()", "NotImplementedError"),
        ("import os\nos.system('ls')", "AttributeError"),
        ("import os\nos.listdir('.')", "AttributeError"),
        ("import sys\nsys.argv", "AttributeError"),
        ("class A:\n    pass", "does not yet support class"),
        ("with x as f:\n    pass", "does not yet support context managers"),
        ("def g():\n    yield 1", "does not yet support yield"),
        ("match 1:\n    case 1:\n        pass", "does not yet support pattern matching"),
        ("open('f')", "NameError"),
        ("getattr('a', 'upper')", "NameError"),
        ("eval('1')", "NameError"),
        ("exec('x = 1')", "NameError"),
        ("__import__('os')", "NameError"),
    ],
)
def test_stated_restrictions_hold(code, error):
    result = MontyREPL().exec(code)
    assert result.error is not None and error in result.error


@pytest.mark.parametrize("module", ["sys", "os", "typing", "asyncio", "pathlib"])
def test_the_modules_the_supplement_names_do_import(module):
    assert MontyREPL().exec(f"import {module}").error is None


def test_def_and_lambda_do_not_survive_the_cell():
    repl = MontyREPL()
    assert repl.exec("def f(x):\n    return x + 1\nprint(f(1))").stdout.strip() == "2"
    assert "NameError" in (repl.exec("f(1)").error or "")
    assert repl.exec("g = lambda x: x + 1\nprint(g(1))").stdout.strip() == "2"
    assert repl.exec("g(1)").error == "TypeError: object is not callable"
    assert repl.exec("def k(x):\n    return x\nh = k\nprint(h(2))").stdout.strip() == "2"
    assert repl.exec("h(1)").error == "TypeError: object is not callable"


def test_generator_expressions_work():
    result = MontyREPL().exec("print(sum(x * x for x in range(4)), list(c for c in 'ab'))")
    assert result.error is None
    assert result.stdout.strip() == "14 ['a', 'b']"


def test_suggested_alternatives_work():
    repl = MontyREPL()
    repl.set("ctx", Context.from_text("alpha 12, beta 34"))
    code = (
        "parts = [p.strip() for p in 'a, b'.split(',')]\n"
        "hits = ctx.find(r'\\d+', regex=True)\n"
        "print(parts, [h[2] for h in hits], sorted([3, 1], key=lambda x: x), 'X'.lower())"
    )
    result = repl.exec(code)
    assert result.error is None
    assert result.stdout.strip() == "['a', 'b'] ['12', '34'] [1, 3] x"


def test_time_limit_counts_external_calls_and_drops_assignments():
    repl = MontyREPL(limits=MontyLimits(max_duration_secs=0.2))
    repl.set("nap", lambda seconds: time.sleep(seconds))
    result = repl.exec("x = 1\nnap(0.4)")
    assert "time limit exceeded" in (result.error or "")
    assert repl.get("x") is None
