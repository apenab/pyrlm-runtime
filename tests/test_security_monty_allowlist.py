"""docs/SECURITY-MONTY.md lists exactly the external functions RLM.run registers in Monty."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pyrlm_runtime import RLM, Context
from pyrlm_runtime.adapters import FakeAdapter
from pyrlm_runtime.env_monty import MONTY_AVAILABLE

pytestmark = pytest.mark.skipif(not MONTY_AVAILABLE, reason="pydantic-monty not installed")

DOC = Path(__file__).resolve().parents[1] / "docs" / "SECURITY-MONTY.md"


class _Retriever:
    def search(self, *args, **kwargs):
        return []

    def vector_search(self, *args, **kwargs):
        return []

    def hybrid_search(self, *args, **kwargs):
        return []

    def get(self, *args, **kwargs):
        return {}


def _documented(section: str) -> set[str]:
    text = DOC.read_text(encoding="utf-8")
    match = re.search(rf"<!-- allowlist:{section} -->(.*?)<!-- /allowlist -->", text, re.S)
    assert match, f"allowlist:{section} block missing from {DOC.name}"
    rows = [line for line in match.group(1).splitlines() if line.startswith("| `")]
    return {name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[1])}


def _registered(tmp_path, **kwargs) -> set[str]:
    repls = []

    class _Spy(RLM):
        def _create_repl(self):
            repl = super()._create_repl()
            repls.append(repl)
            return repl

    _Spy(
        adapter=FakeAdapter(script=["FINAL: ok"]),
        repl_backend="monty",
        cache_dir=tmp_path,
        **kwargs,
    ).run("q", Context.from_text("ctx"))
    [repl] = repls
    return set(repl._external_fns)


def test_always_registered_functions_match_the_doc(tmp_path):
    assert _registered(tmp_path) == _documented("always")


def test_retriever_functions_match_the_doc(tmp_path):
    added = _registered(tmp_path, retriever=_Retriever()) - _registered(tmp_path)
    assert added == _documented("retriever")
