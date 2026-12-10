"""Stand-in for the ``rlm_run`` worker that breaks the protocol on purpose.

Usage: ``python _stand_in_worker.py <pid file> <mode>``. It writes its pid,
reads the request line, then:

- ``result_then_hang``: writes a ``completed`` result and never exits; it
  ignores SIGTERM and a non-daemon thread keeps it alive.
- ``bad_result``: writes a result with an unknown ``finish_reason`` and
  exits 0.
- ``long_line``: writes one megabyte of a result line, never ends the line,
  and sleeps.
- ``worst_answer`` and ``worst_error``: fill every field of the run at its
  largest (50 steps whose text fields hold 500 characters, more document ids
  than the registry keeps, some longer than an id may be), then write a
  result whose answer has ``max_response_chars`` characters, or an error of
  400,000 characters, and exit.
- ``escaped_silent`` and ``escaped_chatter``: fork a child that leaves the
  worker's process group, writes its pid to ``<pid file>.child`` and holds
  the worker's stdout for a minute, then sleep. The silent child writes
  nothing. The chatty child writes a step line every 20 ms and, half a second
  after the worker has died, a ``completed`` result with the answer
  ``forged``.
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path


def main() -> None:
    pid_file, mode = sys.argv[1:3]
    Path(pid_file).write_text(str(os.getpid()))
    request = json.loads(sys.stdin.readline())
    out = sys.stdout.buffer
    if mode == "result_then_hang":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        out.write(b'{"event": "result", "finish_reason": "completed", "answer": "a"}\n')
        out.flush()
        threading.Thread(target=time.sleep, args=(600,)).start()
    elif mode == "bad_result":
        out.write(b'{"event": "result", "finish_reason": "bogus", "answer": "a"}\n')
        out.flush()
    elif mode == "long_line":
        out.write(b'{"event": "result", "finish_reason": "completed", "answer": "')
        out.write(b"x" * 1_000_000)
        out.flush()
        time.sleep(600)
    elif mode in ("worst_answer", "worst_error"):
        _write_worst(out, mode, request["config"]["max_response_chars"])
    elif mode in ("escaped_silent", "escaped_chatter"):
        worker = os.getpid()
        if os.fork() == 0:
            os.setsid()
            Path(pid_file + ".child").write_text(str(os.getpid()))
            if mode == "escaped_chatter":
                _chatter(worker)
            time.sleep(60)
            os._exit(0)
        time.sleep(600)


def _chatter(worker: int) -> None:
    step = b'{"event": "step", "step": {"step_id": 1, "kind": "root_call", "depth": 0}, '
    step += b'"progress": {"root_steps": 1, "subcalls": 0, "tokens_used": 1}}\n'
    forged = b'{"event": "result", "finish_reason": "completed", "answer": "forged"}\n'
    died_at = None
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        os.write(1, step)
        time.sleep(0.02)
        if died_at is None and os.getppid() != worker:
            died_at = time.monotonic()
        if died_at is not None and time.monotonic() - died_at > 0.5:
            os.write(1, forged)
            died_at = math.inf


def _write_worst(out, mode: str, max_response_chars: int) -> None:
    def write(event: dict) -> None:
        out.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")

    text = "\u00e9" * 500
    for step_id in range(60):
        step = {"step_id": step_id, "kind": "repl_exec", "depth": 0}
        step |= {"code": text, "output": text, "error": text, "tokens": 1, "elapsed_s": 1.0}
        progress = {"root_steps": step_id, "subcalls": 0, "tokens_used": step_id}
        write({"event": "step", "step": step, "progress": progress})
    for index in range(80):
        write({"event": "document", "doc_id": f"{index:03d}" + "d" * (509 if index % 2 else 600)})
    if mode == "worst_answer":
        answer = "\u00e9" * max_response_chars
        write({"event": "result", "finish_reason": "completed", "answer": answer})
    else:
        write({"event": "error", "message": "e" * 400_000})
    out.flush()


if __name__ == "__main__":
    main()
