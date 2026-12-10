"""Stand-in for the ``rlm_run`` worker that breaks the protocol on purpose.

Usage: ``python _stand_in_worker.py <pid file> <mode>``. It writes its pid,
reads the request line, then:

- ``result_then_hang``: writes a ``completed`` result and never exits; it
  ignores SIGTERM and a non-daemon thread keeps it alive.
- ``bad_result``: writes a result with an unknown ``finish_reason`` and
  exits 0.
- ``long_line``: writes one megabyte of a result line, never ends the line,
  and sleeps.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path


def main() -> None:
    pid_file, mode = sys.argv[1:3]
    Path(pid_file).write_text(str(os.getpid()))
    sys.stdin.readline()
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


if __name__ == "__main__":
    main()
