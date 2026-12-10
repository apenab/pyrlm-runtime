"""Stand-in for the ``rlm_run`` worker that breaks the protocol on purpose.

Usage: ``python _stand_in_worker.py <pid file> <mode>``. It writes its pid,
reads the request line, then:

- ``result_then_hang``: writes a ``completed`` result and never exits; it
  ignores SIGTERM and a non-daemon thread keeps it alive.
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


if __name__ == "__main__":
    main()
