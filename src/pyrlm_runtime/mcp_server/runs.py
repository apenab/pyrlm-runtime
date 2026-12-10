"""Registry of ``rlm_run`` agents, each running in its own worker subprocess.

This module does not import ``mcp``. A run lives in a process started from
:mod:`pyrlm_runtime.mcp_server._run_worker`, in a process group of its own,
so a timeout or a cancel kills it and every process it started at once and a
stuck agent cannot hold the server. One reader thread per run follows the
worker's JSONL output until the result line and is the only writer of the
run's final state; the reaper thread, :meth:`RunRegistry.cancel` and
:meth:`RunRegistry.shutdown` only record why they killed the group.
"""

from __future__ import annotations

import array
import atexit
import contextlib
import json
import logging
import math
import os
import secrets
import select
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args

import anyio

from pyrlm_runtime import FinishReason

from . import prompts
from .config import ENV_PREFIX, ServerConfig
from .schemas import RLMRunResponse, RunProgress, RunStatus, TraceStepSummary
from .service import NotFound, ServerBusy

logger = logging.getLogger("pyrlm_runtime.mcp_server")

FAILURE_STATUSES: frozenset[RunStatus] = frozenset(
    {"timeout", "cancelled", "loop_collapsed", "failed"}
)
"""Final statuses that a tool returns with ``is_error=True``."""

MAX_TRACE_STEPS = 50
"""Most recent step summaries kept per run."""

MAX_DOCUMENTS_READ = 50
"""Distinct document ids kept per run, in first-read order."""

MAX_DOC_ID_CHARS = 512
"""Longest document id kept; a longer one is left out, since a cut id names nothing."""

MAX_ERROR_CHARS = 2_000
"""Longest error message kept from a worker."""

_BEARER_TOKEN = ENV_PREFIX + "BEARER_TOKEN"

_POLL_S = 0.2
"""How often the reader checks whether a silent worker has exited."""

_WAIT_POLL_S = 0.05
"""How often :meth:`RunRegistry.wait` checks whether the run has finished."""

_CHUNK_BYTES = 65_536

_SHUTDOWN_WAIT_S = 5.0
"""How long :meth:`RunRegistry.shutdown` waits for the killed workers to be reaped."""

WORKER_ARGV = (sys.executable, "-m", "pyrlm_runtime.mcp_server._run_worker")

_FINISH_REASONS = frozenset(get_args(FinishReason))


@dataclass(eq=False)
class _Run:
    """State of one run. Guarded by the registry lock."""

    proc: subprocess.Popen[bytes]
    cache_dir: str
    max_steps: int
    max_total_tokens: int
    started_at: float
    last_seen: float
    status: RunStatus = "running"
    kill: tuple[RunStatus, str] | None = None
    exited: bool = False
    """The reader has sent the group its last signal and reaps the worker: no one may signal it."""
    answer: str | None = None
    error: str | None = None
    root_steps: int = 0
    subcalls: int = 0
    tokens_used: int = 0
    documents_read: dict[str, None] = field(default_factory=dict)
    trace: deque[TraceStepSummary] = field(default_factory=lambda: deque(maxlen=MAX_TRACE_STEPS))
    finished_at: float | None = None
    pollers: int = 0


class RunRegistry:
    """Start, follow, wait for, cancel and forget ``rlm_run`` agents.

    Each run holds one of ``max_concurrent_runs`` slots from start until its
    process has exited. A running run is killed with status ``timeout`` after
    ``rlm_timeout_s``, and with status ``cancelled`` when nobody has polled it
    for ``run_lease_s`` (a client waiting in :meth:`wait` counts as polling).
    A finished run stays readable for ``run_ttl_s``.

    A run id is the only credential that reads or cancels a run: it is
    unguessable and never logged, and an unknown id and an expired one raise
    the same :class:`NotFound`.
    """

    def __init__(self, config: ServerConfig, *, worker_argv: Sequence[str] | None = None) -> None:
        self._config = config
        self._argv = list(worker_argv or WORKER_ARGV)
        # A JSON line spends at most 6 bytes per character of the answer (a
        # \uXXXX escape), plus room for the other fields.
        self._max_line_bytes = 6 * config.max_response_chars + 65_536
        self._cond = threading.Condition()
        self._runs: dict[str, _Run] = {}
        self._live = 0
        self._closed = False
        self._reaper: threading.Thread | None = None
        atexit.register(self.shutdown)

    def start(
        self,
        *,
        query: str,
        context: str | None,
        max_steps: int,
        max_total_tokens: int,
    ) -> str:
        """Start a worker for ``query`` and return the new run's id.

        Raises:
            ServerBusy: every slot is taken, or the registry is shut down.
        """
        with self._cond:
            if self._closed:
                raise ServerBusy("server busy: the server is shutting down")
            if self._live >= self._config.max_concurrent_runs:
                raise ServerBusy(
                    f"server busy: {self._live} rlm_run calls are running; "
                    "retry when one has finished"
                )
            self._live += 1
            if self._reaper is None:
                self._reaper = threading.Thread(
                    target=self._reap, name="rlm-run-reaper", daemon=True
                )
                self._reaper.start()
        cache_dir = None
        try:
            cache_dir = tempfile.mkdtemp(prefix="pyrlm-run-")
            proc = subprocess.Popen(
                self._argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=True,
                close_fds=True,
                env=_worker_env(),
            )
        except BaseException:
            with self._cond:
                self._live -= 1
            if cache_dir is not None:
                shutil.rmtree(cache_dir, ignore_errors=True)
            raise
        request = {
            "config": self._config.model_dump(mode="json"),
            "query": query,
            "context": context,
            "max_steps": max_steps,
            "max_total_tokens": max_total_tokens,
            "cache_dir": cache_dir,
            "sys_path": list(sys.path),
        }
        now = time.monotonic()
        run = _Run(
            proc=proc,
            cache_dir=cache_dir,
            max_steps=max_steps,
            max_total_tokens=max_total_tokens,
            started_at=now,
            last_seen=now,
        )
        run_id = secrets.token_urlsafe(32)
        with self._cond:
            self._runs[run_id] = run
            self._cond.notify()
        threading.Thread(
            target=self._follow,
            args=(run, json.dumps(request).encode() + b"\n"),
            name="rlm-run-reader",
            daemon=True,
        ).start()
        return run_id

    def snapshot(self, run_id: str, *, include_trace: bool = False) -> RLMRunResponse:
        """The run's current state, within ``max_response_chars``. Renews its lease.

        Raises:
            NotFound: the id is unknown or the run has expired.
        """
        with self._cond:
            run = self._find(run_id)
            now = time.monotonic()
            run.last_seen = now
            running = run.status == "running"
            response = RLMRunResponse(
                run_id=run_id,
                status=run.status,
                answer=run.answer,
                progress=RunProgress(
                    root_steps=run.root_steps,
                    max_steps=run.max_steps,
                    subcalls=run.subcalls,
                    tokens_used=run.tokens_used,
                    max_total_tokens=run.max_total_tokens,
                    elapsed_s=round((run.finished_at or now) - run.started_at, 3),
                ),
                documents_read=list(run.documents_read),
                trace=list(run.trace) if include_trace else None,
                next_action=prompts.run_next_action(run_id) if running else None,
                error=run.error,
            )
        return _fit(response, self._config.max_response_chars)

    async def wait(self, run_id: str, timeout: float) -> None:
        """Return when the run has finished or after ``timeout`` seconds.

        The lease cannot expire while a caller waits here.

        Raises:
            NotFound: the id is unknown or the run has expired.
        """
        with self._cond:
            run = self._find(run_id)
            if run.status != "running":
                return
            run.pollers += 1
        try:
            with anyio.move_on_after(timeout):
                while True:
                    with self._cond:
                        if run.status != "running":
                            return
                    await anyio.sleep(_WAIT_POLL_S)
        finally:
            with self._cond:
                run.pollers -= 1
                run.last_seen = time.monotonic()
                self._cond.notify()

    def cancel(self, run_id: str, *, reason: str = "cancelled by the client") -> None:
        """Kill a running run; its status becomes ``cancelled``. No-op once it has finished.

        Raises:
            NotFound: the id is unknown or the run has expired.
        """
        with self._cond:
            self._kill(self._find(run_id), "cancelled", reason)

    def shutdown(self) -> None:
        """Kill every running worker and remove its cache directory. Idempotent.

        Waits up to ``_SHUTDOWN_WAIT_S`` for each reader thread to reap its
        worker; only that thread reaps, so no signal can reach a reused pid.
        """
        with self._cond:
            self._closed = True
            running = [run for run in self._runs.values() if run.status == "running"]
            for run in running:
                self._kill(run, "cancelled", "the server shut down")
            self._cond.notify_all()
            deadline = time.monotonic() + _SHUTDOWN_WAIT_S
            while any(run.status == "running" for run in running):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
        for run in running:
            shutil.rmtree(run.cache_dir, ignore_errors=True)

    def _find(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None:
            raise NotFound("run not found or expired")
        return run

    def _kill(self, run: _Run, status: RunStatus, message: str) -> None:
        # Lock held. The reader thread turns the kill into the final status.
        if run.status != "running" or run.kill is not None or run.exited:
            return
        run.kill = (status, message)
        _kill_group(run.proc)

    def _follow(self, run: _Run, request: bytes) -> None:
        proc = run.proc
        assert proc.stdin is not None and proc.stdout is not None
        result: dict[str, Any] | None = None
        error: str | None = None
        try:
            with contextlib.suppress(OSError):
                proc.stdin.write(request)
                proc.stdin.flush()
            for line in _read_lines(proc, self._max_line_bytes):
                try:
                    event = json.loads(line)
                    kind = event["event"]
                    if kind == "result":
                        if event.get("finish_reason") not in _FINISH_REASONS:
                            raise ValueError(
                                f"unknown finish_reason {event.get('finish_reason')!r}"
                            )
                        result = event
                        break
                    if kind == "error":
                        error = str(event["message"])[:MAX_ERROR_CHARS]
                    else:
                        with self._cond:
                            _apply(run, kind, event)
                except Exception:
                    logger.warning("rlm_run worker wrote an unreadable line", exc_info=True)
        except _LineTooLong:
            with self._cond:
                self._kill(
                    run,
                    "failed",
                    f"the run worker wrote a line longer than {self._max_line_bytes} bytes",
                )
        finally:
            # The result is in, or the worker has exited: nothing else in its group
            # may live on. The worker is not reaped yet, so its pid still names
            # this group; once it is, nobody may signal the group again.
            with self._cond:
                run.exited = True
                _kill_group(proc)
            proc.wait()
            with contextlib.suppress(OSError):
                proc.stdin.close()
            proc.stdout.close()
            shutil.rmtree(run.cache_dir, ignore_errors=True)
            self._finish(run, result, error)

    def _finish(self, run: _Run, result: dict[str, Any] | None, error: str | None) -> None:
        with self._cond:
            run.status, run.error = _final_state(result, run.kill, error, run.proc.returncode)
            if result is not None and run.status == result.get("finish_reason"):
                run.answer = result.get("answer")
                run.tokens_used = int(result.get("tokens_used") or run.tokens_used)
            run.finished_at = time.monotonic()
            self._live -= 1
            self._cond.notify_all()
        logger.info(
            "rlm_run status=%s root_steps=%d tokens=%d elapsed_s=%.1f",
            run.status,
            run.root_steps,
            run.tokens_used,
            run.finished_at - run.started_at,
        )

    def _reap(self) -> None:
        with self._cond:
            while not self._closed:
                now = time.monotonic()
                wake = math.inf
                for run_id, run in list(self._runs.items()):
                    wake = min(wake, self._enforce(run_id, run, now))
                self._cond.wait(None if wake == math.inf else wake - now)

    def _enforce(self, run_id: str, run: _Run, now: float) -> float:
        """Apply the deadline ``run`` has passed and return its next one. Lock held."""
        config = self._config
        if run.finished_at is not None:
            forget_at = run.finished_at + config.run_ttl_s
            if now < forget_at:
                return forget_at
            del self._runs[run_id]
            return math.inf
        if run.kill is not None:
            return math.inf
        timeout_at = run.started_at + config.rlm_timeout_s
        if now >= timeout_at:
            self._kill(run, "timeout", f"the run exceeded {config.rlm_timeout_s:g} s")
            return math.inf
        if run.pollers:
            return timeout_at
        lease_at = run.last_seen + config.run_lease_s
        if now >= lease_at:
            self._kill(
                run,
                "cancelled",
                f"lease expired: nobody polled the run for {config.run_lease_s:g} s",
            )
            return math.inf
        return min(timeout_at, lease_at)


def _worker_env() -> dict[str, str]:
    """The server's environment without the bearer token, which the worker never needs."""
    return {name: value for name, value in os.environ.items() if name != _BEARER_TOKEN}


def _final_state(
    result: dict[str, Any] | None,
    kill: tuple[RunStatus, str] | None,
    error: str | None,
    returncode: int | None,
) -> tuple[RunStatus, str | None]:
    """Status and error of a finished run.

    A valid result wins, so a run that answered just before a kill keeps its
    answer; then the reason for a kill; then the worker's own error; then its
    exit code.
    """
    finish_reason = None if result is None else result.get("finish_reason")
    if finish_reason in _FINISH_REASONS:
        return finish_reason, None
    if kill is not None:
        return kill
    if error is not None:
        return "failed", error
    return "failed", f"the run worker exited unexpectedly (exit code {returncode})"


class _LineTooLong(Exception):
    pass


def _read_lines(proc: subprocess.Popen[bytes], max_bytes: int) -> Iterator[bytes]:
    """Yield each line the worker writes, until its stdout closes or it exits.

    A child that left the worker's group can hold the pipe open, and write to
    it, after the worker is gone. So before each read this checks, without
    reaping, whether the worker has exited; once it has, it reads the bytes in
    the pipe at that moment, which hold everything the worker wrote (it cannot
    exit while blocked on a full pipe), and stops. The bytes carry no writer:
    a child that writes before the exit is seen can still put a line in them.

    Raises:
        _LineTooLong: a line, complete or not, passed ``max_bytes``.
    """
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    pending = bytearray()
    with _ExitProbe(proc.pid) as probe, selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            ready = selector.select(_POLL_S)
            if probe.exited():
                yield from _lines(pending, _buffered(fd), max_bytes)
                return
            if not ready:
                continue
            chunk = os.read(fd, _CHUNK_BYTES)
            if not chunk:
                return
            yield from _lines(pending, chunk, max_bytes)


def _lines(pending: bytearray, chunk: bytes, max_bytes: int) -> Iterator[bytes]:
    """Yield the lines ``chunk`` completes; keep its unfinished end in ``pending``."""
    start = 0
    while (end := chunk.find(b"\n", start)) >= 0:
        pending += chunk[start:end]
        if len(pending) > max_bytes:
            raise _LineTooLong
        yield bytes(pending)
        pending.clear()
        start = end + 1
    pending += chunk[start:]
    if len(pending) > max_bytes:
        raise _LineTooLong


def _buffered(fd: int) -> bytes:
    """The bytes in the pipe ``fd`` right now, and none written after."""
    # POSIX only, like the rest of rlm_run; imported here so the module loads anywhere.
    import fcntl
    import termios

    size = array.array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, size)
    data = bytearray()
    while len(data) < size[0] and (chunk := os.read(fd, size[0] - len(data))):
        data += chunk
    return bytes(data)


class _ExitProbe:
    """Tells whether a child has exited without reaping it, so its pid stays reserved.

    Linux has ``waitid`` with ``WNOWAIT``. macOS lacks ``waitid``; there a
    kqueue watches for the exit, and a registration refused with ``ESRCH``
    means the child had already exited (it is an unreaped zombie: the caller
    is its only reaper).
    """

    def __init__(self, pid: int) -> None:
        self._pid = pid
        self._exited = False
        self._kqueue: Any = None
        if not hasattr(os, "waitid"):
            self._kqueue = select.kqueue()
            watch = select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD, select.KQ_NOTE_EXIT)
            try:
                self._kqueue.control([watch], 0, 0)
            except ProcessLookupError:
                self._exited = True

    def exited(self) -> bool:
        if not self._exited:
            if self._kqueue is not None:
                self._exited = bool(self._kqueue.control(None, 1, 0))
            else:
                flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
                try:
                    self._exited = os.waitid(os.P_PID, self._pid, flags) is not None
                except ChildProcessError:
                    self._exited = True
        return self._exited

    def __enter__(self) -> _ExitProbe:
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._kqueue is not None:
            self._kqueue.close()


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL the worker and every process it started in its group.

    The worker leads its own group (``start_new_session=True``), so the
    group id is its pid.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def _fit(response: RLMRunResponse, budget: int) -> RLMRunResponse:
    """Fit ``response`` within ``budget`` characters of JSON, the text the tools send.

    Drops the oldest trace steps first, then the last document ids, then the
    end of the answer. The error is capped when it is read
    (:data:`MAX_ERROR_CHARS`) and kept whole here, so a run never loses why it
    failed.
    """
    trace = list(response.trace or [])
    documents = list(response.documents_read)
    answer = response.answer
    while (excess := _size(response) - budget) > 0:
        if trace:
            trace.pop(0)
        elif documents:
            documents.pop()
        elif answer:
            answer = answer[: max(0, len(answer) - excess)]
        else:
            break
        response = response.model_copy(
            update={
                "trace": trace if response.trace is not None else None,
                "documents_read": documents,
                "answer": answer,
                "truncated": True,
            }
        )
    return response


def _size(response: RLMRunResponse) -> int:
    return len(json.dumps(response.model_dump(mode="json"), ensure_ascii=False))


def _apply(run: _Run, kind: str, event: dict[str, Any]) -> None:
    if kind == "step":
        run.trace.append(TraceStepSummary.model_validate(event["step"]))
        progress = event["progress"]
        run.root_steps = int(progress["root_steps"])
        run.subcalls = int(progress["subcalls"])
        run.tokens_used = int(progress["tokens_used"])
    elif kind == "document" and len(run.documents_read) < MAX_DOCUMENTS_READ:
        doc_id = str(event["doc_id"])
        if len(doc_id) <= MAX_DOC_ID_CHARS:
            run.documents_read.setdefault(doc_id, None)
