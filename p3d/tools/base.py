"""Shared subprocess plumbing. Every external tool goes through ``run`` so results are uniform."""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence


class ToolUnavailable(RuntimeError):
    """The tool (or a prerequisite such as Docker) is missing. Exit code hints mirror the skill."""

    def __init__(self, message: str, exit_code: int = 127):
        super().__init__(message)
        self.exit_code = exit_code


@dataclass
class RunResult:
    command: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def summary(self) -> dict:
        return {"command": self.command, "returncode": self.returncode,
                "stdout_tail": self.stdout[-2000:], "stderr_tail": self.stderr[-2000:], **self.extra}


OUTPUT_HEAD = 1 << 20      # characters kept from the start of each output stream ...
OUTPUT_TAIL = 1 << 20      # ... and from its end: a tool that logs without end cannot fill memory


class _Capture:
    """One output stream read to its end, keeping its first OUTPUT_HEAD and last OUTPUT_TAIL characters (what is
    dropped between them is said where it was)."""

    def __init__(self, stream):
        self.head, self.tail, self.tail_len, self.dropped = [], deque(), 0, 0
        self._head_len = 0
        self._lock = threading.Lock()                # read by ``text`` while a reader left running may still add
        self.thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self.thread.start()

    def _read(self, stream) -> None:
        try:
            for chunk in iter(lambda: stream.read(1 << 16), ""):
                with self._lock:
                    self._add(chunk)
        except (OSError, ValueError):                # the pipe closed under a killed process
            pass

    def _add(self, chunk: str) -> None:
        if self._head_len < OUTPUT_HEAD:
            take = chunk[:OUTPUT_HEAD - self._head_len]
            self.head.append(take)
            self._head_len += len(take)
            chunk = chunk[len(take):]
        if chunk:
            self.tail.append(chunk)
            self.tail_len += len(chunk)
            while self.tail_len - len(self.tail[0]) >= OUTPUT_TAIL:
                self.dropped += len(self.tail[0])
                self.tail_len -= len(self.tail.popleft())

    def close(self, stream) -> None:
        """Close the pipe once its reader is done (a reader still blocked on it keeps it)."""
        if not self.thread.is_alive():
            stream.close()

    def text(self) -> str:
        with self._lock:
            head, tail, dropped = "".join(self.head), "".join(self.tail), self.dropped
        if len(tail) > OUTPUT_TAIL:
            dropped += len(tail) - OUTPUT_TAIL
            tail = tail[-OUTPUT_TAIL:]
        gap = f"\n[p3d] ... {dropped} characters of output not kept ...\n" if dropped else ""
        return head + gap + tail


def run(command: Sequence[str], cwd: Optional[str] = None, env: Optional[dict] = None,
        timeout: Optional[float] = None) -> RunResult:
    """Run to completion. A run past ``timeout`` is killed and comes back as a failed result (exit 124, as
    ``timeout(1)``, with ``extra["timed_out"]``) carrying what it printed so far, not as an exception. Each output
    stream keeps its first OUTPUT_HEAD and last OUTPUT_TAIL characters."""
    proc = subprocess.Popen(list(command), cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    out, err = _Capture(proc.stdout), _Capture(proc.stderr)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        for c, stream in ((out, proc.stdout), (err, proc.stderr)):
            c.thread.join(timeout=5)                 # a child the tool started may still hold the pipe open
            c.close(stream)
        stderr = err.text() + f"\n[p3d] {command[0]} timed out after {timeout:g} s and was killed\n"
        return RunResult(list(command), 124, out.text(), stderr, extra={"timed_out": True, "timeout_s": timeout})
    for c, stream in ((out, proc.stdout), (err, proc.stderr)):
        c.thread.join()
        c.close(stream)
    return RunResult(list(command), proc.returncode, out.text(), err.text())
