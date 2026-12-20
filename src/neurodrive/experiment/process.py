"""Is the process that trains a run still there? (limitation L5.8, ADR-118)

A run killed from outside cannot write that it ended: its ``meta.json`` says "running" for ever.
So every run notes the process that trains it, as ``meta.json``'s ``process``
(:func:`this_process`), and a reader asks the operating system whether that process still exists
(:func:`is_alive`).

A process number (pid) alone is not enough, because the system hands out a dead process's number
again. Each record therefore also holds the moment its process started, as the system reports it:
a process with the same number but another start is a different one, and the run's is gone.
Example: pid 4312 started at 100 and was killed; a browser then gets pid 4312 at 250. 250 is not
100, so the run is not alive.

``system`` says which machine view the number belongs to: Windows, or one Linux process list (a
container has its own). Numbers of another view say nothing here, so the answer is None, unknown.

On Windows ``os.kill(pid, 0)``, the usual test on Linux, *ends* the process. It is never used
there: this module only opens the process for reading.
"""

import os
import sys
from typing import Any

_QUERY = 0x1000  # PROCESS_QUERY_LIMITED_INFORMATION: read times and exit code, nothing else
_STILL_ACTIVE = 259  # the exit code Windows reports for a process that has not ended


def _windows_start(pid: int) -> str | None:
    """The creation time of process ``pid`` (units of 100 ns), or None if it is not running."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    times = [wintypes.FILETIME() for _ in range(4)]  # created, exited, kernel, user
    kernel.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        *[ctypes.POINTER(wintypes.FILETIME)] * 4,
    )
    handle = kernel.OpenProcess(_QUERY, False, pid)
    if not handle:  # no such process, or one of another user: in either case not ours
        return None
    try:
        code = wintypes.DWORD()
        # A dead process can still be opened while someone holds a handle to it.
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
            return None
        if not kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
            return None
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _linux_start(pid: int) -> str | None:
    """The start of process ``pid`` in clock ticks since boot, or None if it is not running."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            fields = f.read().rpartition(")")[2].split()  # the name in (...) may hold spaces
    except OSError:
        return None
    return None if fields[0] in "ZX" else fields[19]  # Z, X: ended, only its entry is left


def _other_start(pid: int) -> str | None:
    """Elsewhere (macOS): only whether ``pid`` exists, with no start time to compare."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # it exists and belongs to another user
    return "unknown"


def process_start(pid: int) -> str | None:
    """When process ``pid`` started, as the system's own text; None if it is not running."""
    if sys.platform == "win32":
        return _windows_start(pid)
    if sys.platform.startswith("linux"):
        return _linux_start(pid)
    return _other_start(pid)


def _system() -> str:
    """Which list of processes this one belongs to (see the module docstring)."""
    if sys.platform.startswith("linux"):
        try:
            return f"linux {os.readlink('/proc/self/ns/pid')}"
        except OSError:
            return "linux"
    return sys.platform


def process_record(pid: int) -> dict[str, Any]:
    """``{"pid", "started", "system"}`` for process ``pid``, to be stored as JSON."""
    return {"pid": pid, "started": process_start(pid), "system": _system()}


def this_process() -> dict[str, Any]:
    """The record of the running process itself (what a run notes about its trainer)."""
    return process_record(os.getpid())


def is_alive(record: dict[str, Any] | None) -> bool | None:
    """Whether the process of ``record`` is still running; None when that cannot be known (no
    record, as in runs from before this note, or one from another system)."""
    if not record or record.get("started") is None or record.get("system") != _system():
        return None
    return process_start(int(record["pid"])) == record["started"]
