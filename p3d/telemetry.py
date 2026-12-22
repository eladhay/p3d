"""Time and memory telemetry: progress lines that say which stage grew before a run is killed for memory or time."""

from __future__ import annotations

import time
from typing import Optional


def peak_mb() -> Optional[float]:
    """Peak resident memory of this process so far (MB), or None where the platform does not report it."""
    try:
        import platform
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1024 * 1024 if platform.mac_ver()[0] else 1024          # bytes on Apple systems, KiB on Linux
    return round(peak / unit, 1)


def rss_mb() -> Optional[float]:
    """Resident memory of this process now (MB), or None where /proc is not available: the peak alone cannot
    show memory that a stage frees again, nor what a later stage starts from."""
    try:
        import os
        with open("/proc/self/statm") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, 1)
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def release_memory() -> None:
    """Hand freed memory back to the system: collect cycles, then (glibc) trim the heap. Memory a finished stage
    frees otherwise stays resident (freed small and mid-sized arrays fragment the heap), so the next stage starts
    from the earlier stage's peak instead of what it still holds."""
    import gc
    gc.collect()
    try:
        import ctypes
        import ctypes.util
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except OSError:
        pass


def stamp(log, t0: float):
    """Log with elapsed time and peak memory (and the resident memory now, where known), so a run killed for
    memory still shows the stage that grew."""
    def stamped(*a):
        peak, now = peak_mb(), rss_mb()
        mem = '' if peak is None else f' {peak:7.0f}MB' + ('' if now is None else f' (now {now:.0f}MB)')
        log(f"[{time.time() - t0:6.1f}s{mem}]", *a)
    return stamped


def nbytes(obj, _seen: Optional[set] = None) -> int:
    """Array bytes held by ``obj`` (arrays, KD-trees, containers and plain objects, each counted once): what a
    cache entry costs, cheaply estimated (Python object overhead is not counted)."""
    import numpy as np
    seen = set() if _seen is None else _seen
    if id(obj) in seen or obj is None or isinstance(obj, (int, float, str, bytes, bool)):
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return 0 if obj.base is not None and id(obj.base) in seen else obj.nbytes
    if isinstance(obj, dict):
        return sum(nbytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(nbytes(v, seen) for v in obj)
    if hasattr(obj, "data") and hasattr(obj, "indices") and hasattr(obj, "query"):     # a KD-tree
        return sum(nbytes(getattr(obj, k), seen) for k in ("data", "indices"))
    d = getattr(obj, "__dict__", None)
    return nbytes(d, seen) if d else 0


def mb(n: int) -> str:
    return f"{n / 2 ** 20:.0f}MB"
