"""Terminate a worker process together with all of its descendants (Linux ``/proc``).

Why this exists
---------------
Triton compiles a kernel by running ``ptxas`` with ``subprocess.run`` from inside the
task worker.  When a task times out we ``terminate()``/``kill()`` the worker, but the
signal reaches only the Python process: ``ptxas`` is re-parented to PID 1 and keeps
running.  Observed on the RTX box (2026-11-23): five orphan ``ptxas-blackwell`` processes,
each at 100% CPU for 30-80 minutes on 7-17 MB PTX files, holding about 40 GB RSS together.

No third-party dependency (psutil is not guaranteed in the profiler environment).
"""
from __future__ import annotations

import os
import signal
import time
from typing import Dict, List, Optional, Tuple

PID = int
Snapshot = List[Tuple[PID, int]]  # (pid, starttime): starttime guards against PID reuse


def parse_stat(text: str) -> Optional[Tuple[PID, int]]:
    """``(ppid, starttime)`` from the text of ``/proc/<pid>/stat``.

    ``comm`` is parenthesised and may itself contain spaces and parentheses, so the
    fields are taken after the *last* ``)``.
    """
    try:
        rest = text.rsplit(")", 1)[1].split()
        return int(rest[1]), int(rest[19])  # fields 4 (ppid) and 22 (starttime)
    except (IndexError, ValueError):
        return None


def _read_stat(pid: PID) -> Optional[Tuple[PID, int]]:
    try:
        with open(f"/proc/{pid}/stat", "r") as fh:
            return parse_stat(fh.read())
    except OSError:
        return None


def _children_map() -> Dict[PID, List[PID]]:
    children: Dict[PID, List[PID]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return children
    for name in names:
        if not name.isdigit():
            continue
        st = _read_stat(int(name))
        if st is not None:
            children.setdefault(st[0], []).append(int(name))
    return children


def snapshot_descendants(pid: PID) -> Snapshot:
    """All current descendants of ``pid`` (children, grandchildren, ...), excluding ``pid``."""
    children = _children_map()
    out: Snapshot = []
    seen = {pid}
    todo = list(children.get(pid, []))
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        st = _read_stat(cur)
        if st is not None:
            out.append((cur, st[1]))
        todo.extend(children.get(cur, []))
    return out


def kill_snapshot(snapshot: Snapshot, sig: int = signal.SIGKILL) -> List[PID]:
    """Signal every snapshotted process that is still the *same* process (same starttime)."""
    signalled: List[PID] = []
    for pid, starttime in snapshot:
        st = _read_stat(pid)
        if st is None or st[1] != starttime:
            continue  # gone, or the PID was reused by something else
        try:
            os.kill(pid, sig)
            signalled.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return signalled


def _alive(pid: PID) -> bool:
    st = _read_stat(pid)
    if st is None:
        return False
    try:  # zombies still have a /proc entry; treat them as dead
        with open(f"/proc/{pid}/stat", "r") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _reap(proc, timeout: float) -> None:
    """Wait for ``proc`` (``multiprocessing.Process`` or ``subprocess.Popen``) without raising."""
    try:
        if hasattr(proc, "join"):
            proc.join(timeout=timeout)
        elif hasattr(proc, "wait"):
            proc.wait(timeout=timeout)
    except Exception:  # noqa: BLE001 - best effort cleanup
        pass


def terminate_process_tree(proc, term_timeout: float = 3.0, kill_timeout: float = 3.0) -> List[PID]:
    """Stop ``proc`` and all its descendants; returns the descendant PIDs that were signalled.

    The descendants are snapshotted *before* the parent dies (afterwards they are
    re-parented and can no longer be found), then SIGTERM -> SIGKILL on the parent and
    SIGKILL on whatever descendants are still alive.  Safe to call on an already dead
    process.
    """
    pid = getattr(proc, "pid", None)
    if pid is None:
        return []
    snapshot = snapshot_descendants(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.monotonic() + term_timeout
    while _alive(pid) and time.monotonic() < deadline:
        _reap(proc, 0.05)
        time.sleep(0.02)
    if _alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        _reap(proc, kill_timeout)
    _reap(proc, 0.1)
    return kill_snapshot(snapshot, signal.SIGKILL)


def stop_process(process, term_timeout: float = 3.0) -> None:
    """Drop-in replacement for ``terminate(); join(); kill()`` that also reaps descendants.

    Set ``KERNELGYM_KILL_PROCESS_TREE=0`` to get the old behaviour (parent only).
    """
    if os.environ.get("KERNELGYM_KILL_PROCESS_TREE", "1") != "0":
        terminate_process_tree(process, term_timeout=term_timeout)
        return
    process.terminate()
    process.join(timeout=term_timeout)
    if process.is_alive():
        process.kill()
        process.join()
