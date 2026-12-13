"""Undo CPU pinning picked up while the process was starting.

MPI_Init in an MPI-linked ``libcharmm`` binds the calling process to one core (seen with OpenMPI started as a
singleton: ``Cpus_allowed_list: 0`` on a 24-core machine). The JAX-MD loop then runs its host work — XLA host
threads, record-time numpy checks, HDF5 writes — on that single core. The mask the process was *launched* with
is remembered at import and put back before the MD loop, so a deliberate ``taskset`` or a scheduler's cpuset is
kept as it was.
"""

from __future__ import annotations

import os

__all__ = ["launch_affinity", "restore_launch_affinity"]


def _current() -> frozenset[int] | None:
    try:
        return frozenset(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not Linux
        return None


_LAUNCH_AFFINITY = _current()


def launch_affinity() -> frozenset[int] | None:
    """CPU set of the process when this module was first imported (None where the OS has no affinity call)."""
    return _LAUNCH_AFFINITY


def restore_launch_affinity(*, quiet: bool = False) -> bool:
    """Put back the launch CPU set if the process has since been narrowed. True when the mask changed.

    ``KARML_KEEP_CPU_AFFINITY=1`` leaves the mask alone.
    """
    if (os.environ.get("KARML_KEEP_CPU_AFFINITY") or "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    now = _current()
    if _LAUNCH_AFFINITY is None or now is None or now >= _LAUNCH_AFFINITY:
        return False
    try:
        os.sched_setaffinity(0, _LAUNCH_AFFINITY)
    except OSError:
        return False
    # The mask is per thread: threads started while pinned (XLA, BLAS, HDF5) inherited the narrow one.
    try:
        tids = [int(t) for t in os.listdir("/proc/self/task")]
    except OSError:
        tids = []
    for tid in tids:
        try:
            os.sched_setaffinity(tid, _LAUNCH_AFFINITY)
        except OSError:  # thread ended, or not ours to move
            pass
    if not quiet:
        print(f"[cpu] process was pinned to {len(now)} of {len(_LAUNCH_AFFINITY)} CPUs during start-up "
              "(MPI binding); launch CPU set restored. KARML_KEEP_CPU_AFFINITY=1 keeps the pinning.", flush=True)
    return True
