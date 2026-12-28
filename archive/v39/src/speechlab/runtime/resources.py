import os
import resource

from speechlab.runtime.offline import isolate


def configure(cores: int) -> None:
    if cores not in (1, 2):
        raise ValueError("Expected one or two cores")
    allowed = sorted(os.sched_getaffinity(0))[:cores]
    os.sched_setaffinity(0, allowed)
    isolate()


def check_memory(limit_mb: int) -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if peak > limit_mb:
        raise MemoryError(f"Peak RSS {peak:.1f} MiB exceeds {limit_mb} MiB")
    return peak
