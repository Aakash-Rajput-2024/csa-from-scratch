"""region(name): NVTX range, shows on the nsys timeline.  time_fn(fn): median ms of one call."""
import contextlib
import statistics
import time

import torch

_CUDA = torch.cuda.is_available()


def sync():
    if _CUDA:
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


@contextlib.contextmanager
def region(name):
    if _CUDA:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if _CUDA:
            torch.cuda.nvtx.range_pop()


def time_fn(fn, warmup=10, reps=50):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        if _CUDA:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        else:
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)
