"""One-based DiT call indices, with refresh phase relative to the last warm-up call."""
from math import ceil


def dense_calls(n, warmup, refresh_period):
    if n <= 0 or not 0 < warmup <= 1 or (refresh_period is not None and refresh_period < 1):
        raise ValueError("Invalid schedule")
    w = ceil(n*warmup)
    calls = set(range(1,w+1)) | {n}
    if refresh_period is not None:
        calls.update(range(w+refresh_period,n,refresh_period))
    return sorted(calls)


def q_ceiling(n, warmup, period, permanent_frames):
    return (n-len(dense_calls(n,warmup,period)))/n * (21-permanent_frames)/21
