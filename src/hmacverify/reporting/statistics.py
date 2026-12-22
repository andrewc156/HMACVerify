"""Per-condition descriptive statistics with optional t intervals for sample means."""

from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.stats import t

GROUP = (
    "dimension",
    "dtype",
    "storage",
    "layout",
    "order",
    "byteorder",
    "mode",
    "implementation",
    "algorithm",
)
METRICS = (
    "message_bytes",
    "generation_ns",
    "serialization_ns",
    "hmac_ns",
    "end_to_end_ns",
    "throughput_mb_s",
    "peak_bytes",
)


@lru_cache
def _critical(n: int) -> float:
    return float(t.ppf(0.975, n - 1))


def describe(values: list[float], *, interval: bool = True) -> dict[str, float | int | None]:
    """Compute linear quartiles and a sample SD. Avoid intervals for tiny or fixed samples."""
    n = len(values)
    if not n or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite sample")
    q1, median, q3 = np.percentile(values, (25, 50, 75))
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else None
    half = _critical(n) * sd / np.sqrt(n) if interval and n >= 10 and sd else None
    return {
        "n": n,
        "mean": mean,
        "median": float(median),
        "std": sd,
        "iqr": float(q3 - q1),
        "min": min(values),
        "max": max(values),
        "ci95_low": float(mean - half) if half is not None else None,
        "ci95_high": float(mean + half) if half is not None else None,
    }


def summarize(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Never pool measurements across different matrix or authentication settings."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in GROUP)].append(row)
    summary = []
    for keys, samples in sorted(grouped.items()):
        condition = dict(zip(GROUP, keys, strict=True))
        for metric in METRICS:
            data = [r[metric] for r in samples if r[metric] is not None]
            if data:
                stats = describe(data, interval=metric not in ("message_bytes", "peak_bytes"))
                summary.append({**condition, "metric": metric, **stats})
    return summary
