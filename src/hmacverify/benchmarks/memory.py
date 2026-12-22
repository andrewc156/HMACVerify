"""Conservative allocation preflight and out-of-band allocation observations."""

import tracemalloc
from collections.abc import Callable

import numpy as np
import psutil

from hmacverify.config import Condition


def memory_budget(condition: Condition, fraction: float) -> tuple[int, int]:
    """Return an estimated working-set upper budget and available allowance in bytes."""
    width = np.dtype(condition.dtype).itemsize
    # Cover generation masks, output copies and worst-case sparse index sorting.
    per_element = 8 * width + (32 if condition.storage == "dense" else 192)
    needed = condition.dimension**2 * per_element + 2**20
    return needed, int(psutil.virtual_memory().available * fraction)


def peak_bytes(operation: Callable[[], bytes]) -> int | None:
    """Measure traced allocations on a separate invocation, respecting an existing tracer."""
    if tracemalloc.is_tracing():
        return None
    tracemalloc.start()
    try:
        operation()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
