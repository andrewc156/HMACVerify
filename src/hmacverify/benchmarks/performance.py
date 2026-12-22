"""Controlled stage timings and independently measured end-to-end latency."""

import hmac
import random
from dataclasses import asdict
from itertools import product
from time import perf_counter_ns
from typing import Any

import numpy as np
from scipy import sparse

from hmacverify.benchmarks.memory import memory_budget, peak_bytes
from hmacverify.config import Condition, Profile
from hmacverify.models import ALGORITHMS, Algorithm
from hmacverify.serialization import Matrix, serialize
from hmacverify.verification import BACKENDS, PUBLIC_KEY


def generate(condition: Condition, profile: Profile) -> Matrix:
    """Use the same seeded numerical values across backends, layouts and representations."""
    n = condition.dimension
    rng = np.random.Generator(np.random.PCG64([profile.seed, n]))
    dtype = np.dtype(condition.dtype)
    if dtype.kind == "f":
        matrix = rng.random((n, n), dtype=dtype)
    else:
        matrix = rng.integers(1, 101, size=(n, n), dtype=dtype)
    if profile.density < 1:
        matrix[rng.random((n, n)) >= profile.density] = 0
    if condition.storage == "csr":
        return sparse.csr_matrix(matrix)
    if condition.storage == "coo":
        return sparse.coo_matrix(matrix)
    return np.asfortranarray(matrix) if condition.layout == "F" else matrix


def measure(condition: Condition, profile: Profile, index: int) -> dict[str, Any]:
    """Checkpoint one condition. Randomize all four pairings within each repetition."""
    needed, available = memory_budget(condition, profile.memory_fraction)
    if needed > available:
        return {
            "condition": asdict(condition),
            "skipped": f"Need {needed} bytes, budget {available}",
            "rows": [],
        }

    schedule = random.Random(f"{profile.seed}-{index}")
    pairs = list(product(ALGORITHMS, BACKENDS))
    rows = []

    def encode(matrix: Matrix) -> bytes:
        return serialize(
            matrix, order=condition.order, byteorder=condition.byteorder, mode=condition.mode
        )

    for repetition in range(-profile.warmups, profile.repetitions):
        schedule.shuffle(pairs)
        observed: dict[Algorithm, bytes] = {}
        for position, (algorithm, implementation) in enumerate(pairs):
            backend = BACKENDS[implementation]
            start = perf_counter_ns()
            matrix = generate(condition, profile)
            generated = perf_counter_ns()
            payload = encode(matrix)
            encoded = perf_counter_ns()
            tag = backend(PUBLIC_KEY, payload, algorithm)
            finished = perf_counter_ns()
            size = len(payload)
            del matrix, payload

            def pipeline(algo: Algorithm = algorithm, name: str = implementation) -> bytes:
                return BACKENDS[name](PUBLIC_KEY, encode(generate(condition, profile)), algo)

            before = perf_counter_ns()
            repeated_tag = pipeline()
            elapsed = perf_counter_ns() - before
            peer = observed.setdefault(algorithm, tag)
            if not hmac.compare_digest(tag, peer) or not hmac.compare_digest(tag, repeated_tag):
                raise RuntimeError(
                    f"Tag mismatch for {condition}, {algorithm}, repetition {repetition}"
                )
            if repetition < 0:
                continue
            auth_ns = finished - encoded
            rows.append(
                {
                    **asdict(condition),
                    "algorithm": algorithm,
                    "implementation": implementation,
                    "repetition": repetition,
                    "position": position,
                    "message_bytes": size,
                    "generation_ns": generated - start,
                    "serialization_ns": encoded - generated,
                    "hmac_ns": auth_ns,
                    "end_to_end_ns": elapsed,
                    "throughput_mb_s": size * 1000 / auth_ns if auth_ns else None,
                    "peak_bytes": peak_bytes(pipeline) if repetition == 0 else None,
                }
            )
    return {"condition": asdict(condition), "skipped": None, "rows": rows}
