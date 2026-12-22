"""Paired, full-tag comparisons with no implied known-answer result."""

import hmac
import random
from collections.abc import Iterator

from hmacverify.models import ALGORITHMS, TAG_BYTES, Algorithm, Check, outcome
from hmacverify.verification import BACKENDS, PUBLIC_KEY
from hmacverify.verification.reference import load_vectors


def ordinary_inputs() -> Iterator[tuple[str, bytes, bytes]]:
    """Yield named public examples, then the original RFC inputs for full-tag comparisons."""
    yield "Empty", PUBLIC_KEY, b""
    yield "One byte", PUBLIC_KEY, b"x"
    yield "ASCII", PUBLIC_KEY, b"Hello, HMACVerify!"
    yield "UTF-8", PUBLIC_KEY, "π ≈ 3.14 · 東京".encode()
    yield "All byte values", PUBLIC_KEY, bytes(range(256))
    yield "Embedded nulls", PUBLIC_KEY, b"A\x00B\x00C"
    rng = random.Random(4231)
    yield "Seeded 257 B", PUBLIC_KEY, rng.randbytes(257)
    yield "Seeded 1 MiB", PUBLIC_KEY, rng.randbytes(1 << 20)
    for vector in load_vectors():
        yield (
            f"RFC 4231 #{vector.id}",
            bytes.fromhex(vector.key_hex),
            bytes.fromhex(vector.message_hex),
        )


def compare_tags(
    case: str,
    message: bytes,
    algorithm: Algorithm,
    *,
    key: bytes = PUBLIC_KEY,
    captured: dict[str, bytes] | None = None,
) -> Check:
    """Compare a pair of complete tags, retaining any successful peer on error."""
    tags: dict[str, bytes] = {}
    errors = []
    for name, backend in BACKENDS.items():
        try:
            inputs: list[bytes] = []
            value = backend(
                key, message, algorithm, observe=inputs.append if captured is not None else None
            )
            if captured is not None and len(inputs) == 1:
                captured[name] = inputs[0]
            if len(value) != TAG_BYTES[algorithm]:
                raise ValueError("Invalid HMAC length")
            tags[name] = value
        except Exception as exc:
            errors.append(f"{name} {type(exc).__name__}")
    a, b = tags.get("stdlib"), tags.get("pycryptodome")
    status = "error" if a is None or b is None else outcome(hmac.compare_digest(a, b))
    return Check(
        "agreement",
        case,
        status,
        algorithm,
        "stdlib / pycryptodome",
        len(message),
        actual=a.hex() if a is not None else None,
        peer_actual=b.hex() if b is not None else None,
        detail=", ".join(errors),
    )


def agreement_checks() -> list[Check]:
    """Run paired checks on identical byte sequences and keys."""
    return [
        compare_tags(case, message, algorithm, key=key)
        for case, key, message in ordinary_inputs()
        for algorithm in ALGORITHMS
    ]
