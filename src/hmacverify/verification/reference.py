"""Independent known-answer checks against RFC 4231 sections 4.2 through 4.8."""

import hmac
import json
from dataclasses import dataclass
from importlib.resources import files

from hmacverify.models import ALGORITHMS, TAG_BYTES, Check, outcome
from hmacverify.verification import BACKENDS


@dataclass(frozen=True)
class Vector:
    """Published inputs and answers, including the one truncated case."""

    id: int
    description: str
    key_hex: str
    message_hex: str
    expected: dict[str, str]
    length_bytes: dict[str, int]
    truncation_bits: int | None
    source: str


def load_vectors() -> list[Vector]:
    """Reject missing cases or inconsistent tag lengths before running a check."""
    source = files("hmacverify").joinpath("data/rfc4231.json")
    vectors = [Vector(**row) for row in json.loads(source.read_text(encoding="utf-8"))]
    if [v.id for v in vectors] != list(range(1, 8)):
        raise ValueError("Expected exactly RFC 4231 cases 1 through 7")
    for v in vectors:
        for algo in ALGORITHMS:
            length = 16 if v.id == 5 else TAG_BYTES[algo]
            if (
                v.truncation_bits != (128 if v.id == 5 else None)
                or v.length_bytes[algo] != length
                or len(bytes.fromhex(v.expected[algo])) != length
            ):
                raise ValueError(f"Inconsistent RFC 4231 case {v.id} length for {algo}")
    return vectors


def reference_checks() -> list[Check]:
    """Run all 28 checks, continuing independently after any backend error."""
    rows = []
    for vector in load_vectors():
        key = bytes.fromhex(vector.key_hex)
        message = bytes.fromhex(vector.message_hex)
        for algo in ALGORITHMS:
            expected = bytes.fromhex(vector.expected[algo])
            for name, backend in BACKENDS.items():
                case = f"RFC 4231 #{vector.id}"
                try:
                    full = backend(key, message, algo)
                    actual = full[:16] if vector.id == 5 else full
                    passed = len(full) == TAG_BYTES[algo] and hmac.compare_digest(actual, expected)
                    row = Check(
                        "reference",
                        case,
                        outcome(passed),
                        algo,
                        name,
                        len(message),
                        expected.hex(),
                        actual.hex(),
                        detail=(
                            f"Wrong full tag length ({len(full)} bytes)"
                            if len(full) != TAG_BYTES[algo]
                            else "First 128 bits"
                            if vector.id == 5
                            else "Full tag"
                        ),
                    )
                except Exception as exc:
                    row = Check(
                        "reference",
                        case,
                        "error",
                        algo,
                        name,
                        len(message),
                        expected.hex(),
                        detail=type(exc).__name__,
                    )
                rows.append(row)
    return rows
