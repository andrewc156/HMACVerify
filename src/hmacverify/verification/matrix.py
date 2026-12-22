"""Separate numerical specifications, serialized bytes, library inputs and tag equality."""

from collections.abc import Iterator

import numpy as np
from scipy import sparse

from hmacverify.models import ALGORITHMS, Check, outcome
from hmacverify.serialization import Matrix, serialize, storage_of
from hmacverify.serialization.validation import reference_bytes
from hmacverify.verification import BACKENDS
from hmacverify.verification.equivalence import compare_tags


def specification_difference(matrix: Matrix, intended: Matrix) -> str:
    """Describe the first numerical mismatch, separating values from stored coordinates."""
    if storage_of(matrix) != storage_of(intended):
        return "Storage representation differs"
    if matrix.shape != intended.shape:
        return "Matrix dimensions differ"
    if matrix.dtype.name != intended.dtype.name:
        return "Numerical type differs"
    if isinstance(matrix, np.ndarray) or isinstance(intended, np.ndarray):
        return "" if np.array_equal(matrix, intended, equal_nan=True) else "Numerical values differ"
    left, right = matrix.tocoo(), intended.tocoo()
    li = np.lexsort((left.col, left.row))
    ri = np.lexsort((right.col, right.row))
    if not np.array_equal(left.row[li], right.row[ri]) or not np.array_equal(
        left.col[li], right.col[ri]
    ):
        return "Stored sparse coordinates differ"
    return (
        ""
        if np.array_equal(left.data[li], right.data[ri], equal_nan=True)
        else "Numerical values differ"
    )


def validate_matrix(
    case: str,
    matrix: Matrix,
    intended: Matrix,
    *,
    mode: str = "canonical",
    order: str = "C",
    byteorder: str = "little",
    expected_bytes: bytes | None = None,
) -> list[Check]:
    """Check against an independent fixture. A byte mismatch never hides agreement or vice versa."""
    try:
        difference = specification_difference(matrix, intended)
        spec = Check(
            "matrix",
            case,
            outcome(not difference),
            expected=f"{intended.shape} {intended.dtype.name} {storage_of(intended)}",
            actual=f"{matrix.shape} {matrix.dtype.name} {storage_of(matrix)}",
            detail=difference,
        )
    except (TypeError, ValueError) as exc:
        spec = Check("matrix", case, "failed", detail=str(exc))
    checks = [spec]
    try:
        expected = (
            expected_bytes
            if expected_bytes is not None
            else reference_bytes(intended, mode=mode, order=order, byteorder=byteorder)
        )
        message = serialize(matrix, mode=mode, order=order, byteorder=byteorder)
        checks.append(
            Check(
                "serialization",
                case,
                outcome(message == expected),
                input_bytes=len(message),
                expected=expected.hex(),
                actual=message.hex(),
            )
        )
    except (TypeError, ValueError, OverflowError) as exc:
        checks.append(Check("serialization", case, "failed", detail=str(exc)))
        for algo in ALGORITHMS:
            for name in BACKENDS:
                checks.append(
                    Check("library_input", case, "skipped", algo, name, detail="No payload")
                )
            checks.append(Check("agreement", case, "skipped", algo, detail="No payload"))
        return checks
    for algo in ALGORITHMS:
        captured: dict[str, bytes] = {}
        agreement = compare_tags(case, message, algo, captured=captured)
        for name in BACKENDS:
            received = captured.get(name)
            checks.append(
                Check(
                    "library_input",
                    case,
                    outcome(received == expected) if received is not None else "error",
                    algo,
                    name,
                    len(received) if received is not None else None,
                    expected.hex(),
                    received.hex() if received is not None else None,
                )
            )
        checks.append(agreement)
    return checks


def examples() -> Iterator[tuple[str, Matrix, Matrix]]:
    """Pair generated arrays with independently specified numerical examples."""
    yield "Identity", np.eye(2, dtype="uint8"), np.array([[1, 0], [0, 1]], dtype="uint8")
    yield (
        "Diagonal",
        np.diag(np.array([-2, 5], dtype="int16")),
        np.array([[-2, 0], [0, 5]], dtype="int16"),
    )
    a = np.array([[1, 2], [3, 4]], dtype="int32")
    yield "Symmetric", a + a.T, np.array([[2, 5], [5, 8]], dtype="int32")
    yield (
        "Rectangular",
        np.arange(12, dtype="uint16").reshape(2, 6)[:, ::2],
        np.array([[0, 2, 4], [6, 8, 10]], dtype="uint16"),
    )
    yield "Zero", np.zeros((2, 1), dtype="float32"), np.array([[0], [0]], dtype="float32")
    random = np.random.default_rng(4231).integers(0, 10, size=(2, 3), dtype="int64")
    yield "Seeded integers", random, np.array([[9, 9, 7], [3, 2, 7]], dtype="int64")
    values = np.array([[0, 1, 0], [2, 0, -3]], dtype="float64")
    for kind in (sparse.csr_matrix, sparse.coo_matrix):
        yield (
            kind.__name__,
            kind(values),
            kind(([1.0, 2.0, -3.0], ([0, 1, 1], [1, 0, 2])), shape=(2, 3)),
        )


def matrix_checks() -> list[Check]:
    """Exercise raw and canonical encodings across opposite byte and traversal orders."""
    checks = []
    for name, matrix, intended in examples():
        for mode, order, endian in (("raw", "C", "big"), ("canonical", "F", "little")):
            checks.extend(
                validate_matrix(
                    f"{name} · {mode}", matrix, intended, mode=mode, order=order, byteorder=endian
                )
            )
    return checks
