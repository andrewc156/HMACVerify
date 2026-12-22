"""Slow, independent struct oracle for small fixtures, separate from the NumPy encoder."""

import struct
from collections.abc import Iterator

import numpy as np
from scipy import sparse

from hmacverify.serialization import Matrix

# Independent mapping intentionally avoids depending on the production type table.
_FORMATS = {
    "uint8": (1, "B"),
    "uint16": (2, "H"),
    "uint32": (3, "I"),
    "uint64": (4, "Q"),
    "int8": (5, "b"),
    "int16": (6, "h"),
    "int32": (7, "i"),
    "int64": (8, "q"),
    "float32": (9, "f"),
    "float64": (10, "d"),
}


def _indices(rows: int, cols: int, order: str) -> Iterator[tuple[int, int]]:
    if order == "C":
        for i in range(rows):
            for j in range(cols):
                yield i, j
    else:
        for j in range(cols):
            for i in range(rows):
                yield i, j


def reference_bytes(
    matrix: Matrix, *, order: str = "C", byteorder: str = "little", mode: str = "canonical"
) -> bytes:
    """Pack each value and metadata field explicitly, without invoking any production codec."""
    if (
        order not in ("C", "F")
        or byteorder not in ("little", "big")
        or mode not in ("canonical", "raw")
    ):
        raise ValueError("Invalid reference encoding options")
    if matrix.ndim != 2 or matrix.dtype.name not in _FORMATS or np.ma.isMaskedArray(matrix):
        raise TypeError("Expected a supported two-dimensional matrix")
    rows, cols = matrix.shape
    code, fmt = _FORMATS[matrix.dtype.name]
    prefix = "<" if byteorder == "little" else ">"
    body = bytearray()

    def append_value(array: np.ndarray, index: int | tuple[int, int]) -> None:
        scalar = array[index]
        if fmt in ("f", "d") and np.isnan(scalar):
            # A Python float conversion can quiet a signaling NaN or change its payload.
            bits = array.view(np.dtype(f"u{array.itemsize}").newbyteorder(array.dtype.byteorder))
            body.extend(struct.pack(prefix + ("I" if fmt == "f" else "Q"), int(bits[index])))
        else:
            body.extend(struct.pack(prefix + fmt, scalar))

    if isinstance(matrix, np.ndarray):
        store = 1
        for position in _indices(rows, cols, order):
            append_value(matrix, position)
    elif sparse.issparse(matrix) and matrix.format in ("csr", "coo"):
        store = 2 if matrix.format == "csr" else 3
        entries = matrix.tocoo(copy=False)
        points = [
            (int(i), int(j), k)
            for k, (i, j) in enumerate(zip(entries.row, entries.col, strict=True))
        ]
        if len({(i, j) for i, j, _ in points}) != len(points):
            raise ValueError("Duplicate sparse coordinates")
        points.sort(key=lambda p: (p[0], p[1]) if order == "C" else (p[1], p[0]))
        body.extend(struct.pack(prefix + "Q", len(points)))
        if store == 2:
            axis = 0 if order == "C" else 1
            offset = 0
            for line in range(matrix.shape[axis] + 1):
                while offset < len(points) and points[offset][axis] < line:
                    offset += 1
                body.extend(struct.pack(prefix + "Q", offset))
            for point in points:
                body.extend(struct.pack(prefix + "Q", point[1 - axis]))
        else:
            for axis in (0, 1):
                for point in points:
                    body.extend(struct.pack(prefix + "Q", point[axis]))
        for _, _, index in points:
            append_value(entries.data, index)
    else:
        raise TypeError("Unsupported storage")
    if mode == "raw":
        return bytes(body)
    flags = (2 if order == "F" else 0) + (1 if byteorder == "big" else 0)
    return (
        b"HVMX"
        + bytes([1, code, store, flags])
        + struct.pack(">QQQ", rows, cols, len(body))
        + bytes(body)
    )
