"""HVMX v1. See docs/serialization_specification.md for the portable wire format."""

import struct

import numpy as np
from scipy import sparse as sp

from hmacverify.serialization.dense import decode_values, encode_values
from hmacverify.serialization.sparse import MAX_SPARSE_AXIS, Sparse, decode_sparse, encode_sparse

type Matrix = np.ndarray | Sparse
DTYPES = (
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float32",
    "float64",
)
STORAGES = ("dense", "csr", "coo")
HEADER = struct.Struct(">4sBBBBQQQ")
MAGIC = b"HVMX"
VERSION = 1


def storage_of(matrix: Matrix) -> str:
    """Accept 2D arrays and SciPy CSR/COO matrices or arrays only."""
    if isinstance(matrix, np.ma.MaskedArray):
        raise TypeError("Masked values have no HVMX representation")
    if isinstance(matrix, np.ndarray):
        storage = "dense"
    elif sp.issparse(matrix) and matrix.format in ("csr", "coo"):
        storage = matrix.format
        if max(matrix.shape) > MAX_SPARSE_AXIS:
            raise ValueError(f"Sparse dimensions cannot exceed {MAX_SPARSE_AXIS}")
    else:
        raise TypeError("Expected a NumPy array or a SciPy CSR or COO matrix")
    if matrix.ndim != 2:
        raise ValueError("A matrix must have exactly two dimensions")
    if matrix.dtype.name not in DTYPES:
        raise TypeError(f"Unsupported numerical type {matrix.dtype}")
    return storage


def serialize(
    matrix: Matrix,
    *,
    mode: str = "canonical",
    order: str = "C",
    byteorder: str = "little",
    dtype: str | None = None,
) -> bytes:
    """Encode a matrix. An explicit dtype is an assertion, never an implicit cast."""
    storage = storage_of(matrix)
    name = matrix.dtype.name
    if dtype is not None and dtype != name:
        raise TypeError(f"Expected {dtype}, received {name}. Convert explicitly before encoding.")
    if (
        mode not in ("raw", "canonical")
        or order not in ("C", "F")
        or byteorder not in ("little", "big")
    ):
        raise ValueError("Expected raw/canonical, C/F and little/big")
    payload = (
        encode_values(matrix, byteorder, order)
        if storage == "dense"
        else encode_sparse(matrix, byteorder, order)
    )
    if mode == "raw":
        return payload
    flags = int(byteorder == "big") | (int(order == "F") << 1)
    return (
        HEADER.pack(
            MAGIC,
            VERSION,
            DTYPES.index(name) + 1,
            STORAGES.index(storage) + 1,
            flags,
            *matrix.shape,
            len(payload),
        )
        + payload
    )


def deserialize(blob: bytes) -> Matrix:
    """Decode one complete canonical message. Raw input has no self-describing shape."""
    if len(blob) < HEADER.size:
        raise ValueError("Incomplete HVMX header")
    magic, version, code, store, flags, rows, cols, length = HEADER.unpack_from(blob)
    if magic != MAGIC or version != VERSION:
        raise ValueError("Unknown matrix format or version")
    if not 1 <= code <= len(DTYPES) or not 1 <= store <= len(STORAGES) or flags & ~3:
        raise ValueError("Invalid HVMX type, storage or flags")
    payload = memoryview(blob)[HEADER.size :]
    if length != len(payload):
        raise ValueError("Payload length does not match header")
    order = "F" if flags & 2 else "C"
    byteorder = "big" if flags & 1 else "little"
    dtype = np.dtype(DTYPES[code - 1]).newbyteorder(">" if flags & 1 else "<")
    storage = STORAGES[store - 1]
    if storage == "dense":
        if (
            rows * cols * dtype.itemsize != length
            or max(rows, cols) > np.iinfo(np.intp).max // dtype.itemsize
        ):
            raise ValueError("Inconsistent dense dimensions")
        return decode_values(payload, dtype).reshape(
            (rows, cols), order="C" if order == "C" else "F"
        )
    return decode_sparse(payload, (rows, cols), dtype, storage, byteorder, order)
