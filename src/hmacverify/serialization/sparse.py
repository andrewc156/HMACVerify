"""Ordered sparse coordinates with no duplicate summation or zero elimination."""

import numpy as np
from scipy import sparse

from hmacverify.serialization.dense import decode_values, encode_values

type Sparse = sparse.coo_matrix | sparse.csr_matrix | sparse.coo_array | sparse.csr_array
# Bound pointer allocation when a compact, transposed CSR payload is decoded.
MAX_SPARSE_AXIS = 2**24


def _check_pointers(pointers: np.ndarray, size: int, count: int) -> None:
    if (
        len(pointers) != size + 1
        or pointers[0] != 0
        or pointers[-1] != count
        or np.any(pointers[1:] < pointers[:-1])
    ):
        raise ValueError("Invalid CSR row pointers")


def _check_coordinates(major: np.ndarray, minor: np.ndarray, shape: tuple[int, int]) -> None:
    if (
        len(major) != len(minor)
        or np.any(major < 0)
        or np.any(minor < 0)
        or np.any(major >= shape[0])
        or np.any(minor >= shape[1])
    ):
        raise ValueError("Sparse coordinate outside matrix bounds")
    if np.any((major[1:] < major[:-1]) | ((major[1:] == major[:-1]) & (minor[1:] <= minor[:-1]))):
        raise ValueError("Sparse coordinates must be sorted and unique")


def _expand(pointers: np.ndarray, size: int, count: int) -> np.ndarray:
    _check_pointers(pointers, size, count)
    return np.repeat(np.arange(size), np.diff(pointers).astype(np.intp))


def encode_sparse(matrix: Sparse, byteorder: str, order: str) -> bytes:
    """Sort stored entries and encode COO coordinates or compressed traversal runs."""
    index_type = np.dtype("<u8" if byteorder == "little" else ">u8")
    count = len(matrix.data)
    if matrix.format == "csr":
        rows = _expand(matrix.indptr, matrix.shape[0], count)
        cols = matrix.indices
    else:
        rows, cols = matrix.row, matrix.col
    if len(rows) != count or len(cols) != count:
        raise ValueError("Mismatched sparse index and data lengths")
    major, minor = (rows, cols) if order == "C" else (cols, rows)
    shape = matrix.shape if order == "C" else matrix.shape[::-1]
    indices = np.lexsort((minor, major))
    major, minor = major[indices], minor[indices]
    _check_coordinates(major, minor, shape)
    if matrix.format == "csr":
        pointers = np.empty(shape[0] + 1, dtype=index_type)
        pointers[0] = 0
        np.cumsum(np.bincount(major, minlength=shape[0]), out=pointers[1:])
        first, second = pointers, minor
    else:
        first, second = rows[indices], cols[indices]
    return b"".join(
        (
            count.to_bytes(8, "big" if byteorder == "big" else "little"),
            first.astype(index_type, copy=False).tobytes(),
            second.astype(index_type, copy=False).tobytes(),
            encode_values(matrix.data[indices], byteorder),
        )
    )


def decode_sparse(
    payload: memoryview,
    shape: tuple[int, int],
    dtype: np.dtype,
    storage: str,
    byteorder: str,
    order: str,
) -> Sparse:
    """Validate all index buffers before constructing any SciPy object."""
    if max(shape) > MAX_SPARSE_AXIS or len(payload) < 8:
        raise ValueError("Invalid sparse shape or payload")
    count = int.from_bytes(payload[:8], "big" if byteorder == "big" else "little")
    major_size, minor_size = shape if order == "C" else shape[::-1]
    first_size = major_size + 1 if storage == "csr" else count
    data_start = 8 * (1 + first_size + count)
    if count > shape[0] * shape[1] or len(payload) != data_start + count * dtype.itemsize:
        raise ValueError("Inconsistent sparse entry count or payload length")
    indices = np.frombuffer(payload[8:data_start], dtype="<u8" if byteorder == "little" else ">u8")
    first, second = indices[:first_size], indices[first_size:]
    values = decode_values(payload[data_start:], dtype)
    if storage == "csr":
        major = _expand(first, major_size, count)
        _check_coordinates(major, second, (major_size, minor_size))
        compressed = sparse.csr_matrix(
            (values, second.astype(np.int64), first.astype(np.int64)),
            shape=(major_size, minor_size),
        )
        return compressed if order == "C" else compressed.T.tocsr()
    if order == "C":
        _check_coordinates(first, second, shape)
    else:
        _check_coordinates(second, first, shape[::-1])
    return sparse.coo_matrix(
        (values, (first.astype(np.int64), second.astype(np.int64))), shape=shape
    )
