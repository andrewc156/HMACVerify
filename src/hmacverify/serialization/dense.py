"""Dense payloads in logical traversal order, independent of memory strides."""

import numpy as np


def encode_values(values: np.ndarray, byteorder: str, order: str = "C") -> bytes:
    """Swap whole element bit patterns when required, including floating-point NaNs."""
    target = values.dtype.newbyteorder("<" if byteorder == "little" else ">")
    if values.dtype != target:
        values = values.byteswap()
    return values.tobytes(order="C" if order == "C" else "F")


def decode_values(payload: memoryview, dtype: np.dtype) -> np.ndarray:
    """Own the decoded bytes and restore native storage without numeric conversion."""
    values = np.frombuffer(payload, dtype=dtype)
    if dtype.isnative:
        return values.copy()
    return values.byteswap().view(dtype.newbyteorder("="))
