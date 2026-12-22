"""Bounded interactive matrix entry, independent bytes and per-library inputs."""

import json
from decimal import Decimal
from itertools import zip_longest

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

from hmacverify.models import ALGORITHMS
from hmacverify.serialization import DTYPES, STORAGES, Matrix
from hmacverify.verification.matrix import validate_matrix


def parse_matrix(text: str, dtype: str) -> tuple[np.ndarray, bool]:
    """Parse a small JSON rectangle. Flag rounding and reject integer overflow or truncation."""
    values = json.loads(text, parse_float=Decimal)
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= 16
        or any(
            not isinstance(r, list) or not 1 <= len(r) <= 16 or len(r) != len(values[0])
            for r in values
        )
    ):
        raise ValueError("Enter 1 to 16 rows of equal length with 1 to 16 entries each.")
    target = np.dtype(dtype)
    array = np.empty((len(values), len(values[0])), dtype=target)
    rounded = False
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if type(value) not in (int, Decimal):
                raise ValueError("Use finite JSON numbers only.")
            if target.kind in "ui":
                limits = np.iinfo(target)
                if not limits.min <= value <= limits.max or int(value) != value:
                    raise ValueError(f"Entry ({i}, {j}) is not an exact {dtype} integer.")
                array[i, j] = int(value)
            else:
                with np.errstate(over="ignore"):
                    array[i, j] = float(value)
                if not np.isfinite(array[i, j]):
                    raise ValueError(f"Entry ({i}, {j}) is outside the finite {dtype} range.")
                rounded |= Decimal.from_float(float(array[i, j])) != value
    return array, rounded


def _storage(a: np.ndarray, kind: str) -> Matrix:
    if kind == "csr":
        return sparse.csr_matrix(a)
    if kind == "coo":
        return sparse.coo_matrix(a)
    return a


def explorer() -> None:
    """Edit a numerical example without writing user-entered values to experiment files."""
    st.title("Matrix explorer")
    st.caption("Inspect a public example or enter a small matrix. Use only nonsensitive values.")
    source, dtype_col, storage_col = st.columns(3)
    origin = source.selectbox("Input", ["Enter JSON", "Seeded integers", "Identity", "Zeros"])
    dtype = dtype_col.selectbox("Numerical type", DTYPES, index=1)
    storage = storage_col.selectbox("Storage", STORAGES)
    if origin == "Enter JSON":
        text = st.text_area("Rows in JSON", "[[1, 2], [3, 4]]", max_chars=8192)
        try:
            source_array, rounded = parse_matrix(text, dtype)
        except (ValueError, OverflowError, RecursionError) as exc:
            st.error(str(exc))
            return
        if rounded:
            st.warning(
                f"Some decimals round to the nearest representable {dtype} value. Inspect the array below."
            )
    else:
        r, c, seed_col = st.columns(3)
        rows = int(r.number_input("Rows", 1, 16, 3))
        cols = int(c.number_input("Columns", 1, 16, 4))
        if origin == "Seeded integers":
            seed = int(seed_col.number_input("Seed", 0, 2**31 - 1, 4231))
            source_array = np.random.default_rng(seed).integers(0, 10, (rows, cols)).astype(dtype)
        elif origin == "Identity":
            source_array = np.eye(rows, cols, dtype=dtype)
        else:
            source_array = np.zeros((rows, cols), dtype=dtype)
    a, b, c, d = st.columns(4)
    mode = a.selectbox("Format", ["raw", "canonical"])
    order = b.selectbox(
        "Traversal", ["C", "F"], format_func=lambda v: "Row-major" if v == "C" else "Column-major"
    )
    endian = c.selectbox("Byte order", ["big", "little"])
    layout = d.selectbox("Source layout", ["C", "F", "Sliced"])
    array = source_array
    if layout == "F":
        array = np.asfortranarray(array)
    elif layout == "Sliced":
        array = np.repeat(array, 2, axis=1)[:, ::2]
    st.subheader("Numerical input")
    st.caption(
        f"{array.shape[0]} × {array.shape[1]} · {dtype} · {storage} · strides {array.strides} bytes · "
        f"C contiguous {array.flags.c_contiguous} · F contiguous {array.flags.f_contiguous}"
    )
    st.code(np.array2string(array, floatmode="unique"), language=None)
    if storage != "dense":
        st.caption(
            "Converting dense input to sparse storage omits all zeros, including negative zero."
        )
    checks = validate_matrix(
        "Interactive",
        _storage(array, storage),
        _storage(source_array.copy(), storage),
        mode=mode,
        order=order,
        byteorder=endian,
    )
    encoding = checks[1]
    if encoding.actual is None or encoding.expected is None:
        st.error(encoding.detail)
        return
    actual, expected = bytes.fromhex(encoding.actual), bytes.fromhex(encoding.expected)
    st.subheader("Byte comparison")
    left, right = st.columns(2)
    for column, label, blob in (
        (left, "NumPy", actual),
        (right, "Independent struct encoding", expected),
    ):
        column.caption(f"{label} · {len(blob)} bytes")
        column.code(blob.hex(" ") or "(empty)", language=None, wrap_lines=True)
    differences = [
        {
            "Offset": i,
            "Actual": f"{x:02x}" if x is not None else "—",
            "Expected": f"{y:02x}" if y is not None else "—",
            "Match": x == y,
        }
        for i, (x, y) in enumerate(zip_longest(actual, expected))
    ]
    with st.expander(
        f"{sum(not row['Match'] for row in differences)} differences · inspect each byte"
    ):
        st.dataframe(pd.DataFrame(differences), hide_index=True)
    st.subheader("Authentication tags")
    algo = st.radio("Digest", ALGORITHMS, horizontal=True)
    result = next(r for r in checks if r.kind == "agreement" and r.algorithm == algo)
    for name, tag in (("stdlib", result.actual), ("pycryptodome", result.peer_actual)):
        checked = next(
            r
            for r in checks
            if r.kind == "library_input" and r.implementation == name and r.algorithm == algo
        )
        st.caption(f"{name} · input check {checked.status}")
        st.code(tag or result.detail, language=None, wrap_lines=True)
    st.write(
        f"Full-tag agreement **{result.status}** · public test key · no RFC reference for custom matrices"
    )
