import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import sparse

from hmacverify.models import ALGORITHMS
from hmacverify.serialization import DTYPES, deserialize, serialize
from hmacverify.serialization.validation import reference_bytes
from hmacverify.verification import BACKENDS


@st.composite
def matrices(draw):
    rows, cols = draw(st.integers(0, 7)), draw(st.integers(0, 8))
    dtype = np.dtype(draw(st.sampled_from(DTYPES))).newbyteorder(draw(st.sampled_from(["<", ">"])))
    length = rows * cols * dtype.itemsize
    data = draw(st.binary(min_size=length, max_size=length))
    return np.frombuffer(data, dtype=dtype).reshape((rows, cols))


@given(matrices(), st.sampled_from(["C", "F"]), st.sampled_from(["little", "big"]))
@settings(max_examples=120, deadline=None)
def test_dense_properties(matrix, order, endian):
    options = {"order": order, "byteorder": endian}
    raw = serialize(matrix, mode="raw", **options)
    assert len(raw) == matrix.size * matrix.itemsize
    assert raw == reference_bytes(matrix, mode="raw", **options)
    blob = serialize(matrix, **options)
    assert blob == reference_bytes(matrix, **options) == serialize(matrix, **options)
    assert blob[32:] == raw
    result = deserialize(blob)
    assert result.shape == matrix.shape and result.dtype.name == matrix.dtype.name
    assert serialize(result, **options) == blob
    padded = np.zeros((matrix.shape[0], matrix.shape[1] * 2), dtype=matrix.dtype)
    padded[:, ::2] = matrix
    for layout in (np.asfortranarray(matrix), padded[:, ::2], matrix.T.copy().T):
        assert serialize(layout, **options) == blob
    assert (
        serialize(matrix.T, order="F" if order == "C" else "C", mode="raw", byteorder=endian) == raw
    )


@given(matrices(), st.sampled_from(["C", "F"]), st.sampled_from(["little", "big"]))
@settings(max_examples=60, deadline=None)
def test_sparse_properties(matrix, order, endian):
    # SciPy constructors require native storage. Choose coordinates positionally,
    # so zeros and special float patterns survive.
    values = matrix.astype(matrix.dtype.newbyteorder("="), casting="equiv")
    rows, cols = np.indices(matrix.shape).reshape(2, -1)[:, ::2]
    for constructor in (sparse.coo_matrix, sparse.csr_matrix):
        source = constructor((values[rows, cols], (rows, cols)), shape=matrix.shape)
        blob = serialize(source, order=order, byteorder=endian)
        assert blob == reference_bytes(source, order=order, byteorder=endian)
        restored = deserialize(blob)
        assert restored.shape == source.shape and restored.dtype == source.dtype
        assert restored.nnz == source.nnz
        assert serialize(restored, order=order, byteorder=endian) == blob


@given(st.binary(max_size=256), st.binary(max_size=4096), st.sampled_from(ALGORITHMS))
@settings(deadline=None)
def test_identical_input_agreement(key, message, algorithm):
    assert BACKENDS["stdlib"](key, message, algorithm) == BACKENDS["pycryptodome"](
        key, message, algorithm
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_boundaries_and_repetitions(dtype):
    info = np.finfo(dtype) if dtype.startswith("float") else np.iinfo(dtype)
    matrix = np.array([[info.min, info.max, info.max]], dtype=dtype)
    for endian in ("little", "big"):
        encoded = serialize(matrix, byteorder=endian)
        assert encoded == reference_bytes(matrix, byteorder=endian)
        np.testing.assert_array_equal(deserialize(encoded), matrix)
