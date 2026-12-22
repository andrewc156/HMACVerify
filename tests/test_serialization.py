import numpy as np
import pytest
from scipy import sparse

from hmacverify.serialization import deserialize, serialize
from hmacverify.serialization.validation import reference_bytes


@pytest.mark.parametrize(
    "dtype,order,byteorder,expected",
    [
        ("uint8", "C", "little", "01 02 03 04"),
        ("uint8", "F", "big", "01 03 02 04"),
        ("uint16", "C", "big", "00 01 00 02 00 03 00 04"),
        ("uint16", "C", "little", "01 00 02 00 03 00 04 00"),
    ],
)
def test_manual_bytes(dtype, order, byteorder, expected):
    matrix = np.array([[1, 2], [3, 4]], dtype=dtype)
    for method in (serialize, reference_bytes):
        assert method(matrix, mode="raw", order=order, byteorder=byteorder) == bytes.fromhex(
            expected
        )


def test_header_and_ambiguity():
    flat = np.array([[1, 2, 3, 4]], dtype="uint8")
    square = flat.reshape(2, 2)
    other = flat.view("int8")
    assert len({serialize(x, mode="raw") for x in (flat, square, other)}) == 1
    assert len({serialize(x) for x in (flat, square, other)}) == 3
    assert (
        serialize(square).hex()
        == "48564d5801010100" + "0000000000000002" * 2 + "000000000000000401020304"
    )


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.coo_matrix])
def test_explicit_zero_and_order(constructor):
    data = np.array([1.0, -0.0, -8.0])
    a = constructor((data, ([1, 0, 0], [0, 2, 1])), shape=(2, 3))
    for order in "CF":
        blob = serialize(a, order=order, byteorder="big")
        assert blob == reference_bytes(a, order=order, byteorder="big")
        result = deserialize(blob)
        assert result.format == a.format and result.nnz == 3
        assert np.signbit(result.data[result.data == 0]).all()
        np.testing.assert_array_equal(result.toarray(), a.toarray())
        assert blob == serialize(result, order=order, byteorder="big")
        assert blob != serialize(a.toarray(), order=order, byteorder="big")
