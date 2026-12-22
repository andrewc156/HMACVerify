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


@pytest.mark.parametrize(
    "fmt,bits",
    [
        ("f4", [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800023]),
        (
            "f8",
            [
                0,
                1 << 63,
                0x7FF0000000000000,
                0xFFF0000000000000,
                0x7FF8000000000001,
                0x7FF0000000000023,
            ],
        ),
    ],
)
def test_ieee_bits(fmt, bits):
    for prefix in "<>":
        array = np.array(bits, dtype=prefix + "u" + fmt[-1]).reshape(2, 3).view(prefix + fmt)
        for endian in ("little", "big"):
            expected = b"".join(value.to_bytes(array.itemsize, endian) for value in bits)
            encoded = serialize(array, byteorder=endian)
            assert encoded[32:] == expected
            assert reference_bytes(array, byteorder=endian) == encoded
            assert deserialize(encoded).view("u" + fmt[-1]).ravel().tolist() == bits


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros(2),
        np.zeros((2, 2, 2)),
        np.array([[True]]),
        np.zeros((1, 1), dtype="float16"),
        np.zeros((2, 2), dtype=object),
        np.ma.array([[1]], mask=True),
        sparse.csc_matrix((2, 2)),
    ],
)
def test_reject_unsupported(matrix):
    with pytest.raises((TypeError, ValueError)):
        serialize(matrix)


@pytest.mark.parametrize(
    "kwargs", [{"dtype": "uint8"}, {"order": "A"}, {"byteorder": "native"}, {"mode": "csv"}]
)
def test_no_implicit_cast_or_default_fallback(kwargs):
    with pytest.raises((TypeError, ValueError)):
        serialize(np.array([[65535]], dtype="uint16"), **kwargs)


@pytest.mark.parametrize(
    "offset,value", [(0, 0), (4, 2), (5, 0), (5, 11), (6, 0), (6, 4), (7, 4), (15, 9), (31, 5)]
)
def test_malformed_header(offset, value):
    blob = bytearray(serialize(np.ones((2, 2), dtype="uint8")))
    blob[offset] = value
    with pytest.raises(ValueError):
        deserialize(bytes(blob))


def test_truncated_and_trailing_payloads():
    blob = serialize(np.ones((1, 1)))
    for invalid in (b"", blob[:31], blob[:-1], blob + b"\0"):
        with pytest.raises(ValueError):
            deserialize(invalid)


def test_sparse_normalization():
    left = sparse.coo_array(([0, 3, 2], ([0, 1, 0], [0, 2, 1])), shape=(2, 3))
    right = sparse.coo_matrix(([2, 0, 3], ([0, 0, 1], [1, 0, 2])), shape=(2, 3))
    assert serialize(left) == serialize(right)
    right.eliminate_zeros()
    assert serialize(left) != serialize(right)
    for duplicate in [
        sparse.coo_matrix(([1, 2], ([0, 0], [0, 0]))),
        sparse.csr_matrix(([1, 2], [0, 0], [0, 2]), shape=(1, 1)),
    ]:
        for method in (serialize, reference_bytes):
            with pytest.raises(ValueError):
                method(duplicate)


@pytest.mark.parametrize(
    "kind,offset,value",
    [
        ("coo", 32, 3),
        ("coo", 40, 9),
        ("coo", 48, 0),
        ("csr", 40, 1),
        ("csr", 48, 3),
        ("csr", 64, 9),
    ],
)
def test_invalid_sparse_encoding(kind, offset, value):
    matrix = sparse.eye(2, format=kind)
    blob = bytearray(serialize(matrix))
    blob[offset] = value
    if kind == "coo" and offset == 48:
        blob[64] = 0
    with pytest.raises(ValueError):
        deserialize(bytes(blob))


@pytest.mark.parametrize(
    "storage,order,index_words,values",
    [
        ("csr", "C", [2, 0, 1, 2, 2, 0], [5, 7]),
        ("csr", "F", [2, 0, 1, 1, 2, 1, 0], [7, 5]),
        ("coo", "C", [2, 0, 1, 2, 0], [5, 7]),
        ("coo", "F", [2, 1, 0, 0, 2], [7, 5]),
    ],
)
def test_sparse_manual_payloads(storage, order, index_words, values):
    source = sparse.coo_matrix(np.array([[0, 0, 5], [7, 0, 0]], dtype="uint8")).asformat(storage)
    for byteorder in ("little", "big"):
        expected = b"".join(i.to_bytes(8, byteorder) for i in index_words) + bytes(values)
        for codec in (serialize, reference_bytes):
            assert codec(source, mode="raw", order=order, byteorder=byteorder) == expected


def test_reversed_and_broadcast_views():
    a = np.arange(20, dtype=">u4").reshape((4, 5))
    for view in (a[::-1, ::-2], np.broadcast_to(a[1:2], (5, 5))):
        for order in "CF":
            blob = serialize(view, order=order)
            assert blob == reference_bytes(view, order=order)
            np.testing.assert_array_equal(deserialize(blob), view)
