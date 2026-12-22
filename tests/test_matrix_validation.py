import hmac
from unittest.mock import patch

import numpy as np
import pytest
from Crypto.Hash import HMAC
from scipy import sparse

from hmacverify.serialization import serialize
from hmacverify.verification.matrix import matrix_checks, validate_matrix

A = np.array([[1, 2], [3, 4]], dtype="uint16")


def test_constructor_arguments():
    expected = bytes.fromhex("0001000200030004")
    with (
        patch.object(hmac, "new", wraps=hmac.new) as std,
        patch.object(HMAC, "new", wraps=HMAC.new) as crypto,
    ):
        checks = validate_matrix(
            "manual", A, A.copy(), mode="raw", byteorder="big", expected_bytes=expected
        )
    for spy in (std, crypto):
        assert spy.call_count == 2
        assert [call.args[1] for call in spy.call_args_list] == [expected, expected]
    assert all(c.status == "passed" for c in checks)
    assert len(checks) == 8


def test_unexpected_byte_order_can_still_produce_matching_tags():
    rows = validate_matrix(
        "wrong order",
        A,
        A,
        mode="raw",
        byteorder="little",
        expected_bytes=bytes.fromhex("0001000200030004"),
    )
    assert [(c.kind, c.status) for c in rows[:2]] == [
        ("matrix", "passed"),
        ("serialization", "failed"),
    ]
    assert sum(c.kind == "library_input" and c.status == "failed" for c in rows) == 4
    assert sum(c.kind == "agreement" and c.status == "passed" for c in rows) == 2


@pytest.mark.parametrize("bad", [A.reshape(1, 4), A.astype("int16"), A + 1, sparse.coo_matrix(A)])
def test_wrong_spec(bad):
    rows = validate_matrix("bad", bad, A)
    assert rows[0].status == rows[1].status == "failed"
    assert rows[-1].status == "passed"


def test_raw_shape_is_invisible_to_both_libraries():
    rows = validate_matrix("shape", A.reshape(1, 4), A, mode="raw")
    assert rows[0].status == "failed"
    assert all(row.status == "passed" for row in rows[1:])


def test_skipped_on_serialization_failure():
    rows = validate_matrix("no bytes", A.astype("complex128"), A)
    assert [row.status for row in rows] == ["failed", "failed"] + ["skipped"] * 6


def test_all_fixtures():
    rows = matrix_checks()
    assert sum(r.kind == "matrix" for r in rows) == 16
    assert all(r.status == "passed" for r in rows)


def test_empty_matrix_is_still_a_message():
    empty = np.zeros((2, 0))
    assert serialize(empty, mode="raw") == b""
    assert all(c.status == "passed" for c in validate_matrix("empty", empty, empty, mode="raw"))
