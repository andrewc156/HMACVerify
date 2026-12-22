import pytest

from hmacverify.verification import BACKENDS
from hmacverify.verification.equivalence import agreement_checks, compare_tags


@pytest.mark.parametrize("backend", BACKENDS.values())
def test_explicit_inputs(backend):
    with pytest.raises(ValueError):
        backend(b"key", b"msg", "sha1")
    with pytest.raises(TypeError):
        backend("key", b"msg", "sha256")
    with pytest.raises(TypeError):
        backend(b"key", "msg", "sha256")


def test_pairs():
    rows = agreement_checks()
    assert len(rows) == 30
    assert all(r.kind == "agreement" and r.expected is None for r in rows)
    assert all(r.status == "passed" and r.actual == r.peer_actual for r in rows)
    assert {0, 1, 257, 1048576} <= {r.input_bytes for r in rows}


def test_mismatch_and_error(monkeypatch):
    monkeypatch.setitem(BACKENDS, "stdlib", lambda *a, **kw: bytes(32))
    assert compare_tags("one", b"a", "sha256").status == "failed"
    monkeypatch.setitem(BACKENDS, "stdlib", lambda *a, **kw: bytes(31))
    error = compare_tags("two", b"b", "sha256")
    assert error.status == "error"
    assert error.actual is None and error.peer_actual
