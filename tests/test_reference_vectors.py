import pytest

from hmacverify.models import ALGORITHMS
from hmacverify.verification import BACKENDS
from hmacverify.verification.reference import load_vectors, reference_checks


@pytest.mark.parametrize("vector", load_vectors(), ids=lambda v: f"case-{v.id}")
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", BACKENDS)
def test_published_tag(vector, algorithm, name):
    full = BACKENDS[name](
        bytes.fromhex(vector.key_hex), bytes.fromhex(vector.message_hex), algorithm
    )
    assert len(full) == {"sha256": 32, "sha512": 64}[algorithm]
    assert (full[:16] if vector.id == 5 else full).hex() == vector.expected[algorithm]


def test_record_every_check():
    rows = reference_checks()
    assert len({(r.case, r.algorithm, r.implementation) for r in rows}) == len(rows) == 28
    assert all(r.status == "passed" and r.expected == r.actual for r in rows)
    assert [r.case for r in rows if len(r.actual) == 32] == ["RFC 4231 #5"] * 4


def test_wrong_suffix_matters_only_for_full_answers(monkeypatch):
    original = BACKENDS["stdlib"]

    def altered(*args):
        tag = original(*args)
        return tag[:-1] + bytes([tag[-1] ^ 1])

    monkeypatch.setitem(BACKENDS, "stdlib", altered)
    rows = reference_checks()
    assert sum(r.status == "failed" for r in rows) == 12
    assert all(r.status == "passed" for r in rows if r.case.endswith("#5"))


def test_independent_errors(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("do not export internal exception data")

    monkeypatch.setitem(BACKENDS, "pycryptodome", unavailable)
    rows = reference_checks()
    assert sum(r.status == "passed" for r in rows) == 14
    assert sum(r.detail == "RuntimeError" for r in rows) == 14
