"""PyCryptodome HMAC adapter."""

from Crypto.Hash import HMAC, SHA256, SHA512

from hmacverify.implementations import Observer, observed, validate_inputs
from hmacverify.models import Algorithm


def tag(
    key: bytes, message: bytes, algorithm: Algorithm, *, observe: Observer | None = None
) -> bytes:
    """Return the full digest. Optionally record the immutable library input."""
    validate_inputs(key, message, algorithm)
    digest = SHA256 if algorithm == "sha256" else SHA512
    return HMAC.new(key, observed(message, observe), digestmod=digest).digest()
