"""Python hmac and hashlib adapter."""

import hashlib
import hmac

from hmacverify.implementations import Observer, observed, validate_inputs
from hmacverify.models import Algorithm


def tag(
    key: bytes, message: bytes, algorithm: Algorithm, *, observe: Observer | None = None
) -> bytes:
    """Return the full digest. Optionally record the immutable library input."""
    validate_inputs(key, message, algorithm)
    digest = hashlib.sha256 if algorithm == "sha256" else hashlib.sha512
    return hmac.new(key, observed(message, observe), digest).digest()
