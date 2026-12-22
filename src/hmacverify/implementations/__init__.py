"""Common contracts for two independent, unmodified HMAC libraries."""

from collections.abc import Callable

from hmacverify.models import TAG_BYTES, Algorithm

type Backend = Callable[[bytes, bytes, Algorithm], bytes]
type Observer = Callable[[bytes], None]


def validate_inputs(key: bytes, message: bytes, algorithm: Algorithm) -> None:
    """Require immutable byte inputs and an explicit supported digest."""
    if not isinstance(key, bytes) or not isinstance(message, bytes):
        raise TypeError("key and message must both be bytes")
    if algorithm not in TAG_BYTES:
        raise ValueError(f"Unsupported algorithm {algorithm!r}. Choose sha256 or sha512.")


def observed(message: bytes, observe: Observer | None) -> bytes:
    """Pass exactly the observed immutable object into a library constructor."""
    if observe is not None:
        observe(message)
    return message
