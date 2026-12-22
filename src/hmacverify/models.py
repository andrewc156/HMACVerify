"""Small, flat records shared by terminal, dashboard and experiment exports."""

from dataclasses import dataclass
from typing import Literal

type Algorithm = Literal["sha256", "sha512"]
ALGORITHMS: tuple[Algorithm, ...] = ("sha256", "sha512")
TAG_BYTES = {"sha256": 32, "sha512": 64}
type Kind = Literal["reference", "agreement", "matrix", "serialization", "library_input"]
type Status = Literal["passed", "failed", "error", "skipped"]


@dataclass(frozen=True)
class Check:
    """One assertion. In an agreement row, actual and peer_actual are the two full tags."""

    kind: Kind
    case: str
    status: Status
    algorithm: str = ""
    implementation: str = ""
    input_bytes: int | None = None
    expected: str | None = None
    actual: str | None = None
    peer_actual: str | None = None
    detail: str = ""


def outcome(matches: bool) -> Status:
    """Translate an observed comparison into a completed assertion."""
    return "passed" if matches else "failed"
