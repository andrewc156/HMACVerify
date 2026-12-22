"""Shared validation order for the CLI, dashboard and benchmarks."""

from hmacverify.models import Check
from hmacverify.verification.equivalence import agreement_checks
from hmacverify.verification.matrix import matrix_checks
from hmacverify.verification.reference import reference_checks


def run_checks(
    *, reference: bool = True, agreement: bool = True, matrices: bool = True
) -> list[Check]:
    """Run selected suites, placing known-answer checks before any paired comparisons."""
    rows = reference_checks() if reference else []
    if agreement:
        rows.extend(agreement_checks())
    if matrices:
        rows.extend(matrix_checks())
    return rows
