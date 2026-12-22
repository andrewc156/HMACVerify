"""The installed Streamlit entry point."""

import os
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from hmacverify.dashboard.explorer import explorer
from hmacverify.dashboard.history import benchmarks, history
from hmacverify.models import ALGORITHMS
from hmacverify.reporting.environment import environment
from hmacverify.verification import BACKENDS
from hmacverify.verification.reference import load_vectors, reference_checks
from hmacverify.verification.suite import run_checks


def overview() -> None:
    """Display fresh assertions, with skipped checks excluded from execution counts."""
    st.title("Validation overview")
    st.caption("Live results from this interpreter · public fixtures · SHA-256 and SHA-512")
    rows = run_checks()
    counts: Counter[tuple[str, str]] = Counter((c.kind, c.status) for c in rows)

    def rate(kind: str) -> str:
        total = sum(r.kind == kind and r.status != "skipped" for r in rows)
        return f"{counts[kind, 'passed'] / total:.1%}" if total else "—"

    columns = st.columns(5)
    columns[0].metric("Executed", sum(r.status != "skipped" for r in rows))
    columns[1].metric("RFC passed", f"{counts['reference', 'passed']} / 28")
    columns[2].metric("Tag agreement", rate("agreement"))
    columns[3].metric("Serialization", rate("serialization"))
    columns[4].metric("Errors", sum(r.status == "error" for r in rows))
    st.subheader("What each check establishes")
    labels = {
        "reference": "RFC 4231 expected tag",
        "agreement": "Full tags from both libraries",
        "matrix": "Shape, type, storage and values",
        "serialization": "Independent byte encoding",
        "library_input": "Message at the library boundary",
    }
    table = [
        {
            "Assertion": label,
            **{s.title(): counts[kind, s] for s in ("passed", "failed", "skipped", "error")},
        }
        for kind, label in labels.items()
    ]
    st.dataframe(pd.DataFrame(table), hide_index=True)
    st.caption(
        "An agreement check can pass on incorrectly encoded bytes. Only RFC rows have published tag values."
    )
    with st.expander("Runtime environment"):
        st.json(environment())


def references() -> None:
    """Select a published example and inspect one independent comparison."""
    st.title("Reference vectors")
    vectors = load_vectors()
    case, algo, backend = st.columns(3)
    number = case.selectbox("RFC 4231 case", list(range(1, 8)))
    algorithm = algo.selectbox("Digest", ALGORITHMS)
    name = backend.selectbox("Implementation", list(BACKENDS))
    vector = vectors[number - 1]
    row = next(
        r
        for r in reference_checks()
        if r.case == f"RFC 4231 #{number}" and r.algorithm == algorithm and r.implementation == name
    )
    st.subheader(vector.description)
    st.markdown(
        f"[RFC 4231 §4.{number + 1}]({vector.source}) · {row.input_bytes} message bytes · "
        f"{row.detail} · **{row.status}**"
    )
    if number == 5:
        st.info("Only the leftmost 16 bytes are published. Full tags are compared separately.")
    for label, data in (("Published tag", row.expected), ("Computed comparison value", row.actual)):
        st.caption(label)
        st.code(data or row.detail, language=None, wrap_lines=True)
    with st.expander("Public key and message in hexadecimal"):
        st.caption("Key")
        st.code(vector.key_hex, language=None, wrap_lines=True)
        st.caption("Message")
        st.code(vector.message_hex, language=None, wrap_lines=True)


def main() -> None:
    """Keep live validation independent of the availability of experiment files."""
    st.set_page_config(page_title="HMACVerify", layout="wide")
    root = Path(os.getenv("HMACVERIFY_RESULTS", "results"))
    st.sidebar.title("HMACVerify")
    st.sidebar.caption("Conformance and matrix experiments")
    pages = {
        "Overview": overview,
        "Reference vectors": references,
        "Matrix explorer": explorer,
        "Benchmarks": lambda: benchmarks(root),
        "Experiment history": lambda: history(root),
    }
    page = st.sidebar.radio("Workspace", list(pages))
    st.sidebar.divider()
    st.sidebar.markdown(
        "[RFC 4231](https://www.rfc-editor.org/rfc/rfc4231#section-4) · [RFC 2104](https://www.rfc-editor.org/rfc/rfc2104)"
    )
    pages[page]()


if __name__ == "__main__":
    main()
