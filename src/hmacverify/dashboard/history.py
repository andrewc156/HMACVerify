"""Read completed local experiments and compare only like-for-like measurements."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from hmacverify.reporting.statistics import GROUP

METRICS = {
    "hmac_ns": "HMAC latency (ns)",
    "throughput_mb_s": "Throughput (MB/s)",
    "serialization_ns": "Serialization (ns)",
    "generation_ns": "Generation (ns)",
    "end_to_end_ns": "End-to-end time (ns)",
    "peak_bytes": "Peak traced bytes",
    "message_bytes": "Message bytes",
}


def _available(root: Path) -> list[Path]:
    folders = sorted(
        (
            p.parent
            for p in root.glob("*/summary.csv")
            if not p.parent.is_symlink() and (p.parent / "results.json").is_file()
        ),
        reverse=True,
    )
    if not folders:
        st.info("No completed experiments here yet. Run a quick benchmark and refresh this page.")
        st.code(f'hmacverify benchmark --profile quick --output "{root}"', language="bash")
    return folders


def _summary(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "summary.csv")


def benchmarks(root: Path) -> None:
    """Display controlled slices of precomputed medians and descriptive statistics."""
    st.title("Benchmarks")
    runs = _available(root)
    if not runs:
        return
    left, right = st.columns(2)
    folder = left.selectbox("Run", runs, format_func=lambda p: p.name)
    data = _summary(folder)
    metric = right.selectbox(
        "Metric", [m for m in METRICS if m in data.metric.values], format_func=METRICS.__getitem__
    )
    subset = data[data.metric == metric]
    controls = st.columns(5)
    for column, field, name in zip(
        controls,
        ("dtype", "storage", "layout", "order", "byteorder"),
        ("Type", "Storage", "Source layout", "Traversal", "Byte order"),
        strict=True,
    ):
        options = list(subset[field].unique())
        selected = column.selectbox(
            name, options, index=options.index("dense") if "dense" in options else 0
        )
        subset = subset[subset[field] == selected]
    dims = sorted(subset.dimension.unique().tolist())
    chosen = st.multiselect("Dimensions", dims, default=dims)
    a, b = st.columns(2)
    algos = a.multiselect("Algorithms", ["sha256", "sha512"], default=["sha256", "sha512"])
    libraries = b.multiselect(
        "Libraries", ["stdlib", "pycryptodome"], default=["stdlib", "pycryptodome"]
    )
    view = subset[
        subset.dimension.isin(chosen)
        & subset.algorithm.isin(algos)
        & subset.implementation.isin(libraries)
    ].sort_values("dimension")
    if view.empty:
        st.info("Choose at least one measured dimension, algorithm and library.")
        return
    chart = px.line(
        view,
        x="dimension",
        y="median",
        color="implementation",
        symbol="algorithm",
        markers=True,
        log_x=len(chosen) > 1,
        log_y=view["median"].min() > 0 and view["median"].max() > 30 * view["median"].min(),
        color_discrete_map={"stdlib": "#0072B2", "pycryptodome": "#C45213"},
        labels={
            "dimension": "Matrix dimension n",
            "median": METRICS[metric],
            "implementation": "Library",
            "algorithm": "Digest",
        },
        hover_data=["n", "iqr", "min", "max"],
    )
    chart.update_layout(
        legend={"orientation": "h", "y": 1.14}, margin={"l": 20, "r": 15, "t": 40, "b": 20}
    )
    chart.update_xaxes(tickvals=chosen, ticktext=list(map(str, chosen)))
    st.plotly_chart(chart)
    st.caption(
        "Medians by dimension. Intervals in the table describe means and require at least ten nonconstant observations."
    )
    st.dataframe(
        view[
            [
                "dimension",
                "implementation",
                "algorithm",
                "n",
                "mean",
                "median",
                "std",
                "iqr",
                "min",
                "max",
                "ci95_low",
                "ci95_high",
            ]
        ],
        hide_index=True,
    )


def compare_runs(current: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Join matching matrix, serialization, digest and backend settings."""
    columns = [*GROUP, "median"]
    a = current[current.metric == "hmac_ns"][columns]
    b = other[other.metric == "hmac_ns"][columns]
    paired = a.merge(
        b, on=list(GROUP), suffixes=("_selected_ns", "_baseline_ns"), validate="one_to_one"
    )
    paired["change_pct"] = 100 * (
        paired.median_selected_ns / paired.median_baseline_ns.replace(0, float("nan")) - 1
    )
    return paired


def history(root: Path) -> None:
    """Inspect metadata, download files and compare matching samples across runs."""
    st.title("Experiment history")
    runs = _available(root)
    if not runs:
        return
    folder = st.selectbox("Completed run", runs, format_func=lambda p: p.name)
    meta = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    st.caption(f"{meta['profile']} · {meta['started_utc']}")
    left, right = st.columns(2)
    left.subheader("Configuration")
    left.json(meta["configuration"])
    right.subheader("Environment")
    right.json(meta["environment"])
    st.subheader("Export this run")
    files = [
        "measurements.csv",
        "summary.csv",
        "results.json",
        "report.md",
        "checks.csv",
        "environment.json",
    ]
    artifact = st.selectbox("File", [f for f in files if (folder / f).is_file()])
    st.download_button(
        "Download", (folder / artifact).read_bytes(), file_name=f"{folder.name}-{artifact}"
    )
    st.subheader("Compare median HMAC time")
    if len(runs) < 2:
        st.info("A second completed experiment is needed for a comparison.")
        return
    baseline = st.selectbox(
        "Baseline run", [p for p in runs if p != folder], format_func=lambda p: p.name
    )
    paired = compare_runs(_summary(folder), _summary(baseline))
    if paired.empty:
        st.info("These runs have no matching input and library configurations.")
        return
    other = json.loads((baseline / "environment.json").read_text(encoding="utf-8"))
    if any(meta["configuration"][k] != other["configuration"][k] for k in ("seed", "density")):
        st.warning(
            "The seed or density differs, so the inputs may differ even at the same dimensions."
        )
    if meta["environment"] != other["environment"]:
        st.warning(
            "Runtime environments or revisions differ. Treat this comparison as descriptive."
        )
    st.caption(
        "Positive change means higher median latency in the selected run. Only matching configurations are included."
    )
    st.dataframe(paired, hide_index=True)
