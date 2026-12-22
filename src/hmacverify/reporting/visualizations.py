"""Publication figures with controlled slices and redundant marker/color encodings."""

from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

INK = "#172E44"
MUTED = "#465F70"
PALETTE = ("#0067A0", "#BA4D08", "#008465", "#88518B", "#65579E", "#A76A00")
MARKERS = ("o", "s", "D", "^", "v", "P", "X", "h", ">", "<")
PAIR_LABELS = {
    ("stdlib", "sha256"): "Python · SHA-256",
    ("stdlib", "sha512"): "Python · SHA-512",
    ("pycryptodome", "sha256"): "PyCryptodome · SHA-256",
    ("pycryptodome", "sha512"): "PyCryptodome · SHA-512",
}


def _figure(title: str, subtitle: str, height: float = 5.0) -> Figure:
    fig = Figure(figsize=(9, height), facecolor="white")
    fig.text(0.04, 1 - 0.36 / height, title, fontsize=16, color=INK, weight="bold")
    fig.text(0.04, 1 - 0.66 / height, subtitle, color=MUTED, fontsize=10)
    return fig


def _heatmap(checks: list[dict[str, Any]], reference: bool) -> Figure:
    kind = "reference" if reference else "agreement"
    data = [r for r in checks if r["kind"] == kind]
    cases = list(dict.fromkeys(r["case"] for r in data))
    labels = (
        [v.replace(" · ", "\n") for v in PAIR_LABELS.values()]
        if reference
        else ["SHA-256", "SHA-512"]
    )
    codes = ["passed", "failed", "error", "skipped"]
    cells = np.full((len(cases), len(labels)), 3)
    for row in data:
        col = (
            list(PAIR_LABELS).index((row["implementation"], row["algorithm"]))
            if reference
            else ["sha256", "sha512"].index(row["algorithm"])
        )
        cells[cases.index(row["case"]), col] = codes.index(row["status"])
    title = "RFC 4231 conformance" if reference else "Full-tag agreement"
    note = (
        "Case 5 uses the first 128 bits. All other comparisons use the full tag."
        if reference
        else "Python and PyCryptodome on identical inputs, including the full case 5 tags."
    )
    height = max(4.6, len(cases) * 0.3 + 1.65)
    fig = _figure(title, note, height)
    ax = fig.add_axes(
        (0.21 if reference else 0.33, 0.25 / height, 0.75 if reference else 0.63, 1 - 1.7 / height)
    )
    ax.imshow(
        cells,
        cmap=ListedColormap(["#D1EEE6", "#F9D7C2", "#F4C8DC", "#E2E7ED"]),
        vmin=0,
        vmax=3,
        aspect="auto",
    )
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(cases)), labels=cases)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors=INK)
    for i, j in np.ndindex(cells.shape):
        ax.text(
            j, i, codes[cells[i, j]].capitalize(), ha="center", va="center", color=INK, fontsize=9
        )
    for i in range(1, len(cases)):
        ax.axhline(i - 0.5, color="white", lw=2)
    for j in range(1, len(labels)):
        ax.axvline(j - 0.5, color="white", lw=2)
    ax.spines[:].set_visible(False)
    return fig


def _slice(frame: pd.DataFrame, vary: str) -> tuple[pd.DataFrame, str]:
    """Fix nuisance variables to the first available settings, never average across them."""
    fixed = []
    for field in ("storage", "dtype", "layout", "order", "byteorder", "mode", "pair"):
        if field == vary:
            continue
        value = frame[field].iloc[0]
        if vary == "storage" and field == "layout":
            frame = frame[(frame.storage != "dense") | (frame.layout == value)]
        else:
            frame = frame[frame[field] == value]
        fixed.append(
            {
                "order": f"{value} traversal",
                "layout": f"{value} layout",
                "byteorder": f"{value}-endian",
            }.get(field, value)
        )
    return frame, "  /  ".join(fixed)


def _line(
    frame: pd.DataFrame, title: str, metric: str, scale: float, unit: str, vary: str
) -> Figure:
    subset, note = _slice(frame, vary)
    x = "message_bytes" if metric == "throughput_mb_s" else "dimension"
    group = (
        subset.dropna(subset=[metric]).groupby([vary, x], sort=False)[metric].median().reset_index()
    )
    fig = _figure(title, note)
    ax = fig.add_axes((0.13, 0.29, 0.83, 0.49))
    if group.empty:
        ax.text(
            0.5, 0.5, "No allocation trace was available for this run.", ha="center", color=MUTED
        )
        ax.set_axis_off()
        return fig
    for i, (label, series) in enumerate(group.groupby(vary, sort=False)):
        series = series.sort_values(x)
        ax.plot(
            series[x],
            series[metric] / scale,
            label=str(label),
            marker=MARKERS[i % len(MARKERS)],
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.9,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.65,
        )
    if group[x].nunique() > 1 and group[x].min() > 0:
        ax.set_xscale("log", base=2)
    if x == "dimension" and group[x].nunique() <= 12:
        ax.set_xticks(sorted(group[x].unique()))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if group[metric].min() > 0 and group[metric].max() / group[metric].min() > 30:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.set_ylabel(unit)
    ax.set_xlabel(
        "Serialized message (bytes)" if x == "message_bytes" else "Matrix dimension n  (n × n)",
        labelpad=8,
    )
    ax.grid(axis="y", color="#DCE4EA", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=min(4, group[vary].nunique()),
        frameon=False,
        fontsize=9,
        columnspacing=1.2,
    )
    return fig


def _boxes(frame: pd.DataFrame) -> Figure:
    subset, note = _slice(frame, "pair")
    size = subset.dimension.max()
    subset = subset[subset.dimension == size]
    fig = _figure(f"Isolated HMAC latency at {size} × {size}", note)
    ax = fig.add_axes((0.13, 0.16, 0.83, 0.61))
    groups = [subset[subset.pair == label].hmac_ns / 1000 for label in PAIR_LABELS.values()]
    boxes = ax.boxplot(
        groups, patch_artist=True, widths=0.52, medianprops={"color": INK, "linewidth": 1.8}
    )
    for color, box in zip(PALETTE, boxes["boxes"], strict=False):
        box.set_facecolor(color)
        box.set_alpha(0.45)
    ax.set_xticks(range(1, 5), labels=[s.replace(" · ", "\n") for s in PAIR_LABELS.values()])
    ax.set_ylabel("HMAC latency (µs)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#DCE4EA")
    ax.set_axisbelow(True)
    return fig


def render_figures(data: dict[str, Any], folder: Path) -> list[str]:
    """Export ten views to vector formats and 300 dpi PNG without a GUI backend."""
    folder.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(data["measurements"])
    frame["pair"] = [
        PAIR_LABELS[k] for k in zip(frame.implementation, frame.algorithm, strict=True)
    ]
    # Keep colors and slices independent of the randomized execution order.
    frame = frame.sort_values(
        "pair",
        key=lambda series: series.map({label: i for i, label in enumerate(PAIR_LABELS.values())}),
        kind="stable",
    )
    names = []

    def save(name: str, figure: Figure) -> None:
        for ext in ("png", "svg", "pdf"):
            figure.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.2)
        names.append(name)
        figure.clear()

    with mpl.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B9CAD4",
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        save("reference", _heatmap(data["checks"], True))
        save("agreement", _heatmap(data["checks"], False))
        save(
            "execution_time",
            _line(frame, "Isolated HMAC latency", "hmac_ns", 1e3, "Median time (µs)", "pair"),
        )
        save(
            "throughput",
            _line(
                frame,
                "Authentication throughput",
                "throughput_mb_s",
                1,
                "Median throughput (MB/s)",
                "pair",
            ),
        )
        save(
            "peak_memory",
            _line(
                frame, "Peak traced allocations", "peak_bytes", 1024, "Pipeline peak (KiB)", "pair"
            ),
        )
        save("runtime_distribution", _boxes(frame))
        for field, name, title in (
            ("order", "serialization_time", "Serialization by traversal order"),
            ("dtype", "numerical_type", "Serialization by numerical type"),
            ("layout", "memory_layout", "Serialization by source layout"),
            ("storage", "dense_sparse", "Serialization by storage representation"),
        ):
            save(name, _line(frame, title, "serialization_ns", 1e3, "Median time (µs)", field))
    return names
