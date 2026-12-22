"""Render a complete experiment without recomputing its measurements."""

from collections import Counter
from pathlib import Path
from typing import Any

from hmacverify.benchmarks.runner import load_json, run_path
from hmacverify.reporting.results import atomic_file, write_csv, write_json
from hmacverify.reporting.statistics import GROUP, summarize
from hmacverify.reporting.visualizations import render_figures


def find_run(root: Path, run_id: str | None = None) -> Path:
    """Select a completed run explicitly or by its start time in the ID."""
    if run_id is not None:
        folder = run_path(root, run_id)
        if (folder / "results.json").is_file():
            return folder
    else:
        complete = sorted(
            p.parent for p in root.glob("*/results.json") if not p.parent.is_symlink()
        )
        if complete:
            return complete[-1]
    raise ValueError("No completed run found. Run hmacverify benchmark --profile quick first.")


def markdown(data: dict[str, Any], summary: list[dict[str, Any]], names: list[str]) -> str:
    """Present one controlled comparison and links to every raw observation."""
    checks = data["checks"]
    plan = data["configuration"]
    lines = [
        f"# HMACVerify · {data['run_id']}",
        "",
        f"Started {data['started_utc']} · {data['profile']} profile · seed {plan['seed']}",
        "",
        f"{len(data['measurements']):,} timed observations with {plan['warmups']} warm-up iteration{'s' if plan['warmups'] != 1 else ''} "
        f"and {plan['repetitions']} repetitions per pairing. "
        f"{len(data['skipped'])} matrix configurations skipped.",
        "",
        "## Validation",
        "",
        "| Check | Passed | Failed | Errors | Skipped |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in dict.fromkeys(c["kind"] for c in checks):
        counts = Counter(c["status"] for c in checks if c["kind"] == kind)
        lines.append(
            f"| {kind} | {counts['passed']} | {counts['failed']} | {counts['error']} | {counts['skipped']} |"
        )
    lines.extend(
        [
            "",
            "Only the reference rows test published RFC 4231 answers. "
            "Agreement rows compare two complete tags, including case 5.",
            "",
        ]
    )
    selected = max(data["measurements"], key=lambda r: r["dimension"])
    n = selected["dimension"]
    lines += [
        f"## Isolated HMAC at {n} × {n}",
        "",
        f"{selected['dtype']} · {selected['storage']} · {selected['mode']} · "
        f"{selected['byteorder']}-endian · {selected['layout']} source layout · "
        f"{selected['order']} traversal · {selected['message_bytes']:,} bytes",
        "",
        "| Library | Digest | Median (µs) | IQR (µs) | Mean 95% interval (µs) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary:
        if row["metric"] == "hmac_ns" and all(row[k] == selected[k] for k in GROUP[:-2]):
            ci = (
                "—"
                if row["ci95_low"] is None
                else f"{row['ci95_low'] / 1000:.2f}–{row['ci95_high'] / 1000:.2f}"
            )
            lines.append(
                f"| {row['implementation']} | {row['algorithm']} | {row['median'] / 1000:.2f} "
                f"| {row['iqr'] / 1000:.2f} | {ci} |"
            )
    lines += [
        "",
        "Intervals use Student’s t for nonconstant samples of at least ten observations. "
        "They assume approximately independent timings. System load and shared caches can violate that assumption.",
        "",
        "Peak allocation is a separate tracemalloc observation. Native allocations may be missing.",
        "",
        "## Figures",
        "",
    ]
    for name in names:
        lines.append(
            f"- [{name.replace('_', ' ').capitalize()}](figures/{name}.png) · "
            f"[SVG](figures/{name}.svg) · [PDF](figures/{name}.pdf)"
        )
    lines += [
        "",
        "## Run files",
        "",
        "[Measurements](measurements.csv) · [Statistics](summary.csv) · "
        "[Individual checks](checks.csv) · [Configuration and environment](environment.json) · "
        "[Structured results](results.json)",
        "",
    ]
    if data["skipped"]:
        lines.append("[Memory skips](skipped.csv)\n")
    return "\n".join(lines)


def build_report(folder: Path) -> None:
    """Regenerate summaries, figures and Markdown in one completed experiment directory."""
    data = load_json(folder / "results.json")
    summary = summarize(data["measurements"])
    write_csv(folder / "summary.csv", summary)
    write_json(folder / "summary.json", summary)
    names = render_figures(data, folder / "figures")
    with atomic_file(folder / "report.md") as output:
        output.write(markdown(data, summary, names))
