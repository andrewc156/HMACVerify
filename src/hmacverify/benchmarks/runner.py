"""Create isolated runs and resume only matching, complete checkpoints."""

import json
import re
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from hmacverify.benchmarks.performance import measure
from hmacverify.config import Profile, load_profile
from hmacverify.reporting.environment import environment
from hmacverify.reporting.results import write_csv, write_json
from hmacverify.verification.suite import run_checks


def run_path(root: Path, run_id: str) -> Path:
    """Restrict IDs to a single experiment directory under the results root."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id) or (root / run_id).is_symlink():
        raise ValueError("Expected a run ID, not a path")
    return root / run_id


def load_json(path: Path) -> Any:
    """Read a UTF-8 run artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def _start(root: Path, profile: Profile, label: str) -> Path:
    checks = run_checks()
    if any(c.status != "passed" for c in checks):
        raise RuntimeError("Validation did not pass. Run hmacverify validate for diagnostics.")
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = run_path(root, run_id)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "checkpoints").mkdir()
    metadata = {
        "run_id": run_id,
        "started_utc": now.isoformat(),
        "profile": label,
        "configuration": asdict(profile),
        "environment": environment(),
    }
    write_json(folder / "environment.json", metadata)
    rows = [asdict(c) for c in checks]
    write_json(folder / "checks.json", rows)
    write_csv(folder / "checks.csv", rows)
    return folder


def run_experiment(
    root: Path,
    *,
    profile_name: str = "quick",
    config: Path | None = None,
    resume: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Run or continue the saved plan and consolidate individual checkpoints on completion."""
    if resume is None:
        profile = load_profile(profile_name, config)
        folder = _start(root, profile, "custom" if config else profile_name)
    else:
        if config or profile_name != "quick":
            raise ValueError("Resume uses the saved configuration")
        folder = run_path(root, resume)

    metadata = load_json(folder / "environment.json")
    checks = load_json(folder / "checks.json")
    if metadata["run_id"] != folder.name:
        raise ValueError("Directory and saved run ID differ")
    profile = Profile(**metadata["configuration"])
    if resume and (folder / "results.json").exists():
        return folder
    if resume and metadata["environment"] != environment():
        raise ValueError(
            "Environment changed. Restore the original environment or start a new run."
        )
    cases = list(profile.conditions())
    rows: list[dict[str, Any]] = []
    skipped = []
    if progress:
        progress(folder.name, 0, len(cases))
    for index, case in enumerate(cases):
        file = folder / "checkpoints" / f"{index:06}.json"
        if file.exists():
            result = load_json(file)
            if result["condition"] != asdict(case) or (
                not result["skipped"] and len(result["rows"]) != 4 * profile.repetitions
            ):
                raise ValueError(f"Inconsistent checkpoint {file.name}")
        else:
            result = measure(case, profile, index)
            write_json(file, result)
        if result["skipped"]:
            skipped.append({**asdict(case), "reason": result["skipped"]})
        rows.extend(result["rows"])
        if progress:
            progress(folder.name, index + 1, len(cases))
    if skipped:
        write_csv(folder / "skipped.csv", skipped)
    if not rows:
        raise RuntimeError(f"No condition fit the memory budget. See {folder / 'skipped.csv'}")
    write_csv(folder / "measurements.csv", rows)
    write_json(
        folder / "results.json",
        {
            **metadata,
            "finished_utc": datetime.now(UTC).isoformat(),
            "checks": checks,
            "skipped": skipped,
            "measurements": rows,
        },
    )
    return folder
