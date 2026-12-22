"""UTF-8, platform-independent exports with atomic replacement for checkpoints."""

import csv
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO, cast


@contextmanager
def atomic_file(path: Path) -> Iterator[TextIO]:
    """Publish only complete files, even when an experiment is interrupted."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            yield cast(TextIO, f)
            f.close()
            temporary.replace(path)
        finally:
            f.close()
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    """Reject non-portable NaN and Infinity literals."""
    with atomic_file(path) as output:
        json.dump(data, output, indent=2, allow_nan=False, ensure_ascii=False)
        output.write("\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write records using their first row's field order."""
    if not rows:
        raise ValueError("Cannot export an empty table without column names")
    with atomic_file(path) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
