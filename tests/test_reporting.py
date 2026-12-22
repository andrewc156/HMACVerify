import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hmacverify.cli import app
from hmacverify.reporting.report import find_run
from hmacverify.reporting.results import write_csv, write_json
from hmacverify.reporting.statistics import describe, summarize


def test_known_summary():
    stats = describe([1, 2, 3, 4, 5])
    assert stats["mean"] == stats["median"] == 3
    assert stats["std"] == pytest.approx(2.5**0.5)
    assert stats["iqr"] == 2
    assert (stats["min"], stats["max"]) == (1, 5)
    assert stats["ci95_low"] is None
    assert describe([4])["std"] is None
    symmetric = describe(list(range(1, 11)))
    assert symmetric["ci95_low"] == pytest.approx(3.33415, abs=0.0001)
    assert symmetric["ci95_high"] == pytest.approx(7.66585, abs=0.0001)
    with pytest.raises(ValueError):
        describe([])


def test_atomic_exports(tmp_path):
    path = tmp_path / "out.json"
    write_json(path, [1])
    with pytest.raises(ValueError):
        write_json(path, [float("nan")])
    assert json.loads(path.read_text()) == [1]
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError):
        write_csv(tmp_path / "empty.csv", [])


def test_end_to_end_publication(tmp_path: Path):
    cli = CliRunner()
    assert cli.invoke(app, ["report", "--output", str(tmp_path)]).exit_code == 2
    run = cli.invoke(app, ["benchmark", "--profile", "quick", "--output", str(tmp_path)])
    assert run.exit_code == 0, (run.output, run.exception)
    folder = find_run(tmp_path)
    assert folder == find_run(tmp_path, folder.name)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert len(data["measurements"]) == 960
    stats = summarize(data["measurements"])
    assert len([s for s in stats if s["metric"] == "hmac_ns" and s["n"] == 5]) == 192
    assert all(s["ci95_low"] is None for s in stats)
    assert "960 timed observations" in (folder / "report.md").read_text(encoding="utf-8")
    assert "public test key" not in (folder / "results.json").read_text(encoding="utf-8")
    for ext, signature in [("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")]:
        files = list((folder / "figures").glob(f"*.{ext}"))
        assert len(files) == 10 and all(p.read_bytes().startswith(signature) for p in files)
