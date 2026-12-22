import json
import platform
import subprocess
import sys

from typer.testing import CliRunner

from hmacverify.cli import app
from hmacverify.reporting.environment import environment


def test_environment() -> None:
    result = CliRunner().invoke(app, ["environment"])
    assert result.exit_code == 0
    info = json.loads(result.stdout)
    assert info["python"] == platform.python_version()
    assert all(info[key] for key in ("numpy", "scipy", "pycryptodome", "openssl"))
    assert "hostname" not in info


def test_module_entry_point() -> None:
    output = subprocess.check_output([sys.executable, "-m", "hmacverify", "environment"])
    assert json.loads(output) == environment()


def test_individual_exports(tmp_path):
    import csv

    runner = CliRunner()
    a, b = tmp_path / "nested/out.json", tmp_path / "out.csv"
    result = runner.invoke(app, ["validate", "--reference", "--json", str(a), "--csv", str(b)])
    assert result.exit_code == 0, result.output
    with b.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = json.loads(a.read_text(encoding="utf-8"))
    assert len(data) == len(rows) == 28
    assert [r["expected"] for r in rows] == [r["actual"] for r in data]
    assert all(r["kind"] == "reference" for r in data)
    assert runner.invoke(app, ["validate", "--csv", str(a), "--json", str(a)]).exit_code == 2


def test_validation_exit_codes(monkeypatch):
    from hmacverify.models import Check

    runner = CliRunner()
    for status, code in (("failed", 1), ("error", 2)):
        monkeypatch.setattr(
            "hmacverify.cli.run_checks",
            lambda status=status, **kw: [Check("matrix", "fixture", status)],
        )
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == code
        assert "fixture" in result.output


def test_validation_export_error(tmp_path):
    result = CliRunner().invoke(app, ["validate", "--reference", "--json", str(tmp_path)])
    assert result.exit_code == 2
    assert "Validation error" in result.output
    assert not list(tmp_path.iterdir())


def test_missing_dashboard_dependency(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    result = CliRunner().invoke(app, ["dashboard"])
    assert result.exit_code == 2
    assert "dashboard extra" in result.output
