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
