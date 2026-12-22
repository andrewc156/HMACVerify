"""Collect reproducibility metadata without host names, user names or paths."""

import os
import platform
import ssl
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def git_revision() -> str | None:
    """Return the revision only when this module lives in the project checkout."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "src/hmacverify/reporting/environment.py").is_file():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict[str, str | int | None]:
    """Describe the interpreter, machine and installed scientific stack."""
    system = platform.system()
    release = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    info: dict[str, str | int | None] = {
        "python": platform.python_version(),
        "os": f"{'macOS' if system == 'Darwin' else system} {release}",
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "openssl": ssl.OPENSSL_VERSION,
        "git_commit": git_revision(),
    }
    for package in (
        "hmacverify",
        "numpy",
        "scipy",
        "pycryptodome",
        "pandas",
        "matplotlib",
        "seaborn",
        "psutil",
        "streamlit",
        "plotly",
    ):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    return info
