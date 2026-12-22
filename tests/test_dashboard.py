"""Exercise the actual Streamlit app without opening a browser or network listener."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest

from hmacverify.benchmarks.runner import load_json, run_experiment
from hmacverify.config import load_profile
from hmacverify.reporting.results import write_csv, write_json
from hmacverify.reporting.statistics import summarize

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from hmacverify.dashboard.explorer import parse_matrix

pytestmark = pytest.mark.dashboard


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("HMACVERIFY_RESULTS", str(tmp_path))
    path = Path(__file__).parents[1] / "dashboard" / "app.py"
    page = AppTest.from_file(str(path), default_timeout=30).run()
    assert not page.exception
    return page


@pytest.mark.parametrize(
    "text", ["[]", "[[1],[2,3]]", "[[false]]", "[[-1]]", "[[256]]", "[[0.5]]", "[[NaN]]"]
)
def test_reject_numeric_loss(text):
    with pytest.raises(ValueError):
        parse_matrix(text, "uint8")


def test_warn_on_floating_point_rounding():
    assert parse_matrix("[[0.1]]", "float32")[1]
    assert not parse_matrix("[[0.125]]", "float64")[1]
    with pytest.raises(ValueError):
        parse_matrix("[[1e400]]", "float32")


def test_live_reference_and_empty_states(app):
    assert app.metric[0].value == "186"
    app.sidebar.radio[0].set_value("Reference vectors").run()
    app.selectbox[0].set_value(5)
    app.selectbox[1].set_value("sha512")
    app.selectbox[2].set_value("pycryptodome").run()
    assert not app.exception
    assert app.code[0].value == app.code[1].value == "415fad6271580a531d4179bc891d87a6"
    for name in ("Benchmarks", "Experiment history"):
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception and "No completed experiments" in app.info[0].value


def test_byte_explorer(app):
    app.sidebar.radio[0].set_value("Matrix explorer").run()
    assert app.code[1].value == app.code[2].value == "00 01 00 02 00 03 00 04"
    app.selectbox[4].set_value("F")
    app.selectbox[5].set_value("little")
    app.selectbox[6].set_value("Sliced").run()
    assert app.code[1].value == app.code[2].value == "01 00 03 00 02 00 04 00"
    app.text_area[0].set_value("[[0.5]]").run()
    assert app.error
    app.selectbox[0].set_value("Seeded integers")
    app.selectbox[2].set_value("csr").run()
    app.selectbox[3].set_value("canonical").run()
    assert not app.exception and app.code[1].value.startswith("48 56 4d 58")
    assert app.code[3].value == app.code[4].value


def test_history_and_chart_controls(app, tmp_path):
    profile = replace(
        load_profile(),
        dimensions=[2, 4],
        repetitions=1,
        warmups=0,
        dtypes=["int8"],
        layouts=["C"],
        orders=["C"],
        storages=["dense"],
    )
    config = tmp_path / "custom.json"
    write_json(config, asdict(profile))
    for _ in range(2):
        folder = run_experiment(tmp_path, config=config)
        write_csv(
            folder / "summary.csv", summarize(load_json(folder / "results.json")["measurements"])
        )
    app.sidebar.radio[0].set_value("Benchmarks").run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    assert app.selectbox[1].value == "hmac_ns"
    app.multiselect[0].set_value([4]).run()
    assert set(app.dataframe[0].value["dimension"]) == {4}
    app.multiselect[2].set_value([]).run()
    assert app.info
    app.sidebar.radio[0].set_value("Experiment history").run()
    assert not app.exception and len(app.get("download_button")) == 1
    assert len(app.dataframe[0].value) == 8


def test_packaged_dashboard_entry_point(tmp_path):
    """Launch the exact target selected by the CLI in Streamlit's in-process runner."""
    import subprocess
    from unittest.mock import patch

    from typer.testing import CliRunner

    from hmacverify.cli import app as cli

    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as server:
        result = CliRunner().invoke(cli, ["dashboard", "--port", "8521", "--output", str(tmp_path)])
    assert result.exit_code == 0
    command = server.call_args.args[0]
    assert "--server.address=127.0.0.1" in command and "--server.port=8521" in command
    assert server.call_args.kwargs["env"]["HMACVERIFY_RESULTS"] == str(tmp_path.resolve())
    page = AppTest.from_file(command[command.index("run") + 1], default_timeout=30).run()
    assert not page.exception
    assert page.metric[1].value == "28 / 28"
