import csv
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from typer.testing import CliRunner

from hmacverify.benchmarks import memory, performance, runner
from hmacverify.cli import app
from hmacverify.config import load_profile
from hmacverify.reporting.results import write_json


@pytest.fixture
def config(tmp_path):
    profile = replace(
        load_profile(),
        dimensions=[2, 4],
        dtypes=["float32"],
        storages=["dense"],
        layouts=["C"],
        orders=["F"],
        repetitions=2,
    )
    path = tmp_path / "profile.json"
    write_json(path, asdict(profile))
    return path


def test_profiles_and_generation():
    assert load_profile("full").dimensions == [2**i for i in range(1, 12)]
    assert len(load_profile("standard").dimensions) == 10
    p = load_profile()
    case = replace(next(p.conditions()), dimension=16)
    array = performance.generate(case, p)
    for storage in ("csr", "coo"):
        matrix = performance.generate(replace(case, storage=storage), p)
        np.testing.assert_array_equal(matrix.toarray(), array)
    f = performance.generate(replace(case, layout="F"), p)
    assert f.flags.f_contiguous
    np.testing.assert_array_equal(f, array)


@pytest.mark.parametrize(
    "changes",
    [
        {"dimensions": [0]},
        {"repetitions": 0},
        {"seed": -1},
        {"mode": "invalid"},
        {"orders": ["C", "C"]},
        {"density": 0},
        {"dtypes": ["object"]},
        {"layouts": "F"},
    ],
)
def test_reject_invalid_parameters(changes):
    with pytest.raises(ValueError):
        replace(load_profile(), **changes)


def test_repetition_schedule_and_timings(config):
    p = load_profile(path=config)
    case = next(p.conditions())
    first, second = [performance.measure(case, p, 0)["rows"] for _ in range(2)]
    assert len(first) == 8
    assert [(r["algorithm"], r["implementation"]) for r in first] == [
        (r["algorithm"], r["implementation"]) for r in second
    ]
    for r in first:
        assert r["message_bytes"] == 32 + 2 * 2 * 4
        assert r["throughput_mb_s"] == pytest.approx(48000 / r["hmac_ns"])
        assert all(
            r[k] > 0 for k in ("generation_ns", "serialization_ns", "hmac_ns", "end_to_end_ns")
        )
    assert sum(bool(r["peak_bytes"]) for r in first) == 4


def test_resume_after_interruption(tmp_path, config, monkeypatch):
    root = tmp_path / "runs"

    def interrupt(_run_id, done, _total):
        if done == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(root, config=config, progress=interrupt)
    run = next(root.iterdir())
    checkpoint = run / "checkpoints/000000.json"
    initial = checkpoint.read_bytes()
    assert not (run / "results.json").exists()
    with monkeypatch.context() as m:
        m.setattr(runner, "environment", lambda: {"python": "changed"})
        with pytest.raises(ValueError, match="Environment changed"):
            runner.run_experiment(root, resume=run.name)
    assert runner.run_experiment(root, resume=run.name) == run
    assert checkpoint.read_bytes() == initial
    results = runner.load_json(run / "results.json")
    assert len(results["measurements"]) == 16
    assert results["configuration"] == json.loads(config.read_text())
    with (run / "measurements.csv").open(encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 16
    assert runner.run_experiment(root, resume=run.name) == run
    assert runner.run_experiment(root, config=config) != run


def test_memory_preflight(config, monkeypatch, tmp_path):
    p = load_profile(path=config)
    case = next(p.conditions())
    assert memory.memory_budget(case, 0.5)[0] > 0
    monkeypatch.setattr(performance, "memory_budget", lambda *_: (2, 1))
    monkeypatch.setattr(performance, "generate", lambda *_: pytest.fail("unexpected allocation"))
    with pytest.raises(RuntimeError, match="memory budget"):
        runner.run_experiment(tmp_path / "runs", config=config)
    assert list(tmp_path.glob("runs/*/skipped.csv"))


@pytest.mark.parametrize(
    "args", [["--resume", ".."], ["--profile", "no"], ["--profile", "quick", "--resume", "ID"]]
)
def test_bad_cli_arguments(args, tmp_path):
    result = CliRunner().invoke(app, ["benchmark", "--output", str(tmp_path), *args])
    assert result.exit_code == 2
    assert not list(tmp_path.iterdir())


def test_mismatch_stops_measurement(config, monkeypatch):
    profile = load_profile(path=config)
    case = next(profile.conditions())
    monkeypatch.setitem(performance.BACKENDS, "stdlib", lambda *_: bytes(32))
    with pytest.raises(RuntimeError, match=r"Tag mismatch.*dimension=2"):
        performance.measure(case, profile, 0)
