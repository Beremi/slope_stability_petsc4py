"""Every replaceable piece is really used, and a failure ends all ranks."""

from __future__ import annotations

import json
import time

import pytest
from support import launch, prepare, require_control

CASE = "2d-homogeneous-ssr"


@pytest.fixture(scope="module", autouse=True)
def control():
    require_control()


def _result(run) -> dict:
    return json.loads((run.result_directory / "result.json").read_text())


def test_continuation_pieces(tmp_path) -> None:
    names = ("predictor", "step_control", "stopping", "newton", "monitor", "unequal")
    runs = {name: prepare(CASE, tmp_path / name, layout="2x1", steps=5) for name in names}
    output = launch("continuation_pieces.py", tmp_path, layout="2x1").stdout
    report = json.loads(output.splitlines()[-1])
    for name in names[:-1]:
        pieces = _result(runs[name])["extensions"]["session"]["pieces"]
        assert list(pieces["replaced"]) == [name]
        assert len(pieces["replaced"][name]["source_sha256"]) == 64
    assert report["predictor"]["calls"] >= 3
    assert report["newton"]["calls"] >= 5
    assert report["monitor"]["calls"] == 5
    assert report["newton"]["factor"] == report["monitor"]["factor"] != report["predictor"]["factor"]
    assert report["stopping"]["text"] == "three points are enough"
    assert report["stopping"]["reason"] == "DRIVER"
    assert report["stopping"]["points"] == 3
    assert _result(runs["stopping"])["extensions"]["session"]["stop_text"] == "three points are enough"
    assert report["step_control"]["last_step"] == pytest.approx(7.0)
    assert "the step control returned different numbers" in report["unequal"]
    assert not runs["unequal"].result_directory.exists()


@pytest.mark.parametrize("kind", ["piece", "script", "collective"])
def test_failure_on_one_rank_ends_the_job(tmp_path, kind) -> None:
    run = prepare(CASE, tmp_path / "run", layout="4x1", steps=5)
    start = time.monotonic()
    failed = launch("failure.py", kind, run.directory, layout="4x1", fails=True, timeout=60)
    assert time.monotonic() - start < 50
    assert f"{'script' if kind == 'script' else 'piece'} broken on one rank" in failed.stderr
    assert not run.result_directory.exists()
    if kind == "piece":
        for rank in (0, 2, 3):
            assert f"rank {rank} was told: the stopping rule failed on rank 1" in failed.stdout
