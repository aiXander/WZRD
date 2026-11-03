"""`still.py` against a stand-in binary: `still.json` is the verdict, however the process ends."""

import asyncio
import itertools
import json

import pytest
from fakebin import FakeEngineBinary

from crowd_conductor.still import StillRunner, write_piece


@pytest.fixture
def engine(tmp_path, monkeypatch):
    return FakeEngineBinary(tmp_path / "bin", monkeypatch)


async def test_no_report_is_an_error_not_a_pass(engine, tmp_path):
    engine.script(write=False, exit=11)
    report = await StillRunner().run(tmp_path / "s.json", [1], tmp_path / "out")
    assert not report.ok and "exit 11" in report.errors[0]["message"]


async def test_a_report_with_a_bad_exit_isnt_ok(engine, tmp_path):
    engine.script(exit=1)
    assert not (await StillRunner().run(tmp_path / "s.json", [1], tmp_path / "out")).ok


async def test_a_report_with_errors_isnt_ok_whatever_it_claims(engine, tmp_path):
    engine.script(ok=True, errors=[{"layer": "x", "line": 1, "col": 1, "message": "bad"}])
    assert not (await StillRunner().run(tmp_path / "s.json", [1], tmp_path / "out")).ok


async def test_a_missing_binary_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_RENDER_CORE", "/nonexistent/render-core")
    report = await StillRunner().run(tmp_path / "s.json", [1], tmp_path / "out")
    assert not report.ok and "/nonexistent/render-core" in report.errors[0]["message"]


async def test_a_stuck_render_is_stopped(engine, tmp_path, monkeypatch):
    monkeypatch.setattr("crowd_conductor.still.LIMIT_S", 0.3)
    monkeypatch.setenv("FAKE_ENGINE_SLEEP", "30")
    report = await StillRunner().run(tmp_path / "s.json", [1], tmp_path / "out")
    assert not report.ok and "stopped" in report.errors[0]["message"]


async def test_one_at_a_time(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE_SLEEP", "0.2")
    runner = StillRunner()
    await asyncio.gather(*(runner.run(tmp_path / "s.json", [1], tmp_path / f"o{i}") for i in range(3)))
    spans = sorted(engine.intervals())
    assert len(spans) == 3 and all(a[1] <= b[0] for a, b in itertools.pairwise(spans))


async def test_the_moments_and_folders_reach_the_engine(engine, tmp_path):
    await StillRunner().run(tmp_path / "s.json", [0, 2.5, 5], tmp_path / "out")
    argv = engine.argv
    assert argv[argv.index("--at") + 1] == "0,2.5,5" and "--still" in argv and "--effects" in argv


def test_piece_json_is_a_plain_scene_file(tmp_path):
    layers = [{"id": "a", "select": {"all": True}, "effect": "videoClip", "params": {"image": {"clip": "x.mov"}}}]
    path = write_piece(tmp_path, "/abs/pack", layers)
    assert json.loads(path.read_text()) == {"version": 1, "pack": "/abs/pack", "layers": layers}
