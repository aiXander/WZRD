"""A piece's loop: the longest clip's period as bound."""

import shutil
import subprocess

import pytest

from crowd_conductor.loops import ffprobe, period, piece_loop_s


@pytest.mark.parametrize(("binding", "expected"), [
    ({}, 10.0), ({"rate": 2}, 5.0), ({"loop": "bounce"}, 20.0), ({"in": 0.25, "out": 0.75}, 5.0), ({"rate": 0}, 0.0)])
def test_period_follows_trim_rate_and_bounce(binding, expected):
    assert period(10.0, binding) == expected


async def test_a_piece_without_clips_has_no_loop(tmp_path):
    layers = [{"id": "s", "effect": {"wgsl": "..."}, "params": {"image": {"clip": "still.png"}}}]
    assert await piece_loop_s(layers, tmp_path) == 0.0


async def test_a_missing_clip_is_unmeasured_not_zero(tmp_path):
    assert await piece_loop_s([{"id": "a", "params": {"image": {"clip": "gone.mov"}}}], tmp_path) is None


def make_clip(path, secs):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=16x16:r=10:d={secs}", str(path)],
                   check=True)


@pytest.mark.skipif(ffprobe() is None or shutil.which("ffmpeg") is None, reason="needs ffmpeg")
async def test_the_longest_clip_sets_the_loop(tmp_path):
    make_clip(tmp_path / "short.mov", 1)
    make_clip(tmp_path / "long.mov", 2)
    layers = [{"id": "a", "params": {"image": {"clip": "short.mov"}}},
              {"id": "b", "params": {"image": {"clip": "long.mov", "rate": 0.5}}, "stages": []}]
    assert await piece_loop_s(layers, tmp_path) == pytest.approx(4.0, abs=0.05)
