"""The Gate (D8), against a fake hub's `check_frames` and a stand-in engine writing `still.json` (contract: render-engine
§2.12). Clips are the engine's own fixtures, so "playable" is judged on real files. The real hub and engine:
`scripts/real_gate_check.py`."""

import shutil
from pathlib import Path

import pytest
from fakebin import FakeEngineBinary
from PIL import Image

from crowd_conductor.gate import Gate
from crowd_conductor.still import StillRunner

FIXTURES = Path(__file__).resolve().parents[3] / "render-core" / "tests" / "fixtures"


def clip_layer(clip="hap.mov", **image):
    return {"select": {"all": True, "merge": True}, "effect": "videoClip",
            "params": {"image": {"clip": clip, "placement": "canvas", **image}}}


SHADER = {"select": {"region": "clock"}, "effect": {"inline": True, "wgsl": "fn effect() {}", "inputs": []}}


class Hand:
    """One idea being made, with a draft and a folder, and the Gate that will judge it."""

    def __init__(self, rig, engine):
        self.rig, self.engine = rig, engine
        rig.add_idea("a")
        rig.c.store.lock_place("a")
        rig.c.store.transition("a", "making")
        self.dir = rig.paths.piece("a")
        self.dir.mkdir(parents=True)
        rig.c.store.ensure_piece("a", str(self.dir))
        self.gate = Gate(rig.c, StillRunner())

    def layers(self, **layers):
        for id, layer in layers.items():
            self.rig.c.store.set_layer("a", id, layer)

    def clip(self, name="hap.mov", source="hap.mov"):
        shutil.copy(FIXTURES / source, self.dir / name)
        return name

    async def refused(self):
        result = await self.gate.check("a")
        assert not result.ok
        return "; ".join(result.refused)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    return FakeEngineBinary(tmp_path / "enginebin", monkeypatch)


@pytest.fixture
def hand(rig, engine):
    return Hand(rig, engine)


async def test_a_clean_piece_passes_and_writes_piece_json(hand):
    hand.clip()
    Image.new("RGB", (8, 8)).save(hand.dir / "key.png")
    hand.layers(hero=clip_layer(), still=clip_layer("key.png"), eyes=SHADER)
    result = await hand.gate.check("a")
    assert result.ok and not result.refused and not result.warnings
    assert result.gpu_ms == 2.0 and len(result.stills) == 3
    argv = hand.engine.argv
    assert argv[argv.index("--scene") + 1] == str(hand.dir / "piece.json")
    assert (hand.dir / "piece.json").is_file()


async def test_unknown_region_lists_the_valid_ones(hand):
    hand.layers(x={"select": {"region": "the_moon"}, "effect": "tint"})
    refused = await hand.refused()
    assert "the_moon" in refused and 'clock ("Clock")' in refused and 'tower_l ("Left tower")' in refused


@pytest.mark.parametrize(("select", "says"), [
    ({"group": "towers"}, "unknown group"),
    ({"region": "clock", "all": True}, "exactly one"),
    ({}, "exactly one"),
    ("clock", "must be an object"),
])
async def test_other_bad_selectors(hand, select, says):
    hand.layers(x={"select": select, "effect": "tint"})
    assert says in await hand.refused()


async def test_a_group_of_this_pack_resolves(rig, engine, tmp_path):
    rig.c.kit = _with_groups(rig.c.kit, {"towers": ["tower_l", "tower_r"]})
    hand = Hand(rig, engine)
    hand.layers(x={"select": {"group": "towers"}, "effect": "tint"})
    assert (await hand.gate.check("a")).ok


def _with_groups(kit, groups):
    from dataclasses import replace
    return replace(kit, groups=groups)


@pytest.mark.parametrize(("make", "says"), [
    pytest.param(lambda h: "gone.mov", "no such file", id="missing"),
    pytest.param(lambda h: h.clip("h264.mov", "h264.mov"), "not a HAP or DXV", id="h264-in-a-mov"),
    pytest.param(lambda h: (h.dir / "fake.mov").write_bytes(b"not a movie at all") and "fake.mov", "not a HAP or DXV", id="not-a-movie"),
    pytest.param(lambda h: (h.dir / "clip.mp4").write_bytes(b"x") and "clip.mp4", "not playable", id="mp4"),
    pytest.param(lambda h: (h.dir / "broken.png").write_bytes(b"not a png") and "broken.png", "not a readable image", id="broken-png"),
    pytest.param(lambda h: "../other/hap.mov", "outside the piece's folder", id="climbs-out"),
    pytest.param(lambda h: "/etc/hosts", "outside the piece's folder", id="absolute-elsewhere"),
])
async def test_assets_must_be_there_be_in_the_folder_and_play(hand, make, says):
    hand.layers(hero=clip_layer(make(hand)))
    assert says in await hand.refused()


@pytest.mark.parametrize("name", ["hap.mov", "hap_q.mov", "dxv.mov"])
async def test_every_codec_the_engine_plays_is_accepted(hand, name):
    hand.layers(hero=clip_layer(hand.clip(name, name)))
    assert (await hand.gate.check("a")).ok


async def test_a_symlink_out_of_the_folder_is_outside(hand, tmp_path):
    outside = tmp_path / "elsewhere.mov"
    shutil.copy(FIXTURES / "hap.mov", outside)
    (hand.dir / "link.mov").symlink_to(outside)
    hand.layers(hero=clip_layer("link.mov"))
    assert "outside" in await hand.refused()


async def test_a_clip_in_a_stage_is_checked_too(hand):
    hand.layers(hero={"select": {"all": True}, "effect": "filmGrade",
                      "stages": [{"id": "src", "effect": "videoClip", "params": {"image": {"clip": "gone.mov"}}}]})
    assert "no such file" in await hand.refused()


async def test_a_piece_cant_read_a_feed(hand):
    hand.layers(hero={"select": {"all": True}, "effect": "videoClip", "params": {"image": {"feed": "crowd"}}})
    assert "can't read a feed" in await hand.refused()


async def test_a_flash_fail_never_reaches_the_wall(hand, rig):
    hand.clip()
    rig.hub.frames["hap.mov"] = {"flash": {"status": "fail", "max_flashes_per_s": 6.0, "limit": 3.0}}
    hand.layers(hero=clip_layer())
    assert "flash fail" in await hand.refused()


async def test_no_check_no_wall(hand, rig):
    """The hub being down can't let a clip through unchecked."""
    hand.clip()
    hand.layers(hero=clip_layer())
    rig.hub.down = True
    assert "check_frames couldn't run" in await hand.refused()


async def test_haze_warns_and_passes(hand, rig):
    hand.clip()
    rig.hub.frames["hap.mov"] = {"haze": {"status": "warn", "floor_luma": 30}}
    hand.layers(hero=clip_layer())
    result = await hand.gate.check("a")
    assert result.ok and "haze" in result.warnings[0]


POP = {"loop_seam": {"status": "fail", "seam_vs_step": 255.0, "seam_luma": 255.0}}
SMALL = {"loop_seam": {"status": "fail", "seam_vs_step": 15.8, "seam_luma": 4.3}}


async def test_a_restart_that_pops_the_wall_is_refused_with_a_free_fix(hand, rig):
    hand.clip()
    rig.hub.frames["hap.mov"] = POP
    hand.layers(hero=clip_layer())
    assert "bounce" in await hand.refused()
    hand.layers(hero=clip_layer(loop="bounce"))
    assert (await hand.gate.check("a")).ok, "the fix it offers has to pass"


async def test_a_small_jump_at_the_restart_only_warns(hand, rig):
    hand.clip()
    rig.hub.frames["hap.mov"] = SMALL
    hand.layers(hero=clip_layer())
    result = await hand.gate.check("a")
    assert result.ok and "small jump" in result.warnings[0]


@pytest.mark.parametrize(("report", "says"), [
    pytest.param({"gpu_ms": {"total": 8.1, "passes": {}}}, "GPU cost", id="gpu-over"),
    pytest.param({"layers": 13}, "13 layers", id="layers-over-by-the-engines-count"),
    pytest.param({"clips": 9}, "9 clips", id="clips-over-by-the-engines-count"),
    pytest.param({"warnings": ['layer "x": image not loaded']}, "not loaded", id="a-warning"),
    pytest.param({"ok": False, "errors": [{"layer": "eyes", "line": 12, "col": 4, "message": "unknown function"}]},
                 "layer 'eyes', line 12: unknown function", id="a-shader-error"),
])
async def test_what_the_still_render_refuses(hand, engine, report, says):
    engine.script(**report)
    hand.layers(eyes=SHADER)
    assert says in await hand.refused()


async def test_too_many_layers_or_clips_is_refused_before_rendering(hand, engine):
    names = [hand.clip(f"c{i}.mov") for i in range(9)]
    hand.layers(**{f"l{i}": clip_layer(n) for i, n in enumerate(names)})
    assert "9 clips" in await hand.refused()
    assert not (engine.root / "argv.json").exists()
    hand.layers(**{f"s{i}": SHADER for i in range(4)})
    assert "13 layers" in await hand.refused()


async def test_gpu_null_means_unmeasured_not_refused(hand, engine):
    engine.script(gpu_ms=None)
    hand.layers(eyes=SHADER)
    result = await hand.gate.check("a")
    assert result.ok and result.gpu_ms is None and "couldn't be measured" in result.warnings[0]


async def test_an_empty_draft_is_refused(hand):
    assert "no layers" in await hand.refused()
