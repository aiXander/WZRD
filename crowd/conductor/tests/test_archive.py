"""Every settled crowd piece is kept in the show folder: its media, the person's images, the Maker's log, and each
shader it wrote as a library effect."""

import json
import os
from pathlib import Path

from conftest import until
from test_dispatcher import making, settle

from crowd_conductor.archive import gig_archive
from crowd_conductor.dispatcher import MAKER_FAILURE, MakerResult

SHADER = {"inline": True, "wgsl": "fn effect(uv: vec2<f32>) -> vec4<f32> { return vec4<f32>(1.0); }",
          "inputs": [{"name": "gain", "type": "float", "default": 1, "min": 0, "max": 2}]}


def archived(rig) -> list[Path]:
    root = gig_archive(rig.c.show_dir, rig.c.gig.slug)
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def written(rig) -> bool:
    """One idea archived, all the way: the folder appears before `archive_piece` (in its thread) writes `idea.json`, last."""
    found = archived(rig)
    if len(found) != 1:
        return False
    try:  # written last, but not in one step
        json.loads((found[0] / "idea.json").read_text())
    except (OSError, ValueError):
        return False
    return True


async def test_a_handed_in_piece_lands_in_the_show_with_its_media_log_and_shaders(rig):
    await making(rig)
    job = rig.maker.jobs[-1]
    (job.piece_dir / "keyframe.jpg").write_bytes(b"jpg")
    (job.piece_dir / "clip.mov").write_bytes(b"mov")
    (job.piece_dir / "stills").mkdir()
    (job.piece_dir / "stills" / "t1.png").write_bytes(b"png")
    job.log_path.write_text('{"type": "result"}\n')
    store = rig.c.store
    store.set_layer("a", "hero", {"select": {"all": True}, "effect": "videoClip", "params": {"image": {"clip": "clip.mov"}}})
    store.set_layer("a", "glow", {"select": {"all": True}, "effect": SHADER})
    rig.c.submit_piece("a", "The Halo Walker", "for you")
    rig.maker.end("a", MakerResult(MAKER_FAILURE))
    await settle(rig)
    await until(lambda: archived(rig) and (archived(rig)[0] / "idea.json").exists())

    [folder] = archived(rig)
    assert folder.parent == Path(rig.c.show_dir) / "crowd" / "sim"
    assert "the-halo-walker" in folder.name
    assert os.path.samefile(folder / "clip.mov", job.piece_dir / "clip.mov"), "hard-linked, not a second copy"
    assert (folder / "stills" / "t1.png").read_bytes() == b"png"
    assert (folder / "maker-log.jsonl").read_text() == '{"type": "result"}\n'
    scene = json.loads((folder / "piece.json").read_text())
    assert [x["id"] for x in scene["layers"]] == ["hero", "glow"] and scene["pack"]
    idea = json.loads((folder / "idea.json").read_text())
    assert (idea["prompt"], idea["title"], idea["state"]) == ("prompt a", "The Halo Walker", "ready")
    [effect] = idea["effects"]
    descriptor = json.loads((folder / "effects" / effect / "descriptor.json").read_text())
    assert descriptor["name"] == effect and descriptor["inputs"] == SHADER["inputs"]
    assert (folder / "effects" / effect / "shader.wgsl").read_text() == SHADER["wgsl"]


async def test_failed_ideas_are_kept_withdrawn_ones_and_ideas_in_progress_are_not(rig):
    await making(rig, "a")
    await making(rig, "b")
    rig.c.store.transition("b", "withdrawn")
    rig.maker.end("a", MakerResult(MAKER_FAILURE, error="no piece"))
    await settle(rig)
    assert rig.c.store.idea("a")["state"] == "making", "a retry is coming: not archived yet"
    rig.maker.end("a", MakerResult(MAKER_FAILURE, error="no piece again"))
    await settle(rig)
    await until(lambda: written(rig))
    idea = json.loads((archived(rig)[0] / "idea.json").read_text())
    assert (idea["id"], idea["state"], len(idea["runs"])) == ("a", "failed", 2)


async def test_a_restart_archives_what_a_crash_left_out(rig):
    rig.ready_piece("a")
    await rig.restart()
    await until(lambda: written(rig))
    assert json.loads((archived(rig)[0] / "idea.json").read_text())["title"] == "Title a"
