#!/usr/bin/env python3
"""Smoke-test script for WZRD submodules."""

import argparse
import os
import shutil
import sys
import time
import traceback

# ── Test asset input paths ──────────────
TEST_DAY_IMAGE = "test_imgs/day.jpg"
TEST_NIGHT_IMAGE = "test_imgs/night.jpg"

TEST_SEGMAP = "test_imgs/segmap.jpeg"
# The photo `segmap.jpeg` was segmented from (same framing, 2x its size) —
# the pack's surface. Not `day.jpg`: that's a different building.
TEST_SEGMAP_PHOTO = "test_imgs/aligned.jpg"

TEST_VIDEO = "test_imgs/test_video/video.mp4"
TEST_BACKGROUND = "test_imgs/test_video/background.jpg"

RESULTS_ROOT = "test_results"
# Tool crashes during tests must never land in the real agent feedback inbox.
os.environ["WZRD_FEEDBACK_FILE"] = os.path.join(
    __import__("tempfile").mkdtemp(prefix="wzrd_feedback_"), "agent-feedback.md")


# ── Per-module test functions ───────────────────────────────────────────────

def test_darken():
    from wzrd import darken
    _require(TEST_DAY_IMAGE)
    out_dir = _result_dir("darken")
    _copy_input(TEST_DAY_IMAGE, out_dir)
    result = darken.darken_image_file(TEST_DAY_IMAGE, output_path=os.path.join(out_dir, "output.jpg"))
    assert result['image'] is not None, "darken returned None image"


def test_subtract():
    """One entry point for stills and video; additive mode sends light, never the wall."""
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from wzrd.subtract import subtract_background, subtract_media
    from wzrd.utils import VideoWriter, iter_video_frames

    _require(TEST_VIDEO, TEST_BACKGROUND)
    out_dir = _result_dir("subtract")
    made = subtract_media(TEST_VIDEO, TEST_BACKGROUND, os.path.join(out_dir, "output.mp4"))
    assert made["kind"] == "video" and os.path.isfile(made["path"]), made
    assert made["frames"] == sum(1 for _ in iter_video_frames(TEST_VIDEO)), made

    # A video model cover-crops its keyframe (Pika: 1376x768 in, 1344x768 out): the light comes back in the
    # surface's frame, the crop undone (never a stretch), the bands dark.
    ramp = np.tile(np.linspace(40, 90, 320, dtype=np.float32)[None, :, None], (240, 1, 3)).astype(np.uint8)
    Image.fromarray(ramp).save(Path(out_dir) / "ramp_surface.png")
    cropped = os.path.join(out_dir, "cropped.mp4")
    with VideoWriter(cropped, 304, 240, 10) as w:
        for _ in range(5):
            frame = ramp[:, 8:312].copy()
            frame[60:120, 52:112] = 240  # the subject at x 60..120 of the surface
            w.write(frame)
    made = subtract_media(cropped, Path(out_dir) / "ramp_surface.png", os.path.join(out_dir, "cropped_light.mp4"))
    assert made["size"] == [320, 240] and made["uncropped_from"] == [304, 240], made
    _, light = next(iter_video_frames(made["path"]))
    assert light[80:100, 70:110].mean() > 200 and light[:, :8].max() < 20, "the subject in place, the bands dark"

    # A textured wall; a render = the wall, a bright square, and a soft glow beside it.
    rng = np.random.default_rng(1)
    wall = rng.integers(40, 90, (240, 320, 3), dtype=np.uint8)
    render = wall.copy()
    render[60:120, 40:100] = 240
    glow = (np.asarray(wall, float) / 255) ** 2.2 + 0.08  # the same light on every pixel, in linear light
    render[60:180, 160:280] = (np.clip(glow, 0, 1)[60:180, 160:280] ** (1 / 2.2) * 255).astype(np.uint8)
    still = Path(out_dir) / "render.png"
    surface = Path(out_dir) / "surface.png"
    Image.fromarray(render).save(still)
    Image.fromarray(wall).save(surface)

    out = subtract_media(still, surface, Path(out_dir) / "light.png")
    assert out["kind"] == "image", out
    light = np.asarray(Image.open(out["path"]))
    assert light[80:100, 60:80].mean() > 200, "the subject stays"
    assert light[205:240, 20:300].max() == 0, "the untouched wall goes black"
    edge = light[184, 170:270].mean()   # the glow ends at row 180
    assert 0 < edge < light[150, 170:270].mean() / 2, f"the cast light fades out past its edge, not stops: {edge}"

    glow_of = lambda arr: arr[80:160, 180:260].astype(float)  # noqa: E731
    masked = glow_of(subtract_background(render, wall, color_correction=False, separation=0)[0])
    additive = glow_of(subtract_background(render, wall, color_correction=False, mode="additive", separation=0)[0])
    assert additive.std() < masked.std() / 2, f"additive sends flat light, not the wall's texture: {additive.std()} vs {masked.std()}"

    # Separation: the glow is lit wall, so it goes out texture-free and held under the subject.
    sep, _, info = subtract_background(render, wall, color_correction=False, separation=1)
    assert glow_of(sep).std() < masked.std() / 2, f"cast light carries the wall's texture: {glow_of(sep).std()}"
    assert sep[80:100, 60:80].mean() > 200, "the subject stays sharp and bright"
    assert glow_of(sep).mean() < sep[80:100, 60:80].mean() * 0.8, "cast light stays under the subject"
    assert info["figure_level"] is not None, info


def test_wall_model():
    """What a wall does to light, from whichever photos a show has, through the engine."""
    import json
    import subprocess
    from pathlib import Path

    import cv2
    import numpy as np
    from PIL import Image
    from wzrd import wall_model as wm
    from wzrd.wall_model import WallModel, simulate
    from wzrd.utils import iter_video_frames, srgb_decode

    if not wm.engine_binary().is_file():
        raise AssertionError(f"build the engine first: {wm.engine_binary()}")

    def seen(view, box):
        x0, y0, x1, y1 = box
        return srgb_decode(view[y0:y1, x0:x1]).mean(axis=(0, 1))

    # A wall: pale stone left, brick right, and a blazing sky band on top outside the regions.
    h, w = 90, 160
    lit = np.zeros((h, w, 3), np.uint8)
    lit[:30] = 255                    # sky
    lit[30:, :80] = (190, 190, 190)   # pale stone
    lit[30:, 80:] = (150, 70, 50)     # brick
    dark = (lit * 0.2).astype(np.uint8)
    stone = np.zeros((h, w), np.float32); stone[30:, :80] = 1
    brick = np.zeros((h, w), np.float32); brick[30:, 80:] = 1
    regions = {"r1": stone, "r2": brick}
    labels = {"r1": "stone", "r2": "brick"}
    exact = {"black_level": 0.0}
    model = WallModel(lit=lit, dark=dark, regions=regions, labels=labels, calibration=exact)
    S, B = (10, 40, 70, 80), (90, 40, 150, 80)

    # Black sends nothing: what's seen is the room, and the wall's own colours.
    black = model.render(np.zeros((h, w, 3), np.uint8))
    assert np.allclose(black.seen, srgb_decode(dark) * 0.25, atol=2e-3), "default room level"

    # White: pale stone returns more than a typical patch, brick less, and tinted.
    white = model.render(np.full((h, w, 3), 255, np.uint8))
    assert seen(white.view, S)[1] > 2 * seen(white.view, B)[1], "materials differ"
    r, g, b = seen(white.view, B)
    assert r > 1.5 * g > 1.5 * b, f"brick tints light: {r, g, b}"
    typical = float((white.reflected @ wm.LUMA)[30:].mean())
    assert 0.9 < typical < 1.1, f"a typical patch on the wall returns light 1:1, whatever the sky: {typical}"
    assert white.seen[10, 10].max() < 0.05, "no region, no light"

    # Blue light on brick mostly vanishes; on stone it stays blue.
    blue = np.zeros((h, w, 3), np.uint8); blue[..., 2] = 255
    frame = model.render(blue)
    assert seen(frame.view, S)[2] > 3 * seen(frame.view, B)[2], "blue dies on brick"

    # Dials do what they say: gain doubles what returns, a region gain darkens one region.
    grey = np.full((h, w, 3), 40, np.uint8)
    dim = model.render(grey).reflected[40, 40]
    bright = WallModel(lit=lit, dark=dark, regions=regions, calibration={"black_level": 0.0, "projector_gain": 2.0})
    assert np.allclose(bright.render(grey).reflected[40, 40], dim * 2, rtol=1e-2)
    glass = WallModel(lit=lit, dark=dark, regions=regions, labels=labels,
                      calibration={"black_level": 0.0, "region_gain": {"brick": 0}})
    assert glass.render(np.full((h, w, 3), 255, np.uint8)).reflected[40, 120].max() == 0, "region_gain by label"

    # Past white, saturated light keeps its hue instead of turning pale.
    orange = np.zeros((h, w, 3), np.uint8); orange[...] = (255, 180, 60)
    blazing = WallModel(lit=lit, dark=dark, regions=regions, calibration={"black_level": 0.0, "projector_gain": 8.0})
    plain = model.render(orange).seen[50, 40]
    hot = blazing.render(orange).seen[50, 40]
    assert hot.max() <= 1.0 and abs(hot[0] / hot[1] - plain[0] / plain[1]) < 0.02, (hot, plain)

    # A target keeps the light to its regions.
    only_stone = WallModel(lit=lit, dark=dark, regions=regions, calibration=exact, target=["r1"])
    both = only_stone.render(np.full((h, w, 3), 255, np.uint8)).reflected
    assert both[50, 40].max() > 0 and both[50, 120].max() == 0, "a region clip stays on its region"

    for bad in ({"region_gain": {"nope": 0}}, {"projector_gain": -1}, {"brightness": 2}):
        try:
            WallModel(lit=lit, regions=regions, labels=labels, calibration=bad)
        except ValueError as exc:
            assert str(exc), bad
            continue
        raise AssertionError(f"accepted a bad calibration: {bad}")

    # Whichever photos exist: each alone predicts, and says what it used.
    only_lit = WallModel(lit=lit, regions=regions)
    assert (only_lit.reflectance_from, only_lit.room_from) == ("lit", "lit")
    only_dark = WallModel(dark=dark, regions=regions)
    assert (only_dark.reflectance_from, only_dark.room_from) == ("dark", "dark") and only_dark.notes
    only_ambient = WallModel(ambient=lit, regions=regions)
    assert only_ambient.reflectance_from == "ambient" and only_ambient.notes
    assert any("same lighting" in n for n in WallModel(lit=lit, ambient=(lit * 0.7).astype(np.uint8)).notes)
    assert not WallModel(lit=lit, regions=regions).notes
    try:
        WallModel()
    except ValueError:
        pass
    else:
        raise AssertionError("a wall with no photo")

    # A region clip lands in its box, cut at the canvas edge.
    placed = model.place(np.full((20, 40, 3), 200, np.uint8), [-10, 70, 30, 100])
    assert placed.shape == (h, w, 3) and placed[80, 10].max() == 200 and placed[80, 40].max() == 0

    # Stills and videos give the same picture and the same kind of report.
    out_dir = Path(_result_dir("wall_model"))
    light = np.zeros((h, w, 3), np.uint8)
    light[40:80, 20:60] = (240, 200, 120)   # on stone
    light[5:25, 20:140] = (240, 200, 120)   # outside every region: lost
    Image.fromarray(light).save(out_dir / "light.png")
    still = simulate(out_dir / "light.png", model, out_dir / "wall.png", compare_path=out_dir / "cmp.jpg")
    assert still["kind"] == "image" and Path(still["compare"]).is_file(), still
    rows = {row["label"]: row for row in still["report"]["regions"]}
    assert rows["stone"]["transfer"] > 1 and "brick" not in rows, rows
    assert still["report"]["outside_regions"] > 0.3 and still["report"]["warnings"], still["report"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "1", "-r", "8", "-i", str(out_dir / "light.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv444p",
                    str(out_dir / "light.mp4")], check=True)
    video = simulate(out_dir / "light.mp4", model, out_dir / "wall.mp4")
    assert video["kind"] == "video" and video["frames"] == 8, video
    _, first = next(iter_video_frames(out_dir / "wall.mp4"))
    assert np.abs(first.astype(float) - np.asarray(Image.open(out_dir / "wall.png")).astype(float)).mean() < 3
    assert abs(video["report"]["efficiency"] - still["report"]["efficiency"]) < 0.1, (video["report"], still["report"])

    # One physics: the engine's own view (`--still`, the Design room's path) agrees with
    # `--simulate`, and reads the show's saved dials, region gains by label included.
    show = out_dir / "show"
    (show / "pack").mkdir(parents=True, exist_ok=True)
    Image.fromarray(lit).save(show / "pack/surface_lit.png")
    Image.fromarray(dark).save(show / "pack/surface.png")
    entries = []
    for i, (rid, mask) in enumerate(regions.items()):
        Image.fromarray((mask * 255).astype(np.uint8)).save(show / f"pack/m{i}.png")
        entries.append({"id": rid, "label": labels[rid], "mask": f"m{i}.png", "bbox": [0, 0, w, h],
                        "centroid": [w / 2, h / 2], "area_px": int(mask.sum()), "z": i})
    (show / "pack/pack.json").write_text(json.dumps({"version": 1, "projector_resolution": [w, h], "surface": "surface.png",
                                                     "surface_lit": "surface_lit.png", "regions": entries}))
    (show / "scene.json").write_text(json.dumps({"version": 1, "pack": "pack", "transport": {"bpm": 120}, "post": [], "layers": [
        {"id": "flood", "select": {"all": True}, "effect": "tint", "params": {"color": [1, 1, 1, 1]}}]}))
    (show / "fx").mkdir(exist_ok=True)

    def engine_view(calibration):
        cal_file = show / "wall_model.json"
        cal_file.unlink(missing_ok=True)
        if calibration:
            cal_file.write_text(json.dumps({"schema": 1, "calibration": calibration}))
        done = subprocess.run([str(wm.engine_binary()), "--still", "--scene", str(show / "scene.json"), "--effects", str(show / "fx"),
                               "--at", "0", "--out", str(show / "out"), "--surface", "1"], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-800:]
        return np.asarray(Image.open(show / "out/still_00.jpg").convert("RGB"), dtype=float)

    flood = np.full((h, w, 3), 255, np.uint8)
    for calibration in (None, {"projector_gain": 0.5, "room_level": 0.0, "region_gain": {"brick": [1, 0.5, 0.5]}}):
        with WallModel(lit=lit, dark=dark, regions=regions, labels=labels, calibration=calibration) as same:
            ours = cv2.resize(same.render(flood, measure=False).view, (w, h)).astype(float)
        theirs = cv2.resize(engine_view(calibration).astype(np.uint8), (w, h)).astype(float)
        assert np.abs(ours - theirs).mean() < 3, (calibration, np.abs(ours - theirs).mean())

    # The Wall correction master (render-core `wall_compensate`): 0 changes nothing, 1
    # pulls the wall towards a neutral one (delta_e drops), and the engine's projector
    # pass agrees with the tool at a strength read from the show's session.json.
    grey = np.full((h, w, 3), 60, np.uint8)  # dim enough that brick's blue has the headroom
    Image.fromarray(grey).save(out_dir / "grey.png")
    with WallModel(lit=lit, dark=dark, regions=regions, calibration=exact, correction=0.0) as off:
        assert np.array_equal(off.render(grey, measure=False).view, model.render(grey, measure=False).view), "0 is today"
    plain = simulate(out_dir / "grey.png", model, out_dir / "grey_wall.png")["report"]
    with WallModel(lit=lit, dark=dark, regions=regions, calibration=exact, correction=1.0) as full:
        fixed = simulate(out_dir / "grey.png", full, out_dir / "grey_fixed.png")["report"]
        corrected = full.render(grey, measure=False)
    assert fixed["delta_e"] < 0.5 * plain["delta_e"], (plain["delta_e"], fixed["delta_e"])
    assert all(row["delta_e"] < 2 for row in fixed["regions"]), fixed["regions"]
    r, g, b = srgb_decode(corrected.view[40:80, 90:150]).mean(axis=(0, 1)) - (srgb_decode(dark) * 0.25)[40:80, 90:150].mean(axis=(0, 1))
    assert max(r, g, b) < 1.3 * min(r, g, b), f"brick reads neutral once corrected: {r, g, b}"
    session = show / "session.json"
    try:
        session.write_text(json.dumps({"version": 1, "wallCorrection": 0.0}))
        still_off = engine_view(None)
        session.unlink()
        assert np.array_equal(still_off, engine_view(None)), "a saved 0 is today, pixel for pixel"
        session.write_text(json.dumps({"version": 1, "wallCorrection": 0.7}))
        with WallModel(lit=lit, dark=dark, regions=regions, labels=labels, correction=0.7) as same:
            ours = cv2.resize(same.render(flood, measure=False).view, (w, h)).astype(float)
        theirs = cv2.resize(engine_view(None).astype(np.uint8), (w, h)).astype(float)
        assert np.abs(ours - theirs).mean() < 3, ("wall correction 0.7", np.abs(ours - theirs).mean())
        assert json.loads((show / "out/still.json").read_text())["wall_correction"] == 0.7
    finally:
        session.unlink(missing_ok=True)

    # The wall's own picture sent as "light": the wrong input, and the report says so.
    Image.fromarray(lit).save(out_dir / "wall_as_light.png")
    wrong = simulate(out_dir / "wall_as_light.png", WallModel(lit=lit), out_dir / "wrong.jpg")
    assert any("subtract" in x for x in wrong["report"].get("warnings", [])), wrong["report"]
    render = dark.copy()
    render[40:80, 20:60] = 240  # a keyframe: the dark photo + a subject, passed as if it were light
    Image.fromarray(render).save(out_dir / "keyframe.png")
    wrong = simulate(out_dir / "keyframe.png", model, out_dir / "wrong.jpg")
    assert any("subtract" in x for x in wrong["report"].get("warnings", [])), wrong["report"]
    assert not still["report"]["warnings"][0].count("subtract"), "real light isn't mistaken for a render"


def test_islands():
    from wzrd import islands
    _require(TEST_SEGMAP)
    out_dir = _result_dir("islands")
    _copy_input(TEST_SEGMAP, out_dir)
    regions_dir = os.path.join(out_dir, "regions")
    regions, _ = islands.extract_color_regions(TEST_SEGMAP, regions_dir)
    assert isinstance(regions, list), "islands did not return a list"


def test_region_edits():
    """Hand fixes on an extracted run: what a fill may take, and that every edit undoes."""
    import json
    from pathlib import Path
    import cv2
    import numpy as np
    from wzrd import islands

    out_dir = _result_dir("region_edits")
    run = os.path.join(out_dir, "run")
    # A wall on a 200x100 canvas: a closed hole, a bite at the left canvas edge,
    # a neighbour on its right holding a dent in the wall, and sky above.
    wall = np.zeros((100, 200), np.uint8)
    wall[30:100, 0:120] = 255
    wall[50:60, 40:50] = 0  # closed hole
    wall[70:80, 0:10] = 0  # bite at the canvas edge
    wall[40:50, 110:120] = 0  # dent, owned by the neighbour below
    neighbour = np.zeros((100, 200), np.uint8)
    neighbour[30:100, 120:200] = 255
    neighbour[40:50, 110:120] = 255
    island = np.zeros((100, 200), np.uint8)
    island[5:15, 150:170] = 255

    filled = islands.fill_region_holes(wall, cv2.bitwise_or(neighbour, island))
    assert filled[55, 45] and filled[75, 5], "the closed hole and the edge bite should fill"
    assert not filled[10, 50], "the sky isn't a hole, though it touches the wall and the edge"
    assert not filled[45, 115], "a fill must not take a pixel another region holds"

    # A hole leaking to the sky through a crack: one patch with the sky, so no hole, until sealed.
    cracked = wall.copy()
    cracked[0:30, :] = 0
    cracked[30:50, 44:47] = 0  # 3 px crack from the sky down to the closed hole
    unsealed = islands.fill_region_holes(cracked, neighbour)
    assert not unsealed[55, 45] and not unsealed[40, 45], "a leaking hole isn't a hole by default"
    sealed = islands.fill_region_holes(cracked, neighbour, seal_gap=4)
    assert sealed[55, 45] and sealed[40, 45], "seal_gap should close the crack and fill the hole behind it"
    assert not sealed[10, 50] and not sealed[45, 115], "sealing must not flood the sky or take a neighbour's pixel"
    # The cap: the 100 px hole is 0.5 % of this canvas, the 100 px bite too; a bigger hole next to them isn't.
    capped_in = wall.copy()
    capped_in[80:95, 40:70] = 0  # 450 px
    capped = islands.fill_region_holes(capped_in, neighbour, max_hole_fraction=0.01)
    assert capped[55, 45] and not capped[85, 50], "the cap fills the small hole and leaves the big one open"

    os.makedirs(run, exist_ok=True)
    regions = [islands._write_region(m, i + 1, c, Path(run), None, 512, True)
               for i, (m, c) in enumerate(((wall, "ff0000"), (neighbour, "0000ff"), (island, "00ff00")))]
    meta_path = os.path.join(run, "islands.json")
    with open(meta_path, "w") as f:
        json.dump({"source_resolution": [200, 100], "regions": regions}, f)
    start = [r["region_mask"] for r in regions]

    merged, changed = islands.edit_regions(run, "merge", [start[1], start[0]])
    assert changed and len(merged) == 2 and merged[0]["color"] == "#0000ff", "the target keeps its colour and place"
    box = merged[0]["source_box"]
    assert box["x"] <= 0 and box["x"] + box["width"] >= 200, f"the merged region's box should span both: {box}"
    assert merged[1]["region_mask"] == start[2]

    pieces, changed = islands.edit_regions(run, "split", [merged[1]["region_mask"]])
    assert not changed and pieces == merged, "one piece: nothing to split"
    joined, _ = islands.edit_regions(run, "merge", [merged[0]["region_mask"], merged[1]["region_mask"]])
    pieces, changed = islands.edit_regions(run, "split", [joined[0]["region_mask"]])
    assert changed and len(pieces) == 2 and pieces[0]["area_pixels"] > pieces[1]["area_pixels"], "pieces come biggest first"

    restored, _ = islands.edit_regions(run, "restore", start)
    assert [r["region_mask"] for r in restored] == start
    with open(meta_path) as f:
        assert [r["region_mask"] for r in json.load(f)["regions"]] == start, "islands.json must follow an undo: the build reads boxes from it"
    try:
        islands.edit_regions(run, "remove", start)
    except ValueError:
        pass
    else:
        raise AssertionError("removing every region should refuse")

    # Pieces: every blob of every region is clickable; assign moves the one under a point.
    labels, blobs = islands.region_blobs(run)
    assert labels.shape == (100, 200) and all(b["region"] in start for b in blobs), blobs
    for b in blobs:
        x, y = b["seed"]
        assert blobs[labels[y, x] - 1] is b, "a piece's seed lies inside it"
    island_seed = next(b["seed"] for b in blobs if b["region"] == start[2])
    moved, changed = islands.edit_regions(run, "assign", [start[0]], points=[island_seed])
    assert changed and len(moved) == 2, "the island's region empties into the wall and goes"
    assert moved[0]["was"] == start[0] and moved[1]["region_mask"] == start[1]
    grown = cv2.imread(os.path.join(run, moved[0]["region_mask"]), cv2.IMREAD_GRAYSCALE) > 127
    assert grown[island_seed[1], island_seed[0]] and grown.sum() >= (wall > 0).sum()
    fresh, changed = islands.edit_regions(run, "assign", [], points=[island_seed], color="#123456")
    assert changed and len(fresh) == 3 and fresh[2]["color"] == "#123456" and "was" not in fresh[2], "a new region at the end"
    same, changed = islands.edit_regions(run, "assign", [fresh[2]["region_mask"]], points=[island_seed])
    assert not changed, "a piece already in the target: nothing to do"
    # Freed by a remove, the island is colour on the map in no region: still a piece.
    cv2.imwrite(os.path.join(run, "quantized.webp"), np.dstack([np.maximum(np.maximum(wall, neighbour), island)] * 3))
    islands.edit_regions(run, "restore", start)
    islands.edit_regions(run, "remove", [start[2]])
    _, blobs = islands.region_blobs(run)
    grey = [b for b in blobs if b["region"] is None]
    assert len(grey) == 1, grey
    adopted, changed = islands.edit_regions(run, "assign", [], points=[grey[0]["seed"]], color="#abcdef")
    assert changed and adopted[-1]["color"] == "#abcdef", "a piece in no region becomes a new one"
    islands.edit_regions(run, "restore", start)

    # Paint: a brush stroke moves exactly its pixels, from any region or from black.
    stroke = np.zeros((100, 200), np.uint8)
    stroke[:, 95:105] = 255  # a band across the whole canvas
    painted, changed = islands.edit_regions(run, "paint", [start[1]], stroke=stroke)
    assert changed and painted[1]["was"] == start[1], painted
    target = cv2.imread(os.path.join(run, painted[1]["region_mask"]), cv2.IMREAD_GRAYSCALE) > 127
    assert target[:, 95:105].all(), "the target takes the whole band, black included"
    for r in painted:
        if r is not painted[1]:
            m = cv2.imread(os.path.join(run, r["region_mask"]), cv2.IMREAD_GRAYSCALE) > 127
            assert not m[:, 95:105].any(), f"{r['region_mask']} keeps painted pixels"
    _, changed = islands.edit_regions(run, "paint", [painted[1]["region_mask"]], stroke=stroke)
    assert not changed, "painting a region's own pixels changes nothing"
    small = stroke[::2, ::2].copy()  # a half-size stroke is scaled to the canvas
    newbie, changed = islands.edit_regions(run, "paint", [], stroke=small, color="#fedcba")
    assert changed and newbie[-1]["color"] == "#fedcba" and newbie[-1]["area_pixels"] >= 900, newbie[-1]
    islands.edit_regions(run, "restore", start)

    # A built pack comes back as a run that edits and rebuilds like a fresh one.
    from wzrd.pack import build_pack

    pack_dir = os.path.join(out_dir, "saved_pack")
    built = build_pack(run, pack_dir, projector_resolution=(200, 100), tags={"regions": {
        name: {"id": f"r{i}"} for i, name in enumerate(start)}})
    color_map = np.zeros((100, 200, 3), np.uint8)
    color_map[wall > 0] = (0, 0, 250)  # BGR: red
    map_path = os.path.join(out_dir, "saved_map.png")
    cv2.imwrite(map_path, color_map)
    back_dir = os.path.join(out_dir, "saved_run")
    back, ids = islands.regions_from_pack(pack_dir, built["regions"], back_dir, segmentation=map_path)
    assert ids == ["r0", "r1", "r2"], ids
    for entry, region, mask in zip(back, built["regions"], (wall, neighbour, island), strict=True):
        got = cv2.imread(os.path.join(back_dir, entry["region_mask"]), cv2.IMREAD_GRAYSCALE) > 127
        assert (got == (mask > 0)).mean() > 0.999, "the feather a build adds should threshold away"
        x0, y0, x1, y1 = region["source_box"]
        assert entry["source_box"] == {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}, "a saved region keeps its clip box"
    assert back[0]["color"] == "#fa0000", f"the colour comes from the map: {back[0]['color']}"
    assert back[1]["color"] == f"#{islands.PACK_FALLBACK_COLORS[1]}", "black under a mask falls back to the palette"
    merged_back, changed = islands.edit_regions(back_dir, "merge", [back[0]["region_mask"], back[2]["region_mask"]])
    assert changed and len(merged_back) == 2, "a saved run takes hand edits"
    # A build's tidy: only the current regions' files, renumbered, ids on them, still editable.
    compact_dir = os.path.join(out_dir, "compact_run")
    shutil.rmtree(compact_dir, ignore_errors=True)
    compact = islands.compact_run(back_dir, compact_dir, ["a", "b"], ["Wall", ""])
    assert [e["id"] for e in compact] == ["a", "b"] and compact[0]["label"] == "Wall" and "label" not in compact[1]
    assert len([f for f in os.listdir(compact_dir) if f.startswith("region_mask_")]) == 2, os.listdir(compact_dir)
    assert "retired" not in json.load(open(os.path.join(compact_dir, "islands.json")))
    _, changed = islands.edit_regions(compact_dir, "merge", [compact[0]["region_mask"], compact[1]["region_mask"]])
    assert changed, "a tidied run takes hand edits"

    # A rebuilt pack: the show's scene and design draft always follow it (the
    # maps are remade for it); a layer on an id it lost moves to the whole wall.
    import wzrd_mcp.server  # noqa: F401 -- tools.py can only be imported after it (circular)
    from wzrd_mcp import project
    from wzrd_mcp.tools import _repoint_scene

    env = _Env(WZRD_PROJECTS_ROOT=os.path.join(out_dir, "projects"))
    token = project.call_project.set("show")
    try:
        root = project.project_dir()
        (root / "packs" / "new").mkdir(parents=True, exist_ok=True)
        (root / ".wzrd").mkdir(exist_ok=True)
        # An old scene on disk, an old pack: both read, and the rewrite uses the new keys.
        scene = {"pack": "packs/old", "bindings": [{"id": "b", "select": {"id": "wall"}}]}
        for doc in (root / "scene.json", root / ".wzrd" / "design.scene.json"):
            doc.write_text(json.dumps(scene))
        pack_dir = root / "packs" / "new"

        assert _repoint_scene(pack_dir, {"layers": [{"id": "wall"}], "groups": []}) == []
        for doc in (root / "scene.json", root / ".wzrd" / "design.scene.json"):
            repointed = json.loads(doc.read_text())
            assert repointed["pack"] == "packs/new", f"{doc.name} should follow the new pack"
            assert "bindings" not in repointed and repointed["layers"] == [{"id": "b", "select": {"region": "wall"}}], repointed

        assert _repoint_scene(pack_dir, {"regions": [{"id": "tower"}], "groups": []}) == ["b"]
        for doc in (root / "scene.json", root / ".wzrd" / "design.scene.json"):
            repointed = json.loads(doc.read_text())
            assert repointed["pack"] == "packs/new" and repointed["layers"][0]["select"] == {"all": True, "merge": True}, repointed
    finally:
        project.call_project.reset(token)
        env.restore()


def test_pack():
    from wzrd import islands
    from wzrd.pack import build_pack
    from PIL import Image
    import json
    _require(TEST_SEGMAP, TEST_SEGMAP_PHOTO)
    # The folder keeps its old name: render-core/examples + perf scenes point at it.
    out_dir = _result_dir("layerpack")
    _copy_input(TEST_SEGMAP, out_dir)
    # Surface at the segmap's own size (1376x768, the Nano Banana canvas),
    # so masks land 1:1 on the photo they were drawn from.
    surface_path = os.path.join(out_dir, "surface_src.jpg")
    seg_size = Image.open(TEST_SEGMAP).size
    Image.open(TEST_SEGMAP_PHOTO).convert("RGB").resize(seg_size, Image.LANCZOS).save(surface_path, quality=92)
    # First produce some masks via the islands pipeline.
    regions_dir = os.path.join(out_dir, "regions")
    regions, _ = islands.extract_color_regions(TEST_SEGMAP, regions_dir)
    # The named[] mapping below is positional, so a change in how the test
    # segmap segments must fail loudly rather than silently misname regions.
    assert len(regions) == 4, f"expected 4 regions from the test segmap, got {len(regions)}"
    # Hand-author the tags file that names every region. These ids are what
    # the example scenes in `render-core/examples/` select on and what the
    # Tauri inspector shows an operator, so they are named after what the
    # region actually *is* in the test photo (a Moroccan kasbah wall) rather than
    # left to fall back to the islands mask stem
    # (`region_mask_003_color_fefd00` — unreadable in a layer list).
    #
    # `extract_color_regions` returns regions largest-area-first, and the
    # test segmap is fixed, so this positional mapping is stable:
    #   0 blue centre block · 1 green left tower · 2 yellow right wing
    #   3 red foreground base wall
    named = [
        ("main_facade", "Main facade", ["facade"], 2),
        ("left_tower", "Left tower", ["tower"], 3),
        ("right_wing", "Right wing", ["tower"], 4),
        ("base_wall", "Base wall", ["wall"], 5),
    ]
    tags = {
        "regions": {
            regions[i]["region_mask"]: {"id": lid, "label": label, "tags": tg, "z": z}
            for i, (lid, label, tg, z) in enumerate(named[: len(regions)])
        },
        "groups": [{"id": "towers", "members": ["left_tower", "right_wing"]}],
        "background": True,
    }
    tags_path = os.path.join(out_dir, "tags.json")
    with open(tags_path, "w") as f:
        json.dump(tags, f)
    pack_dir = os.path.join(out_dir, "pack")
    pack = build_pack(
        masks_dir=regions_dir,
        output_dir=pack_dir,
        surface=surface_path,
        surface_lit=surface_path,  # the perf gate's prepare-preview bakes the dark↔lit mix
        tags=tags_path,
        feather_px=1,
        include_background=True,
    )
    assert pack["version"] == 1
    assert pack["surface"] == "surface.png"
    assert os.path.isfile(os.path.join(pack_dir, "pack.json"))
    assert os.path.isfile(os.path.join(pack_dir, "surface.png"))
    assert "layers" not in pack and "layer_count" not in pack
    assert pack["region_count"] == len(pack["regions"]) == 5
    assert json.load(open(os.path.join(pack_dir, "pack.json"))) == pack
    assert any(region["id"] == "main_facade" for region in pack["regions"]), \
        "tags mapping did not apply"
    assert any(region["id"] == "background" for region in pack["regions"]), \
        "background slice missing"
    for region in pack["regions"]:
        mask_path = os.path.join(pack_dir, region["mask"])
        assert os.path.isfile(mask_path), f"mask missing: {mask_path}"
    assert any(g["id"] == "towers" for g in pack["groups"]), \
        "towers group not emitted"
    assert {"id": "tower", "members": ["left_tower", "right_wing"]} in pack["groups"], \
        "a region's tags should come out as a group"
    # The surface-reads bench fixture: a synthetic depth map in the pack, and its
    # conditioning maps where render-core/perf/scenes/surface/ scenes look for them.
    w, h = pack["projector_resolution"]
    Image.fromarray(_fixture_depth(w, h)).save(os.path.join(pack_dir, "depth.png"))
    from wzrd import conditioning
    cond_out = os.path.join("render-core", "perf", "scenes", "surface", conditioning.FOLDER)
    written = conditioning.refresh(pack_dir, cond_out)
    # The fixture has a depth map and no relief map (wzrd.depth_tune): every map but that one.
    assert set(written) == set(conditioning.MAPS) - {"depth_relief"}, sorted(set(conditioning.MAPS) - set(written))
    index = json.load(open(os.path.join(cond_out, conditioning.INDEX)))
    assert index["maps"] == list(written), index


def _fixture_depth(w, h):
    """A synthetic 16-bit depth map (near = bright): a smooth vertical ramp, two
    rounded bumps, a band of sky (0) along the top. Deterministic, so the bench
    fixture is the same on every machine."""
    import numpy as np
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / w, y / h
    d = 0.25 + 0.55 * v
    for cx, cy, r, amp in ((0.3, 0.55, 0.12, 0.15), (0.72, 0.7, 0.18, 0.1)):
        d += amp * np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (2 * r * r))
    d[v < 0.08] = 0  # sky
    return (np.clip(d, 0, 1) * 65535).astype(np.uint16)


def test_conditioning():
    """The catalog matches the functions; refresh writes the index; every map of a
    pack at its canvas; depth maps skipped without a depth map, made with one (a
    synthetic ramp with a strip of sky)."""
    import json
    import numpy as np
    from PIL import Image
    from wzrd import conditioning

    # The catalog is the only list: every live id has a function and back, indices 0..n-1.
    indices = [e["index"] for e in conditioning.CATALOG]
    assert sorted(indices) == list(range(len(indices))), f"catalog indices not unique + contiguous: {indices}"
    assert all(set(e) <= {"id", "index", "what", "retired", "source"} for e in conditioning.CATALOG)
    assert all(e.get("source") in (None, "show") for e in conditioning.CATALOG)
    # Skill `shader-craft` says how a shader reads each map (its surface reference):
    # one row per live catalog map.
    def map_rows(doc):
        from pathlib import Path
        text = (Path(__file__).parent / "wzrd_mcp" / "skills" / doc).read_text()
        return [ln for ln in text.splitlines() if ln.startswith("| `") and "`" in ln[3:] and ln.split("`")[1] in {e["id"] for e in conditioning.CATALOG}]
    rows = map_rows("shader-craft/references/surface.md")
    live = [e["id"] for e in conditioning.CATALOG if not e.get("retired") and e.get("source") != "show"]
    assert sorted(r.split("`")[1] for r in rows) == sorted(live), f"map table rows vs catalog: {[r.split('`')[1] for r in rows]} vs {live}"
    live = [e["id"] for e in sorted(conditioning.CATALOG, key=lambda e: e["index"]) if not e.get("retired") and e.get("source") != "show"]
    assert not set(live) - set(conditioning._FUNCTIONS), f"catalog ids without a function: {set(live) - set(conditioning._FUNCTIONS)}"
    assert not set(conditioning._FUNCTIONS) - set(live), f"functions not in the catalog: {set(conditioning._FUNCTIONS) - set(live)}"
    assert list(conditioning.MAPS) == live

    pack_dir = os.path.join(RESULTS_ROOT, "layerpack", "pack")
    if not os.path.isfile(os.path.join(pack_dir, "pack.json")):
        test_pack()
    size = Image.open(os.path.join(pack_dir, "surface.png")).size
    out = _result_dir("conditioning")
    # refresh writes the index last: exactly the maps written, and the pack it was made from.
    show = os.path.join(out, "show")
    refreshed = conditioning.refresh(pack_dir, os.path.join(show, conditioning.FOLDER))
    index = json.load(open(os.path.join(show, conditioning.FOLDER, conditioning.INDEX)))
    assert index["maps"] == list(refreshed), (index, list(refreshed))
    assert all(os.path.isfile(p) for p in refreshed.values())
    assert os.path.samefile(os.path.join(show, index["pack"]), pack_dir), index["pack"]
    assert "\\" not in index["pack"]
    # Without a depth map the pack makes no depth maps (a missing path stands in for
    # the depth.png the bench fixture puts in the pack).
    written = conditioning.write_maps(pack_dir, out, depth=os.path.join(out, "no_depth.png"))
    depth_maps = {"surface_mask", "depth_normals", "depth_contours"}
    assert set(written) == set(conditioning.MAPS) - depth_maps - {"depth_relief"}, sorted(written)
    for mid, path in written.items():
        assert Image.open(path).size == size, f"{mid} is not at the canvas size"
    w, h = size
    ramp = np.tile(np.linspace(0.2, 1.0, h, dtype=np.float32)[:, None], (1, w))
    ramp[: h // 8] = 0  # a strip of sky
    depth = os.path.join(out, "depth_in.png")
    Image.fromarray((ramp * 65535).astype(np.uint16)).save(depth)
    with_depth = conditioning.write_maps(pack_dir, out, depth_maps, depth=depth)
    assert set(with_depth) == depth_maps
    mask = np.array(Image.open(with_depth["surface_mask"]))
    assert mask[: h // 10].max() == 0 and mask[h // 2:].min() == 255, "sky strip not masked out"
    flat = os.path.join(out, "depth_flat.png")
    Image.fromarray(np.full((h, w), 40000, np.uint16)).save(flat)
    assert "surface_mask" not in conditioning.write_maps(pack_dir, out, ["surface_mask"], depth=flat), \
        "an all-white surface_mask (no sky) should be skipped"

    # Growth maps (arrival times, white = first, 0 = never lit).
    import shutil
    growth_ids = ["growth_regions", "growth_wall", "growth_rise"]
    s = conditioning.Surface(pack_dir)
    covered = s.covered
    first = conditioning.write_maps(pack_dir, os.path.join(out, "g1"), growth_ids)
    again = conditioning.write_maps(pack_dir, os.path.join(out, "g2"), growth_ids)
    for mid in growth_ids:
        a, b = np.array(Image.open(first[mid])), np.array(Image.open(again[mid]))
        assert np.array_equal(a, b), f"{mid}: remaking the maps is not byte-identical"
        assert a.ndim == 2 or (a[..., 0] == a[..., 1]).all(), f"{mid} is not greyscale"
        g = a if a.ndim == 2 else a[..., 0]
        assert not (g[~covered] > 0).any(), f"{mid} lights pixels outside Surface.covered"
        assert g.max() == 255 and (g[covered] > 0).mean() > 0.95, f"{mid}: reached {(g[covered] > 0).mean():.0%} of the wall"
    # growth_regions never crosses a region border: each region starts (255) inside itself.
    g = np.array(Image.open(first["growth_regions"]))
    lab = conditioning._label_map(s)
    for i in range(1, lab.max() + 1):
        if (lab == i).sum() > 200:
            assert g[lab == i].max() == 255, f"region {i} has no first-lit pixel of its own"
    # A pack without regions: the shared-clock maps on the full frame, no growth_regions.
    bare = os.path.join(out, "bare_pack")
    shutil.rmtree(bare, ignore_errors=True)
    os.makedirs(bare)
    manifest = json.load(open(os.path.join(pack_dir, "pack.json")))
    for f in ("surface.png", "surface_lit.png"):
        shutil.copy(os.path.join(pack_dir, f), bare)
    manifest["regions"] = []
    json.dump(manifest, open(os.path.join(bare, "pack.json"), "w"))
    bare_maps = conditioning.write_maps(bare, os.path.join(out, "g3"), growth_ids)
    assert set(bare_maps) == {"growth_wall", "growth_rise"}, sorted(bare_maps)

    # A show's own maps: set_show_maps fills the slots, refresh lists them with their labels,
    # keeps them across a remake, drops the skipped computed maps, and ignores a slot PNG
    # at the wrong size.
    sm_show = os.path.join(out, "own_show")
    shutil.rmtree(sm_show, ignore_errors=True)
    shutil.copytree(pack_dir, os.path.join(sm_show, "packs", "p"))
    json.dump({"pack": "packs/p"}, open(os.path.join(sm_show, "scene.json"), "w"))
    ramp8 = os.path.join(out, "own_ramp.png")
    Image.fromarray(np.tile(np.linspace(255, 1, w).astype(np.uint8), (h, 1))).save(ramp8)
    slots = conditioning.SHOW_SLOTS
    assert len(slots) >= 2 and all(s not in conditioning.MAPS for s in slots)
    got = conditioning.set_show_maps(sm_show, [{"png": ramp8, "label": "Left to right"}, {"png": ramp8, "label": "Again"}],
                                     skip=growth_ids)
    folder = os.path.join(sm_show, conditioning.FOLDER)
    idx = json.load(open(os.path.join(folder, conditioning.INDEX)))
    assert idx["maps"][-2:] == slots[:2] and idx["labels"] == {slots[0]: "Left to right", slots[1]: "Again"}, idx
    assert not set(growth_ids) & set(idx["maps"]) and not any(os.path.exists(os.path.join(folder, f"{g}.png")) for g in growth_ids)
    assert list(got) == idx["maps"]
    conditioning.set_show_maps(sm_show, [{"png": ramp8, "label": "Only one"}])  # fewer: the old slot 2 goes
    assert not os.path.exists(os.path.join(folder, f"{slots[1]}.png"))
    again_idx = conditioning.refresh(os.path.join(sm_show, "packs", "p"), folder)
    assert slots[0] in again_idx and set(growth_ids) <= set(again_idx), "no skip now: the computed growth maps are back"
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(os.path.join(folder, f"{slots[0]}.png"))
    assert slots[0] not in conditioning.refresh(os.path.join(sm_show, "packs", "p"), folder), "a slot PNG at the wrong size listed"


def test_growth():
    """wzrd.growth's contract on a toy domain, and the `growth_mask` tool on a tiny
    synthetic show: every output writes, territories carry seeds + 1 greys in seed
    order, region= cuts to region_inputs' box, the loop is seconds × fps frames and
    starts and ends black."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image, ImageDraw
    from wzrd import growth
    from wzrd_mcp import hub, library, provenance
    from wzrd_mcp.server import mcp

    # The module: barriers keep two halves apart, unreachable = inf / -1, equalise is 0..1.
    dom = np.ones((40, 60), bool)
    dom[:, 29:31] = False  # a wall: the right half has no seed
    T, src = growth.arrival(dom, [(20, 5)], np.ones(dom.shape, np.float32))
    assert np.isinf(T[:, 40:]).all() and (src[:, 40:] == -1).all() and (src[:, :29] == 0).all()
    lab = np.zeros(dom.shape, int); lab[:, 30:] = 1
    T2, src2 = growth.arrival(np.ones(dom.shape, bool), [(20, 5), (20, 50)], np.ones(dom.shape, np.float32), barriers=lab)
    assert (src2[:, :30] == 0).all() and (src2[:, 30:] == 1).all(), "a barrier was crossed"
    t = growth.equalise(T)
    assert np.nanmin(t) == 0 and np.nanmax(t) == 1 and np.isnan(t[:, 40:]).all()
    enc = growth.encode(t)
    assert enc[20, 5] == 255 and (enc[:, 40:] == 0).all() and enc[:, :29].min() == 1
    assert np.allclose(growth.decode(enc)[:, :29], t[:, :29], atol=1 / 254)
    Td, srcd = growth.arrival(np.ones(dom.shape, bool), [(20, 5), (20, 50)], np.ones(dom.shape, np.float32), delays=[0, 1000])
    assert (srcd == 0).all(), "a seed delayed past the whole fill should claim nothing"
    sp = growth.seeds_spread(np.ones((50, 50), bool), 1, rng=np.random.default_rng(0))
    assert abs(sp[0][0] - 25) <= 2 and abs(sp[0][1] - 25) <= 2, f"spread seed on the border: {sp}"
    fr = list(growth.frames(t, seconds=2, fps=8))
    assert len(fr) == 16 and fr[0].max() == 0 and fr[-1].max() == 0 and max(f.max() for f in fr) == 255
    # Asymmetric holds: fill 24 %, full 50 %, clear 24 % in the order it grew, a short black rest.
    tf = growth.equalise(T2)  # reaches every pixel
    fa = list(growth.frames(tf, seconds=10, fps=10, hold_full=0.5, hold_empty=0.02))
    n_full = sum(int(f.min() == 255) for f in fa)
    assert len(fa) == 100 and fa[0].max() == 0 and fa[-1].max() == 0 and 48 <= n_full <= 51, n_full
    wipe = fa[86]  # mid-clear: the first pixels lit are the first dark
    assert wipe[tf < 0.3].max() == 0 and wipe[tf > 0.8].min() == 255
    try:
        next(growth.frames(tf, seconds=1, fps=8, hold_full=0.6, hold_empty=0.4))
        raise AssertionError("holds over MAX_HOLDS should refuse")
    except ValueError:
        pass
    assert growth.territory_greys(3) == [85, 170, 255]

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_growth_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    show, canvas = "growth-t", (1376, 768)
    masks = {}
    for name, box in (("a", (100, 100, 699, 599)), ("b", (800, 200, 1199, 499))):
        im = Image.new("L", canvas)
        ImageDraw.Draw(im).rectangle(box, fill=255)
        masks[name] = tmp / f"{name}.png"
        im.save(masks[name])
    surface = tmp / "surface.png"
    Image.new("RGB", canvas, "white").save(surface)

    def frames_of(path):
        cap, out = cv2.VideoCapture(path), []
        while True:
            ok, f = cap.read()
            if not ok:
                return np.stack(out)
            out.append(f[..., 1])

    async def run():
        async with Client(mcp) as c:
            await hub.run_tool("set_project", {"name": show, "canvas": "16:9"})
            library.set_selection({"project": show})
            await hub.run_tool("build_pack", {"masks": [str(masks["a"]), str(masks["b"])], "mask_ids": ["a", "b"],
                                              "surface_image": str(surface), "feather_px": 0, "project": show})

            async def call(args):
                return json.loads((await c.call_tool("growth_mask", args)).content[0].text)

            m = await call({"seconds": 2, "fps": 8, "seed": 3})
            v = frames_of(m["video"])
            assert len(v) == m["frames"] == 16 and v[0].max() < 8 and v[-1].max() < 8, (len(v), v[0].max(), v[-1].max())
            assert v.max() > 240 and m["coverage"] == 1.0 and m["seed"] == 3, m
            assert Path(m["arrival"]).is_file() and cv2.imread(m["arrival"], cv2.IMREAD_UNCHANGED).dtype == np.uint16
            again = await call({"seconds": 2, "fps": 8, "seed": 3})
            assert np.array_equal(frames_of(again["video"]), v), "the same seed remakes the same mask"

            terr = await call({"output": "territories", "seeds": [[0.2, 0.3], [0.45, 0.6], [0.7, 0.45]], "seconds": 2, "fps": 8, "seed": 1})
            assert terr["styles_needed"] == 4 and Path(terr["mask"]).is_file(), terr
            tv = frames_of(terr["video"])
            held = tv[int(0.45 * len(tv))]  # inside the hold: everything reachable is claimed
            levels = [0, 85, 170, 255]
            near = np.abs(held[..., None].astype(int) - np.array(levels)).min(-1) <= 6
            assert near.mean() > 0.99, f"territories hold other greys: {np.unique(held)}"
            for (u, vv), grey in zip(terr["seeds"], levels[1:]):
                px = held[int(vv * canvas[1]), int(u * canvas[0])]
                assert abs(int(px) - grey) <= 6, f"seed at {(u, vv)} is grey {px}, wanted {grey}"
            asym = frames_of((await call({"seconds": 5, "fps": 8, "hold_full": 0.5, "hold_empty": 0.05, "seed": 3}))["video"])
            means = asym.reshape(len(asym), -1).mean(axis=1)  # the domain is the two lit regions, not the frame
            n_full = int((means >= means.max() - 1.0).sum())
            assert len(asym) == 40 and asym[-1].max() < 8 and 19 <= n_full <= 21, (len(asym), n_full)
            # order=: a ready growth map is the order (left first here), no solve.
            ramp = tmp / "order.png"
            Image.fromarray(np.tile(np.linspace(255, 1, canvas[0]).astype(np.uint8), (canvas[1], 1))).save(ramp)
            ov = frames_of((await call({"order": str(ramp), "seconds": 2, "fps": 8}))["video"])
            mid = ov[4]  # mid-fill: the left lit, the right still dark
            assert mid[:, :200].min() > 200 and mid[:, -200:].max() < 30, (mid[:, :200].min(), mid[:, -200:].max())
            fr = await call({"output": "front", "seconds": 2, "fps": 8})
            assert Path(fr["video"]).is_file() and Path(fr["mask"]).is_file()

            reg = await call({"region": "b", "seconds": 1, "fps": 8})
            box = provenance.region_inputs("b")["source_box"]
            rv = frames_of(reg["video"])
            assert reg["source_box"] == box and rv.shape[1:] == ((box[3] - box[1]) // 2 * 2, (box[2] - box[0]) // 2 * 2), (rv.shape, box)
            assert library.render(reg["video"])["record"]["tool"] == "growth_mask"

            for bad, needle in (({"output": "territories", "seeds": 6}, "at most 5"),
                                ({"output": "territories", "start": "bottom", "seeds": 2}, "column"),
                                ({"seeds": [[2.0, 2.0]]}, "inside the domain"),
                                ({"hold_full": 0.8, "hold_empty": 0.2}, "together at most"),
                                ({"order": "x.png", "output": "territories"}, "need seeds")):
                try:
                    await call(bad)
                    raise AssertionError(f"accepted {bad}")
                except ToolError as e:
                    assert needle in str(e), (bad, str(e))

    try:
        asyncio.run(run())
    finally:
        env.restore()


def _walker_sheet(n=4, gap=True):
    """A synthetic walk-cycle sheet: n coloured figures (body + a sideways arm that
    moves frame to frame) on black, with or without black gaps between them."""
    import numpy as np
    cell = 120 if gap else 80
    sheet = np.zeros((200, cell * n, 3), np.uint8)
    for k in range(n):
        x0 = k * cell + (20 if gap else 0)
        sheet[40:190, x0 + 20:x0 + 60] = (230, 200, 40)          # body
        sheet[60:70, x0 + 60:x0 + 70 + 6 * k] = (220, 60, 50)     # an arm that swings
        sheet[100:110, x0 + 30:x0 + 50] = 0                       # a black outline inside the body
    return sheet


def test_drawings():
    """scripts/drawings.py: every drawing sent in always has a place in the counts, and a run cut off at any step picks
    up where it was: no paid image bought twice, no film sent twice, none forgotten."""
    import json
    import shutil
    import sys
    import tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image
    sys.path.insert(0, "scripts")
    import drawings as dr

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_drawings_")).resolve()
    folder = tmp / "show" / "gig" / "drawings"
    (tmp / "show" / "print").mkdir(parents=True)
    (tmp / "show" / "print" / "sheets.json").write_text(json.dumps({"layout": {}, "canvas": [320, 176], "pages": []}))
    for id in ("A", "B", "no_sheet", "broken"):
        (folder / id).mkdir(parents=True)
        Image.fromarray(np.full((300, 500, 3), 200, np.uint8)).save(folder / id / "photo.jpg")
    (folder / "broken" / "photo.jpg").write_bytes(b"not a photo")

    box, cut = {}, []  # the GPU box: id -> result (None while waiting); `cut`: where the line drops next
    fakes = {"state": lambda: ([{"id": i} for i in box], {}), "queue": lambda p: queue(p), "start": lambda: None, "pull": lambda *a: None}
    real, bought = {k: getattr(dr.h3, k) for k in fakes} | {"hub": dr.hub, "page": dr.page}, []

    def queue(path):
        id = json.loads(Path(path).read_text())[0]["id"]
        assert id not in box, "sent twice"
        if cut == ["before"]:
            raise ConnectionError(cut.pop())
        box[id] = None
        if cut == ["after"]:
            raise ConnectionError(cut.pop())

    def hub(path, body=None):
        if body:
            bought.append(f"j{len(bought)}")
            return {"jobs": [{"job": bought[-1]}]}
        if cut == ["paid"]:
            raise ConnectionError(cut.pop())
        shutil.copy(folder / "A" / "scan.light.png", tmp / "full.png")
        return {"jobs": [{"job": j, "status": "done", "outputs": [str(tmp / "full.png")], "est_usd": 0.03} for j in bought]}

    def run(cmd, *args, drops=None):
        cut[:] = [drops] if drops else []
        try:
            dr.CMD[cmd](dr.Box(folder), *args)
        except ConnectionError:
            assert drops
        assert not cut, f"{cmd} never reached {drops}"
        return {d.id: d.phase()[0] for d in dr.Box(folder).all}

    def score(**labels):
        (folder / "_review" / "labels.json").write_text(json.dumps({"labels": {f"gig_kid_{k}": v for k, v in labels.items()}}))

    for name, fake in fakes.items():
        setattr(dr.h3, name, fake)
    dr.hub, dr.page = hub, lambda box: None
    try:
        at = run("prepare")
        assert set(at) == {"A", "B", "no_sheet", "broken"} and set(at.values()) == {"to square by hand"}, at
        for id in ("A", "B"):
            at = run("prepare", id, "0.1,0.1", "0.9,0.1", "0.9,0.9", "0.1,0.9")
            (folder / id / "plan.json").write_text(json.dumps({"keyframes": [{"name": "scan"}, {"name": "full", "prompt": "p"}],
                                                               "prompts": ["it happens"], "seconds": [8], "sound": "a splash"}))
        assert at["A"] == at["B"] == "to make" and (folder / "A" / "gig_kid_A_fallback.mp4").exists(), at
        run("keys", "A", drops="paid")
        run("keys", "A")
        run("keys", "B")
        assert len(bought) == 2, "the image paid for before the cut is found again"
        run("queue", "A", drops="before")
        run("queue", "B", drops="after")
        at = run("pull")  # what a new run starts with: it sends what never arrived
        assert list(box) == ["gig_kid_B_1", "gig_kid_A_1"] and at["A"] == at["B"] == "rendering", (box, at)

        for id in box:
            (folder / "_review" / f"{id}.mp4").touch()
        score(A_1={"score": 4}, B_1={"score": 4, "note": "slower"})
        assert (at := run("status"))["A"] == "approved" and at["B"] == "to redo", at
        assert run("queue", "A", "B")["B"] == "rendering" and list(box)[2:] == ["gig_kid_B_2"], "only what is to be redone"
        (folder / "_review" / "gig_kid_B_2.mp4").touch()
        score(A_1={"score": 1}, B_1={"score": 4, "note": "slower"}, B_2={"score": 1})
        b = next(d for d in dr.Box(folder).all if d.id == "B")
        assert b.phase()[0] == "approved" and b.best().stem == "gig_kid_B_1", "two tries: the one he liked with a wish"
        run("queue", "A")
        assert run("redo", "A", "worse")["A"] == "fallback"
        assert run("flag", "A", "rude")["A"] == "ask Xander (flagged)"
        score(A_flag={"score": 1})
        assert run("status")["A"] == "left out"
    finally:
        dr.hub, dr.page = real.pop("hub"), real.pop("page")
        for name, fn in real.items():
            setattr(dr.h3, name, fn)
        shutil.rmtree(tmp)


def test_sheets():
    """wzrd.sheets: a phone photo of a drawn-on sheet (perspective, uneven warm light, blur,
    noise, JPEG, shot upside down, flat and bowed 5 mm) squares back onto the canvas: a
    stroke lands within 3 px of where it was drawn, the printed lines drop out of the strokes while a black stroke
    over them turns to white light, and a photo with no sheet in it is refused. Also shot 45 degrees askew with a corner
    covered (came out turned a quarter, or refused), and a pencil line far too pale for the plain threshold. A soft
    brown patch on the paper (damp, or lamplight in a shadow) gives no light; a pale felt-tip fill does. And in bluish
    light, where the black print is photographed dark blue (came out as a blue outline of the house)."""
    import json
    import tempfile
    from dataclasses import asdict
    from pathlib import Path
    import cv2
    import numpy as np
    from PIL import Image
    from wzrd import sheets

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_sheets_"))
    canvas, lay = (640, 360), sheets.Layout()
    x0, y0, bw, _ = lay.box(canvas)
    S = bw * sheets._MM / canvas[0]  # page px per canvas px
    art = np.full((round(canvas[1] * S), round(canvas[0] * S)), 255, np.uint8)
    cv2.rectangle(art, (round(200 * S), round(100 * S)), (round(440 * S), round(260 * S)), 0, round(2 * S))  # the "building"
    page = sheets._page(Image.fromarray(art), lay, canvas, S, None, None, "Teken!", "prompt", "footer")
    (tmp / "print").mkdir()
    page.save(tmp / "print" / "1_test.png")
    (tmp / "print" / "sheets.json").write_text(json.dumps({"layout": asdict(lay), "canvas": list(canvas), "pages": ["1_test.png"]}))

    drawn = np.array(page.convert("RGB"))
    to_page = lambda x, y: (round(x0 * sheets._MM + x * S), round(y0 * sheets._MM + y * S))
    cv2.circle(drawn, to_page(120, 90), round(30 * S), (230, 40, 40), -1)            # a red sun
    cv2.line(drawn, to_page(150, 180), to_page(520, 200), (20, 20, 20), round(5 * S))  # black marker across the printed line
    cv2.line(drawn, to_page(470, 290), to_page(620, 335), (70, 70, 150), max(1, round(0.8 * S)), cv2.LINE_AA)  # thin ballpoint
    cv2.line(drawn, to_page(230, 330), to_page(420, 310), (226, 226, 226), round(1.2 * S), cv2.LINE_AA)  # faint pencil
    cv2.rectangle(drawn, to_page(480, 50), to_page(520, 90), (60, 62, 120), -1)  # ballpoint scribbled dense
    cv2.rectangle(drawn, to_page(545, 50), to_page(585, 90), (50, 90, 215), -1)  # blue crayon
    cv2.rectangle(drawn, to_page(20, 200), to_page(80, 250), (250, 190, 205), -1)  # pale pink felt-tip
    patch = cv2.GaussianBlur(cv2.ellipse(np.zeros(drawn.shape[:2], np.float32), (to_page(330, 215), (round(170 * S), round(70 * S)), 20), 1, -1), (0, 0), 6 * S)
    drawn = (drawn * (1 - patch[..., None] * np.float32([0.2, 0.31, 0.42]))).astype(np.uint8)

    def shoot(bend_mm, name, askew=False, cast=0.0):
        h, w = drawn.shape[:2]
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        bent = cv2.remap(drawn, xx + 0.5 * bend_mm * sheets._MM * np.sin(np.pi * yy / h),
                         yy + bend_mm * sheets._MM * np.sin(np.pi * xx / w), cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        W, H = int(w * 1.35), int(h * 1.45)
        quad = np.float32([[W * 0.16, H * 0.1], [W * 0.9, H * 0.14], [W * 0.84, H * 0.92], [W * 0.1, H * 0.85]])
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
        shot = cv2.warpPerspective(bent, M, (W, H), dst=np.full((H, W, 3), (120, 95, 70), np.uint8), borderMode=cv2.BORDER_TRANSPARENT)
        yy, xx = np.mgrid[:H, :W]
        shot = shot * (0.55 + 0.45 * xx / W)[..., None] * np.float32([1, 0.93, 0.8])
        shot = shot + (255 - shot) * np.float32([0, 0.55, 1]) * cast  # bluish light: black print comes out dark blue
        shot = cv2.GaussianBlur(shot.astype(np.float32), (0, 0), 1.6) + np.random.default_rng(0).normal(0, 6, shot.shape)
        shot = np.clip(shot, 0, 255).astype(np.uint8)[::-1, ::-1]  # upside down
        if askew:
            tl = M @ [8 * sheets._MM, 24 * sheets._MM, 1]  # a thumb over the top-left square
            shot = shot.copy()
            cv2.circle(shot, (W - int(tl[0] / tl[2]), H - int(tl[1] / tl[2])), W // 16, (190, 150, 125), -1)
            m = cv2.getRotationMatrix2D((W / 2, H / 2), 45, 0.7)
            shot = cv2.warpAffine(shot, m, (W, H), borderValue=(120, 95, 70))
        shot = cv2.resize(shot, None, fx=1920 / max(shot.shape[:2]), fy=1920 / max(shot.shape[:2]), interpolation=cv2.INTER_AREA)
        Image.fromarray(shot).save(tmp / f"{name}.jpg", quality=80)
        return sheets.rectify_drawing(tmp / f"{name}.jpg", tmp, None, tmp / "out" / name)

    printed = np.zeros(canvas[::-1], np.uint8)
    cv2.rectangle(printed, (200, 100), (440, 260), 1, 2)
    away = cv2.dilate(cv2.line(np.zeros_like(printed), (150, 180), (520, 200), 1, 5), np.ones((15, 15), np.uint8)) == 0
    for bend, askew, cast in ((0, False, 0), (5, False, 0), (0, True, 0), (0, False, 0.35)):
        res = shoot(bend, f"bend{bend}{askew}{cast}", askew, cast)
        assert res["page"] == "1_test" and res["fit"] > 0.75 and not res["warnings"], res
        rgba = np.array(Image.open(res["strokes"]))
        alpha = rgba[..., 3] / 255.0
        red = (alpha > 0.5) & (rgba[..., 0] > 150) & (rgba[..., 1] < 120)
        cy, cx = np.argwhere(red).mean(0)
        assert abs(cx - 120) < 3 and abs(cy - 90) < 3, f"bent {bend} mm: the sun moved to {cx:.1f}, {cy:.1f}"
        assert alpha[(printed > 0) & away].mean() < 0.05, f"bent {bend} mm: the printed lines must not count as drawn"
        light = np.array(Image.open(res["light"])).astype(float)
        on_line = light[cv2.line(np.zeros_like(printed), (300, 190), (360, 193), 1, 1) > 0]
        assert on_line.min(1).mean() > 150, "a black stroke becomes white light"
        assert light[210:250, 270:400].max(-1).mean() < 5, "a soft patch on the paper is not drawn"
        assert (light[208:242, 28:72].max(-1) > 200).mean() > 0.95, "a pale felt-tip fill is drawn"
        assert light[55:85, 485:515].min(-1).mean() > 235, "dense blue ballpoint becomes white light"
        assert np.ptp(light[55:85, 550:580], -1).mean() > 100, "blue crayon stays blue"
        pencil = np.mean([light[round(330 - 20 * t) - 2: round(330 - 20 * t) + 3, round(230 + 190 * t)].max() > 100 for t in np.linspace(0.05, 0.95, 40)])
        assert pencil > 0.9, f"bent {bend} mm, askew {askew}: a faint pencil line must light up ({pencil:.0%} lit)"
        pen = [light[round(290 + 45 * t), round(470 + 150 * t)].max() for t in np.linspace(0.05, 0.95, 40)]
        lit = max(np.mean([light[round(290 + 45 * t) + dy, round(470 + 150 * t)].max() > 100 for t in np.linspace(0.05, 0.95, 40)])
                  for dy in (-1, 0, 1))
        assert lit > 0.9, f"bent {bend} mm: a thin pen line must light up whole, not dashed ({lit:.0%} lit, {np.round(pen[:8])})"

    Image.fromarray(np.full((900, 1600, 3), 128, np.uint8)).save(tmp / "wall.jpg")
    try:
        sheets.rectify_drawing(tmp / "wall.jpg", tmp, None, tmp / "out" / "wall")
        raise AssertionError("a photo with no sheet must be refused")
    except ValueError as e:
        assert "corner squares" in str(e)
    print("  sheets: squared within 3 px (upside down, bowed, 45 degrees askew with a corner covered), printed lines out, black ink lit, thin pen and faint pencil whole, non-sheet refused")


def test_depth_tune():
    """Depth tuning on a synthetic tilted wall with a ledge, a recess, a foreground blob and a far
    strip: the range cuts both (foreground flattened into the wall, background no surface),
    Flatten takes the tilt out, relief is signed, and `apply` writes 16-bit maps the saved dials
    reproduce (a new crop's range starts open)."""
    import json
    import cv2
    import numpy as np
    from wzrd import depth_tune as dt

    h, w = 180, 320
    yy, xx = np.mgrid[0:h, 0:w]
    wall = 0.35 + 0.25 * xx / w                     # tilted: nearer on the right
    base = wall.copy()
    base[60:66, 40:200] += 0.02                     # a ledge, proud
    base[110:116, 40:200] -= 0.02                   # a joint, recessed
    blob = (yy - 90) ** 2 + (xx - 260) ** 2 < 25 ** 2
    base[blob] = wall[blob] + 0.3                   # a tree in front
    base[:, :24] = wall[:, :24] - 0.25              # the street behind
    base[:12] = 0                                   # sky
    base = np.clip(base, 0, 1).astype(np.float32)

    t = dt.Tuner(base)
    cut = {"near": 0.15, "far": -0.12, "flatten": 1.0, "smooth": 0.0}
    m = t.maps(cut)
    assert m["near"][blob].all() and m["far"][20:, :20].all() and not m["near"][100, 100]
    assert (m["depth"][:10] == 0).all() and (m["depth"][20:, :20] == 0).all(), "sky and cut background are no surface"
    flat = m["depth"][140:170, 60:230]
    assert flat.min() > 0 and float(np.ptp(flat)) < 0.05, f"flattened wall still tilts: {np.ptp(flat)}"
    assert abs(float(m["depth"][90, 260]) - float(m["depth"][90, 215])) < 0.05, "cut foreground should sit at the wall"
    assert float(np.ptp(t.maps({**cut, "flatten": 0.0})["depth"][150, 60:230])) > 0.3, "flatten 0 keeps the tilt"
    r = m["relief"]
    assert r[63, 120] > 0.5 and r[113, 120] < -0.5 and abs(r[150, 120]) < 0.1 and r[90, 260] == 0, \
        (r[63, 120], r[113, 120], r[150, 120], r[90, 260])

    show = _result_dir("depth_tune")
    model = os.path.join(show, "run1_depth.png")
    cv2.imwrite(model, np.round(base * 65535).astype(np.uint16))
    res = dt.apply(show, model, cut)
    relief = cv2.imread(res["relief"], cv2.IMREAD_UNCHANGED)
    assert relief.dtype == np.uint16 and relief[90, 260] == 32768 and relief[63, 120] > 49000
    assert cv2.imread(res["depth"], cv2.IMREAD_UNCHANGED).dtype == np.uint16
    saved = dt.saved_dials(show, model)
    assert saved["near"] == 0.15 and saved["smooth"] == 0.0
    again = dt.saved_dials(show, os.path.join(show, "run2_depth.png"))
    assert again["near"] is None and again["far"] is None and again["smooth"] == 0.0, "a new crop's range starts open"
    try:
        dt.apply(show, res["depth"])
        raise AssertionError("tuned a tuned map")
    except ValueError:
        pass


def test_walker():
    """wzrd.walker: the sheet cutter (count, shared baseline, equal columns for touching
    figures, a wrong count refused), solid occluders hide while depth blips don't, a walk
    behind a block hides then reappears with no frame-to-frame flicker on open wall,
    cling turns the character round an arc, an outline goes the way `via` asks; and the
    `walk_character` tool on a tiny synthetic show."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image
    from wzrd import walker
    from wzrd_mcp import hub, library
    from wzrd_mcp.server import mcp

    fr = walker.cut_sheet(_walker_sheet())
    assert len(fr) == 4 and len({f.shape for f in fr}) == 1, [f.shape for f in fr]
    assert all(f[-1, :, 3].max() > 0.5 for f in fr), "feet must sit on the bottom row"
    assert all(f[105, :, 3].max() > 0.5 for f in fr), "a black outline inside the figure is part of it"
    cx = [float(np.nonzero(f[150, :, 3] > 0.5)[0].mean()) for f in fr]
    assert max(cx) - min(cx) <= 1.5, f"the body jitters between frames: {cx}"
    try:
        walker.cut_sheet(_walker_sheet(), frames=3)
        raise AssertionError("a wrong frame count was accepted")
    except ValueError as e:
        assert "holds 4 figures" in str(e), e
    assert len(walker.cut_sheet(_walker_sheet(gap=False), frames=4)) == 4

    # A wall at 0.4 with a nearer block (0.5), noise and small blips (+0.05, 3x3 px).
    W, H = 640, 360
    rng = np.random.default_rng(0)
    depth = np.full((H, W), 0.4, np.float32) + rng.normal(0, 0.002, (H, W)).astype(np.float32)
    depth[:, 300:400] += 0.1
    blips = [(200, 150), (230, 120), (480, 140), (520, 160)]
    for x, y in blips:
        depth[y - 1:y + 2, x - 1:x + 2] += 0.05
    vis = walker.Occluders(depth).visibility(0.4)
    assert vis[:, 310:390].max() < 0.05, "the block must hide"
    assert min(vis[y, x] for x, y in blips) > 0.95, "depth blips must not hide"
    assert vis[:, :280].min() > 0.99 and vis[:, 420:].min() > 0.99

    st = {}
    sprite = walker.cut_sheet(_walker_sheet())
    list(walker.walk_frames(sprite, walker.build_route([[-40, 170], [W + 40, 170]]), depth, height=60,
                            speed=120, hidden_rush=1.0, stats=st))
    tr = st["track"]
    assert tr[0]["visible"] is None, "off the canvas is not hidden"
    v = {e["t"]: e["visible"] for e in tr}  # noqa: F841 -- never read; an assert on it may be missing
    behind = [e for e in tr if 330 < e["x"] < 370]
    assert behind and max(e["visible"] for e in behind) < 0.01, "walked over the block instead of behind it"
    open_ = [e["visible"] for e in tr if (60 < e["x"] < 260) or (440 < e["x"] < 600)]
    assert min(open_) > 0.99 and max(abs(a - b) for a, b in zip(open_, open_[1:])) < 0.01, "flicker on open wall"
    summ = walker.summarize(tr)
    assert len(summ["hidden"]) == 1 and summ["timeline"][0]["t"] == 0, summ

    arc = walker.build_route([{"center": [320, 200], "radius": 80, "start_deg": 180, "end_deg": 0}])
    ang = np.degrees(walker._up_vectors(arc, "cling", sigma=4.0))
    mid, start = ang[len(ang) // 2], ang[10]
    assert abs(((mid + 90) + 180) % 360 - 180) < 8, f"top of the arc: head should point up, got {mid}"
    assert abs(((start - 180) + 180) % 360 - 180) < 25, f"left foot of the arc: head should point left, got {start}"
    box = np.zeros((H, W), bool)
    box[100:300, 200:440] = True
    over = walker.build_route([{"outline": "b", "from": [200, 300], "to": [440, 300], "via": [320, 90]}], lambda n: box)
    under = walker.build_route([{"outline": "b", "from": [200, 300], "to": [440, 300]}], lambda n: box)
    assert over.xy[:, 1].min() < 110 and under.xy[:, 1].min() > 280, (over.xy[:, 1].min(), under.xy[:, 1].min())

    # The tool on a synthetic show: a pack with a depth map, one region.
    tmp = Path(tempfile.mkdtemp(prefix="wzrd_walker_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    show, canvas = "walker-t", (1376, 768)
    mask = np.zeros((canvas[1], canvas[0]), np.uint8)
    mask[200:700, 500:900] = 255
    Image.fromarray(mask).save(tmp / "m.png")
    Image.new("RGB", canvas, "white").save(tmp / "surface.png")
    Image.fromarray(_walker_sheet()).save(tmp / "sheet.png")

    async def run():
        async with Client(mcp) as c:
            await hub.run_tool("set_project", {"name": show, "canvas": "16:9"})
            library.set_selection({"project": show})
            await hub.run_tool("build_pack", {"masks": [str(tmp / "m.png")], "mask_ids": ["block"],
                                              "surface_image": str(tmp / "surface.png"), "feather_px": 0, "project": show})

            async def call(args):
                return json.loads((await c.call_tool("walk_character", args)).content[0].text)

            args = {"sprite": str(tmp / "sheet.png"), "route": [[-60, 690], [1436, 690]], "height": 90,
                    "speed": 300, "playable": False}
            try:
                await call(args)
                raise AssertionError("walked without a depth map")
            except ToolError as e:
                assert "no depth map" in str(e), e
            pack = next((tmp / "projects" / show / "packs").iterdir())
            d = np.full((canvas[1], canvas[0]), 0.4, np.float32)
            d[200:700, 500:900] = 0.6  # the region stands out
            cv2.imwrite(str(pack / "depth.png"), (d * 65535).astype(np.uint16))
            r = await call(args)
            assert Path(r["video"]).is_file() and r["sprite_frames"] == 4 and r["hidden"], r
            assert library.render(r["video"])["record"]["tool"] == "walk_character"
            cl = await call({**args, "pose": "cling", "route": [
                {"outline": "block", "from": [500, 700], "to": [900, 700], "via": [700, 190]}]})
            assert not cl["hidden"], "walking its outline, nothing is nearer than the block"
            try:
                await call({**args, "frames": 3})
                raise AssertionError("a wrong frame count was accepted")
            except ToolError as e:
                assert "holds 4 figures" in str(e), e

    try:
        asyncio.run(run())
    finally:
        env.restore()


def test_detect():
    from wzrd import detect
    _require(TEST_NIGHT_IMAGE)
    out_dir = _result_dir("detect")
    _copy_input(TEST_NIGHT_IMAGE, out_dir)
    cropped, info = detect.detect_projection_area(
        TEST_NIGHT_IMAGE,
        output_path=os.path.join(out_dir, "output.jpg"),
    )
    assert cropped is not None, "detect returned None image"
    det = info.get("detection")
    assert det and 0 <= det["confidence"] <= 1 and isinstance(det["warnings"], list), \
        f"auto-detection should report a confidence + warnings, got {det!r}"


def _throw_cases():
    """Synthetic lit (+ ambient) photos with a known throw quad, one per hard case.
    Light multiplies the wall's albedo (as a projector's does)."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)

    def scene(ambient=40):
        im = np.full((1500, 2000, 3), ambient, np.uint8)
        return cv2.add(im, rng.integers(0, 25, im.shape, dtype=np.uint8))

    def throw(im, q, color=(230, 230, 230)):
        cv2.fillConvexPoly(im, np.int32(np.round(q)), color)
        return im

    def lamp(im, c, r):
        ov = im.copy()
        cv2.circle(ov, c, int(r * 2.2), (200, 190, 150), -1)
        im[:] = cv2.addWeighted(im, 0.6, ov, 0.4, 0)
        cv2.circle(im, c, r, (255, 255, 255), -1)
        return im

    q5 = [(500, 400), (1300, 420), (1280, 1100), (520, 1080)]

    def dusk(lit, lamp_on=False, glint=False, shift=(0, 0), gain=1.0):
        im = scene(120)
        im = np.clip(im + np.tile(np.linspace(0, 90, 2000, dtype=np.float32), (1500, 1))[..., None], 0, 255).astype(np.uint8)
        for x in range(300, 1800, 260):
            cv2.rectangle(im, (x, 200), (x + 120, 1300), (90, 100, 110), -1)
        cv2.putText(im, "WZRD", (700, 1420), cv2.FONT_HERSHEY_SIMPLEX, 4, (30, 30, 30), 12)
        if lit:
            m = np.zeros(im.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, np.int32(q5), 1)
            im = np.where(m[..., None] > 0, np.clip(im.astype(np.float32) * 1.45, 0, 255), im).astype(np.uint8)
        if lamp_on:
            lamp(im, (1310, 700), 45)
        if glint:
            cv2.rectangle(im, (900, 500), (1000, 620), (255, 255, 255), -1)
        im = cv2.warpAffine(im, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (2000, 1500), borderMode=cv2.BORDER_REFLECT)
        return np.clip(im.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    key = [(500, 300), (1500, 350), (1650, 1200), (350, 1150)]
    box = [(600, 400), (1400, 400), (1400, 1000), (600, 1000)]
    c, R = np.array([1000, 750]), cv2.getRotationMatrix2D((0, 0), 35, 1)[:, :2]
    rolled = [tuple(R @ (np.array(p) - c) + c) for p in [(550, 450), (1450, 450), (1450, 1050), (550, 1050)]]
    clipped = [(600, 200), (2150, -80), (1900, 1300), (500, 1200)]
    facade = [(400, 300), (1600, 300), (1600, 1200), (400, 1200)]
    win = throw(scene(), facade)
    for x in range(500, 1550, 180):
        for y in range(380, 1150, 200):
            cv2.rectangle(win, (x, y), (x + 90, y + 120), (30, 30, 30), -1)
    lamps = throw(scene(), box)
    lamp(lamps, (1650, 250), 40)
    lamp(lamps, (300, 1300), 25)
    cv2.circle(lamps, (200, 150), 30, (250, 250, 250), -1)  # the moon
    night_only_lamp_and_day_glint = (dusk(True, lamp_on=True), dusk(False, glint=True, shift=(18, -11), gain=1.25))
    # name: (lit, ambient, true quad, seed)
    return {
        "keystone": (throw(scene(), key), None, key, None),
        "lamps + moon": (lamps, None, box, None),
        "lamp touching the edge": (lamp(throw(scene(), box), (1440, 700), 70), None, box, None),
        "rolled 35°": (throw(scene(), rolled), None, rolled, None),
        "dark windows": (win, None, facade, None),
        "corner off the photo": (throw(scene(), clipped), None, clipped, None),
        "dusk + ambient": (*night_only_lamp_and_day_glint, q5, None),
        "dusk + ambient + seed": (*night_only_lamp_and_day_glint, q5,
                                  [(440, 350), (1370, 470), (1230, 1160), (580, 1020)]),
        "keystone + seed": (throw(scene(), key), None, key, [(560, 250), (1440, 410), (1700, 1150), (300, 1200)]),
        # Cases the finder must call doubtful rather than get confidently wrong:
        "dusk, lit photo alone": (dusk(True), None, None, None),
        "side off the photo": (throw(scene(), [(700, 300), (2300, 250), (2300, 1300), (700, 1250)]), None, None, None),
    }


def test_throw():
    """The projector-light finder (wzrd/throw.py) on synthetic hard cases:
    corners within 4 px where the light can be found, an honest low
    confidence / warning where it can't. Also a real photo with no throw."""
    import cv2
    import numpy as np
    from wzrd.throw import LOW_CONFIDENCE, find_throw, order_quad
    out_dir = _result_dir("throw")
    lines, found = [], {}
    for name, (lit, amb, truth, seed) in _throw_cases().items():
        got = found[name] = find_throw(lit, ambient=amb, seed=None if seed is None else np.float32(seed))
        assert got is not None, f"{name}: nothing found"
        vis = lit.copy()
        cv2.polylines(vis, [np.int32(got.corners)], True, (0, 0, 255), 4)
        cv2.imwrite(os.path.join(out_dir, name.replace(" ", "_").replace("+", "and") + ".jpg"),
                    cv2.resize(vis, None, fx=0.4, fy=0.4))
        if truth is not None:
            err = float(np.linalg.norm(got.corners - order_quad(np.float32(truth)), axis=1).max())
            lines.append(f"{name}: max corner error {err:.1f} px, confidence {got.confidence:.2f} ({got.method})")
            assert err <= 4.0, f"{name}: corners off by {err:.0f} px"
            assert got.confidence >= 0.6, f"{name}: right answer but confidence only {got.confidence:.2f}"
        else:
            lines.append(f"{name}: confidence {got.confidence:.2f}, warnings {got.warnings}")
            assert got.warnings, f"{name}: should warn"
    assert found["dusk, lit photo alone"].confidence < LOW_CONFIDENCE, "ambiguous dusk photo must be called unsure"
    _require(TEST_DAY_IMAGE)
    day = find_throw(cv2.imread(TEST_DAY_IMAGE))
    assert day is None or day.confidence < LOW_CONFIDENCE, \
        f"a daytime photo with no throw must not be found confidently ({day.confidence:.2f})"
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for line in lines:
        print("  " + line)


def test_align():
    from wzrd import detect, align
    _require(TEST_DAY_IMAGE, TEST_NIGHT_IMAGE)
    out_dir = _result_dir("align")
    _copy_input(TEST_DAY_IMAGE, out_dir)
    _copy_input(TEST_NIGHT_IMAGE, out_dir)
    # First detect the projection crop from the night image
    cropped, _ = detect.detect_projection_area(
        TEST_NIGHT_IMAGE,
        output_path=os.path.join(out_dir, "detected_crop.jpg"),
    )
    # Then align the day image to match the detected crop
    warped, info = align.align_images_file(
        TEST_DAY_IMAGE, os.path.join(out_dir, "detected_crop.jpg"),
        output_path=os.path.join(out_dir, "output.jpg"),
    )
    assert warped is not None, "align returned None image"


def test_rectify():
    """Lit + ambient photo → the three surface images at the canvas."""
    from wzrd.prepare_surface import rectify_surface
    _require(TEST_DAY_IMAGE, TEST_NIGHT_IMAGE)
    res = rectify_surface(TEST_NIGHT_IMAGE, TEST_DAY_IMAGE, output_size=(1376, 768))
    for key in ("lit", "surface", "ambient"):
        assert res[key] is not None and res[key].size == (1376, 768), (key, res[key])
    assert len(res["corners"]) == 4 and res["align"] and not res["manual_corners"]


def test_concat():
    """Two segments → one clip; boundary + loop frames dropped."""
    _require(TEST_VIDEO)
    import cv2
    from wzrd.concat import concat_videos
    out_dir = _result_dir("concat")
    n = int(cv2.VideoCapture(TEST_VIDEO).get(cv2.CAP_PROP_FRAME_COUNT))
    info = concat_videos([TEST_VIDEO] * 2, os.path.join(out_dir, "story.mp4"), seamless_loop=True)
    assert info["frames"] == 2 * n - 1 - 1, info
    assert os.path.isfile(os.path.join(out_dir, "story.mp4"))


def test_check_frames():
    """A 5 Hz full-frame strobe fails the flash check; a 1 Hz pulse passes it. A clip that boils (a new
    picture every 4th frame) whose seam is one ordinary tick passes loop_seam; a restart that pops fails."""
    import numpy as np
    from wzrd.check_frames import check_frames, check_loop_seam
    rng = np.random.default_rng(3)
    ticks = rng.integers(60, 120, (12, 90, 160, 3)).astype(np.uint8)
    boil = np.repeat(ticks, 4, axis=0)  # 48 frames, 3 of 4 steps unchanged (the median step is 0)
    assert check_loop_seam(boil)["status"] == "pass", check_loop_seam(boil)
    boil[0] = 255
    assert check_loop_seam(boil)["status"] == "fail", check_loop_seam(boil)
    from wzrd.utils import VideoWriter
    out_dir = _result_dir("check_frames")
    for hz, want in ((5, "fail"), (1, "pass")):
        path = os.path.join(out_dir, f"strobe_{hz}hz.mp4")
        with VideoWriter(path, 160, 90, 30) as w:
            for i in range(90):
                w.write(np.full((90, 160, 3), 230 if int(i * 2 * hz / 30) % 2 == 0 else 0, np.uint8))
        flash = check_frames(path)["checks"]["flash"]
        assert flash["status"] == want, (hz, flash)
    _timeline_known_answers(out_dir)


def _timeline_known_answers(out_dir):
    """The timeline names what was done to a panning picture: a pan is smooth, a strobe strobes, a slow swell
    only pulses, and a cut, one odd frame and held frames are each told apart, at the right moment."""
    import asyncio
    import cv2
    import numpy as np
    from fastmcp import Client
    from wzrd.timeline import measure
    from wzrd.utils import VideoWriter
    from wzrd_mcp.server import mcp
    import wzrd_mcp.tools  # noqa: F401
    rng = np.random.default_rng(5)
    a, b = (cv2.GaussianBlur((rng.random((90, 160, 3)) > .5).astype(np.float32) * 255, (0, 0), 4) for _ in range(2))
    a, b = (cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) for x in (a, b))
    pan = np.stack([np.roll(a, i, 1) for i in range(90)])
    cut, odd = pan.copy(), pan.copy()
    cut[45:], odd[45] = b, b
    lit = lambda gain: np.stack([(a * gain(i / 30)).astype(np.uint8) for i in range(90)])  # noqa: E731

    def look(frames):
        s = measure(frames, 30).summary
        return s["flash"]["character"], [(e["t"], e["kind"]) for e in s["jumps"]["events"]], s
    word, events, s = look(pan)
    assert (word, events) == ("steady", []) and 12 < s["motion"]["typical"] < 20, s  # 1 px of 160 a frame = 18.75 %/s
    assert look(lit(lambda t: int(t * 10) % 2))[0] == "strobing"
    word, events, s = look(lit(lambda t: .5 + .5 * np.sin(t * 6.283)))
    assert (word, events, s["flash"]["repeats_every_s"]) == ("pulsing", [], 1.0), s
    assert look(cut)[1] == [(1.5, "jump")] and look(odd)[1] == [(1.5, "glitch (1 odd frame)")], (look(cut), look(odd))
    assert 6 < look(np.repeat(pan[::4], 4, axis=0))[2]["motion"]["new_pictures_per_s"] < 8

    path = os.path.join(out_dir, "cut.mp4")
    with VideoWriter(path, 160, 90, 30) as w:
        for f in cut:
            w.write(f)

    async def call(**args):
        async with Client(mcp) as c:
            return (await c.call_tool("check_frames", {"media": path, **args})).content
    text, image = asyncio.run(call(show="chart", span=[1, 2], features=["jump"]))
    assert image.type == "image" and '"t":1.5,"kind":"jump"' in text.text and '"flicker"' not in text.text, text.text
    assert "\nt,light,flash,flicker,motion,jump,drift\n" in asyncio.run(call(show="csv"))[0].text


def test_clips():
    """mp4 → a .mov the engine accepts (DXV at the source size; Hap1 with sides padded to multiples of 4) + thumb + stills."""
    import subprocess
    from pathlib import Path
    import numpy as np
    from wzrd.clips import _writes_dxv, clip_codec_for, default_clip_codec, dxv_tag, extract_frame, has_alpha, thumbnail, encode_clip
    from wzrd_mcp import identity
    from wzrd.utils import VideoWriter
    out_dir = _result_dir("clips")
    src = os.path.join(out_dir, "clip.mp4")
    with VideoWriter(src, 202, 114, 24) as w:  # 202x114: not multiples of 4
        for i in range(24):
            w.write(np.full((114, 202, 3), i * 10, np.uint8))

    def fourcc(path):
        return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                               "stream=codec_tag_string", "-of", "csv=p=0", path],
                              capture_output=True, text=True).stdout.strip()

    assert default_clip_codec() == "dxv"
    dxv = encode_clip(src)
    assert dxv["codec"] == "dxv" and dxv["size"] == [202, 114] and not dxv["padded"], dxv
    assert fourcc(dxv["path"]) == "DXD3" and dxv_tag(dxv["path"]) == "DXT1"
    assert not has_alpha(dxv["path"]), "a DXT1 has no alpha, whatever its decoder reports"
    info = encode_clip(src, os.path.join(out_dir, "clip_hap.mov"), "hap")
    assert info["size"] == [204, 116] and info["padded"], info
    assert fourcc(info["path"]) == "Hap1", fourcc(info["path"])
    def audio_codec(path):
        return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                               "stream=codec_name", "-of", "csv=p=0", path],
                              capture_output=True, text=True).stdout.strip()

    assert audio_codec(dxv["path"]) == "", "a silent source stays silent"
    # A generated clip with sound (Pika): the playable clip keeps it as PCM.
    voiced = os.path.join(out_dir, "voiced.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-f", "lavfi", "-i", "sine=f=440:d=1",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", voiced], check=True)
    voiced_dxv = encode_clip(voiced)
    assert audio_codec(voiced_dxv["path"]) == "pcm_s16le" and fourcc(voiced_dxv["path"]) == "DXD3"
    assert audio_codec(encode_clip(voiced, os.path.join(out_dir, "voiced_hap.mov"), "hap")["path"]) == "pcm_s16le"
    hap_q = encode_clip(src, os.path.join(out_dir, "clip_q.mov"), "hap_q")["path"]
    assert clip_codec_for(hap_q) == "hap_q" and clip_codec_for(info["path"]) == "dxv"

    # The DXV variants the engine doesn't play: the header alone says which, and what a conversion keeps.
    for tag, name, codec in [(b"5TXD", "DXT5", "hap_alpha"), (b"01GY", "YG10", "hap_alpha"), (b"6GCY", "YCG6", "hap_q")]:
        other = Path(out_dir) / f"other_{name}.mov"
        other.write_bytes(Path(dxv["path"]).read_bytes().replace(b"1TXD", tag))
        assert dxv_tag(other) == name and clip_codec_for(other) == codec, name
        assert identity.probe_file(other)["codec"] == "dxv_other"
    assert identity.probe_file(dxv["path"])["codec"] == "dxv"

    assert os.path.isfile(thumbnail(src, os.path.join(out_dir, "clip.thumb.jpg")))
    for at in ("first", "last", 0.5):
        assert os.path.isfile(extract_frame(src, at, os.path.join(out_dir, f"f_{at}.png")))

    # A phone video: rotation metadata turns the frame before the pad sees it.
    rotated = os.path.join(out_dir, "rotated.mov")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", src, "-c", "copy", rotated], check=True)
    assert encode_clip(rotated, os.path.join(out_dir, "rotated_hap.mov"), "hap")["size"] == [116, 204]
    assert encode_clip(rotated, os.path.join(out_dir, "rotated_dxv.mov"))["size"] == [114, 202]

    # An alpha source is spotted, so an import keeps its alpha.
    alpha = os.path.join(out_dir, "alpha.mov")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red@0.5:s=64x32:r=4:d=1,format=rgba",
                    "-c:v", "png", alpha], check=True)
    assert has_alpha(alpha) and not has_alpha(src) and clip_codec_for(alpha) == "hap_alpha"
    # Outside footage fitted to a show's canvas: near aspect crops, far keeps the picture, never upscaled.
    from wzrd.clips import canvas_fit
    canvas = (1376, 768)
    assert canvas_fit((2276, 1280), canvas) == {"mode": "crop", "size": [1376, 768],
                                                "vf": "crop=2276:1270,scale=1376:768:flags=lanczos,setsar=1"}
    assert canvas_fit((1080, 1920), canvas)["mode"] == "contain" and canvas_fit((1080, 1920), canvas)["size"] == [432, 768]
    assert canvas_fit((512, 512), canvas) == {"mode": "contain", "size": [512, 512], "vf": None}
    assert canvas_fit((1376, 768), canvas)["vf"] is None
    fitted = encode_clip(src, os.path.join(out_dir, "clip_fit.mov"), "hap", vf=canvas_fit((202, 114), (100, 60))["vf"],
                         max_fps=12)
    assert fitted["size"] == [100, 60] and not fitted["padded"] and fitted["fps"] == 12 and fitted["frames"] == 12, fitted

    # A wrong ffmpeg: the start check says what's wrong, a conversion says what to do.
    from wzrd.clips import ffmpeg_problems
    fake_dir = os.path.join(out_dir, "fake_bin")
    os.makedirs(fake_dir, exist_ok=True)
    fake = os.path.join(fake_dir, "ffmpeg")
    real_path = os.environ["PATH"]
    os.environ["PATH"] = fake_dir
    try:
        for version, listed, expected, default in [
            ("9.0.2", "hap dxv", [], "dxv"),
            ("8.1", "hap dxv", ["sheared"], "hap"),
            ("9.0.2", "dxv", ["`hap`"], "dxv"),
            ("9.0.2", "hap", ["`dxv`"], "hap"),
        ]:
            lines = "".join(f" V....D {name}  an encoder\\n" for name in listed.split())
            with open(fake, "w") as f:
                f.write(f'#!/bin/sh\nif [ "$1" = "-version" ]; then echo "ffmpeg version {version} Copyright"; '
                        f'else printf "{lines}"; fi\n')
            os.chmod(fake, 0o755)
            problems = ffmpeg_problems()
            assert len(problems) == len(expected) and all(w in p for w, p in zip(expected, problems, strict=True)), (version, listed, problems)
            _writes_dxv.cache_clear()
            assert default_clip_codec() == default, (version, listed)
        # A real conversion against an ffmpeg that can't encode HAP.
        with open(fake, "w") as f:
            f.write('#!/bin/sh\nprintf " V....D dxv  an encoder\\n"\n')
        try:
            encode_clip(src, os.path.join(out_dir, "never.mov"), "hap")
            raise AssertionError("converted without a hap encoder")
        except RuntimeError as exc:
            assert "`hap`" in str(exc) and "ffmpeg-full" in str(exc), exc
        os.remove(fake)
        assert ffmpeg_problems() == ["ffmpeg not found on PATH"]
    finally:
        os.environ["PATH"] = real_path
        _writes_dxv.cache_clear()


def test_effect_labels():
    """An agent finds a shader by the name the operator gave it, in the app's library.json."""
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    import wzrd_mcp.server  # noqa: F401  (first: it registers the engine tools; importing them first skips that)
    from wzrd_mcp.engine_tools import _find_effects, _name_clash, _render_effect_index

    # A new shader's id can't land on an existing shader, by id or by what it would read as.
    catalog, labels = [{"name": "phoenixFire"}, {"name": "tint"}], {"phoenixFire": "Burning flame"}
    for new, clash in (("phoenixFire", "phoenixFire"), ("PHOENIXFIRE", "phoenixFire"), ("burning_flame", "phoenixFire"),
                       ("Tint", "tint"), ("ember_rain", None)):
        assert _name_clash(new, catalog, labels) == clash, new

    with tempfile.TemporaryDirectory() as fx:
        Path(fx, "library.json").write_text(json.dumps({"version": 1, "groups": [], "labels": {"phoenixFire": "Burning flame"}}))
        with patch.dict(os.environ, {"WZRD_EFFECTS_ROOT": fx}):
            catalog = [{"name": "phoenixFire", "kind": "user", "inputs": []},
                       {"name": "kaleido", "kind": "user", "inputs": [{"name": "image", "type": "image"}]}]
            found, index = _find_effects(catalog, "burning"), _render_effect_index(catalog)
    assert 'phoenixFire "Burning flame" (generator, unfiled)' in found and "kaleido" not in found, found
    assert '[unfiled] kaleido, phoenixFire "Burning flame" (g)' in index, index


def test_engine_reads():
    """A scene read carries the effects in use in full and only counts the library; find= returns the matching
    shaders at catalog depth (brief + every dial), a library-only read the bare ids; prose on ids, WGSL only on
    ids + depth=full; the wall (live leg) read-only beside the design. set_params patches dials."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    from fastmcp.exceptions import ToolError

    import wzrd_mcp.server  # noqa: F401  (registers the engine tools first)
    from wzrd_mcp import engine_tools as et

    caustics = {"name": "caustics", "kind": "user", "brief": "Underwater caustics", "description": "Long prose.",
                "audio": "ripple (kicks)", "inputs": [
                    {"name": "speed", "type": "float", "default": 0.346049, "min": 0, "max": 3},
                    {"name": "map", "type": "float", "default": 2, "min": 0, "max": 31, "ui": {"picks": "map"}},
                    {"name": "map_mode", "type": "float", "default": 0, "min": 0, "max": 1, "ui": {"options": ["Mask", "Warp"]}},
                    {"name": "map_amount", "type": "float", "default": 0, "min": 0, "max": 1},
                    {"name": "tint", "type": "color", "default": "#ffb060"}],
                "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4(1.0); }"}
    kaleido = {"name": "kaleido", "kind": "user", "description": "Generator: no. Mirrored wedges. More.",
               "inputs": [{"name": "image", "type": "image"}, {"name": "twist", "type": "float", "default": 0, "min": -1, "max": 1}]}
    scene = {"layers": [{"id": "sea", "select": {"all": True}, "effect": "caustics", "params": {"speed": 1}},
                        {"id": "inl", "select": {"all": True}, "effect": {"inline": True, "wgsl": "a\nb\nc",
                                                                          "inputs": [{"name": "gain", "type": "float"}]}}]}
    wall = {"layers": [{"id": "door", "select": {"region": "door"}, "effect": "videoClip",
                        "params": {"image": {"clip": "/m/moss.mov"}}}]}
    legs: dict = {"live": wall}
    loads: list = []
    show: dict = {"dir": None, "up": True}  # the show folder the engine plays; whether the app is open

    async def connected():
        if not show["up"]:
            raise ToolError("engine unreachable")

    async def request(method, params=None, timeout=10.0):
        if method == "scene.getState":
            leg = legs.get((params or {}).get("leg"), scene)
            return {"json": json.dumps(leg), "scene_dir": show["dir"], "rev": 7}
        if method == "changes.list":
            return {"entries": [], "rev": 7}
        if method == "effect.describe":
            by = {"caustics": caustics, "kaleido": kaleido}
            return by[params["name"]] if params.get("name") else {"effects": list(by.values())}
        if method == "param.list":  # the wall has its own mixer: the operator faded and muted the door
            live = (params or {}).get("leg") == "live"
            return {"overrides": {"door": {"@mute": 1, "@opacity": 0.4}} if live else {"sea": {"tint": 0.5}}}
        if method == "master.list":
            return {"live": {"brightness": 0.5, "speed": 1, "saturation": 1, "audioListen": 1},
                    "design": {}, "wallCorrection": 0, "clipFade": 0.5}
        if method == "pack.info":
            return {"regions": [{"id": "region_3", "label": "windows"}], "groups": []}
        if method == "scene.load":
            loads.append(json.loads(params["json"]))
            return {"rev": 8}
        raise AssertionError(method)

    client = et._client
    client.ensure_connected, client.request = connected, request

    async def run():
        with tempfile.TemporaryDirectory() as fx, patch.dict(os.environ, {"WZRD_EFFECTS_ROOT": fx}):
            Path(fx, "library.json").write_text(json.dumps({"groups": [{"name": "Water", "effects": ["caustics"]}],
                                                            "labels": {"caustics": "Sea light"}}))
            orient = await et.get_scene_context(scope=["layers", "effects"])
            assert "used by" not in await et.get_scene_context(scope=["effects"])  # library only (a Maker's read)
            # The wall, read-only (show-room D12): the live leg's layers, with the clip each plays.
            on_wall = orient.split("on the wall (the live leg")[1]
            assert "door: region=door" in on_wall and "moss.mov" in on_wall and "sea:" not in on_wall, orient
            assert "brightness=0.5" in on_wall, on_wall  # the masters, read-only: why the wall reads dim
            assert "[MUTED; opacity=0.4]" in on_wall and "[knobs held: tint=0.5]" in orient.split("on the wall")[0], orient
            legs["live"] = scene
            same = await et.get_scene_context(scope=["layers"])
            assert "the same layers as the design above" in same and "door: [MUTED; opacity=0.4]" in same, same
            # In use: the spec (prose + audio + every dial), not the shader.
            assert 'effect caustics "Sea light" (user generator): Underwater caustics  [used by sea]' in orient, orient
            assert "about: Long prose." in orient and "audio: ripple (kicks)" in orient and "fn effect" not in orient
            # The library is never listed by a scene read: one line with its size and how to search it.
            assert "effect library: 2 shaders (1 effect, 1 generator) in sections Water (1), unfiled (1)" in orient, orient
            assert "kaleido" not in orient and orient.count("0 edges_canny|") == 1, orient
            # find=: the matches, best first, as catalog entries (the operator's name counts; briefs with the
            # first sentence as fallback, compact dials, shared dials said once). Library only: bare ids.
            found = await et.get_scene_context(find="sea mirrored")
            assert found.index('caustics "Sea light" (generator, Water): Underwater caustics') < found.index(
                "kaleido (effect, unfiled): no."), found
            assert "speed 0–3 =0.346, map_mode 0 Mask|1 Warp =0, tint #ffb060" in found, found
            assert "0 edges_canny|" in found and "map 0–31" not in found and "used by" not in found, found
            assert "nothing matches 'lava'" in await et.get_scene_context(find="lava")
            index = await et.get_scene_context(scope=["effects"])
            assert ' [Water] caustics "Sea light" (g)' in index and "kaleido" in index and "speed" not in index, index
            # Drill by the operator's name; WGSL only at depth=full with ids, which full needs.
            spec = await et.get_scene_context(scope=["effects"], ids=["Sea light"])
            assert "about: Long prose." in spec and "fn effect" not in spec and "[Water]" not in spec, spec
            assert "fn effect" in await et.get_scene_context(scope=["effects"], ids=["caustics"], depth="full")
            try:
                await et.get_scene_context(scope=["effects"], depth="full")
                raise AssertionError("depth=full on the whole library should refuse")
            except ToolError as exc:
                assert "ids" in str(exc)
            # Full layers elide inline shader bodies unless aimed at the layer.
            layers = await et.get_scene_context(scope=["layers"], depth="full")
            assert "(3 lines; ids=['inl'] shows it)" in layers, layers
            assert '"a\\nb\\nc"' in await et.get_scene_context(scope=["layers"], depth="full", ids=["inl"])

            # set_params: patch two dials, keep the rest, reset one; unknown dials change nothing.
            reply = await et.set_params("sea", {"tint": "#ff0000", "speed": None})
            assert loads[-1]["layers"][0]["params"] == {"tint": "#ff0000"}, loads[-1]
            assert loads[-1]["layers"][0]["effect"] == "caustics" and len(loads[-1]["layers"]) == 2
            assert "the operator holds tint=0.5" in reply[0], reply
            n = len(loads)
            for bad, word in (({"wobble": 1}, "no dial 'wobble'"), ({"x.gain": 1}, "no stage 'x'")):
                try:
                    await et.set_params("sea", bad)
                    raise AssertionError(bad)
                except ToolError as exc:
                    assert word in str(exc), exc
            assert len(loads) == n
            await et.set_params("inl", {"gain": 2})
            assert loads[-1]["layers"][1]["params"] == {"gain": 2}

            # The operator's words work in writes: their name for a layer, a region's label. A name is
            # never guessed into a replace, and an unknown region comes back with what exists.
            assert orient.rstrip().endswith("since_rev=7) returns only what changed after this one"), orient[-200:]
            Path(fx, "decks.json").write_text(json.dumps({"layers": {"sea": {"label": "The Ocean"}}}))
            show["dir"] = fx
            await et.set_params("the ocean", {"speed": 2})
            assert loads[-1]["layers"][0]["id"] == "sea" and loads[-1]["layers"][0]["params"]["speed"] == 2
            await et.upsert_layer("glow", {"select": {"region": "Windows"}, "effect": "caustics"})
            assert loads[-1]["layers"][-1] == {"select": {"region": "region_3"}, "effect": "caustics", "id": "glow"}
            n = len(loads)
            for id, select, word in (("The Ocean", {"all": True}, "pass id='sea'"),
                                     ("glow", {"region": "roof"}, "region_3 'windows'")):
                try:
                    await et.upsert_layer(id, {"select": select, "effect": "caustics"})
                    raise AssertionError(id)
                except ToolError as exc:
                    assert word in str(exc), exc
            assert len(loads) == n

            # The app closed: the library still reads, from disk; a scene read says so.
            Path(fx, "ember").mkdir()
            Path(fx, "ember", "shader.wgsl").write_text("fn effect() {}")
            Path(fx, "ember", "descriptor.json").write_text(json.dumps({"brief": "Glowing coal", "inputs": []}))
            show["up"] = False
            assert "ember (generator, unfiled): Glowing coal" in await et.get_scene_context(find="coal")
            assert "fn effect() {}" in await et.get_scene_context(scope=["effects"], ids=["ember"], depth="full")
            try:
                await et.get_scene_context()
                raise AssertionError("a scene read needs the engine")
            except ToolError as exc:
                assert "find=" in str(exc), exc

    try:
        asyncio.run(run())
    finally:
        del client.ensure_connected, client.request


def test_mcp():
    """The MCP server boots, serves skills three ways, and ships text-only results."""
    import asyncio
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    import tempfile
    from pathlib import Path
    from wzrd_mcp import hub, library, skill_catalog
    from wzrd_mcp.server import APP_ONLY, INSTRUCTIONS_LIMIT, mcp

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_mcp_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))

    # Re-tagging replaces the embedded tag: a tool output that started as a copy of a
    # tagged file must read as its own render, and the old record must not linger.
    from PIL import Image
    from wzrd_mcp import identity
    for name in ("t.png", "t.jpg"):
        p = tmp / name
        Image.new("RGB", (8, 8)).save(p)
        identity.write_tag(p, {"id": "r_old"})
        identity.write_tag(p, {"id": "r_new"})
        assert identity.read_tag(p)["id"] == "r_new" and b"r_old" not in p.read_bytes(), name

    async def run():
        async with Client(mcp) as c:
            tools = {t.name: t for t in await c.list_tools()}
            assert "load_skill" in tools and "view_media" in tools and "check_frames" in tools
            assert all(t.output_schema is None for t in tools.values()), "a tool advertises an output schema"
            missing = [n for n in tools if n not in mcp.instructions]
            assert not missing, f"tools missing from server._JOB_MAP: {missing}"
            assert len(mcp.instructions) <= INSTRUCTIONS_LIMIT, (
                f"server instructions are {len(mcp.instructions)} chars: Claude Code cuts them at {INSTRUCTIONS_LIMIT}")
            for name in skill_catalog.catalog():
                assert name in mcp.instructions, f"skill {name} missing from server._JOB_MAP"
                r = await c.call_tool("load_skill", {"name": name})
                assert len(r.content) == 1 and r.structured_content is None
                assert (await c.read_resource(f"skill://{name}/SKILL.md"))[0].text.startswith("---")
            workflows = [s.name for s in skill_catalog.catalog().values() if s.kind == "workflow"]
            prompts = {p.name for p in await c.list_prompts()}
            assert prompts == {w.replace("-", "_") for w in workflows}, prompts
            # app-only tools (the show-setup steps): hidden and refused here, run by the app
            app_only = [t.name for t in await mcp.local_provider.list_tools() if APP_ONLY in (t.tags or set())]
            assert "set_project" in app_only and not set(app_only) & set(tools), app_only
            try:
                await c.call_tool("set_project", {})
                raise AssertionError("an app-only tool was callable over MCP")
            except ToolError:
                pass
            assert "existing_projects" in await hub.run_tool("set_project", {"name": "t"})
            library.set_selection({"project": "t"})
            r = await c.call_tool("show_info", {})
            assert len(r.content) == 1 and r.content[0].text.startswith("{")
            _require(TEST_NIGHT_IMAGE)  # the photo checks below (and _show_setup after) need it; a fresh clone has none
            tilt = await hub.run_tool("estimate_tilt", {"photo": str(Path("test_imgs/night.jpg").resolve())})
            assert abs(tilt["angle"]) < 0.5 and tilt["confidence"] > 0, tilt
            # the feedback inbox: an agent's report and an unexpected crash, one markdown entry each
            fb = Path(os.environ["WZRD_FEEDBACK_FILE"])
            fb.unlink(missing_ok=True)
            r = await c.call_tool("report_feedback", {"kind": "unclear", "summary": "show_info hides X",
                                                      "details": "Expected X.", "tools": ["show_info"]})
            assert r.content[0].text.startswith("{") and str(fb) in r.content[0].text
            await c.call_tool("report_feedback", {"kind": "learning", "summary": "clashing styles render as mud",
                                                  "details": "Seen.", "tools": ["skill:textureflow"]})
            from wzrd_mcp import feedback
            from wzrd_mcp._log import logged_tool

            async def boom(n: int):
                raise KeyError("nope")
            try:
                await logged_tool(boom)(n=3)
                raise AssertionError("a crash was swallowed")
            except ToolError:
                pass
            text = fb.read_text()
            assert text.startswith("# WZRD agent feedback") and text.count("\n## ") == 3, text
            assert "unclear — show_info hides X" in text and "**show:** t" in text and "**tools:** show_info" in text, text
            assert "learning — clashing styles render as mud" in text, text
            assert "crash · boom — KeyError" in text and "`n=3`" in text and "Traceback" in text, text
            assert feedback.path() == fb
            # a long prompt with a "/" in it is no input path (it raised ENAMETOOLONG and lost the render record)
            from wzrd_mcp import project, provenance
            assert provenance._inputs({"prompt": "pink/green " + "x" * 300}) == []
            # two jobs finishing in the same second get two names, before either one writes
            assert project.unique(tmp, "same_stamp", ".mp4") != project.unique(tmp, "same_stamp", ".mp4")
            # snap_to_light: operator-only (hidden from /mcp), a rough quad snaps onto the light
            assert "snap_to_light" in app_only, app_only
            night = str(Path("test_imgs/night.jpg").resolve())
            auto = await hub.run_tool("snap_to_light", {"lit_photo": night})
            rough = [[x + d, y - d] for (x, y), d in zip(auto["corners"], (0.03, -0.02, 0.025, -0.03))]
            snapped = await hub.run_tool("snap_to_light", {"lit_photo": night, "corners": rough})
            moved = max(abs(a - b) for p, q in zip(snapped["corners"], auto["corners"]) for a, b in zip(p, q))
            assert moved < 0.01 and snapped["confidence"] > 0 and isinstance(snapped["warnings"], list), (auto, snapped)

    try:
        asyncio.run(run())
    finally:
        env.restore()
    _show_setup()
    _active_show()
    _agent_shelves()
    _pika_balance()
    _spend_counts_real_money()
    _hub_local_only()
    _env_order()
    _deck_row_vectors()
    _app_rules()
    _app_scene_commit()
    _vj_desk()
    _memory_film()
    _upsert_offline()
    _view_media()
    _engine_restart()


def _memory_film():
    """shader-memory K14: upsert_effect on a memory effect renders the first design layer using
    it through `render-core --still` (a fake binary here, writing the engine's still.json) and
    replies with the frames cropped to the memory's box + the diagnosis line. No layer, a failing
    render and a plain effect each get their own reply; the upsert itself never fails."""
    import asyncio
    import base64
    import io
    import json
    import sys
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    from fastmcp import Client
    from PIL import Image
    from wzrd_mcp.server import mcp  # first: it registers the engine tools
    from wzrd_mcp import engine_tools

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_film_test_"))
    show, fx, log = tmp / "show", tmp / "fx", tmp / "seen.json"
    (show / "pack").mkdir(parents=True)
    trails_wgsl = "fn update(uv: vec2<f32>) -> vec4<f32> { return sample_feedback(uv) * 0.9; }\n"
    (fx / "trails").mkdir(parents=True)
    (fx / "trails" / "shader.wgsl").write_text(trails_wgsl)  # what the engine wrote
    fake = tmp / "render-core"
    fake.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
from PIL import Image
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
out = Path(arg("--out")); out.mkdir(parents=True)
Path({str(log)!r}).write_text(json.dumps({{"argv": a, "scene": json.loads(Path(arg("--scene")).read_text())}}))
if os.environ.get("FAKE_FILM") == "fail":
    (out / "still.json").write_text(json.dumps({{"ok": False, "stills": [], "errors": [{{"message": "update: NaN storm"}}]}}))
    sys.exit(1)
stills = []
for i, t in enumerate(arg("--at").split(",")):
    Image.new("RGB", (200, 100), (40 * i, 0, 0)).save(out / f"still_{{i:02}}.jpg")
    stills.append({{"at": float(t), "path": str(out / f"still_{{i:02}}.jpg")}})
samples = [{{"t": t / 2, "mean": [0.1 * t, 0.0, 0.0, 1.0], "max": [1.0, 0.0, 0.0, 1.0]}} for t in range(1, 21)]
(out / "still.json").write_text(json.dumps({{"ok": True, "stills": stills, "warnings": [], "errors": [],
    "gpu_ms": None if "--no-cost" in a else {{"total": 4.2, "passes": {{}}}}, "warmup_frames": 600,
    "memory_stats": {{"glow": {{"box": [0.25, 0.5, 0.75, 1.0], "samples": samples, "diagnosis": "grows"}}}}}}))
""")
    fake.chmod(0o755)
    layer = {"id": "glow", "select": {"group": "arches"}, "effect": "trails",
             "params": {"decay": 0.8, "@mute": True, "image": {"clip": "generated/a.mov", "placement": "region"}}}
    scene = {"version": 1, "pack": "pack", "transport": {"bpm": 100}, "layers": [layer]}

    async def request(method, params=None, timeout=10.0):
        if method == "effect.describe":
            if params and "name" in params:
                return {"name": params["name"], "memory": params["name"] == "trails"}
            return {"effects": [{"name": "trails", "kind": "user"}, {"name": "plain", "kind": "user"}]}
        if method == "effect.upsert":
            return {"rev": 5, "probe": {"band": "green", "predicted_p95_ms": 1.0}}
        if method == "scene.getState":
            assert (params or {}).get("leg") == "design", params
            return {"json": json.dumps(scene), "scene_dir": str(show), "leg": "design", "rev": 5}
        raise AssertionError(method)

    async def upsert(c, name, wgsl=trails_wgsl):
        r = await c.call_tool("upsert_effect", {"name": name, "wgsl": wgsl, "update": True})
        images = [Image.open(io.BytesIO(base64.b64decode(b.data))) for b in r.content if b.type == "image"]
        return r.content[0].text, images

    async def run():
        async with Client(mcp) as c:
            text, images = await upsert(c, "trails")
            assert "saved and applied" in text and "memory: grows" in text and "600 frames" in text, text
            assert [im.size for im in images] == [(100, 50)] * 3, [im.size for im in images]  # 200×100 → the box
            seen = json.loads(log.read_text())
            argv, sent = seen["argv"], seen["scene"]
            assert argv[argv.index("--at") + 1] == "1,3,10" and argv[argv.index("--scale") + 1] == "0.5", argv
            assert argv[argv.index("--effects") + 1] == str(fx), argv
            (one,) = sent["layers"]
            assert one["id"] == "glow" and one["select"] == {"group": "arches"} and sent["transport"]["bpm"] == 100, sent
            assert sent["pack"] == str(show / "pack"), sent
            assert one["params"]["image"]["clip"] == str(show / "generated/a.mov"), one
            assert "@mute" not in one["params"] and one["params"]["decay"] == 0.8, one  # a muted layer runs no update

            with patch.dict(os.environ, {"FAKE_FILM": "fail"}):
                text, images = await upsert(c, "trails")
            assert "saved and applied" in text and "film: render-core --still failed" in text and "NaN storm" in text, text
            assert not images, images

            text, _ = await upsert(c, "plain", "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }")
            assert "film" not in text, text

            scene["layers"] = []
            text, images = await upsert(c, "trails")
            assert "no design layer uses 'trails'" in text and not images, text

    client = engine_tools._client
    client.request = request
    try:
        with patch.dict(os.environ, {"WZRD_RENDER_CORE": str(fake), "WZRD_EFFECTS_ROOT": str(fx), "WZRD_PROJECT": "show",
                                     "WZRD_PROJECTS_ROOT": str(tmp), "WZRD_MEDIA_ROOT": str(tmp / "media")}):
            asyncio.run(run())
    finally:
        del client.request
        shutil.rmtree(tmp, ignore_errors=True)


def _upsert_offline():
    """upsert_effect with the app closed (no engine on :9123): the shader compiles through the real
    `render-core --still` on the open show from a scratch copy of the library, and only a pass writes
    the library. A type error comes back with its line and writes nothing; a descriptor that drops a
    dial the show's layer passes is refused naming it; a pass (here through `path=`) says no probe ran."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image
    from wzrd_mcp.server import mcp  # first: it registers the engine tools
    from wzrd_mcp import engine_tools
    import wzrd.wall_model as wm

    if not wm.engine_binary().is_file():
        raise AssertionError(f"build the engine first: {wm.engine_binary()}")
    tmp = Path(tempfile.mkdtemp(prefix="wzrd_upsert_offline_"))
    show, fx, draft = tmp / "show", tmp / "fx", tmp / "draft"
    (show / "pack").mkdir(parents=True)
    Image.new("L", (64, 32), 255).save(show / "pack/a.png")
    (show / "pack/pack.json").write_text(json.dumps({"version": 1, "projector_resolution": [64, 32], "regions": [{"id": "a", "mask": "a.png"}]}))
    (show / "scene.json").write_text(json.dumps({"version": 1, "pack": "pack", "layers": [
        {"id": "wash", "select": {"region": "a"}, "effect": "dye", "params": {"detail": 0.2}}]}))
    body = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(f_param(0u) * mask); }\n"
    dial = lambda n: json.dumps({"brief": "A wash", "inputs": [{"name": n, "type": "float", "default": 0.5}]})
    for folder in (fx / "dye", draft):
        folder.mkdir(parents=True)
        (folder / "shader.wgsl").write_text(body)
        (folder / "descriptor.json").write_text(dial("detail"))

    async def request(method, params=None, timeout=10.0):
        raise ToolError("engine unreachable since 12:00:00 at ws://127.0.0.1:9123 — start the WZRD engine first")

    async def run():
        async with Client(mcp) as c:
            typed = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    let p = uv * state.resolution / 2.0;\n    return vec4<f32>(p, 0.0, mask);\n}\n"
            r = await c.call_tool("upsert_effect", {"name": "ember", "wgsl": typed}, raise_on_error=False)
            assert r.is_error and "line 2" in r.content[0].text and not (fx / "ember").exists(), r.content[0].text

            r = await c.call_tool("upsert_effect", {"name": "dye", "wgsl": body, "descriptor": json.loads(dial("simplify")),
                                                    "update": True}, raise_on_error=False)
            text = r.content[0].text
            assert r.is_error and "'wash'" in text and "detail" in text and '"widget": "hidden"' in text, text
            assert (fx / "dye/descriptor.json").read_text() == dial("detail"), "a refused descriptor reached the library"

            r = await c.call_tool("upsert_effect", {"name": "ember", "path": str(draft)})
            text = r.content[0].text
            assert "app is closed" in text and "no probe band" in text and any(b.type == "image" for b in r.content), text
            assert (fx / "ember/shader.wgsl").read_text() == body and json.loads((fx / "ember/descriptor.json").read_text())["brief"] == "A wash"

    client = engine_tools._client
    client.request = request
    try:
        with patch.dict(os.environ, {"WZRD_EFFECTS_ROOT": str(fx), "WZRD_PROJECT": "show", "WZRD_PROJECTS_ROOT": str(tmp),
                                     "WZRD_MEDIA_ROOT": str(tmp / "media")}):
            asyncio.run(run())
    finally:
        del client.request
        shutil.rmtree(tmp, ignore_errors=True)


def _engine_restart():
    """An engine call that lands while the app restarts waits for the engine to come back
    (before: "engine unreachable", every agent's call in the ~35 s gap failed). A real
    client against a real WebSocket server that goes away and returns 1.5 s later."""
    import asyncio
    import json
    import socket
    import websockets
    from wzrd_mcp.engine_tools import EngineClient

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    async def engine(ws):
        async for raw in ws:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": json.loads(raw)["id"], "result": {"rev": 1}}))

    async def run():
        client = EngineClient(f"ws://127.0.0.1:{port}")
        server = await websockets.serve(engine, "127.0.0.1", port)
        assert (await client.request("scene.getState")) == {"rev": 1}
        server.close()
        await server.wait_closed()

        async def restart():
            await asyncio.sleep(1.5)
            return await websockets.serve(engine, "127.0.0.1", port)

        back = asyncio.create_task(restart())
        try:
            assert (await client.request("scene.getState")) == {"rev": 1}
        finally:
            (await back).close()

    asyncio.run(run())


def _view_media():
    """view_media is the one way to look: a video at the moments asked for (uneven, sorted, one sheet),
    a still as itself, and a shader ref rendered by `render-core --still` (a fake binary here) as the
    projector signal, a layer cropped to its target's box, with `lit` per moment and a memory's diagnosis.
    A clip effect alone runs over `clip=`; without one, and an unknown layer, are refused with the way out.
    An effect drawn on one region (`region=`), its GPU cost (`cost=`), a shader that fails among others (an
    ERROR line in its place), and with the app closed: the open show's scene.json and the effects library."""
    import asyncio
    import base64
    import io
    import json
    import sys
    import tempfile
    from pathlib import Path

    import re
    from unittest.mock import patch

    import cv2
    import numpy as np
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image
    from wzrd_mcp.server import mcp
    from wzrd_mcp import engine_tools

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_view_test_"))
    show, fx, log = tmp / "show", tmp / "fx", tmp / "seen.json"
    (show / "pack").mkdir(parents=True)
    (show / "pack" / "pack.json").write_text(json.dumps({
        "projector_resolution": [400, 200],
        "regions": [{"id": "r1", "mask": "masks/r1.png", "bbox": [200, 100, 300, 200]}]}))
    (fx / "glow").mkdir(parents=True)
    (fx / "glow" / "shader.wgsl").write_text("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }\n")
    fake = tmp / "render-core"
    fake.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
from PIL import Image
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
out = Path(arg("--out")); out.mkdir(parents=True)
scene = json.loads(Path(arg("--scene")).read_text())
Path({str(log)!r}).write_text(json.dumps({{"argv": a, "scene": scene}}))
if any(lay["effect"] == "broken" for lay in scene["layers"]):
    (out / "still.json").write_text(json.dumps({{"ok": False, "stills": [], "errors": [{{"layer": "view_broken", "line": 3, "message": "unknown identifier"}}]}}))
    sys.exit(1)
stills = []
for i, t in enumerate(arg("--at").split(",")):
    im = Image.new("RGB", (200, 100))
    im.paste((255, 200, 100), (100, 50, 100 + 10 * (i + 1), 100))  # light grows inside r1's box
    im.save(out / f"still_{{i:02}}.jpg")
    stills.append({{"at": float(t), "path": str(out / f"still_{{i:02}}.jpg")}})
(out / "still.json").write_text(json.dumps({{"ok": True, "stills": stills, "warnings": [], "errors": [],
    "gpu_ms": None if "--no-cost" in a else {{"total": 4.2, "passes": {{}}}},
    "memory_stats": {{"fx": {{"box": [0, 0, 1, 1], "samples": [], "diagnosis": "steady"}}}}}}))
""")
    fake.chmod(0o755)
    layer = {"id": "fx", "select": {"region": "r1"}, "effect": "glow", "params": {"@opacity": 0.3}}
    scene = {"version": 1, "pack": "pack", "transport": {"bpm": 90}, "layers": [layer]}

    async def request(method, params=None, timeout=10.0):
        if method == "scene.getState":
            return {"json": json.dumps(scene), "scene_dir": str(show), "leg": "design", "rev": 1}
        if method == "effect.describe":
            image = params["name"] == "grade"
            return {"name": params["name"], "inputs": [{"name": "image", "type": "image"}] if image else []}
        raise AssertionError(method)

    clip = tmp / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 32))
    for i in range(30):
        writer.write(np.full((32, 64, 3), i * 8, np.uint8))
    writer.release()
    still = tmp / "still.png"
    Image.new("RGB", (300, 150), (9, 9, 9)).save(still)

    def images(reply):
        return [Image.open(io.BytesIO(base64.b64decode(b.data))) for b in reply if b.type == "image"]

    async def run():
        async with Client(mcp) as c:
            r = (await c.call_tool("view_media", {"paths": [str(clip), str(still)], "at": [2.5, 0.1, 0.3]})).content
            assert [b.type for b in r] == ["text", "image", "text", "image"], r
            assert "sheet of 3 frames" in r[0].text and "image 300x150" in r[2].text, r[0].text
            assert images(r)[1].size == (300, 150), images(r)[1].size

            r = (await c.call_tool("view_media", {"paths": ["layer:fx"], "at": [3, 0.5, 1]})).content
            seen = json.loads(log.read_text())
            argv, sent = seen["argv"], seen["scene"]
            assert argv[argv.index("--at") + 1] == "0.5,1,3" and argv[argv.index("--surface") + 1] == "0", argv
            assert argv[argv.index("--effects") + 1] == str(fx) and "--no-cost" in argv, argv
            (one,) = sent["layers"]
            assert one["id"] == "fx" and "@opacity" not in one["params"] and sent["pack"] == str(show / "pack"), sent
            text = r[0].text
            assert "cropped to its box" in text and "sheet of 3 frames" in text and "memory 'fx': steady" in text, text
            lit = [int(v) for v in re.findall(r"(\d+)%", text.split("lit")[1])]
            assert len(lit) == 3 and lit[0] < lit[1] < lit[2], text  # the light grows across the moments

            r = (await c.call_tool("view_media", {"paths": ["design"]})).content
            sent = json.loads(log.read_text())
            moments = sent["argv"][sent["argv"].index("--at") + 1].split(",")
            assert len(moments) == 6 and float(moments[-1]) == 10, moments  # default: 6 over 10 s
            assert sent["scene"]["layers"][0]["params"] == {"@opacity": 0.3}, sent  # the design as it is

            r = (await c.call_tool("view_media", {"paths": ["effect:aurora"], "at": [1]})).content
            (one,) = json.loads(log.read_text())["scene"]["layers"]
            assert one["select"] == {"all": True} and one["effect"] == "aurora" and one["params"] == {}, one
            # params= shows an effect at other dial settings without rewriting its defaults.
            await c.call_tool("view_media", {"paths": ["effect:aurora"], "at": [1], "params": {"speed": 2}})
            seen = json.loads(log.read_text())
            (one,) = seen["scene"]["layers"]
            assert one["params"] == {"speed": 2} and "--audio" not in seen["argv"], seen
            # audio= sets what the shader hears (a missing band is 0); without it, the engine's peak.
            r = (await c.call_tool("view_media", {"paths": ["effect:aurora"], "at": [1], "audio": {"mid": 0.5}})).content
            argv = json.loads(log.read_text())["argv"]
            assert argv[argv.index("--audio") + 1] == "0,0.5,0" and "mid 0.5" in r[0].text, (argv, r[0].text)

            # A clip effect alone runs over clip= (show-room decision 14: shaders checked off the draft).
            await c.call_tool("view_media", {"paths": ["effect:grade"], "clip": str(still), "at": [1]})
            (one,) = json.loads(log.read_text())["scene"]["layers"]
            assert one["effect"] == "grade" and one["params"]["image"]["clip"] == str(still.resolve()), one

            for ref, args, why in (("effect:grade", {}, "Pass clip="), ("layer:nope", {}, "has the id or name"),
                                   ("effect:grade", {"clip": str(clip)}, "make_playable"),
                                   ("layer:fx", {"clip": str(still)}, "none in paths"),
                                   ("layer:fx", {"params": {"speed": 2}}, "none in paths"),
                                   ("layer:fx", {"audio": {"bass": 1}}, "low, mid and high"),
                                   (str(still.parent), {}, "is a folder")):
                r = await c.call_tool("view_media", {"paths": [ref], **args}, raise_on_error=False)
                assert r.is_error and why in r.content[0].text, r.content[0].text
            r = await c.call_tool("view_media", {"paths": ["layer:fx"], "at": [90]}, raise_on_error=False)
            assert r.is_error and "60 s" in r.content[0].text, r.content[0].text

            # check_frames films the same refs, in silence unless told: this one's light grows.
            r = (await c.call_tool("check_frames", {"media": "effect:aurora", "span": [1, 1.5], "fps": 10, "show": "chart"})).content
            argv = json.loads(log.read_text())["argv"]
            assert argv[argv.index("--at") + 1] == "1,1.1,1.2,1.3,1.4" and argv[argv.index("--audio") + 1] == "0,0,0", argv
            measured = json.loads(r[0].text)
            assert r[1].type == "image" and measured["frames"] == 5 and "loop_seam" not in measured["checks"], measured
            assert measured["timeline"]["light"]["low"] < measured["timeline"]["light"]["high"], measured
            r = await c.call_tool("check_frames", {"media": "effect:aurora", "span": [0, 20]}, raise_on_error=False)
            assert r.is_error and "240" in r.content[0].text, r.content[0].text

            # One target, not every region at once (overlapping regions add up), and its cost when asked.
            r = (await c.call_tool("view_media", {"paths": ["effect:aurora"], "at": [1], "region": "r1", "cost": True})).content
            seen = json.loads(log.read_text())
            assert seen["scene"]["layers"][0]["select"] == {"region": "r1"} and "--no-cost" not in seen["argv"], seen
            assert "cropped to its box" in r[0].text and "gpu cost: ~4.2 ms" in r[0].text, r[0].text
            # A shader that won't compile is a line in its place; the others still show.
            r = (await c.call_tool("view_media", {"paths": ["effect:aurora", "effect:broken"], "at": [1]})).content
            assert [b.type for b in r] == ["text", "image", "text"], r
            assert r[2].text.startswith("ERROR effect:broken") and "unknown identifier" in r[2].text, r[2].text

            # The app closed: no engine answers, so the open show's files stand in for it.
            (show / "scene.json").write_text(json.dumps(scene))
            async def unreachable(method, params=None, timeout=10.0):
                raise ToolError("engine unreachable since 12:00:00 at ws://127.0.0.1:9123")
            client.request = unreachable
            r = (await c.call_tool("view_media", {"paths": ["effect:glow", "layer:fx"], "at": [1]})).content
            assert [b.type for b in r] == ["text", "image", "text", "image"], r
            assert all("the app is closed" in b.text for b in r if b.type == "text"), r
            assert json.loads(log.read_text())["scene"]["pack"] == str(show.resolve() / "pack")

    client = engine_tools._client
    client.request = request
    try:
        with patch.dict(os.environ, {"WZRD_RENDER_CORE": str(fake), "WZRD_EFFECTS_ROOT": str(fx), "WZRD_PROJECT": "show",
                                     "WZRD_PROJECTS_ROOT": str(tmp), "WZRD_MEDIA_ROOT": str(tmp / "media")}):
            asyncio.run(run())
    finally:
        del client.request
        shutil.rmtree(tmp, ignore_errors=True)


def test_textureflow():
    """texture_flow's backend switch: the default Modal path (Modal mocked) and
    backend="local" against a fake job server speaking the local wire contract
    v1 (health, multipart submit, long-poll, result + files, cancel, 400, 401,
    unreachable, timeout, server-side error), the
    spec the tool is generated from (tf_spec: cache vs snapshot, background
    refresh, recipe args the spec doesn't know), and draft → finish (spec
    2.2.0's draft / finish_from: request_id in the record + filename, the
    finish on the draft's backend, lineage)."""
    import asyncio
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    import modal
    from aiohttp import web
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from wzrd_mcp import hub, jobs, library, tf_spec
    from wzrd_mcp.server import mcp
    from wzrd_mcp import tools  # after the server (import order)

    _require(TEST_DAY_IMAGE)
    tmp = Path(tempfile.mkdtemp(prefix="wzrd_tf_"))
    unset = ("TEXTUREFLOW_BACKEND", "TEXTUREFLOW_APP", "WZRD_MODAL_ENV", "TEXTUREFLOW_LOCAL_URL",
             "TEXTUREFLOW_LOCAL_TOKEN", "WZRD_RECIPES_ROOT", "TEXTUREFLOW_LOCAL_SSH", "TEXTUREFLOW_MODAL_SLOTS")
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"), **dict.fromkeys(unset))
    saved_modal = (modal.Cls.from_name, modal.Function.from_name, modal.Dict.from_name)
    mp4 = tmp / "tiny.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8", "-t", "1",
                    "-pix_fmt", "yuv420p", str(mp4)], check=True)
    video = mp4.read_bytes()
    names = ("output_video", "first_pass_video", "control_signal_preview", "mapping_motion_preview")
    timings = {"prep_s": 0.1, "queue_s": 0.0, "render_s": 20.0, "total_s": 21.0, "cold_start": False,
               "boot_s": None, "restore_s": None}
    base = {"draft": dict(use_upscale=False, upscale_esrgan=False)}
    style = os.path.abspath(TEST_DAY_IMAGE)
    rendered = set(names) | {"seed", "params", "request_id", "timings", "clip", "job"}
    rids = iter(range(1, 1000))

    q7 = {"stage_s": {"styles": 0.5, "sample": 9.0, "vae_decode": 1.0, "rife": 2.0, "encode": 1.5},
          "size": [640, 368], "final_size": [1920, 1080], "n_frames": 48, "n_output_frames": 192, "steps": 10}

    def tf_info(args: dict, rid: str, **extra) -> dict:
        """`info` as the server sends it: spec ≥ 2.2.0 servers (args carry draft / finish_from)
        add the stage + the bundle; older ones send neither (WZRD must cope with both)."""
        extra = {**q7, **extra}
        if not ({"draft", "finish_from"} & set(args)):
            return extra
        src = args.get("finish_from") or rid
        info = {**extra, "stage": "finish" if args.get("finish_from") else "draft" if args.get("draft") else "full",
                "draft": {"id": src, "expires_at": "2099-01-01T00:00:00Z", "bytes": 1}}
        return {**info, "finished_from": src} if args.get("finish_from") else info

    # -- Modal, mocked -----------------------------------------------------
    modal_calls: list = []

    def no_modal(*a, **kw):
        raise AssertionError(f"Modal was called: {a} {kw}")

    modal_gate: dict = {"event": None}  # an asyncio.Event: Modal renders block until it is set
    modal_kw: list = []  # the extra spawn kwargs (progress_key) per spawn

    class FakeCall:
        object_id = "fc-test"

        def __init__(self, args, files):
            self.args, self.files = args, files
            self.get, self.cancel = self, self

        async def aio(self):  # get.aio() / cancel.aio()
            if modal_gate["event"] is not None:
                await modal_gate["event"].wait()
            rid = f"tf-modal-{next(rids)}"
            return {"request_id": rid, "params": {"seed": 1111, **self.args},
                    "info": tf_info(self.args, rid, app="textureflow"), "timings": timings,
                    "outputs": {n: {"filename": f"{n}.mp4", "bytes": video, "mime": "video/mp4"}
                                for n in names}}

    class FakeSpawn:
        async def aio(self, args, files, **kw):
            modal_calls.append(("render", args, files))
            modal_kw.append(kw)
            return FakeCall(args, files)

    dict_reads: list = []

    class FakeDict:  # Modal Dict `textureflow-progress`: a scripted sequence of progress values
        script = [None, {"stage": "started", "cold_start": False, "t": 0},
                  {"stage": "styles", "step": None, "total": None, "t": 1},
                  {"stage": "KSampler", "step": 2, "total": 10, "t": 2}]

        def __init__(self, *a, **kw):
            dict_reads.append(("from_name", a, kw))
            self.get, self.pop = self._Get(), self._Pop()

        class _Get:
            async def aio(self, key):
                dict_reads.append(("get", key))
                n = sum(1 for r in dict_reads if r[0] == "get")
                return FakeDict.script[min(n, len(FakeDict.script)) - 1]

        class _Pop:
            async def aio(self, key):
                dict_reads.append(("pop", key))

    class FakeCls:
        def __init__(self, *a, **kw):
            modal_calls.append(("cls", a, kw))

        def __call__(self):
            self.render = type("R", (), {"spawn": FakeSpawn()})()
            return self

    # -- the fake local job server (wire contract v1) ----------------------
    TOKEN, GPU = "s3cret", "NVIDIA GeForce RTX 3090"
    srv = {"jobs": {}, "submits": [], "cancels": [], "requests": 0, "worker": "ready", "legacy": False,
           "orders": [], "go": set()}

    @web.middleware
    async def auth(request, handler):
        srv["requests"] += 1
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def health(request):
        return web.json_response({"ok": True, "gpu": GPU, "busy": False, "queue": 0, "worker": srv["worker"],
                                  "commit": "abc123", "vram_free_gb": 23.1})

    async def submit(request):
        args, files, meta = None, {}, None
        reader = await request.multipart()
        async for part in reader:
            if part.name == "args":
                assert part.headers.get("Content-Type") == "application/json", part.headers
                args = json.loads(await part.text())
            elif part.name == "meta" and not srv["legacy"]:
                meta = json.loads(await part.text())
            elif part.name == "meta":  # a server before the queue routes
                return web.json_response({"error": "unexpected multipart part 'meta' (want 'args' and 'file')"},
                                         status=400)
            else:
                assert part.name == "file", part.name
                files[part.filename] = bytes(await part.read())
        if args.get("n_steps") == 99:
            return web.json_response({"error": "n_steps: 99 is outside 4-14"}, status=400)
        srv["n"] = srv.get("n", 0) + 1
        jid = f"lj{srv['n']}"
        script = {666: "hold", 13: "fail", 777: "wait"}.get(args.get("seed"), "ok")
        down = srv["worker"] == "down"  # accepted, but failed at once
        srv["jobs"][jid] = {"state": "error" if down else "queued", "script": script, "polls": 0,
                            "args": args, "changed": asyncio.Event(), "meta": meta or {},
                            "error": "render worker is down" if down else None}
        srv["submits"].append({"job_id": jid, "args": args, "files": files, "meta": meta})
        return web.json_response({"job_id": jid, "queue_position": qpos(jid)})

    def queued_ids():
        order = srv.get("order") or []
        q = [j for j, x in srv["jobs"].items() if x["state"] == "queued"]
        return [j for j in order if j in q] + [j for j in q if j not in order]

    def qpos(jid):
        q = queued_ids()
        return q.index(jid) if jid in q else None

    def status_doc(jid, job):
        running = job["state"] == "running"
        return {"job_id": jid, "state": job["state"], "stage": "KSampler" if running else None,
                "step": job["polls"] if running else None, "total": 3 if running else None,
                "queue_position": qpos(jid) if job["state"] == "queued" else 0 if running else None,
                "error": (job["error"] or "CUDA out of memory") if job["state"] == "error" else None}

    async def status(request):
        jid = request.match_info["jid"]
        job = srv["jobs"].get(jid)
        if not job:
            return web.json_response({"error": "unknown job"}, status=404)
        assert 0 <= float(request.query.get("wait", 0)) <= 60
        if job["state"] in ("queued", "running"):
            if job["script"] == "wait" and job["state"] == "queued" and jid not in srv["go"]:
                await asyncio.sleep(0.05)
                return web.json_response(status_doc(jid, job))
            if job["script"] == "hold" and job["state"] == "running":
                try:  # long-poll until something changes (cancel), capped short for the test
                    await asyncio.wait_for(job["changed"].wait(), 1.0)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(0.02)
                job["polls"] += 1
                job["state"] = ("running" if job["polls"] < 3 or job["script"] == "hold"
                                else "error" if job["script"] == "fail" else "done")
        return web.json_response(status_doc(jid, job))

    async def result(request):
        jid = request.match_info["jid"]
        job = srv["jobs"][jid]
        if job["state"] != "done":
            return web.json_response({"error": "not done", "state": job["state"]}, status=409)
        return web.json_response({
            "request_id": f"req-{jid}", "params": {"seed": 4242, **job["args"]},
            "info": tf_info(job["args"], f"req-{jid}", app="textureflow-local", gpu=GPU),
            "timings": {**timings, "queue_s": 1.5, "cold_start": True},
            "outputs": {n: {"filename": f"{n}.mp4", "mime": "video/mp4",
                            "url": f"/v1/jobs/{jid}/files/{n}"} for n in names}})

    async def files(request):
        assert request.match_info["name"] in names
        return web.Response(body=video, content_type="video/mp4")

    async def cancel(request):
        jid = request.match_info["jid"]
        job = srv["jobs"][jid]
        srv["cancels"].append(jid)
        if job["state"] == "queued":
            job["state"] = "cancelled"
        elif job["state"] == "running":  # answers "running"; cancelled once the worker stops
            async def stop():
                await asyncio.sleep(0.1)
                job["state"] = "cancelled"
                job["changed"].set()
            asyncio.get_running_loop().create_task(stop())
        return web.json_response({"job_id": jid, "state": job["state"]})

    async def queue(request):
        if srv["legacy"]:
            return web.json_response({"error": "not found"}, status=404)
        doc = lambda j: {**status_doc(j, srv["jobs"][j]), "client": srv["jobs"][j]["meta"].get("client"),  # noqa: E731
                         "label": srv["jobs"][j]["meta"].get("label"), "created_at": 0, "started_at": None}
        running = [j for j, x in srv["jobs"].items() if x["state"] == "running"]
        return web.json_response({"running": doc(running[0]) if running else None,
                                  "queued": [doc(j) for j in queued_ids()], "worker": srv["worker"],
                                  "gpu_holder": None})

    async def queue_order(request):
        if srv["legacy"]:
            return web.json_response({"error": "not found"}, status=404)
        order = (await request.json())["order"]
        srv["orders"].append(order)
        srv["order"] = order
        return web.json_response({"order": queued_ids()})

    app = web.Application(middlewares=[auth])
    app.add_routes([web.get("/v1/queue", queue), web.post("/v1/queue/order", queue_order),
                    web.get("/v1/health", health), web.post("/v1/render", submit),
                    web.get("/v1/jobs/{jid}", status), web.get("/v1/jobs/{jid}/result", result),
                    web.get("/v1/jobs/{jid}/files/{name}", files),
                    web.post("/v1/jobs/{jid}/cancel", cancel)])

    async def call(c, tool, args):
        r = await c.call_tool(tool, args)
        return json.loads(r.content[0].text)

    async def refused(c, tool, args, *needles):
        try:
            await c.call_tool(tool, args)
        except ToolError as exc:
            for n in needles:
                assert n in str(exc), (n, str(exc))
            return str(exc)
        raise AssertionError(f"{tool}({args}) was accepted")

    async def run():
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}"

        async def silent(reader, writer):  # accepts, never answers: the 2 s health timeout
            await asyncio.sleep(30)
        mute = await asyncio.start_server(silent, "127.0.0.1", 0)
        mute_url = f"http://127.0.0.1:{mute.sockets[0].getsockname()[1]}"
        try:
            async with Client(mcp) as c:
                await hub.run_tool("set_project", {"name": "tf-t"})
                library.set_selection({"project": "tf-t"})

                # 1. backend unset → today's Modal call, exactly.
                modal.Cls.from_name = FakeCls
                res_m = await call(c, "texture_flow", {"images": [style], **base["draft"]})
                assert modal_calls[0] == ("cls", ("textureflow", "TextureFlow"), {"environment_name": "wzrd"})
                _, sent_m, files_m = modal_calls[1]
                assert set(sent_m) == {"images", "use_upscale", "upscale_esrgan"}, sent_m
                assert rendered | {"spend"} <= set(res_m), set(res_m)
                rec = library.render(res_m["output_video"])["record"]
                assert rec["est_usd"] > 0 and rec["args"]["model"] == "textureflow (TextureFlow)", rec
                assert "backend" not in rec["args"], rec["args"]
                # a pre-2.2.0 server: the id is kept and names the file, no bundle
                assert rec["textureflow"] == {
                    "request_id": res_m["request_id"], "backend": "modal", "stage": "full", "draft": None,
                    "params": res_m["params"], "stage_s": q7["stage_s"], "gpu": None, "first_pass_size": [640, 368],
                    "output_size": [1920, 1080], "n_frames": 48, "n_output_frames": 192, "steps": 10,
                    "timings": timings}, rec["textureflow"]  # Q7: the ETA's training data
                assert modal_kw[-1] == {}  # the snapshot claims no capabilities: no progress_key
                j = jobs.get(res_m["job"])
                assert j["backend"] == "modal" and j["pinned"] is False and j["lane_pos"] is None, j
                assert j["progress"]["phase"] == "saving" and j["progress"]["pct"] == 1.0, j["progress"]
                assert Path(res_m["output_video"]).name == f"texture_flow_{res_m['request_id']}.mp4"
                assert "draft" not in res_m
                assert library.query_one("SELECT remote FROM jobs WHERE id=?", (res_m["job"],))["remote"] == "modal|fc-test"
                assert srv["requests"] == 0
                assert jobs.estimate("texture_flow", base["draft"]) > 0
                assert jobs.estimate("texture_flow", {"backend": "local"}) == 0

                # 2. local: never Modal; missing config / bad backend are clear errors.
                modal.Cls.from_name = modal.Function.from_name = no_modal
                await refused(c, "texture_flow", {"images": [style], "backend": "local"}, "TEXTUREFLOW_LOCAL_URL")
                await refused(c, "texture_flow", {"images": [style], "backend": "gpu"}, "'modal'", "'local'")
                os.environ["TEXTUREFLOW_LOCAL_URL"] = url
                await refused(c, "texture_flow", {"images": [style], "backend": "local"}, "TEXTUREFLOW_LOCAL_TOKEN")
                os.environ["TEXTUREFLOW_LOCAL_TOKEN"] = "wrong"
                await refused(c, "texture_flow", {"images": [style], "backend": "local"}, "401", "TEXTUREFLOW_LOCAL_TOKEN")
                os.environ["TEXTUREFLOW_LOCAL_TOKEN"] = TOKEN

                # 3. local happy path: same args + files on the wire, same response, $0.
                res_l = await call(c, "texture_flow", {"images": [style], **base["draft"], "backend": "local"})
                sub = srv["submits"][-1]
                assert sub["args"] == sent_m and sub["files"] == files_m, (sub["args"], sent_m)
                assert set(res_l) == set(res_m) - {"spend"}, set(res_l) ^ set(res_m)
                assert res_l["seed"] == 4242 and res_l["timings"]["queue_s"] == 1.5
                assert all(Path(res_l[n]).read_bytes() == video for n in names[1:])  # previews: untagged copies
                assert Path(res_l["output_video"]).stat().st_size > 0 and Path(res_l["clip"]).is_file()
                rec = library.render(res_l["output_video"])["record"]
                assert rec["est_usd"] == 0 and rec["args"]["model"] == f"textureflow-local (TextureFlow, {GPU})", rec
                assert rec["args"]["backend"] == "local" and rec["args"]["seed"] == 4242
                row = library.query_one("SELECT remote, est_usd FROM jobs WHERE id=?", (res_l["job"],))
                assert row["remote"] == f"local|{sub['job_id']}" and row["est_usd"] == 0, dict(row)

                # 4. TEXTUREFLOW_BACKEND=local is the default; backend="modal" still overrides it.
                os.environ["TEXTUREFLOW_BACKEND"] = "local"
                n = len(srv["submits"])
                await call(c, "texture_flow", {"images": [style], **base["draft"]})
                assert len(srv["submits"]) == n + 1
                modal.Cls.from_name = FakeCls
                await call(c, "texture_flow", {"images": [style], **base["draft"], "backend": "modal"})
                assert len(srv["submits"]) == n + 1 and modal_calls[-1][0] == "render"
                modal.Cls.from_name = no_modal
                del os.environ["TEXTUREFLOW_BACKEND"]

                # 5. validation (400) passes the server's text through; nothing queued.
                n = len(srv["jobs"])
                msg = await refused(c, "texture_flow", {"images": [style], "n_steps": 99, "backend": "local"})
                assert msg == "n_steps: 99 is outside 4-14" and len(srv["jobs"]) == n, msg
                # a render that fails on the desktop
                await refused(c, "texture_flow", {"images": [style], "seed": 13, "backend": "local"},
                              "CUDA out of memory")

                # 6. cancelling (the app's ✕) stops the desktop render; the job reads cancelled.
                started = await call(c, "texture_flow", {"images": [style], "seed": 666, "backend": "local",
                                                         "wait": False})
                job = started["job"]
                for _ in range(200):
                    row = library.query_one("SELECT remote FROM jobs WHERE id=?", (job,))
                    if row["remote"] and srv["jobs"][row["remote"].split("|")[1]]["state"] == "running":
                        break
                    await asyncio.sleep(0.02)
                jid = row["remote"].split("|")[1]
                out = await jobs.cancel(job)
                assert out["status"] == "cancelled" and out["remote_cancel"] == "local", out
                for _ in range(50):
                    if srv["jobs"][jid]["state"] == "cancelled":
                        break
                    await asyncio.sleep(0.02)
                assert srv["cancels"] == [jid] and srv["jobs"][jid]["state"] == "cancelled"
                assert await jobs._cancel_remote(f"local|{jid}") == "local"  # a lost job's path

                # 7. worker booting = up (the job queues); down = refused before it's sent, with the
                #    health probe's VRAM in the reason (the server's own error names no cause).
                srv["worker"] = "booting"
                await call(c, "texture_flow", {"images": [style], **base["draft"], "backend": "local"})
                from wzrd_mcp import tf_queue

                srv["worker"] = "down"
                tf_queue.S.local.health_t = 0
                n_sub = len(srv["submits"])
                await refused(c, "texture_flow", {"images": [style], "backend": "local"},
                              "worker is down", "VRAM", 'backend="modal"')
                assert len(srv["submits"]) == n_sub, "a down worker's job was sent anyway"
                srv["worker"] = "ready"
                tf_queue.S.local.health_t = 0

                # 8. desktop off (refused) / not answering (timeout): fast, clear, nothing sent.
                n = srv["requests"]
                for dead in (f"http://127.0.0.1:{_free_port()}", mute_url):
                    os.environ["TEXTUREFLOW_LOCAL_URL"] = dead
                    t0 = time.perf_counter()
                    await refused(c, "texture_flow", {"images": [style], "backend": "local"},
                                  "unreachable", "desktop on", dead)
                    assert time.perf_counter() - t0 < 3.0, (dead, time.perf_counter() - t0)
                assert srv["requests"] == n

                # 9. the spec: the schema is the spec's args + WZRD's own; a recipe arg
                # the spec doesn't know is dropped with a warning, not sent.
                snap = json.loads(tf_spec.SNAPSHOT_PATH.read_text())["spec"]
                tool = next(t for t in await c.list_tools() if t.name == "texture_flow")
                own = {"region", "allow_over_cap", "playable", "recipe", "backend", "dest", "wait"}
                assert set(tool.inputSchema["properties"]) == set(snap["parameters"]) | own, tool.inputSchema
                assert "Range 256-3840, step 2. Default 1920." in tool.inputSchema["properties"]["output_width"]["description"]
                rdir = tmp / "recipes" / "old-look"
                rdir.mkdir(parents=True)
                # A pre-v2 recipe kept its size only in source.size (as width/height): it renders at it.
                (rdir / "recipe.json").write_text(json.dumps(
                    {"schema": 1, "name": "old-look", "images": [style], "args": {"n_steps": 4, "cfg_scale": 3},
                     "source": {"size": [384, 384]}}))
                os.environ["WZRD_RECIPES_ROOT"] = str(tmp / "recipes")
                modal.Cls.from_name = FakeCls
                res_r = await call(c, "texture_flow", {"recipe": "old-look", **base["draft"]})
                sent_r = modal_calls[-1][1]
                assert "cfg_scale" not in sent_r and sent_r["n_steps"] == 4, sent_r
                assert (sent_r["output_width"], sent_r["output_height"]) == (384, 384), sent_r
                assert "cfg_scale" in res_r["warnings"][0], res_r.get("warnings")
                # An odd saved size is off the spec's step (2): snapped down onto it, with a warning.
                (tmp / "recipes" / "odd-look").mkdir()
                (tmp / "recipes" / "odd-look" / "recipe.json").write_text(json.dumps(
                    {"schema": 1, "name": "odd-look", "images": [style], "args": {"n_steps": 4},
                     "source": {"size": [385, 257]}}))
                res_o = await call(c, "texture_flow", {"recipe": "odd-look", **base["draft"]})
                assert (modal_calls[-1][1]["output_width"], modal_calls[-1][1]["output_height"]) == (384, 256)
                assert any("384x256" in w for w in res_o.get("warnings") or []), res_o.get("warnings")
                # A recipe saved now renders at the size it was saved with; the caller's size wins.
                assert set(tf_spec.OUTPUT_SIZE) <= set(snap["parameters"]), "the size args left the spec"
                sized = await call(c, "texture_flow", {"images": [style], "output_width": 640, "output_height": 360,
                                                       **base["draft"]})
                saved = await call(c, "save_recipe", {"name": "sized", "from_clip": sized["output_video"],
                                                      "when_to_use": "test"})
                rec_json = json.loads((Path(saved["dir"]) / "recipe.json").read_text())
                assert rec_json["source"]["size"] == [640, 360], rec_json["source"]
                await call(c, "texture_flow", {"recipe": "sized", **base["draft"]})
                assert (modal_calls[-1][1]["output_width"], modal_calls[-1][1]["output_height"]) == (640, 360)
                await call(c, "texture_flow", {"recipe": "sized", "output_width": 512, **base["draft"]})
                assert modal_calls[-1][1]["output_width"] == 512, modal_calls[-1][1]
                # the job's ETA group reads the output size
                keys = {r["id"]: r["size_key"] for r in library.query("SELECT id, size_key FROM jobs")}
                assert keys[sized["job"]] != keys[res_m["job"]], (keys[sized["job"]], keys[res_m["job"]])
                modal.Cls.from_name = no_modal

                # 10. draft → pick → finish against a spec-2.2.0 tool (the arg spec gains draft +
                # finish_from; the tool is re-generated from it, as a hub restart would).
                spec22 = json.loads(json.dumps(snap))
                spec22["parameters"]["draft"] = {"type": "boolean", "default": False, "description": "Draft."}
                spec22["parameters"]["finish_from"] = {"type": "string", "default": "", "description": "Finish."}
                tf_spec._current = tf_spec.Loaded({"app": "textureflow", "git_sha": "t", "spec": spec22}, "test")
                tools._tf_tool()
                tool = next(t for t in await c.list_tools() if t.name == "texture_flow")
                assert {"draft", "finish_from"} <= set(tool.inputSchema["properties"])
                assert "or finish_from is set" in tool.inputSchema["properties"]["images"]["description"]
                modal.Cls.from_name = FakeCls
                draft = await call(c, "texture_flow", {"images": [style], "draft": True})
                assert modal_calls[-1][1] == {"images": [Path(style).name], "draft": True}, modal_calls[-1][1]
                rid = draft["request_id"]
                assert draft["draft"] == {"id": rid, "expires_at": "2099-01-01T00:00:00Z"}, draft.get("draft")
                assert Path(draft["output_video"]).name == f"texture_flow_{rid}.mp4"
                d_rec = library.render(draft["output_video"])
                assert d_rec["record"]["textureflow"]["stage"] == "draft" and d_rec["record"]["args"]["draft"] is True
                assert jobs.estimate("texture_flow", {"images": [style], "draft": True}) == tools._TF_EST_DRAFT_USD
                assert jobs.estimate("texture_flow", {"finish_from": rid}) == tools._TF_EST_FINISH_USD
                # the finish: one string, no files; lineage + the draft's settings in its record
                fin = await call(c, "texture_flow", {"finish_from": rid, "upscale_esrgan": False})
                assert modal_calls[-1][1:] == ({"finish_from": rid, "upscale_esrgan": False}, {}), modal_calls[-1]
                f_rec = library.render(fin["output_video"])
                assert f_rec["parent"] == d_rec["id"], (f_rec["parent"], d_rec["id"])
                tf = f_rec["record"]["textureflow"]
                assert tf["stage"] == "finish" and tf["finished_from"] == rid and tf["backend"] == "modal", tf
                assert f_rec["record"]["args"]["images"] == [style] and "draft" not in f_rec["record"]["args"]
                assert fin["finished_from"] == rid
                await refused(c, "texture_flow", {"finish_from": rid, "images": [style]}, "finish_from takes no images")
                # a local draft finishes on the desktop, whatever the default backend; Modal is never asked
                modal.Cls.from_name = no_modal
                os.environ["TEXTUREFLOW_LOCAL_URL"] = url  # §8 left a dead one
                ldraft = await call(c, "texture_flow", {"images": [style], "draft": True, "backend": "local"})
                lrid = ldraft["request_id"]
                assert library.render(ldraft["output_video"])["record"]["textureflow"]["backend"] == "local"
                assert jobs.estimate("texture_flow", {"finish_from": lrid}) == 0
                lfin = await call(c, "texture_flow", {"finish_from": lrid})
                assert srv["submits"][-1]["args"] == {"finish_from": lrid} and srv["submits"][-1]["files"] == {}
                assert library.render(lfin["output_video"])["parent"] == library.render(ldraft["output_video"])["id"]
                await refused(c, "texture_flow", {"finish_from": lrid, "backend": "modal"}, "backend='local'")
                # the draft's mp4 deleted: the finish still links to it by render id
                Path(draft["output_video"]).unlink()
                library.index_file(draft["output_video"])
                modal.Cls.from_name = FakeCls
                fin2 = await call(c, "texture_flow", {"finish_from": rid})
                assert library.render(fin2["output_video"])["parent"] == d_rec["id"]
                modal.Cls.from_name = no_modal

                # 11. the render queue (docs/TODO/textureflow-render-queue.md), through the hub's /api routes:
                # the Modal lane (1 slot here), reorder, cancel a queued job, move to local, a pinned finish.
                import httpx
                from wzrd_mcp import textureflow_local, tf_queue  # noqa: F401
                api = httpx.AsyncClient(transport=httpx.ASGITransport(app=mcp.http_app(transport="streamable-http")),
                                        base_url="http://hub")

                async def get(path):
                    r = await api.get(path)
                    assert r.status_code == 200, (path, r.text)
                    return r.json()

                async def post(path, body, status=200):
                    r = await api.post(path, json=body)
                    assert r.status_code == status, (path, r.status_code, r.text)
                    return r.json()

                async def until(pred, what, timeout=15.0):
                    t_end = time.perf_counter() + timeout
                    while not pred():
                        assert time.perf_counter() < t_end, f"timed out waiting for {what}"
                        await asyncio.sleep(0.05)

                def st(j):
                    return jobs.get(j)["status"]

                def mp4_of(j):
                    return next(o for o in jobs.get(j)["outputs"] if o.endswith(".mp4"))

                modal.Cls.from_name = FakeCls  # Modal slots: default 1
                modal_gate["event"] = asyncio.Event()
                n_render = sum(1 for x in modal_calls if x[0] == "render")
                a, b, d = [(await call(c, "texture_flow", {"images": [style], **base["draft"], "seed": 100 + i,
                                                            "wait": False}))["job"] for i in range(3)]
                await until(lambda: st(a) == "running" and st(b) == st(d) == "queued", "the Modal lane")
                assert [jobs.get(x)["lane_pos"] for x in (b, d)] == [0, 1]
                jb = jobs.get(b)
                assert jb["progress"]["phase"] == "queued" and jb["progress"]["eta_s"] > 0 and jb["backend"] == "modal"
                assert jobs.get(d)["progress"]["eta_s"] > jb["progress"]["eta_s"]  # waits for one more ahead
                assert [x["job"] for x in (await get("/api/tf/queue"))["modal"]] == [a, b, d]
                be = await get("/api/tf/backends")
                assert be["modal"] == {"state": "ready", "slots": 1, "max_slots": 3, "running": 1, "queued": 2}, be["modal"]
                assert (await post("/api/jobs/reorder", {"backend": "modal", "order": [d, "j_nope"]}))["order"] == [d, b]
                assert jobs.get(d)["lane_pos"] == 0 and jobs.get(b)["lane_pos"] == 1
                assert (await post("/api/jobs/cancel", {"job": b}))["status"] == "cancelled"
                jobs.set_daily_cap(0.0)
                moved = await post("/api/jobs/move", {"job": d, "backend": "local"})  # $0: no cap check
                jobs.set_daily_cap(20.0)
                assert moved["backend"] == "local" and moved["est_usd"] == 0 and moved["args"]["backend"] == "local"
                await until(lambda: st(d) == "done", "the moved job")
                modal_gate["event"].set()
                await until(lambda: st(a) == "done", "the running Modal job")
                assert [x[1].get("seed") for x in modal_calls if x[0] == "render"][n_render:] == [100]  # b, d never spawned
                rec = library.render(mp4_of(d))["record"]
                assert rec["textureflow"]["backend"] == "local" and rec["args"]["backend"] == "local", rec["args"]
                # a finish is pinned to its draft's backend
                modal_gate["event"] = asyncio.Event()
                hold = (await call(c, "texture_flow", {"images": [style], **base["draft"], "wait": False}))["job"]
                fq = (await call(c, "texture_flow", {"finish_from": rid, "wait": False}))["job"]
                await until(lambda: st(fq) == "queued", "the queued finish")
                assert jobs.get(fq)["pinned"] is True
                err = await post("/api/jobs/move", {"job": fq, "backend": "local"}, 400)
                assert "can't move" in err["error"], err
                await post("/api/jobs/move", {"job": hold, "backend": "local"}, 400)  # running: not queued
                modal_gate["event"].set()
                await until(lambda: st(fq) == "done" and st(hold) == "done", "the finish")
                modal_gate["event"] = None

                # 11b. Modal slots are an operator setting (library.db, 1..3); lowering never cancels a running job.
                be = (await get("/api/tf/backends"))["modal"]
                assert (be["slots"], be["max_slots"]) == (1, 3), be
                for bad in (0, 4, 1.5, "2"):
                    await post("/api/tf/modal", {"slots": bad}, 400)
                modal_gate["event"] = asyncio.Event()
                s3 = [(await call(c, "texture_flow", {"images": [style], **base["draft"], "wait": False}))["job"]
                      for _ in range(3)]
                await until(lambda: [st(x) for x in s3] == ["running", "queued", "queued"], "1 slot")
                assert (await post("/api/tf/modal", {"slots": 2}))["slots"] == 2
                await until(lambda: [st(x) for x in s3] == ["running", "running", "queued"], "2 slots")
                assert library.get_setting("tf_modal_slots") == 2
                await post("/api/tf/modal", {"slots": 1})
                await asyncio.sleep(0.3)
                assert [st(x) for x in s3] == ["running", "running", "queued"]  # both keep running
                modal_gate["event"].set()
                await until(lambda: all(st(x) == "done" for x in s3), "the lane drains")
                modal_gate["event"] = None

                # 12. the local lane = the desktop server's queue: meta, lane_pos incl. another client's job,
                # reorder forwarded (foreign jobs keep their place), move local → Modal cancels the server job.
                srv["jobs"]["lab1"] = {"state": "queued", "script": "wait", "polls": 0, "args": {}, "error": None,
                                       "changed": asyncio.Event(), "meta": {"client": "lab", "label": "explore02"}}
                l1, l2 = [(await call(c, "texture_flow", {"images": [style], **base["draft"], "seed": 777,
                                                          "backend": "local", "wait": False}))["job"] for _ in range(2)]
                await until(lambda: jobs.get(l2)["lane_pos"] == 2 and jobs.get(l1)["lane_pos"] == 1, "server positions")
                assert st(l1) == "queued" and jobs.get(l1)["progress"]["phase"] == "queued"
                assert srv["submits"][-1]["meta"] == {"client": "wzrd", "label": "day.jpg"}, srv["submits"][-1]["meta"]
                sid = {j: library.query_one("SELECT remote FROM jobs WHERE id=?", (j,))["remote"].split("|")[1]
                       for j in (l1, l2)}
                view = (await get("/api/tf/queue"))["local"]
                assert view[0]["foreign"] is True and view[0]["client"] == "lab" and view[0]["job_id"] == "lab1"
                assert [v.get("job") for v in view[1:]] == [l1, l2], view
                assert (await post("/api/jobs/reorder", {"backend": "local", "order": [l2, l1]}))["order"] == [l2, l1]
                assert srv["orders"][-1] == ["lab1", sid[l2], sid[l1]], srv["orders"]
                assert jobs.get(l2)["lane_pos"] == 1
                await post("/api/jobs/move", {"job": l1, "backend": "modal"})
                assert sid[l1] in srv["cancels"]
                await until(lambda: st(l1) == "done", "local → Modal")
                rec = library.render(mp4_of(l1))["record"]
                assert rec["textureflow"]["backend"] == "modal" and rec["args"]["backend"] == "modal"
                assert modal_calls[-1][1]["seed"] == 777
                srv["go"] |= {sid[l2]}
                await until(lambda: st(l2) == "done", "the reordered local job")
                del srv["jobs"]["lab1"]

                # 13. an older server (no meta part, no /v1/queue): resent without meta, the view falls back,
                # reorder refuses.
                srv["legacy"] = True
                old = (await call(c, "texture_flow", {"images": [style], **base["draft"], "seed": 777,
                                                      "backend": "local", "wait": False}))["job"]
                await until(lambda: st(old) == "queued" and jobs.get(old)["lane_pos"] == 0, "legacy submit")
                assert srv["submits"][-1]["meta"] is None and textureflow_local._meta_ok is False
                assert [v.get("job") for v in (await get("/api/tf/queue"))["local"]] == [old]
                err = await post("/api/jobs/reorder", {"backend": "local", "order": [old]}, 400)
                assert "older version" in err["error"], err
                srv["go"].add(library.query_one("SELECT remote FROM jobs WHERE id=?", (old,))["remote"].split("|")[1])
                await until(lambda: st(old) == "done", "legacy job")
                srv["legacy"], textureflow_local._meta_ok = False, True

                # 14. desktop unreachable: the job is held in the hub (no fail-fast once SSH is set), the
                # lane reads off → service_down → `textureflow-ctl start` over ssh (once) → submitted.
                ctl_calls: list = []
                desk = {"service": "off"}

                def fake_ctl(argv):
                    ctl_calls.append(argv)
                    if desk["service"] == "off":
                        return subprocess.CompletedProcess(argv, 255, "", "ssh: connect to host beast: timed out")
                    result = "ok"
                    if argv[-1].endswith(" start"):
                        desk["service"], result = "active", "started"
                        os.environ["TEXTUREFLOW_LOCAL_URL"] = url  # the service comes up
                    return subprocess.CompletedProcess(argv, 0, json.dumps(
                        {"result": result, "service": desk["service"], "gpu_lock": "free", "holder": None,
                         "want": False, "health": None, "detail": None}) + "\n", "")

                saved_ctl, saved_poll = tf_queue.run_ctl, tf_queue.HOLD_POLL_S
                tf_queue.run_ctl, tf_queue.HOLD_POLL_S = fake_ctl, 0.05
                os.environ["TEXTUREFLOW_LOCAL_SSH"] = "beast"
                os.environ["TEXTUREFLOW_LOCAL_URL"] = f"http://127.0.0.1:{_free_port()}"
                try:
                    tf_queue.S.local.health_t = tf_queue.S.local.ctl_t = 0
                    assert (await get("/api/tf/backends"))["local"]["state"] == "off"
                    held = await call(c, "texture_flow", {"images": [style], **base["draft"], "backend": "local",
                                                          "wait": False})
                    hj = held["job"]
                    await until(lambda: (jobs.get(hj)["progress"] or {}).get("phase") == "waiting_backend", "held")
                    assert st(hj) == "queued" and jobs.get(hj)["lane_pos"] == 0
                    assert not any(x[-1].endswith(" start") for x in ctl_calls)  # off: nothing to start
                    desk["service"] = "inactive"  # the desktop wakes, the service is down
                    tf_queue.S.local.ctl_t = 0
                    await until(lambda: st(hj) == "done", "the held job", timeout=20)
                    assert sum(1 for x in ctl_calls if x[-1].endswith(" start")) == 1
                    assert ctl_calls[0][:6] == ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
                                                "beast"] and ctl_calls[0][-1] == "~/.local/bin/textureflow-ctl status"
                    n = len(ctl_calls)
                    out = await post("/api/tf/local", {"action": "start"})  # up already: no ssh
                    assert out["state"] == "ready" and len(ctl_calls) == n, (out, ctl_calls[n:])
                    await post("/api/tf/local", {"action": "stop"}, 400)
                finally:
                    tf_queue.run_ctl, tf_queue.HOLD_POLL_S = saved_ctl, saved_poll
                    del os.environ["TEXTUREFLOW_LOCAL_SSH"]
                    os.environ["TEXTUREFLOW_LOCAL_URL"] = url

                # 15. Modal progress from the Dict, only when the deployed spec() advertises it.
                tf_spec._latest = {"capabilities": ["progress_dict"]}
                modal.Dict.from_name = FakeDict
                modal_gate["event"] = asyncio.Event()
                pj = (await call(c, "texture_flow", {"images": [style], **base["draft"], "wait": False}))["job"]
                await until(lambda: ((jobs.get(pj)["progress"] or {}).get("stage") == "sample"), "Dict progress")
                pr = jobs.get(pj)["progress"]
                assert pr["source"] == "live" and pr["phase"] == "rendering" and (pr["step"], pr["total"]) == (2, 10), pr
                assert 0 < pr["pct"] < 1 and pr["eta_s"] > 0, pr
                modal_gate["event"].set()
                await until(lambda: st(pj) == "done", "the Dict-tracked render")
                assert modal_kw[-1] == {"progress_key": pj} and ("pop", pj) in dict_reads
                assert dict_reads[0] == ("from_name", ("textureflow-progress",), {"environment_name": "wzrd"})
                tf_spec._latest, modal_gate["event"] = None, None
                modal.Cls.from_name = no_modal

                # 16. hub restart (Q8): a local job a dead hub submitted is re-adopted and collected.
                srv["jobs"]["ljx"] = {"state": "done", "script": "ok", "polls": 0, "args": {"images": ["day.jpg"]},
                                      "changed": asyncio.Event(), "meta": {}, "error": None}
                orphan = jobs.start("texture_flow", {"images": [style], "backend": "local"}, project="tf-t",
                                    dest=str(library.inbox()))
                dead = subprocess.Popen(["true"])
                dead.wait()
                with library.tx() as cx:
                    cx.execute("UPDATE jobs SET pid=?, remote='local|ljx' WHERE id=?", (dead.pid, orphan))
                assert st(orphan) == "lost"
                assert await tf_queue.adopt_all() == [orphan]
                await until(lambda: st(orphan) == "done", "the re-adopted job")
                rec = library.render(mp4_of(orphan))["record"]
                assert rec["textureflow"]["backend"] == "local" and rec["job"] == orphan, rec
                assert await tf_queue.adopt_all() == []
                await api.aclose()
        finally:
            mute.close()
            await runner.cleanup()

    def spec_sources():
        """Cache (per app) beats the snapshot; a bad cache or an app without one
        falls back; refresh writes the cache and never raises."""
        loaded, fetch = tf_spec._current, tf_spec.fetch
        try:
            assert tf_spec._load().source == "snapshot"
            snap = json.loads(tf_spec.SNAPSHOT_PATH.read_text())
            newer = {**snap, "git_sha": "abc1234", "spec": {**snap["spec"], "version": "1.1.0"}}
            tf_spec.fetch = lambda app, env: newer
            tf_spec.refresh_in_background().join(10)
            cached = tf_spec.cache_path("textureflow")
            assert json.loads(cached.read_text()) == newer
            got = tf_spec._load()
            assert got.source == f"cache {cached}" and got.spec["version"] == "1.1.0", got.source
            os.environ["TEXTUREFLOW_APP"] = "wzrd-textureflow"  # the fallback: no spec(), no cache
            assert tf_spec._load().source == "snapshot"
            del os.environ["TEXTUREFLOW_APP"]

            def gone(app, env):
                raise RuntimeError("Function not found")
            tf_spec.fetch = gone
            tf_spec.refresh_in_background().join(10)  # logs, keeps the cache
            assert json.loads(cached.read_text()) == newer
            cached.write_text("{not json")
            assert tf_spec._load().source == "snapshot"
        finally:
            tf_spec._current, tf_spec.fetch = loaded, fetch

    def eta_sanity():
        """The stage model (tf_eta): plausible totals, drafts/finishes cheaper, a tracker that only moves
        forward, and the lab's 3090 samples file used as priors when present."""
        from wzrd_mcp import tf_eta

        full, draft = tf_eta.predict_total({}, "modal"), tf_eta.predict_total({"draft": True}, "modal")
        assert 30 < full < 600 and draft < full < tf_eta.predict_total({}, "local"), (full, draft)
        assert tf_eta.predict_total({"n_seconds": 12}, "modal") > full
        laps = dict(tf_eta.plan({"finish_from": "x"}, "modal"))
        assert "resume" in laps and "sample" not in laps and "upscale_pass" in laps
        tr = tf_eta.Tracker(tf_eta.plan({}, "modal"), "modal", 10.0)
        tr.set_phase("starting", 1000.0)
        snaps = []
        for t, (stage, step, total) in enumerate([("styles", None, None), ("KSampler", 5, 10), ("sample", None, None),
                                                  ("KSampler", 2, 6), ("esrgan", 1, 4), ("rife", 3, 4)]):
            tr.on_stage(stage, step, total, 1001.0 + 5 * t)
            snaps.append(tr.snapshot(1002.0 + 5 * t))
        assert [s["stage"] for s in snaps] == ["control_input", "sample", "vae_decode", "upscale_pass", "esrgan", "rife"]
        pcts = [s["pct"] for s in snaps]
        assert pcts == sorted(pcts) and 0 < pcts[0] and pcts[-1] < 1, pcts
        saved = tf_eta.SAMPLES_PATH
        small = {"n_seconds": 6, "density": 0.15, "use_upscale": True}
        try:
            tf_eta.SAMPLES_PATH = tmp / "samples.json"
            tf_eta.invalidate()
            without = dict(tf_eta.plan(small, "local"))["sample"]
            tf_eta.SAMPLES_PATH.write_text(json.dumps({"samples": [
                {"params": {"n_seconds": 6, "n_steps": 10}, "stage_s": {"sample": 900.0},
                 "info": {"size": [512, 288], "n_frames": 48, "steps": 10}},
                {"params": {"n_seconds": 12, "n_steps": 10}, "stage_s": {"sample": 1800.0},
                 "info": {"size": [512, 288], "n_frames": 96, "steps": 10}}]}))
            tf_eta.invalidate()
            assert dict(tf_eta.plan(small, "local"))["sample"] > 2 * without, without  # the slow samples count
        finally:
            tf_eta.SAMPLES_PATH = saved
            tf_eta.invalidate()

    loaded = tf_spec.current()
    try:
        # Hermetic: the spec loaded at import came from the real ~/WZRD cache, whose deployed app may
        # advertise capabilities (progress_dict). The temp media root has no cache → the snapshot.
        tf_spec._current = tf_spec._load()
        tools._tf_tool()
        asyncio.run(run())
        tf_spec._current = loaded
        tools._tf_tool()  # back to the loaded spec's tool
        spec_sources()
        eta_sanity()
    finally:
        tf_spec._current = loaded
        modal.Cls.from_name, modal.Function.from_name, modal.Dict.from_name = saved_modal
        tf_spec._latest = None
        env.restore()
        shutil.rmtree(tmp, ignore_errors=True)


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _show_setup():
    """Show setup (docs/TODO/show-setup.md): assets + `asset:` expansion,
    rectify_surface, prompts, dest="project/<sub>", soft delete — against
    temp library/projects roots."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image
    from wzrd_mcp import assets, hub, library, project, prompts
    from wzrd_mcp.server import mcp

    _require(TEST_NIGHT_IMAGE, TEST_DAY_IMAGE)
    tmp = Path(tempfile.mkdtemp(prefix="wzrd_setup_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    show = "setup-t"

    async def call(tool, args):  # as the app's wizard does: /api/tool
        return await hub.run_tool(tool, {**args, "project": show} if tool != "set_project" else args)

    async def run():
        async with Client(mcp) as c:
            info = await call("set_project", {"name": show, "canvas": "16:9"})
            assert set(project.LAYOUT) <= set(info["layout"]) and info["assets"] == {}
            assert info["canvas"] == [1376, 768], info["canvas"]
            # the show's clip fill: mirror until the wizard picks another; the canvas stays locked beside it
            assert info["clip_fill"] == "mirror", info
            info = await call("set_project", {"name": show, "clip_fill": "rotate_cw"})
            assert (info["clip_fill"], info["canvas"]) == ("rotate_cw", [1376, 768]), info
            # effects aren't in a show: the app runs every show on one library
            assert not (project.project_dir(show) / "effects").exists()
            photos = (await call("import_photos", {"paths": [os.path.abspath(TEST_NIGHT_IMAGE),
                                                            os.path.abspath(TEST_DAY_IMAGE)],
                                                  "conform": False}))["photos"]
            assets.pin("photo_lit", photos[0]["path"], by="app", name=show)
            pinned = assets.pin("photo_ambient", photos[1]["path"], by="app", name=show)
            assert pinned["photo_lit"]["exists"] and pinned["photo_lit"]["id"]
            try:
                await call("rectify_surface", {"lit_photo": "asset:nope"})
                raise AssertionError("unknown asset was accepted")
            except ToolError as exc:
                assert "photo_lit" in str(exc), exc
            res = await call("rectify_surface", {"lit_photo": "asset:photo_lit",
                                                    "ambient_photo": "asset:photo_ambient"})
            for k in ("surface_lit", "surface", "surface_ambient"):
                assert Image.open(res[k]).size == (1376, 768), (k, Image.open(res[k]).size)
                item = library.item(res[k])
                assert item and item["wzrd"] and item["tool"] == "rectify_surface", item
            rec = library.render(res["surface"])["record"]
            assert rec["args"]["lit_photo"] == photos[0]["path"], rec["args"]  # expanded, not "asset:…"
            assert rec["corners"] == res["corners"] == rec["args"]["corners"] and rec["manual_corners"] is False
            assert res["align"] and not res["manual_corners"]
            nudged = [[x + 0.005, y] for x, y in res["corners"]]
            res2 = await call("rectify_surface", {"lit_photo": "asset:photo_lit", "corners": nudged})
            assert res2["manual_corners"] and res2["surface_ambient"] is None and res2["run"] != res["run"]
            assert all(abs(a - b) < 1e-5 for p, q in zip(res2["corners"], nudged) for a, b in zip(p, q))
            # prompts: the shipped WZRD default, then a project fork listed first
            found = prompts.list_prompts("segmentation", show)
            assert found[0]["scope"] == "wzrd" and prompts.PLACEHOLDER in found[0]["prompt"]
            prompts.save_prompt("segmentation", "default", "x {n_regions}", "project", show)
            found = prompts.list_prompts("segmentation", show)
            assert [p["scope"] for p in found] == ["project", "wzrd"], found
            # what an agent reads of the show: canvas, assets, regions (none before a pack)
            library.set_selection({"project": show})
            r = json.loads((await c.call_tool("show_info", {})).content[0].text)
            assert r["canvas"] and r["assets"]["photo_lit"]["exists"] and r["regions"] == [], r
            # lock-in tidy: surfaces/ keeps the pinned run (and a deck's clip), the other trial goes to the trash
            keep = ("surface_lit", "surface", "surface_ambient")
            for k in keep:
                assets.pin(k, res[k], name=show)
            deck_clip = Path(res["surface_lit"]).with_name("deck_clip.mov")
            deck_clip.write_bytes(b"")
            (project.project_dir(show) / "decks.json").write_text(json.dumps({"decks": [{"rows": {"_canvas": [{"path": str(deck_clip)}]}}]}))
            assert (await call("tidy_setup", {"step": "surface"}))["trashed"] == 2  # res2's lit + surface
            left = sorted(p.name for p in (project.project_dir(show) / "surfaces").iterdir())
            assert left == sorted([*(Path(res[k]).name for k in keep), deck_clip.name]), left
            library.trash_flush()

    try:
        asyncio.run(run())
        # dest="project/<sub>" and the projects root as a library root
        library.check_dest("project/segmentation")
        token = project.call_project.set(show)
        library.current_dest.set("project/segmentation")
        assert library.dest_dir() == project.project_dir(show) / "segmentation"
        abs_dest = str(project.project_dir(show) / "segmentation")
        library.current_dest.set(abs_dest)
        assert str(library.dest_dir()) == abs_dest  # what a job row records as its dest
        # no dest with a show open: the show's generated/, not the media library; "library" still reaches it
        library.current_dest.set(None)
        assert library.dest_dir() == project.project_dir(show) / project.GENERATED
        library.current_dest.set("library")
        assert library.dest_dir() == library.target_dir()
        library.current_dest.set(None)
        project.call_project.reset(token)
        assert str(project.projects_root()) in {r["path"] for r in library.roots()}
        # soft delete → restore → delete → flush
        surf = sorted((project.project_dir(show) / "surfaces").glob("*_surface.png"))[0]
        rid = library.item(str(surf))["render_id"]
        out = library.delete([str(surf)], siblings=False)
        assert not surf.exists() and out["trashed"][0]["path"] == str(surf)
        tid = out["trashed"][0]["id"]
        assert library.trash_list()["items"][0]["id"] == tid
        assert library.trash_restore([tid])["restored"][0]["path"] == str(surf) and surf.is_file()
        assert library.item(str(surf))["render_id"] == rid and not library.trash_list()["items"]
        library.label([str(surf)], score=1)
        tid = library.purge(str(surf.parent), max_score=1)["trashed"][0]["id"]  # delete_scored
        assert library.trash_flush([tid]) == {"flushed": 1} and not library.trash_list()["items"]
        assert not surf.exists() and library.render(rid)["purged"]
    finally:
        env.restore()
        shutil.rmtree(tmp, ignore_errors=True)


def _deck_row_vectors():
    """Deck rows are layers (show-room D4): the filing rule and the old-file read path, the same in the hub
    (wzrd_mcp/deck_rows.py) and the app (wzrd-app/src/state/deckRows.ts, run by node), on one vector file."""
    import copy
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from wzrd_mcp import deck_rows

    app = Path(__file__).parent / "wzrd-app"
    vectors = json.loads((app / "src/state/deckRows.vectors.json").read_text())
    for v in vectors["fileRow"]:
        assert deck_rows.file_row(v["target"], v["rows"], v["targets"], v.get("used", [])) == v["out"], v["why"]
    for v in vectors["normalizeRows"]:
        doc = copy.deepcopy(v["doc"])
        assert deck_rows.normalize_rows(doc, v["layers"], v["targets"]) == v["changed"], v["why"]
        assert doc == v["out"], (v["why"], doc)
    node = shutil.which("node")
    assert node, "node is needed for the app's half of the deck-row vectors"
    r = subprocess.run([node, "scripts/check_deck_rows.ts"], cwd=app, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr or r.stdout


def _app_rules():
    """The app's small pure rules (needsClip, the target helpers, sceneJsonFor, isActiveJob) against their
    pinned vectors: wzrd-app/scripts/check_rules.ts, run by node (`pnpm check:rules`)."""
    import shutil
    import subprocess
    from pathlib import Path

    app = Path(__file__).parent / "wzrd-app"
    node = shutil.which("node")
    assert node, "node is needed for the app's rule checks"
    r = subprocess.run([node, "scripts/check_rules.ts"], cwd=app, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr or r.stdout


def _vj_desk():
    """An agent's acts on the wall (vj_tools.py → desk.py → the desk's long-poll), with this test as the
    desk: tiles and rows go by name and arrive as the exact slot; the desk's refusal (the AGENT switch)
    reaches the agent as an error; an act nobody picked up is dropped, never run when the desk is back."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    from fastmcp.exceptions import ToolError
    import numpy as np
    from wzrd_mcp import desk, project, tile_measures, vj_tools

    with tempfile.TemporaryDirectory() as tmp:
        show = Path(tmp) / "night"
        show.mkdir()
        slot = lambda p, **k: {"path": p, "id": None, "fp": None, **k}
        (show / "decks.json").write_text(json.dumps({
            "schema": 1, "active": "Calm", "layers": {"faces": {"select": {"region": "r1"}, "label": "Big faces"},
                                                      "win": {"select": {"region": "r2"}}},
            "decks": [{"name": "Calm", "rows": {}},
                      {"name": "Peak", "rows": {"layer:faces": [slot("/x/red_wall.mov", settings={"beats": 32}), None, slot("/x/ice.mov")],
                                                "layer:win": [slot("/y/ice.mov"), slot("/y/ice_blue.mov")]}}]}))

        async def run() -> None:
            async def at_desk(ok: bool, text: str) -> dict:
                act = await desk.next_act(5, ok, lambda: False)
                desk.done(act["id"], ok, text)
                return act
            # a measured tile is found by what it does; once its file changes the measure is gone
            strobe = np.zeros((60, 9, 16, 3), np.uint8)
            strobe[[i for i in range(60) if i % 6 < 3], ..., 0] = 255
            clip = show / "hit.mov"
            clip.write_bytes(b"x")
            doc = json.loads((show / "decks.json").read_text())
            doc["decks"][0]["rows"] = {"layer:faces": [slot(str(clip))]}
            (show / "decks.json").write_text(json.dumps(doc))
            tile_measures.save(show, {tile_measures.key(slot(str(clip))): tile_measures.measure(strobe, 30)})
            assert "strobing" in str(await vj_tools.vj_tiles(find="strobing red"))
            os.utime(clip, (1, 1))
            assert "nothing matches" in str(await vj_tools.vj_tiles(find="strobing"))
            tiles = {"big faces": "Red Wall", "Win": "ice_blue"}
            reply, act = await asyncio.gather(vj_tools.vj_play("peak", tiles), at_desk(True, "Big faces: red_wall"))
            assert act["verb"] == "play" and act["args"]["deck"] == "Peak", act
            assert [(p["layer"], p["slot"]["path"]) for p in act["args"]["plays"]] == [
                ("faces", "/x/red_wall.mov"), ("win", "/y/ice_blue.mov")], act
            assert act["args"]["plays"][0]["slot"]["settings"] == {"beats": 32}
            assert "red_wall" in str(reply) and desk.live()
            for wrong, says in (({"Big faces": "nope"}, "red_wall"), ({"roof": "ice"}, "Big faces [faces]")):
                try:
                    await vj_tools.vj_play("Peak", wrong)
                    raise AssertionError(f"{wrong} was accepted")
                except ToolError as exc:
                    assert says in str(exc), exc
            refused = await asyncio.gather(vj_tools.vj_mix(brightness=0.5), at_desk(False, "the AGENT switch is off"),
                                           return_exceptions=True)
            assert isinstance(refused[0], ToolError) and "AGENT switch is off" in str(refused[0]), refused
            assert not desk.live()
            try:
                await desk.ask("play", {}, timeout=0.05)
                raise AssertionError("an act nobody took was answered")
            except ToolError as exc:
                assert "nothing happened" in str(exc), exc
            assert await desk.next_act(0, True, lambda: False) is None, "a dropped act still ran"

        was, os.environ["WZRD_PROJECTS_ROOT"] = os.environ.get("WZRD_PROJECTS_ROOT"), tmp
        pin = project.call_project.set("night")
        try:
            asyncio.run(run())
        finally:
            project.call_project.reset(pin)
            os.environ.pop("WZRD_PROJECTS_ROOT") if was is None else os.environ.update(WZRD_PROJECTS_ROOT=was)


def _app_scene_commit():
    """A wall edit the engine refuses leaves the draft and the wall as they were, so TAKE isn't armed
    with it: the app's real commit path (state/sceneCommit.ts) against a faked engine, in
    wzrd-app/scripts/check_scene_commit.ts, run by node (`pnpm check:scene-commit`)."""
    import shutil
    import subprocess
    from pathlib import Path

    app = Path(__file__).parent / "wzrd-app"
    node = shutil.which("node")
    assert node, "node is needed for the app's scene-commit check"
    r = subprocess.run([node, "scripts/check_scene_commit.ts"], cwd=app, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr or r.stdout


def _spend_counts_real_money():
    """The daily cap counts what a render really cost (jobs.py docstring): a failed or cancelled job
    the provider never got is $0, one it got keeps its pre-estimate (it may have billed), and Nano
    Banana counts every answer Google billed, a content-filtered one too. Only Google's client is faked."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from fastmcp.exceptions import ToolError
    from google.genai import types
    from PIL import Image
    from wzrd_mcp.server import mcp  # first: it registers the tool modules in their working order
    from wzrd_mcp import google_tools, jobs, provenance
    from wzrd_mcp._log import logged_tool

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_spend_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"), WZRD_PROJECT=None)

    async def fails_before_submit():
        provenance.check_spend(1.0, False)
        raise ToolError("the input was refused")

    async def fails_after_submit():
        provenance.check_spend(1.0, False)
        jobs.set_remote(jobs.remote_ref("fal", "ep", "r1"))
        raise ToolError("the render failed")

    async def cancelled_while_waiting():
        provenance.check_spend(1.0, False)
        await asyncio.sleep(60)  # e.g. queued for a TextureFlow lane slot

    async def run():
        costs = {}
        for fn in (fails_before_submit, fails_after_submit):
            try:
                await logged_tool(fn, render=True)()
                raise AssertionError(f"{fn.__name__} succeeded")
            except ToolError:
                pass
            costs[fn.__name__] = jobs.recent(1)[0]["est_usd"]
        job = (await logged_tool(cancelled_while_waiting, render=True)(wait=False))["job"]
        await jobs.cancel(job)
        costs["cancelled_while_waiting"] = jobs.get(job)["est_usd"]
        assert costs == {"fails_before_submit": 0.0, "fails_after_submit": 1.0, "cancelled_while_waiting": 0.0}, costs
        assert jobs.spent_today() == 1.0, jobs.spent_today()

        # Nano Banana: each answer bills $0.15 of input tokens. The first answer is an image, every
        # later one is filtered (each image tries 3 times), so 1 image of 2 = 4 billed answers.
        answers, aspects = [], []

        async def generate_content(**kw):
            answers.append(1)
            aspects.append(kw["config"].image_config.aspect_ratio)
            if len(answers) == 1:
                part = types.Part(inline_data=types.Blob(mime_type="image/png", data=png))
                cand = types.Candidate(content=types.Content(role="model", parts=[part]))
            else:
                cand = types.Candidate(finish_reason=types.FinishReason.IMAGE_SAFETY)
            return types.GenerateContentResponse(
                candidates=[cand], usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=100_000))

        client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
        orig = google_tools._client
        google_tools._client = lambda: (client, "gemini")
        try:
            tool = await mcp.get_tool("nano_banana")
            await tool.run({"prompt": "x", "num_images": 2})
            assert len(answers) == 4 and round(jobs.recent(1)[0]["est_usd"], 4) == 0.6, jobs.recent(1)[0]
            try:  # all filtered: three billed answers, no image
                await tool.run({"prompt": "x"})
                raise AssertionError("a filtered image was delivered")
            except ToolError:
                pass
            assert len(answers) == 7 and round(jobs.recent(1)[0]["est_usd"], 4) == 0.45, jobs.recent(1)[0]
            # An aspect the surface already has goes as "auto": Nano Banana 3 squeezes a reference
            # into its own 16:9 (1344x756) instead of cover-cropping it, and no uncrop undoes that.
            surface = tmp / "surface.png"
            Image.new("RGB", (1376, 768)).save(surface)
            for aspect in ("16:9", "21:9"):
                try:
                    await tool.run({"prompt": "x", "image_urls": [str(surface)], "aspect_ratio": aspect})
                except ToolError:  # filtered, as every later answer is
                    pass
            assert aspects[-6:] == [None] * 3 + ["21:9"] * 3, aspects
        finally:
            google_tools._client = orig

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 10, 10)).save(buf, "PNG")
    png = buf.getvalue()
    try:
        asyncio.run(run())
    finally:
        env.restore()


def _hub_local_only():
    """The hub's HTTP stack (hub.asgi_app, what `python -m wzrd_mcp` serves) refuses what a web page on
    this Mac could send it: a DNS-rebinding Host, or a browser Origin other than the app's. Requests
    without an Origin (the app's Rust proxy, MCP clients, crowd, curl) pass as before."""
    import asyncio
    import tempfile
    from pathlib import Path

    import httpx
    from wzrd_mcp import hub, jobs

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_guard_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))

    async def run():
        app = hub.asgi_app(8787)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787") as api:
            for host in ("127.0.0.1:8787", "localhost:8787", "[::1]:8787"):
                r = await api.get("/api/hello", headers={"Host": host})
                assert r.status_code == 200, (host, r.status_code, r.text)
            for host in ("evil.example:8787", "127.0.0.1:9999", "127.0.0.1"):  # rebinding name, wrong port
                r = await api.get("/api/hello", headers={"Host": host})
                assert r.status_code == 403, (host, r.status_code)
            cap = jobs.daily_cap()
            for origin in ("https://evil.example", "null"):  # a page's simple POST (no preflight)
                for path in ("/api/spend", "/mcp"):
                    r = await api.post(path, content=b'{"cap_usd": 999}',
                                       headers={"Origin": origin, "Content-Type": "text/plain"})
                    assert r.status_code == 403, (origin, path, r.status_code)
            assert jobs.daily_cap() == cap, "a refused request changed the cap"
            for origin in ("tauri://localhost", "http://localhost:1420", None):
                r = await api.post("/api/spend", json={"cap_usd": 7}, headers={"Origin": origin} if origin else {})
                assert r.status_code == 200 and r.json()["cap_usd"] == 7, (origin, r.status_code, r.text)

    try:
        asyncio.run(run())
    finally:
        env.restore()


def _env_order():
    """Importing wzrd_mcp fills the environment as: the process's own keys, then the repo's .env, then
    ~/.eve. Runs the package's __init__.py from a temp copy beside a temp .env, with a fake HOME."""
    import json
    import shutil
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_envorder_"))
    (tmp / "repo" / "wzrd_mcp").mkdir(parents=True)
    shutil.copy(Path(__file__).parent / "wzrd_mcp" / "__init__.py", tmp / "repo" / "wzrd_mcp" / "__init__.py")
    keys = ("WZRD_T_ORDER_A", "WZRD_T_ORDER_B", "WZRD_T_ORDER_C")
    (tmp / "repo" / ".env").write_text("WZRD_T_ORDER_A=dot\nWZRD_T_ORDER_B=dot\n")
    (tmp / "home").mkdir()
    (tmp / "home" / ".eve").write_text("".join(f"{k}=eve\n" for k in keys))
    env = {k: v for k, v in os.environ.items() if k not in keys}
    env.update(HOME=str(tmp / "home"), WZRD_T_ORDER_A="proc")
    code = f"import json, os, wzrd_mcp; print(json.dumps({{k: os.environ.get(k) for k in {keys!r}}}))"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp / "repo", env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"WZRD_T_ORDER_A": "proc", "WZRD_T_ORDER_B": "dot", "WZRD_T_ORDER_C": "eve"}, got


def _pika_balance():
    """A Pika render the prepaid balance can't cover, with this hub's unsettled Pika renders counted, is
    refused before it's sent; an unknown balance never refuses, and nor does an empty one while today's free
    renders last (feedback 2026-11-07: a batch failed one by one on "balance too low")."""
    from fastmcp.exceptions import ToolError

    from wzrd_mcp import jobs, pika_tools as pk

    saved = pk._inflight_usd, pk._free_today
    try:
        pk._inflight_usd, pk._free_today = 0.0, (0.0, 0)
        pk._check_balance(None, 1.0)  # balance probe failed: never blocks
        pk._check_balance(0.10, 0.10)
        pk._inflight_usd = 0.30  # three 5 s renders in flight
        try:
            pk._check_balance(0.35, 0.10)
            raise AssertionError("an uncoverable render was allowed")
        except ToolError as exc:
            assert "$0.35 left" in str(exc) and "in flight" in str(exc), exc
        pk._free_today = (jobs.today_start(), 2)
        pk._check_balance(0.0, 0.10)  # free renders left today
        pk._free_today = (jobs.today_start() - 86400, 2)  # yesterday's count doesn't carry over
        try:
            pk._check_balance(0.0, 0.10)
            raise AssertionError("yesterday's free renders were trusted")
        except ToolError:
            pass
    finally:
        pk._inflight_usd, pk._free_today = saved
    print("  ✓ pika: balance pre-check (in flight, free renders, unknown balance)")


def _agent_shelves():
    """Agents deliver into the show's decks (wzrd_mcp/shelf_tools.py, show-room decision 13): add_to_deck files
    into a deck the operator named or a new agent_<topic> one, appends after the last filled slot (columns never
    move), marks each slot NEW, skips what the deck has, never changes `active`; a job id files when its job
    finishes (a failed one files nothing, `jobs` says so); an app write landing mid-filing is kept (the mtime
    CAS); show_info counts decks and NEW; studio_selection returns the deck pick. file_effects writes only
    agent_groups.json (an effect in one agent group at a time)."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path

    from fastmcp import Client
    from PIL import Image
    from wzrd_mcp.server import mcp
    from wzrd_mcp import jobs, library, project, shelf_tools

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_shelf_"))
    seen = tmp / "rendered.json"  # what the fake engine was asked to draw for a tile's picture
    fake = tmp / "render-core"
    fake.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
from PIL import Image
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1]); out.mkdir(parents=True)
Path({str(seen)!r}).write_text(Path(a[a.index("--scene") + 1]).read_text())
Image.new("RGB", (64, 32), (255, 120, 0)).save(out / "s.jpg")
(out / "still.json").write_text(json.dumps({{"ok": True, "stills": [{{"at": 4.0, "path": str(out / "s.jpg")}}]}}))
""")
    fake.chmod(0o755)
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"), WZRD_PROJECT=None,
               WZRD_EFFECTS_ROOT=str(tmp / "effects"), WZRD_RENDER_CORE=str(fake))
    show = project.set_project("shelf")
    project.call_project.set(None)
    stills = []
    for i, colour in enumerate(((250, 200, 40), (40, 200, 250), (200, 40, 250), (90, 250, 90))):
        stills.append(tmp / f"glow{i}.png")
        Image.new("RGB", (32, 32), colour).save(stills[-1])
    glow = str(stills[0].resolve())
    theirs = {"path": "/abs/operator.mov", "id": None, "fp": None}
    (show / "decks.json").write_text(json.dumps({"schema": 1, "active": "Main", "decks": [
        {"name": "Main", "rows": {"_unassigned": [theirs]}},
        {"name": "Moss", "rows": {"_canvas": [theirs | {"path": "/abs/moss.mov"}, None, None]}}]}))
    for name, inputs in (("sparks", [{"name": "speed", "type": "float", "default": 1}]),
                         ("tint", [{"name": "image", "type": "image"}])):
        (tmp / "effects" / name).mkdir(parents=True)
        (tmp / "effects" / name / "shader.wgsl").write_text("// fx")
        (tmp / "effects" / name / "descriptor.json").write_text(json.dumps({"inputs": inputs}))
    (tmp / "effects" / "library.json").write_text(json.dumps({"groups": [{"id": "g1", "name": "Mine", "effects": ["tint"]}]}))
    shelf_tools._POLL_S = 0.05

    async def tool(c, name, args):
        return json.loads((await c.call_tool(name, args)).content[0].text)

    def decks() -> tuple[dict, dict]:
        doc = json.loads((show / "decks.json").read_text())
        return doc, {d["name"]: d for d in doc["decks"]}

    async def filed(job: str) -> dict:
        for _ in range(100):
            f = jobs.get(job).get("filing") or {}
            if f.get("state") != "waiting":
                return f
            await asyncio.sleep(0.05)
        raise AssertionError(f"{job} never filed")

    from fastmcp.exceptions import ToolError
    from wzrd_mcp.engine_tools import _client

    async def app_closed(method, params=None, timeout=10.0):  # never Xander's running app: the hub reads disk
        raise ToolError("engine unreachable")
    engine = _client.request, _client._conn
    _client.request, _client._conn = app_closed, None

    async def run():
        async with Client(mcp) as c:
            library.set_selection({"project": "shelf"})
            # The operator named a deck ("put it in moss"): appended after its last filled slot, NEW.
            r = await tool(c, "add_to_deck", {"items": [str(stills[0]), "effect:sparks", "effect:tint"], "deck": "moss"})
            assert r["deck"] == "Moss" and not r["created"], r
            # Moss's old `_canvas` row became a layer row (D4: no scene layer lights the frame, so a dormant one).
            assert [(a["row"], a["slot"]) for a in r["added"]] == [("layer:clip__canvas", 1), ("layer:clip__canvas", 2)], r
            assert "clip effect" in r["skipped"][0]["reason"], r
            again = await tool(c, "add_to_deck", {"items": [str(stills[0])], "deck": "Moss"})
            assert not again["added"] and "already in deck" in again["skipped"][0]["reason"], again
            doc, by = decks()
            moss = by["Moss"]["rows"]["layer:clip__canvas"]
            assert "_canvas" not in by["Moss"]["rows"] and doc["layers"]["clip__canvas"] == {"select": {"canvas": True}}, doc
            assert moss[0] == theirs | {"path": "/abs/moss.mov"} and moss[1]["path"] == glow and moss[1]["new"], moss
            assert moss[2]["generator"] == "sparks" and moss[2]["new"] and len(moss) == 3, moss

            # Nothing named: a new agent_<topic> deck at the end of the tabs; the same topic reuses it.
            r = await tool(c, "add_to_deck", {"items": [str(stills[1])], "topic": "Moss variations!"})
            assert r["deck"] == "agent_moss_variations" and r["created"], r
            r = await tool(c, "add_to_deck", {"items": [str(stills[2])], "topic": "moss variations"})
            assert not r["created"] and r["added"][0]["slot"] == 1, r
            r = await tool(c, "add_to_deck", {"items": ["effect:sparks"]})
            assert r["deck"] == "agent_shaders", r

            # Tuned generators: variations of one generator sit side by side, each with its dials and its own
            # picture rendered at them; the same dials again is a duplicate, an unknown dial is refused.
            slow, fast = {"effect": "sparks", "params": {"speed": 0.5}}, {"effect": "sparks", "params": {"speed": 2}}
            r = await tool(c, "add_to_deck", {"items": [slow, fast, slow, {"effect": "sparks", "params": {"sped": 1}}],
                                              "topic": "sparks"})
            assert [a["item"] for a in r["added"]] == ['effect:sparks {"speed": 0.5}', 'effect:sparks {"speed": 2}'], r
            assert [s["reason"][:20] for s in r["skipped"]] == ["sparks has no dial '", "already in deck 'age"], r
            variations = decks()[1]["agent_sparks"]["rows"]["layer:clip__canvas"]
            assert [v["params"] for v in variations] == [{"speed": 0.5}, {"speed": 2}], variations
            assert all(v.get("thumb") and (show / ".wzrd" / "thumbs" / v["thumb"]).is_file() for v in variations), r
            assert json.loads(seen.read_text())["layers"][0]["params"] == {"speed": 0.5}  # drawn at its dials

            # Job ids: a running job files when it finishes; one that fails files nothing and jobs says so.
            ok, bad = jobs.start("texture_flow", {"prompt": "moss"}), jobs.start("texture_flow", {"prompt": "x"})
            gone = jobs.start("nano_banana", {"prompt": "y"})
            jobs.finish(gone, ok=False, error="cancelled", cancelled=True)
            real_write = shelf_tools._write_if_unchanged
            app_slot = {"path": "/abs/app_drop.mov", "id": None, "fp": None}

            def app_writes_first(path, doc, base_ns):  # the app's own write lands between our read and rename
                if path.name == "decks.json" and not app_writes_first.done:
                    app_writes_first.done = True
                    cur = json.loads(path.read_text())
                    cur["decks"][0]["rows"]["_unassigned"].append(app_slot)
                    path.write_text(json.dumps(cur))
                    os.utime(path, ns=(base_ns + 10**9, base_ns + 10**9))
                real_write(path, doc, base_ns)
            app_writes_first.done = False
            r = await tool(c, "add_to_deck", {"items": [ok, bad, gone], "topic": "night"})
            assert [w["job"] for w in r["waiting"]] == [ok, bad] and "cancelled" in r["skipped"][0]["reason"], r
            assert jobs.get(gone)["filing"]["state"] == "nothing", jobs.get(gone)
            shelf_tools._write_if_unchanged = app_writes_first
            try:
                jobs.finish(ok, ok=True, outputs=[str(stills[3]), str(tmp / "gone.png")])
                jobs.finish(bad, ok=False, error="boom")
                f_ok, f_bad = await filed(ok), await filed(bad)
            finally:
                shelf_tools._write_if_unchanged = real_write
            assert app_writes_first.done and f_ok["state"] == "filed" and f_ok["deck"] == "agent_night", f_ok
            assert f_bad["state"] == "nothing" and "failed" in f_bad["note"], f_bad
            doc, by = decks()
            assert doc["active"] == "Main" and by["Main"]["rows"]["_unassigned"] == [theirs, app_slot], doc
            night = by["agent_night"]["rows"]["layer:clip__canvas"]
            assert [s["path"] for s in night] == [str(stills[3].resolve())] and night[0]["new"], night
            assert [d["name"] for d in doc["decks"]] == ["Main", "Moss", "agent_moss_variations", "agent_shaders",
                                                         "agent_sparks", "agent_night"], doc

            info = await tool(c, "show_info", {})
            assert {d["name"]: (d["slots"], d["new"]) for d in info["decks"]}["Moss"] == (3, 2), info["decks"]
            assert info["decks"][0].get("shown") and not info["decks"][1].get("shown"), info["decks"]

            # Rows are layers (D4): a scene layer lighting exactly the item's target takes it over the dormant
            # row; `row` names a layer row; an unknown one is refused.
            (show / "scene.json").write_text(json.dumps({"layers": [{"id": "wash", "select": {"canvas": True}, "effect": "videoClip"}]}))
            extra = tmp / "glow_extra.png"
            Image.new("RGB", (32, 32), (9, 9, 9)).save(extra)
            r = await tool(c, "add_to_deck", {"items": [str(extra)], "deck": "Moss"})
            assert [a["row"] for a in r["added"]] == ["layer:wash"], r
            r = await tool(c, "add_to_deck", {"items": ["effect:sparks"], "deck": "Moss", "row": "layer:wash"})
            assert [(a["row"], a["slot"]) for a in r["added"]] == [("layer:wash", 1)], r
            doc, _ = decks()  # the operator renamed the wash row: their name finds it
            doc.setdefault("layers", {}).setdefault("wash", {})["label"] = "Big wash"
            (show / "decks.json").write_text(json.dumps(doc))
            r = await tool(c, "add_to_deck", {"items": [slow], "deck": "Moss", "row": "layer:big wash"})
            assert [a["row"] for a in r["added"]] == ["layer:wash"], r
            refused = await c.call_tool("add_to_deck", {"items": [str(extra)], "row": "layer:nope"}, raise_on_error=False)
            assert refused.is_error and "layer:wash" in refused.content[0].text, refused

            # With the engine on this show the hub sees both legs, as the app does: a wall-only layer a live
            # fire made takes the clip ahead of the draft's, a wall-only generator never does.
            ids = lambda ls: [b["id"] for b in ls]
            assert ids(shelf_tools._merge_legs([{"id": "a"}, {"id": "b"}], [{"id": "x"}, {"id": "a"}, {"id": "y"},
                                                                           {"id": "b"}, {"id": "z"}])) == list("xaybz")
            draft = (show / "scene.json").read_text()
            live = json.dumps({"layers": [{"id": "gen", "select": {"canvas": True}, "effect": "sparks"},
                                          {"id": "fired", "select": {"canvas": True}, "effect": "videoClip"},
                                          {"id": "wash", "select": {"canvas": True}, "effect": "videoClip"}]})
            real_legs = shelf_tools._legs

            async def both_legs(_dir):
                return draft, live
            shelf_tools._legs = both_legs
            try:
                fired = tmp / "glow_fired.png"
                Image.new("RGB", (32, 32), (8, 8, 8)).save(fired)
                r = await tool(c, "add_to_deck", {"items": [str(fired)], "deck": "Live"})
                assert [a["row"] for a in r["added"]] == ["layer:fired"], r
                # Two layers light the frame: a deck that already fills one keeps filing there (fey: an arbitrary one won).
                r = await tool(c, "add_to_deck", {"items": [str(fired)], "deck": "Moss", "row": "_canvas"})
                assert [a["row"] for a in r["added"]] == ["layer:wash"], r
                assert (await tool(c, "add_to_deck", {"items": ["effect:sparks"], "deck": "Moss", "row": "layer:gen"}))["added"]
            finally:
                shelf_tools._legs = real_legs

            # A hub that restarts resumes the filings the old one was waiting on: a finished job files, a lost one
            # (its process died) says it filed nothing.
            late, dead = jobs.start("texture_flow", {"prompt": "late"}), jobs.start("texture_flow", {"prompt": "dead"})
            for j in (late, dead):
                jobs.update(j, filing=library.dumps({"deck": "agent_resumed", "row": None, "show": "shelf",
                                                      "state": "waiting"}))
            with library.tx() as db:
                db.execute("UPDATE jobs SET pid=? WHERE id=?", (2**22 + 12345, dead))
            resumed_still = tmp / "glow_resumed.png"
            Image.new("RGB", (32, 32), (7, 7, 7)).save(resumed_still)
            jobs.finish(late, ok=True, outputs=[str(resumed_still)])
            assert sorted(await shelf_tools.resume_filings()) == sorted([late, dead])
            f_late, f_dead = await filed(late), await filed(dead)
            assert f_late["state"] == "filed" and f_late["deck"] == "agent_resumed", f_late
            assert f_dead["state"] == "nothing" and "lost" in f_dead["note"], f_dead
            assert await shelf_tools.resume_filings() == []

            # jobs(status=…) finds a running job behind newer finished ones.
            running = jobs.start("make_playable", {"codec": "hap"})
            for _ in range(4):
                jobs.finish(jobs.start("make_playable", {"codec": "hap"}), ok=True)
            assert [j["job"] for j in (await tool(c, "jobs", {"status": "running", "limit": 2}))["jobs"]] == [running]
            jobs.finish(running, ok=True)

            # The operator's deck pick, as the app mirrors it.
            library.set_selection({"deck": {"project": "shelf", "deck": "Moss", "tiles": [],
                                            "cursor": {"path": glow, "row": "_canvas"}}})
            pick = (await tool(c, "studio_selection", {}))["deck"]
            assert pick["this"] == [pick["cursor"]] and pick["cursor"]["path"] == glow, pick
            # A picked generator tile comes with the dials it holds: "the same but slower" starts from them.
            tuned = {"path": variations[1]["path"], "row": "layer:clip__canvas", "generator": "sparks"}
            library.set_selection({"deck": {"project": "shelf", "deck": "agent_sparks", "tiles": [tuned], "cursor": None}})
            assert (await tool(c, "studio_selection", {}))["deck"]["this"][0]["params"] == {"speed": 2}
            library.set_selection({"deck": {"project": "other", "deck": "Moss", "tiles": [], "cursor": None}})
            assert (await tool(c, "studio_selection", {}))["deck"] is None

            await tool(c, "file_effects", {"group": "Forest", "effects": ["sparks"]})
            r = await tool(c, "file_effects", {"group": "Glitch", "effects": ["sparks", "tint"]})
            assert r["groups"] == [{"name": "Glitch", "effects": ["sparks", "tint"]}], r  # Forest emptied, gone
            assert r["with_operator"] == {"tint": "Mine"}, r
            r = await tool(c, "file_effects", {"group": "Glitch", "effects": ["sparks", "tint"], "remove": True})
            assert r["groups"] == [] and json.loads((tmp / "effects" / "library.json").read_text())["groups"][0]["effects"] == ["tint"]

            # An effect id is a plain name (the engine's check_effect_name rule): one that reaches a folder
            # outside the library is neither filed in a group nor put in a deck.
            from wzrd_mcp.stills import is_effect_name
            for name, ok in (("mossBloom", True), ("glitch_v2-b", True), ("a" * 64, True), ("a" * 65, False),
                             ("", False), ("ember.rain", False), ("Ember Rain", False), ("../x", False),
                             ("/abs", False), ("é", False)):
                assert is_effect_name(name) is ok, (name, ok)
            (tmp / "outside").mkdir()
            (tmp / "outside" / "shader.wgsl").write_text("// fx")
            for bad in ("../outside", str(tmp / "outside")):
                r = await c.call_tool("file_effects", {"group": "Escape", "effects": [bad]}, raise_on_error=False)
                assert r.is_error and "effects library" in r.content[0].text, (bad, r)
                r = await tool(c, "add_to_deck", {"items": [f"effect:{bad}"], "deck": "Moss"})
                assert not r["added"] and "effects library" in r["skipped"][0]["reason"], (bad, r)
            assert not (tmp / "effects" / shelf_tools.AGENT_GROUPS_FILE).exists() or "Escape" not in (
                tmp / "effects" / shelf_tools.AGENT_GROUPS_FILE).read_text()

    try:
        asyncio.run(run())
    finally:
        _client.request, _client._conn = engine
        library.set_selection({"deck": None})
        env.restore()


def _active_show():
    """Agents only ever see the show open in the app (docs/reference/mcp-server.md "Which project a
    call uses"): no `project` on /mcp, one read order with a refusal instead of projects/default,
    replies that name the show, a wait=false job pinned to its show, the app's explicit shows on
    /api/render + /api/tool, and the engine-vs-selection warning. Only the paid Google call is faked."""
    import asyncio
    import io
    import json
    import subprocess
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import httpx
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image
    from wzrd_mcp.server import mcp  # first: it registers the tool modules in their working order
    from wzrd_mcp import assets, engine_tools, google_tools, jobs, library, project

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_show_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"), WZRD_PROJECT=None)
    for show in ("a", "b", "headless"):
        project.set_project(show)
    project.call_project.set(None)  # set_project pins its show for the rest of a call; here that's this context

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 10, 10)).save(buf, "PNG")
    photo = tmp / "photo.png"
    photo.write_bytes(buf.getvalue())
    video = tmp / "tiny.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8", "-t", "1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)

    gate = asyncio.Event()
    gate.set()

    async def fake_generate(client, contents, config, host):
        jobs.submitted()
        await gate.wait()
        return SimpleNamespace(data=photo.read_bytes(), mime_type="image/png"), 0.0

    async def tool(c, name, args):
        return json.loads((await c.call_tool(name, args)).content[0].text)

    async def refused(c, name, args, *words):
        try:
            await c.call_tool(name, args)
        except ToolError as exc:
            assert all(w in str(exc) for w in words), exc
        else:
            raise AssertionError(f"{name}({args}) should have been refused")

    async def finished(job):
        for _ in range(400):
            row = jobs.get(job)
            if row["status"] not in ("running", "queued"):
                assert row["status"] == "done", row
                return row
            await asyncio.sleep(0.05)
        raise AssertionError(f"job {job} never ended")

    async def surface(c):
        published = {t.name: set(t.inputSchema.get("properties", {})) for t in await c.list_tools()}
        assert "show_info" in published and "nano_banana" in published and "subtract_background" in published
        assert not [n for n, props in published.items() if "project" in props], published
        assert "dest" in published["subtract_background"]
        wizard = await mcp.local_provider.get_tool("import_photos")
        assert "project" in wizard.parameters["properties"], "app-only tools keep their argument"
        library.set_selection({"project": "a"})
        await refused(c, "show_info", {"project": "b"}, "project")  # refused, not ignored

    async def read_order(c, api):
        # Nothing open, or a name with no folder: a refusal, and no projects/default appears.
        for name in (None, "examples"):
            library.set_selection({"project": name})
            await refused(c, "show_info", {}, project.NO_SHOW)
            assert not (project.projects_root() / "default").exists() and project.canvas() is None
        # The wizard's show picker still gets its list with no show open.
        info = (await api.get("/api/project")).json()
        assert info["project"] is None and "a" in info["existing_projects"] and info["canvases"], info
        # A generator needs no show, unless it needs a region or the show's folder.
        made = await tool(c, "nano_banana", {"prompt": "x"})
        assert "show" not in made, made
        record = library.render(made["output_images"][0])["record"]
        assert "project" not in record, record
        await refused(c, "nano_banana", {"prompt": "x", "region": "r"}, project.NO_SHOW)
        await refused(c, "nano_banana", {"prompt": "x", "dest": "project"}, project.NO_SHOW)
        await refused(c, "subtract_background", {"media": str(video), "background": str(photo)},
                      project.NO_SHOW)
        # WZRD_PROJECT is the headless fallback; the app's selection comes first, a bad one included.
        os.environ["WZRD_PROJECT"] = "headless"
        try:
            await refused(c, "show_info", {}, project.NO_SHOW)
            library.set_selection({"project": None})
            assert (await tool(c, "show_info", {}))["show"] == "headless"
            library.set_selection({"project": "a"})
            assert (await tool(c, "show_info", {}))["show"] == "a"
        finally:
            del os.environ["WZRD_PROJECT"]

    async def pinned_across_a_switch(c):
        library.set_selection({"project": "a"})
        gate.clear()
        started = await tool(c, "nano_banana", {"prompt": "x", "wait": False})
        assert started["show"] == "a", started
        library.set_selection({"project": "b"})  # the operator switches shows while it renders
        gate.set()
        row = await finished(started["job"])
        assert row["project"] == "a", row
        assert library.render(row["outputs"][0])["record"]["project"] == "a"

    async def subtract_destinations(c):
        library.set_selection({"project": "a"})
        moved = await tool(c, "subtract_background", {"media": str(video), "background": str(photo)})
        made = moved["outputs"][0]
        assert made["kind"] == "video" and Path(made["path"]).parent == project.project_dir("a") / "video", moved
        assert moved["show"] == "a", moved
        stills = await tool(c, "subtract_background", {"media": [str(photo), str(photo)], "background": str(photo)})
        assert [o["kind"] for o in stills["outputs"]] == ["image", "image"], stills
        assert {Path(o["path"]).parent for o in stills["outputs"]} == {project.project_dir("a") / "generated"}, stills
        folder = tmp / "story"
        chosen = await tool(c, "subtract_background", {"media": str(video), "background": str(photo), "dest": str(folder)})
        assert Path(chosen["outputs"][0]["path"]).parent == folder.resolve(), chosen

    async def simulated(c):
        library.set_selection({"project": "a"})
        await refused(c, "simulate_projection", {"media": str(photo)}, "no surface photos")
        assets.pin("surface_lit", str(photo), by="app", name="a")
        assets.pin("surface", str(photo), by="app", name="a")
        # Looking at light on the wall: the light sheet, then the wall sheet with its numbers; no files.
        before = sorted(project.project_dir("a").rglob("*"))
        looked = (await c.call_tool("view_media", {"paths": [str(video)], "at": [0, 0.2], "on_wall": "both"})).content
        assert [b.type for b in looked] == ["text", "image", "text", "image"], looked
        assert "sheet of 2 frames" in looked[0].text and "on the wall (uncalibrated" in looked[2].text, looked[2].text
        assert "efficiency" in looked[2].text, looked[2].text
        assert sorted(project.project_dir("a").rglob("*")) == before, "a look leaves no files"
        args = {"media": str(photo), "subtracted": False}
        first = await tool(c, "simulate_projection", args)
        made = first["outputs"][0]
        assert Path(made["path"]).parent == project.project_dir("a") / "generated" and Path(made["light"]).is_file(), first
        assert first["albedo_from"] == "lit" and first["room_from"] == "dark" and not first["calibrated"], first
        assert library.render(made["path"])["record"]["tool"] == "simulate_projection"
        clip = (await tool(c, "simulate_projection", {"media": str(video)}))["outputs"][0]
        assert clip["kind"] == "video" and Path(clip["path"]).parent == project.project_dir("a") / "video", clip
        # A dial for one call doesn't stick; a saved one does, and a call can still move it.
        once = await tool(c, "simulate_projection", {**args, "calibration": {"projector_gain": 2}})
        assert once["calibration"] == {"projector_gain": 2.0} and not once["calibrated"], once
        assert not (project.project_dir("a") / "wall_model.json").exists()
        kept = await tool(c, "simulate_projection", {**args, "calibration": {"projector_gain": 2}, "save_calibration": True})
        assert kept["calibrated"] and Path(kept["saved"]).is_file(), kept
        later = await tool(c, "simulate_projection", {**args, "calibration": {"room_level": 0.1}})
        assert later["calibration"] == {"projector_gain": 2.0, "room_level": 0.1} and later["calibrated"], later
        await refused(c, "simulate_projection", {**args, "calibration": {"brightness": 2}}, "brightness")

    async def keyframes(c):
        import cv2
        import numpy as np

        library.set_selection({"project": "b"})
        rng = np.random.default_rng(1)
        wall = cv2.GaussianBlur(rng.integers(0, 90, (256, 256, 3), dtype=np.uint8), (5, 5), 0) + 15
        lit = wall.copy()
        cv2.circle(lit, (128, 128), 50, (230, 150, 60), -1)
        files = {name: tmp / f"{name}.png" for name in ("surface", "pool", "moved")}
        Image.fromarray(wall).save(files["surface"])
        Image.fromarray(lit).save(files["pool"])
        # A building that moved 3 px already shows on a wall; 1 px doesn't.
        Image.fromarray(np.roll(lit, 3, axis=1)).save(files["moved"])
        args = {"keyframes": [str(files["pool"]), str(files["moved"])], "background": str(files["surface"])}
        reply = (await c.call_tool("check_keyframes", args)).content
        assert [b.type for b in reply] == ["text", "image", "text", "image"], reply
        clean, moved = json.loads(reply[0].text), json.loads(reply[2].text)
        assert clean["do"] == "Fine as it is." and clean["shift_px"] < 0.5, clean
        assert moved["do"].startswith("Regenerate") and 2.5 < moved["shift_px"] < 3.5, moved
        assert not list(project.project_dir("b").rglob("*.png")), "a check leaves no files"
        # The reading: empty, saved, read back; too long a one is refused, since every prompt pays for it.
        assert (await tool(c, "show_info", {}))["surface_reading"] is None
        await tool(c, "save_surface_reading", {"reading": "Pale stone wall, slate roof.\n"})
        assert (await tool(c, "show_info", {}))["surface_reading"] == "Pale stone wall, slate roof."
        await refused(c, "save_surface_reading", {"reading": "x" * 1501}, "1500")

    async def explicit_shows(api):
        library.set_selection({"project": "a"})
        r = await api.post("/api/tool", json={"tool": "show_info", "project": "b", "args": {}})
        assert r.status_code == 200 and r.json()["show"] == "b", r.text
        r = await api.post("/api/tool", json={"tool": "import_photos",
                                              "args": {"project": "b", "paths": [str(photo)], "conform": False}})
        assert r.status_code == 200, r.text
        assert Path(r.json()["photos"][0]["path"]).parent == project.project_dir("b") / "captures", r.text
        r = await api.post("/api/render", json={"tool": "nano_banana", "project": "b", "count": 1,
                                                "args": {"prompt": "x", "dest": "project/segmentation"}})
        assert r.status_code == 200, r.text
        started = r.json()["jobs"][0]
        assert started["show"] == "b", started
        row = await finished(started["job"])
        assert row["project"] == "b" and Path(row["outputs"][0]).parent == project.project_dir("b") / "segmentation", row
        r = await api.post("/api/render", json={"tool": "nano_banana", "args": {"prompt": "x"}})
        assert r.json()["jobs"][0]["show"] == "a", r.text
        await finished(r.json()["jobs"][0]["job"])

    async def status_line(c):
        scene_dir = {"now": str(project.project_dir("a"))}

        async def connected():
            return None

        async def request(method, params=None):
            if method == "scene.getState":
                return {"json": "{}", "scene_dir": scene_dir["now"]}
            return {"entries": [], "rev": 1} if method == "changes.list" else {"effects": []}

        client = engine_tools._client
        client.ensure_connected, client.request = connected, request
        try:
            async def status():
                return (await c.call_tool("get_scene_context", {"scope": ["effects"]})).content[0].text

            library.set_selection({"project": "a"})
            text = await status()
            assert 'show: "a"' in text and "WARNING" not in text, text
            scene_dir["now"] = str(tmp / "standalone")
            text = await status()
            assert 'show: "a"' in text and f"WARNING: the engine plays {tmp / 'standalone'}" in text, text
            library.set_selection({"project": None})
            assert "show: none open" in await status()
        finally:
            del client.ensure_connected, client.request

    async def run():
        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=mcp.http_app(transport="streamable-http")),
                                base_url="http://hub")
        async with Client(mcp) as c, api:
            await surface(c)
            await read_order(c, api)
            await pinned_across_a_switch(c)
            await subtract_destinations(c)
            await simulated(c)
            await keyframes(c)
            await explicit_shows(api)
            await status_line(c)

    orig = (google_tools._client, google_tools._generate_one)
    google_tools._client = lambda: (None, "gemini")
    google_tools._generate_one = fake_generate
    try:
        asyncio.run(run())
    finally:
        google_tools._client, google_tools._generate_one = orig
        env.restore()
    print("  no project on /mcp; refusal, not projects/default; replies name the show; jobs stay pinned")


def test_groups():
    """Groups + the `group:<id>` target: the box rule's
    shared vectors, the merged view, a group's render inputs, a render's record, and a
    pack rebuild keeping the show's groups."""
    import asyncio
    import json
    import tempfile
    from pathlib import Path
    import numpy as np
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from PIL import Image, ImageDraw
    from wzrd.utils import VideoWriter
    from wzrd_mcp import hub, library, project, provenance
    from wzrd_mcp.engine_tools import _render_layers
    from wzrd_mcp.server import mcp

    # The box rule: render-core asserts these same vectors.
    for union, box in (([100, 100, 300, 200], [100, 94, 300, 206]),
                       ([0, 0, 1376, 768], [0, 0, 1376, 768]),
                       ([10, 20, 110, 520], [-80, 20, 200, 520]),
                       ([-40, 50, 900, 130], [-40, -109, 900, 290]),
                       ([200, 200, 333, 333], [200, 200, 333, 333])):
        assert provenance.group_box(union) == box, (union, provenance.group_box(union))

    # Old data (`layers` = regions): tags fold in and union; the sidecar replaces by id; [] = tombstone; unknown ids drop.
    old = {"layers": [{"id": "a", "tags": ["x"], "bbox": [0, 0, 10, 10]},
                      {"id": "b", "tags": ["x", "y"], "bbox": [0, 0, 10, 10]},
                      {"id": "c", "bbox": [0, 0, 10, 10]}],
           "groups": [{"id": "x", "members": ["c"]}, {"id": "ghost", "members": ["nope"]}]}
    merged = provenance.merged_groups(old, {"groups": {"y": [], "z": ["b", "nope"]}})
    assert {g["id"]: g["members"] for g in merged} == {"x": ["c", "a", "b"], "z": ["b"]}, merged
    # A box a member can't place in falls back to its bbox, as the engine's does.
    bad_box = {"regions": [{"id": "a", "source_box": [5, 5, 5, 5], "bbox": [100, 100, 300, 200]}],
               "groups": [{"id": "g", "members": ["a"]}]}
    assert provenance.merged_groups(bad_box, {})[0]["source_box"] == [100, 94, 300, 206]

    # Selector read-out, old and new spellings alike (tag = group, id = region); merge targets the same regions.
    pack_info = {"regions": old["layers"], "groups": [{"id": "x", "members": ["a", "b"]}]}
    for scene in ({"bindings": [{"id": "t", "select": {"tag": "x"}}, {"id": "m", "select": {"group": "x", "merge": True}},
                                {"id": "r", "select": {"id": "c"}}]},
                  {"layers": [{"id": "t", "select": {"group": "x"}}, {"id": "m", "select": {"group": "x", "merge": True}},
                              {"id": "r", "select": {"region": "c"}}]}):
        digest = _render_layers(scene, pack_info, {}, "digest", None)
        assert digest.count("[a,b]") == 2 and "merge=True" in digest and "[c]" in digest and "layers=3" in digest, digest
    # The operator's layer names (decks.json labels) show in quotes and are accepted as ids.
    named = _render_layers(scene, pack_info, {}, "digest", ["Front windows"], {"r": "Front windows"})
    assert '  r "Front windows": ' in named and "  t" not in named, named

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_groups_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    show = "groups-t"
    canvas = (1376, 768)
    masks = {}
    for name, x in (("a", 100), ("b", 300), ("c", 600)):
        im = Image.new("L", canvas)
        ImageDraw.Draw(im).rectangle((x, 100, x + 99, 199), fill=255)
        masks[name] = tmp / f"{name}.png"
        im.save(masks[name])
    surface = tmp / "surface.png"
    Image.new("RGB", canvas, "white").save(surface)
    video = tmp / "clip.mp4"
    with VideoWriter(str(video), 64, 64, 24) as w:
        for i in range(8):
            w.write(np.full((64, 64, 3), i * 10, np.uint8))

    async def build(names, tags=None):
        args = {"masks": [str(masks[n]) for n in names], "mask_ids": names, "surface_image": str(surface),
                "feather_px": 0, "project": show}
        return await hub.run_tool("build_pack", {**args, **({"tags": tags} if tags else {})})

    async def run():
        async with Client(mcp) as c:
            await hub.run_tool("set_project", {"name": show, "canvas": "16:9"})
            library.set_selection({"project": show})
            built = await build(["a", "b", "c"], {
                "regions": {"a": {"tags": ["tower"]}, "c": {"tags": ["tower"]}},
                "groups": [{"id": "row", "members": ["a", "b"]}, {"id": "tower", "members": ["b"]}],
            })
            pack_dir = Path(built["pack_dir"])
            assert built["region_count"] == 3 and "layer_count" not in built, built
            # A tags file comes out as groups, unioned; regions carry none.
            manifest = json.loads((pack_dir / "pack.json").read_text())
            assert manifest["region_count"] == 3 and "layers" not in manifest, manifest
            assert not any("tags" in region for region in manifest["regions"]), manifest["regions"]
            found = {g["id"]: set(g["members"]) for g in manifest["groups"]}
            assert found == {"row": {"a", "b"}, "tower": {"a", "b", "c"}}, found

            # The pack build remade the show's conditioning maps; show_info lists them, map: resolves.
            cond = Path(built["conditioning"])
            assert (cond / "regions_color.png").is_file() and not (cond / "depth_normals.png").exists(), built
            from wzrd_mcp import assets
            assert assets.expand_args({"x": "map:regions_color"})["x"] == str(cond / "regions_color.png")
            # A render recorded in another show, re-run here: that show's maps become this show's,
            # one this show lacks is reported, and material that isn't wall-bound is left alone.
            other = project.projects_root() / "elsewhere"
            theirs = {"control_input": str(other / "conditioning" / "regions_color.png"),
                      "images": [str(other / "styles" / "a.jpg"), str(other / "conditioning" / "depth_normals.png")]}
            rb = assets.rebase_args(theirs, show)
            assert rb["args"]["control_input"] == str(cond / "regions_color.png"), rb
            assert rb["args"]["images"] == theirs["images"], rb
            assert [(m["arg"], m["id"], m["from_show"]) for m in rb["missing"]] == [("images", "depth_normals", "elsewhere")], rb
            assert [s["id"] for s in rb["swapped"]] == ["regions_color"], rb

            # Another show's decks into this one (show setup's "Decks from"): tiles and layers
            # arrive, a layer aimed at a region this pack lacks lights the whole surface, what
            # played is stopped, the clips are marked as brought on purpose, twice adds nothing.
            from wzrd_mcp import deck_import
            other.mkdir(parents=True, exist_ok=True)
            clip = str(other / "video" / "loop.mov")
            (other / "decks.json").write_text(json.dumps({
                "schema": 1, "active": "Main", "layers": {"far": {"select": {"region": "not_here"}}},
                "decks": [{"name": "Main", "rows": {"layer:far": [{"path": clip, "id": None, "fp": None}, None,
                                                                    {"path": "generator:1", "generator": "x", "params": {}, "id": None, "fp": None}]}}]}))
            (other / "scene.json").write_text(json.dumps({"version": 1, "pack": "packs/p", "layers": [
                {"id": "far", "select": {"region": "not_here"}, "effect": "videoClip", "params": {"gain": 1, "image": {"clip": clip}}}]}))
            assert deck_import.counts()["elsewhere"] == {"decks": 1, "clips": 1, "generators": 1}
            got = deck_import.import_decks("elsewhere", show)
            assert (got["clips"], got["generators"], got["layers"], got["retargeted"]) == (1, 1, 1, ["far"]), got
            mine = json.loads((project.project_dir(show) / "decks.json").read_text())
            row = next(d for d in mine["decks"] if d["name"] == "Main")["rows"]["layer:far"]
            assert row[0]["wallOk"] is True and mine["layers"]["far"]["select"] == {"all": True, "merge": True}, mine
            far = next(b for b in json.loads((project.project_dir(show) / "scene.json").read_text())["layers"] if b["id"] == "far")
            assert far["select"] == {"all": True, "merge": True} and far["params"] == {"gain": 1}, far
            again = deck_import.import_decks("elsewhere", show)
            assert (again["clips"], again["generators"], again["layers"]) == (0, 0, 0), again

            # A group as render target: union mask + surface black outside it, cut to the padded box.
            r = json.loads((await c.call_tool("show_info", {"region": "group:row"})).content[0].text)
            assert "regions_outline" in r["maps"], r["maps"]
            assert all("tags" not in region for region in r["regions"]), r["regions"]
            row = next(g for g in r["groups"] if g["id"] == "row")
            assert row["source_box"] == [100, 86, 400, 214] and row["members"] == ["a", "b"], row
            inputs = r["region_inputs"]
            assert inputs["region"] == "group:row" and inputs["source_box"] == row["source_box"], inputs
            mask, shape = Image.open(inputs["mask"]).convert("L"), Image.open(inputs["shape"]).convert("L")
            assert mask.size == shape.size == (300, 128), mask.size
            # In the box: a, the gap between a and b, b, the padding above.
            for xy, lit in (((50, 64), True), ((150, 64), False), ((250, 64), True), ((50, 5), False)):
                assert (mask.getpixel(xy) == 255) == lit and (shape.getpixel(xy) > 200) == lit, xy

            # What a render's record says (every generator spreads `region_meta` into `_provenance`).
            # A stitched video records no region; make_playable(region=) files it.
            stitched = json.loads((await c.call_tool("concat_videos", {"videos": [str(video), str(video)]})).content[0].text)
            hap = json.loads((await c.call_tool("make_playable", {"video": stitched["output_video"], "region": "group:row"})).content[0].text)
            record = library.render(hap["clip"])["record"]
            assert record["region"] == "group:row" and record["source_box"] == row["source_box"], record

            # The operator's sidecar: free-text id, changed members, a tombstone.
            odd = "fabric/left:x y"
            identity = {"version": 1, "labels": {"a": "Operator A"},
                        "groups": {"tower": [], "row": ["a"], odd: ["a", "c"]}}
            (pack_dir / "identity.json").write_text(json.dumps(identity))
            view = {g["id"]: g for g in provenance.groups(show)}
            assert set(view) == {"row", odd}, view
            cut = provenance.region_inputs(f"group:{odd}", show)
            assert ":" not in Path(cut["mask"]).name and Path(cut["mask"]).parent.name == "auto", cut
            assert Image.open(provenance.region_inputs("group:row", show)["mask"]).size \
                == tuple(view["row"]["source_box"][i + 2] - view["row"]["source_box"][i] for i in (0, 1)), "members changed, no re-cut"
            try:
                await c.call_tool("show_info", {"region": "group:tower"})
                raise AssertionError("a removed group still resolves")
            except ToolError as exc:
                assert "group:row" in str(exc), exc

            # A pack on disk from before the rename reads the same.
            before = (provenance.regions(show), provenance.groups(show), provenance.region_inputs("a", show)["source_box"])
            manifest["layers"] = manifest.pop("regions")
            del manifest["region_count"]
            (pack_dir / "pack.json").write_text(json.dumps(manifest))
            assert (provenance.regions(show), provenance.groups(show),
                    provenance.region_inputs("a", show)["source_box"]) == before, before

            # Rebuild from that old pack and an old scene: groups come along minus lost members,
            # so the scene follows the new pack (in the new keys); labels stay behind; a removed
            # group stays removed.
            root = project.project_dir(show)
            scene_doc = json.loads((root / "scene.json").read_text())
            del scene_doc["layers"]
            scene_doc["bindings"] = [{"id": "t", "select": {"tag": "row"}},
                                     {"id": "g", "select": {"group": odd, "merge": True}}]
            (root / "scene.json").write_text(json.dumps(scene_doc))
            rebuilt = await build(["a", "c"])
            assert "note" not in rebuilt, rebuilt
            followed = json.loads((root / "scene.json").read_text())
            assert followed["pack"].endswith(Path(rebuilt["pack_dir"]).name)
            assert "bindings" not in followed and followed["layers"][0]["select"] == {"group": "row"}, followed
            carried = json.loads((Path(rebuilt["pack_dir"]) / "identity.json").read_text())
            assert carried["version"] == 1 and carried["labels"] == {}, carried
            assert carried["groups"] == {"row": ["a"], odd: ["a", "c"]}, carried
            assert {g["id"] for g in provenance.groups(show)} == {"row", odd}
            assert next(x for x in provenance.regions(show) if x["id"] == "a")["label"] == "a"

            # A group the new build defines itself wins over the carried one.
            rebuilt = await build(["a", "c"], {"groups": [{"id": "row", "members": ["c"]}]})
            assert {g["id"]: g["members"] for g in provenance.groups(show)} == {"row": ["c"], odd: ["a", "c"]}

            # A tags dict's per-mask key keeps working under its old spelling (the wizard's labels).
            rebuilt = await build(["a", "c"], {"layers": {"a": {"label": "Old key"}}})
            labelled = json.loads((Path(rebuilt["pack_dir"]) / "pack.json").read_text())["regions"]
            assert next(x for x in labelled if x["id"] == "a")["label"] == "Old key", labelled

            # No masks (a show with no segmentation map): one region covering the whole canvas.
            wall = await build([])
            whole = json.loads((Path(wall["pack_dir"]) / "pack.json").read_text())["regions"]
            assert wall["region_count"] == 1 and [x["id"] for x in whole] == ["wall"], whole
            assert whole[0]["bbox"] == [0, 0, *canvas], whole[0]

    try:
        asyncio.run(run())
    finally:
        env.restore()
        shutil.rmtree(tmp, ignore_errors=True)


# ── Test registry ───────────────────────────────────────────────────────────

def test_netwait():
    """A network outage doesn't kill a render: Nano Banana waits, re-sends, and lands its file;
    Kling keeps polling the job it has instead of paying for a second one."""
    import asyncio
    import base64
    import io
    import json
    import socket
    import tempfile
    import time
    from pathlib import Path

    import aiohttp
    import httpx
    from PIL import Image

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_net_"))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"), WZRD_PROJECT=None,
               GEMINI_API_KEY="test", FAL_KEY="test", PIKA_API_KEY="test", also=("GOOGLE_GEMINI_BASE_URL",))

    from wzrd_mcp.server import mcp  # first: it registers the tool modules in their working order
    from fastmcp.exceptions import ToolError
    from wzrd_mcp import fal_tools, google_tools, jobs, netwait, pika_tools

    with socket.socket() as s:  # a port nobody listens on yet: "the internet is down"
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ["GOOGLE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{port}"
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 10, 10)).save(buf, "PNG")
    png = buf.getvalue()
    reply = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png).decode()}}]}}]}).encode()
    requests = []

    async def serve(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(int(l.split(b":")[1]) for l in head.split(b"\r\n") if l.lower().startswith(b"content-length"))
        await reader.readexactly(length)
        requests.append(1)
        if len(requests) == 1:  # the request went out, then the reply never comes (dead socket)
            await asyncio.sleep(30)
            return
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (len(reply), reply))
        await writer.drain()
        writer.close()

    async def until(pred, what, seconds=40):
        for _ in range(int(seconds / 0.05)):
            if pred():
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}")

    async def nano_banana_outage():
        t = await mcp.get_tool("nano_banana")
        res = await t.run({"prompt": "x", "wait": False})
        job = json.loads(res.content[0].text)["job"]
        await until(lambda: "net_wait_s" in jobs.get(job), "the job to report waiting for internet")
        assert jobs.get(job)["status"] == "running" and not requests
        server = await asyncio.start_server(serve, "127.0.0.1", port)  # the internet comes back
        try:
            await until(lambda: jobs.get(job)["status"] != "running", "the job to end")
        finally:
            server.close()
        final = jobs.get(job)
        assert final["status"] == "done", final["error"]
        assert "net_wait_s" not in final
        assert len(requests) == 2, "a silently dead request is sent again, once"
        assert len(final["outputs"]) == 1 and Path(final["outputs"][0]).stat().st_size >= len(png)

    async def cap_and_passthrough():
        calls = []

        async def lost():
            calls.append(1)
            raise aiohttp.ServerDisconnectedError()

        async def bug():
            calls.append(1)
            raise ValueError("not a network problem")

        for op, want in ((lost, netwait.MAX_RESENDS + 1), (bug, 1)):
            calls.clear()
            try:
                await netwait.through_outages(op, host="x", tool="t")
                raise AssertionError("should have failed")
            except ToolError as exc:  # an outage reads as a refusal, not a crash (feedback 2026-12-25)
                assert op is lost and "ServerDisconnectedError" in str(exc), exc
            except ValueError:
                assert op is bug
            assert len(calls) == want, f"{op.__name__}: {len(calls)} calls, want {want}"

    async def kling_keeps_its_job():
        # no key: an actionable refusal before the input upload, not a fal_client crash (feedback 2026-11-25)
        key = os.environ.pop("FAL_KEY")
        try:
            await fal_tools._to_fal_urls(["/nonexistent.png"])
            raise AssertionError("uploaded without a FAL key")
        except ToolError as exc:
            assert "FAL_KEY" in str(exc), exc
        finally:
            os.environ["FAL_KEY"] = key
        # after FAL accepted the request, neither a lost connection nor a 5xx buys a second job
        for first_poll_error in (httpx.ConnectError("connection lost"), RuntimeError("502 Bad Gateway")):
            submits, gets = [], []

            class Handle:
                request_id = "r1"

                def cancel(self):
                    pass

                def get(self):
                    gets.append(1)
                    if len(gets) == 1:
                        raise first_poll_error
                    return {"video": {"url": "https://x/y.mp4"}}

            fal_tools.fal_client.submit = lambda *a, **k: submits.append(1) or Handle()
            result = await fal_tools._fal_subscribe("ep", {}, tool_name="t")
            assert result["video"]["url"] and len(gets) == 2, first_poll_error
            assert len(submits) == 1, f"{first_poll_error!r} after the submit submitted (and paid for) a second job"

    async def stalled_jobs_resubmit():
        # a job stuck on the provider's side is given up after its stall cap and submitted again
        fal_tools._STALL_S, pika_tools._STALL_S, pika_tools._POLL_S = 0.3, 0.2, 0.01
        submits, cancels = [], []

        class Handle:
            def __init__(self):
                self.request_id = f"r{len(submits)}"

            def cancel(self):
                cancels.append(self.request_id)

            def get(self):
                if self.request_id == "r1":
                    time.sleep(1)  # never done in time
                return {"video": {"url": "https://x/y.mp4"}}

        fal_tools.fal_client.submit = lambda *a, **k: submits.append(1) or Handle()
        result = await fal_tools._fal_subscribe("ep", {}, tool_name="t")
        assert result["video"]["url"] and len(submits) == 2 and cancels == ["r1"], (submits, cancels)

        def pika(req):
            if req.method == "POST":
                pika_submits.append(1)
                return httpx.Response(200, json={"id": f"j{len(pika_submits)}", "status": "queued"})
            done = req.url.path.endswith("/j2")
            return httpx.Response(200, json={"id": "j", "status": "completed" if done else "queued"})

        pika_submits = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(pika)) as client:
            job = await pika_tools._run_job(client, "image-to-video", {}, "t", None)
        assert job["status"] == "completed" and len(pika_submits) == 2, pika_submits

    orig = (netwait.through_outages, netwait.PROBE_EVERY_S, netwait.MAX_BACKOFF_S, netwait.is_up,
            google_tools._ATTEMPT_TIMEOUT_S, fal_tools.fal_client.submit, fal_tools._STALL_S,
            pika_tools._STALL_S, pika_tools._POLL_S)
    try:
        netwait.through_outages = lambda op, **kw: orig[0](op, **{**kw, "host": "127.0.0.1", "port": port})
        netwait.PROBE_EVERY_S, netwait.MAX_BACKOFF_S = 0.1, 0.01
        google_tools._ATTEMPT_TIMEOUT_S = {"1K": 1, "2K": 1, "4K": 1}
        google_tools._client.cache_clear()

        async def up(host, port=443):
            return True

        async def run():
            await nano_banana_outage()
            netwait.through_outages = orig[0]
            netwait.is_up = up
            await cap_and_passthrough()
            await kling_keeps_its_job()
            await stalled_jobs_resubmit()

        asyncio.run(run())
    finally:
        netwait.through_outages, netwait.PROBE_EVERY_S, netwait.MAX_BACKOFF_S, netwait.is_up = orig[:4]
        (google_tools._ATTEMPT_TIMEOUT_S, fal_tools.fal_client.submit, fal_tools._STALL_S,
         pika_tools._STALL_S, pika_tools._POLL_S) = orig[4:]
        google_tools._client.cache_clear()
        env.restore()
    print("  outage → waits → re-sends → file lands; Kling polls its job, never re-submits; "
          "a stalled Kling / Pika job is re-submitted")


def test_clip_import():
    """Files dropped on a clip deck: /api/clips/import converts what it must, beside the source, batch-safe, and uses a matching clip already there."""
    import asyncio
    import json
    import subprocess
    import tempfile
    from pathlib import Path
    import httpx
    from wzrd_mcp.server import mcp
    from wzrd_mcp import jobs, library, media_tools

    tmp = Path(tempfile.mkdtemp(prefix="wzrd_import_", dir=_result_dir("clip_import")))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    drop = tmp / "drop"
    drop.mkdir()

    def make(name, *fmt):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x32:rate=8:d=1",
                        *fmt, str(drop / name)], check=True)
        return str(drop / name)

    # Same stem twice, a source that is already a .mov, a HAP, a damaged file, not a video.
    a_mp4 = make("a.mp4", "-pix_fmt", "yuv420p")
    a_mkv = make("a.mkv", "-pix_fmt", "yuv420p")
    b_mov = make("b.mov", "-pix_fmt", "yuv420p")
    hap = make("ready.mov", "-c:v", "hap")
    bad = drop / "bad.mp4"
    bad.write_bytes(os.urandom(4000))
    txt = drop / "notes.txt"
    txt.write_text("hi")

    async def run():
        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=mcp.http_app(transport="streamable-http")),
                                base_url="http://hub")

        async def drop_files(paths):
            r = await api.post("/api/clips/import", json={"paths": paths})
            assert r.status_code == 200, r.text
            return {Path(e["source"]).name: e for e in r.json()["clips"]}

        async def settled():
            t_end = time.perf_counter() + 30
            while any(j["status"] == "running" for j in jobs.recent(50)):
                assert time.perf_counter() < t_end, "conversions never finished"
                await asyncio.sleep(0.05)

        got = await drop_files([a_mp4, a_mkv, b_mov, hap, str(bad), str(txt)])
        # One unreadable file only skips itself.
        assert got["bad.mp4"]["action"] == got["notes.txt"]["action"] == "skip", got
        assert got["ready.mov"]["action"] == "ready" and got["ready.mov"]["clip"] == str(drop / "ready.mov"), got
        # Two sources with one stem get two files; a .mov never overwrites itself.
        clips = {n: got[n]["clip"] for n in ("a.mp4", "a.mkv", "b.mov")}
        assert all(got[n]["action"] == "convert" and got[n]["job"] for n in clips), got
        assert clips == {"a.mp4": str(drop / "a.mov"), "a.mkv": str(drop / "a_2.mov"), "b.mov": str(drop / "b_hap.mov")}, clips

        await settled()
        assert all(Path(p).is_file() for p in clips.values()), clips
        assert not [j for j in jobs.recent(50) if j["status"] == "failed"], jobs.recent(50)

        # Dropped again: the HAP is recognised as this source's, no second conversion.
        again = await drop_files([a_mp4])
        assert again["a.mp4"]["action"] == "ready" and again["a.mp4"]["clip"] == clips["a.mp4"], again

        # A folder counts as the media directly in it.
        whole = await drop_files([str(drop)])
        assert {"a.mp4", "ready.mov", "bad.mp4"} <= set(whole) and "notes.txt" not in whole, whole
        await settled()

        # Reuse on drop: a folder per case, each one source + the .mov beside it.
        graph = {
            "pattern": "testsrc=size=64x32:rate=8:d=3",
            "other": "smptebars=size=64x32:rate=8:d=3",
            "dark_pattern": "color=black:size=64x32:rate=8:d=1.5,format=rgb24[a];"
                            "testsrc=size=64x32:rate=8:d=1.5,format=rgb24[b];[a][b]concat=n=2",
            "dark_other": "color=black:size=64x32:rate=8:d=1.5,format=rgb24[a];"
                          "smptebars=size=64x32:rate=8:d=1.5,format=rgb24[b];[a][b]concat=n=2",
            "short": "testsrc=size=64x32:rate=8:d=2",
            "wide": "testsrc=size=128x64:rate=8:d=3",
        }

        def video(folder, name, source, *fmt):
            folder.mkdir(exist_ok=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", graph[source], *fmt, str(folder / name)],
                           check=True)
            return folder / name

        dxv = ("-c:v", "dxv", "-format", "dxt1")
        h264 = ("-pix_fmt", "yuv420p")

        def case(name, source, beside, *fmt):
            folder = tmp / name
            return video(folder, "x.mp4", source, *h264), video(folder, "x.mov", beside, *(fmt or dxv))

        async def converts(name, source, beside, expect="x_2.mov"):
            mp4, _ = case(name, source, beside)
            entry = (await drop_files([str(mp4)]))["x.mp4"]
            assert entry["action"] == "convert" and entry["clip"] == str(mp4.parent / expect) and not entry["reused"], entry
            assert entry["codec"] == "dxv" and entry["job"], entry
            await settled()
            return entry

        # A true pair: plays the foreign .mov as it is.
        mp4, mov = case("match", "pattern", "pattern")
        before, stamp = mov.read_bytes(), mov.stat().st_mtime_ns
        library.index_file(mov)
        library.label([str(mov)], score=7)  # on the foreign render it has until it's linked
        entry = (await drop_files([str(mp4)]))["x.mp4"]
        assert entry["action"] == "ready" and entry["clip"] == str(mov) and entry["reused"], entry
        assert entry["codec"] is None and not entry.get("job"), entry
        assert sorted(f.name for f in mp4.parent.iterdir()) == ["x.mov", "x.mp4"]
        assert library.resolve_id(str(mov)) == library.resolve_id(str(mp4)), "linked in the library"
        assert library.item(str(mov))["variant"] == "playable" and library.item(str(mov))["codec"] == "dxv"
        assert library.item(str(mp4))["score"] == 7, "labels move over to a render that has none"
        # A second drop answers without looking at a frame.
        real_same = media_tools._same_picture
        media_tools._same_picture = lambda *a: (_ for _ in ()).throw(AssertionError("second drop ran the picture check"))
        try:
            again = (await drop_files([str(mp4)]))["x.mp4"]
        finally:
            media_tools._same_picture = real_same
        assert again["action"] == "ready" and again["clip"] == str(mov), again
        # A re-index keeps the link, and the file stays byte-identical.
        library.index_file(mov, force=True)
        assert library.resolve_id(str(mov)) == library.resolve_id(str(mp4))
        assert mov.read_bytes() == before and mov.stat().st_mtime_ns == stamp, "the .mov was written to"

        # The tool: no codec reuses, an explicit codec always encodes (and leaves the match alone).
        t = await mcp.get_tool("make_playable")
        res = json.loads((await t.run({"video": str(mp4)})).content[0].text)
        assert res["reused"] and res["clip"] == str(mov) and res["clip_info"]["codec"] == "dxv", res
        assert res["clip_info"]["size"] == [64, 32] and not res["clip_info"]["padded"], res
        res = json.loads((await t.run({"video": str(mp4), "codec": "hap_q"})).content[0].text)
        assert not res.get("reused") and res["clip"] != str(mov) and res["clip_info"]["codec"] == "hap_q", res
        assert mov.read_bytes() == before, "the .mov was written to"

        # Everything that isn't the same footage converts, beside it.
        await converts("different", "pattern", "other")
        await converts("dark_opening", "dark_pattern", "dark_other")
        await converts("length", "pattern", "short")
        await converts("size", "pattern", "wide")
        # The match sits in another folder: only the source's own folder counts.
        other = tmp / "elsewhere"
        video(other, "x.mov", "pattern", *dxv)
        lone = video(tmp / "lone", "x.mp4", "pattern", *h264)
        entry = (await drop_files([str(lone)]))["x.mp4"]
        assert entry["action"] == "convert" and entry["clip"] == str(lone.with_suffix(".mov")), entry
        await settled()
        # Encoded once: the file it wrote answers the next drop.
        entry = (await drop_files([str(lone)]))["x.mp4"]
        assert entry["action"] == "ready" and entry["clip"] == str(lone.with_suffix(".mov")), entry

        # A source with alpha can't play from a DXT1 of the same picture.
        folder = tmp / "alpha"
        src = video(folder, "x.mkv", "pattern", "-vf", "format=rgba", "-c:v", "png")
        video(folder, "x.mov", "pattern", *dxv)
        entry = (await drop_files([str(src)]))["x.mkv"]
        assert entry["action"] == "convert" and entry["codec"] == "hap_alpha" and entry["clip"] == str(folder / "x_2.mov"), entry
        await settled()

        # A dropped DXV plays as it is, a variant the engine can't play gets converted.
        folder = tmp / "dxv_drop"
        plain = video(folder, "plain.mov", "pattern", *dxv)
        entry = (await drop_files([str(plain)]))["plain.mov"]
        assert entry["action"] == "ready" and entry["clip"] == str(plain) and not entry["reused"], entry
        variant = folder / "variant.mov"
        variant.write_bytes(plain.read_bytes().replace(b"1TXD", b"6GCY"))
        # (Only the plan: the patched file holds DXT1 data, so a real conversion of it would fail.)
        entry = media_tools.plan_import([str(variant)])[0]
        assert entry["action"] == "convert" and entry["codec"] == "hap_q" and entry["clip"] == str(folder / "variant_hap.mov"), entry

    try:
        asyncio.run(run())
    finally:
        env.restore()


def test_clip_smooth():
    """/api/clips/smooth: N× the frames at the same duration, the source's pixels untouched, a hard cut held, not morphed."""
    import asyncio
    import subprocess
    import tempfile
    from pathlib import Path
    import httpx
    import numpy as np
    from wzrd.interpolate import available
    from wzrd_mcp import jobs, library
    from wzrd_mcp.server import mcp

    if not available()[0]:
        raise _Skip(available()[1])
    tmp = Path(tempfile.mkdtemp(prefix="wzrd_smooth_", dir=_result_dir("clip_smooth")))
    env = _Env(WZRD_MEDIA_ROOT=str(tmp / "media"), WZRD_PROJECTS_ROOT=str(tmp / "projects"))
    w, h = 320, 180
    clip = tmp / "cut.mov"  # one second of moving test pattern, then a hard cut to a flat colour
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24:d=1",
                    "-f", "lavfi", "-i", f"color=c=white:size={w}x{h}:rate=24:d=0.5",
                    "-filter_complex", "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]concat=n=2",
                    "-c:v", "hap", str(clip)], check=True)

    def frames(path):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, "u1").reshape(-1, h, w, 3).astype(float)

    def seconds(path):
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(path)], capture_output=True, text=True, check=True).stdout)

    async def run():
        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=mcp.http_app(transport="streamable-http")),
                                base_url="http://hub")
        assert (await api.get("/api/clips/smooth")).json()["available"] is True
        r = await api.post("/api/clips/smooth", json={"path": str(clip), "factor": 4})
        assert r.status_code == 200, r.text
        started = r.json()
        assert started["action"] == "running" and started["job"], started
        t_end = time.perf_counter() + 120
        while jobs.get(started["job"])["status"] == "running":
            assert time.perf_counter() < t_end, "smoothing never finished"
            await asyncio.sleep(0.05)
        assert jobs.get(started["job"])["status"] == "done", jobs.get(started["job"])
        out = Path(started["clip"])
        assert out == tmp / "cut_smooth4x.mov" and out.is_file(), started
        # Asked again: the finished file, no second job.
        again = (await api.post("/api/clips/smooth", json={"path": str(clip), "factor": 4})).json()
        assert again["action"] == "ready" and again["clip"] == str(out), again
        return out

    try:
        out = asyncio.run(run())
        a, b = frames(clip), frames(out)
        smoothed = {"codec": library.item(str(out))["codec"]}
        assert len(b) == len(a) * 4, (len(a), len(b))
        assert abs(seconds(out) - seconds(clip)) < 0.01, (seconds(out), seconds(clip))
        # Every 4th frame is the source frame: no colour or brightness shift through the pipe.
        moving = a[:24]
        assert np.abs(b[:96:4] - moving).mean() < 3, np.abs(b[:96:4] - moving).mean()
        # In-betweens differ from both neighbours: it really interpolated.
        assert np.abs(b[1] - b[0]).mean() > 0.1 and np.abs(b[1] - b[4]).mean() > 0.1
        # The cut (source frame 23 → 24) holds: the frames before it repeat, then one jump.
        held = [np.abs(b[i] - b[i + 1]).mean() for i in range(92, 95)]
        assert max(held) < 0.01, held
        assert np.abs(b[95] - b[96]).mean() > 50
        # The same render as far as the library goes: labels are shared.
        assert library.resolve_id(str(out)) == library.resolve_id(str(clip))
        assert smoothed["codec"] == "dxv", smoothed

        # A DXV goes in by its mp4 master when it has one, at sizes a HAP couldn't hold; 202 and 114 round up to 4.
        small = tmp / "small"
        small.mkdir()
        graph = "testsrc2=size=202x114:rate=24:d=0.5"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", graph, "-pix_fmt", "yuv420p", "-vf", "pad=204:116",
                        str(small / "s.mp4")], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(small / "s.mp4"), "-vf", "crop=202:114:0:0", "-c:v", "dxv",
                        "-format", "dxt1", str(small / "s.mov")], check=True)
        from wzrd.interpolate import smooth_clip
        res = smooth_clip(small / "s.mov", small / "s_2x.mov", 2)
        assert res["codec"] == "dxv" and res["source"] == str(small / "s.mp4") and res["size"] == [204, 116], res
        assert res["frames"] == 24, res
        # HAP Q stays HAP Q.
        q = tmp / "q.mov"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x32:rate=24:d=0.5", "-c:v", "hap",
                        "-format", "hap_q", str(q)], check=True)
        assert smooth_clip(q, tmp / "q_2x.mov", 2)["codec"] == "hap_q"
        # A DXV with alpha is refused, by its tag.
        alpha = tmp / "dxt5.mov"
        alpha.write_bytes((small / "s.mov").read_bytes().replace(b"1TXD", b"5TXD"))
        try:
            smooth_clip(alpha, tmp / "never.mov", 2)
            raise AssertionError("smoothed a clip with alpha")
        except ValueError as exc:
            assert "alpha" in str(exc), exc
    finally:
        env.restore()


def test_hub_restart():
    """The hub restarts onto new code only once the edit has settled and nothing uses it, and never over the JSON it writes itself."""
    import tempfile
    from pathlib import Path
    from wzrd_mcp import hub

    code = Path(tempfile.mkdtemp(prefix="wzrd_code_", dir=_result_dir("hub_restart")))
    mod, own_json = code / "tools.py", code / "spec.json"
    mod.write_text("x = 1\n")
    now = time.time()
    os.utime(mod, (now - 1000, now - 1000))
    roots = (code,)
    started = hub.code_stamp(roots)
    assert hub.stale_code(started, now, roots) is None, "unchanged code"
    own_json.write_text("{}")  # the hub's own TextureFlow spec cache, written at runtime
    os.utime(own_json, (now - 120, now - 120))
    assert hub.stale_code(started, now, roots) is None, "a JSON the hub writes must not restart it"
    os.utime(mod, (now - 5, now - 5))
    assert hub.stale_code(started, now, roots) is None, "an edit still settling"
    os.utime(mod, (now - 120, now - 120))
    assert "code changed" in (hub.stale_code(started, now, roots) or ""), "a settled edit on an unused hub"
    hub.Activity.inflight += 1  # another agent's synchronous tool call
    try:
        assert hub.stale_code(started, now, roots) is None, "restarted under a call in flight"
    finally:
        hub.Activity.inflight -= 1

    # The app's always-open jobs long-poll is not a call in flight (it kept every hub "in use"); a plain call is.
    import asyncio
    seen = {}

    async def app(scope, receive, send):
        seen[scope["path"]] = hub.in_use(hub.usage())

    for path, qs in (("/api/jobs", b"version=2&wait=20&limit=60"), ("/api/library/list", b"")):
        asyncio.run(hub.Activity(app)({"type": "http", "method": "GET", "path": path, "query_string": qs}, None, None))
    assert seen == {"/api/jobs": None, "/api/library/list": "1 call(s) in flight"}, seen


def test_perf_gate():
    """The gate's coordination, on a fake engine (no GPU): a load that hits the last-green binary too is NOISE, a
    cost only the new binary has is FAIL, the same binary is never measured twice, a held GPU means no verdict."""
    import stat
    import subprocess
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp(prefix="wzrd-perf-test-"))
    load_file, runs_file = tmp / "load", tmp / "runs"
    load_file.write_text("0")

    def fake_engine(name, gpu_ms):
        # Reads as its own cost + the machine's load. Writes the fields the gate judges.
        path = tmp / name
        path.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
with open({str(runs_file)!r}, "a") as fh:
    fh.write({name!r} + chr(10))
ms = {gpu_ms} + float(Path({str(load_file)!r}).read_text())
Path(sys.argv[sys.argv.index("--bench-out") + 1]).write_text(json.dumps({{
    "machine": {{"adapter": "fake-gpu"}},
    "perf": {{"frame": {{"work": {{"p95": 0.5, "max": 1.0}}}}, "gpu": {{"total": {{"p95": ms}}}}}}, "actions": {{}}}}))
""")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def gate(engine, *args):
        env = {**os.environ, "WZRD_PERF_STATE": str(tmp / "state")}
        cmd = [sys.executable, "scripts/perf_gate.py", "smoke", "--engine", str(engine), *args]
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    def runs():
        return runs_file.read_text().split() if runs_file.exists() else []

    green = fake_engine("green", 2.0)
    r = gate(green)
    assert r.returncode == 0, r.stdout + r.stderr
    assert runs() == ["green", "green"], runs()

    # The same binary again: answered from the stored pass, nothing rendered.
    r = gate(green)
    assert r.returncode == 0 and "reused" in r.stdout, r.stdout
    assert len(runs()) == 2, runs()

    # Over the 8 ms budget, but the last-green binary reads as high under the same load.
    load_file.write_text("7")
    r = gate(fake_engine("innocent", 2.5))
    assert r.returncode == 0 and "NOISE" in r.stdout, r.stdout + r.stderr
    assert "green" in runs()[2:], runs()

    # Over the budget with the machine quiet, and only on this binary.
    load_file.write_text("0")
    r = gate(fake_engine("slow", 9.0))
    assert r.returncode == 1 and "confirmed" in r.stdout, r.stdout + r.stderr

    # Someone holds the GPU: no verdict rather than a FAIL, and nothing rendered.
    before = len(runs())
    holder = subprocess.Popen(
        [sys.executable, "scripts/perf_lock.py", "run", "--label", "test", "--", "sleep", "30"],
        env={**os.environ, "WZRD_PERF_STATE": str(tmp / "state")})
    try:
        deadline = time.monotonic() + 10
        while not (tmp / "state" / "gpu.json").exists() or b"sleep" not in (tmp / "state" / "gpu.json").read_bytes():
            assert time.monotonic() < deadline, "holder never took the lock"
            time.sleep(0.1)
        r = gate(fake_engine("blocked", 2.0), "--max-wait", "1")
        assert r.returncode == 3 and "BUSY" in r.stdout, r.stdout + r.stderr
        assert len(runs()) == before, runs()
    finally:
        holder.terminate()
        holder.wait()
    shutil.rmtree(tmp, ignore_errors=True)


TESTS = {    "darken": test_darken,
    "detect": test_detect,
    "throw": test_throw,
    "align": test_align,
    "rectify": test_rectify,
    "subtract": test_subtract,
    "wall_model": test_wall_model,
    "islands": test_islands,
    "region_edits": test_region_edits,
    "pack": test_pack,
    "conditioning": test_conditioning,
    "concat": test_concat,
    "check_frames": test_check_frames,
    "clips": test_clips,
    "clip_smooth": test_clip_smooth,
    "clip_import": test_clip_import,
    "effect_labels": test_effect_labels,
    "engine_reads": test_engine_reads,
    "mcp": test_mcp,
    "hub_restart": test_hub_restart,
    "groups": test_groups,
    "growth": test_growth,
    "depth_tune": test_depth_tune,
    "walker": test_walker,
    "sheets": test_sheets,
    "drawings": test_drawings,
    "netwait": test_netwait,
    "perf_gate": test_perf_gate,
    "textureflow": test_textureflow,
}


# ── Helpers ─────────────────────────────────────────────────────────────────

class _Skip(Exception):
    """Raised by a test that can't run here (a missing input, a platform feature): the runner counts it as SKIP."""


class _MissingFile(_Skip):
    pass


def _require(*paths):
    for p in paths:
        if not os.path.isfile(p):
            raise _MissingFile(f"required input file not found: {p}")


class _Env:
    """Point env vars at a test's temp dirs, then put back exactly the keys it named (unset ones are unset again).

    `name=value` sets a key, `name=None` unsets it; `also` names keys the test sets later, restored the same way.
    Use as `with _Env(...):`, or `env = _Env(...)` with `env.restore()` in the test's own `finally`.
    """

    def __init__(self, also=(), **values):
        self.saved = {k: os.environ.get(k) for k in (*values, *also)}
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def restore(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def _result_dir(test_name):
    """Create and return test_results/<test_name>/, clearing any previous run."""
    d = os.path.join(RESULTS_ROOT, test_name)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    return d


def _copy_input(src, dst_dir):
    """Copy an input file into dst_dir, preserving the basename."""
    shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))


def _run_test(name, fn):
    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")
    t0 = time.perf_counter()
    try:
        fn()
        elapsed = time.perf_counter() - t0
        print(f"  PASS  ({elapsed:.2f}s)")
        return True
    except _Skip as e:
        elapsed = time.perf_counter() - t0
        print(f"  SKIP  {e}  ({elapsed:.2f}s)")
        return None  # skip
    except Exception:
        elapsed = time.perf_counter() - t0
        traceback.print_exc()
        print(f"  FAIL  ({elapsed:.2f}s)")
        return False


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="WZRD smoke tests")
    parser.add_argument("modules", nargs="*", metavar="MODULE",
                        help=f"modules to test: {', '.join(TESTS)}")
    parser.add_argument("--all", action="store_true", help="test every module")
    args = parser.parse_args()

    if args.all:
        selected = list(TESTS)
    elif args.modules:
        bad = [m for m in args.modules if m not in TESTS]
        if bad:
            parser.error(f"unknown module(s): {', '.join(bad)}")
        selected = args.modules
    else:
        parser.print_help()
        sys.exit(0)

    passed, failed, skipped = 0, 0, 0
    for name in selected:
        result = _run_test(name, TESTS[name])
        if result is True:
            passed += 1
        elif result is False:
            failed += 1
        else:
            skipped += 1

    print(f"\n{'='*60}")
    print(f"  {passed} passed, {failed} failed, {skipped} skipped")
    print(f"{'='*60}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
