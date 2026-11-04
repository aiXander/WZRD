"""The surface kit from a pack on disk: names people and Makers both use."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from crowd_conductor.fakes import write_fixture_show
from crowd_conductor.surface import NoPack, _label_point, _phone_shape, build_kit, make_qr


def test_regions_md_uses_the_specs_line_format(tmp_path):
    show = write_fixture_show(tmp_path / "show", groups=[{"id": "towers", "members": ["tower_l", "tower_r"]}])
    kit = build_kit(show, tmp_path / "out")
    lines = kit.regions_md.splitlines()
    assert lines[0] == '`tower_l` "Left tower": group towers; full height left; box 0,0 106x180'
    assert lines[1] == '`clock` "Clock": upper centre; box 106,0 107x90'
    assert (tmp_path / "out" / "regions.md").read_text() == kit.regions_md
    assert kit.regions[0] == {"id": "tower_l", "label": "Left tower", "group": "towers"}
    assert kit.canvas == (320, 180)
    assert kit.lit.endswith("surface_lit.png") and kit.dark.endswith("surface.png")
    assert kit.unlabelled == []


def test_identity_sidecar_wins_over_the_manifest(tmp_path):
    show = write_fixture_show(
        tmp_path / "show",
        groups=[{"id": "gone", "members": ["clock"]}, {"id": "replaced", "members": ["clock"]}],
        identity={"labels": {"clock": "The Moon"}, "groups": {"gone": [], "replaced": ["door", "ghost"], "new": ["clock"]}})
    kit = build_kit(show, tmp_path / "out")
    by_id = {r["id"]: r for r in kit.regions}
    assert by_id["clock"] == {"id": "clock", "label": "The Moon", "group": "new"}, "tombstoned group dropped, label replaced"
    assert by_id["door"]["group"] == "replaced", "a same-id group replaces members; unknown members drop"


def test_unnamed_regions_are_reported_so_preflight_can_say_so(tmp_path):
    w, h = 320, 180
    show = write_fixture_show(tmp_path / "show", regions=[
        {"id": "region_1", "label": "region_1", "bbox": [0, 0, w, h // 2]},
        {"id": "named", "label": "Named", "bbox": [0, h // 2, w, h]}])
    assert build_kit(show, tmp_path / "out").unlabelled == ["region_1"]


def test_map_outlines_each_region_on_the_lit_photo(tmp_path):
    kit = build_kit(write_fixture_show(tmp_path / "show"), tmp_path / "out")
    photo = Image.open(kit.lit).convert("RGB")
    drawn = Image.open(kit.map_png).convert("RGB")
    assert drawn.size == photo.size
    assert drawn.getpixel((105, 150)) != photo.getpixel((105, 150)), "the left tower's inner edge is drawn"
    assert drawn.getpixel((60, 30)) == photo.getpixel((60, 30)), "inside the region the photo shows"


def _points(path: str) -> list[set[tuple[int, int]]]:
    """Each subpath of an `M x yL x y...Z` path as its set of corners."""
    return [{tuple(int(n) for n in pair.split()) for pair in sub[1:].split("L")} for sub in path.split("Z") if sub]


def test_phone_outlines_lie_on_the_photo_at_any_size_with_small_regions_on_top(tmp_path):
    kit = build_kit(write_fixture_show(tmp_path / "show"), tmp_path / "out")
    assert [r["id"] for r in kit.phone_regions][-2:] in (["clock", "door"], ["door", "clock"]), "the small ones stack last"
    clock = next(r for r in kit.phone_regions if r["id"] == "clock")
    assert clock["label"] == "Clock" and clock["group"] is None
    # The clock's box is x 106-213 of 320, y 0-90 of 180.
    assert _points(clock["shape"]) == [{(331, 0), (666, 0), (666, 500), (331, 500)}]
    assert 331 <= clock["at"][0] <= 666 and 0 <= clock["at"][1] <= 500


def test_a_ring_keeps_its_hole_and_loses_its_specks():
    mask = Image.new("L", (320, 320), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([40, 40, 279, 279], fill=255)
    draw.rectangle([120, 120, 199, 199], fill=0)
    draw.rectangle([0, 0, 1, 1], fill=255)  # a speck
    shape, at, _ = _phone_shape(mask)
    outer, hole = sorted(_points(shape), key=min)
    near = lambda got, want: all(any(abs(g[0] - w[0]) <= 4 and abs(g[1] - w[1]) <= 4 for g in got) for w in want)  # one cell
    assert near(outer, [(125, 125), (875, 125), (875, 875), (125, 875)]) and len(outer) == 4
    assert near(hole, [(375, 375), (625, 375), (625, 625), (375, 625)]) and len(hole) == 4
    assert mask.getpixel((at[0] * 320 // 1000, at[1] * 320 // 1000)) == 255, "the name sits on the ring, not in the hole"


def test_phones_get_the_clean_lit_photo_and_the_dark_one_only_without_it(tmp_path):
    show = write_fixture_show(tmp_path / "show")
    lit = build_kit(show, tmp_path / "out")
    assert Image.open(lit.wall_jpg).convert("RGB").getpixel((105, 150)) == pytest.approx((200, 190, 170), abs=4), "no outlines"
    (show / "packs/p/surface_lit.png").unlink()
    dark = build_kit(show, tmp_path / "out2")
    assert Image.open(dark.wall_jpg).convert("RGB").getpixel((105, 150)) == pytest.approx((40, 40, 50), abs=4)


async def test_the_conductor_sends_phones_the_clean_photo_with_the_shapes(rig):
    rig.c.store.set("surface_pushed", False)
    await rig.c.push_surface()
    assert rig.cloud.assets[-1] == "wall.jpg", "not the map with names burned in: that one is the Maker's"
    pushed = rig.cloud.gig_pushes[-1]
    assert pushed["map_url"].endswith("wall.jpg")
    assert all(r["shape"].startswith("M") for r in pushed["regions"]) and len(pushed["regions"]) == 4


def test_a_label_lands_on_its_region_even_when_the_centroid_is_elsewhere():
    """A U-shaped region (the real roof around a pavilion): its centroid is the pavilion."""
    solid = Image.new("L", (400, 200), 0)
    draw = ImageDraw.Draw(solid)
    draw.rectangle([0, 0, 79, 199], fill=255)
    draw.rectangle([320, 0, 399, 199], fill=255)
    draw.rectangle([0, 170, 399, 199], fill=255)
    x, y = _label_point(solid)
    assert solid.getpixel((int(x), int(y))) == 255


def test_no_pack_is_a_clear_failure(tmp_path):
    (tmp_path / "show").mkdir()
    with pytest.raises(NoPack):
        build_kit(tmp_path / "show", tmp_path / "out")


def test_the_scene_picks_the_pack_over_the_newest(tmp_path):
    show = write_fixture_show(tmp_path / "show")
    newer = show / "packs" / "z_newer"
    newer.mkdir()
    (newer / "pack.json").write_text("{}")
    assert build_kit(show, tmp_path / "out").regions, "scene.json points at packs/p"


def test_qr_has_white_quiet_zone(tmp_path):
    path = make_qr("https://crowd.example/g/chateau-2026-11", tmp_path / "qr.png")
    image = Image.open(path).convert("L")
    w, h = image.size
    assert w == h
    # The standard 4-module border: the outermost ring is white, and the code's dark squares start inside it.
    assert {image.getpixel((x, 0)) for x in range(0, w, 8)} == {255}
    assert 0 in {image.getpixel((x, y)) for x in range(0, w, 8) for y in range(0, h, 8)}


async def test_following_the_app_a_switched_show_reaches_the_phones(rig, tmp_path):
    rig.agent["show"] = "follow"
    await rig.c.check_hub()
    await rig.c.push_surface()
    other = write_fixture_show(tmp_path / "other", [{"id": "gate", "label": "Gate", "bbox": [0, 0, 320, 180]}])
    rig.hub.show, rig.hub.show_dir = "other", str(other)
    await rig.c.check_hub()
    assert rig.c.show_ok and rig.c.show_name == "other" and rig.c.kit.pack_dir.startswith(str(other))
    await rig.c.push_surface()
    assert [r["label"] for r in rig.cloud.gig_pushes[-1]["regions"]] == ["Gate"]


async def test_following_the_app_with_no_show_open_stops_the_makers(rig):
    rig.agent["show"] = "follow"
    rig.hub.show = None
    await rig.c.check_hub()
    assert rig.c.show_ok is False and rig.c.dispatcher.blocked_reason(rig.clock.now()) == "the app has no show open"


async def test_a_relabelled_pack_is_resent_and_an_unchanged_one_is_not(rig):
    await rig.c.check_hub()
    await rig.c.push_surface()
    pushes = len(rig.cloud.gig_pushes)
    await rig.c.check_hub()
    await rig.c.push_surface()
    assert len(rig.cloud.gig_pushes) == pushes, "an unchanged pack is not rebuilt or re-sent on every sync"
    (Path(rig.hub.show_dir) / "packs/p/identity.json").write_text(json.dumps({"labels": {"door": "Front door"}}))
    await rig.c.check_hub()
    await rig.c.push_surface()
    assert "Front door" in [r["label"] for r in rig.cloud.gig_pushes[-1]["regions"]]
