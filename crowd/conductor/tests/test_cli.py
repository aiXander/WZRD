"""`crowd gig push`, `surface` and `purge` as a person runs them."""

import asyncio
import io
import json
import subprocess
import sys

from PIL import Image

from crowd_conductor.fakes import FakeCloud, write_fixture_show


def crowd(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "crowd_conductor.cli", *args], capture_output=True, text=True, check=False,
                          env=env, timeout=30)


async def test_gig_push_publishes_public_and_nothing_else(tmp_path, monkeypatch):
    (tmp_path / "gigs" / "night").mkdir(parents=True)
    (tmp_path / "gigs" / "night" / "gig.yaml").write_text(
        "public: { title: Night, cooldown_s: 30 }\n"
        "agent: { show: s, turn_s: 60, turn_range_s: [30, 120], fade_s: 3, qr: {}, makers: 2, horizon: 4,\n"
        "         max_maker_min: 15, cue_lead_s: 15, caps: {}, tools: [], budget: { gig_usd: 100, piece_usd: 5 },\n"
        "         model: secret-model }\n")
    cloud = FakeCloud()
    await cloud.start()
    env = {"PATH": "/usr/bin", "CROWD_GIGS_DIR": str(tmp_path / "gigs"), "CROWD_DATA_ROOT": str(tmp_path / "data"),
           "CROWD_WEB_URL": cloud.url, "CROWD_CONDUCTOR_TOKEN": cloud.token}
    try:
        pushed = await asyncio.to_thread(crowd, env, "gig", "push", "night")
        assert pushed.returncode == 0, pushed.stderr
        assert cloud.gig_pushes == [{"gig": "night", "public": {"title": "Night", "cooldown_s": 30}}]

        (tmp_path / "data" / "night").mkdir(parents=True)
        purged = await asyncio.to_thread(crowd, env, "gig", "purge", "night")
        assert purged.returncode == 0, purged.stderr
        assert cloud.purged == ["night"]
        assert (tmp_path / "data" / "night").is_dir(), "the local folder is the operator's to delete"
        assert str(tmp_path / "data" / "night") in purged.stdout

        wrong = await asyncio.to_thread(crowd, {**env, "CROWD_CONDUCTOR_TOKEN": "nope"}, "gig", "push", "night")
        assert wrong.returncode != 0
    finally:
        await cloud.stop()


async def test_gig_surface_publishes_a_shows_wall_without_a_gig_folder(tmp_path):
    show = write_fixture_show(tmp_path / "show")
    cloud = FakeCloud()
    await cloud.start()
    env = {"PATH": "/usr/bin", "CROWD_GIGS_DIR": str(tmp_path / "gigs"), "CROWD_DATA_ROOT": str(tmp_path / "data"),
           "CROWD_WEB_URL": cloud.url, "CROWD_CONDUCTOR_TOKEN": cloud.token}
    try:
        done = await asyncio.to_thread(crowd, env, "gig", "surface", "night", str(show))
        assert done.returncode == 0, done.stderr
        assert cloud.assets == ["wall.jpg"]
        assert {r["label"] for r in cloud.gig_pushes[0]["regions"]} == {"Left tower", "Clock", "Door", "Right tower"}
    finally:
        await cloud.stop()


async def test_gig_pull_brings_every_drawing_once_and_retries_what_failed(tmp_path):
    """The one failure a collect gig can't have is a child's drawing that silently never arrives."""
    folder = tmp_path / "gigs" / "kids"
    folder.mkdir(parents=True)
    (folder / "gig.yaml").write_text("public: { title: Kids, mode: collect }\n")
    cloud = FakeCloud()
    await cloud.start()
    env = {"PATH": "/usr/bin", "CROWD_GIGS_DIR": str(tmp_path / "gigs"), "CROWD_DATA_ROOT": str(tmp_path / "data"),
           "CROWD_WEB_URL": cloud.url, "CROWD_CONDUCTOR_TOKEN": cloud.token}
    jpeg = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(jpeg, "JPEG")
    try:
        cloud.add_idea("A1", "tablet", "een kat", 1.0, nickname="Emma", images=[cloud.image_url("a.jpg", jpeg.getvalue())])
        cloud.add_idea("B2", "tablet", "", 2.0, nickname="Emma", images=[cloud.image_url("b.jpg", b"cut off halfway")])
        first = await asyncio.to_thread(crowd, env, "gig", "pull", "kids")
        assert first.returncode == 1 and "2 drawings sent in, 1 new, 1 not downloaded" in first.stdout, first.stderr
        got = json.loads((folder / "drawings" / "A1" / "idea.json").read_text())
        assert (got["name"], got["words"]) == ("Emma", "een kat")
        assert not (folder / "drawings" / "B2").exists()

        cloud.images["b.jpg"] = jpeg.getvalue()
        second = await asyncio.to_thread(crowd, env, "gig", "pull", "kids")
        assert second.returncode == 0 and "2 drawings sent in, 1 new, 0 not downloaded" in second.stdout, second.stderr
        assert (folder / "drawings" / "B2" / "photo.jpg").is_file()

        live = await asyncio.to_thread(crowd, env, "conduct", "kids", "--fake-maker")
        assert live.returncode != 0 and "gig pull" in live.stderr
    finally:
        await cloud.stop()
