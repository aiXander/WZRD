"""`crowd gig push`, `surface` and `purge` as a person runs them."""

import asyncio
import subprocess
import sys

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
