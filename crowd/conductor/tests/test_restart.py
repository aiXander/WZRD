"""The real process, killed with SIGKILL: `crowd conduct` resumes from gig.sqlite, and a restarted engine gets the piece
and the overlay back. Runs on a real clock with short turns."""

import asyncio
import os
import signal
import socket
import subprocess
import sys

import httpx
import yaml
from conftest import until

from crowd_conductor.fakes import FakeCloud, FakeEngine, FakeHub, write_fixture_show
from crowd_conductor.simulate import SIM_AGENT
from crowd_conductor.store import Store


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_hard(process: subprocess.Popen) -> None:
    process.send_signal(signal.SIGKILL)
    process.wait()


def conduct(env: dict, port: int, make_s: float) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "crowd_conductor.cli", "conduct", "night", "--fake-maker", "--fake-make-s", str(make_s),
         "--port", str(port)],
        env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def wait_up(port: int) -> None:
    async with httpx.AsyncClient() as http:
        for _ in range(400):
            try:
                if (await http.get(f"http://127.0.0.1:{port}/api/state")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
    raise AssertionError("the Conductor didn't come up")


async def post(port: int, verb: str, **params) -> dict:
    async with httpx.AsyncClient() as http:
        return (await http.post(f"http://127.0.0.1:{port}/api/action/{verb}", json=params, timeout=10)).json()


async def test_a_killed_conductor_resumes_and_a_restarted_engine_gets_it_all_back(tmp_path):
    gigs = tmp_path / "gigs"
    (gigs / "night").mkdir(parents=True)
    agent = {**SIM_AGENT, "turn_s": 4, "turn_range_s": [1, 10], "cue_lead_s": 2, "fade_s": 0, "makers": 2, "horizon": 3}
    (gigs / "night" / "gig.yaml").write_text(yaml.safe_dump({"public": {"title": "T"}, "agent": agent}))
    engine, cloud = FakeEngine(), FakeCloud()
    hub = FakeHub(show="show", show_dir=str(write_fixture_show(tmp_path / "show")))
    await engine.start()
    await cloud.start()
    await hub.start()
    data = tmp_path / "media-crowd"
    env = {"CROWD_GIGS_DIR": str(gigs), "CROWD_DATA_ROOT": str(data), "CROWD_ENGINE_URL": engine.url,
           "CROWD_HUB_URL": hub.url, "CROWD_WEB_URL": cloud.url, "CROWD_CONDUCTOR_TOKEN": cloud.token}
    port = free_port()
    process = conduct(env, port, make_s=1.0)
    procs = [process]
    db = data / "night" / "gig.sqlite"
    try:
        await wait_up(port)
        await asyncio.sleep(0.5)  # the first sync and engine handshake
        assert (await post(port, "overlay", on=True, x=0.2, y=0.3, size=0.2, opacity=1.0))["ok"]
        assert (await post(port, "add_reader"))["ok"]
        await engine.take()
        for i in range(8):
            cloud.add_idea(f"i{i}", f"d{i}", "a tiger", float(i + 1))
        assert (await post(port, "arm", override=True))["ok"]

        peek = Store(db)
        await until(lambda: peek.wall_pieces(), 10)
        assert (await post(port, "start"))["ok"]
        await until(lambda: engine.feed.playing is not None, 5)
        await until(lambda: peek.ideas(("making",)), 10)

        # SIGKILL mid-night, with Makers running.
        making_before = {i["id"]: i for i in peek.ideas(("making",))}
        playing = engine.feed.playing
        overlay_calls = len(engine.calls("overlay.set"))
        kill_hard(process)
        assert peek.open_runs(), "the dead process left its runs open"
        assert engine.feed.playing == playing, "holding is the failure mode: the engine keeps the last piece"

        # While it's down the engine restarts too: feeds and overlay are runtime-only.
        await engine.stop()
        assert engine.overlay is None
        await engine.start()
        await engine.take()

        process = conduct(env, port, make_s=1.0)
        procs.append(process)
        await wait_up(port)

        await until(lambda: engine.overlay and engine.overlay["on"] and engine.overlay["x"] == 0.2, 5)
        assert len(engine.calls("overlay.set")) > overlay_calls
        await until(lambda: engine.feed.playing is not None, 5)
        stopped_at = next(n for n, e in enumerate(engine.log) if e["method"] == "<stopped>")
        resent = next(e["params"] for e in engine.log[stopped_at:] if e["method"] == "feed.go")
        assert resent["id"] == playing and resent["quantize"] == "now", "the piece that was on the wall comes back first"
        for id, before in making_before.items():
            await until(lambda i=id: [r for r in peek.runs(i) if r["outcome"] == "restart"], 5)
            now = peek.idea(id)
            assert now["started_seq"] == before["started_seq"]
            assert now["attempts"] == 0, "a restart charges nothing"

        # And the night carries on: new pieces reach the wall after the restart.
        turns_before = len(peek.turns())
        await until(lambda: len(peek.turns()) > turns_before, 15)
        assert not engine.calls("feed.go")[-1]["params"]["id"] is None
        state = (await httpx.AsyncClient().get(f"http://127.0.0.1:{port}/api/state")).json()
        assert state["armed"] and state["started"], "armed + started came back from the file"
        peek.close()
    finally:
        for p in procs:
            if p.poll() is None:
                kill_hard(p)
        await engine.stop()
        await cloud.stop()
        await hub.stop()


async def test_sigterm_exits_promptly_and_leaves_the_store_as_a_crash_would(tmp_path):
    """No second shutdown path: an open long poll or a running Maker mustn't hang the quit, and the idea stays `making`
    so the next start resumes it like any other restart."""
    gigs = tmp_path / "gigs"
    (gigs / "night").mkdir(parents=True)
    (gigs / "night" / "gig.yaml").write_text(yaml.safe_dump({"public": {}, "agent": SIM_AGENT}))
    engine, cloud = FakeEngine(), FakeCloud()
    hub = FakeHub(show="show", show_dir=str(write_fixture_show(tmp_path / "show")))
    await engine.start()
    await cloud.start()
    await hub.start()
    env = {"CROWD_GIGS_DIR": str(gigs), "CROWD_DATA_ROOT": str(tmp_path / "d"), "CROWD_ENGINE_URL": engine.url,
           "CROWD_HUB_URL": hub.url, "CROWD_WEB_URL": cloud.url, "CROWD_CONDUCTOR_TOKEN": cloud.token}
    port = free_port()
    process = conduct(env, port, make_s=60.0)
    try:
        await wait_up(port)
        cloud.add_idea("i", "d", "p", 1.0)
        peek = Store(tmp_path / "d" / "night" / "gig.sqlite")
        await until(lambda: peek.ideas(("making",)), 10)
        process.send_signal(signal.SIGTERM)
        assert await asyncio.to_thread(process.wait, 10) in (0, -signal.SIGTERM)
        assert peek.idea("i")["state"] == "making"
        peek.close()
    finally:
        if process.poll() is None:
            process.kill()
        await engine.stop()
        await cloud.stop()
        await hub.stop()
