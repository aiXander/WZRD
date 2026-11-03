"""The `crowd_*` tools through a real MCP client over HTTP at `/mcp/<token>`, as a Maker reaches them."""

import asyncio
import json
import shutil
import socket
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import uvicorn
from fakebin import FakeEngineBinary
from fastmcp import Client
from starlette.applications import Starlette

from crowd_conductor import maker_tools

FIXTURES = Path(__file__).resolve().parents[3] / "render-core" / "tests" / "fixtures"
CLOCK = {"select": {"region": "clock"}, "effect": "tint"}


class Server:
    def __init__(self, rig):
        self.rig = rig
        self.port = 0
        self.server = None
        self.task = None

    async def start(self):
        route, life = maker_tools.mount(self.rig.c)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        ready, self.done = asyncio.Event(), asyncio.Event()

        async def hold():  # FastMCP's session manager must close in the task that opened it, as in the app's lifespan
            async with life:
                ready.set()
                await self.done.wait()

        self.holder = asyncio.create_task(hold())
        await ready.wait()
        self.server = uvicorn.Server(uvicorn.Config(Starlette(routes=[route]), log_level="critical", lifespan="off"))
        self.server.install_signal_handlers = lambda: None
        self.task = asyncio.create_task(self.server.serve(sockets=[sock]))
        while not self.server.started:
            await asyncio.sleep(0.005)

    async def stop(self):
        self.server.should_exit = self.server.force_exit = True
        await asyncio.gather(self.task, return_exceptions=True)
        self.done.set()
        await self.holder

    def making(self, id):
        """An idea being made, with its open run. Returns its token."""
        rig = self.rig
        rig.add_idea(id, f"d-{id}")
        rig.c.store.lock_place(id)
        rig.c.store.transition(id, "making")
        rig.paths.piece(id).mkdir(parents=True, exist_ok=True)
        rig.c.store.ensure_piece(id, str(rig.paths.piece(id)))
        rig.c.store.start_run(id, 1, f"tok-{id}", rig.clock.now())
        return f"tok-{id}"

    def url(self, token):
        return f"http://127.0.0.1:{self.port}/mcp/{token}"

    def client(self, token):
        return Client(self.url(token))


@pytest.fixture
def engine(tmp_path, monkeypatch):
    return FakeEngineBinary(tmp_path / "enginebin", monkeypatch)


@pytest_asyncio.fixture
async def srv(rig, engine):
    s = Server(rig)
    await s.start()
    yield s
    await s.stop()


async def call(client, tool, **args):
    return json.loads((await client.call_tool(tool, args)).content[0].text)


def layers_of(rig, idea):
    return rig.c.store.piece(idea)["draft"]["layers"]


async def test_a_maker_sees_exactly_the_five_tools(srv):
    async with srv.client(srv.making("a")) as c:
        assert sorted(t.name for t in await c.list_tools()) == [
            "crowd_layer", "crowd_preview", "crowd_status", "crowd_submit", "crowd_wait"]


async def test_a_token_binds_to_its_one_idea(srv, rig):
    a, b = srv.making("a"), srv.making("b")
    async with srv.client(a) as ca, srv.client(b) as cb:
        await call(ca, "crowd_layer", id="hero", layer=CLOCK)
        await call(cb, "crowd_status", phase="painting")
    assert [x["id"] for x in layers_of(rig, "a")] == ["hero"] and layers_of(rig, "b") == []
    assert rig.c.store.idea("b")["note"] == "painting" and rig.c.store.idea("a")["note"] != "painting"


async def test_a_stale_or_unknown_token_is_refused(srv, rig):
    token = srv.making("a")
    async with httpx.AsyncClient() as http:
        assert (await http.post(srv.url("nope"), json={})).status_code == 404
        run = rig.c.store.open_run_by_token(token)
        rig.c.store.end_run(run["id"], "submitted", rig.clock.now())
        assert (await http.post(srv.url(token), json={})).status_code == 404
    with pytest.raises(Exception):  # noqa: B017  the client's own connect error
        async with srv.client(token) as c:
            await call(c, "crowd_status", phase="x")


async def test_crowd_status_reaches_the_phone(srv, rig):
    async with srv.client(srv.making("a")) as c:
        assert (await call(c, "crowd_status", phase="keyframes", note="painting the tiger"))["ok"]
    assert rig.c.store.idea("a")["note"] == "painting the tiger"
    assert rig.c.store.idea("a")["rev"] != rig.c.store.idea("a")["synced_rev"], "so the next sync sends it"


async def test_crowd_layer_sets_replaces_and_removes(srv, rig):
    async with srv.client(srv.making("a")) as c:
        assert (await call(c, "crowd_layer", id="one", layer=CLOCK))["layers"] == ["one"]
        assert (await call(c, "crowd_layer", id="two", layer=CLOCK))["layers"] == ["one", "two"]
        other = {"select": {"region": "door"}, "effect": "tint"}
        assert (await call(c, "crowd_layer", id="one", layer=other))["layers"] == ["one", "two"]
        assert layers_of(rig, "a")[0]["select"] == {"region": "door"}
        assert (await call(c, "crowd_layer", id="one", layer=None))["layers"] == ["two"]


async def test_an_unknown_region_lists_the_valid_ones_and_changes_nothing(srv, rig):
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_layer", id="x", layer={"select": {"region": "the_moon"}, "effect": "tint"})
    assert not reply["ok"] and 'clock ("Clock")' in reply["errors"][0]
    assert layers_of(rig, "a") == []


async def test_a_wgsl_error_comes_back_line_mapped_and_changes_nothing(srv, rig):
    wgsl = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n  let c = BROKEN;\n  return vec4<f32>(0.0);\n}"
    stage = {"id": "src", "effect": {"inline": True, "wgsl": "BROKEN\n", "inputs": []}}
    layer = {"select": {"region": "clock"}, "effect": {"inline": True, "wgsl": wgsl, "inputs": []}, "stages": [stage]}
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_layer", id="eyes", layer=layer)
    assert not reply["ok"] and not reply["changed"]
    assert reply["wgsl_errors"] == [{"line": 2, "col": 3, "message": "expected expression"},
                                    {"stage": "src", "line": 1, "col": 3, "message": "expected expression"}]
    assert layers_of(rig, "a") == []


async def test_a_shader_passes_with_no_engine_to_check_it_and_says_so(srv, rig):
    await rig.engine.stop()
    await asyncio.sleep(0.05)
    layer = {"select": {"region": "clock"}, "effect": {"inline": True, "wgsl": "fn effect() {}", "inputs": []}}
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_layer", id="eyes", layer=layer)
    assert reply["ok"] and "crowd_preview" in reply["note"]


async def test_an_undeclared_dial_is_refused_at_once(srv):
    layer = {"select": {"region": "clock"}, "params": {"gain": 1, "pulse": 2},
             "effect": {"inline": True, "wgsl": "fn effect() {}", "inputs": [{"name": "gain", "type": "float"}]}}
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_layer", id="eyes", layer=layer)
    assert not reply["ok"] and "['pulse']" in reply["errors"][0]


def clip_layer(clip):
    return {"select": {"all": True, "merge": True}, "effect": "videoClip",
            "params": {"image": {"clip": clip, "placement": "canvas"}}}


async def test_clip_paths_land_relative_to_the_piece(srv, rig):
    token = srv.making("a")
    folder = rig.paths.piece("a")
    (folder / "sub").mkdir()
    shutil.copy(FIXTURES / "hap.mov", folder / "sub" / "tiger.mov")
    async with srv.client(token) as c:
        assert (await call(c, "crowd_layer", id="hero", layer=clip_layer(str(folder / "sub" / "tiger.mov"))))["ok"]
    assert layers_of(rig, "a")[0]["params"]["image"]["clip"] == "sub/tiger.mov"


async def test_a_persons_own_image_is_copied_in(srv, rig):
    token = srv.making("a")
    inbox = rig.paths.inbox("a")
    inbox.mkdir(parents=True)
    from PIL import Image
    Image.new("RGB", (8, 8)).save(inbox / "photo.png")
    async with srv.client(token) as c:
        assert (await call(c, "crowd_layer", id="hero", layer=clip_layer(str(inbox / "photo.png"))))["ok"]
    assert layers_of(rig, "a")[0]["params"]["image"]["clip"] == "photo.png"
    assert (rig.paths.piece("a") / "photo.png").is_file()


async def test_another_ideas_inbox_or_any_other_path_is_refused(srv, rig):
    other = rig.paths.inbox("b")
    other.mkdir(parents=True)
    (other / "theirs.png").write_bytes(b"x")
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_layer", id="x", layer=clip_layer(str(other / "theirs.png")))
        missing = await call(c, "crowd_layer", id="x", layer=clip_layer("gone.mov"))
    assert "outside" in reply["errors"][0] and "no such file" in missing["errors"][0]
    assert layers_of(rig, "a") == []


async def test_crowd_preview_returns_the_stills_and_the_verdict(srv, engine, rig):
    token = srv.making("a")
    async with srv.client(token) as c:
        await call(c, "crowd_layer", id="hero", layer=CLOCK)
        result = await c.call_tool("crowd_preview", {"at": [0, 2.5]})
    report = json.loads(result.content[0].text)
    assert report["ok"] and report["gpu_ms"] == 2.0 and report["gpu_cap_ms"] == 8 and report["at"] == [0, 2.5]
    assert [b.type for b in result.content[1:]] == ["image", "image"]
    assert json.loads((rig.paths.piece("a") / "piece.json").read_text())["layers"][0]["id"] == "hero"
    assert engine.argv[engine.argv.index("--at") + 1] == "0,2.5"


async def test_crowd_preview_reports_shader_errors_with_no_stills(srv, engine):
    engine.script(ok=False, stills=[], errors=[{"layer": "hero", "line": 3, "col": 1, "message": "bad"}], gpu_ms=None)
    async with srv.client(srv.making("a")) as c:
        await call(c, "crowd_layer", id="hero", layer=CLOCK)
        result = await c.call_tool("crowd_preview", {})
    report = json.loads(result.content[0].text)
    assert not report["ok"] and report["errors"][0]["line"] == 3 and len(result.content) == 1


async def test_crowd_preview_of_an_empty_draft_says_so(srv):
    async with srv.client(srv.making("a")) as c:
        report = json.loads((await c.call_tool("crowd_preview", {})).content[0].text)
    assert not report["ok"] and "no layers" in report["error"]


async def test_crowd_submit_passes_into_the_wall_queue_and_the_run_can_no_longer_edit(srv, rig):
    async with srv.client(srv.making("a")) as c:
        await call(c, "crowd_layer", id="hero", layer=CLOCK)
        reply = await call(c, "crowd_submit", title="Moon clock", note="A moon, because you asked.", turn_s=40)
        assert reply["ok"] and "stop" in reply["message"]
        idea = rig.c.store.idea("a")
        assert (idea["state"], idea["title"], idea["note"]) == ("ready", "Moon clock", "A moon, because you asked.")
        assert rig.c.store.piece("a")["turn_s"] == 40
        assert rig.c.scheduler.next_id() == "a"
        assert json.loads((rig.paths.piece("a") / "piece.json").read_text())["pack"].endswith("packs/p")
        late = await call(c, "crowd_layer", id="hero", layer=None)
    assert not late["ok"] and layers_of(rig, "a")


async def test_crowd_submit_refusal_says_what_to_fix_and_stays_making(srv, engine, rig):
    engine.script(gpu_ms={"total": 40.0, "passes": {}})
    async with srv.client(srv.making("a")) as c:
        await call(c, "crowd_layer", id="hero", layer=CLOCK)
        reply = await call(c, "crowd_submit", title="t", note="n")
        assert not reply["ok"] and "GPU cost 40.0" in reply["refused"][0]
        assert rig.c.store.idea("a")["state"] == "making"
        engine.script()
        assert (await call(c, "crowd_submit", title="t", note="n"))["ok"], "fixed: resubmitting works"


async def test_crowd_wait_returns_when_the_jobs_settle(srv, rig):
    rig.hub.add_job("j1", "nano_banana", str(rig.paths.piece("a")), 0.05, rig.clock.now())
    rig.hub.add_job("j2", "nano_banana", str(rig.paths.piece("a")), 0.05, rig.clock.now())
    async with srv.client(srv.making("a")) as c:
        waiting = asyncio.create_task(call(c, "crowd_wait", jobs=["j1", "j2"]))
        await asyncio.sleep(0.1)
        rig.hub.finish_job("j1")
        await asyncio.sleep(0.1)
        assert not waiting.done(), "one is still running"
        rig.hub.finish_job("j2", "failed")
        reply = await asyncio.wait_for(waiting, 5)
    assert reply["settled"] and [j["status"] for j in reply["jobs"]] == ["done", "failed"]


async def test_crowd_wait_gives_up_at_the_timeout_and_says_so(srv, rig):
    rig.hub.add_job("j1", "kling_v25_image_to_video", str(rig.paths.piece("a")), 0.7, rig.clock.now())
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_wait", jobs=["j1"], timeout_s=0.2)
    assert not reply["settled"] and reply["jobs"][0]["status"] == "running"


async def test_crowd_wait_doesnt_hang_on_a_job_nobody_knows(srv):
    async with srv.client(srv.making("a")) as c:
        reply = await asyncio.wait_for(call(c, "crowd_wait", jobs=["typo"]), 5)
    assert reply["settled"] and reply["jobs"] == [{"job": "typo", "status": "unknown"}]


async def test_crowd_wait_reports_a_hub_that_went_away(srv, rig):
    rig.hub.down = True
    async with srv.client(srv.making("a")) as c:
        reply = await call(c, "crowd_wait", jobs=["j1"])
    assert not reply["ok"] and "hub" in reply["error"]
