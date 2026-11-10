"""The Console's own contracts: what `/media` serves, what preflight says on each side of a check, and what `state()`
tells the page about a stopped Dispatcher. The page itself is driven in Chrome (`scripts/console_dev.py`)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import httpx
import pytest
from conftest import until
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from crowd_conductor import console, maker, preflight
from crowd_conductor.engine import EngineError
from crowd_conductor.fakes import HttpFake


def client(rig) -> httpx.AsyncClient:
    app = Starlette(routes=console.routes(rig.c))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://console")


async def checks_named(rig, *names: str) -> dict[str, dict]:
    rig.c.preflight_checks = []
    preflight.register(rig.c, real_claude=False)
    rig.c.preflight_checks = [c for c in rig.c.preflight_checks if c.__name__ in names]
    return {row["name"]: row for row in await rig.c.run_preflight()}


# -- what the page may fetch -------------------------------------------------------------------------------------------
async def test_media_serves_only_images_under_the_gig_folder(rig):
    root = rig.c.paths.root
    (root / "surface" / "qr.png").write_bytes(b"png")
    (root / "gig.txt").write_text("not an image")
    outside = root.parent / "secret.png"
    outside.write_bytes(b"outside")
    (root / "surface" / "link.png").symlink_to(outside)
    async with client(rig) as http:
        ok = await http.get("/media/surface/qr.png")
        assert ok.status_code == 200 and ok.headers["content-type"] == "image/png"
        for path in ("/media/gig.sqlite", "/media/gig.txt", "/media/surface/link.png", "/media/%2e%2e/secret.png",
                     "/media/surface/%2e%2e/%2e%2e/secret.png", "/media/surface/nope.png"):
            assert (await http.get(path)).status_code == 404, path


async def test_page_loads_nothing_from_elsewhere(rig):
    async with client(rig) as http:
        page = await http.get("/")
    assert page.status_code == 200
    assert "default-src 'none'" in page.headers["content-security-policy"]


async def test_log_only_for_a_known_idea(rig):
    rig.add_idea("a")
    rig.c.paths.run_log("a").write_text('{"type": "crowd_run"}\n')
    async with client(rig) as http:
        assert (await http.get("/api/log/a")).text.startswith('{"type"')
        assert (await http.get("/api/log/..%2Fgig")).status_code == 404
        assert (await http.get("/api/log/nobody")).status_code == 404


async def test_log_body_shows_calls_and_images_and_escapes_the_stream(rig):
    rig.add_idea("a")
    events = [
        {"type": "crowd_run", "run": 1, "attempt": 1},
        {"type": "assistant", "timestamp": "2026-11-04T21:49:08Z", "message": {"content": [
            {"type": "text", "text": "Making <script>alert(1)</script>"},
            {"type": "tool_use", "id": "t1", "name": "mcp__wzrd__view_media", "input": {"paths": ["x.png"]}}]}},
        {"type": "user", "timestamp": "2026-11-04T21:49:20Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "x.png"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
                {"type": "image", "source": {"type": "base64", "media_type": "text/html", "data": "QUJD"}}]}]}},
        {"type": "tool_progress", "tool_use_id": "t1"},
    ]
    rig.c.paths.run_log("a").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    async with client(rig) as http:
        body = await http.get("/log/a")
        assert (await http.get("/log/nobody")).status_code == 404
    assert body.status_code == 200 and "default-src 'none'" in body.headers["content-security-policy"]
    html = body.text
    assert "<b>view_media</b>" in html and "12s" in html
    assert html.count('src="data:image/jpeg;base64,QUJD"') == 1  # the non-image media type is not inlined
    assert "&lt;script&gt;alert(1)" in html and "<script>alert" not in html
    assert "tool_progress" not in html


async def test_log_page_lists_jobs_newest_start_first_folded(rig):
    store = rig.c.store
    for id, started in (("old", 100.0), ("new", 200.0)):
        rig.add_idea(id, device=f"dev-{id}")
        store.start_run(id, 1, f"tok-{id}", started)
    rig.add_idea("never")  # no Maker yet: not a job
    async with client(rig) as http:
        page = await http.get("/log")
        listed = await http.get("/log?part=list")
    assert page.status_code == 200 and "default-src 'none'" in page.headers["content-security-policy"]
    assert page.text.index('id="job-new"') < page.text.index('id="job-old"')
    assert 'id="job-never"' not in page.text
    assert "<details" in page.text and "<details open" not in page.text  # folded until clicked
    assert "prompt new" in page.text and "Nick dev-new" in page.text
    assert listed.text.startswith("<details") and float(listed.headers["X-Now"]) == rig.clock.now()


async def test_state_lists_a_pieces_files_as_media_urls(rig):
    rig.add_idea("a")
    inbox = rig.c.paths.inbox("a")
    inbox.mkdir(parents=True)
    (inbox / "00.png").write_bytes(b"png")
    rig.c.store.set_inbox("a", [str(inbox / "00.png"), "/etc/passwd.png"])
    stills = rig.c.paths.piece("a") / "stills"
    stills.mkdir(parents=True)
    (stills / "at_1.jpg").write_bytes(b"jpg")
    (rig.c.paths.piece("a") / "keyframe.png").write_bytes(b"not a still")
    card = rig.c.state()["waiting"][0]
    assert card["inputs"] == ["/media/inbox/a/00.png"]
    assert card["still_urls"] == ["/media/pieces/a/stills/at_1.jpg"]


# -- a stopped Dispatcher ----------------------------------------------------------------------------------------------
async def test_every_way_the_dispatcher_stops_reads_red_with_a_reason(rig):
    c = rig.c

    async def problems() -> dict:
        await c.check_hub()
        await c.dispatcher.tick()
        return c.state()["problems"]

    assert await problems() == {"red": [], "notices": []}
    c.dispatcher.pause("not logged in")
    red = (await problems())["red"]
    assert red[0]["resume"] and "not logged in" in red[0]["why"]
    await c.actions.dispatch("resume")

    c.store.set("infra_until", c.clock.now() + 60)
    red = (await problems())["red"]
    # A usage-limit wait offers Resume: the limit signal has never been seen for real, so the operator can overrule it.
    assert red[0]["until"] == c.clock.now() + 60 and red[0]["resume"]
    assert (await c.actions.dispatch("resume"))["ok"]
    assert c.store.get("infra_until") is None
    assert (await problems())["red"] == []

    rig.hub.show = "other"
    red = (await problems())["red"]
    assert len(red) == 1 and "other" in red[0]["why"]  # one problem, not the block and its alert both
    rig.hub.show = "show"

    rig.hub.down = True
    assert "hub" in (await problems())["red"][0]["why"]
    rig.hub.down = False

    c.alert("maker", "a tool it should not have: Gmail")
    alert = (await problems())["red"][0]
    assert "Gmail" in alert["why"] and alert["resume"]
    await c.actions.dispatch("resume")
    assert await problems() == {"red": [], "notices": []}


async def test_stopping_on_purpose_is_a_notice_not_red(rig):
    await rig.c.actions.dispatch("gig_state", {"state": "closed"})
    await rig.c.dispatcher.tick()
    problems = rig.c.state()["problems"]
    assert problems["red"] == [] and problems["notices"] == ["the gig is closed"]


@pytest.mark.parametrize(("armed", "hold", "reading", "clock"), [
    (True, False, True, "running"), (True, True, True, "held"), (True, False, False, "no_reader"),
    (False, False, True, "disarmed")])
async def test_state_says_why_the_turn_clock_stands(rig, armed, hold, reading, clock):
    await rig.started_with("a")
    await rig.c.actions.dispatch("arm" if armed else "disarm", {"override": True} if armed else {})
    await rig.c.actions.dispatch("hold", {"on": hold})
    if not reading:
        await rig.engine.take_look_without_reader()
        await until(lambda: not rig.c.scheduler.reading)
    assert rig.c.state()["wall"]["clock"] == clock


async def test_kill_is_remembered_until_the_next_start(rig):
    await rig.started_with("a", "b")
    await rig.c.actions.dispatch("kill")
    assert rig.c.state()["wall"]["killed_at"] == rig.clock.now()
    await rig.c.actions.dispatch("arm", {"override": True})
    assert (await rig.c.actions.dispatch("start"))["ok"]
    assert rig.c.state()["wall"]["killed_at"] is None


# -- the QR code -------------------------------------------------------------------------------------------------------
async def test_overlay_verb_sends_the_generated_image(rig):
    result = await rig.c.actions.dispatch("overlay", {"on": True, "x": 0.1})
    assert result["ok"]
    sent = rig.engine.calls("overlay.set")[-1]["params"]
    assert sent["on"] is True and sent["x"] == 0.1
    assert Path(sent["image"]).name == "qr.png" and Path(sent["image"]).read_bytes()[:4] == b"\x89PNG"


async def test_a_slider_never_rewrites_the_image_the_engine_is_reading(rig):
    await rig.c.actions.dispatch("overlay", {"on": True})
    path = rig.c.paths.surface / "qr.png"
    path.write_bytes(b"sentinel")
    await rig.c.actions.dispatch("overlay", {"x": 0.2})
    assert path.read_bytes() == b"sentinel"


async def test_a_refused_overlay_shows_on_the_page(rig):
    async def refuse(**_):
        raise EngineError("unreadable file")

    rig.c.engine.overlay_set = refuse
    assert (await rig.c.actions.dispatch("overlay", {"on": True}))["ok"]
    assert rig.c.state()["overlay"]["error"] == "unreadable file"


# -- preflight ---------------------------------------------------------------------------------------------------------
class KeyService(HttpFake):
    """Answers like a provider's free probe: a key it knows gets 200, anything else this status."""

    def __init__(self, bad_status: int = 401) -> None:
        super().__init__()
        self.bad_status = bad_status

    def routes(self) -> list[Route]:
        async def probe(request) -> Response:
            good = "good" in (request.headers.get("authorization"), request.headers.get("x-api-key"),
                              request.headers.get("x-goog-api-key")) or request.headers.get("authorization") == "Key good"
            return JSONResponse({}) if good else Response(status_code=self.bad_status)
        return [Route("/probe", probe)]


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(preflight, "ENV_FILE", path)
    return path


# The key each video tool's renders are made with, by the check that guards it.
VENDORS = [("kling_v25_image_to_video", "FAL_KEY", "fal_key"),
           ("pika_h3_image_to_video", "PIKA_API_KEY", "pika_key")]


@pytest.mark.parametrize(("tool", "key", "check"), VENDORS)
@pytest.mark.parametrize(("env", "status", "ok", "fixes"), [
    ("OTHER=1\n", 401, False, "Add {key}"),
    ("{key}=\n", 401, False, "Add {key}"),
    ("# {key}=good\n", 401, False, "Add {key}"),
    ("{key}=wrong\n", 401, False, "Replace {key}"),
    ("{key}=wrong\n", 503, False, "venue internet"),
    ("{key}=good\n", 401, True, ""),
    ("export {key}='good'\n", 401, True, ""),
])
async def test_video_key(rig, env_file, monkeypatch, tool, key, check, env, status, ok, fixes):
    rig.agent["tools"] = [tool]
    env_file.write_text(env.format(key=key))
    service = KeyService(status)
    await service.start()
    _, header, form = preflight.KEY_PROBES[key]
    monkeypatch.setitem(preflight.KEY_PROBES, key, (f"{service.url}/probe", header, form))
    try:
        row = (await checks_named(rig, check))[check]
    finally:
        await service.stop()
    assert row["ok"] is ok and fixes.format(key=key) in row["fix"]
    assert "good" not in row["detail"] and "wrong" not in row["detail"]


# The hub's Google client (wzrd_mcp/google_tools.py::_client) takes GEMINI_API_KEY, else VERTEX_API_KEY.
@pytest.mark.parametrize(("env", "ok", "says", "fixes"), [
    ("OTHER=1\n", False, "", "Add GEMINI_API_KEY or VERTEX_API_KEY"),
    ("GEMINI_API_KEY=good\n", True, "GEMINI_API_KEY", ""),
    ("GEMINI_API_KEY=wrong\n", False, "", "Replace GEMINI_API_KEY"),
    ("VERTEX_API_KEY=vtx-secret\n", True, "VERTEX_API_KEY is set", ""),  # no free probe takes it: not tried
    ("GEMINI_API_KEY=wrong\nVERTEX_API_KEY=vtx-secret\n", False, "", "Replace GEMINI_API_KEY"),  # the hub sends Gemini's
])
async def test_google_key_is_the_one_the_hub_sends(rig, env_file, monkeypatch, env, ok, says, fixes):
    rig.agent["tools"] = ["nano_banana"]
    env_file.write_text(env)
    service = KeyService()
    await service.start()
    _, header, form = preflight.KEY_PROBES["GEMINI_API_KEY"]
    monkeypatch.setitem(preflight.KEY_PROBES, "GEMINI_API_KEY", (f"{service.url}/probe", header, form))
    try:
        row = (await checks_named(rig, "gemini_key"))["gemini_key"]
    finally:
        await service.stop()
    assert row["ok"] is ok and fixes in row["fix"] and says in row["detail"], row
    assert not any(v in row["detail"] for v in ("good", "wrong", "vtx-secret"))


async def test_a_key_no_tool_needs_passes(rig, env_file):
    rig.agent["tools"] = ["show_info"]
    env_file.write_text("")
    assert (await checks_named(rig, "fal_key"))["fal_key"]["ok"]


async def test_audio_down_silent_and_live(rig):
    # Down: the Maker's first prompt says so too.
    row = (await checks_named(rig, "check_audio", "audio"))["audio"]
    assert not row["ok"] and "AUDIO: none" in row["detail"] and "Audio lamp" in row["fix"]
    assert rig.c.audio_field() == "none"

    # Up but silent: the server is sending, so it isn't `none`, and preflight still won't pass it.
    rig.engine.audio_state = "fresh"
    for ws in list(rig.engine._subscribed):
        await rig.engine._emit_audio(ws, ["audio_freshness"])
    await until(lambda: rig.c.engine.audio_state == "fresh")
    assert rig.c.audio_field() == "live"
    row = (await rig.c.run_preflight())[0]
    assert not row["ok"] and "silent" in row["fix"]

    rig.engine.audio_level = 0.4
    row = (await rig.c.run_preflight())[0]
    assert row["ok"], row


async def test_a_maker_job_carries_the_audio_field(rig):
    rig.add_idea("a")
    await rig.c.dispatcher.tick()
    await until(lambda: rig.maker.jobs)
    assert rig.maker.jobs[0].audio == "none"


async def test_claude_check_uses_the_makers_signature_and_keeps_only_a_pass(rig, monkeypatch):
    inspect.signature(maker.check_claude).bind(model="m", hub_url="u", effort="medium")
    calls: list[tuple[str, str]] = []
    answers = [{"ok": False, "detail": "no login", "fix": "log in"}, {"ok": True, "detail": "ready"}]

    async def fake(model: str, hub_url: str, effort: str | None = None) -> dict:
        calls.append((model, hub_url))
        return answers[len(calls) - 1]

    monkeypatch.setattr(maker, "check_claude", fake)
    rig.c.preflight_checks = []
    preflight.register(rig.c)
    rig.c.preflight_checks = [c for c in rig.c.preflight_checks if c.__name__ == "check_claude"]
    assert (await rig.c.run_preflight())[0]["fix"] == "log in"
    assert (await rig.c.run_preflight())[0]["ok"]
    assert (await rig.c.run_preflight())[0]["ok"]  # re-arming in the dark doesn't wait for a run
    assert calls == [("fake", f"{rig.hub.url}/mcp")] * 2


async def test_home_gpu(rig):
    rig.hub.tf_local_state = "service_down"
    assert not (await checks_named(rig, "check_home_gpu"))["home_gpu"]["ok"]
    rig.hub.tf_local_state = "ready"
    assert (await checks_named(rig, "check_home_gpu"))["home_gpu"]["ok"]
    rig.agent["tools"] = ["show_info"]
    rig.hub.tf_local_state = "service_down"
    assert (await checks_named(rig, "check_home_gpu"))["home_gpu"]["ok"]


async def test_benches_read_the_gates_record_and_run_nothing(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "GREEN_DIR", tmp_path)
    (tmp_path / "feed-cue.json").write_text(json.dumps({"binary": "abc"}))
    row = (await checks_named(rig, "check_benches"))["benches"]
    assert not row["ok"] and "feed-go" in row["detail"] and "perf_gate.py" in row["fix"]
    (tmp_path / "feed-go.json").write_text(json.dumps({"binary": "abc"}))
    assert (await checks_named(rig, "check_benches"))["benches"]["ok"]
