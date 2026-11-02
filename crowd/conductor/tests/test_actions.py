"""D9's verbs, through the same `dispatch` the Console's POST calls."""

import asyncio
import json

import httpx
from conftest import until

from crowd_conductor.app import build_app


async def act(rig, verb, **params):
    return await rig.c.actions.dispatch(verb, params)


async def test_add_reader_appends_last_and_doesnt_stack(rig):
    rig.engine.design["layers"] = [{"id": "mine", "effect": "tint"}]
    assert (await act(rig, "add_reader"))["ok"]
    layers = rig.engine.design["layers"]
    assert [ly["id"] for ly in layers] == ["mine", "feed_crowd"]
    assert layers[-1]["params"]["image"] == {"feed": "crowd"}
    assert layers[-1]["select"] == {"all": True, "merge": True}
    assert (await act(rig, "add_reader"))["already"]
    assert len(rig.engine.design["layers"]) == 2


async def test_add_reader_retries_once_on_a_stale_rev_and_keeps_the_other_edit(rig):
    real = rig.c.engine.call
    seen = []

    async def racing(method, params=None, timeout=10.0):
        if method == "scene.load" and not seen:
            seen.append(1)
            rig.engine.design["layers"] = [{"id": "someone-elses"}]
            await rig.engine.bump_design()
        return await real(method, params, timeout)

    rig.c.engine.call = racing
    assert (await act(rig, "add_reader"))["ok"]
    assert [ly["id"] for ly in rig.engine.design["layers"]] == ["someone-elses", "feed_crowd"]


async def test_add_reader_gives_up_after_the_second_stale_rev(rig):
    real = rig.c.engine.call

    async def racing(method, params=None, timeout=10.0):
        if method == "scene.load":
            await rig.engine.bump_design()
        return await real(method, params, timeout)

    rig.c.engine.call = racing
    result = await act(rig, "add_reader")
    assert not result["ok"] and "re-read" in result["error"]
    assert rig.engine.design["layers"] == []


async def test_arm_refuses_on_a_failed_preflight_unless_overridden(rig):
    result = await act(rig, "arm")
    assert not result["ok"]
    failed = {c["name"] for c in result["checks"] if not c["ok"]}
    assert "reader" in failed
    assert not rig.c.scheduler.armed
    assert (await act(rig, "arm", override=True))["ok"]
    assert rig.c.scheduler.armed


async def test_preflight_reports_each_check_with_its_fix(rig):
    rig.hub.cap_usd = 20.0
    rig.hub.show = "other"
    await rig.c.sync.once()
    checks = {c["name"]: c for c in (await act(rig, "preflight"))["checks"]}
    assert not checks["active_show"]["ok"] and checks["active_show"]["fix"]
    assert not checks["hub_cap"]["ok"] and checks["hub_cap"]["fix"]
    assert not checks["reader"]["ok"]
    assert checks["regions"]["ok"] and checks["web"]["ok"]
    rig.hub.show = "show"
    rig.hub.cap_usd = 500.0
    await act(rig, "add_reader")
    await rig.engine.take()
    assert all(c["ok"] for c in (await act(rig, "preflight"))["checks"])


async def test_remove_before_the_wall_stops_the_run_and_tells_the_person(rig):
    rig.add_idea("a")
    await rig.c.dispatcher.tick()
    await asyncio.sleep(0)
    rig.hub.add_job("j", "kling", str(rig.paths.piece("a")), 1.0, rig.clock.now())
    assert (await act(rig, "remove", idea="a"))["ok"]
    idea = rig.c.store.idea("a")
    assert idea["state"] == "failed" and idea["note"]
    assert rig.hub.cancelled == ["j"]
    await until(lambda: rig.maker.cancelled == ["a"])


async def test_remove_a_ready_piece_takes_it_out_of_the_queue(rig):
    await rig.started_with("on", "next")
    assert (await act(rig, "remove", idea="next"))["ok"]
    assert rig.c.scheduler.next_id() == "on", "back to looping"


async def test_remove_from_the_replay_list_keeps_its_played_state(rig):
    await rig.started_with("a", "b")
    await rig.turn(60)
    await rig.turn(1)
    assert (await act(rig, "remove", idea="a"))["ok"]
    assert rig.c.store.idea("a")["state"] == "played" and rig.c.store.piece("a")["removed"]
    assert rig.c.scheduler.next_id() == "b"


async def test_deprioritize_is_for_the_replay_list_only(rig):
    await rig.started_with("a", "b")
    assert not (await act(rig, "deprioritize", idea="b"))["ok"]
    await rig.turn(60)
    await rig.turn(1)
    assert (await act(rig, "deprioritize", idea="a"))["ok"]
    assert rig.c.store.piece("a")["deprioritized"]


async def test_play_next_moves_a_ready_piece_and_a_waiting_idea(rig):
    rig.ready_piece("first")
    rig.ready_piece("second")
    assert (await act(rig, "play_next", idea="second"))["ok"]
    assert rig.c.scheduler.next_id() == "second"
    rig.add_idea("old", "keen", created_at=1.0)
    rig.add_idea("pick", "keen2", created_at=2.0)
    assert (await act(rig, "play_next", idea="pick"))["ok"]
    assert rig.c.dispatcher.fair_order()[0] == "pick"
    await rig.c.check_hub()
    await rig.c.dispatcher.tick()
    assert rig.c.store.idea("pick")["state"] == "making"
    assert not (await act(rig, "play_next", idea="nope"))["ok"]


async def test_ban_removes_waiting_ideas_only_and_blocks_later_arrivals(rig):
    rig.agent["makers"] = 1
    rig.add_idea("going", "pest", created_at=1.0)
    await rig.c.dispatcher.tick()
    rig.add_idea("queued", "pest", created_at=2.0)
    result = await act(rig, "ban", device="pest")
    assert result["removed"] == ["queued"]
    assert rig.c.store.idea("queued")["state"] == "failed"
    assert rig.c.store.idea("going")["state"] == "making"
    rig.cloud.add_idea("sneaky", "pest", "p", 3.0)
    await rig.c.sync.once()
    assert rig.c.store.idea("sneaky")["state"] == "failed"


async def test_set_applies_from_the_next_decision_and_survives_a_reread(rig):
    await act(rig, "set", key="turn_s", value=30)
    assert rig.c.settings.current().turn_s == 30
    await act(rig, "set", key="budget.piece_usd", value="2.5")
    assert rig.c.settings.current().budget["piece_usd"] == 2.5
    assert rig.c.store.get("overrides") == {"turn_s": 30, "budget.piece_usd": 2.5}


async def test_set_refuses_nonsense(rig):
    for key, value in [("nope", 1), ("turn_s", 0), ("turn_s", "fast"), ("makers", -1), ("show", "other"),
                       ("qr.x", 0.1), ("turn_range_s", [90, 30]), ("tools", "nano_banana")]:
        result = await act(rig, "set", key=key, value=value)
        assert not result["ok"], (key, value)
    assert rig.c.store.get("overrides", {}) == {}


async def test_overlay_is_kept_and_sent_and_refuses_out_of_range(rig):
    result = await act(rig, "overlay", on=True, x=0.1, y=0.2, size=0.3, opacity=0.5)
    assert result["ok"]
    sent = rig.engine.overlay
    assert (sent["on"], sent["x"], sent["y"], sent["size"], sent["opacity"]) == (True, 0.1, 0.2, 0.3, 0.5)
    assert rig.c.store.get("overlay")["size"] == 0.3
    for bad in ({"x": 2}, {"size": 0}, {"opacity": -1}, {"nope": 1}):
        assert not (await act(rig, "overlay", **bad))["ok"], bad
    assert rig.engine.overlay == sent


async def test_overlay_works_with_the_engine_away_and_lands_on_connect(rig):
    await rig.engine.stop()
    assert (await act(rig, "overlay", on=True))["ok"]
    await rig.engine.start()
    await until(lambda: rig.c.engine.connected)
    await rig.turn(1)
    assert rig.engine.overlay["on"] is True


async def test_gig_state_refuses_an_unknown_state(rig):
    assert not (await act(rig, "gig_state", state="party"))["ok"]


async def test_unknown_verb_and_bad_arguments_are_refused_not_raised(rig):
    assert not (await rig.c.actions.dispatch("explode"))["ok"]
    assert not (await rig.c.actions.dispatch("remove", {"wrong": 1}))["ok"]


async def test_the_http_surface_is_the_same_verbs_and_a_json_state(rig):
    """What the Console will use: state is serializable with a piece on the wall, and POST reaches a verb."""
    await rig.started_with("a", "b")
    app = build_app(rig.c)
    token = rig.c.store.start_run("a", 1, "tok", rig.clock.now())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://x") as http:
        state = (await http.get("/api/state")).json()
        assert state["wall"]["now"]["id"] == "a" and state["armed"] is True
        assert [c["id"] for c in state["up_next"]] == ["b"]
        assert state["health"]["engine"] is True
        reply = await http.post("/api/action/hold", content=json.dumps({"on": True}))
        assert reply.json() == {"ok": True, "hold": True}
        assert (await http.get("/api/state")).json()["hold"] is True
        assert (await http.post("/mcp/tok")).status_code == 503, "reserved for the Maker tools"
        assert (await http.post("/mcp/unknown")).status_code == 404
        rig.c.store.end_run(token, "x", rig.clock.now())
        assert (await http.post("/mcp/tok")).status_code == 404, "a finished run's token is dead"
