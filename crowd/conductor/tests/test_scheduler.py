"""The wall logic carried out over a real socket against the fake engine: what the engine actually receives."""

import asyncio

from conftest import until

from crowd_conductor.engine import EngineClient


async def test_cues_at_lead_and_goes_at_turn_end(rig):
    await rig.started_with("a", "b")
    assert rig.gos() == ["a"]
    await rig.turn(44)
    assert "b" not in rig.cues()
    await rig.turn(1)
    assert rig.cues()[-1] == "b"
    await rig.turn(14.9)
    assert rig.gos() == ["a"]
    await rig.turn(0.2)
    assert rig.gos() == ["a", "b"]
    store = rig.c.store
    assert store.idea("a")["state"] == "played"
    assert store.idea("b")["state"] == "on_wall"
    assert [(t["piece"], t["kind"], t["ended_by"]) for t in store.turns()] == [("a", "new", "next"), ("b", "new", None)]


async def test_a_pieces_turn_hint_sets_its_turn(rig):
    rig.ready_piece("a", turn_s=30)
    rig.ready_piece("b")
    await rig.reader_on_wall()
    await rig.c.actions.dispatch("start")
    await rig.turn(15)
    await rig.turn(15.1)
    assert rig.gos() == ["a", "b"]


async def test_clock_waits_while_the_reader_is_off_the_wall(rig):
    await rig.started_with("a", "b")
    await rig.engine.take_look_without_reader()
    await until(lambda: not rig.c.scheduler.reading)
    for _ in range(5):
        await rig.turn(60)
    assert rig.gos() == ["a"] and rig.c.scheduler.elapsed == 0.0
    await rig.engine.take()
    await until(lambda: rig.c.scheduler.reading)
    await rig.turn(30)
    assert rig.c.scheduler.elapsed > 0


async def test_hold_and_disarm_freeze_the_turn(rig):
    await rig.started_with("a", "b")
    await rig.c.actions.dispatch("hold")
    await rig.turn(300)
    await rig.c.actions.dispatch("hold")
    await rig.c.actions.dispatch("disarm")
    await rig.turn(300)
    assert rig.gos() == ["a"]
    assert rig.c.store.idea("a")["state"] == "on_wall", "disarmed: the piece keeps looping"


async def test_only_one_piece_keeps_looping_with_no_go(rig):
    await rig.started_with("a")
    for _ in range(4):
        await rig.turn(60)
    assert rig.gos() == ["a"]


async def test_a_new_piece_beats_the_replay_already_cued(rig):
    await rig.started_with("a", "b")
    await rig.turn(60)
    await rig.turn(1)  # the go for b
    await rig.turn(45)
    assert rig.cues()[-1] == "a", "running dry: replay"
    rig.ready_piece("new")
    await rig.turn(5)
    assert rig.cues()[-1] == "new"
    await rig.turn(10)
    assert rig.gos()[-1] == "new"


async def test_replays_count_and_leave_the_idea_played(rig):
    await rig.started_with("a", "b")
    await rig.turn(60)
    await rig.turn(1)
    await rig.turn(60)
    await rig.turn(1)
    assert rig.gos() == ["a", "b", "a"]
    piece = rig.c.store.piece("a")
    assert piece["replays"] == 1
    assert rig.c.store.idea("a")["state"] == "played"
    assert rig.c.store.open_turn()["kind"] == "replay"


async def test_kill_clears_the_wall_until_a_new_arm_and_start(rig):
    await rig.started_with("a", "b")
    result = await rig.c.actions.dispatch("kill")
    assert result["ok"]
    go = rig.engine.calls("feed.go")[-1]["params"]
    assert (go["id"], go["fade_s"], go["quantize"]) == (None, 0, "now")
    assert rig.engine.feed.playing is None
    assert not rig.c.scheduler.armed and not rig.c.scheduler.started
    assert rig.c.store.turns()[-1]["ended_by"] == "kill"
    await rig.turn(300)
    assert rig.gos() == ["a", None]
    assert not (await rig.c.actions.dispatch("start"))["ok"], "Start needs a new arm"
    await rig.c.actions.dispatch("arm", {"override": True})
    assert (await rig.c.actions.dispatch("start"))["ok"]
    assert rig.gos() == ["a", None, "b"]


async def test_kill_wins_over_a_go_already_in_flight(rig):
    await rig.started_with("a", "b")
    await rig.turn(45)
    rig.engine.go_delay_s = 0.1
    rig.clock.t += 15
    go = asyncio.create_task(rig.c.scheduler.tick())
    await until(lambda: rig.gos() == ["a", "b"])
    await rig.c.actions.dispatch("kill")
    await go
    assert rig.c.store.open_turn() is None
    assert not rig.c.scheduler.started
    assert rig.c.store.idea("b")["state"] == "ready", "the discarded go didn't put b on the wall"


async def test_a_cue_warning_skips_the_piece_and_tells_its_owner(rig):
    await rig.started_with("a")
    rig.ready_piece("bad", clip="missing.mov")
    rig.ready_piece("good")
    await rig.turn(46)
    bad = rig.c.store.idea("bad")
    assert bad["state"] == "failed"
    assert "couldn't be loaded" in bad["note"]
    await rig.turn(1)
    assert rig.cues()[-1] == "good"


async def test_a_cue_error_skips_the_piece_too(rig):
    await rig.started_with("a")
    rig.ready_piece("broken-1")
    await rig.turn(46)
    assert rig.c.store.idea("broken-1")["state"] == "failed"


async def test_a_replay_that_fails_its_cue_leaves_the_rotation(rig):
    await rig.started_with("a", "b")
    rig.c.store.set_layer("a", "hero", {"params": {"image": {"clip": "missing.mov"}}})
    await rig.turn(60)
    await rig.turn(1)  # b on the wall
    await rig.turn(46)  # replaying a would be next
    assert rig.c.store.piece("a")["removed"]
    assert rig.c.store.idea("a")["state"] == "played", "it did play once"


async def test_an_engine_without_feeds_burns_nothing(rig):
    rig.ready_piece("a")
    await rig.reader_on_wall()
    await rig.engine.stop()
    rig.engine.feeds_supported = False
    await rig.engine.start()
    await until(lambda: rig.c.engine.connected and not rig.c.engine.feeds_ok)
    await rig.turn(60)
    assert rig.c.store.idea("a")["state"] == "ready"
    assert rig.engine.calls("feed.cue") == []


async def test_engine_away_at_start_leaves_the_piece_ready(rig):
    rig.ready_piece("a")
    await rig.reader_on_wall()
    await rig.engine.stop()
    await until(lambda: not rig.c.engine.connected)
    result = await rig.c.actions.dispatch("start")
    assert not result["ok"]
    assert rig.c.store.idea("a")["state"] == "ready"
    assert not rig.c.scheduler.started


async def test_engine_restart_recues_the_piece_and_resends_the_overlay(rig):
    await rig.c.actions.dispatch("overlay", {"on": True, "x": 0.5, "y": 0.5, "size": 0.2, "opacity": 0.9})
    await rig.started_with("a", "b")
    await rig.turn(20)
    turns_before = rig.c.store.turns()
    await rig.engine.stop()
    assert rig.engine.overlay is None and rig.engine.feed.playing is None
    await until(lambda: not rig.c.engine.connected)
    await rig.engine.start()
    await rig.engine.take()
    await until(lambda: rig.c.engine.connected)
    await rig.turn(1)
    assert rig.engine.feed.playing == "a"
    assert rig.engine.overlay["on"] is True and rig.engine.overlay["x"] == 0.5
    assert rig.engine.overlay["image"].endswith("qr.png")
    assert rig.engine.calls("feed.go")[-1]["params"]["quantize"] == "now"
    assert rig.c.store.turns() == turns_before, "the same turn carries on"
    assert rig.c.scheduler.elapsed == 21


async def test_a_wrong_show_gets_nothing_until_the_right_one_returns(rig):
    await rig.started_with("a", "b")
    rig.hub.show = "other"
    await rig.c.check_hub()
    await rig.engine.stop()  # a show switch boots a new engine
    await until(lambda: not rig.c.engine.connected)
    await rig.engine.start()
    await rig.engine.take()
    await until(lambda: rig.c.engine.connected)
    gos = rig.gos()
    await rig.turn(100)
    assert rig.gos() == gos and rig.engine.feed.playing is None
    rig.hub.show = "show"
    await rig.c.check_hub()
    await rig.turn(1)
    assert rig.engine.feed.playing == "a"


async def test_a_kill_the_engine_never_heard_is_repeated_on_reconnect(rig):
    await rig.started_with("a")
    await rig.engine.stop()
    await until(lambda: not rig.c.engine.connected)
    result = await rig.c.actions.dispatch("kill")
    assert result["ok"] and "not delivered" in result["engine"]
    await rig.engine.start()
    rig.engine.feed.playing = "a"  # the same engine, only the socket dropped
    await until(lambda: rig.c.engine.connected)
    await rig.turn(1)
    assert rig.engine.feed.playing is None


async def test_skip_goes_now_and_says_so_when_nothing_differs(rig):
    await rig.started_with("a")
    assert not (await rig.c.actions.dispatch("skip"))["ok"]
    rig.ready_piece("b")
    assert (await rig.c.actions.dispatch("skip"))["ok"]
    assert rig.gos() == ["a", "b"]
    assert rig.c.store.turns()[0]["ended_by"] == "skip"


async def test_a_failed_handshake_connects_again(rig, monkeypatch):
    """An engine that refuses the first `hello` (busy at boot) must not leave the client on a socket it never uses."""
    real_call = rig.engine._call
    refusals = [1]

    def busy_once(ws, method, params):
        if method == "hello" and refusals:
            refusals.pop()
            raise ValueError("busy")
        return real_call(ws, method, params)

    monkeypatch.setattr(rig.engine, "_call", busy_once)
    opened = []

    async def on_open(feed):
        opened.append(feed)

    client = EngineClient(rig.engine.url, rig.clock, on_open, lambda feed: None, lambda: None)
    task = asyncio.create_task(client.run())
    try:
        await until(lambda: client.connected, 5)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not refusals and opened


async def test_a_message_the_client_cant_read_doesnt_end_it(rig):
    for ws in list(rig.engine._clients):
        await ws.send("not json")
    rig.ready_piece("a")
    await rig.reader_on_wall()
    assert (await rig.c.actions.dispatch("start"))["ok"]
    assert rig.c.engine.connected


# -- a new piece gets the floor -----------------------------------------------------------------------------------------
async def test_a_new_piece_lingers_while_nothing_else_new_waits(rig):
    await rig.started_with("a")
    rig.fresh_on()
    assert rig.c.scheduler.time_left() == 120.0
    assert rig.c.scheduler.turn_note() == "linger"


async def test_another_new_piece_ends_the_linger_after_a_normal_turn(rig):
    await rig.started_with("a")
    rig.fresh_on()
    await rig.turn(30)
    rig.ready_piece("b")
    await rig.turn(1)
    assert rig.c.scheduler.time_left() == 29.0, "back to its normal 60 s: it already had half"
    await rig.turn(15)  # inside the cue lead
    await rig.turn(14)
    assert rig.gos() == ["a", "b"]


async def test_a_new_piece_cuts_a_replay_short(rig):
    await rig.started_with("a", "b")
    await rig.turn(60)
    await rig.turn(1)  # b
    await rig.turn(60)
    await rig.turn(1)  # a, replay
    rig.fresh_on(linger_x=1.0)
    rig.ready_piece("new")
    await rig.turn(1)
    assert rig.c.scheduler.turn_note() == "cut"
    assert rig.c.scheduler.time_left() == 19.0, "the cut-in floor: 20 s into the replay"
    await rig.turn(5)  # inside the cue lead
    assert rig.cues()[-1] == "new"
    await rig.turn(14)
    assert rig.gos()[-1] == "new"
