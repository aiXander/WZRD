"""The money against the hub's real job shape (`wzrd_mcp/jobs.py::_job_dict`, mirrored by FakeHub)."""

import asyncio

from conftest import until

from crowd_conductor.dispatcher import MakerResult


async def making(rig, id="a"):
    rig.add_idea(id, f"d-{id}")
    await rig.c.dispatcher.tick()
    await asyncio.sleep(0)


async def test_a_job_belongs_to_the_idea_whose_folder_holds_its_dest(rig):
    await making(rig)
    t = rig.clock.now()
    rig.hub.add_job("mine", "nano_banana", str(rig.paths.piece("a")), 0.05, t)
    rig.hub.add_job("deeper", "make_playable", str(rig.paths.piece("a") / "clips"), 0.0, t)
    rig.hub.add_job("studio", "kling", "/some/where/else", 9.0, t)
    rig.hub.add_job("no-dest", "kling", "", 9.0, t)
    await rig.c.ledger.poll_once()
    assert rig.c.store.idea_usd("a") == 0.05
    assert rig.c.store.gig_usd() == 0.05
    summary = rig.c.ledger.summary()
    assert summary["per_piece"] == {"a": 0.05}
    assert summary["per_tool"] == {"nano_banana": 0.05, "make_playable": 0.0}


async def test_over_piece_usd_fails_the_idea_stops_the_run_and_cancels_jobs(rig):
    await making(rig)
    t = rig.clock.now()
    rig.hub.add_job("j1", "kling", str(rig.paths.piece("a")), 3.0, t)
    await rig.c.ledger.poll_once()
    assert rig.c.store.idea("a")["state"] == "making", "under the limit"
    rig.hub.add_job("j2", "kling", str(rig.paths.piece("a")), 3.0, t)
    await rig.c.ledger.poll_once()
    idea = rig.c.store.idea("a")
    assert idea["state"] == "failed" and idea["note"]
    assert set(rig.hub.cancelled) == {"j1", "j2"}
    await asyncio.sleep(0)
    assert rig.maker.cancelled == ["a"]


async def test_exactly_at_the_limit_is_allowed(rig):
    await making(rig)
    rig.hub.add_job("j", "kling", str(rig.paths.piece("a")), 5.0, rig.clock.now())
    await rig.c.ledger.poll_once()
    assert rig.c.store.idea("a")["state"] == "making"


async def test_a_ready_piece_is_never_failed_for_money(rig):
    await making(rig)
    rig.c.submit_piece("a", "T", "n")
    rig.maker.end("a", MakerResult("submitted"))
    rig.hub.add_job("late", "kling", str(rig.paths.piece("a")), 50.0, rig.clock.now())
    await rig.c.ledger.poll_once()
    assert rig.c.store.idea("a")["state"] == "ready"


async def test_a_job_held_for_a_dead_desktop_is_cancelled_after_a_minute(rig):
    await making(rig)
    held = {"phase": "waiting_backend"}
    rig.hub.add_job("h", "texture_flow", str(rig.paths.piece("a")), 0.0, rig.clock.now(), progress=held)
    await rig.c.ledger.poll_once()
    rig.clock.t += 59
    await rig.c.ledger.poll_once()
    assert rig.hub.cancelled == []
    rig.clock.t += 2
    await rig.c.ledger.poll_once()
    assert rig.hub.cancelled == ["h"]


async def test_the_long_poll_returns_when_a_job_appears(rig):
    await rig.c.ledger.poll_once()
    version = rig.c.ledger.version
    await making(rig)
    rig.hub.add_job("j", "kling", str(rig.paths.piece("a")), 1.0, rig.clock.now())
    await rig.c.ledger.poll_once(wait=5.0)
    assert rig.c.ledger.version != version
    assert rig.c.store.idea_usd("a") == 1.0


async def test_the_ledger_outlives_an_unexpected_error(rig, monkeypatch):
    """A dead Ledger would stop every per-piece and night budget for the rest of the night."""
    calls = []

    async def flaky(wait=0.0):
        calls.append(wait)
        if len(calls) == 1:
            raise RuntimeError("odd job row")
        await asyncio.sleep(0.01)  # the real one waits on the hub's long poll

    monkeypatch.setattr(rig.c.ledger, "poll_once", flaky)
    task = asyncio.create_task(rig.c.ledger.run())
    try:
        await until(lambda: len(calls) >= 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert any(e["kind"] == "ledger_error" for e in rig.c.events.recent)
