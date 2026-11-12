"""D11's sync contract, from both ends, and the failed-image rule."""

import asyncio
import io
import re
from pathlib import Path

from conftest import until
from PIL import Image

from crowd_conductor import notes
from crowd_conductor.actions import GIG_START
from crowd_conductor.maker import first_prompt
from crowd_conductor.sync import build_snapshot, iso, reencode_image


def png_bytes() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(out, "PNG")
    return out.getvalue()


async def test_an_idea_arrives_as_waiting_and_is_acknowledged_with_a_state(rig):
    rig.cloud.add_idea("a", "dev", "a tiger", "2026-11-07T20:00:00Z", nickname="Violet Moth")
    await rig.c.sync.once()
    idea = rig.c.store.idea("a")
    assert (idea["state"], idea["nickname"], idea["prompt"]) == ("waiting", "Violet Moth", "a tiger")
    assert rig.cloud.states == {}, "the state goes out on the next call"
    await rig.c.sync.once()
    assert rig.cloud.states["a"]["state"] == "waiting"
    assert rig.c.store.unsent() == []


async def test_a_lost_response_loses_nothing(rig):
    rig.cloud.add_idea("a", "dev", "p", 1.0)
    rig.cloud.drop_replies = 1
    await rig.c.sync.once()
    assert rig.c.store.idea("a") is None and not rig.c.sync.ok
    await rig.c.sync.once()
    assert rig.c.store.idea("a") is not None
    rig.c.store.transition("a", "failed", note="x")
    rig.cloud.drop_replies = 1
    await rig.c.sync.once()
    assert rig.cloud.states["a"]["state"] == "failed", "the cloud applied it"
    assert rig.c.store.unsent(), "we never heard, so it goes again"
    await rig.c.sync.once()
    assert rig.c.store.unsent() == []


async def test_an_idea_sent_twice_is_one_idea_and_its_state_goes_back(rig):
    rig.cloud.add_idea("a", "dev", "p", 1.0)
    await rig.c.sync.once()
    await rig.c.sync.once()
    del rig.cloud.states["a"]  # the cloud lost the row
    await rig.c.sync.once()
    await rig.c.sync.once()
    assert rig.cloud.states["a"]["state"] == "waiting"
    assert len(rig.c.store.ideas()) == 1


async def test_a_change_during_a_sync_is_not_marked_sent(rig):
    rig.add_idea("a")
    real = rig.c.cloud.sync

    async def slow(body):
        rig.c.store.set_note("a", "changed mid-flight")
        return await real(body)

    rig.c.cloud.sync = slow
    await rig.c.sync.once()
    rig.c.cloud.sync = real
    assert [u["note"] for u in rig.c.store.unsent()] == ["changed mid-flight"]


async def test_offline_marks_the_cloud_and_nothing_else(rig):
    await rig.started_with("a", "b")
    rig.cloud.offline = True
    await rig.c.sync.once()
    assert not rig.c.sync.ok and rig.c.sync.last_error
    await rig.turn(60)
    await rig.turn(1)
    assert rig.gos() == ["a", "b"], "the wall doesn't notice"
    rig.cloud.offline = False
    await rig.c.sync.once()
    assert rig.c.sync.ok
    assert rig.cloud.states["b"]["state"] == "on_wall"


async def test_a_failed_image_fails_only_that_idea(rig):
    rig.cloud.add_idea("bad", "d1", "p", 1.0, images=[rig.cloud.image_url("x.jpg", b"not an image")])
    rig.cloud.add_idea("gone", "d2", "p", 2.0, images=[f"{rig.cloud.url}/img/nothing-here.jpg"])
    rig.cloud.add_idea("good", "d3", "p", 3.0, images=[rig.cloud.image_url("y.png", png_bytes())])
    rig.cloud.add_idea("plain", "d4", "p", 4.0)
    await rig.c.sync.once()
    await until(lambda: rig.c.store.idea("good")["inbox"] and rig.c.store.idea("bad")["state"] == "failed"
                and rig.c.store.idea("gone")["state"] == "failed")
    assert "images" in rig.c.store.idea("bad")["note"]
    assert rig.c.store.idea("good")["state"] == "waiting"
    assert rig.c.store.idea("plain")["state"] == "waiting"
    await rig.c.sync.once()
    assert rig.cloud.states["bad"]["state"] == "failed"
    assert rig.cloud.states["bad"]["note"]


async def test_a_drawings_gig_squares_each_photo_and_tells_the_maker(rig):
    rig.c.settings.set("drawings", True)
    rig.hub.not_sheets.add("01.png")
    rig.cloud.add_idea("a", "d", "p", 1.0, images=[rig.cloud.image_url("s.png", png_bytes()),
                                                   rig.cloud.image_url("t.png", png_bytes())])
    await rig.c.sync.once()
    await until(lambda: rig.c.store.idea("a")["inbox"])
    await rig.c.dispatcher.tick()
    await until(lambda: rig.maker.jobs)
    prompt = first_prompt(rig.maker.jobs[0])
    line = next(ln for ln in prompt.splitlines() if ln.startswith("DRAWINGS"))
    inbox = rig.c.paths.inbox("a")
    assert f"00.png: light {inbox}/00_sheet.light.png" in line
    assert "01.png: not a sheet (couldn't find the sheet's four corner squares)" in line
    assert prompt.index("IMAGES:") < prompt.index("DRAWINGS"), "after IMAGES, so it isn't read as the idea"
    assert rig.c.store.idea("a")["inbox"] == [str(inbox / "00.png"), str(inbox / "01.png")], "the photos stay"


def test_reencoding_drops_metadata(tmp_path):
    source = Image.new("RGB", (16, 16), "red")
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    raw = io.BytesIO()
    source.save(raw, "JPEG", exif=exif)
    assert Image.open(io.BytesIO(raw.getvalue())).getexif()

    dest = tmp_path / "out.png"
    reencode_image(raw.getvalue(), dest)
    out = Image.open(dest)
    assert out.format == "PNG" and not out.getexif() and out.size == (16, 16)


async def test_a_restart_finishes_a_download_it_didnt_get_to(rig):
    url = rig.cloud.image_url("y.png", png_bytes())
    rig.c.store.add_idea("a", "d", "n", "p", [url], 1.0)
    task = asyncio.create_task(rig.c.sync.run())
    try:
        await until(lambda: rig.c.store.idea("a")["inbox"])
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_withdrawn_comes_through_sync(rig):
    rig.add_idea("a")
    await rig.c.dispatcher.tick()
    rig.cloud.withdrawn.add("a")
    await rig.c.sync.once()
    assert rig.c.store.idea("a")["state"] == "withdrawn"
    await rig.c.sync.once()
    assert rig.cloud.states["a"]["state"] == "withdrawn"


async def test_a_withdrawal_of_an_idea_that_never_arrived_is_answered(rig):
    # Withdrawn on the phone before a sync brought it: the cloud never offers it as new, and asks for an answer
    # on every sync until it gets one.
    rig.cloud.add_idea("a", "dev", "p", 1.0)
    rig.cloud.withdrawn.add("a")
    bodies = []
    real = rig.c.cloud.sync

    async def spy(body):
        bodies.append(body)
        return await real(body)

    rig.c.cloud.sync = spy
    await rig.c.sync.once()
    await rig.c.sync.once()
    assert rig.cloud.states["a"]["state"] == "withdrawn"
    assert rig.c.store.idea("a") is None, "nothing to make or show"
    await rig.c.sync.once()
    assert bodies[-1]["updates"] == [], "answered once, not every sync"


async def test_gig_state_and_bans_are_sent_only_when_changed(rig):
    bodies = []
    real = rig.c.cloud.sync

    async def spy(body):
        bodies.append(body)
        return await real(body)

    rig.c.cloud.sync = spy
    await rig.c.sync.once()
    assert "gig_state" not in bodies[-1] and "banned" not in bodies[-1]
    await rig.c.actions.dispatch("gig_state", {"state": "paused"})
    await rig.c.actions.dispatch("ban", {"device": "pest"})
    await rig.c.sync.once()
    assert bodies[-1]["gig_state"] == "paused" and bodies[-1]["banned"] == ["pest"]
    assert rig.cloud.gig["state"] == "paused" and rig.cloud.banned == ["pest"]
    await rig.c.sync.once()
    assert "gig_state" not in bodies[-1] and "banned" not in bodies[-1]


async def test_a_new_gig_starts_before_until_the_operator_opens_it(rig):
    # The web creates a gig as `before` (crowd/web/src/db/schema.ts); the Console must not say "open" meanwhile,
    # offline or before the first sync.
    assert rig.c.gig_state() == "before"
    await rig.c.sync.once()
    assert rig.c.gig_state() == "before"


def test_the_conductor_starts_a_gig_in_the_state_the_web_creates_it_in():
    # The fake cloud starts from GIG_START itself, so only the web's own schema can catch the two drifting apart.
    schema = (Path(__file__).resolve().parents[2] / "web" / "src" / "db" / "schema.ts").read_text()
    found = re.search(r'state: text\("state"\)\.notNull\(\)\.default\("(\w+)"\)', schema)
    assert found, "the gigs.state column's default moved in crowd/web/src/db/schema.ts"
    assert found[1] == GIG_START


async def test_the_clouds_gig_state_is_adopted_unless_ours_is_on_its_way(rig):
    rig.cloud.gig["state"] = "paused"
    await rig.c.sync.once()
    assert rig.c.gig_state() == "paused"


async def test_closing_expires_waiting_ideas(rig):
    rig.add_idea("going", "a", created_at=1.0)
    rig.add_idea("never-made", "b", created_at=2.0)
    rig.agent["makers"] = 1
    await rig.c.dispatcher.tick()
    assert rig.c.store.idea("going")["state"] == "making"
    await rig.c.actions.dispatch("gig_state", {"state": "closed"})
    assert rig.c.store.idea("never-made")["state"] == "expired"
    assert rig.c.store.idea("never-made")["note"]
    assert rig.c.store.idea("going")["state"] == "making", "a run going may still finish"
    await rig.c.dispatcher.tick()
    assert "closed" in rig.c.dispatcher.blocked


async def test_stills_upload_after_ready_and_a_failed_upload_never_blocks(rig):
    still = rig.root / "s.jpg"
    Image.new("RGB", (4, 4)).save(still)
    rig.add_idea("a")
    await rig.c.dispatcher.tick()
    rig.cloud.offline = True
    rig.c.submit_piece("a", "T", "n", stills=[str(still)])
    assert rig.c.store.idea("a")["state"] == "ready"
    await asyncio.sleep(0.05)
    assert rig.c.store.piece("a")["stills"] == []

    rig.cloud.offline = False
    rig.add_idea("b", "other")
    await rig.c.dispatcher.tick()
    rig.c.submit_piece("b", "T", "n", stills=[str(still)])
    await until(lambda: rig.c.store.piece("b")["stills"])
    await rig.c.sync.once()
    assert rig.cloud.states["b"]["stills"][0].startswith(rig.cloud.url)


def _ideas(*rows):
    return [{"id": r[0], "state": r[1], "title": r[0].upper(), "nickname": "N", "note": None, "started_seq": r[2]}
            for r in rows]


def test_snapshot_times_add_up_in_queue_order():
    snapshot = build_snapshot(
        now=1000.0, ideas=_ideas(("on", "on_wall", 1), ("r1", "ready", 2), ("r2", "ready", 3), ("m", "making", 4),
                                 ("w", "waiting", None), ("old", "failed", None)),
        pieces=[{"idea": "on", "stills": ["u"]}], on_wall="on", replay=False, time_left=30.0, ready_order=["r1", "r2"],
        fair_order=["w"], next_id="r1", turn_len=lambda i: 60.0, make_s=100.0, makers=2, last_call=False)
    tickets = snapshot["tickets"]
    assert snapshot["wall"]["now"] == {"id": "on", "title": "ON", "nickname": "N", "replay": False, "ends_at": iso(1030.0)}
    assert [n["id"] for n in snapshot["wall"]["next"]] == ["r1", "r2"]
    assert tickets["r1"]["starts_at"] == iso(1030.0) and tickets["r1"]["place"] == 1
    assert tickets["r2"]["starts_at"] == iso(1090.0) and tickets["r2"]["place"] == 2
    assert tickets["m"]["eta_at"] == iso(1150.0) and tickets["m"]["starts_at"] is None, "queue later than its making"
    assert tickets["w"]["place"] == 4 and tickets["w"]["eta_at"] == iso(1210.0)
    assert tickets["on"]["stills"] == ["u"]
    assert tickets["old"]["place"] is None and "last_call" not in snapshot


def test_snapshot_making_time_decides_when_the_queue_is_short():
    snapshot = build_snapshot(
        now=1000.0, ideas=_ideas(("on", "on_wall", 1), ("m", "making", 2)), pieces=[], on_wall="on", replay=True,
        time_left=10.0, ready_order=[], fair_order=[], next_id=None, turn_len=lambda i: 60.0, make_s=300.0, makers=2,
        last_call=True)
    assert snapshot["tickets"]["m"]["eta_at"] == iso(1300.0)
    assert snapshot["wall"]["now"]["replay"] is True and snapshot["last_call"] is True


def test_snapshot_before_the_first_piece_has_no_times():
    snapshot = build_snapshot(
        now=1000.0, ideas=_ideas(("r", "ready", 1), ("w", "waiting", None)), pieces=[], on_wall=None, replay=False,
        time_left=None, ready_order=["r"], fair_order=["w"], next_id="r", turn_len=lambda i: 60.0, make_s=100.0,
        makers=2, last_call=False)
    assert snapshot["wall"]["now"] is None
    assert snapshot["tickets"]["r"]["starts_at"] is None and snapshot["tickets"]["w"]["eta_at"] is None
    assert snapshot["tickets"]["w"]["place"] == 2


def test_a_dutch_gig_tells_phones_the_conductors_notes_in_dutch():
    ideas = _ideas(("m", "making", 1), ("x", "failed", None))
    ideas[0]["note"], ideas[1]["note"] = notes.MAKING, "Je draak vliegt!"  # the second is a Maker's own note
    snapshot = build_snapshot(
        now=1000.0, ideas=ideas, pieces=[], on_wall=None, replay=False, time_left=None, ready_order=[], fair_order=[],
        next_id=None, turn_len=lambda i: 60.0, make_s=100.0, makers=2, last_call=False, lang="nl")
    assert snapshot["tickets"]["m"]["note"] == "Je idee wordt gemaakt."
    assert snapshot["tickets"]["x"]["note"] == "Je draak vliegt!"


async def test_a_broken_hub_check_doesnt_cut_the_phones_off(rig, monkeypatch):
    """A show whose pack breaks the kit build in a way `build_surface` doesn't expect must not stop the cloud sync."""
    async def broken():
        raise TypeError("odd identity.json")

    monkeypatch.setattr(rig.c, "check_hub", broken)
    before = rig.cloud.syncs
    task = asyncio.create_task(rig.c.sync.run())
    try:
        await until(lambda: rig.cloud.syncs > before)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
