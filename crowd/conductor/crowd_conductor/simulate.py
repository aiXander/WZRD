"""A whole night against a fake engine, cloud and hub, with no spending (D5a, "Rehearsal").

`FakeMaker` hands in a fixture piece through the same host methods as the real one, and can act out each way a run can
end: a `[fake:<how>]` tag at the start of an idea's prompt picks it. `run_night` plays the operator's and the room's
side on a compressed clock, then checks the result from the outside (engine call log, cloud rows, `gig.sqlite`) rather
than trusting the code it ran.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image

from .clock import Clock, Events, SimClock
from .conductor import Conductor
from .dispatcher import INFRASTRUCTURE, MAKER_FAILURE, SUBMITTED, MakerJob, MakerResult
from .fakes import FakeCloud, FakeEngine, FakeHub, write_fixture_show
from .paths import GigPaths
from .settings import Gig
from .sync import CloudClient

_TAG = re.compile(r"\[fake:(\w+)\]")
GIG_SLUG = "sim"


class FakeMaker:
    """Takes `make_s`, then hands in a piece. `add_job(piece_dir, tool, usd)` books a render on the fake hub."""

    def __init__(self, c: Conductor, make_s: float = 150.0,
                 add_job: Callable[[str, str, float], None] | None = None) -> None:
        self.c = c
        self.make_s = make_s
        self.add_job = add_job
        self._seen: dict[str, int] = {}

    async def run(self, job: MakerJob) -> MakerResult:
        c, idea_id = self.c, job.idea["id"]
        run_no = self._seen[idea_id] = self._seen.get(idea_id, 0) + 1
        tag = _TAG.match(job.idea["prompt"] or "")
        how = tag.group(1) if tag else "ok"
        c.run_init(job.run_id, True)
        c.status(idea_id, "painting the keyframes")
        if self.add_job:
            self.add_job(str(job.piece_dir), "kling_v25_image_to_video", job.piece_usd * 2 if how == "over_budget" else 0.7)
        await c.clock.sleep(self.make_s * (3 if how == "slow" else 1))
        if how == "fail_twice" or (how == "fail_once" and run_no == 1):
            return MakerResult(MAKER_FAILURE, error="ended without a piece", claude_usd=0.4, turns=9)
        if how == "infra_once" and run_no == 1:
            return MakerResult(INFRASTRUCTURE, error="usage limit", resets_at=c.clock.now() + 120, claude_usd=0.1)
        clip = "missing.mov" if how == "cue_warning" else "clip.mov"
        c.store.set_layer(idea_id, "hero", {"select": {"all": True, "merge": True}, "effect": "videoClip",
                                            "params": {"image": {"clip": clip, "placement": "canvas"}}})
        still = job.piece_dir / "still_0.jpg"
        Image.new("RGB", (64, 36), (120, 60, 200)).save(still)
        c.submit_piece(idea_id, f"Piece {idea_id}", "A fixture piece.", stills=[str(still)])
        return MakerResult(SUBMITTED, claude_usd=0.8, turns=14)


@dataclass
class Night:
    minutes: float = 60.0
    ideas: int = 36
    rate: float = 2.0  # ideas per minute of the night
    speed: float = 120.0
    make_s: float = 150.0
    quiet: bool = False


SIM_AGENT = {
    "show": "show", "turn_s": 60, "turn_range_s": [30, 120], "fade_s": 3,
    "qr": {"on": False, "x": 0.85, "y": 0.8, "size": 0.15, "opacity": 1.0},
    "makers": 2, "horizon": 4, "max_maker_min": 15, "cue_lead_s": 15, "caps": {"layers": 12, "clips": 8, "gpu_ms": 8},
    "tools": ["show_info", "nano_banana", "texture_flow"], "budget": {"gig_usd": 100, "piece_usd": 5},
    "model": "fake",
    "fresh": {"linger_x": 2.0, "every": 3, "window_min": 15.0, "cut_in_s": 20.0},
}


@dataclass
class Report:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    table: list[str] = field(default_factory=list)
    root: Path | None = None

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


SPECIAL = {3: "fail_once", 8: "infra_once", 10: "fail_twice", 12: "over_budget", 14: "cue_warning", 20: "slow"}
_QUIET_KINDS = {"reading"}


def _idea_plan(n: int) -> list[dict]:
    """Newcomers, plus one keen device sending every third idea and one that gets banned."""
    plan = []
    for i in range(n):
        id = f"idea-{i:03d}"
        device = "keen" if i % 3 == 2 else f"d{i:03d}"
        tag = f"[fake:{SPECIAL[i]}] " if i in SPECIAL else ""
        plan.append({"id": id, "device": device, "prompt": f"{tag}the tiger in the left tower, take {i}"})
    return plan


class _Rig:
    def __init__(self, night: Night, root: Path) -> None:
        self.night = night
        self.root = root
        self.clock: Clock = SimClock(night.speed)
        self.t0 = self.clock.now()
        self.engine = FakeEngine(clock=self.clock)
        self.cloud = FakeCloud(slug=GIG_SLUG)
        self.hub = FakeHub(show="show", show_dir=str(write_fixture_show(root / "show")))
        self.gig = Gig(slug=GIG_SLUG, public={"title": "Sim"}, agent=SIM_AGENT, folder=root)
        self.paths = GigPaths(root / "data" / GIG_SLUG)
        self.jobs = 0
        self.c: Conductor = None  # type: ignore[assignment]
        self.lines: list[str] = []

    def stamp(self) -> str:
        t = self.clock.now() - self.t0
        return f"{int(t // 60):3d}:{int(t % 60):02d}"

    def say(self, text: str) -> None:
        line = f"{self.stamp()}  {text}"
        self.lines.append(line)
        if not self.night.quiet:
            print(line, flush=True)

    def on_event(self, event: dict) -> None:
        fields = " ".join(f"{k}={v}" for k, v in event.items() if k not in ("t", "kind") and v is not None)
        self.say(f"{event['kind']:<18} {fields}")

    def add_job(self, piece_dir: str, tool: str, usd: float) -> None:
        self.jobs += 1
        job = self.hub.add_job(f"j_{self.jobs}", tool, piece_dir, usd, self.clock.now())
        # Renders finish on their own; one over the piece's limit is stopped first.
        self.c.spawn(self._finish_later(job.job))

    async def _finish_later(self, job: str) -> None:
        await self.clock.sleep(self.night.make_s * 0.8)
        if self.hub.jobs[job].status == "running":
            self.hub.finish_job(job)

    async def boot(self) -> None:
        self.c = Conductor(
            self.gig, self.paths,
            maker_factory=lambda c: FakeMaker(c, self.night.make_s, self.add_job),
            engine_url=self.engine.url, hub_url=self.hub.url, cloud=CloudClient(self.cloud.url, self.cloud.token),
            web_url="https://crowd.example", clock=self.clock, events=Events(self.clock, self.on_event))
        await self.c.start()

    async def act(self, verb: str, **params: Any) -> dict:
        result = await self.c.actions.dispatch(verb, params)
        self.say(f"OPERATOR {verb} {params or ''} -> {'ok' if result.get('ok') else result}")
        return result

    async def until(self, predicate: Callable[[], bool], limit_s: float = 900.0) -> bool:
        deadline = self.clock.now() + limit_s
        while self.clock.now() < deadline:
            if predicate():
                return True
            await self.clock.sleep(1.0)
        return False


async def _post_ideas(rig: _Rig, plan: list[dict], png: bytes) -> None:
    gap = 60.0 / rig.night.rate
    for i, idea in enumerate(plan):
        images = None
        if i == 5:
            images = [rig.cloud.image_url("garbage.jpg", b"this is not an image")]
        elif i == 6:
            images = [rig.cloud.image_url("photo.png", png)]
        rig.cloud.add_idea(idea["id"], idea["device"], idea["prompt"], rig.clock.now(), images=images)
        await rig.clock.sleep(gap)


async def _operator(rig: _Rig, plan: list[dict]) -> dict:
    """The night's script. Times are fractions of the night, so a shorter run keeps every event."""
    night_s = rig.night.minutes * 60
    marks: dict[str, Any] = {}

    async def at(fraction: float) -> None:
        await rig.clock.sleep(max(0.0, rig.t0 + fraction * night_s - rig.clock.now()))

    await rig.until(lambda: rig.c.hub_ok and rig.c.engine.connected and rig.c.sync.ok, 60)
    await rig.act("overlay", on=True, x=0.8, y=0.75, size=0.15, opacity=1.0)
    await rig.act("add_reader")
    await rig.engine.take()
    await rig.act("arm")
    await rig.until(rig.c.scheduler.first_piece_ready)
    await rig.act("start")

    await at(0.10)
    rig.say("OPERATOR TAKEs a look with no reader")
    await rig.engine.take_look_without_reader()
    marks["reader_off"] = (rig.clock.now(), rig.clock.now() + 120)
    await rig.clock.sleep(120)
    rig.say("OPERATOR TAKEs the reader back")
    await rig.engine.take()

    await at(0.18)
    await rig.act("hold", on=True)
    marks["hold"] = (rig.clock.now(), rig.clock.now() + 90)
    await rig.clock.sleep(90)
    await rig.act("hold", on=False)

    await at(0.24)
    await rig.act("skip")

    await at(0.26)
    def rendering() -> list[str]:
        """Being made, with a render still running: what a withdrawal has to stop."""
        running = [j.dest for j in rig.hub.jobs.values() if j.status == "running"]
        return [i["id"] for i in rig.c.store.ideas(("making",))
                if "fake:" not in i["prompt"] and any(dest.endswith(i["id"]) for dest in running)]

    await rig.until(rendering, 300)
    withdrawn = rendering()[0]
    rig.say(f"AUDIENCE withdraws {withdrawn}, which is being made")
    rig.cloud.withdrawn.add(withdrawn)
    marks["withdrawn"] = withdrawn

    await at(0.28)
    waiting = rig.c.dispatcher.fair_order()
    if waiting:
        marks["play_next"] = waiting[-1]
        await rig.act("play_next", idea=waiting[-1])
    played = [i["id"] for i in rig.c.store.ideas(("played",))]
    if len(played) >= 2:
        marks["deprioritized"] = played[0]
        marks["removed"] = played[1]
        marks["reordered_at"] = rig.clock.now()
        await rig.act("deprioritize", idea=played[0])
        await rig.act("remove", idea=played[1])
    rig.cloud.add_idea("pest-1", "pest", "something unwanted", rig.clock.now())
    rig.cloud.add_idea("pest-2", "pest", "something unwanted again", rig.clock.now())
    await rig.until(lambda: rig.c.store.idea("pest-2") is not None, 30)
    await rig.act("ban", device="pest")

    await at(0.32)
    rig.say("ENGINE restarts: feeds and overlay are gone")
    marks["engine_restart_on_wall"] = rig.c.scheduler.on_wall()
    await rig.engine.stop()
    await rig.clock.sleep(8)
    await rig.engine.start()
    await rig.engine.take()

    await at(0.40)
    rig.say("CONDUCTOR is killed")
    marks["crash_making"] = [i["id"] for i in rig.c.store.ideas(("making",))]
    await rig.c.stop()
    await rig.clock.sleep(5)
    rig.say("CONDUCTOR restarts from gig.sqlite")
    await rig.boot()

    await at(0.46)
    rig.say("CLOUD goes offline for a minute")
    rig.cloud.offline = True
    await rig.clock.sleep(60)
    rig.cloud.offline = False

    await at(0.52)
    await rig.act("kill")
    marks["killed"] = rig.clock.now()
    await rig.clock.sleep(30)
    await rig.act("arm")
    marks["rearmed"] = rig.clock.now()
    await rig.clock.sleep(5)
    await rig.act("start")

    await at(0.58)
    rig.say("OPERATOR opens another show")
    rig.hub.show = "other"
    await rig.clock.sleep(60)
    rig.say("OPERATOR reopens the gig's show")
    rig.hub.show = "show"

    await at(0.62)
    rig.say("HUB goes down")
    rig.hub.down = True
    await rig.clock.sleep(30)
    rig.say("HUB is back")
    rig.hub.down = False

    await at(0.93)
    for i in range(6):
        rig.cloud.add_idea(f"late-{i}", f"late{i}", "a late idea", rig.clock.now())

    await at(0.94)
    await rig.act("gig_state", state="closed")
    await at(1.0)
    return marks


def _check_fairness(store: Any, picked: set[str], report: Report) -> None:
    """Independent of `fairness.py`: at each start, no idea already waiting came from a device with fewer started."""
    ideas = store.ideas()
    started = sorted((i for i in ideas if i["started_seq"]), key=lambda i: i["started_seq"])
    first_run = {i["id"]: min((r["started"] for r in store.runs(i["id"])), default=None) for i in started}
    counts: dict[str, int] = {}
    violations = []
    for n, idea in enumerate(started):
        when = first_run[idea["id"]]
        if idea["id"] not in picked:
            for other in started[n + 1:]:
                if (other["created_at"] < when and other["id"] not in picked
                        and counts.get(other["device"], 0) < counts.get(idea["device"], 0)):
                    violations.append(f"{idea['id']} went before {other['id']}")
        counts[idea["device"]] = counts.get(idea["device"], 0) + 1
    report.checks.append(("fewest started first, ties to oldest", not violations, "; ".join(violations[:4])))


def _verify(rig: _Rig, plan: list[dict], marks: dict, report: Report) -> None:
    store, engine = rig.c.store, rig.engine
    check = lambda name, ok, detail="": report.checks.append((name, bool(ok), str(detail)))
    by_id = {i["id"]: i for i in store.ideas()}
    turns = store.turns()
    gos = engine.calls("feed.go")

    def state(i: int) -> str:
        return by_id[f"idea-{i:03d}"]["state"]

    check("failed image fails only that idea", state(5) == "failed" and state(6) != "failed",
          f"5={state(5)} 6={state(6)}")
    check("good image re-encoded into the inbox", Path(by_id["idea-006"]["inbox"][0]).is_file())
    check("second Maker failure -> failed", state(10) == "failed" and by_id["idea-010"]["attempts"] == 2)
    check("first Maker failure -> fresh run, reaches the wall", state(3) in ("played", "on_wall")
          and by_id["idea-003"]["attempts"] == 1, f"{state(3)}, attempts {by_id['idea-003']['attempts']}")
    infra = by_id["idea-008"]
    infra_runs = store.runs("idea-008")
    check("infrastructure failure: no attempt charged, same place, then made",
          infra["attempts"] == 0 and infra["state"] in ("played", "on_wall") and any(r["outcome"] == INFRASTRUCTURE for r in infra_runs),
          f"{infra['state']}, attempts {infra['attempts']}, runs {[r['outcome'] for r in infra_runs]}")
    check("over piece_usd -> failed, run stopped, jobs cancelled", state(12) == "failed"
          and any(rig.hub.jobs[j].dest.endswith("idea-012") for j in rig.hub.cancelled))
    check("cue warning skips the piece and tells its owner", state(14) == "failed"
          and "couldn't be loaded" in (by_id["idea-014"]["note"] or ""), by_id["idea-014"]["note"])
    check("slow piece never stalled the wall, played when ready", state(20) in ("played", "on_wall"), state(20))
    gone = marks["withdrawn"]
    check("withdrawn mid-make: run stopped, its jobs cancelled", by_id[gone]["state"] == "withdrawn"
          and store.runs(gone)[-1]["outcome"] == "stopped"
          and any(rig.hub.jobs[j].dest.endswith(gone) for j in rig.hub.cancelled), store.runs(gone)[-1]["outcome"])
    check("ban removes that device's waiting ideas and reaches the cloud",
          by_id["pest-2"]["state"] == "failed" and "pest" in rig.cloud.banned, by_id["pest-2"]["state"])
    check("gig close expires ideas never made", any(i["state"] == "expired" for i in by_id.values()),
          sum(i["state"] == "expired" for i in by_id.values()))
    picked = {marks.get("play_next")} - {None}
    _check_fairness(store, picked, report)

    new_turns = [t for t in turns if t["kind"] == "new"]
    # Of the pieces ready when a new turn began, it took the lowest started_seq. A slow piece plays when it's ready.
    submitted = {p["idea"]: p["submitted_at"] for p in store.wall_pieces()}
    first_turn = {t["piece"]: t["started_at"] for t in new_turns}
    overtaken = [(t["piece"], other) for t in new_turns if t["piece"] not in picked for other in first_turn
                 if by_id[other]["started_seq"] < by_id[t["piece"]]["started_seq"]
                 and submitted[other] < t["started_at"] - 2 and first_turn[other] > t["started_at"]]
    check("ready pieces reach the wall in started order", not overtaken, overtaken[:4])
    timed = [(t, after) for t, after in pairwise(turns) if t["ended_by"] == "next"]
    short = [t["piece"] for t, _ in timed if t["kind"] == "new" and t["ended_at"] - t["started_at"] < SIM_AGENT["turn_s"]]
    check("every new piece gets a full turn before a timed change", not short, short)
    # A replay ends early only for a new piece (`fresh.cut_in_s`), never below the cut-in floor.
    cut = [(t["piece"], after["piece"]) for t, after in timed if t["kind"] == "replay"
           and t["ended_at"] - t["started_at"] < SIM_AGENT["turn_s"]
           and (after["kind"] != "new" or t["ended_at"] - t["started_at"] < SIM_AGENT["fresh"]["cut_in_s"])]
    check("a replay is cut short only for a new piece", not cut, cut[:4])
    replays = [t for t in turns if t["kind"] == "replay"]
    check("the wall ran dry and replayed", replays, f"{len(replays)} replays of {len(turns)} turns")
    if marks.get("removed"):
        late = [t for t in turns if t["piece"] == marks["removed"] and t["started_at"] > marks["reordered_at"]]
        check("a removed piece never comes back", not late, late)
        late = [t for t in turns if t["piece"] == marks["deprioritized"] and t["started_at"] > marks["reordered_at"]]
        check("a deprioritized piece stays behind every other replay", not late, late)

    bad_go, last_cued = [], None
    for entry in engine.log:
        if entry["method"] == "feed.cue":
            last_cued = entry["params"]["id"]
        elif entry["method"] == "<stopped>":
            last_cued = None
        elif entry["method"] == "feed.go" and entry["params"]["id"] is not None:
            if entry["params"]["id"] != last_cued:
                bad_go.append(entry["params"]["id"])
            last_cued = None
    check("every go follows its own cue", not bad_go, bad_go)
    a, b = marks["reader_off"]
    # A go already on its way when the look changed is fine, and a reconnect's re-send isn't a timed go.
    unread = [g["params"]["id"] for g in gos if g["params"]["id"] and not g["reading"]
              and g["params"].get("quantize") != "now" and not a <= g["t"] <= a + 5]
    check("no timed go while the reader is off the wall", not unread, unread)
    check("turn clock waits while not reading", not [g for g in gos if a + 5 < g["t"] < b], "")
    a, b = marks["hold"]
    check("hold freezes the clock", not [g for g in gos if a + 5 < g["t"] < b], "")
    kills = [g for g in gos if g["params"]["id"] is None]
    check("KILL: go null, fade 0, quantize now", kills and all(
        g["params"]["fade_s"] == 0 and g["params"]["quantize"] == "now" for g in kills))
    check("KILL ends the turn and clears armed + started until a new arm + Start",
          any(t["ended_by"] == "kill" for t in turns)
          and not [g for g in gos if g["params"]["id"] and marks["killed"] < g["t"] < marks["rearmed"]])
    stops = [n for n, e in enumerate(engine.log) if e["method"] == "<stopped>"]
    after = engine.log[stops[0]:]
    resent = [g for g in after if g["method"] == "feed.go"][:1]
    check("engine restart: overlay re-sent, the piece re-cued and re-sent",
          any(e["method"] == "overlay.set" and e["params"]["on"] for e in after)
          and resent and resent[0]["params"]["id"] == marks["engine_restart_on_wall"]
          and resent[0]["params"].get("quantize") == "now", resent[:1])
    check("overlay is on at the end of the night", engine.overlay and engine.overlay["on"])
    restarted = [r for r in store.runs() if r["outcome"] == "restart"]
    check("Conductor restart: making ideas re-run with no attempt charged",
          restarted and {r["idea"] for r in restarted} <= set(marks["crash_making"])
          and all(by_id[i]["attempts"] == 0 for i in marks["crash_making"] if "fake:" not in by_id[i]["prompt"]),
          marks["crash_making"])
    check("the cloud offline stopped nothing", any(t["started_at"] > rig.t0 + 0.47 * rig.night.minutes * 60 for t in turns))
    final_mismatch = [i for i, row in by_id.items() if (rig.cloud.states.get(i) or {}).get("state") != row["state"]]
    check("the cloud holds every idea's final state", not final_mismatch, final_mismatch[:5])
    booked = store.gig_usd()
    expected = sum(j.est_usd for j in rig.hub.jobs.values())
    check("ledger books every job to its idea", abs(booked - expected) < 1e-6, f"${booked:.2f} vs hub ${expected:.2f}")

    report.table.append(f"{'idea':<10}{'seq':>4} {'device':<7}{'state':<11}{'att':>3}{'rep':>4}{'$':>7}  note")
    pieces = {p["idea"]: p for p in store.wall_pieces()}
    for idea in sorted(by_id.values(), key=lambda i: (i["started_seq"] or 9999, i["created_at"])):
        report.table.append(
            f"{idea['id']:<10}{idea['started_seq'] or '-':>4} {idea['device']:<7}{idea['state']:<11}{idea['attempts']:>3}"
            f"{pieces.get(idea['id'], {}).get('replays', 0):>4}{store.idea_usd(idea['id']):>7.2f}  {idea['note'] or ''}")
    report.table.append(f"turns: {len(turns)} ({len(new_turns)} new, {len(replays)} replays); "
                        f"ended by " + str({k: sum(t['ended_by'] == k for t in turns) for k in ('next', 'skip', 'kill')}))
    report.table.append(f"night: ${store.gig_usd():.2f} renders, ${store.claude_usd():.2f} Claude estimate; "
                        f"{len(engine.calls('feed.cue'))} cues, {len(gos)} gos, {rig.cloud.syncs} syncs")


async def run_night(night: Night, root: Path) -> Report:
    rig = _Rig(night, root)
    await rig.engine.start()
    await rig.cloud.start()
    await rig.hub.start()
    report = Report(root=root)
    plan = _idea_plan(night.ideas)
    png = root / "photo.png"
    Image.new("RGB", (40, 30), (10, 200, 90)).save(png)
    try:
        await rig.boot()
        poster = asyncio.create_task(_post_ideas(rig, plan, png.read_bytes()))
        marks = await _operator(rig, plan)
        poster.cancel()
        # The wall keeps running while this is checked: send until the cloud has heard everything, then read it all
        # with no await in between.
        while rig.c.store.unsent():
            await rig.c.sync.once()
        _verify(rig, plan, marks, report)
    finally:
        await rig.c.stop()
        await rig.engine.stop()
        await rig.cloud.stop()
        await rig.hub.stop()
    return report


def run_cli(night: Night, keep: bool = False) -> int:
    root = Path(tempfile.mkdtemp(prefix="crowd-sim-"))
    try:
        report = asyncio.run(run_night(night, root))
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    print("\n" + "\n".join(report.table) + "\n")
    for name, ok, detail in report.checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    print(f"\n{'ALL PASS' if report.ok else 'FAILED'}: {sum(ok for _, ok, _ in report.checks)}/{len(report.checks)} checks"
          + (f"; files in {root}" if keep else ""))
    return 0 if report.ok else 1
