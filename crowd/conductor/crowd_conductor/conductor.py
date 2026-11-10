"""One gig's running daemon: wires the parts, owns the loops, and holds the state and host methods the other parts use.

- **Console seam:** `Conductor.state()` is `GET /api/state`; `Conductor.actions.dispatch(verb, params)` is
  `POST /api/action/<verb>`. Add a check to preflight with `Conductor.preflight_checks.append(async_fn)`.
- **Maker seam:** a Maker's reports come in through the "MakerHost" methods below, and `store.set_layer`,
  `store.open_run_by_token` hold the draft and the token. `maker_tools.py` mounts at `/mcp/<token>` (see `app.py`).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import archive, loops, wall
from .actions import GIG_START, Actions, scene_has_reader
from .clock import Clock, Events, log
from .dispatcher import Dispatcher, Maker
from .engine import EngineClient, EngineDown, EngineError
from .hub import HubClient, HubDown
from .ledger import Ledger
from .paths import GigPaths
from .scheduler import Scheduler
from .settings import Gig, Settings
from .store import WITHDRAWABLE, Store
from .surface import NoPack, SurfaceKit, build_kit, make_qr, surface_stamp
from .sync import UNSEEN_WITHDRAWN, CloudClient, CloudDown, Sync

ENGINE_URL = "ws://127.0.0.1:9123"
HUB_URL = "http://127.0.0.1:8787"
PORT = 8790
FOLLOW = "follow"  # gig.yaml `show: follow`: the gig runs on whichever show the app has open


class Conductor:
    def __init__(self, gig: Gig, paths: GigPaths, *, maker_factory: Callable[[Conductor], Maker],
                 engine_url: str = ENGINE_URL, hub_url: str = HUB_URL, cloud: CloudClient | None = None,
                 web_url: str | None = None, clock: Clock | None = None, port: int = PORT,
                 events: Events | None = None) -> None:
        paths.make()
        self.gig, self.paths = gig, paths
        self.clock = clock or Clock()
        self.events = events or Events(self.clock)
        self.store = Store(paths.db)
        self.settings = Settings(gig, self.store)
        self.cloud = cloud
        self.web_url = web_url
        self.hub = HubClient(hub_url)
        self.mcp_base = f"http://127.0.0.1:{port}/mcp"
        self.hub_ok = False
        self.show_ok: bool | None = None  # None: not known yet
        self.show_dir: str | None = None
        self.show_name: str | None = None  # the show the kit was built from
        self.kit: SurfaceKit | None = None
        self._surface_key: tuple | None = None  # (show dir, pack files) the kit was built from
        self.alerts: dict[str, str] = {}  # turn the Console red
        self.last_preflight: dict | None = None  # the Console shows the last run's results
        self._qr_for: str | None = None
        self.preflight_checks: list[Callable[[Conductor], Awaitable[dict]]] = [
            _check_active_show, _check_regions, _check_reader, _check_hub_cap, _check_web]
        self.scheduler = Scheduler(self)
        self.ledger = Ledger(self)
        self.sync = Sync(self)
        self.actions = Actions(self)
        self.engine = EngineClient(engine_url, self.clock, self.scheduler.engine_opened, self.scheduler.engine_feeds,
                                   self.scheduler.engine_closed)
        self.dispatcher = Dispatcher(self, maker_factory(self))
        self._tasks: list[asyncio.Task] = []
        self._background: set[asyncio.Task] = set()
        if self.store.get("night_started") is None:
            self.store.set("night_started", self.clock.now())

    # -- lifecycle --------------------------------------------------------------------------------------------------
    async def start(self) -> None:
        await self.check_hub()
        await self.dispatcher.reconcile()
        self._tasks = [asyncio.create_task(coro, name=name) for name, coro in (
            ("engine", self.engine.run()), ("scheduler", self.scheduler.run()), ("dispatcher", self.dispatcher.run()),
            ("sync", self.sync.run()), ("ledger", self.ledger.run()))]
        for piece in self.store.wall_pieces():  # pieces from before turns in loops, or a probe that failed
            if piece["loop_s"] is None:
                self.spawn(self.measure_loop(piece["idea"]))

    async def stop(self) -> None:
        """Stop the loops and any Makers, leaving the store exactly as a crash would."""
        tasks = [*self._tasks, *self.dispatcher.running_tasks(), *self._background]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.store.close()

    def spawn(self, coro: Coroutine) -> asyncio.Task:
        """Fire and forget, with a reference kept so the task isn't collected and `stop` can cancel it."""
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._settled)
        return task

    def _settled(self, task: asyncio.Task) -> None:
        """A spawned task's error would otherwise vanish (an archive, a loop measure, a job cancel): log it."""
        self._background.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.error("background task failed: %r", exc, exc_info=exc)
            self.events.emit("background_error", error=repr(exc))

    def night_started(self) -> float:
        return float(self.store.get("night_started"))

    # -- health -----------------------------------------------------------------------------------------------------
    def follows(self) -> bool:
        return self.settings.current().show == FOLLOW

    def show_label(self) -> str:
        """The gig's show for the Console: its name, or under `follow` the open one."""
        if self.follows():
            return f"{self.show_name} (follows the app)" if self.show_name else "whichever show the app has open"
        return self.settings.current().show

    async def check_hub(self) -> None:
        """Runs with every sync: is the hub up, and is the gig's show the one open in the app? Under `follow` any open
        show is right. Then the kit follows the show and its pack: a switched show, rebuilt regions, new labels or a
        re-cropped surface reach the Makers and the phones within a sync."""
        show = self.settings.current().show
        follow = show == FOLLOW
        active: dict = {}
        try:
            await self.hub.hello()
            active = await self.hub.project()
            name = active.get("project")
            hub_ok, show_ok = True, bool(name) if follow else name == show
        except HubDown:
            hub_ok, show_ok = False, self.show_ok
        if hub_ok != self.hub_ok:
            self.events.emit("hub_up" if hub_ok else "hub_down")
        if show_ok != self.show_ok:
            if show_ok is False:
                self.events.emit("wrong_show", active=active.get("project"), want=show)
                self.alerts["show"] = ("The app has no show open." if follow else
                                       f"The app has {active.get('project')} open; this gig runs on {show}.")
            elif show_ok:
                self.events.emit("right_show", show=active.get("project"))
                self.alerts.pop("show", None)
        self.hub_ok, self.show_ok = hub_ok, show_ok
        if not hub_ok:
            return
        if follow:
            if show_ok:
                await self.build_surface(info=active, only_if_changed=True)
        elif self.show_dir:  # a named show's folder doesn't move: no hub call per sync
            await self.build_surface(info={"project": show, "project_dir": self.show_dir}, only_if_changed=True)
        else:
            await self.build_surface(only_if_changed=True)

    async def build_surface(self, *, info: dict | None = None, only_if_changed: bool = False) -> None:
        """Build the kit from the show's pack. `only_if_changed`: skip it when neither the show nor its pack files
        changed since the last build (a stat per sync, no image work)."""
        show = self.settings.current().show
        key = None
        try:
            if info is None:
                info = await self.hub.project(None if show == FOLLOW else show)
            show_dir = info.get("project_dir")
            if not show_dir:
                return
            key = (show_dir, await asyncio.to_thread(surface_stamp, Path(show_dir)))
            if only_if_changed and key == self._surface_key:
                return
            self.kit = await asyncio.to_thread(build_kit, show_dir, self.paths.surface)
            new_show = show_dir != self.show_dir
            self.show_dir, self.show_name, self._surface_key = show_dir, info.get("project"), key
            if new_show:  # at start, or the app switched shows: every piece so far gets kept in it
                self.spawn(archive.archive_all(self))
            self.store.set("surface_pushed", False)
            self.alerts.pop("surface", None)
            self.events.emit("surface", show=self.show_name, regions=len(self.kit.regions),
                             unlabelled=len(self.kit.unlabelled))
        except HubDown:
            pass
        except (NoPack, OSError, KeyError, ValueError) as exc:
            self.kit, self._surface_key = None, key  # retried when the pack changes, or by "refresh surface"
            self.alerts["surface"] = f"No surface kit: {exc}"

    async def push_surface(self) -> None:
        """The public parts of the kit go to the web once; retried on each sync while the cloud is away."""
        if self.kit is None or self.cloud is None or self.store.get("surface_pushed", False):
            return
        try:
            await self.cloud.push_surface(self.gig.slug, Path(self.kit.wall_jpg), self.kit.phone_regions)
            self.store.set("surface_pushed", True)
        except (CloudDown, OSError, KeyError) as exc:
            log.info("surface not pushed yet: %s", exc)

    # -- gig state --------------------------------------------------------------------------------------------------
    def gig_state(self) -> str:
        return self.store.get("gig_state", GIG_START)

    async def adopt_gig_state(self, state: str) -> None:
        if state == self.gig_state():
            return
        self.store.set("gig_state", state)
        self.events.emit("gig_state", state=state)
        if state == "closed":
            for idea in self.store.ideas(("waiting",)):
                self.store.transition(idea["id"], "expired", note="The night ended before this one was made.")
            for idea in self.store.ideas(("making",)):
                if not self.dispatcher.has_run(idea["id"]):
                    self.store.transition(idea["id"], "expired", note="The night ended before this one was made.")

    async def withdraw(self, id: str) -> None:
        """The person withdrew: any state before `on_wall`. Too late after that: the piece keeps its state, and that
        state, already on its way to the cloud, is the answer (the web stops asking once an idea is past `ready`).
        An idea withdrawn before a sync brought it here is answered `withdrawn` all the same, or the web would ask
        all night."""
        idea = self.store.idea(id)
        if idea is None:
            unseen = self.store.get(UNSEEN_WITHDRAWN, [])
            if id not in unseen:
                self.store.set(UNSEEN_WITHDRAWN, [*unseen, id])
            return
        if idea["state"] not in WITHDRAWABLE:
            return
        self.store.transition(id, "withdrawn")
        self.dispatcher.stop(id)
        self.events.emit("withdrawn", id=id)
        await self.ledger.cancel_jobs(id)

    # -- overlay ----------------------------------------------------------------------------------------------------
    def overlay_settings(self) -> dict:
        return self.store.get("overlay") or dict(self.settings.current().qr)

    def qr_url(self) -> str | None:
        return f"{self.web_url.rstrip('/')}/g/{self.gig.slug}" if self.web_url else None

    def qr_image(self) -> Path | None:
        """The gig URL's code, written once per URL: the engine re-reads the file on every send, and a slider sends
        often, so it must never meet a half-written one."""
        url = self.qr_url()
        if not url:
            return None
        path = self.paths.surface / "qr.png"
        if self._qr_for != url:
            make_qr(url, path)
            self._qr_for = url
        return path

    def overlay_message(self) -> dict:
        overlay = self.overlay_settings()
        image = self.qr_image()
        message = {"on": bool(overlay["on"]) and image is not None, "x": overlay["x"], "y": overlay["y"],
                   "size": overlay["size"], "opacity": overlay["opacity"]}
        return message if image is None else {**message, "image": str(image)}

    # -- audio ------------------------------------------------------------------------------------------------------
    def audio_field(self) -> str:
        """The first prompt's `AUDIO:` line. With no server an `audio.*` driver reads 0 and a reactive piece sits still
        with no error, so Makers are told to drive with clocks."""
        return "live" if self.engine.audio_state == "fresh" else "none"

    # -- MakerHost: what a running Maker reports ----------------------------------------------------------------------
    def run_pid(self, run_id: int, pid: int) -> None:
        self.store.set_run(run_id, pid=pid)

    def run_init(self, run_id: int, ok: bool) -> None:
        self.store.set_run(run_id, init_ok=int(ok))

    def status(self, idea: str, note: str) -> None:
        """`crowd_status`: the line on the person's phone."""
        self.store.set_note(idea, note)

    def note_rate_limit(self, window: str, info: dict) -> None:
        """Latest `rate_limit_event` per window, for the Console's gauge."""
        self.store.set("rate_limits", {**self.store.get("rate_limits", {}), window: info})

    def alert(self, key: str, message: str) -> None:
        self.alerts[key] = message
        self.events.emit("alert", key=key, message=message)

    def submit_piece(self, idea: str, title: str, note: str, turn_s: float | None = None,
                     stills: list[str] | None = None) -> None:
        """The Gate passed: the piece joins the wall queue now. Stills go to the phones after, best-effort: a failed
        upload never blocks the wall (D8)."""
        self.store.submit_piece(idea, title, note, turn_s, self.clock.now())
        self.events.emit("ready", id=idea, title=title)
        self.spawn(self.measure_loop(idea))
        if stills:
            self.spawn(self._upload_stills(idea, stills))

    async def measure_loop(self, idea: str) -> None:
        """The piece's clip loop, for turns of whole loops. Until it's in, the piece's turn is plain seconds."""
        piece = self.store.piece(idea)
        if piece is None:
            return
        loop_s = await loops.piece_loop_s(piece["draft"]["layers"], Path(piece["dir"]))
        if loop_s is not None:
            self.store.set_loop(idea, loop_s)
            self.events.emit("loop", id=idea, seconds=loop_s)

    async def _upload_stills(self, idea: str, stills: list[str]) -> None:
        if self.cloud is None:
            return
        urls = []
        for path in stills:
            try:
                urls.append(await self.cloud.upload_asset(self.gig.slug, Path(path)))
            except (CloudDown, OSError, KeyError) as exc:
                log.info("still not uploaded: %s", exc)
        if urls:
            self.store.set_stills(idea, urls)

    # -- preflight --------------------------------------------------------------------------------------------------
    async def run_preflight(self) -> list[dict]:
        async def one(check: Callable[[Conductor], Awaitable[dict]]) -> dict:
            try:
                return await check(self)
            except Exception as exc:  # noqa: BLE001 - a broken check is a failed check
                return {"name": check.__name__, "ok": False, "detail": repr(exc), "fix": ""}

        out = list(await asyncio.gather(*(one(check) for check in self.preflight_checks)))
        self.last_preflight = {"at": self.clock.now(), "checks": out}
        return out

    # -- the Console's one read -------------------------------------------------------------------------------------
    def state(self) -> dict:
        store, sched, disp = self.store, self.scheduler, self.dispatcher
        now = self.clock.now()
        settings = self.settings.current()
        views = sched.pieces()
        on = sched.on_wall()
        turn = store.open_turn()
        ideas = store.ideas()
        by_id = {i["id"]: i for i in ideas}
        nth: dict[str, int] = {}  # which of this device's ideas it is, "Violet Moth (2nd)"
        seen: dict[str, int] = {}
        for idea in ideas:
            seen[idea["device"]] = nth[idea["id"]] = seen.get(idea["device"], 0) + 1

        def card(id: str) -> dict:
            idea, piece = by_id[id], store.piece(id) or {}
            return {"id": id, "title": idea["title"], "nickname": idea["nickname"], "prompt": idea["prompt"],
                    "images": idea["images"], "note": idea["note"], "state": idea["state"], "device": idea["device"],
                    "nth": nth[id], "seq": idea["started_seq"], "inputs": self._media_urls(idea["inbox"] or []),
                    "stills": piece.get("stills", []), "still_urls": self._still_urls(id),
                    "replays": piece.get("replays", 0), "deprioritized": piece.get("deprioritized", False),
                    "active": not piece.get("removed", False), "turn_set_s": piece.get("operator_turn_s"),
                    "loop_s": piece.get("loop_s") or None, "loops_set": piece.get("operator_loops"),
                    "loops_auto": self._auto_loops(piece),
                    "usd": store.idea_usd(id)}

        def shelf(piece: dict) -> dict:
            """One piece in the library: its card, how often it played, and its turn length set and unset."""
            id = piece["idea"]
            return {**card(id), "plays": piece["replays"] + (piece["state"] != "ready"),
                    "turn_auto_s": wall.turn_length(piece["turn_s"], settings.turn_s, settings.turn_range_s),
                    "turn_len_s": sched.turn_len(id), "submitted_at": piece["submitted_at"],
                    "last_played_at": piece["last_played_at"]}

        next_id = sched.next_id()
        return {
            "gig": {"slug": self.gig.slug, "state": self.gig_state(), "show": self.show_label(), "url": self.qr_url()},
            "armed": sched.armed, "started": sched.started, "hold": sched.hold,
            "health": {"engine": self.engine.connected, "feeds": self.engine.feeds_ok, "hub": self.hub_ok,
                       "show_ok": self.show_ok, "cloud": self.sync.ok, "cloud_error": self.sync.last_error,
                       "last_sync_at": self.sync.last_ok_at, "has_cloud": self.cloud is not None,
                       "audio": self.engine.audio_state},
            "alerts": dict(self.alerts),
            "dispatcher_blocked": disp.blocked,
            "problems": self._problems(),
            "usage": self._usage(),
            "rate_limits": store.get("rate_limits", {}),
            "wall": {"now": card(on) if on else None, "replay": bool(turn and turn["kind"] == "replay"),
                     "time_left_s": sched.time_left(), "turn_s": sched.turn_len(on) if on else None,
                     "turn_note": sched.turn_note(),
                     "clock": self._turn_clock(on), "reading": sched.reading, "playing": sched.playing,
                     "cued": sched.cued, "first_piece_ready": sched.first_piece_ready(),
                     "next": card(next_id) if next_id else None, "killed_at": store.get("killed_at")},
            "up_next": [card(i) for i in wall.unplayed_order(views, sched.play_next())],
            "making": [{**row, **{k: v for k, v in card(row["id"]).items() if k not in row}} for row in disp.making()],
            "waiting": [card(i) for i in disp.fair_order()],
            "library": [shelf(p) for p in sorted(store.wall_pieces(), key=lambda p: -p["submitted_at"])
                        if p["state"] in wall.PLAYABLE],
            "settings": {**settings.raw, "overrides": self.settings.overrides()},
            "overlay": {**self.overlay_settings(), "error": sched.overlay_error,
                        "image": self._media_urls([self.paths.surface / "qr.png"]) if self.qr_url() else []},
            "preflight": self.last_preflight,
            "ledger": self.ledger.summary(),
            "surface": {"regions": self.kit.regions, "unlabelled": self.kit.unlabelled,
                        "map": self.kit.map_png, "map_url": self._media_urls([self.kit.map_png])} if self.kit else None,
            "events": list(self.events.recent)[-30:],
            "now": now,
        }

    # -- what `state()` works out so the page doesn't have to ---------------------------------------------------------
    def _auto_loops(self, piece: dict) -> int | None:
        """The loop count the normal rule gives a piece with a clip: whole loops nearest its target."""
        if not piece.get("loop_s"):
            return None
        s = self.settings.current()
        target = wall.target_length(piece["turn_s"], s.turn_s, s.turn_range_s, piece["operator_turn_s"])
        return wall.loops_for(target, piece["loop_s"])

    def _media_urls(self, paths: list[str | Path]) -> list[str]:
        """`/media/...` for files under this gig's folder that exist. Anything else isn't servable, so isn't listed."""
        root = self.paths.root.resolve()
        urls = []
        for path in paths:
            try:
                rel = Path(path).resolve().relative_to(root)
            except ValueError:
                continue
            if (root / rel).is_file():
                urls.append("/media/" + quote(rel.as_posix()))
        return urls

    def _still_urls(self, idea: str, limit: int = 6) -> list[str]:
        """A piece's stills on disk, newest last: a running Maker's previews show here before any upload."""
        folder = self.paths.piece(idea)
        found = sorted((p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                        and (p.parent.name == "stills" or p.name.startswith("still"))), key=lambda p: p.stat().st_mtime)
        return self._media_urls(found[-limit:])

    def _turn_clock(self, on: str | None) -> str | None:
        """Why the turn clock is or isn't moving (`wall.advance`)."""
        sched = self.scheduler
        if not on:
            return None
        if not self.engine.connected:
            return "engine_down"
        if not sched.armed:
            return "disarmed"
        if sched.hold:
            return "held"
        return "running" if sched.reading else "no_reader"

    def _problems(self) -> dict:
        """`red`: the Dispatcher is stopped by something the operator has to fix, or an alert is up. `notices`: it's
        stopped on purpose. Each says why and what to do about it."""
        red: list[dict] = []
        notices: list[str] = []
        blocked = self.dispatcher.blocked
        store = self.store
        show = "a show" if self.follows() else self.settings.current().show
        if blocked:
            if store.get("dispatcher_paused"):
                red.append({"why": f"Makers are stopped: {store.get('dispatcher_paused')}", "resume": True,
                            "fix": "Fix the cause, then resume."})
            elif blocked == "the gig is closed" or blocked.startswith("the night's budget"):
                notices.append(blocked)
            elif float(store.get("infra_until", 0.0)) > self.clock.now():
                red.append({"why": f"Makers are stopped: {blocked}", "until": store.get("infra_until"), "resume": True,
                            "fix": "Ideas keep their place and the wall replays. If Claude works again, resume; "
                                   "under a real limit the next Maker stops again on its own."})
            elif blocked == "waiting for the hub":
                red.append({"why": "Makers are stopped: the hub isn't answering.",
                            "fix": "Start the hub: its lamp in the app."})
            elif self.show_ok is False:
                red.append({"why": self.alerts.get("show") or f"Makers are stopped: {blocked}",
                            "fix": f"Open {show} in the app."})
            else:
                red.append({"why": f"Makers are stopped: {blocked}", "fix": "Run the show-setup wizard on the show."})
        for key, message in self.alerts.items():
            if key == "show" and self.show_ok is False and blocked:
                continue  # said above
            if key == "surface" and self.kit is None and blocked:
                continue
            red.append({"why": message, "fix": "Fix the cause, then resume." if key == "maker" else "",
                        "resume": key == "maker"})
        if self.engine.connected and not self.engine.feeds_ok:
            red.append({"why": "This engine has no feeds, so no piece can reach the wall.",
                        "fix": "Run a build of the app with feeds."})
        return {"red": red, "notices": notices}

    def _usage(self) -> list[dict]:
        """The Max windows, from each one's latest `rate_limit_event` (D5)."""
        out = []
        for window, info in self.store.get("rate_limits", {}).items():
            info = info if isinstance(info, dict) else {}
            utilization = info.get("utilization")
            out.append({"window": window, "utilization": utilization, "status": info.get("status"),
                        "resets_at": info.get("resetsAt", info.get("resets_at"))})
        return out


# -- the preflight checks that need only the Conductor; `preflight.py` holds keys, audio, claude, home GPU, benches -----
def _check(name: str, ok: bool, detail: str = "", fix: str = "") -> dict:
    return {"name": name, "ok": ok, "detail": detail, "fix": "" if ok else fix}


async def _check_active_show(c: Conductor) -> dict:
    await c.check_hub()
    return _check("active_show", c.show_ok is True, f"gig show: {c.show_label()}",
                  "Open a show in the app." if c.follows() else "Open the gig's show in the app.")


async def _check_regions(c: Conductor) -> dict:
    if c.kit is None:
        return _check("regions", False, "no pack", "Run the show-setup wizard on the gig's show.")
    names = ", ".join(c.kit.unlabelled)
    return _check("regions", not c.kit.unlabelled and bool(c.kit.regions),
                  f"{len(c.kit.regions)} regions" + (f"; unlabelled: {names}" if names else ""),
                  "Name the regions, then refresh the surface: labels are how people and Makers refer to the wall.")


async def _check_reader(c: Conductor) -> dict:
    try:
        state = await c.engine.call("scene.getState", {"leg": "live"})
    except (EngineDown, EngineError) as exc:
        return _check("reader", False, f"engine: {exc}", "Start the app.")
    live = scene_has_reader(json.loads(state["json"]))
    return _check("reader", live, "the live scene has the Crowd layer" if live else "the live scene has no Crowd layer",
                  "Go live step 1 (Add Crowd layer), then TAKE in the app.")


async def _check_hub_cap(c: Conductor) -> dict:
    budget = float(c.settings.current().budget["gig_usd"])
    try:
        spend = await c.hub.spend()
    except HubDown as exc:
        return _check("hub_cap", False, str(exc), "Start the hub (its lamp in the app).")
    return _check("hub_cap", float(spend["cap_usd"]) >= budget, f"cap ${spend['cap_usd']:.0f}, night ${budget:.0f}",
                  "Raise the hub's daily cap above the night's budget.")


async def _check_web(c: Conductor) -> dict:
    return _check("web", c.sync.ok, c.sync.last_error or ("" if c.cloud else "no CROWD_WEB_URL"),
                  "Check the venue internet and CROWD_WEB_URL + CROWD_CONDUCTOR_TOKEN.")


def from_env(gig: Gig, paths: GigPaths, maker_factory: Callable[[Conductor], Maker], **kw: Any) -> Conductor:
    """Production wiring. `CROWD_ENGINE_URL` / `CROWD_HUB_URL` move the local services; `CROWD_WEB_URL` +
    `CROWD_CONDUCTOR_TOKEN` name the cloud (without them the Conductor runs offline)."""
    web = os.environ.get("CROWD_WEB_URL")
    token = os.environ.get("CROWD_CONDUCTOR_TOKEN")
    cloud = CloudClient(web, token) if web and token else None
    return Conductor(gig, paths, maker_factory=maker_factory, engine_url=os.environ.get("CROWD_ENGINE_URL", ENGINE_URL),
                     hub_url=os.environ.get("CROWD_HUB_URL", HUB_URL), cloud=cloud, web_url=web, **kw)
