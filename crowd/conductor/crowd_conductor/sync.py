"""The ~2 s cloud call (D11): one idempotent POST both ways, doubling as a heartbeat.

The Conductor only ever calls out. A failed call marks the cloud offline and nothing else stops: the wall, the Makers
and the Console keep running on `gig.sqlite`. No cursor: the cloud resends an idea until it hears a state back, so a
lost response can't lose one, and we resend our changes until a POST has succeeded with them in it.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import tempfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from PIL import Image, ImageOps

from . import notes, wall
from .clock import log
from .hub import HubDown

if TYPE_CHECKING:
    from .conductor import Conductor

SYNC_EVERY_S = 2.0
MAX_IMAGE_BYTES = 25 * 1024 * 1024  # the upload token caps at 10 MB; this is only a guard on the download
DEFAULT_MAKE_S = 300.0  # the ETA's making time before tonight has measured one
# The deployed phone page, for the dev scripts. The Conductor itself only ever reads CROWD_WEB_URL.
# Same value in crowd/web/scripts/deployment.mjs and the root Makefile — keep in step.
PRODUCTION_WEB_URL = "https://wzrd-crowd.vercel.app"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # an idea id becomes a folder name
# kv: ids the cloud said were withdrawn but never sent us; each goes out once as state `withdrawn`.
UNSEEN_WITHDRAWN = "unseen_withdrawn"


class CloudDown(Exception):
    pass


class CloudClient:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.http = httpx.AsyncClient(base_url=self.url, timeout=10.0,
                                      headers={"Authorization": f"Bearer {token}"})
        # A separate client without our bearer: images are fetched from public Blob URLs.
        self.images = httpx.AsyncClient(timeout=30.0, follow_redirects=True,
                                        transport=httpx.AsyncHTTPTransport(retries=2))

    async def _post(self, path: str, **kw: Any) -> dict:
        try:
            r = await self.http.post(path, **kw)
            r.raise_for_status()
            return r.json() if r.content else {}
        except (httpx.HTTPError, ValueError) as exc:
            raise CloudDown(f"{path}: {exc}") from exc

    async def sync(self, body: dict) -> dict:
        return await self._post("/api/conductor/sync", json=body)

    async def push_gig(self, body: dict) -> dict:
        return await self._post("/api/conductor/gig", json=body)

    async def purge(self, slug: str) -> dict:
        return await self._post("/api/conductor/purge", json={"gig": slug})

    async def upload_asset(self, slug: str, path: Path) -> str:
        """One image (a still, the region map). Returns its public URL."""
        reply = await self._post("/api/conductor/asset", data={"gig": slug},
                                 files={"file": (path.name, path.read_bytes())})
        return reply["url"]

    async def push_surface(self, slug: str, wall: Path, regions: list[dict]) -> None:
        """What a phone's wall needs: the clean photo, and each region's name and outline."""
        map_url = await self.upload_asset(slug, wall)
        await self.push_gig({"gig": slug, "regions": regions, "map_url": map_url})

    async def fetch_image(self, url: str) -> bytes:
        async with self.images.stream("GET", url) as r:
            r.raise_for_status()
            data = bytearray()
            async for chunk in r.aiter_bytes():
                data += chunk
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("image too large")
            return bytes(data)


def reencode_image(data: bytes, dest: Path) -> None:
    """Input files are untrusted: decode with Pillow and write a fresh PNG, which also drops any metadata."""
    with Image.open(io.BytesIO(data)) as source:
        source.load()
        image = ImageOps.exif_transpose(source)
        has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        image.convert("RGBA" if has_alpha else "RGB").save(dest, "PNG")


async def pull(cloud: CloudClient, slug: str, dest: Path) -> tuple[int, int, list[str]]:
    """Every drawing of a collect gig that `dest` doesn't hold yet. Returns (already here, new, failures).

    A drawing's folder appears only once its photo and words are both in it, so a cut connection leaves nothing
    half-done and the next pull tries again. A drawing withdrawn since the last pull moves to `_withdrawn/`.
    """
    have, new, failed = 0, 0, []
    dest.mkdir(parents=True, exist_ok=True)
    reply = await cloud.sync({"gig": slug})
    for id in map(str, reply["withdrawn"]):
        if _SAFE_ID.match(id) and (dest / id).is_dir():
            (dest / "_withdrawn").mkdir(exist_ok=True)
            (dest / id).rename(dest / "_withdrawn" / id)
    for idea in reply["new_ideas"]:
        id = str(idea["id"])
        if not _SAFE_ID.match(id):
            continue
        if (dest / id).is_dir():
            have += 1
            continue
        part = dest / f".{id}.part"
        try:
            data = await cloud.fetch_image(idea["images"][0])
            part.mkdir(exist_ok=True)
            with Image.open(io.BytesIO(data)) as source:  # untrusted: a fresh file, without its metadata
                ImageOps.exif_transpose(source).convert("RGB").save(part / "photo.jpg", quality=95)
        except Exception as exc:  # noqa: BLE001 - one bad photo must not stop the others
            failed.append(f"{id} ({idea['nickname']}): {exc!r}")
            continue
        (part / "idea.json").write_text(json.dumps(
            {"id": id, "name": idea["nickname"], "words": idea["prompt"], "sent_at": idea["created_at"],
             "image_url": idea["images"][0]}, indent=2, ensure_ascii=False))
        part.rename(dest / id)
        new += 1
    return have, new, failed


async def push_lights(cloud: CloudClient, slug: str, folder: Path) -> int:
    """Shows the web's drawings page what was read off each photo: every `<id>/scan.light.png` that is new or changed, or
    whose status (`_status.json`, written by `scripts/drawings.py status`) changed. The status rides in the file name."""
    sent_file = folder / "_lights.json"
    sent, count = json.loads(sent_file.read_text()) if sent_file.exists() else {}, 0
    status_file = folder / "_status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    for scan in sorted(folder.glob("*/scan.light.png")):
        id = scan.parent.name
        tag = f"_{status[id]}" if id in status else ""
        digest = hashlib.sha256(scan.read_bytes()).hexdigest() + tag
        if not _SAFE_ID.match(id) or sent.get(id) == digest:
            continue
        with tempfile.TemporaryDirectory() as tmp, Image.open(scan) as image:
            image.save(small := Path(tmp) / f"light_{id}{tag}.webp", quality=90)  # twin: LIGHT in web/src/lib/admin.ts
            await cloud.upload_asset(slug, small)
        sent[id] = digest
        sent_file.write_text(json.dumps(sent))
        count += 1
    return count


def _epoch(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(str(value)).timestamp()


def iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_snapshot(*, now: float, ideas: Iterable[dict], pieces: Sequence[dict], on_wall: str | None,
                   replay: bool, time_left: float | None, ready_order: Sequence[str], fair_order: Sequence[str],
                   next_id: str | None, turn_len, make_s: float, makers: int, last_call: bool,
                   lang: str | None = None) -> dict:
    """What phones see: `wall` + `tickets` (D2, D11). Pure. Times are absolute so a phone counts down locally.

    ETA = time left on this turn + the turns ahead + making time from tonight's average. Before the first piece
    is on the wall there's no clock to count from, so times are null.
    """
    ideas_by_id = {i["id"]: i for i in ideas}
    stills = {p["idea"]: p["stills"] for p in pieces}
    tickets: dict[str, dict] = {}
    for idea in ideas_by_id.values():
        tickets[idea["id"]] = {"state": idea["state"], "place": None, "eta_at": None, "starts_at": None,
                               "note": notes.for_phone(idea["note"], lang), "stills": stills.get(idea["id"], [])}

    def brief(id: str, starts_at: float | None) -> dict:
        idea = ideas_by_id[id]
        return {"id": id, "title": idea["title"], "nickname": idea["nickname"], "starts_at": iso(starts_at)}

    clock = now + time_left if time_left is not None else None
    now_block = None
    if on_wall and on_wall in ideas_by_id:
        idea = ideas_by_id[on_wall]
        now_block = {"id": on_wall, "title": idea["title"], "nickname": idea["nickname"], "replay": replay,
                     "ends_at": iso(clock)}
    place = 0
    upcoming: list[dict] = []
    # Ready pieces play in order, each after the one before.
    for id in ready_order:
        place += 1
        tickets[id] |= {"place": place, "starts_at": iso(clock), "eta_at": iso(clock)}
        upcoming.append(brief(id, clock))
        clock = clock + turn_len(id) if clock is not None else None
    # A piece being made starts when it's made or when the queue reaches it, whichever is later.
    making = sorted((i for i in ideas_by_id.values() if i["state"] == "making"), key=lambda i: i["started_seq"] or 0)
    for idea in making:
        place += 1
        eta = max(clock, now + make_s) if clock is not None else None
        tickets[idea["id"]] |= {"place": place, "eta_at": iso(eta)}
        clock = eta + turn_len(None) if eta is not None else None
    # Waiting ideas: `makers` at a time, so each takes its share of a making time unless turns are slower.
    for id in fair_order:
        place += 1
        eta = clock + max(0.0, make_s / max(1, makers) - turn_len(None)) if clock is not None else None
        tickets[id] |= {"place": place, "eta_at": iso(eta)}
        clock = eta + turn_len(None) if eta is not None else None
    if not upcoming and next_id and next_id != on_wall and next_id in ideas_by_id:
        upcoming.append(brief(next_id, now + time_left if time_left is not None else None))
    snapshot: dict[str, Any] = {"wall": {"now": now_block, "next": upcoming}, "tickets": tickets}
    if last_call:
        snapshot["last_call"] = True
    return snapshot


class Sync:
    def __init__(self, c: Conductor) -> None:
        self.c = c
        self.ok = False
        self.last_ok_at: float | None = None
        self.last_error: str | None = None

    async def run(self) -> None:
        for idea in self.c.store.ideas(("waiting",)):  # a download the last process didn't finish
            if idea["inbox"] is None:
                self.c.spawn(self.download(idea))
        while True:
            # Apart, so a show whose pack breaks the kit build can't also cut the phones off.
            try:
                await self.c.check_hub()
            except Exception as exc:  # noqa: BLE001 - the loop outlives anything
                log.exception("hub check failed")
                self.c.events.emit("hub_check_error", error=repr(exc))
            try:
                await self.once()
            except Exception as exc:  # noqa: BLE001 - the loop outlives anything
                log.exception("sync failed")
                self.c.events.emit("sync_error", error=repr(exc))
            await self.c.clock.sleep(SYNC_EVERY_S)

    def snapshot(self, now: float) -> dict:
        c = self.c
        sched = c.scheduler
        pieces = c.store.wall_pieces()
        views = sched.pieces()
        on = sched.on_wall()
        turn = c.store.open_turn()
        return build_snapshot(
            now=now, ideas=c.store.ideas(), pieces=pieces, on_wall=on, replay=bool(turn and turn["kind"] == "replay"),
            time_left=sched.time_left(), ready_order=wall.unplayed_order(views, sched.play_next()),
            fair_order=c.dispatcher.fair_order(), next_id=sched.next_id(), turn_len=sched.turn_len,
            make_s=c.store.mean_make_s() or DEFAULT_MAKE_S, makers=c.settings.current().makers,
            last_call=c.store.gig_usd() >= float(c.settings.current().budget["gig_usd"]), lang=c.gig.public.get("lang"))

    async def once(self) -> None:
        c = self.c
        if c.cloud is None:
            return
        await c.push_surface()
        store = c.store
        unsent = store.unsent()
        unseen = store.get(UNSEEN_WITHDRAWN, [])
        body: dict[str, Any] = {
            "gig": c.gig.slug,
            "updates": [{k: u[k] for k in ("id", "state", "note", "stills", "title")} for u in unsent]
                       + [{"id": id, "state": "withdrawn", "note": None, "stills": [], "title": None} for id in unseen],
            "snapshot": self.snapshot(c.clock.now()),
        }
        pending_state = store.get("pending_gig_state")
        pending_banned = store.get("pending_banned", False)
        if pending_state:
            body["gig_state"] = pending_state
        if pending_banned:
            body["banned"] = store.get("banned", [])
        try:
            reply = await c.cloud.sync(body)
        except CloudDown as exc:
            why = str(exc).splitlines()[0]
            if self.ok or self.last_error is None:
                c.events.emit("cloud_offline", why=why)
            self.ok, self.last_error = False, why
            return
        if not self.ok:
            c.events.emit("cloud_online")
        self.ok, self.last_error, self.last_ok_at = True, None, c.clock.now()
        store.mark_sent({u["id"]: u["rev"] for u in unsent})
        if unseen:
            store.set(UNSEEN_WITHDRAWN, [id for id in store.get(UNSEEN_WITHDRAWN, []) if id not in unseen])
        if store.get("pending_gig_state") == pending_state:
            store.delete("pending_gig_state")
        if pending_banned and store.get("banned", []) == body["banned"]:
            store.set("pending_banned", False)
        await self._apply(reply)

    async def _apply(self, reply: dict) -> None:
        c = self.c
        for raw in reply.get("new_ideas") or []:
            self._new_idea(raw)
        for id in reply.get("withdrawn") or []:
            await c.withdraw(id)
        state = (reply.get("gig") or {}).get("state")
        if state and not c.store.get("pending_gig_state"):
            await c.adopt_gig_state(state)

    def _new_idea(self, raw: dict) -> None:
        c = self.c
        id = str(raw.get("id") or "")
        if not _SAFE_ID.match(id):
            log.warning("ignoring an idea with a bad id: %r", id[:80])
            return
        images = [str(u) for u in raw.get("images") or []]
        added = c.store.add_idea(id, str(raw.get("device") or "?"), raw.get("nickname"), str(raw.get("prompt") or ""),
                                 images, _epoch(raw.get("created_at", c.clock.now())))
        if not added:
            return
        c.events.emit("idea", id=id, device=raw.get("device"))
        if raw.get("device") in c.store.get("banned", []):
            c.store.transition(id, "failed", note=notes.REMOVED)
            return
        if images:
            c.spawn(self.download(c.store.idea(id)))

    async def download(self, idea: dict) -> None:
        """Bring an idea's images to `inbox/`. A failed image fails this idea and tells the person; nothing else."""
        c = self.c
        folder = c.paths.inbox(idea["id"])
        folder.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        try:
            for n, url in enumerate(idea["images"]):
                data = await c.cloud.fetch_image(url)
                dest = folder / f"{n:02d}.png"
                await asyncio.to_thread(reencode_image, data, dest)
                paths.append(str(dest))
            if c.settings.current().drawings:
                await self.square_drawings(folder, paths)
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with this file, it's this idea's problem only
            c.events.emit("image_failed", id=idea["id"], why=repr(exc))
            current = c.store.idea(idea["id"])
            if current and current["state"] == "waiting":
                c.store.transition(idea["id"], "failed", error=repr(exc),
                                   note=notes.IMAGE_UNREADABLE)
            return
        c.store.set_inbox(idea["id"], paths)

    async def square_drawings(self, folder: Path, paths: list[str]) -> None:
        """Photos of the show's drawing sheets, squared onto its canvas beside them (`inbox/<n>_sheet.*.png`), and
        what came of each in `inbox/sheets.json` for the Maker's first prompt. Never fails the idea: a photo that
        isn't a sheet, or a hub that doesn't answer, leaves the plain photo."""
        c = self.c
        show = c.settings.current().show
        out: dict[str, dict] = {}
        for path in paths:
            try:
                res = await c.hub.rectify_drawing(path, str(folder), None if show == "follow" else show)
            except HubDown as exc:
                res = {"error": f"not squared, the hub didn't answer ({exc})"}
            out[Path(path).name] = {k: res[k] for k in ("light", "strokes", "drawing", "fit", "warnings", "error")
                                    if k in res}
        (folder / "sheets.json").write_text(json.dumps(out, indent=2))
