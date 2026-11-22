"""How agents hand the operator their work: `add_to_deck` and `file_effects`.

- **Decks** (show-room decision 13): an agent files clips and generators into
  any deck of the show's `decks.json`, or a new one; by default (the operator
  named none) a new `agent_<topic>` deck at the end of the tabs. Filing is
  append-only delivery, not curation: it never removes, reorders, re-files or
  renames anything, never switches `active`, never plays. Each filed slot is
  marked `new: true` (the app shows a dot and counts them on the tab, and
  clears the mark the first time the operator plays the tile). The app
  re-reads the file every 2 s and writes it with a compare-and-swap on its
  mtime (`wzrd-app/src-tauri/src/decks.rs`), so the hub writes it the same
  way: read, append, write a temp file, rename it in only if the file is still
  the one read, else read again. A job id files that job's outputs when it
  finishes (a hub task; the job's `filing` field says what happened).
- **Rows are layers** (show-room D4, `deck_rows.py`): an item goes to the row of the layer
  that lights exactly its render's region (scene.json's layers, then the dormant rows the
  file keeps; among several, the one this deck already fills), else a new dormant row for that region; the same rule maps an old file's
  target-keyed rows before anything is appended, as the app does on read.
- **Agent groups**: `<effects library>/agent_groups.json`, which only the hub
  writes. The picker shows each group as its own section after the operator's
  groups (`state/effectLibrary.ts::agentGroups`); an effect the operator files
  in one of their own groups leaves the agent's section.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import deck_rows, identity, jobs, library, project, provenance
from ._log import _emit
from .server import tool

DECKS_FILE = "decks.json"
AGENT_PREFIX = "agent_"
CANVAS = deck_rows.CANVAS
UNASSIGNED = deck_rows.UNASSIGNED
AGENT_GROUPS_FILE = "agent_groups.json"
_GENERATOR = "effect:"
_JOB = "j_"
_POLL_S = 1.0
_lock = threading.Lock()
_waiters: set[asyncio.Task] = set()  # job filings in flight (a reference, so they aren't collected)


class _Changed(Exception):
    """The file moved under us between read and rename: read again."""


def _write_if_unchanged(path: Path, doc: dict, base_ns: Optional[int]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    now = path.stat().st_mtime_ns if path.exists() else None
    if now != base_ns:
        tmp.unlink(missing_ok=True)
        raise _Changed
    os.replace(tmp, path)


def _edit_json(path: Path, fresh: dict, edit) -> dict:
    """Read *path* (or *fresh*), apply *edit*, write it back with a CAS on mtime; three tries."""
    with _lock:
        for _ in range(3):
            base = path.stat().st_mtime_ns if path.exists() else None
            doc = json.loads(path.read_text()) if base is not None else json.loads(json.dumps(fresh))
            result = edit(doc)
            try:
                _write_if_unchanged(path, doc, base)
                return result
            except _Changed:
                continue
    raise ToolError(f"{path.name} kept changing while it was being written (the operator is editing it): try again")


def _targets() -> set[str]:
    return ({r["id"] for r in provenance.regions()} | {f"{deck_rows.GROUP_PREFIX}{g['id']}" for g in provenance.groups()}
            | {CANVAS, UNASSIGNED})


def _leg_layers(text: Optional[str]) -> list[dict]:
    """A scene's layers under the new keys (`compat`), [] for no or unreadable JSON."""
    from .compat import normalize_scene

    try:
        scene = json.loads(text) if text else {}
    except ValueError:
        return []
    layers = normalize_scene(scene).get("layers") if isinstance(scene, dict) else None
    return [b for b in layers or [] if isinstance(b, dict) and isinstance(b.get("id"), str)]


def _merge_legs(draft: list[dict], live: list[dict]) -> list[dict]:
    """Both legs' layers, the draft's order with the wall-only ones slotted in after the layer they
    follow on the wall (`state/decks.ts::mergeLegs`)."""
    out, ids, after = list(draft), {b["id"] for b in draft}, -1
    for b in live:
        if b["id"] in ids:
            after = next(i for i, x in enumerate(out) if x["id"] == b["id"])
            continue
        after += 1
        out.insert(after, b)
        ids.add(b["id"])
    return out


async def _legs(show_dir: Path) -> tuple[Optional[str], Optional[str]]:
    """(draft, wall) scene JSON: the engine's two legs when it plays this show (the app's view: the
    wall's layers a live fire made count too), else the draft on disk and no wall."""
    from .engine_tools import _client

    async def leg(name: str) -> dict:
        try:
            return await _client.request("scene.getState", {"leg": name}, timeout=3.0) or {}
        except Exception:  # noqa: BLE001 — no engine, a dropped one, or a leg it doesn't have
            return {}

    design = await leg("design")
    if design.get("scene_dir") and os.path.realpath(design["scene_dir"]) == os.path.realpath(show_dir):
        return design.get("json"), (await leg("live")).get("json")
    try:
        return await asyncio.to_thread((show_dir / "scene.json").read_text), None
    except OSError:
        return None, None


async def _scene_layers(show_dir: Path) -> list[dict]:
    """The layers a filing sees, as the app's `filingLayers` ({id, select, clips}). `clips`: it can
    play a clip (a chain, `videoClip`, a clip effect), as `deck_rows` files by."""
    draft, live = await _legs(show_dir)

    def flags() -> list[dict]:
        out = []
        for b in _merge_legs(_leg_layers(draft), _leg_layers(live)):
            effect = b.get("effect")
            clips = bool(b.get("stages")) or effect == "videoClip" or (isinstance(effect, str) and _needs_clip(effect))
            out.append({"id": b["id"], "select": b.get("select"), "clips": clips})
        return out

    return await asyncio.to_thread(flags)


def _row_keys(path: Path, layers: list[dict]) -> set[str]:
    """Every `layer:<id>` row a filing may name: the scene's layers and the rows decks.json keeps."""
    try:
        kept = json.loads(path.read_text()).get("layers") or {}
    except (OSError, ValueError):
        kept = {}
    return {deck_rows.layer_row(i) for i in [b["id"] for b in layers] + list(kept)}


def _effect_dir(name: str) -> Optional[Path]:
    """The effect's folder in the library; None for an id that isn't a plain effect name (it could reach
    a folder outside the library)."""
    from .stills import effects_library, is_effect_name

    return Path(effects_library()) / name if is_effect_name(name) else None


def _has_effect(name: str) -> bool:
    folder = _effect_dir(name)
    return folder is not None and (folder / "shader.wgsl").is_file()


def _needs_clip(name: str) -> bool:
    from .stills import needs_clip

    folder = _effect_dir(name)
    if folder is None:
        return False
    try:
        desc = json.loads((folder / "descriptor.json").read_text())
    except (OSError, ValueError):
        return False
    return needs_clip(desc.get("inputs") or [])


# -- which deck --------------------------------------------------------------------
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:32]


def _same(decks: list[dict], name: str) -> Optional[dict]:
    """The deck called *name*, ignoring case ("put them in moss" finds "Moss")."""
    return next((d for d in decks if str(d.get("name", "")).lower() == name.lower()), None)


def _topic_of(item: str) -> str:
    """A default topic when the agent gave none: the tool that made the first item."""
    if item.startswith(_GENERATOR):
        return "shaders"
    if item.startswith(_JOB):
        try:
            return jobs.get(item)["tool"]
        except ToolError:
            return "inbox"
    return (identity.read_tag(Path(item).expanduser()) or {}).get("tool") or "inbox"


def _deck_name(path: Path, deck: Optional[str], topic: Optional[str], first: str) -> str:
    """`deck` as the operator named it (an existing deck's own spelling), else `agent_<topic>`."""
    wanted = (deck or "").strip() or AGENT_PREFIX + (_slug(topic or "") or _slug(_topic_of(first)) or "inbox")
    try:
        found = _same(json.loads(path.read_text()).get("decks") or [], wanted)
    except (OSError, ValueError):
        found = None
    return found["name"] if found else wanted


# -- what goes in a slot -------------------------------------------------------------
async def _plan(items: list[str], row: Optional[str], targets: set[str]) -> tuple[list[tuple[str, dict]], list[dict]]:
    """Items (paths, effect:<id>) → (row, slot) pairs to file, plus what was skipped and why. Videos a
    deck can't play start a `make_playable` job; their slot points at the file it will write."""
    from .hub import _start_job
    from .media_tools import plan_import

    placed: list[tuple[int, str, dict]] = []  # (item index: a batch keeps its order, row, slot)
    skipped: list[dict] = []
    files: list[str] = []
    for n, item in enumerate(items):
        if item.startswith(_GENERATOR):
            name = item[len(_GENERATOR):]
            if not _has_effect(name):
                skipped.append({"item": item, "reason": f"no effect {name!r} in the effects library"})
            elif _needs_clip(name):
                skipped.append({"item": item, "reason": f"{name} is a clip effect (it needs a clip): only generators go in a deck"})
            else:
                slot = {"path": f"generator:{uuid.uuid4().hex[:8]}", "id": None, "fp": None, "generator": name}
                placed.append((n, row or CANVAS, slot))
        else:
            files.append(str(Path(item).expanduser().resolve()))
    order = {f: n for n, f in zip((n for n, i in enumerate(items) if not i.startswith(_GENERATOR)), files)}
    for entry in await asyncio.to_thread(plan_import, files) if files else []:
        if entry["action"] == "skip":
            skipped.append({"item": entry["source"], "reason": entry.get("reason") or "not a playable clip"})
            continue
        job = None
        if entry["action"] == "convert":
            job = entry.get("running") or (await _start_job(
                "make_playable", {"video": entry["source"], "codec": entry["codec"], "out": entry["clip"]})).get("job")
        clip = entry["clip"] or entry["source"]
        tag = await asyncio.to_thread(identity.read_tag, entry["source"]) or {}
        target = row or (tag.get("region") if tag.get("region") in targets else CANVAS)
        fp = await asyncio.to_thread(identity.fingerprint, clip) if Path(clip).is_file() else None
        slot = {"path": clip, "id": tag.get("id") if Path(clip).is_file() else None, "fp": fp}
        n = order.get(entry["source"], order.get(str(Path(entry["source"]).parent), len(items)))  # a folder's files
        placed.append((n, target, {**slot, **({"converting": job} if job else {})}))
    return [(r, slot) for _, r, slot in sorted(placed, key=lambda x: x[0])], skipped


def _file_into(path: Path, name: str, placed: list[tuple[str, dict]], layers: list[dict],
               targets: set[str]) -> tuple[list[dict], list[dict], bool]:
    """Append *placed* ((a target or a row key, slot) pairs) to deck *name* (made at the end of the tabs if
    missing), each slot after the last filled one of its row (a target → its layer's row, D4) and marked
    NEW; a path already in the deck, or a second card of one generator on a row, is skipped. Old
    target-keyed rows are mapped first. → (added, skipped, created)."""
    def row_of(doc: dict, rows: dict, target: str) -> str:
        if target == UNASSIGNED or deck_rows.row_layer(target) is not None:
            return target
        used = [k for k, slots in rows.items() if any(slots)]
        r = deck_rows.file_row(target, deck_rows.known_rows(doc, layers), sorted(targets), used)
        if "create" in r:
            doc.setdefault("layers", {})[r["create"]["layer"]] = {"select": r["create"]["select"]}
        return r["row"]

    def edit(doc: dict) -> tuple[list[dict], list[dict], bool]:
        deck_rows.normalize_rows(doc, layers, sorted(targets))
        decks = doc.setdefault("decks", [])
        mine = _same(decks, name)
        created = mine is None
        if created:
            mine = {"name": name, "rows": {UNASSIGNED: []}}
            decks.append(mine)
        rows = mine.setdefault("rows", {})
        where = {s["path"]: r for r, slots in rows.items() for s in slots if s}
        gens = {(r, s["generator"]) for r, slots in rows.items() for s in slots if s and s.get("generator")}
        added, skipped = [], []
        for target, slot in placed:
            r = row_of(doc, rows, target)
            item = f"{_GENERATOR}{slot['generator']}" if slot.get("generator") else slot["path"]
            if slot["path"] in where or (r, slot.get("generator")) in gens:
                skipped.append({"item": item, "reason": f"already in deck {mine['name']!r} (row {where.get(slot['path'], r)})"})
                continue
            line = rows.setdefault(r, [])
            at = max((i for i, s in enumerate(line) if s), default=-1) + 1  # existing columns never move
            stored = {**{k: v for k, v in slot.items() if k != "converting"}, "new": True}
            line[at:at + 1] = [stored]
            where[slot["path"]] = r
            if slot.get("generator"):
                gens.add((r, slot["generator"]))
            added.append({"item": item, "row": r, "slot": at, "path": slot["path"],
                          **({"converting": slot["converting"]} if slot.get("converting") else {})})
        return added, skipped, created

    fresh = {"schema": 1, "active": "Main", "decks": [{"name": "Main", "rows": {UNASSIGNED: []}}]}
    return _edit_json(path, fresh, edit)


def _signal(added: list[dict], placed: list[tuple[str, dict]]) -> None:
    ids = {s["path"]: s.get("id") for _, s in placed}
    for a in added:
        if ids.get(a["path"]):
            try:
                library.add_signal(ids[a["path"]], "deck_add")
            except Exception:  # noqa: BLE001 — a ranking signal, never worth failing the filing
                pass


async def _file(path: Path, name: str, items: list[str], row: Optional[str], targets: set[str]) -> dict:
    placed, skipped = await _plan(items, row, targets)
    layers = await _scene_layers(path.parent)
    added, dup, created = await asyncio.to_thread(_file_into, path, name, placed, layers, targets)
    await asyncio.to_thread(_signal, added, placed)
    return {"added": added, "skipped": skipped + dup, "created": created}


# -- job ids: filed when the job finishes ---------------------------------------------
def _job_media(outputs: list[str]) -> list[str]:
    """A finished job's outputs worth a slot: its videos, else its stills (a contact sheet beside a clip isn't)."""
    media = [p for p in outputs if Path(p).is_file() and identity.media_kind(p)]
    videos = [p for p in media if identity.media_kind(p) == "video"]
    return list(dict.fromkeys(videos or media))


def _set_filing(job: str, **filing) -> None:
    jobs.update(job, filing=library.dumps(filing))


async def _file_when_done(job: str, path: Path, name: str, row: Optional[str], targets: set[str]) -> None:
    base = {"deck": name, "row": row}
    try:
        cur = await asyncio.to_thread(jobs.get, job)
        while cur["status"] in jobs.ACTIVE:
            await asyncio.sleep(_POLL_S)
            cur = await asyncio.to_thread(jobs.get, job)
        if cur["status"] != "done":
            return _set_filing(job, **base, state="nothing", note=f"the job {cur['status']}: nothing filed")
        media = await asyncio.to_thread(_job_media, cur["outputs"])
        if not media:
            return _set_filing(job, **base, state="nothing", note="the job wrote no media file")
        out = await _file(path, name, media, row, targets)
        _set_filing(job, **base, state="filed", added=out["added"], **({"skipped": out["skipped"]} if out["skipped"] else {}))
    except Exception as exc:  # noqa: BLE001 — a background task: the job row is where the agent looks
        _emit(f"add_to_deck: filing {job} failed: {exc}")
        await asyncio.to_thread(_set_filing, job, **base, state="failed", note=str(exc))


def _watch(job: str, path: Path, name: str, row: Optional[str], targets: set[str]) -> None:
    task = asyncio.create_task(_file_when_done(job, path, name, row, targets), name=f"wzrd-file-{job}")
    _waiters.add(task)
    task.add_done_callback(_waiters.discard)


RESUME_WINDOW_S = 86400.0  # a filing older than this that a dead hub left waiting stays as it is


async def resume_filings() -> list[str]:
    """Hub start: the filings a previous hub left waiting (its watcher died with it) pick up again on
    their show: a job this hub re-adopted files when it finishes, one that finished meanwhile files
    now, a lost one says it filed nothing. Without this `jobs` reads "waiting" forever."""
    rows = await asyncio.to_thread(
        library.query, "SELECT id, pid, project, filing FROM jobs WHERE filing IS NOT NULL AND started>=?",
        (time.time() - RESUME_WINDOW_S,))
    resumed, watched = [], {t.get_name() for t in _waiters}
    for row in rows:
        f = library._loads(row["filing"], None) or {}
        if f"wzrd-file-{row['id']}" in watched:
            continue  # this hub already waits on it
        if f.get("state") != "waiting" or (row["pid"] != os.getpid() and jobs._alive(row["pid"])):
            continue  # filed already, or another live process (a --stdio server) runs the job
        show = f.get("show") or row["project"]
        if not show or not f.get("deck"):
            continue
        pin = project.call_project.set(show)  # the show the filing was asked on; the task keeps it
        try:
            targets = await asyncio.to_thread(_targets)
            _watch(row["id"], project.project_dir(show) / DECKS_FILE, f["deck"], f.get("row"), targets)
        finally:
            project.call_project.reset(pin)
        resumed.append(row["id"])
    if resumed:
        _emit(f"[hub] add_to_deck: resumed {len(resumed)} waiting filing(s): {', '.join(resumed)}")
    return resumed


@tool(title="Add to a deck", tags={"project"}, uses_show=True)
async def add_to_deck(items: list[str], deck: Optional[str] = None, topic: Optional[str] = None,
                      row: Optional[str] = None, ctx: Optional[Context] = None) -> dict:
    """Deliver clips, generators and running renders into a deck in the app, where the operator can play them: tiles appear within ~2 s while they play, marked NEW (a dot, and a count on the deck tab), no reload. Free.

    Which deck: the one the operator named (`deck`, existing → appended to, missing → made), else
    yours: `agent_<topic>` (topic="moss variations" → "agent_moss_variations"), made at the end of the
    tabs the first time and appended to by every later call with the same topic, so one batch is one
    deck. No deck and no topic: `agent_<the tool that made the first item>` (e.g. "agent_texture_flow").

    Delivery only: each item goes after the last filled slot of its row (the operator's columns never
    move); one already in that deck is skipped. You never remove, reorder or re-file slots, rename or
    delete decks, switch the deck the operator looks at, or play anything: they preview and fire.
    A video the engine can't play (mp4, webm…) gets a `make_playable` job and shows "converting" until
    its clip lands. A job id (a render started with wait=false) is filed when it finishes, its videos
    (else its stills); a failed or cancelled job files nothing, and `jobs(<id>)` shows its `filing`.

    Reply: `deck`, `created`, `added` ([{item, row ("layer:<id>" or "_unassigned"), slot, path, converting?}]), `waiting` ([{job, tool}]:
    filed when done), `skipped` ([{item, reason}]).

    Args:
        items: Absolute paths of clips (HAP/DXV .mov, a video to convert, a PNG/JPEG still), "effect:<id>" for a generator (an effect that makes its own picture), and/or job ids ("j_…") of renders still running.
        deck: A deck the operator named ("put them in Moss"), matched ignoring case. Omit to use your own agent_ deck.
        topic: A short name for your batch when no deck was named: becomes the deck "agent_<topic>". Reuse it to keep adding to the same deck.
        row: Where every item goes. A deck row is a layer: "layer:<layer id>" (a row the operator named, or `row` from studio_selection's deck pick), or a target, filed onto the row of the layer that lights exactly it (else a new row for it): a region id, "group:<id>", "_canvas" (Full frame: the whole frame, no mask); or "_unassigned" (filed, can't play). Omitted: each clip's own render region (its record's `region`), else "_canvas"; generators "_canvas".
    """
    if not items:
        raise ToolError("items is empty: give clip paths, effect:<id> or job ids")
    show_dir = project.project_dir(project.active_project())
    targets = await asyncio.to_thread(_targets)
    path = show_dir / DECKS_FILE
    if row is not None and row not in targets:
        keys = await asyncio.to_thread(_row_keys, path, await _scene_layers(show_dir))
        if row not in keys:
            raise ToolError(f"row {row!r} isn't a row of this show: {', '.join(sorted(targets | keys))}")
    if not path.exists() and ((show_dir / "generated").is_dir() or (show_dir / "clipgrid.json").is_file()):
        raise ToolError("this show has no decks.json yet: the app makes it (migrating the old clip grid) the "
                        "first time the operator opens its Clips tab")
    name = await asyncio.to_thread(_deck_name, path, deck, topic, items[0])
    now = [i for i in items if not i.startswith(_JOB)]
    later, skipped = [], []
    for job in dict.fromkeys(i for i in items if i.startswith(_JOB)):
        try:
            cur = await asyncio.to_thread(jobs.get, job)
        except ToolError:
            skipped.append({"item": job, "reason": "no such job"})
            continue
        if cur["status"] in jobs.ACTIVE:
            later.append({"job": job, "tool": cur["tool"]})
        elif cur["status"] == "done":
            now += await asyncio.to_thread(_job_media, cur["outputs"])
        else:
            skipped.append({"item": job, "reason": f"the job {cur['status']}: nothing to file"})
            await asyncio.to_thread(_set_filing, job, deck=name, row=row, state="nothing", note=f"the job {cur['status']}")
    out = await _file(path, name, now, row, targets)  # also makes the deck, so a batch still rendering has its tab
    for w in later:
        await asyncio.to_thread(_set_filing, w["job"], deck=name, row=row, show=project.active_show(), state="waiting")
        _watch(w["job"], path, name, row, targets)
    return {"deck": name, "created": out["created"], "added": out["added"], "waiting": later,
            "skipped": skipped + out["skipped"]}


def _operator_groups() -> dict[str, str]:
    """Effect id → the operator's own picker group it sits in (`library.json`)."""
    from .stills import effects_library

    try:
        doc = json.loads((Path(effects_library()) / "library.json").read_text())
    except (OSError, ValueError):
        return {}
    return {e: str(g.get("name")) for g in doc.get("groups") or [] if isinstance(g, dict) for e in g.get("effects") or []}


@tool(title="File effects in an agent group", tags={"engine"})
async def file_effects(group: str, effects: list[str], remove: bool = False,
                       ctx: Optional[Context] = None) -> dict:
    """File shaders under one of your own sections of the app's effect picker (Effects or Generators tab, by kind): it shows within ~2 s, no reload. Free.

    Your groups are separate from the operator's: you never rename, reorder or empty theirs. An effect sits in
    one of your groups at a time (filing it moves it). Once the operator drags it into one of their own groups
    it shows there, not in yours (`with_operator` in the reply). Effects in no group show under "New".

    Reply: `groups` (all your groups: [{name, effects}]), `with_operator` ({effect id: their group}).

    Args:
        group: The section's name, e.g. "Forest" (shown with an agent mark).
        effects: Effect ids (folder names in the effects library).
        remove: true = take these effects out of the group (an emptied group goes).
    """
    from .stills import effects_library

    group = group.strip()
    if not group:
        raise ToolError("group needs a name")
    missing = [e for e in effects if not _has_effect(e)]
    if missing and not remove:
        raise ToolError(f"no such effect in the effects library: {', '.join(missing)}")

    def edit(doc: dict) -> list[dict]:
        groups = [g for g in doc.setdefault("groups", []) if isinstance(g, dict)]
        for g in groups:
            g["effects"] = [e for e in g.get("effects") or [] if e not in effects]
        if not remove:
            g = next((g for g in groups if g.get("name") == group), None)
            if g is None:
                g = {"name": group, "effects": []}
                groups.append(g)
            g["effects"] += list(dict.fromkeys(effects))
        doc["groups"] = [g for g in groups if g["effects"]]
        doc["version"] = 1
        return doc["groups"]

    path = Path(effects_library()) / AGENT_GROUPS_FILE
    groups = await asyncio.to_thread(_edit_json, path, {"version": 1, "groups": []}, edit)
    theirs = await asyncio.to_thread(_operator_groups)
    return {"groups": groups, "with_operator": {e: theirs[e] for e in effects if e in theirs}}
