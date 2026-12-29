"""The VJ's tools: an agent playing the wall live, for a night with nobody at the desk.

They exist beside the authoring tools (`engine_tools.py`, the draft only) because a night is
another job: hours long, steered in a few words from a phone. So every reply is short, says
the state as it is now (an older one is never needed), and tiles go by name, never by path.
The acts run in the app through the operator's own actions (`desk.py`), which refuses them
while the AGENT switch is off. Craft: skill `vj-night`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import BaseModel, ConfigDict, Field

from . import deck_rows, desk, ear, library, project, stills, tile_measures
from .compat import normalize_scene
from .engine_tools import _brief, _by_section, _client, _dial_compact, _effect_labels, _labelled, _name_key, _role
from .server import tool

_LINES = 60  # tiles one read lists
_faded_at = 0.0  # when the last vj_play's crossfade is over
_MEASURE_S = 60.0  # how long one vj_measure call works
_EFFECTS = 12  # effects one search lists


# -- the show's tiles, by name -----------------------------------------------------
def _doc() -> tuple[Path, dict]:
    folder = project.project_dir(project.active_project())
    try:
        return folder, json.loads((folder / "decks.json").read_text())
    except (OSError, ValueError) as exc:
        raise ToolError(f"this show's decks can't be read: {exc}") from exc


def _pretty(name: str) -> str:
    return re.sub(r"[_\-]+", " ", name).strip().capitalize()


def _row_name(key: str, doc: dict) -> str:
    layer = deck_rows.row_layer(key)
    if layer is None:
        return "Unassigned"
    return ((doc.get("layers") or {}).get(layer) or {}).get("label") or _pretty(layer)


def _row_id(name: str, doc: dict) -> str:
    """The layer behind a row's name (as vj_status and vj_tiles write it), or its id."""
    rows = {k for d in doc.get("decks") or [] for k in d.get("rows") or {}} | {
        deck_rows.layer_row(i) for i in doc.get("layers") or {}}
    ids = {k: deck_rows.row_layer(k) for k in rows if deck_rows.row_layer(k)}
    hits = {i for k, i in ids.items() if i == name} or {
        i for k, i in ids.items() if _name_key(name) in (_name_key(i), _name_key(_row_name(k, doc)))}
    if len(hits) != 1:
        raise ToolError(f"{'several rows are' if hits else 'no row is'} called {name!r}; rows: "
                        + ", ".join(sorted(f"{_row_name(k, doc)} [{i}]" for k, i in ids.items())))
    return hits.pop()


def _tiles(deck: dict, labels: dict[str, str]) -> list[dict]:
    """The deck's filled slots in order, each {name, row, slot}; a name used twice counts on: "Smoke 2"."""
    out, used = [], {}
    for row, slots in (deck.get("rows") or {}).items():
        for slot in slots or []:
            if not slot:
                continue
            fx = slot.get("generator")
            base = (labels.get(fx) or _pretty(fx)) if fx else Path(slot["path"]).stem
            n = used[_name_key(base)] = used.get(_name_key(base), 0) + 1
            out.append({"name": base if n == 1 else f"{base} {n}", "row": row, "slot": slot})
    return out


def _deck(name: str, doc: dict) -> dict:
    decks = doc.get("decks") or []
    hit = next((d for d in decks if d.get("name") == name), None) or next(
        (d for d in decks if _name_key(str(d.get("name"))) == _name_key(name)), None)
    if not hit:
        raise ToolError(f"no deck {name!r}; decks: {', '.join(str(d.get('name')) for d in decks)}")
    return hit


def _find_tile(name: str, layer: str, deck: dict, labels: dict[str, str]) -> dict:
    """The deck's tile called *name*: on this row first, then on its other rows; exact, else the one that contains it."""
    tiles, key = _tiles(deck, labels), _name_key(name)
    mine = [t for t in tiles if t["row"] == deck_rows.layer_row(layer)]
    for pool in (mine, tiles):
        for fits in (lambda t: _name_key(t["name"]) == key, lambda t: key and key in _name_key(t["name"])):
            hits = [t for t in pool if fits(t)]
            if len(hits) == 1:
                return hits[0]["slot"]
            if hits:
                raise ToolError(f"{name!r} fits several tiles: {', '.join(t['name'] for t in hits)}")
    raise ToolError(f"no tile {name!r} in deck {deck['name']!r}; on that row: {', '.join(t['name'] for t in mine) or 'none'}")


def _everywhere(name: str) -> list[str]:
    """The slots of one tile (a clip, a generator) in every deck."""
    _, doc = _doc()
    labels, key = _effect_labels(), _name_key(name)
    found: dict[str, tuple[str, set[str]]] = {}  # the clip or generator → (its name, its slots)
    for d in doc.get("decks") or []:
        for t in _tiles(d, labels):
            slot = t["slot"]
            base = re.sub(r" \d+$", "", t["name"]) if slot.get("generator") else Path(slot["path"]).stem
            found.setdefault(slot.get("generator") or slot["path"], (base, set()))[1].add(slot["path"])
    exact = [x for x in found.values() if _name_key(x[0]) == key]
    hits = exact or [x for x in found.values() if key and key in _name_key(x[0])]
    if len(hits) != 1:
        raise ToolError(f"{name!r} fits {'several tiles: ' + ', '.join(x[0] for x in hits[:12]) if hits else 'no tile in any deck'}")
    return sorted(hits[0][1])


def _facts(tiles: list[dict], show: Path) -> None:
    """Adds `about` (what was measured, what it looks like, what the operator said of it) and `thumb` to each tile."""
    paths = [t["slot"]["path"] for t in tiles if not t["slot"].get("generator")]
    known: dict[str, dict] = {}
    measures = tile_measures.load(show)
    if paths:
        marks = ",".join("?" * len(paths))
        known = {r["path"]: library._item(r) for r in library.query(f"{library._ITEM_SQL} WHERE f.path IN ({marks})", paths)}
    for t in tiles:
        slot, fx = t["slot"], t["slot"].get("generator")
        facts: list[str] = []
        if fx:
            try:
                facts.append(_brief({**stills.library_descriptor(fx, ""), "name": fx}))
            except (OSError, ValueError):
                facts.append("its shader is missing")
            preview = Path(stills.effects_library()) / fx / "preview.jpg"
            t["thumb"] = str(preview) if preview.is_file() else None
        else:
            item = known.get(slot["path"], {})
            if item.get("duration_s"):
                facts.append(f"{item['duration_s']:.0f}s")
            if item.get("score") is not None:
                facts.append(f"score {item['score']}")
            facts += [", ".join([*item.get("tags", []), *item.get("agent_tags", [])]), item.get("notes") or ""]
            t["thumb"] = item.get("thumb")
        if (m := measures.get(tile_measures.key(slot) or "")) and "error" not in m:
            facts.insert(0, tile_measures.words(m))
        if beats := (slot.get("settings") or {}).get("beats"):
            facts.append(f"{beats:g} beats")
        if (slot.get("auto") or {}).get("off"):
            facts.append("auto-play skips it")
        t["about"] = " · ".join(f for f in facts if f)


def _contact_sheet(tiles: list[dict], folder: Path) -> Optional[Image]:
    """The tiles' pictures, numbered as listed; None when none has one."""
    from PIL import Image as Pil, ImageDraw

    cols, w, h = 6, 160, 90
    sheet = Pil.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
    drawn = 0
    for n, t in enumerate(tiles):
        own = t["slot"].get("thumb")
        path = folder / ".wzrd" / "thumbs" / own if own else t.get("thumb")
        x, y = (n % cols) * w, (n // cols) * h
        try:
            with Pil.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((w, h))
                sheet.paste(im, (x + (w - im.width) // 2, y + (h - im.height) // 2))
            drawn += 1
        except (OSError, AttributeError, TypeError):
            pass  # no picture: its number still shows where it sits
        ImageDraw.Draw(sheet).text((x + 4, y + 3), str(n + 1), fill=(255, 220, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    if not drawn:
        return None
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    return Image(data=buf.getvalue(), format="jpeg")


# -- what the room sounds and looks like ----------------------------------------------
async def _owners() -> dict[str, str]:
    """Layer or stage id → "row: effect" on the wall, for the engine's per-dial telemetry."""
    try:
        scene = normalize_scene(json.loads((await _client.request("scene.getState", {"leg": "live"}))["json"]))
        _, doc = await asyncio.to_thread(_doc)
    except (ToolError, KeyError, ValueError):
        return {}
    out = {p.get("id"): f"master: {p.get('effect')}" for p in scene.get("post") or []}
    for b in scene.get("layers") or []:
        row = _row_name(deck_rows.layer_row(b["id"]), doc)
        out.update({s.get("id"): f"{row}: {s.get('effect')}" for s in [*(b.get("stages") or []), b]})
    return out


def _flashes(levels: list[tuple[float, float]], step: float = 0.1) -> int:
    """How often the light jumped up by *step* or more within a tenth of a second: a strobe, a kick
    or a white hit, whatever its tail. Slow swells don't count."""
    n, armed, peak, since = 0, True, 0.0, 0
    for k, (t, v) in enumerate(levels):
        if armed and v - min(x for u, x in levels[max(since, k - 12):k + 1] if t - u <= 0.1) >= step:
            n, armed, peak = n + 1, False, v
        elif not armed:
            peak = max(peak, v)
            if v <= peak - step / 2:
                armed, since = True, k
    return n


def _light_line(levels: list[tuple[float, float]]) -> str:
    if len(levels) < 10:
        return "light: not measured (an older app: rebuild it)"
    v = [math.sqrt(x) for _, x in levels]  # as the eye takes it
    took = levels[-1][0] - levels[0][0]
    n = _flashes([(t, math.sqrt(x)) for t, x in levels])
    return (f"light on the wall (0 black, 1 all white): mean {sum(v) / len(v):.2f}, from {min(v):.2f} to {max(v):.2f} · "
            + (f"{n} flash{'es' if n > 1 else ''} in {took:.1f}s ({n / took:.1f} a second)" if n else "no flashes"))


# -- tools ---------------------------------------------------------------------------
def _vj(title: str, **hints):
    return tool(title=title, tags={"vj"}, **hints)


@_vj("The wall now", read_only=True)
async def vj_status() -> str:
    """The whole wall as it is this second, in a few lines: every row (the tile it plays and for how long, opacity, effects with the dials that aren't at their default, auto-play), the masters and master effects, tempo, what the music does, problems, and your own last acts. Older replies are out of date the moment you read this: it is all you need after a break or a compaction. Works with the AGENT switch off too."""
    text, sound = await asyncio.gather(desk.ask("status", {}), ear.report())
    return f"{text}\n{sound}"


@_vj("Look at the wall", read_only=True)
async def vj_look(seconds: Annotated[float, Field(ge=0, le=8)] = 2.0) -> list:
    """See the wall: four frames over `seconds` in one small picture (with the building's photo mixed in, as the desk's stage shows it); the projected light alone, measured every frame, with the flashes counted (how you check "darker" and "less flashing"); and every dial a driver moves, with the lowest and highest value it had meanwhile next to the music's, so you see whether a binding does anything. 0 = one frame, no levels. Right after a vj_play it waits for the fade to end."""
    n = 1 if seconds == 0 else 12
    shots: list[bytes] = []
    moved: dict[tuple[str, str], list] = {}  # (layer or stage, dial) → [low, high, what drives it]
    heard: list[float] = []
    lit: list[tuple[float, float]] = []
    await asyncio.sleep(max(0.0, min(8.0, _faded_at - time.monotonic())))

    def tap(channel: str, frame: dict) -> None:
        if channel == "light":
            lit.append((time.monotonic(), frame.get("level") or 0))
            return
        if channel == "audio":
            heard.append(frame.get("band_low") or 0)
            return
        for r in (frame or {}).get("drivers", []):
            if str(r.get("source", "")).startswith("const("):
                continue
            v, key = r.get("value") or 0, (r.get("layer_id"), r.get("param_name"))
            low, high, _ = moved.get(key, (v, v, None))
            moved[key] = [min(low, v), max(high, v), r.get("source")]

    async with _client.listen("drivers", "audio", "light", on=tap):
        for i in range(n):
            began = time.monotonic()
            try:
                snap = await _client.request("preview.snapshot", {"width": 384, "wall": True})
            except ToolError as exc:
                raise ToolError(f"no picture from the engine: {exc}. vj_status still tells what plays.") from exc
            shots.append(base64.b64decode(snap["data_b64"]))
            if i < n - 1:
                await asyncio.sleep(max(0.0, seconds / (n - 1) - (time.monotonic() - began)))
    from PIL import Image as Pil

    picked = [Pil.open(io.BytesIO(shots[i])) for i in ([0] if n == 1 else [0, 4, 7, 11])]
    w, h = picked[0].size
    sheet = Pil.new("RGB", (w * min(2, len(picked)), h * -(-len(picked) // 2)))
    for i, im in enumerate(picked):
        sheet.paste(im, ((i % 2) * w, (i // 2) * h))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    text = _light_line(lit) if n > 1 else "one frame"
    if n > 1 and moved:
        owners = await _owners()
        text += (f"\ndriven dials, lowest to highest over these {seconds:g}s"
                 + (f" (the music's low band went {min(heard):.2f}–{max(heard):.2f})" if heard else "") + ":")
        for (owner, dial), (low, high, source) in list(moved.items())[:20]:
            text += f"\n  {owners.get(owner, owner)} {dial} {low:.2f}–{high:.2f} · {source}"
    return [text, Image(data=buf.getvalue(), format="jpeg")]


@_vj("The show's tiles", read_only=True, idempotent=True)
async def vj_tiles(deck: Optional[str] = None, find: Optional[str] = None, look: bool = False) -> Any:
    """What there is to play. No arguments: the decks, with how many tiles each row has. `deck`: its tiles by row, with what vj_measure found (flashing from steady to strobing, speed, light, colours), what each looks like and the operator's score (0–9) and notes. `find` ("steady dark red"): tiles in every deck (or in `deck`) matching any word. Down to three tiles or fewer, it also gives their files, for check_frames and view_media. `look` adds a contact sheet of their pictures, numbered as listed (about 1k tokens)."""
    def read() -> tuple[Path, dict, list[tuple[str, dict]], int]:
        folder, doc = _doc()
        labels = _effect_labels()
        decks = [_deck(deck, doc)] if deck else doc.get("decks") or []
        tiles = [(d["name"], t) for d in decks for t in _tiles(d, labels)]
        if not deck and not find:
            return folder, doc, tiles, len(tiles)
        words = [w for w in re.split(r"[\s,]+", (find or "").lower()) if w]
        if not words:
            _facts([t for _, t in tiles[:_LINES]], folder)
            return folder, doc, tiles[:_LINES], len(tiles)
        _facts([t for _, t in tiles], folder)
        def score(x: tuple[str, dict]) -> int:
            hay = f"{x[0]} {x[1]['name']} {x[1]['slot'].get('generator') or ''} {x[1]['about']}".lower()
            return sum(w in hay for w in words)
        hits = sorted((x for x in tiles if score(x)), key=lambda x: -score(x))
        return folder, doc, hits[:_LINES], len(hits)

    folder, doc, tiles, total = await asyncio.to_thread(read)
    if not deck and not find:
        counts: dict[str, dict[str, int]] = {}
        for name, t in tiles:
            row = _row_name(t["row"], doc)
            counts.setdefault(name, {})[row] = counts.get(name, {}).get(row, 0) + 1
        return "\n".join([f"{len(counts)} decks (row: tiles):"] + [
            f"  {name}: " + ", ".join(f"{r} {n}" for r, n in rows.items()) for name, rows in counts.items()])
    if not tiles:
        return f"nothing matches {find!r}" if find else f"deck {deck!r} is empty"
    lines, last = [f"{total} tiles" + (f", the first {len(tiles)}" if total > len(tiles) else "") + ":"], None
    for n, (name, t) in enumerate(tiles, 1):
        head = f"{_row_name(t['row'], doc)}" + ("" if deck else f" in {name}")
        if head != last:
            lines.append(f" {head}")
            last = head
        lines.append(f"  {n}. {t['name']}" + (f" — {t['about']}" if t["about"] else ""))
    if len(tiles) <= 3:  # down to a few: how the other tools (check_frames, view_media) call them
        lines += [f"  file of {n}: " + (f"effect:{t['slot']['generator']}" if t["slot"].get("generator") else t["slot"]["path"])
                  for n, (_, t) in enumerate(tiles, 1)]
    text = "\n".join(lines)
    sheet = await asyncio.to_thread(_contact_sheet, [t for _, t in tiles], folder) if look else None
    return [text, sheet] if sheet else text


@_vj("Measure the tiles", idempotent=True)
async def vj_measure(deck: Optional[str] = None) -> str:
    """Before doors: film every tile that isn't measured yet (or this deck's) and keep how it flashes, moves, how bright and what colour it is; vj_tiles then says it beside each name and finds by it. A clip takes about 1 s, a generator 10; it works for a minute per call and says how many are left: call again until none are. Only new or changed tiles cost anything. Heavy on the Mac, so not while people watch the wall."""
    def todo() -> tuple[Path, dict[str, dict], dict[str, dict], int]:
        folder, doc = _doc()
        decks = [_deck(deck, doc)] if deck else doc.get("decks") or []
        slots = {k: t["slot"] for d in decks for t in _tiles(d, {}) if (k := tile_measures.key(t["slot"]))}
        have = tile_measures.load(folder)
        return folder, have, {k: s for k, s in slots.items() if k not in have}, len(slots)

    folder, have, left, total = await asyncio.to_thread(todo)
    began, done = time.monotonic(), 0
    for key, slot in sorted(left.items(), key=lambda x: bool(x[1].get("generator"))):  # the quick ones first
        if time.monotonic() - began > _MEASURE_S:
            break
        try:
            have[key] = await _measure(slot)
        except (ToolError, OSError, ValueError, RuntimeError) as exc:
            have[key] = {"error": str(exc)[:200]}
        done += 1
        await asyncio.to_thread(tile_measures.save, folder, have)
    bad = [k.split("@")[0].split("/")[-1] for k in left if "error" in have.get(k, {})]
    rest = len(left) - done
    return (f"{total - rest} of {total} tiles measured" + (f", {rest} left: call again" if rest else "")
            + (f"; not measurable: {', '.join(bad)}" if bad else ""))


async def _measure(slot: dict) -> dict:
    import numpy as np
    from wzrd.check_frames import video_frames
    from .media_tools import _shader_film

    if fx := slot.get("generator"):
        dials = {k: v for k, v in (slot.get("params") or {}).items() if not k.startswith("@")}
        frames, fps, *_ = await _shader_film(f"effect:{fx}", [1.0, 5.0], 15, 160, None, dials, {})
        return await asyncio.to_thread(tile_measures.measure, frames, fps)

    def clip() -> dict:
        path = slot["path"]
        if Path(path).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            from PIL import Image as Pil
            with Pil.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((320, 320))
                return tile_measures.measure(np.asarray(im)[None], 1)
        return tile_measures.measure(*video_frames(path))
    return await asyncio.to_thread(clip)


@_vj("Effects for a row or the whole wall", read_only=True, idempotent=True)
async def vj_effects(find: Annotated[str, Field(description='Words for the look ("glitch lines", "colour", "blur"), a picker section, or one effect\'s id for its dials in full.')]) -> str:
    """Effects vj_fx can add: what each does to the picture under it and its dials, the best matches first, a line or two each. One id: every dial with its range, choices and default, and which one to put on the music. Generators aren't here: those are tiles."""
    catalog = (await _client.request("effect.describe", {})).get("effects", [])
    labels = await asyncio.to_thread(_effect_labels)
    one = next((e for e in catalog if _name_key(find) in (_name_key(e.get("name", "")), _name_key(labels.get(e.get("name"), "") or "-"))), None)
    if one:
        dials = [d for i in one.get("inputs", []) if (d := _dial_compact(i))]
        return "\n".join(x for x in [f"{_labelled(one['name'], labels)}: {_brief(one)}", one.get("description") or "",
                                     f"on the music: {one['audio']}" if one.get("audio") else "",
                                     "dials (min–max =default):", *(f"  {d}" for d in dials)] if x)
    words = [w for w in re.split(r"[\s,]+", find.lower()) if w]
    hits = []
    for section, effects in _by_section(catalog):
        for e in effects:
            if _role(e) == "generator":
                continue
            name = f"{e.get('name')} {labels.get(e.get('name'), '')}".lower()
            near, far = f"{_brief(e)} {section}".lower(), (e.get("description") or "").lower()
            if score := sum(3 if w in name else 2 if w in near else 1 if w in far else 0 for w in words):
                hits.append((score, e))
    if not hits:
        return f"no effect matches {find!r}; sections: " + ", ".join(name for name, _ in _by_section(catalog))
    hits.sort(key=lambda h: -h[0])
    lines = [f"{len(hits)} effects" + (f", the best {_EFFECTS}" if len(hits) > _EFFECTS else "") + " (one id = its dials in full):"]
    for _, e in hits[:_EFFECTS]:
        dials = [i["name"] for i in e.get("inputs", []) if _dial_compact(i) and not i["name"].startswith("map")]
        cost = e.get("cost_band")
        lines.append(f"  {_labelled(e['name'], labels)}: {_brief(e)} · {', '.join(dials)}"
                     + (f" · {cost}: heavy" if cost in ("orange", "red") else ""))
    return "\n".join(lines)


@_vj("Play tiles on the wall")
async def vj_play(
    deck: Annotated[str, Field(description="The deck the tiles come from.")],
    tiles: Annotated[dict[str, Optional[str]], Field(description='Row → tile name, null stops the row: {"Faces": "gold dust", "Windows": null}. Rows and tiles as vj_status and vj_tiles name them; part of a tile\'s name will do if only one fits. Rows you leave out play on.')],
    at: Annotated[Literal["now", "bar"], Field(description="bar: on the next bar line of the tempo that is set.")] = "now",
) -> str:
    """Play tiles on the wall, one per row, all together. Each row crossfades over the clip-fade master and keeps its effects; its auto-play goes on in this deck. The reply is those rows as they are now."""
    def plan() -> list[dict]:
        _, doc = _doc()
        d, labels = _deck(deck, doc), _effect_labels()
        rows = {_row_id(r, doc): t for r, t in tiles.items()}
        return [{"layer": i, "slot": _find_tile(t, i, d, labels) if t else None} for i, t in rows.items()], d["name"]
    if not tiles:
        raise ToolError("tiles is empty: name at least one row")
    plays, name = await asyncio.to_thread(plan)
    reply = await desk.ask("play", {"plays": plays, "deck": name, "at": at})
    global _faded_at
    _faded_at = time.monotonic() + ((_client.sticky.get("masters") or {}).get("clipFade") or 0) + 0.3
    return reply


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RowMix(_Strict):
    opacity: Optional[float] = Field(None, ge=0, le=1)
    auto: Optional[Literal["off", "next", "shuffle"]] = Field(None, description="Auto-play: the row steps through its deck row by itself, in order or shuffled.")
    deck: Optional[str] = Field(None, description="The deck auto-play steps through (default: the one shown on the desk; vj_play moves it along).")
    hold_s: Optional[float] = Field(None, ge=0, le=3600, description="Seconds each tile plays under auto-play; 0 = one loop of a clip, 8 bars of a generator.")


@_vj("Masters, faders, auto-play", idempotent=True)
async def vj_mix(
    brightness: Annotated[Optional[float], Field(ge=0, le=1.5, description="The whole wall's light; 1 = normal, 0 = blackout.")] = None,
    saturation: Annotated[Optional[float], Field(ge=0, le=2, description="1 = as made, 0 = white light.")] = None,
    speed: Annotated[Optional[float], Field(ge=0, le=5, description="Every animation's speed; 1 = normal.")] = None,
    audio: Annotated[Optional[float], Field(ge=0, le=1, description="How hard everything bound to audio reacts. At 0 nothing does.")] = None,
    clip_fade_s: Annotated[Optional[float], Field(ge=0, le=30, description="How long a tile takes to replace another.")] = None,
    bpm: Annotated[Optional[float], Field(ge=20, le=400, description="The tempo that clocks and beat-synced clips follow.")] = None,
    rows: Annotated[Optional[dict[str, RowMix]], Field(description='Row → {"opacity": 0.5} and/or its auto-play {"auto": "shuffle", "deck": "peak", "hold_s": 40}.')] = None,
    skip: Annotated[Optional[list[str]], Field(description="Tiles auto-play must leave out from now on, in every deck: the ones the operator hates.")] = None,
    unskip: Annotated[Optional[list[str]], Field(description="Tiles auto-play may pick again.")] = None,
    over_s: Annotated[float, Field(ge=0, le=600, description="Ride the faders there over this many seconds (masters and opacity); 0 = jump.")] = 3.0,
) -> str:
    """The mixer: the masters (the whole wall at once), each row's opacity and auto-play, the tempo. Set only what changes. Returns at once while a glide runs; the operator's hand on a fader ends its glide."""
    masters = {k: v for k, v in {"brightness": brightness, "saturation": saturation, "speed": speed, "audio": audio,
                                 "clip_fade_s": clip_fade_s, "bpm": bpm}.items() if v is not None}
    def plan() -> dict:
        if not rows:
            return {}
        _, doc = _doc()
        out = {}
        for name, r in rows.items():
            r = r if isinstance(r, RowMix) else RowMix(**r)
            row = r.model_dump(exclude_none=True)
            if r.deck:
                row["deck"] = _deck(r.deck, doc)["name"]
            out[_row_id(name, doc)] = row
        return out
    by_row = await asyncio.to_thread(plan)
    tiles = await asyncio.to_thread(lambda: [{"name": n, "paths": _everywhere(n), "off": off}
                                             for names, off in ((skip, True), (unskip, False)) for n in names or []])
    if not masters and not by_row and not tiles:
        raise ToolError("nothing to change: name a master, a row or a tile to skip")
    return await desk.ask("mix", {"masters": masters, "rows": by_row, "over_s": over_s, "skip": tiles})


@_vj("Effects and dials on the wall")
async def vj_fx(
    row: Annotated[str, Field(description='A row, or "master" for the whole wall.')],
    effect: Annotated[str, Field(description="The effect's id or the operator's name for it. Search with vj_effects.")],
    strength: Annotated[Optional[float], Field(ge=0, le=1, description="0 = bypassed, 1 = full. New effects go to 1 unless you say otherwise.")] = None,
    dials: Annotated[Optional[dict[str, Any]], Field(description='Dial → a number, a choice\'s name, "#rrggbb", null (default), or a driver that moves it: {"driver": "audio.onset", "band": "low", "decay": 0.2, "range": [0.2, 1]} (on each kick), {"driver": "audio.band", "band": "mid", "range": [0, 1]} (follows the level), {"driver": "clock.bars", "n": 4, "shape": "sine", "range": [0, 1]}.')] = None,
    remove: bool = False,
    over_s: Annotated[float, Field(ge=0, le=120, description="Ride strength and plain numbers there over this many seconds.")] = 1.0,
) -> str:
    """Add, change or remove one effect on a row or on the whole wall. An effect that isn't there yet is added at the end of the chain and fades in; one that is there is changed. Also sets the dials of the generator a row plays (name it as `effect`). Effects stay on the row when its tile changes. A heavy new shader is tested on the draft first, about a second."""
    if remove and (dials or strength is not None):
        raise ToolError("remove= takes the effect off: leave dials and strength out")
    def plan() -> str:
        return "master" if row.strip().lower() == "master" else _row_id(row, _doc()[1])
    return await desk.ask("fx", {"layer": await asyncio.to_thread(plan), "effect": effect, "strength": strength,
                                 "dials": dials or {}, "remove": remove, "over_s": over_s})


@_vj("Send the draft to the wall")
async def vj_draft(action: Literal["take", "clear"], at: Literal["now", "bar"] = "now") -> str:
    """The way to the wall for what the authoring tools (upsert_layer, set_params, remove_layer) build on the draft: `take` crossfades the wall to the whole draft, `clear` drops it back to what the wall plays. A new layer, another target, a blend mode: write it there, look (view_media("design")), then take."""
    return await desk.ask("draft", {"action": action, "at": at})
