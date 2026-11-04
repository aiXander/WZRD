"""Every crowd piece is kept in the show it was made on, so nothing good is lost (and it can be re-analysed later).

`<show>/crowd/<gig>/<MMDD-HHMM>-<title>-<id tail>/` holds:

- the piece folder as the Maker left it (keyframes, videos, clips, `stills/`), with `piece.json` rewritten from the
  stored draft: a plain scene file, clip paths relative to the folder, so `render-core --scene piece.json` plays it;
- `person/`: the images the person sent; `maker-log.jsonl`: the Maker's whole run log;
- `idea.json`: what was asked, by whom (nickname only), what came out, its runs and spend;
- `effects/<id>/`: each shader the Maker wrote, as a library effect folder (`descriptor.json` + `shader.wgsl`). Copy one
  into `~/WZRD/effects/` and it is in the operator's picker. Never done automatically: audience-made shaders don't
  enter the shared library unseen.

Files are hard-linked where the volume allows (no second copy of every clip), else copied. Archiving is idempotent and
re-run on every run end and at each start, so a crash or an older night still ends up here. Withdrawn ideas are left
out: the person took them back.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import unicodedata
from pathlib import Path

from .clock import log

SKIP_STATES = ("waiting", "making", "withdrawn")
ARCHIVE_DIR = "crowd"


def gig_archive(show_dir: str | Path, slug: str) -> Path:
    return Path(show_dir) / ARCHIVE_DIR / slug


def _words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()  # Château -> chateau
    return re.findall(r"[a-z0-9]+", plain.lower())


def folder_name(idea: dict) -> str:
    """Stable for an idea once it's archivable: its title is set at hand-in and never changes after."""
    when = time.strftime("%m%d-%H%M", time.localtime(idea["created_at"]))  # sorts past midnight
    slug = "-".join(_words(idea.get("title") or idea.get("prompt") or "")[:8])[:60].strip("-") or "untitled"
    return f"{when}-{slug}-{idea['id'][-4:].lower()}"


def effect_id(title: str, layer: str) -> str:
    """lowerCamel like the library's ids: `crowd` + title words + layer words."""
    words = [w for w in _words(title) if w not in ("the", "a", "an", "of")][:4] + _words(layer)
    return "crowd" + "".join(w.capitalize() for w in words)


def inline_effects(layers: list[dict]) -> list[tuple[str, dict]]:
    """(layer or stage id, inline effect) for every shader the Maker wrote."""
    out = []
    for layer in layers:
        for owner in [layer, *(layer.get("stages") or [])]:
            effect = owner.get("effect")
            if isinstance(effect, dict) and isinstance(effect.get("wgsl"), str):
                name = owner.get("id") or layer.get("id") or "layer"
                if owner is not layer and layer.get("id"):
                    name = f"{layer['id']}_{name}"
                out.append((name, effect))
    return out


def _put(src: Path, dst: Path) -> None:
    """Hard link, else copy; a file already in place unchanged is left alone."""
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        a, b = src.stat(), dst.stat()
        if a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime):
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _old_pack(path: Path) -> str:
    try:
        return json.loads(path.read_text()).get("pack") or ""
    except (OSError, ValueError):
        return ""


def archive_piece(dest: Path, record: dict, piece: dict | None, inbox: list[str], run_log: Path) -> Path:
    """Write one idea's archive folder (blocking file work: call it off the event loop). Returns the folder."""
    dest.mkdir(parents=True, exist_ok=True)
    layers: list[dict] = []
    if piece is not None:
        src = Path(piece["dir"])
        if src.is_dir():
            for path in src.rglob("*"):
                if path.is_file() and path.name != "piece.json":
                    _put(path, dest / path.relative_to(src))
        layers = piece["draft"].get("layers") or []
        if layers:
            pack = piece.get("pack") or _old_pack(src / "piece.json")
            (dest / "piece.json").write_text(json.dumps({"version": 1, "pack": pack, "layers": layers}, indent=1))
    for image in inbox:
        if Path(image).is_file():
            _put(Path(image), dest / "person" / Path(image).name)
    if run_log.is_file():
        shutil.copy2(run_log, dest / "maker-log.jsonl")  # a copy: a retry appends to the original
    exported = []
    for name, effect in inline_effects(layers):
        eid = effect_id(record.get("title") or "", name)
        folder = dest / "effects" / eid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "shader.wgsl").write_text(effect["wgsl"])
        descriptor = {"name": eid, "brief": f"Crowd piece “{record.get('title') or 'untitled'}”, layer {name}",
                      "description": f"Written by a crowd Maker at {record['gig']} for the idea: {record['prompt']}",
                      "inputs": effect.get("inputs") or []}
        for key in ("bounds", "memory"):
            if effect.get(key) is not None:
                descriptor[key] = effect[key]
        (folder / "descriptor.json").write_text(json.dumps(descriptor, indent=2))
        exported.append(eid)
    (dest / "idea.json").write_text(json.dumps({**record, "effects": exported}, indent=1))
    return dest


def collect(c, idea_id: str) -> tuple[Path, dict, dict | None, list[str], Path] | None:
    """What to archive for one idea, read from the store (on the event loop: the store is single-thread). None when
    the idea isn't archivable yet or there's no show to archive into."""
    idea = c.store.idea(idea_id)
    if idea is None or idea["state"] in SKIP_STATES or not c.show_dir:
        return None
    piece = c.store.piece(idea_id)
    if piece is not None and c.kit is not None:
        piece = {**piece, "pack": c.kit.pack_dir}
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) if t else None
    record = {
        "id": idea_id, "gig": c.gig.slug, "show": c.show_name, "state": idea["state"],
        "nickname": idea.get("nickname"), "prompt": idea.get("prompt"), "created": iso(idea["created_at"]),
        "title": idea.get("title"), "note": idea.get("note"), "error": idea.get("error"),
        "submitted": iso(piece["submitted_at"]) if piece else None, "turn_s": piece["turn_s"] if piece else None,
        "replays": piece["replays"] if piece else 0, "spend_usd": round(c.store.idea_usd(idea_id), 4),
        "runs": [{k: r[k] for k in ("attempt", "outcome", "claude_usd", "turns")} | {"started": iso(r["started"]),
                 "ended": iso(r["ended"])} for r in c.store.runs(idea_id)],
    }
    dest = gig_archive(c.show_dir, c.gig.slug) / folder_name(idea)
    return dest, record, piece, list(idea["inbox"] or []), c.paths.run_log(idea_id)


async def archive(c, idea_id: str) -> Path | None:
    job = collect(c, idea_id)
    if job is None:
        return None
    try:
        return await asyncio.to_thread(archive_piece, *job)
    except OSError as exc:  # a full disk or a moved show never stops the night
        log.warning("couldn't archive %s: %s", idea_id, exc)
        return None


async def archive_all(c) -> int:
    """Every archivable idea: at start (pieces from before a crash, or an older night) and when the show changes."""
    done = 0
    for idea in c.store.ideas():
        if idea["state"] not in SKIP_STATES and await archive(c, idea["id"]) is not None:
            done += 1
    return done
