"""Refresh the example show the repo ships (`library/shows/fey`) from a show folder.

The app opens that example on a first run (it copies it into the projects root;
`projects.rs::example_show`). The example is curated in a working copy,
`projects/fey-example` (`cp -R library/shows/fey projects/fey-example`, open it in
the app, edit: the app saves as you go), then exported back with this script.

It copies the show minus its media: the surface photo, the rectified crop,
regions, pack, depth, conditioning maps, the scene (the wall) and the design
draft (the cues), the session (masters, layer bypass/opacity, tile dials) and the
decks' generator tiles, each in its place. Clip tiles become empty slots; a clip bound in the scene stops
the export, since clips don't ship. Machine paths are scrubbed: `assets.json` pins become
show-relative, other paths into the show become `@show/…`, the home folder `~`
(JSON files and the media's embedded `wzrd` tags alike).

    uv run scripts/example_show.py                  # projects/fey-example -> library/shows/fey
    uv run scripts/example_show.py projects/fey     # re-cut it from another show
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from wzrd_mcp import identity

REPO = Path(__file__).resolve().parent.parent
DIRS = ("captures", "surfaces", "segmentation", "regions", "packs", "conditioning")
# The design draft is the operator's cues (restored into the design leg at
# boot). The rest of `.wzrd/` (setup-wizard drafts, rollback snapshots, probe
# verdicts) is rebuilt from the pins, the pack and the scene.
FILES = ("project.json", "scene.json", "alignment.json", "wall_model.json",
         "depth_tuning.json", "ui_layout.json", ".wzrd/design.scene.json")
SKIP_SUFFIXES = (".mov", ".mp4")  # the alignment clip: big, and remade by show setup
SESSION_DROP = ("gpuCostThresholds",)  # tuned to this machine's GPU


def scrubber(show: Path):
    """Paths into this show, or any show in the projects root (a copy's
    provenance still names the show it was cut from), -> `@show/`; home -> `~`."""
    into_show = re.compile(f"(?:{re.escape(str(show))}|{re.escape(str(REPO / 'projects'))}/[^/\"]+)/")
    home = str(Path.home())

    def scrub(text: str) -> str:
        return into_show.sub("@show/", text).replace(home, "~")
    return scrub


def clips_in(v) -> list[str]:
    """Every `"clip"` string in a scene-shaped document."""
    if isinstance(v, dict):
        return [c for k, x in v.items()
                for c in ([x] if k == "clip" and isinstance(x, str) else clips_in(x))]
    if isinstance(v, list):
        return [c for x in v for c in clips_in(x)]
    return []


def generator_tile(tile: dict | None) -> dict | None:
    """A generator tile without the clips it may take as inputs; None for the rest."""
    if not (tile and tile.get("generator")):
        return None
    params = {k: v for k, v in (tile.get("params") or {}).items()
              if not (isinstance(v, dict) and "clip" in v)}
    return {**tile, "params": params} if "params" in tile else tile


def generator_decks(doc: dict) -> dict:
    """Clips point at files the example doesn't ship: a clip tile becomes an empty
    slot, so every tile keeps its place in the grid (empty slots stay too; only
    trailing ones go), clip inputs are stripped, decks left without a generator go."""
    def row(tiles: list) -> list:
        out = [generator_tile(t) for t in tiles]
        while out and out[-1] is None:
            out.pop()
        return out

    kept = []
    for deck in doc.get("decks", []):
        rows = {k: row(tiles) for k, tiles in deck.get("rows", {}).items()}
        if any(t for tiles in rows.values() for t in tiles):
            kept.append({**deck, "rows": rows})
    names = [d["name"] for d in kept]
    active = doc.get("active") if doc.get("active") in names else (names[0] if names else None)
    return {**doc, "decks": kept, "active": active}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("show", nargs="?", default=str(REPO / "projects/fey-example"))
    ap.add_argument("--out", default=str(REPO / "library/shows/fey"))
    a = ap.parse_args()
    show, out = Path(a.show).resolve(), Path(a.out).resolve()
    if not (show / "scene.json").is_file():
        raise SystemExit(f"{show} is not a show (no scene.json)")
    clips = [c for f in ("scene.json", ".wzrd/design.scene.json") if (show / f).is_file()
             for c in clips_in(json.loads((show / f).read_text()))]
    if clips:
        raise SystemExit("clips don't ship with the example; unbind these first "
                         f"(clear the layer's clip in the app): {sorted(set(clips))}")
    scrub = scrubber(show)

    if out.exists():
        shutil.rmtree(out)
    for d in DIRS:
        if (show / d).is_dir():
            shutil.copytree(show / d, out / d, ignore=shutil.ignore_patterns(
                ".DS_Store", *(f"*{s}" for s in SKIP_SUFFIXES)))
    for f in FILES:
        if (show / f).is_file():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            (out / f).write_text(scrub((show / f).read_text()))

    session = json.loads((show / "session.json").read_text())
    for k in SESSION_DROP:
        session.pop(k, None)
    (out / "session.json").write_text(json.dumps(session, indent=2))

    decks = generator_decks(json.loads((show / "decks.json").read_text()))
    (out / "decks.json").write_text(json.dumps(decks, indent=2))

    maps = out / "conditioning/show_maps.json"
    if maps.is_file():
        doc = json.loads(maps.read_text())
        for rec in doc.get("maps", {}).values():
            rec.pop("from", None)  # provenance into generated/, which isn't shipped
        maps.write_text(json.dumps(doc, indent=2))

    # Embedded tags: scrub machine paths. Always rewrite, which also drops stale
    # tags a file may still carry behind its current one. This changes the file,
    # so fingerprints are taken after.
    for p in sorted(out.rglob("*")):
        tag = identity.read_tag(p) if p.is_file() and identity.media_kind(p) else None
        if tag:
            identity.write_tag(p, json.loads(scrub(json.dumps(tag))))

    assets = json.loads((show / "assets.json").read_text())
    pins = {}
    for name, entry in assets.get("assets", {}).items():
        try:
            rel = (show / entry["path"]).resolve().relative_to(show)  # a relative pin is relative to the show
        except ValueError:
            continue  # a file outside the show isn't shipped
        if (out / rel).is_file():
            pins[name] = {**entry, "path": str(rel), "fp": identity.fingerprint(out / rel)}
    (out / "assets.json").write_text(json.dumps({**assets, "assets": pins}, indent=2))

    home = str(Path.home()).encode()
    left = [str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()
            and (b"/Users/" in p.read_bytes() or home in p.read_bytes())]
    if left:
        raise SystemExit(f"machine paths left in: {left}")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {sum(1 for p in out.rglob('*') if p.is_file())} files, "
          f"{size / 1e6:.1f} MB, pins {sorted(pins)}, decks {[d['name'] for d in decks['decks']]}")


if __name__ == "__main__":
    main()
