"""Old shows on disk: the hub's read paths for packs and scenes in the old words.

Not every reader goes through here: `stills.target_box` reads a layer's `select`
keys as given.

Packs and scenes written before the 2026-10 wording rename keep working forever
(`docs/reference/render-engine.md` §2.1/§2.2): a pack's `layers` are its
regions; a scene's `bindings` are its layers, a selector's `id` its `region` and
`tag` its `group`. Anything that writes a scene writes the new keys.
"""

from __future__ import annotations

# Mirror of the engine's read path (render-core/src/scene.rs + pack.rs serde aliases), the source of truth.
_OLD_SELECTOR_KEYS = {"id": "region", "tag": "group"}


def pack_regions(pack: dict) -> list[dict]:
    """A `pack.json`'s regions, under either spelling."""
    return pack["regions"] if "regions" in pack else pack.get("layers") or []


def _new_selector(layer: dict) -> dict:
    select = layer.get("select")
    if not isinstance(select, dict) or not _OLD_SELECTOR_KEYS.keys() & select.keys():
        return layer
    return {**layer, "select": {_OLD_SELECTOR_KEYS.get(k, k): v for k, v in select.items()}}


def normalize_scene(scene: dict) -> dict:
    """*scene* under the new keys only, key order kept (so a rewrite diffs small)."""
    out = {("layers" if key == "bindings" else key): value
           for key, value in scene.items() if key != "bindings" or "layers" not in scene}
    if "layers" in out:
        out["layers"] = [_new_selector(layer) for layer in out["layers"]]
    return out
