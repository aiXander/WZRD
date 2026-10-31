# Groups + merged regions: one primitive, one clip across several regions

**Status: building (2026-10-31), agreed with Xander.** Replaces the 2026-10-26
spec (ad-hoc `id` lists are dropped: the UI can now make groups, so a named
group is the only multi-region primitive). Current engine contracts:
[render-engine.md](../reference/render-engine.md) §2.1 (selectors, clip
placement), §2.2 (pack, identity sidecar). UI: [operator-ui.md](../reference/operator-ui.md).

## Decisions

- **G1. Tags and groups merge into Group.** A region may be in many groups.
  Old data keeps working: a pack's `layers[].tags` fold into groups at load
  (tag `x` = group `x`, unioned with a pack group of that id); selector
  `{"tag": x}` parses as `{"group": x}`. Studio's media tags are a different
  thing and stay.
- **G2. Groups live in the pack folder, in `identity.json`**, never `pack.json`
  (a rebuild rewrites it). The engine stays the only writer
  (`identity.setGroups`). `build_layerpack` copies the show's current pack's
  groups into a new pack, dropping members that no longer exist (a rebuild
  otherwise lands in a fresh timestamped folder and loses them). Labels are not
  copied: the wizard's own new labels must win.
- **G3. Removing a group that came from the manifest needs a tombstone:**
  `setGroups {id: null}` stores `id: []` when the manifest (or a folded tag) has
  that id, so it stays gone; empty groups never reach `merged_groups`.
- **G4. `merge: true` on a selector** makes the layer one surface. Valid with
  `group` and `all`; a no-op on one member; `merge` + `pick` is a load error.
- **G5. One target string everywhere: `<region id>` or `group:<group id>`.**
  Region ids can't contain `:`. Used by `region=` on every generator, the render
  record's `region`, and the keys of `decks.json` `rows`. No deck migration.
- **G6. Deck rows = targets:** group rows first (one per group), then regions,
  then Unassigned. A click on a group row binds to a `{"group": id, "merge":
  true}` layer. **Rows are independent:** a group clip and a member's own clip
  can play at once and their light adds. Neither stops the other (stopping the
  whole group because one window got a clip would leave the others dark).
- **G7. A group's box:** the union of its members' placement boxes (`source_box`,
  else `bbox`, pack pixels), padded to the closest Nano Banana native aspect by
  the rule below. So every generator can target it, and a render fills it.
- **G8. Changing a group's members** moves its box; clips already rendered for it
  no longer line up. Accepted, not handled: re-render.

### Box rule (implemented twice; Rust and Python must agree)

```text
union (x0,y0,x1,y1) -> w = x1-x0, h = y1-y0
for each (aw, ah) in NANO_BANANA_SIZES, in the table's order:
    if w/h >= aw/ah: nw = w, nh = ceil(w*ah/aw)    else: nh = h, nw = ceil(h*aw/ah)
    padding = nw*nh - w*h; keep the first strictly smallest
box = [x0 - (nw-w)//2, y0 - (nh-h)//2, that x0 + nw, that y0 + nh]    // // = floor
```

Sizes, in order: 1024×1024, 848×1264, 1264×848, 896×1200, 1200×896, 928×1152,
1152×928, 768×1376, 1376×768, 1584×672 (`wzrd/utils.py::NANO_BANANA_SIZES`).
Shared test vectors, both languages assert them:

| union | box |
|---|---|
| `[100,100,300,200]` | `[100,94,300,206]` |
| `[0,0,1376,768]` | `[0,0,1376,768]` |
| `[10,20,110,520]` | `[-80,20,200,520]` |
| `[-40,50,900,130]` | `[-40,-109,900,290]` |
| `[200,200,333,333]` | `[200,200,333,333]` |

Compare `w/h >= aw/ah` in floating point (f64) in both languages.

## Lanes and contracts

**Engine (`render-core/`).** Landed: `merge` + the `tag` alias, tag folding,
tombstones, `pack.info` groups with `source_box`; `layers-heavy` bench covers a
merged binding. Contract in [render-engine.md](../reference/render-engine.md)
§2.1/§2.2. For the lanes below: `{"id": x, "merge": true}` is a load error, and a
scene still selecting a removed group fails to load (hence the UI's refusal).

**Hub (`wzrd_mcp/`, `wzrd/layerpack.py`).**
- `provenance.groups(name)` = merged view (manifest groups + folded tags + identity
  overlay, tombstones honoured), each with its G7 box.
- `region_meta` and `region_inputs` accept `group:<id>`: mask = union of member
  masks, shape = surface black outside that union, both cut to the box; cached
  files never have `:` in their name. `regions()` drops `tags`; `show_info` lists
  groups.
- `build_layerpack`: G2 copy. `wzrd.layerpack`: a tags file's `tags` come out as
  `groups`.
- `engine_tools.py`: selector schema gets `merge`, `_resolve_selector` handles it,
  no tag arm except the alias. One line in the live-engine skill ("several regions
  as one surface: a group + `merge: true`") and the region-animation skill (renders
  can target `group:<id>`).
- Tests in `test.py`.

**UI (`wzrd-app/src/`).**
- Prepare region list: a **Groups** section above the regions. ⇧-click regions (map
  or list) to build a set, then "Group N regions…" (`NamePrompt`) creates one. With
  a group row selected, ⇧-click toggles membership. Rename/delete from its context
  menu; both refuse while LIVE uses it, delete also refuses while a design layer
  does (toast names them), like effects. Rename rewrites design selectors via
  `commitSceneMutation` and deck row keys. Looks are not rewritten.
- Inspector "Lights up": Region | Group | All. Members: **Each separately | As one |
  One / 4 bars | One**; "As one" writes `merge: true` and clears `pick`, a pick mode
  clears `merge`. A `{tag}` selector reads as Group.
- Studio Render panel "Made for": groups + regions, sending the G5 string. Size and
  auto crops follow the group's box via the same paths regions use.
- Decks: G6. `clips.ts::bindClip/stopClip` take a target; on a group they find or
  create an image layer with exactly that group + merge. `rowFor` understands
  `group:`. INCOMING and Studio "+ Deck" file by the same string.
- `selectorCovers` / `targetLabel` handle merge ("· as one").

**Then: the wording rename** (separate pass, after all three land).
Engine half landed (`render-core/`, the shell crate, shipped effect shaders, perf scenarios; contract in
render-engine.md §2.1/§2.2/§2.3).

## Vocabulary (the target for the rename)

| Word | Means | Old names to retire |
|---|---|---|
| **Region** | one masked shape of the surface | pack "layer", `LayerEntry`, `pack.layers`, `layer_seed()` etc. in WGSL |
| **Group** | a named set of regions | tag |
| **Layer** | an instruction: target + effect + dials | binding, `scene.bindings`, `upsert_binding` |
| **Effect** | a card: shader + dials | unchanged; "shader" = only its code |
| **Clip** | a playable file | unchanged |
| **Deck** | a shelf of clips per target | unchanged |
| **Pack** | a show's regions on disk | "layer pack", `wzrd.layerpack`, `build_layerpack` |

Stays: wgpu's own `binding`/`BindGroup`; `layer_opacity` (it is the layer's fader).
Old files load forever via read aliases (`bindings`, pack `layers`, selector `id` →
`region`, WGSL `layer_*` accessors kept as prelude aliases); new writes use the new
words. RPC and tool names change outright: every client is in this repo.

### Rename contract (the lanes build against this, exactly)

The word "layer" flips meaning, so everywhere: rename pack-layer → region **first**,
then binding → layer, compiling between the two. Never a blind find/replace:
"layer" and "binding" both have unrelated meanings (`CALayer`, wgpu `binding:` /
`@binding` / `BindGroup` / `bind_group`, `bind_group_layout`, the mixer's
`layer_opacity`). The Studio library's media `tags` / `agent_tags` are unrelated too.

| Surface | Old | New | Old still read? |
|---|---|---|---|
| `scene.json`, looks, drafts, autosave | `bindings` | `layers` | yes, forever |
| selector | `id` | `region` | yes (`id` alias; `tag` stays an alias of `group`) |
| `pack.json` | `layers`, `layer_count` | `regions`, `region_count` | yes |
| `pack.info` reply | `layers`, `layer_count` | `regions`, `region_count` | no |
| RPC `param.set`, `effect.thumbnail` | `{binding}` | `{layer}` | no |
| telemetry `drivers` rows, `changes` entries | `binding` | `layer` | no |
| `changes` facets, `get_scene_context` facets | `bindings`, `layers` | `layers`, `regions` | no |
| WGSL prelude | `layer_seed/index/count/centroid/bbox()` | `region_*()` | yes, prelude aliases |
| MCP tools | `upsert_binding`, `remove_binding`, `build_layerpack` | `upsert_layer`, `remove_layer`, `build_pack` | no |
| Python | `wzrd.layerpack`, `python -m wzrd.layerpack` | `wzrd.pack`, `python -m wzrd.pack` | no |
| `test.py` group | `layerpack` | `pack` | |
| UI strings | "layer pack" | "pack" | |

The UI must normalise a parsed old scene (`bindings` → `layers`, `select.id` →
`select.region`, `select.tag` → `select.group`) at its one parse point, so
`designDiffers` and every mutation only ever see new keys. Any code that writes a
scene (starter scene, `_repoint_scene`, fixtures) writes new keys; any Python that
reads one accepts both. `render-core/perf/` scene files stay old on purpose: they pin
the read aliases. Scenario names (`layers-heavy`) stay. `identity.json`, `decks.json`,
`session.json` and `identity.setGroups` are unchanged.
