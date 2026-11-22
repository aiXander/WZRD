//! `scene.json` parser — the canonical control contract (D13).
//!
//! The schema mirrors §3.4 of the architecture doc. v1's parser is strict:
//! unknown effect names fail loudly, malformed selectors fail loudly. The TS
//! DSL is *not* parsed here — humans transpile it before calling us.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

use crate::pack::LoadedPack;

pub const SCENE_VERSION: u32 = 1;

/// Canonical scene as parsed from disk.
#[derive(Debug, Clone, Deserialize)]
pub struct SceneFile {
    pub version: u32,
    /// Path to the pack directory. Resolved relative to the scene file.
    pub pack: String,
    /// Transport state: the tempo both legs' clocks boot at.
    #[serde(default)]
    pub transport: TransportSpec,
    #[serde(default, alias = "bindings")]
    pub layers: Vec<LayerSpec>,
    /// The master effects (roadmap §5.16): filters over the leg's whole composite,
    /// first to last, each reading the previous one's output as its `image`. Their
    /// mask is the union of every region, so the dark between regions stays dark
    /// (white when a `canvas` layer lights the whole frame). Ids share the layer id
    /// space, so dials, pins and `@bypass` key on them like a stage's.
    #[serde(default)]
    pub post: Vec<StageSpec>,
    /// 3×3 homography stored row-major; `None` = identity.
    #[serde(default, rename = "projectorCalibration")]
    pub projector_calibration: Option<[[f32; 3]; 3]>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TransportSpec {
    #[serde(default = "default_bpm")]
    pub bpm: f32,
}

fn default_bpm() -> f32 {
    120.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct LayerSpec {
    pub id: String,
    pub select: SelectorSpec,
    /// What this layer's effect reads as its `image` (roadmap §5.15 chains): each
    /// stage renders offscreen, its output is the next one's `image`, and the
    /// layer's own `effect` is the last stage and the only one that lights the wall.
    /// Empty = today's one-effect layer.
    #[serde(default)]
    pub stages: Vec<StageSpec>,
    pub effect: EffectRef,
    #[serde(default)]
    pub params: serde_json::Value,
    /// How the layer's light meets the layers drawn before it (row order, top
    /// first). Absent = `add`, the additive thesis every older file plays.
    #[serde(default)]
    pub blend: BlendMode,
}

/// A layer's blend into the composite: a fixed-function blend state each
/// (`gpu::blend_state`), over the premultiplied RGBA every effect returns, so the
/// layer fader scales each one correctly. Only a layer's own pass blends: its
/// stages, the master effects and thumbnails draw `add` into cleared targets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlendMode {
    /// `dst + src`: light adds up (the default).
    #[default]
    Add,
    /// `max(dst, src)` per channel: overlaps never pass the brighter layer.
    Lighten,
    /// `src + dst·(1 − src)`: adds, but eases off toward white.
    Screen,
    /// `dst·src + dst·(1 − α)`: the layer gates what is under it (black hides,
    /// white keeps, a colour tints); where it draws nothing, nothing changes.
    Multiply,
    /// `src + dst·(1 − α)`: the layer's picture covers what is under it, its
    /// dark parts included, as far as its alpha reaches.
    Alpha,
    /// `alpha` with α = the picture's luma (Resolume's "luma is alpha"): bright
    /// parts cover, dark parts let what is under show through, whatever alpha the
    /// effect returned.
    Luma,
}

impl BlendMode {
    /// What `fs_main` does to the effect's alpha (`LayerParams.blend_alpha`): 0
    /// leaves it (the colour ignores it), 1 clamps it to 0..1 (a clip's gain above 1
    /// would make `1 − α` negative and darken what is under), 2 replaces it by luma.
    pub fn alpha_code(self) -> f32 {
        match self {
            BlendMode::Add | BlendMode::Lighten | BlendMode::Screen => 0.0,
            BlendMode::Multiply | BlendMode::Alpha => 1.0,
            BlendMode::Luma => 2.0,
        }
    }
}

/// One stage upstream of a layer's effect. Its `id` shares the scene's layer id
/// space, so its dials, pins and telemetry use the same (layer, param) keys.
#[derive(Debug, Clone, Deserialize)]
pub struct StageSpec {
    pub id: String,
    pub effect: EffectRef,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl LayerSpec {
    /// A stage in the shape of a layer: everything that compiles, probes or prices
    /// an effect takes one of these.
    pub fn stage_as_layer(&self, stage: &StageSpec) -> LayerSpec {
        LayerSpec {
            id: stage.id.clone(),
            select: self.select.clone(),
            stages: Vec::new(),
            effect: stage.effect.clone(),
            params: stage.params.clone(),
            blend: BlendMode::Add,
        }
    }
}

/// A master effect in the shape of a layer: one surface, the whole canvas.
pub fn post_as_layer(post: &StageSpec) -> LayerSpec {
    LayerSpec {
        id: post.id.clone(),
        select: SelectorSpec { canvas: true, all: None, region: None, group: None, pick: None, merge: false },
        stages: Vec::new(),
        effect: post.effect.clone(),
        params: post.params.clone(),
        blend: BlendMode::Add,
    }
}

/// Layer selector. Exactly one of `all` / `region` / `group` must be set
/// (validated in [`resolve_selector`]); `id` is a read alias of `region` and
/// `tag` of `group`, kept forever for old files (setting both of a pair is a
/// duplicate-field parse error).
/// The optional `pick` narrows the resolved set to a single member (§5.2) —
/// statically at scene load or re-picked on a transport-locked cycle. `merge`
/// instead makes the whole set one surface (see the compositor's
/// `merged_surface`): one member passes through untouched, and it can't
/// combine with `pick` or a single `region`.
///
/// `canvas: true` is the whole frame with no region mask (the deck's "Full
/// frame" row: calibration such as the projector-alignment clip). It lights
/// every pixel, so it stands alone: no `all`/`region`/`group`, `pick` or `merge`.
#[derive(Debug, Clone, Deserialize)]
pub struct SelectorSpec {
    #[serde(default)]
    pub canvas: bool,
    #[serde(default)]
    pub all: Option<bool>,
    #[serde(default, alias = "id")]
    pub region: Option<String>,
    #[serde(default, alias = "tag")]
    pub group: Option<String>,
    #[serde(default)]
    pub pick: Option<PickSpec>,
    #[serde(default)]
    pub merge: bool,
}

/// §5.2 `pick` — choose one member of the resolved selection. Deterministic:
/// the choice is a pure hash of (layer id, pick cycle), where the cycle
/// derives from transport time, so identical runs (and the §5.6 design/live
/// legs) pick identical regions.
#[derive(Debug, Clone, Deserialize)]
pub struct PickSpec {
    pub mode: PickMode,
    /// Re-pick cadence for `random_each` — a `clock.*` driver object
    /// (e.g. `{ "driver": "clock.bars", "n": 4 }`). Parsed strictly by
    /// `drivers::PickRate` at plan build. Required for `random_each`,
    /// rejected for `random_static`.
    #[serde(default)]
    pub rate: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickMode {
    /// Re-pick one member each time the rate driver wraps.
    RandomEach,
    /// Pick once at scene load (stable across runs for the same layer id).
    RandomStatic,
}

/// Effect reference. The string form points at a built-in or
/// project-local effect by name. The object form is an inline WGSL spec
/// (D15) — fields are parsed lazily by `effects::InlineEffectSpec` so we
/// don't pin its surface here.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum EffectRef {
    Named(String),
    Inline(serde_json::Value),
}

impl SceneFile {
    /// Parse a scene JSON string. Doesn't touch disk — see [`load`].
    pub fn parse(raw: &str) -> Result<Self> {
        let scene: SceneFile = serde_json::from_str(raw).context("parsing scene.json")?;
        if scene.version != SCENE_VERSION {
            bail!(
                "scene.json version {} unsupported (this build expects {})",
                scene.version,
                SCENE_VERSION
            );
        }
        // Stable layer ids are non-negotiable — they're the diff key for
        // hot-reload (§4.2, open uncertainty #9).
        let mut seen = std::collections::HashSet::new();
        for p in &scene.post {
            if p.id.is_empty() {
                bail!("a master effect (`post`) with an empty id — every entry needs a stable id");
            }
            if !seen.insert(p.id.clone()) {
                bail!("duplicate master effect (`post`) id {:?}", p.id);
            }
        }
        for b in &scene.layers {
            if b.id.is_empty() {
                bail!("layer with empty id — every layer needs a stable id");
            }
            if !seen.insert(b.id.clone()) {
                bail!("duplicate layer id {:?} (layer, stage and master effect ids share one space)", b.id);
            }
            for stage in &b.stages {
                if stage.id.is_empty() {
                    bail!("layer {:?}: a stage with an empty id — every stage needs a stable id", b.id);
                }
                if !seen.insert(stage.id.clone()) {
                    bail!("layer {:?}: stage id {:?} is already a layer or stage of this scene", b.id, stage.id);
                }
            }
            if b.select.canvas
                && (b.select.all.is_some() || b.select.region.is_some() || b.select.group.is_some() || b.select.pick.is_some() || b.select.merge)
            {
                bail!(
                    "layer {:?}: `canvas` is the whole frame on its own — remove `all`/`region`/`group`/`pick`/`merge`",
                    b.id
                );
            }
            if b.select.merge && b.select.pick.is_some() {
                bail!(
                    "layer {:?}: `merge` lights every member as one surface and `pick` \
                     lights one member — remove one of them",
                    b.id
                );
            }
            if b.select.merge && b.select.region.is_some() {
                bail!(
                    "layer {:?}: `merge` needs `group` or `all` — a single `region` is one \
                     surface already, remove `merge`",
                    b.id
                );
            }
            if let Some(pick) = &b.select.pick {
                match pick.mode {
                    PickMode::RandomEach if pick.rate.is_none() => bail!(
                        "layer {:?}: pick mode \"random_each\" requires a `rate` \
                         (e.g. {{ \"driver\": \"clock.bars\", \"n\": 4 }})",
                        b.id
                    ),
                    PickMode::RandomStatic if pick.rate.is_some() => bail!(
                        "layer {:?}: pick mode \"random_static\" picks once at \
                         scene load — `rate` is meaningless here, remove it",
                        b.id
                    ),
                    _ => {}
                }
            }
        }
        Ok(scene)
    }

    /// Every effect this scene runs, as layers: each layer's stages, then the layer,
    /// then the master effects.
    pub fn layers_and_stages(&self) -> impl Iterator<Item = LayerSpec> + '_ {
        self.layers
            .iter()
            .flat_map(|layer| {
                layer
                    .stages
                    .iter()
                    .map(|stage| layer.stage_as_layer(stage))
                    .chain(std::iter::once(layer.clone()))
            })
            .chain(self.post.iter().map(post_as_layer))
    }

    pub fn load(scene_path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(scene_path)
            .with_context(|| format!("reading {}", scene_path.display()))?;
        Self::parse(&raw)
    }

    /// Absolute path to the pack directory, anchored on the scene file.
    pub fn pack_dir(&self, scene_path: &Path) -> PathBuf {
        let candidate = Path::new(&self.pack);
        if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            scene_path
                .parent()
                .unwrap_or(Path::new("."))
                .join(candidate)
        }
    }
}

/// Resolve a selector against a loaded pack into an ordered set of slice
/// indices. Order is ascending slice index (pack manifest order) so blend
/// behaviour — and §5.2 `region_index` / pick indexing — is stable.
///
/// `pick` does NOT narrow the set here: the compositor builds passes for
/// every member and toggles which one draws, so a re-pick is a flag flip,
/// not a plan rebuild.
pub fn resolve_selector(selector: &SelectorSpec, pack: &LoadedPack) -> Result<Vec<u32>> {
    // `canvas` is one surface, the whole frame. It resolves to one stand-in
    // member (slice 0) so it counts as one pass everywhere; the compositor
    // gives that pass the full frame and a white mask instead of slice 0's.
    if selector.canvas {
        return Ok(if pack.region_count > 0 { vec![0] } else { Vec::new() });
    }
    let mut slices: Vec<u32> = match (&selector.all, &selector.region, &selector.group) {
        (Some(true), None, None) => (0..pack.region_count).collect(),
        (Some(false), None, None) => bail!("selector with `all: false` is meaningless"),
        (None, Some(id), None) => vec![*pack
            .id_to_slice
            .get(id)
            .ok_or_else(|| anyhow!("selector references unknown region id {:?}", id))?],
        (None, None, Some(group)) => pack
            .group_to_slices
            .get(group)
            .cloned()
            .ok_or_else(|| anyhow!("selector references unknown group {:?}", group))?,
        _ => bail!("selector must set exactly one of `all` / `region` / `group`"),
    };
    slices.sort_unstable();
    slices.dedup();
    Ok(slices)
}

/// Ids of the layers in a raw scene (either spelling of the key) whose selector
/// names `group` (or its `tag` alias). Malformed JSON names nothing: the scene never loaded.
pub fn layers_naming_group(raw: &str, group: &str) -> Vec<String> {
    let Ok(scene) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    scene.get("layers")
        .or_else(|| scene.get("bindings"))
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b["select"]["group"] == group || b["select"]["tag"] == group)
        .filter_map(|b| b["id"].as_str().map(str::to_string))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stage ids share the scene's layer id space: pins and dials key on them.
    #[test]
    fn stage_ids_are_unique_across_layers_and_stages() {
        let scene = |stage_id: &str| {
            format!(
                r#"{{"version":1,"pack":"p","layers":[
                    {{"id":"a","select":{{"all":true}},"effect":"tint"}},
                    {{"id":"b","select":{{"all":true}},"effect":"videoClip","stages":[{{"id":"{stage_id}","effect":"tint"}}]}}
                ]}}"#
            )
        };
        assert_eq!(SceneFile::parse(&scene("gen")).unwrap().layers[1].stages[0].id, "gen");
        assert!(SceneFile::parse(&scene("a")).is_err(), "a layer's id");
        assert!(SceneFile::parse(&scene("b")).is_err(), "its own layer's id");
        assert!(SceneFile::parse(&scene("")).is_err(), "empty");
    }

    #[test]
    fn layers_naming_group_finds_group_and_its_tag_alias() {
        let raw = r#"{ "layers": [
            { "id": "a", "select": { "group": "towers" } },
            { "id": "b", "select": { "tag": "towers" } },
            { "id": "c", "select": { "region": "towers" } }
        ] }"#;
        assert_eq!(layers_naming_group(raw, "towers"), ["a", "b"]);
        assert_eq!(layers_naming_group(&raw.replace("layers", "bindings"), "towers"), ["a", "b"]);
        assert!(layers_naming_group("not json", "towers").is_empty());
    }

    /// Old files load forever: `bindings` reads as `layers` and a selector's `id`
    /// as `region`. A file naming both of a pair is refused, not silently resolved.
    #[test]
    fn old_scene_keys_read_as_the_new_ones() {
        let scene = |list: &str, select: &str| {
            format!(r#"{{ "version": 1, "pack": "p", "{list}": [{{ "id": "l", "select": {select}, "effect": "tint" }}] }}"#)
        };
        for (list, select) in [("bindings", r#"{ "id": "a" }"#), ("layers", r#"{ "region": "a" }"#)] {
            let parsed = SceneFile::parse(&scene(list, select)).unwrap();
            assert_eq!(parsed.layers[0].id, "l");
            assert_eq!(parsed.layers[0].select.region.as_deref(), Some("a"));
        }
        let both = SceneFile::parse(&scene("layers", r#"{ "id": "a", "region": "a" }"#)).unwrap_err();
        assert!(format!("{both:#}").contains("duplicate field"), "{both:#}");
    }

    fn scene_with_select(select: &str) -> String {
        format!(
            r#"{{ "version": 1, "pack": "p", "layers": [
                 {{ "id": "b1", "select": {select}, "effect": "tint", "params": {{}} }}
               ] }}"#
        )
    }

    #[test]
    fn parses_pick_random_each_with_rate() {
        let scene = SceneFile::parse(&scene_with_select(
            r#"{ "tag": "leaves", "pick": { "mode": "random_each",
                 "rate": { "driver": "clock.bars", "n": 4 } } }"#,
        ))
        .unwrap();
        let pick = scene.layers[0].select.pick.as_ref().unwrap();
        assert_eq!(pick.mode, PickMode::RandomEach);
        assert!(pick.rate.is_some());
    }

    #[test]
    fn parses_pick_random_static_without_rate() {
        let scene = SceneFile::parse(&scene_with_select(
            r#"{ "tag": "leaves", "pick": { "mode": "random_static" } }"#,
        ))
        .unwrap();
        assert_eq!(
            scene.layers[0].select.pick.as_ref().unwrap().mode,
            PickMode::RandomStatic
        );
    }

    #[test]
    fn rejects_random_each_without_rate() {
        let err = SceneFile::parse(&scene_with_select(
            r#"{ "tag": "leaves", "pick": { "mode": "random_each" } }"#,
        ))
        .unwrap_err();
        assert!(err.to_string().contains("rate"), "{err}");
    }

    #[test]
    fn rejects_random_static_with_rate() {
        let err = SceneFile::parse(&scene_with_select(
            r#"{ "tag": "leaves", "pick": { "mode": "random_static",
                 "rate": { "driver": "clock.bars", "n": 4 } } }"#,
        ))
        .unwrap_err();
        assert!(err.to_string().contains("random_static"), "{err}");
    }

    #[test]
    fn plain_selectors_still_parse() {
        for select in [r#"{ "all": true }"#, r#"{ "region": "x" }"#, r#"{ "tag": "t" }"#, r#"{ "group": "g" }"#] {
            SceneFile::parse(&scene_with_select(select)).unwrap();
        }
    }

    /// Old scenes keep working: `tag` selects the group of that id (a pack's
    /// tags fold into groups); naming both is refused, not silently resolved.
    #[test]
    fn tag_selects_the_group_of_that_id_and_refuses_both() {
        let (dir, pack) = crate::pack::tests::fixture_pack(
            "tag-alias",
            serde_json::json!({
                "version": 1, "projector_resolution": [8, 4],
                "regions": [
                    { "id": "a", "mask": "a.png", "tags": ["t"] },
                    { "id": "b", "mask": "b.png" },
                    { "id": "c", "mask": "c.png", "tags": ["t"] }
                ]
            }),
        );
        std::fs::remove_dir_all(dir).ok();
        let scene = SceneFile::parse(&scene_with_select(r#"{ "tag": "t" }"#)).unwrap();
        assert_eq!(resolve_selector(&scene.layers[0].select, &pack).unwrap(), vec![0, 2]);

        let err = SceneFile::parse(&scene_with_select(r#"{ "tag": "t", "group": "t" }"#)).unwrap_err();
        assert!(format!("{err:#}").contains("duplicate field"), "{err:#}");
    }

    #[test]
    fn merge_is_valid_with_group_and_all_only() {
        for select in [r#"{ "group": "g", "merge": true }"#, r#"{ "all": true, "merge": true }"#] {
            assert!(SceneFile::parse(&scene_with_select(select)).unwrap().layers[0].select.merge);
        }
        for (select, says) in [
            (r#"{ "group": "g", "merge": true, "pick": { "mode": "random_static" } }"#, "pick"),
            (r#"{ "region": "x", "merge": true }"#, "needs `group` or `all`"),
            (r#"{ "canvas": true, "region": "x" }"#, "whole frame on its own"),
            (r#"{ "canvas": true, "merge": true }"#, "whole frame on its own"),
        ] {
            let err = SceneFile::parse(&scene_with_select(select)).unwrap_err();
            assert!(err.to_string().contains(says), "{err}");
        }
    }
}
