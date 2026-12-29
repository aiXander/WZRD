//! Effect catalog (§3.6) — built-ins, inline WGSL, project-local WGSL.
//!
//! v1 ships a handful of built-ins as reference implementations. The
//! architectural commitment (D15) is that authors extend the engine by
//! *writing new shader code*, not by picking from a menu — inline WGSL goes
//! straight in `scene.json`, project-local effects live under
//! `<scene_dir>/effects/<name>/{shader.wgsl, descriptor.json}` and hot-reload
//! on save.
//!
//! Every effect — built-in or user-authored — speaks the same shader-side
//! contract: a `fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32>` function
//! and access to a fixed `FrameState` + `LayerParams` binding (see
//! `shaders/effect_prelude.wgsl`). Built-ins compile into one shared
//! pipeline with an `effect_id` switch; user effects each get their own.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use serde_json::Value;

use crate::gpu::EffectSource;
use crate::video::ClipWindow;
use crate::drivers::{parse_color_value, ScalarValue};

/// Maximum scalar / colour slots the per-layer uniform exposes. Anything
/// past this is just bytes the GPU never reads.
pub const MAX_SCALAR_PARAMS: usize = 32;
pub const MAX_COLOR_PARAMS: usize = 4;

/// Effect-id constants for built-ins — must match the switch in
/// `shaders/builtin_effects.wgsl`.
pub mod builtin_id {
    pub const TINT: u32 = 0;
    pub const HUE_CYCLE: u32 = 1;
    pub const FLASH: u32 = 2;
    pub const WOBBLE: u32 = 3;
    pub const VIDEO_CLIP: u32 = 4;
}

/// §5.5 UI metadata on a scalar input — lets the UI/agent render a control
/// without guessing ranges. All optional; `None` means "the author didn't
/// say" and consumers pick their own default.
#[derive(Debug, Clone, Default)]
pub struct ScalarMeta {
    pub min: Option<f32>,
    pub max: Option<f32>,
    pub step: Option<f32>,
    pub unit: Option<String>,
    /// Widget hint: "slider" | "knob" | "toggle". Advisory only.
    pub widget: Option<String>,
    /// The descriptor's `ui` blob, passed through `effect.describe` untouched
    /// (`section`, `options`, `show_when`; docs/reference/effects-library.md).
    pub ui: Option<Value>,
    /// shader-memory D1: the engine also keeps ∫ value · d(clock) for this dial,
    /// read in WGSL as `i_param(i)` (`f_param(i)` still reads the dial).
    pub integrate: Option<Integrate>,
    /// `"gates_blur": true`: the shader's `sample_image_blur` only counts while this
    /// dial is not 0, so the layer's soft image is skipped while every such dial
    /// rests at 0 (`PassPlan::tick`).
    pub gates_blur: bool,
}

/// A dial's `"integrate"` (shader-memory D1): the clock the integral runs on and
/// the period the shader is periodic in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Integrate {
    pub clock: IntegrateClock,
    /// The integral is sent modulo this (1 for cycles, 6.2832 for radians);
    /// `None` = sent as it is, the same precision rule as `state.time`.
    pub wrap: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrateClock {
    /// Transport seconds, speed master applied: a phase written `time × speed`.
    Seconds,
    /// Transport beats ÷ 4: a phase written `bars × speed`. A tempo change bends
    /// the integral the way it bends `bar_phase`.
    Bars,
}

impl Integrate {
    /// `true` | `false` | `{ "clock": "seconds" | "bars", "wrap": 1.0 }`.
    fn parse(v: &Value, input: &str) -> Result<Option<Self>> {
        let seconds = Self { clock: IntegrateClock::Seconds, wrap: None };
        match v {
            Value::Null | Value::Bool(false) => Ok(None),
            Value::Bool(true) => Ok(Some(seconds)),
            Value::Object(o) => {
                if let Some(k) = o.keys().find(|k| !matches!(k.as_str(), "clock" | "wrap")) {
                    bail!("input {input:?}: unknown `integrate` key {k:?} (clock, wrap)");
                }
                let clock = match o.get("clock").and_then(Value::as_str) {
                    None if o.get("clock").is_none() => IntegrateClock::Seconds,
                    Some("seconds") => IntegrateClock::Seconds,
                    Some("bars") => IntegrateClock::Bars,
                    _ => bail!("input {input:?}: `integrate.clock` must be \"seconds\" or \"bars\""),
                };
                let wrap = match o.get("wrap") {
                    None | Some(Value::Null) => None,
                    Some(w) => match w.as_f64() {
                        Some(w) if w.is_finite() && w > 0.0 => Some(w),
                        _ => bail!("input {input:?}: `integrate.wrap` must be a number > 0"),
                    },
                };
                Ok(Some(Self { clock, wrap }))
            }
            other => bail!("input {input:?}: `integrate` must be true or {{clock, wrap}}, got {other}"),
        }
    }

    fn describe(&self) -> Value {
        serde_json::json!({
            "clock": match self.clock { IntegrateClock::Seconds => "seconds", IntegrateClock::Bars => "bars" },
            "wrap": self.wrap,
        })
    }
}

impl ScalarMeta {
    fn range(min: f32, max: f32, step: f32) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
            step: Some(step),
            unit: None,
            widget: Some("slider".into()),
            ui: None,
            integrate: None,
            gates_blur: false,
        }
    }
}

/// Declared input on an effect. Drives both scene-time param parsing and
/// the params_f / params_c slot layout the shader sees.
#[derive(Debug, Clone)]
pub enum InputSlot {
    Scalar {
        name: String,
        default: f32,
        meta: ScalarMeta,
    },
    Color {
        name: String,
        default: [f32; 4],
        /// Widget hint ("palette" | "color"). Advisory only.
        widget: Option<String>,
        /// Inspector hints (`section`, `show_when`, `blend`), passed through like a scalar's.
        ui: Option<Value>,
    },
    /// Gig plan C5 — a texture input (HAP clip or still) read in WGSL via
    /// `sample_image(uv)`. Takes no uniform slot; at most one per effect.
    Image {
        name: String,
        /// What it reads when the scene binds nothing.
        default: Option<ImageDefault>,
    },
}

/// A descriptor's `"default"` on an `image` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageDefault {
    /// The pack's lit surface photo (its darkened surface if it has none),
    /// whole canvas, frame for frame with the wall.
    Surface,
}

impl InputSlot {
    pub fn name(&self) -> &str {
        match self {
            InputSlot::Scalar { name, .. }
            | InputSlot::Color { name, .. }
            | InputSlot::Image { name, .. } => name,
        }
    }

    /// JSON shape served by `effect.describe` — one entry per input, typed,
    /// with whatever UI metadata the descriptor declared.
    pub fn describe(&self) -> Value {
        match self {
            InputSlot::Scalar {
                name,
                default,
                meta,
            } => serde_json::json!({
                "name": name,
                "type": "float",
                "default": default,
                "min": meta.min,
                "max": meta.max,
                "step": meta.step,
                "unit": meta.unit,
                "widget": meta.widget,
                "ui": meta.ui,
                "integrate": meta.integrate.as_ref().map(Integrate::describe),
                "gates_blur": meta.gates_blur,
            }),
            InputSlot::Color {
                name,
                default,
                widget,
                ui,
            } => serde_json::json!({
                "name": name,
                "type": "color",
                "default": default,
                "widget": widget,
                "ui": ui,
            }),
            InputSlot::Image { name, default } => serde_json::json!({
                "name": name,
                "type": "image",
                "default": default.map(|_| "surface"),
            }),
        }
    }
}

/// C5 placement: where the image lands on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagePlacement {
    /// Scaled into each resolved region's padded `source_box` (`bbox`
    /// fallback) — one clip reusable across regions. The C5 default.
    Region,
    /// The target's tight bounding rectangle (a merged group: the union of
    /// its members') — the frame for footage not rendered for this surface.
    Bounds,
    /// Full-canvas image, cut by the mask.
    Canvas,
}

/// How the image is resized into its placement box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFit {
    /// Uniform, all of it visible (the D8 default: the inverse of a model's
    /// cover-crop, so a render lines up with its surface).
    Contain,
    /// Uniform, the box fully covered; what overflows is cut.
    Fill,
    /// Non-uniform: exactly the box.
    Stretch,
    /// Unscaled: one image pixel per canvas pixel.
    Original,
    /// `Fill`, but an image much narrower (or flatter) than the box is shown
    /// twice, mirrored about the box's centre line, so far less of it is cut
    /// (a portrait clip on a landscape wall). Past the pair it keeps mirroring.
    Mirror,
}

/// A turn of the image inside its box, applied before the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageRotate {
    None,
    /// 90° clockwise.
    Cw,
    /// 90° counter-clockwise.
    Ccw,
    Half,
}

/// Where the image lands: everything that decides its rect. Plan-build maths
/// only, so none of it costs anything per frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImagePlace {
    pub placement: ImagePlacement,
    pub fit: ImageFit,
    pub rotate: ImageRotate,
    /// A quarter turn applies only when the image is portrait and its box
    /// landscape, or the reverse (a show-wide default that leaves matching clips alone).
    pub rotate_auto: bool,
    /// Scale of the fitted rect around its centre.
    pub zoom: f32,
    /// Shift of the fitted rect, in units of the placement box.
    pub pan: [f32; 2],
    pub flip_h: bool,
    pub flip_v: bool,
    /// Under `Mirror`: how far neighbouring copies overlap, as a fraction of the
    /// image's width (0 = a hard mirror edge, at most [`MAX_MIRROR_BLEND`]). They
    /// cross-fade linearly over the overlap, reading the same strip of the image
    /// from both sides, so the seam is continuous and its brightness unchanged.
    pub mirror_blend: f32,
}

/// The widest `mirror_blend`: past it the pair is barely wider than one copy.
pub const MAX_MIRROR_BLEND: f32 = 0.4;

impl ImagePlace {
    /// The whole canvas, exactly: where a chain stage's output sits.
    pub fn canvas_stretch() -> Self {
        Self {
            placement: ImagePlacement::Canvas,
            fit: ImageFit::Stretch,
            rotate: ImageRotate::None,
            rotate_auto: false,
            zoom: 1.0,
            pan: [0.0, 0.0],
            flip_h: false,
            flip_v: false,
            mirror_blend: 0.0,
        }
    }
}

/// A seamless loop's cross-fade when the `image` param names none (seconds of clip).
pub const DEFAULT_SEAM_SEC: f64 = 2.0;

/// The parsed `image` param of a layer (gig plan C5):
/// `{ "clip": "<path rel. to scene dir>", "placement"?, "fit"?, "rate"?, "beats"?,
/// "rotate"?, "rotate_auto"?, "loop"?, "seam"?, "in"?, "out"?, "restart"?, "zoom"?, "pan"?,
/// "flip_h"?, "flip_v"?, "mirror_blend"? }`,
/// or `{ "feed": "<name>" }`: a named picture the engine renders itself
/// (`feeds.rs`). Its own key, never a `clip` value: tools rewrite every `clip`
/// as a file path.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageParam {
    /// Empty when `feed` is set.
    pub clip: String,
    pub feed: Option<String>,
    pub place: ImagePlace,
    /// Playhead rate (stateless: `(leg time × rate) mod duration`). Ignored
    /// for stills.
    pub rate: f32,
    /// Beat sync: one pass of the window lasts this many beats, whatever the
    /// tempo, and the clip always sits a whole number of beats off the beat grid.
    /// `rate` then only gives the direction (0 still holds the clip).
    pub beats: Option<f64>,
    /// The part of the clip that plays, and how it repeats.
    pub window: ClipWindow,
    /// A newly bound clip starts at its in point instead of joining the
    /// stateless playhead wherever it is.
    pub restart: bool,
}

impl ImageParam {
    pub fn parse(v: &Value) -> Result<Self> {
        let Value::Object(m) = v else {
            bail!(
                "image param must be an object {{\"clip\": \"generated/x.mov\", \"placement\"?: \
                 \"region\"|\"bounds\"|\"canvas\", \"fit\"?: \"contain\"|\"fill\"|\"mirror\"|\"stretch\"|\"original\", \
                 \"rotate\"?: 0|90|-90|180, \"rate\"?: number, ...}} or {{\"feed\": \"name\"}}, got {v}"
            );
        };
        if let Some(feed) = m.get("feed") {
            let Some(name) = feed.as_str().filter(|s| !s.trim().is_empty()) else {
                bail!("image feed must be a non-empty string naming the feed, got {feed}");
            };
            if m.len() > 1 {
                bail!(
                    "image {{\"feed\": {feed}}} stands alone: a feed always fills the canvas and has no \
                     clip, placement or playhead, got keys {:?}",
                    m.keys().collect::<Vec<_>>()
                );
            }
            return Ok(Self {
                clip: String::new(),
                feed: Some(name.to_string()),
                place: ImagePlace::canvas_stretch(),
                rate: 1.0,
                beats: None,
                window: ClipWindow::FULL,
                restart: false,
            });
        }
        for k in m.keys() {
            if !matches!(
                k.as_str(),
                "clip" | "placement" | "fit" | "rotate" | "rotate_auto" | "rate" | "beats" | "loop" | "seam" | "in" | "out" | "restart" | "zoom"
                    | "pan" | "flip_h" | "flip_v" | "mirror_blend"
            ) {
                bail!(
                    "image param has no key {k:?}; expected clip / feed / placement / fit / rotate / rotate_auto / rate / beats / \
                     loop / seam / in / out / restart / zoom / pan / flip_h / flip_v / mirror_blend"
                );
            }
        }
        let clip = match m.get("clip") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => bail!("image param needs a non-empty string \"clip\" (path relative to the scene dir)"),
        };
        let placement = match m.get("placement") {
            None | Some(Value::Null) => ImagePlacement::Region,
            Some(Value::String(s)) if s == "region" => ImagePlacement::Region,
            Some(Value::String(s)) if s == "bounds" => ImagePlacement::Bounds,
            Some(Value::String(s)) if s == "canvas" => ImagePlacement::Canvas,
            Some(other) => bail!("image placement must be \"region\", \"bounds\" or \"canvas\", got {other}"),
        };
        let fit = match m.get("fit") {
            None | Some(Value::Null) => ImageFit::Contain,
            Some(Value::String(s)) if s == "contain" => ImageFit::Contain,
            Some(Value::String(s)) if s == "fill" => ImageFit::Fill,
            Some(Value::String(s)) if s == "stretch" => ImageFit::Stretch,
            Some(Value::String(s)) if s == "original" => ImageFit::Original,
            Some(Value::String(s)) if s == "mirror" => ImageFit::Mirror,
            Some(other) => {
                bail!("image fit must be \"contain\", \"fill\", \"mirror\", \"stretch\" or \"original\", got {other}")
            }
        };
        let rotate = match m.get("rotate").filter(|r| !r.is_null()).map(Value::as_f64) {
            None => ImageRotate::None,
            Some(Some(d)) if d == 0.0 => ImageRotate::None,
            Some(Some(d)) if d == 90.0 || d == -270.0 => ImageRotate::Cw,
            Some(Some(d)) if d == -90.0 || d == 270.0 => ImageRotate::Ccw,
            Some(Some(d)) if d.abs() == 180.0 => ImageRotate::Half,
            Some(_) => bail!("image rotate must be 0, 90, -90 or 180 (degrees clockwise), got {}", m["rotate"]),
        };
        let number = |key: &str, default: f64| -> Result<f64> {
            match m.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(r) => match r.as_f64() {
                    Some(x) if x.is_finite() => Ok(x),
                    _ => bail!("image {key} must be a finite number, got {r}"),
                },
            }
        };
        let flag = |key: &str| -> Result<bool> {
            match m.get(key) {
                None | Some(Value::Null) => Ok(false),
                Some(Value::Bool(b)) => Ok(*b),
                Some(other) => bail!("image {key} must be true or false, got {other}"),
            }
        };
        let rate = number("rate", 1.0)? as f32;
        let beats = match number("beats", 0.0)? {
            _ if matches!(m.get("beats"), None | Some(Value::Null)) => None,
            b if b > 0.0 => Some(b),
            b => bail!("image beats must be above 0 (how many beats one pass lasts), got {b}"),
        };
        let (start, end) = (number("in", 0.0)?, number("out", 1.0)?);
        if !(0.0 <= start && start < end && end <= 1.0) {
            bail!("image in/out must be fractions of the clip with 0 <= in < out <= 1, got {start} / {end}");
        }
        let (bounce, seamless) = match m.get("loop") {
            None | Some(Value::Null) => (false, false),
            Some(Value::String(s)) if s == "loop" => (false, false),
            Some(Value::String(s)) if s == "bounce" => (true, false),
            Some(Value::String(s)) if s == "seamless" => (false, true),
            Some(other) => bail!("image loop must be \"loop\", \"bounce\" or \"seamless\", got {other}"),
        };
        // Read whatever the loop, so a seamless loop's fade survives a switch to
        // Loop and back; it only plays under "seamless".
        let seam = number("seam", DEFAULT_SEAM_SEC)?;
        if seam < 0.0 {
            bail!("image seam must be seconds of cross-fade, 0 or more, got {seam}");
        }
        let zoom = number("zoom", 1.0)? as f32;
        if zoom <= 0.0 {
            bail!("image zoom must be above 0, got {zoom}");
        }
        let mirror_blend = number("mirror_blend", 0.0)? as f32;
        if !(0.0..=MAX_MIRROR_BLEND).contains(&mirror_blend) {
            bail!("image mirror_blend must be a fraction of the clip's width from 0 to {MAX_MIRROR_BLEND}, got {mirror_blend}");
        }
        let pan = match m.get("pan") {
            None | Some(Value::Null) => [0.0, 0.0],
            Some(Value::Array(a)) if a.len() == 2 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)) => {
                [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32]
            }
            Some(other) => bail!("image pan must be [x, y] in units of the placement box, got {other}"),
        };
        Ok(Self {
            clip,
            feed: None,
            place: ImagePlace {
                placement,
                fit,
                rotate,
                rotate_auto: flag("rotate_auto")?,
                zoom,
                pan,
                flip_h: flag("flip_h")?,
                flip_v: flag("flip_v")?,
                mirror_blend,
            },
            rate,
            beats,
            window: ClipWindow { start, end, bounce, seam: if seamless { seam } else { 0.0 } },
            restart: flag("restart")?,
        })
    }
}

/// Static description of an effect — its inputs in declaration order, its
/// shader path/source, its category (built-in vs user). Authors write one
/// of these per project-local effect; built-ins ship hard-coded copies.
#[derive(Debug, Clone)]
pub struct EffectDef {
    pub name: String,
    /// The descriptor's one-line blurb, passed through `effect.describe` for
    /// the operator's effect search. The engine itself never reads it.
    pub description: Option<String>,
    /// The descriptor's one-line `brief` (what it looks like, ≤ ~80 chars): the
    /// agents' catalog line and the picker's first hover line. Never read by the engine.
    pub brief: Option<String>,
    /// The descriptor's `audio` note: which dial to put an `audio.*` driver on.
    pub audio: Option<String>,
    pub kind: EffectKind,
    pub inputs: Vec<InputSlot>,
    /// Where the effect may emit light — decides whether the compositor
    /// scissors its passes to the region's mask support (§2.4).
    pub bounds: Bounds,
    /// shader-memory K3: the body defines `fn update(uv)`, so the layer keeps a
    /// memory (`sample_feedback`) its update writes before `effect()` draws.
    pub memory: bool,
    /// shader-memory K13: the memory's steps per frame and resolution, from the
    /// descriptor's `"memory"` block ([`MemoryShape::ONE`] without one).
    pub memory_shape: MemoryShape,
    /// shader-memory K12 (M2): the body defines `fn tick(i: u32)`, so the layer keeps
    /// 64 slots (`slot(i)`) its tick writes once a frame, before the updates.
    pub slots: bool,
    /// shader-memory P1: the body defines `fn prepare(uv)`, a pure function of the
    /// wall baked once per (shader, box, surface) and read with `sample_prepared`.
    pub prepare: bool,
    /// The blurred reads the body calls: each is a mip chain the engine keeps and
    /// remakes every frame, only for a layer that asks.
    pub soft: SoftReads,
}

/// Which blurred reads an effect body calls (text, comments aside, like
/// [`check_memory`]'s readers).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SoftReads {
    /// `sample_image_blur`: the layer keeps a soft image ([`crate::mips::SoftImage`]).
    pub image: bool,
    /// `sample_feedback_blur`: the layer's memory keeps its mips.
    pub memory: bool,
    /// The body defines `fn blur_source`: the soft image holds what it returns, not
    /// the layer's `image` (so a layer without an image has one too).
    pub source: bool,
}

impl SoftReads {
    pub fn of(wgsl: &str) -> Self {
        let code = strip_wgsl_comments(wgsl);
        Self {
            image: calls(&code, "sample_image_blur"),
            memory: calls(&code, "sample_feedback_blur"),
            source: fn_signature(&code, "blur_source").is_some(),
        }
    }
}

/// A dial that gates a blur the shader never reads is a slip (a renamed dial, a
/// removed glow): say so at load instead of gating nothing.
fn check_blur_gates(inputs: &[InputSlot], soft: SoftReads) -> Result<()> {
    for input in inputs {
        if let InputSlot::Scalar { name, meta, .. } = input {
            if meta.gates_blur && !soft.image {
                bail!("input {name:?} declares \"gates_blur\", but the shader never calls sample_image_blur");
            }
        }
    }
    Ok(())
}

/// Text only: does the body define the soft image's writer, `fn blur_source`?
/// (`gpu::parse_effect` appends its `fs_soften` on this, before its one parse.)
pub(crate) fn defines_blur_source(wgsl: &str) -> bool {
    fn_signature(&strip_wgsl_comments(wgsl), "blur_source").is_some()
}

/// shader-memory K13 (M3): how a memory runs, declared in the descriptor (or inline
/// spec) as `"memory": { "steps": 1–4, "scale": 1 | 0.5 | 0.25 }`. `steps` updates
/// run back to back each frame; the memory is the layer's box at `scale` of the
/// canvas resolution, read upsampled by `effect()`. Capped by K7: `steps × scale² ≤ 1`,
/// so it never costs more pixel work than one full-scale update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryShape {
    pub steps: u32,
    /// `memory_meta.w`: 0 = full, 1 = ½, 2 = ¼ of the canvas resolution.
    pub scale_code: u32,
}

impl Default for MemoryShape {
    fn default() -> Self {
        Self::ONE
    }
}

impl MemoryShape {
    /// No `"memory"` block: one update a frame at canvas resolution.
    pub const ONE: Self = Self { steps: 1, scale_code: 0 };
    pub const MAX_STEPS: u32 = 4;

    /// Canvas pixels per memory texel along each axis (1, 2 or 4).
    pub fn divisor(self) -> u32 {
        1 << self.scale_code
    }

    pub fn scale(self) -> f32 {
        1.0 / self.divisor() as f32
    }

    /// The descriptor's `"memory"` block for a body that does (`has_update`) or
    /// doesn't define `fn update`. Absent = [`Self::ONE`]; a block on an effect
    /// without `update`, an unknown key, a value out of range or a shape over K7's
    /// budget is a load error saying what fits.
    pub fn parse(v: Option<&Value>, has_update: bool) -> Result<Self> {
        let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(Self::ONE) };
        if !has_update {
            bail!(
                "\"memory\" sets the steps and scale of the picture `fn update` keeps, and this shader \
                 defines no `fn update(uv: vec2<f32>) -> vec4<f32>`: add one or drop the block"
            );
        }
        let Some(obj) = v.as_object() else {
            bail!("\"memory\" must be an object {{\"steps\": 1–4, \"scale\": 1 | 0.5 | 0.25}}, got {v}");
        };
        if let Some(k) = obj.keys().find(|k| !matches!(k.as_str(), "steps" | "scale")) {
            bail!("\"memory\": unknown key {k:?} (it takes \"steps\" and \"scale\")");
        }
        let steps = match obj.get("steps") {
            None => 1,
            Some(s) => match s.as_u64() {
                Some(n @ 1..=4) => n as u32,
                _ => bail!("\"memory\": \"steps\" must be a whole number 1–4, got {s}"),
            },
        };
        let scale_code = match obj.get("scale").map(|s| (s, s.as_f64())) {
            None => 0,
            Some((_, Some(x))) if x == 1.0 => 0,
            Some((_, Some(x))) if x == 0.5 => 1,
            Some((_, Some(x))) if x == 0.25 => 2,
            Some((s, _)) => bail!("\"memory\": \"scale\" must be 1, 0.5 or 0.25, got {s}"),
        };
        let shape = Self { steps, scale_code };
        let cost = steps as f32 * shape.scale() * shape.scale();
        if cost > 1.0 {
            bail!(
                "\"memory\": {steps} steps at scale {} cost {cost}× a full-scale update a frame; the budget \
                 (shader-memory K7) is steps × scale² ≤ 1. At scale 1 only 1 step fits; at 0.5 or 0.25 up to 4 \
                 (e.g. {{\"steps\": 4, \"scale\": 0.5}})",
                shape.scale()
            );
        }
        Ok(shape)
    }

    /// `effect.describe`'s `memory_shape`.
    pub fn describe(self) -> Value {
        serde_json::json!({ "steps": self.steps, "scale": self.scale() })
    }
}

/// An effect's spatial reach (§2.4 "output bounds"). The compositor clips a
/// [`Bounds::Region`] pass to its region's non-zero mask box (padded for the
/// linear filter) — invisible for any effect whose output is scaled by the
/// `mask` argument, since outside that box `mask` is exactly 0, and a large
/// fragment saving for small regions. [`Bounds::Canvas`] passes shade the
/// whole canvas, as every pass did before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bounds {
    Region,
    Canvas,
}

impl Bounds {
    pub fn as_str(self) -> &'static str {
        match self {
            Bounds::Region => "region",
            Bounds::Canvas => "canvas",
        }
    }

    /// Descriptor / inline `"bounds"` override, else inferred from the
    /// source by [`Bounds::infer`].
    fn resolve(declared: Option<&str>, wgsl: &EffectSource) -> Result<Self> {
        match declared {
            None => Ok(Self::infer_parsed(wgsl)),
            Some("region") => Ok(Bounds::Region),
            Some("canvas") => Ok(Bounds::Canvas),
            Some(other) => bail!("\"bounds\" must be \"region\" or \"canvas\", got {other:?}"),
        }
    }

    /// The conservative inference rule for an undeclared user effect:
    /// `Canvas` when the body reads the mask anywhere but through its
    /// `mask` argument (`sample_mask(…)` / `mask_atlas` / `region_sdf(…)`, which an
    /// outer glow reads away from the pixel; not `region_inset`, 0 outside — e.g. a
    /// displaced-edge wobble lights pixels whose own mask is 0), or never
    /// uses the `mask` argument at all (a deliberate full-canvas effect);
    /// `Region` otherwise. A body that fails to parse is `Canvas` (its
    /// compile fails on its own).
    #[cfg(test)]
    pub fn infer(wgsl: &str) -> Self {
        Self::infer_parsed(&EffectSource::new(wgsl))
    }

    /// [`Self::infer`] on a body's one parse (shader-memory P0): the mask argument's
    /// use comes from naga's ref counts in [`crate::gpu::ParsedEffect`].
    fn infer_parsed(wgsl: &EffectSource) -> Self {
        let code = strip_wgsl_comments(wgsl);
        let mask_used = wgsl.parsed().is_ok_and(|p| p.mask_used);
        if code.contains("sample_mask") || code.contains("mask_atlas") || code.contains("region_sdf") || !mask_used {
            Bounds::Canvas
        } else {
            Bounds::Region
        }
    }
}

/// `//` and `/* */` comments blanked, so a comment that merely mentions
/// `sample_mask` doesn't count as a call.
fn strip_wgsl_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("//") {
            rest = r.find('\n').map_or("", |i| &r[i..]);
        } else if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |i| &r[i + 2..]);
            out.push(' ');
        } else {
            let c = rest.chars().next().unwrap_or(' ');
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

#[derive(Debug, Clone)]
pub enum EffectKind {
    /// One of the shipped reference effects (`tint`, `hueCycle`, …). All
    /// built-ins share a single shader + pipeline; the effect_id uniform
    /// switches between them.
    BuiltIn { effect_id: u32 },
    /// User WGSL — body of `fn effect(...)`. Pipeline key uniquely identifies
    /// the pipeline cache slot; it is **content-derived** (path + source
    /// hash for project-local effects, source hash for inline ones) so an
    /// edited shader gets a *new* cache slot — the §5.6 live leg keeps
    /// drawing the old pipeline until promote, and cache cleanup is a GC
    /// pass over the keys both legs still reference (never an eviction of a
    /// referenced key).
    User {
        pipeline_key: String,
        /// WGSL source as it was last successfully loaded, with its one parse
        /// (shader-memory P0), shared by every clone of this def and by the
        /// compiles. Derefs to the body text.
        wgsl: Arc<EffectSource>,
        /// The effect's `shader.wgsl`, for a project-local one: how a rescan
        /// tells an effect whose folder left disk (`EffectRegistry::gone`).
        source_path: Option<PathBuf>,
    },
}

/// Resolved per-layer param payload. `scalars` and `colors` are parallel
/// to the effect's scalar/colour slots in declaration order — i.e. the
/// N-th scalar input lands in `params_f[N]`, etc.
#[derive(Debug, Clone)]
pub struct LayerEffect {
    pub def: EffectDef,
    pub scalars: Vec<ScalarValue>,
    pub colors: Vec<[f32; 4]>,
    /// The C5 `image` param when the effect declares an image input and the
    /// layer sets it. `None` = the input samples transparent black.
    pub image: Option<ImageParam>,
}

impl LayerEffect {
    /// Build one from a scene.json `params` object + a resolved effect
    /// definition. Missing params fall back to the input's default; unknown
    /// keys fail loudly.
    pub fn from_params(def: EffectDef, params: &Value) -> Result<Self> {
        let params_obj = match params {
            Value::Null => None,
            Value::Object(m) => Some(m),
            other => bail!("`params` must be an object, got {other}"),
        };

        // Catch typos before silently defaulting.
        if let Some(map) = params_obj {
            let known: std::collections::HashSet<&str> =
                def.inputs.iter().map(|i| i.name()).collect();
            for k in map.keys() {
                if !known.contains(k.as_str()) {
                    bail!(
                        "effect {:?} has no param {:?}; declared inputs: {:?}",
                        def.name,
                        k,
                        def.inputs.iter().map(|i| i.name()).collect::<Vec<_>>()
                    );
                }
            }
        }

        let mut scalars = Vec::new();
        let mut colors = Vec::new();
        let mut image = None;
        for input in &def.inputs {
            match input {
                InputSlot::Scalar { name, default, .. } => {
                    let v = params_obj.and_then(|m| m.get(name));
                    let resolved = match v {
                        Some(value) => ScalarValue::parse(value)
                            .with_context(|| format!("parsing scalar param {name:?}"))?,
                        None => ScalarValue::Const(*default),
                    };
                    scalars.push(resolved);
                }
                InputSlot::Color { name, default, .. } => {
                    let v = params_obj.and_then(|m| m.get(name));
                    let resolved = match v {
                        Some(value) => parse_color_value(value)
                            .with_context(|| format!("parsing colour param {name:?}"))?,
                        None => *default,
                    };
                    colors.push(resolved);
                }
                InputSlot::Image { name, .. } => {
                    if let Some(value) = params_obj.and_then(|m| m.get(name)) {
                        if !value.is_null() {
                            image = Some(
                                ImageParam::parse(value)
                                    .with_context(|| format!("parsing image param {name:?}"))?,
                            );
                        }
                    }
                }
            }
        }
        if scalars.len() > MAX_SCALAR_PARAMS {
            bail!(
                "effect {:?} declares {} scalar inputs but the shader exposes {} slots",
                def.name,
                scalars.len(),
                MAX_SCALAR_PARAMS
            );
        }
        if colors.len() > MAX_COLOR_PARAMS {
            bail!(
                "effect {:?} declares {} colour inputs but the shader exposes {} slots",
                def.name,
                colors.len(),
                MAX_COLOR_PARAMS
            );
        }
        Ok(Self {
            def,
            scalars,
            colors,
            image,
        })
    }
}

/// Project-local descriptor (`effects/<name>/descriptor.json`): inputs, the
/// catalog notes, `bounds` and the `memory` block. What else the effect does
/// (`update`, `tick`, `prepare`) its WGSL body says.
#[derive(Debug, Clone, Deserialize)]
struct DescriptorFile {
    #[allow(dead_code)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    brief: Option<String>,
    #[serde(default)]
    audio: Option<String>,
    #[serde(default)]
    inputs: Vec<DescriptorInput>,
    /// `"region"` | `"canvas"` — see [`Bounds`]; absent = inferred.
    #[serde(default)]
    bounds: Option<String>,
    /// shader-memory K13: `{"steps", "scale"}` ([`MemoryShape::parse`]).
    #[serde(default)]
    memory: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
struct DescriptorInput {
    name: String,
    #[serde(rename = "type")]
    ty: String,
    #[serde(default)]
    default: Option<Value>,
    // §5.5 UI metadata — all optional so pre-existing descriptors keep
    // parsing unchanged.
    #[serde(default)]
    min: Option<f32>,
    #[serde(default)]
    max: Option<f32>,
    #[serde(default)]
    step: Option<f32>,
    #[serde(default)]
    unit: Option<String>,
    #[serde(default)]
    widget: Option<String>,
    /// Inspector hints the engine never reads: `section`, `options`, `show_when`.
    #[serde(default)]
    ui: Option<Value>,
    /// shader-memory D1 (`Integrate::parse`).
    #[serde(default)]
    integrate: Option<Value>,
    /// [`ScalarMeta::gates_blur`].
    #[serde(default)]
    gates_blur: bool,
}

impl DescriptorInput {
    fn into_slot(self) -> Result<InputSlot> {
        match self.ty.as_str() {
            "float" | "f32" | "number" => {
                let default = self
                    .default
                    .as_ref()
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                let integrate = match &self.integrate {
                    Some(v) => Integrate::parse(v, &self.name)?,
                    None => None,
                };
                Ok(InputSlot::Scalar {
                    name: self.name,
                    default,
                    meta: ScalarMeta {
                        min: self.min,
                        max: self.max,
                        step: self.step,
                        unit: self.unit,
                        widget: self.widget,
                        ui: self.ui,
                        integrate,
                        gates_blur: self.gates_blur,
                    },
                })
            }
            "color" | "rgba" => {
                let default = match &self.default {
                    Some(v) => parse_color_value(v)
                        .with_context(|| format!("colour default for input {:?}", self.name))?,
                    None => [0.0, 0.0, 0.0, 1.0],
                };
                Ok(InputSlot::Color {
                    name: self.name,
                    default,
                    widget: self.widget,
                    ui: self.ui,
                })
            }
            "image" => {
                let default = match self.default.as_ref().filter(|v| !v.is_null()) {
                    None => None,
                    Some(Value::String(s)) if s == "surface" => Some(ImageDefault::Surface),
                    Some(other) => bail!("image input {:?}: default must be \"surface\", got {other}", self.name),
                };
                Ok(InputSlot::Image { name: self.name, default })
            }
            other => bail!("unsupported input type {other:?} for {:?}", self.name),
        }
    }
}

/// Repository of resolved effect definitions, keyed by the name a scene
/// uses to reference them.
///
/// Built-ins are inserted on construction. Project-local effects are scanned
/// from `<effects_dir>` and re-scanned by the file watcher; an effect with
/// the same name as a built-in shadows the built-in (intentional — lets a
/// project override `hueCycle` without renaming).
pub struct EffectRegistry {
    pub effects: HashMap<String, EffectDef>,
    pub effects_dir: Option<PathBuf>,
    /// Last-seen mtime for the (shader + descriptor) pair of each loaded
    /// user effect, keyed by shader path. Lets [`rescan_disk`] skip
    /// unchanged effects on a directory rescan instead of recompiling every
    /// user pipeline on every save (architecture review v1 #7).
    file_mtimes: HashMap<PathBuf, SystemTime>,
    /// User effects whose folder left disk (deleted or renamed). They stay
    /// resolvable until restart so a scene still referencing one keeps
    /// building, but the catalog no longer lists them.
    gone: HashSet<String>,
    /// A body `effect.upsert` just validated (its one parse, shader-memory P0),
    /// taken by the next load of a file with exactly that text.
    primed: Option<Arc<EffectSource>>,
    /// Why a folder on disk didn't load (a bad descriptor), by effect name: a
    /// scene naming it then hears the reason instead of "unknown effect".
    load_errors: HashMap<String, String>,
}

impl EffectRegistry {
    pub fn new(effects_dir: Option<PathBuf>) -> Self {
        let mut r = Self {
            effects: HashMap::new(),
            effects_dir,
            file_mtimes: HashMap::new(),
            gone: HashSet::new(),
            primed: None,
            load_errors: HashMap::new(),
        };
        for d in built_in_defs() {
            r.effects.insert(d.name.clone(), d);
        }
        let _ = r.rescan_disk();
        r
    }

    /// Re-walk the project-local effects directory. Silent on missing dir.
    /// Surfaces per-effect errors via `log::warn` and skips the offender,
    /// keeping the previous valid definition (and pipeline) in place.
    ///
    /// Returns the pipeline cache keys whose source changed (new effect, or
    /// shader/descriptor edited). Callers use this to selectively invalidate
    /// pipelines instead of nuking the whole user-pipeline cache on every
    /// editor save.
    pub fn rescan_disk(&mut self) -> Vec<String> {
        let mut changed: Vec<String> = Vec::new();
        let Some(dir) = self.effects_dir.clone() else {
            return changed;
        };
        if !dir.exists() {
            return changed;
        }
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(err) => {
                log::warn!("could not read effects dir {}: {err}", dir.display());
                return changed;
            }
        };
        // Folder names as listed — not `Path::exists`, which on a
        // case-insensitive disk still finds `flow/` after a rename to `Flow/`.
        let mut seen: HashSet<String> = HashSet::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let shader_path = path.join("shader.wgsl");
            let descriptor_path = path.join("descriptor.json");
            if !shader_path.exists() {
                continue;
            }
            if let Some(n) = path.file_name().and_then(|s| s.to_str()) {
                seen.insert(n.to_string());
            }

            // Editor saves often fire 2–3 notify events per atomic write
            // (notify emits create + modify + chmod); without this check the
            // user's whole pipeline cache thrashes on each save.
            let mtime = combined_mtime(&shader_path, &descriptor_path);
            if let (Some(new), Some(prev)) = (mtime, self.file_mtimes.get(&shader_path)) {
                if new == *prev {
                    continue;
                }
            }

            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string());
            let Some(name) = name else { continue };

            match load_user_effect(&name, &shader_path, &descriptor_path, &mut self.primed) {
                Ok(def) => {
                    log::info!(
                        "(re)loaded effect {:?} from {}",
                        name,
                        shader_path.display()
                    );
                    if let EffectKind::User { pipeline_key, .. } = &def.kind {
                        changed.push(pipeline_key.clone());
                    }
                    self.load_errors.remove(&name);
                    self.effects.insert(name, def);
                    if let Some(m) = mtime {
                        self.file_mtimes.insert(shader_path, m);
                    }
                }
                Err(err) => {
                    log::warn!(
                        "skipping effect {:?} ({}): {err:#}",
                        name,
                        shader_path.display()
                    );
                    self.load_errors.insert(name, format!("{err:#}"));
                }
            }
        }
        self.mark_gone(&seen);
        self.primed = None;
        changed
    }

    /// What effect `name` would load as with this body and `descriptor` (`None` keeps
    /// the descriptor on disk), built without touching disk: `effect.upsert` checks a
    /// write against the scenes before making it, and a descriptor the loader would
    /// skip is refused there instead of logged after the files changed.
    pub fn candidate(&self, name: &str, wgsl: Arc<EffectSource>, descriptor: Option<&Value>) -> Result<EffectDef> {
        let dir = self.effects_dir.as_ref().context("no effects directory bound")?.join(name);
        let (shader_path, descriptor_path) = (dir.join("shader.wgsl"), dir.join("descriptor.json"));
        let descriptor = match descriptor {
            Some(v) => Some(serde_json::from_value(v.clone()).context("parsing the descriptor")?),
            None if descriptor_path.exists() => Some(read_descriptor(&descriptor_path)?),
            None => None,
        };
        user_effect_def(name, wgsl, descriptor, &shader_path, &descriptor_path)
    }

    /// Hand the next rescan a body already parsed (`effect.upsert` validated it
    /// before writing it), so the edit is parsed once. Unused unless the file
    /// then holds exactly that text; dropped at the end of the next rescan.
    pub fn prime(&mut self, wgsl: Arc<EffectSource>) {
        self.primed = Some(wgsl);
    }

    /// Recompute [`Self::gone`]: user effects whose folder is no longer on
    /// disk. Their mtime entry is dropped so a re-created folder (undo of a
    /// delete) loads again.
    fn mark_gone(&mut self, seen: &HashSet<String>) {
        self.gone.clear();
        for (name, def) in &self.effects {
            if let EffectKind::User { source_path: Some(p), .. } = &def.kind {
                if !seen.contains(name) {
                    self.gone.insert(name.clone());
                    self.file_mtimes.remove(p);
                }
            }
        }
    }

    /// Project-local effects in the catalog (what the operator can click).
    pub fn user_effects(&self) -> impl Iterator<Item = &EffectDef> {
        self.effects.iter().filter_map(|(name, def)| {
            (matches!(def.kind, EffectKind::User { .. }) && !self.gone.contains(name)).then_some(def)
        })
    }

    pub fn resolve_named(&self, name: &str) -> Result<EffectDef> {
        self.effects.get(name).cloned().ok_or_else(|| match self.load_errors.get(name) {
            Some(why) => anyhow!("effect {name:?} didn't load: {why}"),
            None => anyhow!("unknown effect {:?}", name),
        })
    }

    /// §5.5 `effect.describe` payload — one named effect, or the full
    /// catalog sorted by name when `name` is `None`. The single-effect form
    /// includes the WGSL source for user effects (§5.10 — the MCP `effects`
    /// full-depth read serves it to the authoring agent); the catalog form
    /// stays names + inputs only to keep it cheap.
    pub fn describe(&self, name: Option<&str>) -> Result<Value> {
        match name {
            Some(n) => self.resolve_named(n).map(|d| {
                let mut v = describe_def(&d);
                if let EffectKind::User { wgsl, .. } = &d.kind {
                    v["wgsl"] = serde_json::json!(wgsl.body());
                }
                v
            }),
            None => {
                let mut defs: Vec<&EffectDef> = self
                    .effects
                    .iter()
                    .filter(|(name, _)| !self.gone.contains(*name))
                    .map(|(_, d)| d)
                    .collect();
                defs.sort_by(|a, b| a.name.cmp(&b.name));
                Ok(serde_json::json!({
                    "effects": defs.iter().map(|d| describe_def(d)).collect::<Vec<_>>(),
                }))
            }
        }
    }

    /// Build an effect def for an inline `{ inline: true, wgsl: ..., inputs: [...] }`
    /// spec. Doesn't touch the registry — inline effects are one-shot.
    pub fn resolve_inline(&self, spec: &InlineEffectSpec) -> Result<EffectDef> {
        let pipeline_key = format!("inline:{}", short_hash(&spec.wgsl));
        let inputs = parse_inputs(spec.inputs.clone())?;
        check_i_params(&spec.wgsl, &inputs)?;
        let memory = check_memory(&spec.wgsl)?;
        let memory_shape = MemoryShape::parse(spec.memory.as_ref(), memory)?;
        let slots = check_slots(&spec.wgsl)?;
        let soft = SoftReads::of(&spec.wgsl);
        check_blur_gates(&inputs, soft)?;
        let wgsl = EffectSource::new(spec.wgsl.clone());
        let prepare = check_prepare(&wgsl)?;
        let bounds = Bounds::resolve(spec.bounds.as_deref(), &wgsl)?;
        Ok(EffectDef {
            name: spec.name.clone().unwrap_or_else(|| pipeline_key.clone()),
            description: None,
            brief: None,
            audio: None,
            kind: EffectKind::User {
                pipeline_key,
                wgsl,
                source_path: None,
            },
            inputs,
            bounds,
            memory,
            memory_shape,
            slots,
            prepare,
            soft,
        })
    }
}

/// Inline-effect declaration straight off scene.json.
#[derive(Debug, Clone, Deserialize)]
pub struct InlineEffectSpec {
    /// If `false`, treat as built-in lookup by `name`. Required by D15 for
    /// disambiguation; in practice everything we accept here will be true.
    #[serde(default)]
    #[allow(dead_code)]
    pub inline: bool,
    pub wgsl: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    inputs: Vec<DescriptorInput>,
    /// `"region"` | `"canvas"` — see [`Bounds`]; absent = inferred.
    #[serde(default)]
    pub bounds: Option<String>,
    /// shader-memory K13: `{"steps", "scale"}`, as in a descriptor.
    #[serde(default)]
    pub memory: Option<Value>,
}

fn describe_def(def: &EffectDef) -> Value {
    serde_json::json!({
        "name": def.name,
        "description": def.description,
        "brief": def.brief,
        "audio": def.audio,
        "kind": match def.kind {
            EffectKind::BuiltIn { .. } => "builtin",
            EffectKind::User { .. } => "user",
        },
        "bounds": def.bounds.as_str(),
        "memory": def.memory,
        "memory_shape": def.memory.then(|| def.memory_shape.describe()),
        "slots": def.slots,
        "prepare": def.prepare,
        "inputs": def.inputs.iter().map(InputSlot::describe).collect::<Vec<_>>(),
    })
}

/// Descriptor inputs → slots, enforcing the v1 limit of one `image` input
/// per effect (the prelude exposes a single image texture binding).
fn parse_inputs(inputs: Vec<DescriptorInput>) -> Result<Vec<InputSlot>> {
    let slots = inputs
        .into_iter()
        .map(|i| i.into_slot())
        .collect::<Result<Vec<_>>>()?;
    let images = slots
        .iter()
        .filter(|s| matches!(s, InputSlot::Image { .. }))
        .count();
    if images > 1 {
        bail!("an effect may declare at most one `image` input (found {images})");
    }
    Ok(slots)
}

/// shader-memory D1: every `i_param(<n>u)` must name a scalar input that declares
/// `integrate` (`f_param`'s numbering: the n-th scalar). A load error names the dial.
/// Only a literal index is checked; one computed at run time reads 0 on a dial
/// without `integrate`.
fn check_i_params(wgsl: &str, inputs: &[InputSlot]) -> Result<()> {
    let scalars: Vec<&InputSlot> = inputs.iter().filter(|i| matches!(i, InputSlot::Scalar { .. })).collect();
    let mut rest = wgsl;
    while let Some(at) = rest.find("i_param(") {
        let before = rest[..at].chars().next_back();
        let args = &rest[at + "i_param(".len()..];
        rest = args;
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let arg: String = args.chars().take_while(|c| *c != ')').filter(|c| !c.is_whitespace()).collect();
        let Ok(i) = arg.trim_end_matches('u').parse::<usize>() else { continue };
        match scalars.get(i) {
            Some(InputSlot::Scalar { meta, .. }) if meta.integrate.is_some() => {}
            Some(InputSlot::Scalar { name, .. }) => bail!(
                "i_param({i}u) reads dial {name:?}, which doesn't declare \"integrate\" in its descriptor \
                 (add \"integrate\": true, or {{\"clock\": \"bars\"}}; or read it with f_param)"
            ),
            _ => bail!("i_param({i}u): the effect has only {} scalar inputs", scalars.len()),
        }
    }
    Ok(())
}

/// shader-memory K3: does the body define the memory's writer, `fn update(uv)`? A
/// reader without it (`sample_feedback`, `sample_feedback_blur`, `feedback_age`, K13's
/// `load_feedback`, `feedback_texel`) is a load error, and so is
/// an `update` of the wrong shape, each with the fix in the message.
pub(crate) fn check_memory(wgsl: &str) -> Result<bool> {
    let code = strip_wgsl_comments(wgsl);
    let Some(signature) = fn_signature(&code, "update") else {
        for reader in ["sample_feedback", "sample_feedback_blur", "feedback_age", "load_feedback", "feedback_texel"] {
            if calls(&code, reader) {
                bail!(
                    "{reader}() reads the memory `fn update` writes, and this effect defines no update. \
                     Add `fn update(uv: vec2<f32>) -> vec4<f32>` (it returns the picture to keep; \
                     inside it `sample_feedback(uv)` is last frame's), or drop the {reader} call"
                );
            }
        }
        return Ok(false);
    };
    if !shaped(signature, "update", &UV_TO_VEC4) {
        bail!(
            "`fn update` is the memory's writer and must be `fn update(uv: vec2<f32>) -> vec4<f32>` \
             (canvas uv in, the picture to keep out), found `fn {}`",
            signature.trim()
        );
    }
    Ok(true)
}

/// shader-memory K12 (M2): does the body define the slots' writer, `fn tick(i: u32)`?
/// A reader without it (`slot`, `slots_age`) is a load error, and so is a `tick` of
/// the wrong shape, each with the fix in the message (like [`check_memory`]).
pub(crate) fn check_slots(wgsl: &str) -> Result<bool> {
    let code = strip_wgsl_comments(wgsl);
    let Some(signature) = fn_signature(&code, "tick") else {
        for reader in ["slot", "slots_age"] {
            if calls(&code, reader) {
                bail!(
                    "{reader}() reads the slots `fn tick` writes, and this effect defines no tick. \
                     Add `fn tick(i: u32) -> vec4<f32>` (it runs once per slot, i = 0..63, each frame and \
                     returns that slot's new value; inside it `slot(i)` is last frame's), or drop the {reader} call"
                );
            }
        }
        return Ok(false);
    };
    if !shaped(signature, "tick", &["u32)->vec4<f32>", "u32)->vec4f"]) {
        bail!(
            "`fn tick` is the slots' writer and must be `fn tick(i: u32) -> vec4<f32>` \
             (the slot index in, its new value out), found `fn {}`",
            signature.trim()
        );
    }
    Ok(true)
}

/// shader-memory P1, text only: does the body define the bake's writer, `fn prepare`?
/// (`gpu::parse_effect` appends `fs_prepare` on this, before its one parse.)
pub(crate) fn defines_prepare(wgsl: &str) -> bool {
    fn_signature(&strip_wgsl_comments(wgsl), "prepare").is_some()
}

/// shader-memory P1: does the body define `fn prepare(uv)`? A reader without it
/// (`sample_prepared`) is a load error, so is a `prepare` of the wrong shape, and so is
/// one that isn't a pure function of the wall: naga's call graph from `prepare` (on
/// the body's one parse) may not reach a dial, a clip, the memory, the slots, the
/// clock or the audio. Each message names what it reached and the fix.
pub(crate) fn check_prepare(wgsl: &EffectSource) -> Result<bool> {
    let code = strip_wgsl_comments(wgsl);
    let Some(signature) = fn_signature(&code, "prepare") else {
        if calls(&code, "sample_prepared") {
            bail!(
                "sample_prepared() reads the bake `fn prepare` writes, and this effect defines no prepare. \
                 Add `fn prepare(uv: vec2<f32>) -> vec4<f32>` (a pure function of the wall: the surface \
                 readers, region_sdf, the region identity; baked once and shared), or drop the call"
            );
        }
        return Ok(false);
    };
    if !shaped(signature, "prepare", &UV_TO_VEC4) {
        bail!(
            "`fn prepare` is the bake's writer and must be `fn prepare(uv: vec2<f32>) -> vec4<f32>` \
             (canvas uv in, the value to bake out), found `fn {}`",
            signature.trim()
        );
    }
    // A body that doesn't parse fails on its own, with a line.
    if let Ok(parsed) = wgsl.parsed() {
        let reached = crate::prepare::impurities(&parsed.module);
        if !reached.is_empty() {
            bail!(
                "`fn prepare` must be a pure function of the wall, and it reaches {}. A bake runs once \
                 per (shader, box, surface) and is shared by every layer and both legs, so it can't see \
                 dials, clips, memory, slots, time or audio: bake the field, decide in effect() \
                 (read the bake there with sample_prepared and apply the dial or the beat to it)",
                reached.iter().map(|r| format!("`{r}`")).collect::<Vec<_>>().join(", ")
            );
        }
    }
    Ok(true)
}

/// `(uv: vec2<f32>) -> vec4<f32>` in every spelling WGSL allows, after the argument's `:`.
const UV_TO_VEC4: [&str; 4] = ["vec2<f32>)->vec4<f32>", "vec2f)->vec4f", "vec2<f32>)->vec4f", "vec2f)->vec4<f32>"];

/// `signature` ([`fn_signature`]) is `name(<one named arg>: <one of tails>`, whitespace aside.
fn shaped(signature: &str, name: &str, tails: &[&str]) -> bool {
    let flat: String = signature.chars().filter(|c| !c.is_whitespace()).collect();
    flat.strip_prefix(name)
        .and_then(|r| r.strip_prefix('('))
        .and_then(|r| r.split_once(':'))
        .is_some_and(|(arg, rest)| !arg.is_empty() && tails.contains(&rest))
}

/// `fn <name>( … ) -> …` up to its `{`, when the (comment-free) code defines it.
fn fn_signature<'a>(code: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = code;
    while let Some(at) = rest.find("fn") {
        let before = code[..code.len() - rest.len() + at].chars().next_back();
        let after = &rest[at + 2..];
        rest = after;
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') || !after.starts_with(char::is_whitespace) {
            continue;
        }
        let tail = after.trim_start();
        let Some(r) = tail.strip_prefix(name) else { continue };
        if !r.trim_start().starts_with('(') {
            continue;
        }
        return Some(&tail[..tail.find('{').unwrap_or(tail.len())]);
    }
    None
}

/// The (comment-free) code calls `name(`.
fn calls(code: &str, name: &str) -> bool {
    let mut rest = code;
    while let Some(at) = rest.find(name) {
        let before = code[..code.len() - rest.len() + at].chars().next_back();
        let after = &rest[at + name.len()..];
        rest = after;
        if !before.is_some_and(|c| c.is_alphanumeric() || c == '_') && after.trim_start().starts_with('(') {
            return true;
        }
    }
    false
}

fn combined_mtime(shader: &Path, descriptor: &Path) -> Option<SystemTime> {
    let m1 = fs::metadata(shader).and_then(|m| m.modified()).ok()?;
    let m2 = fs::metadata(descriptor).and_then(|m| m.modified()).ok();
    Some(match m2 {
        Some(m2) if m2 > m1 => m2,
        _ => m1,
    })
}

fn load_user_effect(
    name: &str,
    shader_path: &Path,
    descriptor_path: &Path,
    primed: &mut Option<Arc<EffectSource>>,
) -> Result<EffectDef> {
    let text = fs::read_to_string(shader_path)
        .with_context(|| format!("reading {}", shader_path.display()))?;
    let wgsl = match primed.take_if(|p| p.body() == text) {
        Some(p) => p,
        None => EffectSource::new(text),
    };
    let descriptor = descriptor_path.exists().then(|| read_descriptor(descriptor_path)).transpose()?;
    user_effect_def(name, wgsl, descriptor, shader_path, descriptor_path)
}

fn read_descriptor(path: &Path) -> Result<DescriptorFile> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
}

/// A user effect's definition from its body and descriptor, wherever they come from:
/// the files on disk ([`load_user_effect`]) or an upsert not yet written
/// ([`EffectRegistry::candidate`]). The paths name the files in errors and the key.
fn user_effect_def(
    name: &str,
    wgsl: Arc<EffectSource>,
    descriptor: Option<DescriptorFile>,
    shader_path: &Path,
    descriptor_path: &Path,
) -> Result<EffectDef> {
    let (inputs, declared_bounds, (description, brief, audio), declared_memory) = match descriptor {
        Some(parsed) => {
            let notes = (parsed.description, parsed.brief, parsed.audio);
            (parse_inputs(parsed.inputs)?, parsed.bounds, notes, parsed.memory)
        }
        None => (Vec::new(), None, (None, None, None), None),
    };
    check_i_params(&wgsl, &inputs).with_context(|| format!("{}", descriptor_path.display()))?;
    let memory = check_memory(&wgsl).with_context(|| format!("{}", shader_path.display()))?;
    let memory_shape = MemoryShape::parse(declared_memory.as_ref(), memory)
        .with_context(|| format!("{}", descriptor_path.display()))?;
    let slots = check_slots(&wgsl).with_context(|| format!("{}", shader_path.display()))?;
    let soft = SoftReads::of(&wgsl);
    check_blur_gates(&inputs, soft).with_context(|| format!("{}", descriptor_path.display()))?;
    let prepare = check_prepare(&wgsl).with_context(|| format!("{}", shader_path.display()))?;
    let bounds = Bounds::resolve(declared_bounds.as_deref(), &wgsl)
        .with_context(|| format!("{}", descriptor_path.display()))?;
    Ok(EffectDef {
        name: name.to_string(),
        description,
        brief,
        audio,
        kind: EffectKind::User {
            // Content-derived (§5.6): an edit yields a fresh key, so the
            // old pipeline survives in the cache for the live leg.
            pipeline_key: format!("file:{}#{}", shader_path.display(), short_hash(wgsl.body())),
            wgsl,
            source_path: Some(shader_path.to_path_buf()),
        },
        inputs,
        bounds,
        memory,
        memory_shape,
        slots,
        prepare,
        soft,
    })
}

fn built_in_defs() -> Vec<EffectDef> {
    use builtin_id::*;
    // §5.5: built-ins declare UI metadata like any user descriptor would, so
    // `effect.describe` renders controls without guessing ranges.
    let color = |name: &str, default: [f32; 4]| InputSlot::Color {
        name: name.into(),
        default,
        widget: None,
        ui: None,
    };
    vec![
        built_in("tint", TINT, Bounds::Region, vec![color("color", [1.0, 1.0, 1.0, 1.0])]),
        // params_f[0] = phase (driver-supplied, typically clock.bars / clock.phase),
        // params_c[0..3] = palette stops (4-stop palette).
        built_in("hueCycle", HUE_CYCLE, Bounds::Region, vec![
            InputSlot::Scalar {
                name: "phase".into(),
                default: 0.0,
                meta: ScalarMeta::range(0.0, 1.0, 0.001),
            },
            color("color0", [0.1, 0.7, 0.3, 1.0]),
            color("color1", [0.3, 0.9, 0.4, 1.0]),
            color("color2", [0.9, 0.7, 0.2, 1.0]),
            color("color3", [0.6, 0.2, 0.5, 1.0]),
        ]),
        // params_f[0] = envelope (typically audio.onset),
        // params_f[1] = base intensity (low-level always-on tint),
        // params_c[0] = flash color.
        built_in("flash", FLASH, Bounds::Region, vec![
            InputSlot::Scalar {
                name: "envelope".into(),
                default: 0.0,
                meta: ScalarMeta::range(0.0, 1.0, 0.005),
            },
            InputSlot::Scalar {
                name: "base".into(),
                default: 0.0,
                meta: ScalarMeta::range(0.0, 1.0, 0.005),
            },
            color("color", [1.0, 1.0, 1.0, 1.0]),
        ]),
        // Reads the mask at a displaced uv: its edge leaves the region.
        // params_f[0] = amplitude (uv displacement, in normalized units),
        // params_f[1] = frequency,
        // params_f[2] = time (driver),
        // params_c[0] = ink color.
        built_in("wobble", WOBBLE, Bounds::Canvas, vec![
            InputSlot::Scalar {
                name: "amp".into(),
                default: 0.02,
                meta: ScalarMeta::range(0.0, 0.2, 0.001),
            },
            InputSlot::Scalar {
                name: "freq".into(),
                default: 8.0,
                meta: ScalarMeta::range(0.0, 64.0, 0.1),
            },
            InputSlot::Scalar {
                name: "time".into(),
                default: 0.0,
                meta: ScalarMeta {
                    unit: Some("s".into()),
                    ..Default::default()
                },
            },
            color("color", [0.8, 0.4, 0.9, 1.0]),
        ]),
        // C5 reference clip player: the `image` input (HAP clip or still)
        // cut by the mask, params_f[0] = gain.
        built_in("videoClip", VIDEO_CLIP, Bounds::Region, vec![
            InputSlot::Image {
                name: "image".into(),
                default: None,
            },
            InputSlot::Scalar {
                name: "gain".into(),
                default: 1.0,
                meta: ScalarMeta::range(0.0, 2.0, 0.01),
            },
        ]),
    ]
}

/// A built-in's def: no memory, slots or bake, no descriptor notes.
fn built_in(name: &str, effect_id: u32, bounds: Bounds, inputs: Vec<InputSlot>) -> EffectDef {
    EffectDef {
        name: name.into(),
        description: None,
        brief: None,
        audio: None,
        kind: EffectKind::BuiltIn { effect_id },
        inputs,
        bounds,
        memory: false,
        memory_shape: MemoryShape::ONE,
        slots: false,
        prepare: false,
        soft: SoftReads::default(),
    }
}

/// 64-bit FNV-1a — good enough to key the pipeline cache off WGSL source.
fn short_hash(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    /// shader-memory K15, the library's convention: every shipped effect with memory
    /// has a `decay` dial from 0 (gone next frame) to 1 (never fades), so the operator
    /// finds "how long the trails last" in one place.
    #[test]
    fn every_library_memory_effect_has_a_decay_dial() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects");
        let registry = EffectRegistry::new(Some(dir));
        // noisePath's memory is a per-frame scratch table (its span tiles, rewritten whole
        // every frame), not a picture that fades: nothing to decay.
        let memory: Vec<&EffectDef> = registry.user_effects().filter(|d| d.memory && d.name != "noisePath").collect();
        assert!(memory.len() >= 3, "lightTrails, echo, inkBleed: {}", memory.len());
        for def in memory {
            let decay = def.inputs.iter().find_map(|i| match i {
                InputSlot::Scalar { name, meta, .. } if name == "decay" => Some(meta),
                _ => None,
            });
            let meta = decay.unwrap_or_else(|| panic!("{} keeps a memory but has no `decay` dial (K15)", def.name));
            assert_eq!((meta.min, meta.max), (Some(0.0), Some(1.0)), "{}: decay spans 0..1", def.name);
        }
    }

    /// The surface-map trio (effects-library.md, "Authoring conventions"): every library
    /// effect lets the operator pick a conditioning map (`map`, the inspector's picker),
    /// how it acts (`map_mode`) and how much (`map_amount`, 0 = the effect as it was).
    #[test]
    fn every_library_effect_has_the_surface_map_trio() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects");
        let registry = EffectRegistry::new(Some(dir));
        let mut n = 0;
        for def in registry.user_effects() {
            let dial = |want: &str| {
                def.inputs.iter().find_map(|i| match i {
                    InputSlot::Scalar { name, default, meta } if name == want => Some((*default, meta.clone())),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{} has no `{want}` dial (the surface-map trio)", def.name))
            };
            let (_, map) = dial("map");
            let picks = map.ui.as_ref().and_then(|u| u.get("picks")).and_then(|v| v.as_str());
            assert_eq!(picks, Some("map"), "{}: `map` needs \"ui\": {{\"picks\": \"map\"}}", def.name);
            let (_, mode) = dial("map_mode");
            assert!(mode.ui.as_ref().and_then(|u| u.get("options")).is_some(), "{}: `map_mode` needs ui.options", def.name);
            // The range is the contract; the default is authored as 0 (the effect as it was),
            // but the operator's "save defaults" writes this same descriptor (`~/WZRD/effects`
            // is the library) and may keep a map on (ledGrid ships Tint at 1).
            let (amount, meta) = dial("map_amount");
            assert_eq!((meta.min, meta.max), (Some(0.0), Some(1.0)), "{}: map_amount spans 0..1", def.name);
            assert!((0.0..=1.0).contains(&amount), "{}: map_amount default {amount} outside 0..1", def.name);
            n += 1;
        }
        assert!(n >= 50, "only {n} library effects");
    }

    /// shader-memory P1: `prepare` makes an effect a baking one (`effect.describe`
    /// reports it); a `prepare` reaching a dial is a load error naming the dial, on
    /// every load path (`wgsl.validate` / `effect.upsert` before disk, inline, the
    /// library); so are a reader without its writer and a `prepare` of the wrong shape.
    #[test]
    fn a_prepare_must_be_a_pure_function_of_the_wall() {
        let effect = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return sample_prepared(uv, 0.0) * mask; }";
        let body = |prepare: &str| format!("fn prepare(uv: vec2<f32>) -> vec4<f32> {{ {prepare} }}\n{effect}");
        let spec = |wgsl: String| InlineEffectSpec {
            inline: true,
            wgsl,
            name: Some("cells".into()),
            inputs: vec![serde_json::from_value(serde_json::json!({ "name": "size", "type": "float", "default": 1.0 })).unwrap()],
            bounds: None,
            memory: None,
        };
        let registry = EffectRegistry::new(None);
        let ok = registry.resolve_inline(&spec(body("return vec4<f32>(surface_albedo(uv, 0.01), region_sdf(uv));"))).unwrap();
        assert!(ok.prepare && !ok.memory);
        assert_eq!(describe_def(&ok)["prepare"], serde_json::json!(true));

        let dial = body("return vec4<f32>(f_param(0u) * surface_lit(uv, 0.0), 1.0);");
        let err = format!("{:#}", registry.resolve_inline(&spec(dial.clone())).unwrap_err());
        assert!(err.contains("`f_param`") && err.contains("bake the field, decide in effect()"), "{err}");
        let diags = crate::rpc::validate_wgsl(&dial);
        assert!(!diags.ok && diags.diagnostics[0].message.contains("`f_param`"), "refused before disk");
        let time = body("return vec4<f32>(sin(state.time));");
        assert!(format!("{:#}", registry.resolve_inline(&spec(time)).unwrap_err()).contains("`state.time`"));

        let err = check_prepare(&EffectSource::new(effect)).unwrap_err().to_string();
        assert!(err.contains("defines no prepare"), "{err}");
        let err = check_prepare(&EffectSource::new(format!("fn prepare(uv: vec2<f32>) -> f32 {{ return 1.0; }}\n{effect}"))).unwrap_err();
        assert!(err.to_string().contains("must be `fn prepare(uv: vec2<f32>) -> vec4<f32>`"), "{err}");
        // A name that merely starts with it isn't the writer.
        assert!(!check_prepare(&EffectSource::new("fn prepare_rate() -> f32 { return 1.0; }\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(prepare_rate()); }")).unwrap());
    }

    /// shader-memory K3: `update` makes an effect a memory effect; a reader without
    /// it, or an `update` of the wrong shape, is a load error that says what to write.
    #[test]
    fn memory_is_detected_and_readers_need_the_writer() {
        let effect = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return sample_feedback(uv) * mask; }";
        assert!(!check_memory("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }").unwrap());
        let ok = format!("// fn update(x: f32) in a comment doesn't count\nfn  update ( p : vec2f ) -> vec4<f32> {{ return sample_feedback(p); }}\n{effect}");
        assert!(check_memory(&ok).unwrap());
        let err = check_memory(effect).unwrap_err().to_string();
        assert!(err.contains("sample_feedback") && err.contains("fn update(uv: vec2<f32>) -> vec4<f32>"), "{err}");
        let err2 = check_memory("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return load_feedback(vec2<i32>(0)); }").unwrap_err();
        assert!(err2.to_string().contains("load_feedback() reads the memory"), "{err2}");
        let err = check_memory("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(f32(feedback_age())); }").unwrap_err();
        assert!(err.to_string().contains("feedback_age"));
        let err = check_memory(&format!("fn update(uv: vec2<f32>) -> f32 {{ return 1.0; }}\n{effect}")).unwrap_err();
        assert!(err.to_string().contains("must be `fn update(uv: vec2<f32>) -> vec4<f32>`"), "{err}");
        assert!(!check_memory("fn update_rate() -> f32 { return 1.0; }\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(update_rate()); }").unwrap());
    }

    /// shader-memory K12: `tick` gives an effect slots; a reader without it, or a
    /// `tick` of the wrong shape, is a load error that says what to write.
    #[test]
    fn slots_are_detected_and_readers_need_the_writer() {
        let effect = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return slot(0u) * mask; }";
        assert!(!check_slots("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }").unwrap());
        let ok = format!("// fn tick(x: f32) in a comment doesn't count\nfn  tick ( i : u32 ) -> vec4f {{ return slot(i) + 1.0; }}\n{effect}");
        assert!(check_slots(&ok).unwrap());
        let err = check_slots(effect).unwrap_err().to_string();
        assert!(err.contains("slot()") && err.contains("fn tick(i: u32) -> vec4<f32>"), "{err}");
        let err = check_slots("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(f32(slots_age())); }").unwrap_err();
        assert!(err.to_string().contains("slots_age() reads the slots"), "{err}");
        let err = check_slots(&format!("fn tick(i: f32) -> vec4<f32> {{ return vec4<f32>(i); }}\n{effect}")).unwrap_err();
        assert!(err.to_string().contains("must be `fn tick(i: u32) -> vec4<f32>`"), "{err}");
        // Names that merely start with the reserved ones are not readers or writers.
        assert!(!check_slots("fn ticker() -> f32 { return 1.0; }\nfn slot_width() -> f32 { return ticker(); }\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(slot_width()); }").unwrap());

        // From disk: `effect.describe` reports `slots`; a reader without `tick` is refused at load.
        let dir = std::env::temp_dir().join(format!("wzrd_fx_slots_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (name, body) in [("ticks", ok.as_str()), ("reads", effect)] {
            fs::create_dir_all(dir.join(name)).unwrap();
            fs::write(dir.join(name).join("shader.wgsl"), body).unwrap();
        }
        let r = EffectRegistry::new(Some(dir.clone()));
        assert!(r.resolve_named("ticks").unwrap().slots);
        assert_eq!(r.describe(Some("ticks")).unwrap()["slots"], json!(true));
        assert!(r.resolve_named("reads").is_err(), "refused at load");
        let _ = fs::remove_dir_all(&dir);
    }

    use super::*;
    use serde_json::json;

    /// D1: `integrate` parses (true, or {clock, wrap}); `i_param` on a dial without
    /// it is a load error naming the dial.
    #[test]
    fn integrate_parses_and_i_param_is_checked() {
        let spec = |inputs: Value, body: &str| InlineEffectSpec {
            inline: true,
            wgsl: format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>({body}); }}"),
            name: None,
            inputs: serde_json::from_value(inputs).unwrap(),
            bounds: None,
            memory: None,
        };
        let r = EffectRegistry::new(None);
        let inputs = json!([
            { "name": "gain", "type": "float" },
            { "name": "speed", "type": "float", "integrate": { "clock": "bars", "wrap": 1.0 } },
            { "name": "drift", "type": "float", "integrate": true }
        ]);
        let def = r.resolve_inline(&spec(inputs.clone(), "i_param(1u) + i_param( 2u ) + f_param(0u)")).unwrap();
        let metas: Vec<Option<Integrate>> = def.inputs.iter().map(|i| match i {
            InputSlot::Scalar { meta, .. } => meta.integrate,
            _ => None,
        }).collect();
        assert_eq!(metas[0], None);
        assert_eq!(metas[1], Some(Integrate { clock: IntegrateClock::Bars, wrap: Some(1.0) }));
        assert_eq!(metas[2], Some(Integrate { clock: IntegrateClock::Seconds, wrap: None }));
        assert_eq!(def.inputs[1].describe()["integrate"], json!({ "clock": "bars", "wrap": 1.0 }));

        let err = r.resolve_inline(&spec(inputs.clone(), "i_param(0u)")).unwrap_err().to_string();
        assert!(err.contains("\"gain\"") && err.contains("integrate"), "{err}");
        let err = r.resolve_inline(&spec(inputs, "i_param(7u)")).unwrap_err().to_string();
        assert!(err.contains("only 3 scalar"), "{err}");
        for bad in [json!({ "clock": "beats" }), json!({ "wrap": 0 }), json!({ "period": 1 }), json!(3)] {
            let inputs = json!([{ "name": "speed", "type": "float", "integrate": bad }]);
            assert!(r.resolve_inline(&spec(inputs, "mask")).is_err(), "{bad}");
        }
    }

    #[test]
    fn binds_tint_color() {
        let r = EffectRegistry::new(None);
        let def = r.resolve_named("tint").unwrap();
        let layer =
            LayerEffect::from_params(def, &json!({"color": "#ff8000"})).unwrap();
        assert_eq!(layer.scalars.len(), 0);
        assert_eq!(layer.colors.len(), 1);
        let c = layer.colors[0];
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!((c[1] - 128.0 / 255.0).abs() < 1e-6);
        assert!((c[2] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_unknown_effect_name() {
        let r = EffectRegistry::new(None);
        let err = r.resolve_named("xshimmer").unwrap_err();
        assert!(format!("{err:#}").contains("unknown effect"));
    }

    #[test]
    fn rejects_unknown_param_key() {
        let r = EffectRegistry::new(None);
        let def = r.resolve_named("tint").unwrap();
        let err =
            LayerEffect::from_params(def, &json!({"colour": "#fff"})).unwrap_err();
        assert!(format!("{err:#}").contains("has no param"));
    }

    #[test]
    fn describe_includes_ui_metadata() {
        let r = EffectRegistry::new(None);
        let v = r.describe(Some("wobble")).unwrap();
        let inputs = v["inputs"].as_array().unwrap();
        let amp = inputs.iter().find(|i| i["name"] == "amp").unwrap();
        assert_eq!(amp["type"], "float");
        assert!((amp["max"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        let all = r.describe(None).unwrap();
        assert!(all["effects"].as_array().unwrap().len() >= 4);
        assert!(r.describe(Some("nope")).is_err());
    }

    /// shader-memory K13: the descriptor's `"memory"` block. Absent = 1 step at full
    /// scale; K7 (`steps × scale² ≤ 1`) refuses a 4-step full-scale memory with a
    /// message saying what fits; a block without `fn update` is a load error; a bad
    /// file keeps the effect out of the catalog; `effect.describe` reports the shape.
    #[test]
    fn memory_block_parses_and_k7_caps_it() {
        assert_eq!(MemoryShape::parse(None, true).unwrap(), MemoryShape::ONE);
        assert_eq!(MemoryShape::parse(Some(&json!({ "steps": 4, "scale": 0.5 })), true).unwrap(), MemoryShape { steps: 4, scale_code: 1 });
        assert_eq!(MemoryShape::parse(Some(&json!({ "scale": 0.25 })), true).unwrap(), MemoryShape { steps: 1, scale_code: 2 });
        let err = MemoryShape::parse(Some(&json!({ "steps": 4 })), true).unwrap_err().to_string();
        assert!(err.contains("K7") && err.contains("steps × scale² ≤ 1") && err.contains("At scale 1 only 1 step fits"), "{err}");
        for (bad, says) in [
            (json!({ "steps": 5, "scale": 0.25 }), "1–4"),
            (json!({ "steps": 0 }), "1–4"),
            (json!({ "scale": 0.3 }), "1, 0.5 or 0.25"),
            (json!({ "rate": 2 }), "unknown key"),
            (json!(2), "must be an object"),
        ] {
            let err = MemoryShape::parse(Some(&bad), true).unwrap_err().to_string();
            assert!(err.contains(says), "{bad}: {err}");
        }
        let err = MemoryShape::parse(Some(&json!({ "steps": 2, "scale": 0.5 })), false).unwrap_err().to_string();
        assert!(err.contains("defines no `fn update"), "{err}");

        let dir = std::env::temp_dir().join(format!("wzrd_fx_shape_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let update = "fn update(uv: vec2<f32>) -> vec4<f32> { return sample_feedback(uv); }\n";
        let effect = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }";
        for (name, body, memory) in [
            ("sim", format!("{update}{effect}"), json!({ "steps": 4, "scale": 0.5 })),
            ("heavy", format!("{update}{effect}"), json!({ "steps": 4, "scale": 1 })),
            ("plain", effect.to_string(), json!({ "steps": 2, "scale": 0.5 })),
        ] {
            fs::create_dir_all(dir.join(name)).unwrap();
            fs::write(dir.join(name).join("shader.wgsl"), body).unwrap();
            fs::write(dir.join(name).join("descriptor.json"), json!({ "inputs": [], "memory": memory }).to_string()).unwrap();
        }
        let r = EffectRegistry::new(Some(dir.clone()));
        assert_eq!(r.resolve_named("sim").unwrap().memory_shape, MemoryShape { steps: 4, scale_code: 1 });
        assert_eq!(r.describe(Some("sim")).unwrap()["memory_shape"], json!({ "steps": 4, "scale": 0.5 }));
        assert!(r.resolve_named("heavy").is_err() && r.resolve_named("plain").is_err(), "refused at load");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The operator's effect search reads this; nothing errors if it goes missing.
    #[test]
    fn describe_carries_the_descriptor_description() {
        let dir = std::env::temp_dir().join(format!("wzrd_fx_about_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("glow")).unwrap();
        fs::write(
            dir.join("glow/shader.wgsl"),
            "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }",
        )
        .unwrap();
        fs::write(
            dir.join("glow/descriptor.json"),
            r#"{"description": "Soft halo", "brief": "a halo", "audio": "gain", "inputs": []}"#,
        )
        .unwrap();
        let r = EffectRegistry::new(Some(dir.clone()));
        assert_eq!(r.describe(Some("glow")).unwrap()["description"], "Soft halo");
        assert_eq!(r.describe(Some("glow")).unwrap()["brief"], "a halo");
        assert_eq!(r.describe(Some("glow")).unwrap()["audio"], "gain");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A colour's `ui` reaches the inspector like a float's: without it `show_when`
    /// never hid a palette-mode colour and the picker sat there doing nothing.
    #[test]
    fn describe_carries_a_colours_ui_hints() {
        let dir = std::env::temp_dir().join(format!("wzrd_fx_colour_ui_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("dye")).unwrap();
        fs::write(
            dir.join("dye/shader.wgsl"),
            "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(c_param(0u).rgb * f_param(0u), mask); }",
        )
        .unwrap();
        fs::write(
            dir.join("dye/descriptor.json"),
            r##"{"inputs": [{"name": "palette", "type": "float", "default": 0, "min": 0, "max": 1, "step": 1},
                {"name": "color", "type": "color", "default": "#ff0000", "ui": {"show_when": {"palette": [1]}}}]}"##,
        )
        .unwrap();
        let r = EffectRegistry::new(Some(dir.clone()));
        let v = r.describe(Some("dye")).unwrap();
        let colour = v["inputs"].as_array().unwrap().iter().find(|i| i["name"] == "color").unwrap().clone();
        assert_eq!(colour["ui"], json!({"show_when": {"palette": [1]}}));
        let _ = fs::remove_dir_all(&dir);
    }

    /// shader-memory P0: an upsert's validation parse is the one the loader keeps (and
    /// the compiles share), so an edit parses its ~30 KB composed source once.
    #[test]
    fn an_upserted_body_is_parsed_once() {
        let dir = std::env::temp_dir().join(format!("wzrd_fx_primed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("glow")).unwrap();
        let body = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }";
        let mut r = EffectRegistry::new(Some(dir.clone()));
        let (diags, parsed) = crate::rpc::validate_and_parse(body);
        assert!(diags.ok);
        let parsed = parsed.expect("a passing body keeps its parse");
        r.prime(parsed.clone());
        fs::write(dir.join("glow/shader.wgsl"), body).unwrap();
        r.rescan_disk();
        let EffectKind::User { wgsl, .. } = r.resolve_named("glow").unwrap().kind else { panic!("user effect") };
        assert!(Arc::ptr_eq(&wgsl, &parsed), "the loader took the validated parse");
        assert_eq!(r.resolve_named("glow").unwrap().bounds, Bounds::Region, "bounds read the shared parse");
        // A file that differs from the primed text parses on its own.
        r.prime(parsed.clone());
        fs::write(dir.join("glow/shader.wgsl"), format!("{body}\n")).unwrap();
        let _ = fs::remove_file(dir.join("glow/descriptor.json"));
        r.file_mtimes.clear();
        r.rescan_disk();
        let EffectKind::User { wgsl, .. } = r.resolve_named("glow").unwrap().kind else { panic!("user effect") };
        assert!(!Arc::ptr_eq(&wgsl, &parsed));
        assert!(r.primed.is_none(), "a rescan drops an unused prime");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn removed_or_renamed_effect_leaves_catalog_but_stays_resolvable() {
        let dir = std::env::temp_dir().join(format!("wzrd_fx_gone_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("glow")).unwrap();
        fs::write(
            dir.join("glow/shader.wgsl"),
            "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }",
        )
        .unwrap();
        let listed = |r: &EffectRegistry| -> Vec<String> {
            r.describe(None).unwrap()["effects"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["name"].as_str().unwrap().to_string())
                .collect()
        };
        let mut r = EffectRegistry::new(Some(dir.clone()));
        assert!(listed(&r).contains(&"glow".to_string()));

        fs::rename(dir.join("glow"), dir.join("halo")).unwrap();
        r.rescan_disk();
        let names = listed(&r);
        assert!(!names.contains(&"glow".to_string()) && names.contains(&"halo".to_string()));
        assert!(r.resolve_named("glow").is_ok(), "a scene still naming it keeps building");

        // Undo: the folder comes back and is listed again.
        fs::rename(dir.join("halo"), dir.join("glow")).unwrap();
        r.rescan_disk();
        assert!(listed(&r).contains(&"glow".to_string()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_image_param() {
        let r = EffectRegistry::new(None);
        let def = r.resolve_named("videoClip").unwrap();
        let b = LayerEffect::from_params(
            def.clone(),
            &json!({ "image": { "clip": "generated/a.mov" }, "gain": 0.5 }),
        )
        .unwrap();
        let img = b.image.unwrap();
        assert_eq!(img.clip, "generated/a.mov");
        assert_eq!(img.place.placement, ImagePlacement::Region); // C5 default
        assert_eq!(img.place.fit, ImageFit::Contain);
        assert_eq!((img.window, img.restart), (ClipWindow::FULL, false));
        assert_eq!(img.rate, 1.0);
        assert_eq!(b.scalars.len(), 1); // the image takes no uniform slot

        let b = LayerEffect::from_params(
            def.clone(),
            &json!({ "image": { "clip": "x.png", "placement": "canvas", "rate": -0.5 } }),
        )
        .unwrap();
        let img = b.image.unwrap();
        assert_eq!((img.place.placement, img.rate), (ImagePlacement::Canvas, -0.5));

        assert!(LayerEffect::from_params(def.clone(), &json!({})).unwrap().image.is_none());

        // A feed is its own key and takes nothing else: no clip for fork.rs or
        // relink.rs to rewrite, no placement to get wrong.
        let img = LayerEffect::from_params(def.clone(), &json!({ "image": { "feed": "crowd" } }))
            .unwrap()
            .image
            .unwrap();
        assert_eq!((img.feed.as_deref(), img.clip.as_str()), (Some("crowd"), ""));
        assert_eq!(img.place, ImagePlace::canvas_stretch());
        for bad in [
            json!({ "image": { "feed": "" } }),
            json!({ "image": { "feed": 3 } }),
            json!({ "image": { "feed": "crowd", "clip": "x.mov" } }),
            json!({ "image": { "feed": "crowd", "fit": "fill" } }),
        ] {
            assert!(LayerEffect::from_params(def.clone(), &bad).is_err(), "{bad}");
        }
        for bad in [
            json!({ "image": "x.mov" }),
            json!({ "image": { "clip": "" } }),
            json!({ "image": { "clip": "x.mov", "placment": "canvas" } }),
            json!({ "image": { "clip": "x.mov", "placement": "fill" } }),
        ] {
            assert!(LayerEffect::from_params(def.clone(), &bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn descriptor_allows_one_image_input() {
        let one: Vec<DescriptorInput> =
            serde_json::from_value(json!([{ "name": "image", "type": "image" }])).unwrap();
        let slots = parse_inputs(one).unwrap();
        assert!(matches!(&slots[0], InputSlot::Image { name, .. } if name == "image"));
        assert_eq!(slots[0].describe()["type"], "image");
        let two: Vec<DescriptorInput> = serde_json::from_value(json!([
            { "name": "a", "type": "image" },
            { "name": "b", "type": "image" }
        ]))
        .unwrap();
        assert!(parse_inputs(two).is_err());
    }

    /// §2.4 output bounds inference: only a body that scales by its own
    /// `mask` argument (and reads the mask nowhere else) is clipped.
    #[test]
    fn bounds_inference_is_conservative() {
        let fx = |body: &str| format!("fn effect(uv: vec2<f32>, m: f32) -> vec4<f32> {{ {body} }}");
        assert_eq!(Bounds::infer(&fx("return vec4<f32>(uv, 0.0, 1.0) * m;")), Bounds::Region);
        // Mentioning sample_mask in a comment doesn't count.
        assert_eq!(Bounds::infer(&fx("// sample_mask(uv)\nreturn vec4<f32>(m);")), Bounds::Region);
        // Displaced mask read, direct atlas read, mask ignored, unparseable.
        assert_eq!(Bounds::infer(&fx("return vec4<f32>(sample_mask(uv + 0.1) * m);")), Bounds::Canvas);
        assert_eq!(
            Bounds::infer(&fx("return textureSampleLevel(mask_atlas, mask_sampler, uv, 0, 0.0) * m;")),
            Bounds::Canvas
        );
        assert_eq!(Bounds::infer(&fx("return vec4<f32>(uv, 0.0, 1.0);")), Bounds::Canvas);
        // Region distance read away from the pixel is an outer glow; the inset is 0 outside.
        assert_eq!(Bounds::infer(&fx("return vec4<f32>(smoothstep(0.02, 0.0, abs(region_sdf(uv)))) * m;")), Bounds::Canvas);
        assert_eq!(Bounds::infer(&fx("return vec4<f32>(region_inset(uv)) * m;")), Bounds::Region);
        assert_eq!(Bounds::infer("fn effect("), Bounds::Canvas);
        // Declared wins either way; junk is an error.
        assert_eq!(Bounds::resolve(Some("canvas"), &EffectSource::new(fx("return vec4<f32>(m);"))).unwrap(), Bounds::Canvas);
        assert_eq!(Bounds::resolve(Some("region"), &EffectSource::new(fx("return vec4<f32>(1.0);"))).unwrap(), Bounds::Region);
        assert!(Bounds::resolve(Some("bbox"), &EffectSource::new("")).is_err());
        // Built-ins: only wobble (displaced mask) shades the canvas.
        let r = EffectRegistry::new(None);
        for (name, b) in [("tint", Bounds::Region), ("videoClip", Bounds::Region), ("wobble", Bounds::Canvas)] {
            assert_eq!(r.resolve_named(name).unwrap().bounds, b, "{name}");
        }
    }

    #[test]
    fn parses_driver_scalar() {
        let r = EffectRegistry::new(None);
        let def = r.resolve_named("hueCycle").unwrap();
        let layer = LayerEffect::from_params(
            def,
            &json!({ "phase": { "driver": "clock.bars", "n": 8 } }),
        )
        .unwrap();
        assert!(matches!(layer.scalars[0], ScalarValue::Driver(_)));
    }
}
