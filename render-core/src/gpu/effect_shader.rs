//! An effect's shader: composing a body with the prelude and the entries it
//! needs (`fs_update` / `fs_tick` / `fs_prepare`), the one naga parse every
//! reader shares (`EffectSource`), and the render pipelines built from it.

use super::*;
use crate::scene::BlendMode;

/// An effect's pipelines, from one shader module: `fs_main` into the composite,
/// `fs_update` into its memory when the body defines `fn update(uv)` (shader-memory
/// K1), `fs_tick` into its slots when it defines `fn tick(i)` (K12), `fs_prepare` into
/// its bake when it defines `fn prepare(uv)` (P1). Derefs to the composite pipeline,
/// so a draw reads like any pipeline.
pub struct EffectPipeline {
    /// `fs_main` blending `add`: every stage, master effect and thumbnail, and a
    /// layer on the default blend.
    pub draw: wgpu::RenderPipeline,
    /// `fs_main` under the other blend modes ([`Self::composite`]), built on first
    /// need from the same module: only the blend state differs, so the OS shader
    /// cache the first build filled makes each one about 0.5 ms (`warm.rs`).
    blended: [std::sync::OnceLock<wgpu::RenderPipeline>; 4],
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    label: String,
    pub update: Option<wgpu::RenderPipeline>,
    pub tick: Option<wgpu::RenderPipeline>,
    /// `fs_prepare` into a bake (shader-memory P1), when the body defines `fn prepare`.
    pub prepare: Option<wgpu::RenderPipeline>,
    /// `fs_soften` into the layer's soft image, when the body defines `fn blur_source`
    /// (without one the engine's own `soften_pipeline` copies the layer's `image`).
    pub soften: Option<wgpu::RenderPipeline>,
}

impl EffectPipeline {
    /// The composite pipeline for a layer blending `mode`.
    pub fn composite(&self, device: &wgpu::Device, mode: BlendMode) -> &wgpu::RenderPipeline {
        let i = match mode {
            BlendMode::Add => return &self.draw,
            BlendMode::Lighten => 0,
            BlendMode::Screen => 1,
            BlendMode::Multiply => 2,
            // The same state: luma differs only in the alpha `fs_main` writes.
            BlendMode::Alpha | BlendMode::Luma => 3,
        };
        self.blended[i].get_or_init(|| {
            let name = format!("effect pipeline [{}] fs_main {mode:?}", self.label);
            fullscreen_pipeline(device, &name, &self.layout, &self.shader, "vs_main", "fs_main", COMPOSITE_FORMAT, Some(blend_state(mode)))
        })
    }
}

/// A layer's blend as a fixed-function state over premultiplied RGBA (`src` is the
/// effect's output times the layer fader, `α` its alpha). See [`BlendMode`].
pub fn blend_state(mode: BlendMode) -> wgpu::BlendState {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    let add = |src_factor, dst_factor| C { src_factor, dst_factor, operation: Op::Add };
    let over = add(F::One, F::OneMinusSrcAlpha);
    let (color, alpha) = match mode {
        // Additive blending: the load-bearing decision behind the whole
        // "scene-aware additive projection-mapping" thesis (architecture review
        // v1 #1). Dark pixels stay dark on the projector and stacked layers
        // genuinely add light. The Rgba16Float composite (`COMPOSITE_FORMAT`)
        // makes overdrive safe; the final sRGB swapchain write clamps to [0, 1].
        BlendMode::Add => (add(F::One, F::One), add(F::One, F::One)),
        // Min/Max ignore the factors, and WebGPU requires them to be One.
        BlendMode::Lighten => {
            let max = C { src_factor: F::One, dst_factor: F::One, operation: Op::Max };
            (max, max)
        }
        BlendMode::Screen => (add(F::One, F::OneMinusSrc), over),
        BlendMode::Multiply => (add(F::Dst, F::OneMinusSrcAlpha), add(F::Zero, F::One)),
        BlendMode::Alpha | BlendMode::Luma => (over, over),
    };
    wgpu::BlendState { color, alpha }
}

impl std::ops::Deref for EffectPipeline {
    type Target = wgpu::RenderPipeline;
    fn deref(&self) -> &wgpu::RenderPipeline {
        &self.draw
    }
}

/// One parse of an effect body (shader-memory P0): the composed source, naga's module
/// and what the readers derive from it. Every reader of a body shares this instead of
/// parsing the ~30 KB composed source again: `rpc::validate_wgsl`, bounds inference
/// (`effects::Bounds`), the memory entry, and wgpu itself (`ShaderSource::Naga`).
pub struct ParsedEffect {
    /// prelude + body + main (+ `fs_update` when the body defines `fn update`, +
    /// `fs_tick` when it defines `fn tick`).
    pub source: String,
    pub module: naga::Module,
    /// The body defines `fn update` (K3), so `fs_update` is in `source`.
    pub memory: bool,
    /// The body defines `fn tick` (K12), so `fs_tick` is in `source`.
    pub slots: bool,
    /// The body defines `fn prepare` (P1), so `fs_prepare` is in `source`.
    pub prepare: bool,
    /// The body defines `fn blur_source`, so its `fs_soften` is in `source`.
    pub blur_source: bool,
    /// `fn effect`'s `mask` argument feeds something (naga's ref counts): what
    /// `Bounds::infer` reads.
    pub mask_used: bool,
}

impl std::fmt::Debug for ParsedEffect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParsedEffect")
            .field("memory", &self.memory)
            .field("slots", &self.slots)
            .field("prepare", &self.prepare)
            .field("mask_used", &self.mask_used)
            .finish()
    }
}

/// Why naga refused an effect body: it doesn't parse, or it parses but fails
/// validation (a type error such as `vec2 * vec4`, which only the validator sees).
/// Carries the composed source its spans index into.
#[derive(Debug)]
pub struct ShaderRefusal {
    error: NagaRefusal,
    source: String,
}

#[derive(Debug)]
enum NagaRefusal {
    Parse(naga::front::wgsl::ParseError),
    Invalid(Box<naga::WithSpan<naga::valid::ValidationError>>),
}

/// A [`ShaderRefusal`] in the author's own lines: `line`/`col` in the body (an error
/// in an imported module lands on its `#import` line), `None` when it sits in the
/// engine's wrapper (a misshapen `fn effect`).
#[derive(Debug, Clone)]
pub struct BodyError {
    pub line: Option<u32>,
    pub col: Option<u32>,
    pub message: String,
}

impl ShaderRefusal {
    /// naga's own report over the composed source (logs, the pipeline build).
    pub fn emit(&self) -> String {
        match &self.error {
            NagaRefusal::Parse(e) => e.emit_to_string(&self.source),
            NagaRefusal::Invalid(e) => e.emit_to_string(&self.source),
        }
    }

    /// Located in `body`'s lines. A parse error is placed by its first (primary)
    /// label; a validation error by its narrowest span in the body, since it also
    /// spans the whole enclosing function.
    pub fn locate(&self, body: &str) -> BodyError {
        let composed = self.source.as_str();
        let (message, spans): (String, Vec<naga::Span>) = match &self.error {
            NagaRefusal::Parse(e) => {
                let first = e.labels().next();
                let detail = first.map(|(_, t)| t).filter(|t| !t.is_empty() && !e.message().contains(*t));
                let message = match detail {
                    Some(t) => format!("{}: {t}", e.message()),
                    None => e.message().to_string(),
                };
                (message, first.map(|(span, _)| span).into_iter().collect())
            }
            NagaRefusal::Invalid(e) => (error_chain(e.as_ref()), e.spans().map(|(span, _)| *span).collect()),
        };
        let origins: Vec<(usize, LineOrigin, u32)> = spans
            .iter()
            .filter(|span| span.is_defined())
            .filter_map(|span| {
                let at = span.location(composed);
                Some((span.to_range()?.len(), line_origin(body, at.line_number), at.line_position))
            })
            .collect();
        let in_body = origins
            .iter()
            .filter_map(|&(len, origin, col)| match origin {
                LineOrigin::Body(line) => Some((len, line, col)),
                _ => None,
            })
            .min();
        if let Some((_, line, col)) = in_body {
            let message = explain_error(body, LineOrigin::Body(line), &message);
            return BodyError { line: Some(line), col: Some(col), message };
        }
        if let Some(module) = origins.iter().map(|o| o.1).find(|o| matches!(o, LineOrigin::Module(..))) {
            let LineOrigin::Module(name, _) = module else { unreachable!() };
            let import = body.lines().position(|l| l.trim_start().starts_with("#import") && l.contains(name));
            let message = explain_error(body, module, &message);
            return BodyError { line: import.map(|i| i as u32 + 1), col: import.map(|_| 1), message };
        }
        BodyError {
            line: None,
            col: None,
            message: format!("{message} (in the engine's wrapper around the shader: check `fn effect`'s signature)"),
        }
    }
}

/// naga's validation errors say what's wrong only down their `source` chain.
fn error_chain(e: &dyn std::error::Error) -> String {
    let mut message = e.to_string();
    let mut cause = e.source();
    while let Some(c) = cause {
        message.push_str(": ");
        message.push_str(&c.to_string());
        cause = c.source();
    }
    message
}

/// Parse a body once: compose ([`compose_shader`] + the entries it needs), parse, and
/// validate. Either failing refuses the body ([`ShaderRefusal`]): wgpu validates the
/// same module, so a body that passes here is one the device accepts. The validator
/// runs with `Capabilities::empty()`; the engine's device (`Features::empty()`, render
/// rule 1) adds only the downlevel cube-array and per-sample-shading capabilities,
/// which no effect uses, so this matches what the engine compiles on every backend.
pub fn parse_effect(body: &str) -> std::result::Result<ParsedEffect, ShaderRefusal> {
    // Text detection (comment-free, `effects::check_memory`) decides the entry before
    // the one parse; an `update` of the wrong shape is a load error there.
    let memory = crate::effects::check_memory(body).unwrap_or(false);
    let slots = crate::effects::check_slots(body).unwrap_or(false);
    // The same for the bake's writer (P1): its purity is checked on this parse
    // (`effects::check_prepare`).
    let prepare = crate::effects::defines_prepare(body);
    let mut source = compose_shader(body);
    if memory {
        source.push('\n');
        source.push_str(UPDATE_WGSL);
    }
    if slots {
        source.push('\n');
        source.push_str(TICK_WGSL);
    }
    if prepare {
        source.push('\n');
        source.push_str(PREPARE_WGSL);
    }
    let blur_source = crate::effects::defines_blur_source(body);
    if blur_source {
        source.push('\n');
        source.push_str(BLUR_SOURCE_WGSL);
    }
    let module = match naga::front::wgsl::parse_str(&source) {
        Ok(m) => m,
        Err(e) => return Err(ShaderRefusal { error: NagaRefusal::Parse(e), source }),
    };
    let info = match naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
    {
        Ok(info) => info,
        Err(e) => return Err(ShaderRefusal { error: NagaRefusal::Invalid(Box::new(e)), source }),
    };
    let mask_used = effect_mask_used(&module, &info);
    Ok(ParsedEffect { source, module, memory, slots, prepare, blur_source, mask_used })
}

/// Does `fn effect`'s second argument feed anything?
pub(super) fn effect_mask_used(module: &naga::Module, info: &naga::valid::ModuleInfo) -> bool {
    let Some((handle, func)) = module.functions.iter().find(|(_, f)| f.name.as_deref() == Some("effect")) else {
        return false;
    };
    let fi = &info[handle];
    func.expressions
        .iter()
        .any(|(h, e)| matches!(e, naga::Expression::FunctionArgument(1)) && fi[h].ref_count > 0)
}

/// An effect body with its one parse, made on first need and shared by every clone
/// of the `EffectDef` that holds it (and by the background compiler). Never cached
/// by content: an edit is a new `EffectSource`, so it pays exactly one parse.
pub struct EffectSource {
    pub(super) body: String,
    pub(super) parsed: std::sync::OnceLock<std::result::Result<Arc<ParsedEffect>, String>>,
}

impl std::fmt::Debug for EffectSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectSource").field("bytes", &self.body.len()).finish()
    }
}

impl std::ops::Deref for EffectSource {
    type Target = str;
    fn deref(&self) -> &str {
        &self.body
    }
}

impl EffectSource {
    pub fn new(body: impl Into<String>) -> Arc<Self> {
        Arc::new(Self { body: body.into(), parsed: std::sync::OnceLock::new() })
    }

    /// A body already parsed (`rpc::validate_wgsl`'s parse, handed to the loader).
    pub fn with_parse(body: impl Into<String>, parsed: ParsedEffect) -> Arc<Self> {
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(Ok(Arc::new(parsed)));
        Arc::new(Self { body: body.into(), parsed: cell })
    }

    pub fn body(&self) -> &str {
        &self.body
    }

    /// The parse, made on the first call. `Err` is naga's message, emitted.
    pub fn parsed(&self) -> std::result::Result<&Arc<ParsedEffect>, &str> {
        self.parsed
            .get_or_init(|| parse_effect(&self.body).map(Arc::new).map_err(|r| r.emit()))
            .as_ref()
            .map_err(String::as_str)
    }
}

/// Create the render pipeline(s) of an effect from its one parse: `fs_main`, plus
/// `fs_update` for a memory effect. wgpu gets naga's module (`ShaderSource::Naga`), so
/// it doesn't parse the WGSL again; a body that failed to parse never reaches the
/// device (a clean error with file:line instead of a device-level panic).
pub(crate) fn build_effect_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    label: &str,
    effect: &EffectSource,
) -> Result<EffectPipeline> {
    let parsed = effect.parsed().map_err(|msg| {
        let hint = if msg.contains("redefinition") {
            "\n(a name defined twice: the effect prelude reserves its own (the surface reads, `MAP_*`, the wall model's `wall_*`, `sample_feedback`…), and an `#import`ed module takes every name it defines; rename yours)"
        } else if msg.contains("fs_update") || msg.contains("update(") {
            "\n(`fn update` is the memory's writer: it must be `fn update(uv: vec2<f32>) -> vec4<f32>`)"
        } else if msg.contains("fs_tick") || msg.contains("tick(") {
            "\n(`fn tick` is the slots' writer: it must be `fn tick(i: u32) -> vec4<f32>`)"
        } else if msg.contains("fs_soften") || msg.contains("blur_source(") {
            "\n(`fn blur_source` is the picture `sample_image_blur` blurs: it must be `fn blur_source(uv: vec2<f32>) -> vec4<f32>`)"
        } else {
            ""
        };
        anyhow::anyhow!("WGSL refused in {label}: {msg}{hint}")
    })?;
    let (memory, slots) = (parsed.memory, parsed.slots);

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&format!("effect shader [{label}]")),
        source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(parsed.module.clone())),
    });

    let pipeline = |vertex: &str, entry: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
        let name = format!("effect pipeline [{label}] {entry}");
        fullscreen_pipeline(device, &name, pipeline_layout, &shader, vertex, entry, format, blend)
    };
    let draw = pipeline("vs_main", "fs_main", COMPOSITE_FORMAT, Some(blend_state(BlendMode::Add)));
    // The memory is replaced, never blended: what `update` returns is the picture.
    // `vs_update` carries the draw's instance index (steps still to run this frame, K13).
    let update = memory.then(|| pipeline("vs_update", "fs_update", MEMORY_FORMAT, None));
    // The slots too (K12): `Rgba32Float` is renderable but never blendable in core.
    let tick = slots.then(|| pipeline("vs_tick", "fs_tick", SLOTS_FORMAT, None));
    // A bake is replaced too, tile by tile (P2).
    let prepare = parsed.prepare.then(|| pipeline("vs_main", "fs_prepare", PREPARED_FORMAT, None));
    // The soft image is replaced each frame, like a memory.
    let soften = parsed.blur_source.then(|| pipeline("vs_main", "fs_soften", COMPOSITE_FORMAT, None));
    Ok(EffectPipeline {
        draw,
        blended: Default::default(),
        shader,
        layout: pipeline_layout.clone(),
        label: label.to_string(),
        update,
        tick,
        prepare,
        soften,
    })
}

/// The prelude every effect compiles against: the catalog's `MAP_*` constants,
/// `effect_prelude.wgsl` and the wall model (`surface_albedo` calls `wall_albedo`).
/// Every name in it is reserved: a shader redefining one fails to compile.
pub(super) fn full_prelude() -> &'static str {
    static PRELUDE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "{}\n{PRELUDE_WGSL}\n{}",
            crate::surface::map_constants_wgsl(),
            crate::wall_model::WALL_MODEL_WGSL
        )
    });
    &PRELUDE
}

/// Newlines in the prelude: a body line `n` is line `n + this + 1` of the composed
/// shader (what turns a naga error back into the author's line; [`line_origin`] does
/// it for any line).
pub fn prelude_newlines() -> u32 {
    full_prelude().bytes().filter(|b| *b == b'\n').count() as u32
}

/// The shared modules a body pulls in with `#import <name>` on a line of its own
/// (`shaders/modules/<name>.wgsl`, compiled into the engine): hashes, noise, colour, SDFs…
/// A module may import others; each lands once. Their text goes *after* the entry
/// points (WGSL module scope has no order), so the body's line numbers never move.
/// Every name a module defines is taken in a shader that imports it, like a prelude
/// name; a shader that imports nothing compiles exactly as before.
///
/// A module is plain helpers: it never defines `update` / `tick` / `prepare` /
/// `blur_source` and never reads the mask, the memory, the slots, the bake or a
/// blurred image, so the text checks on a body (`effects::check_memory`, `Bounds`,
/// `SoftReads`) need not look inside one (`gpu::tests` holds the modules to it).
const LIB_SOURCES: &[(&str, &str)] = &[
    ("clip", include_str!("../shaders/modules/clip.wgsl")),
    ("color", include_str!("../shaders/modules/color.wgsl")),
    ("glyphs", include_str!("../shaders/modules/glyphs.wgsl")),
    ("hash", include_str!("../shaders/modules/hash.wgsl")),
    ("light", include_str!("../shaders/modules/light.wgsl")),
    ("maps", include_str!("../shaders/modules/maps.wgsl")),
    ("noise", include_str!("../shaders/modules/noise.wgsl")),
    ("sdf", include_str!("../shaders/modules/sdf.wgsl")),
    ("space", include_str!("../shaders/modules/space.wgsl")),
    ("time", include_str!("../shaders/modules/time.wgsl")),
];

struct LibModule {
    name: &'static str,
    /// The module's text, its own `#import` lines blanked.
    source: String,
    /// What it imports.
    imports: Vec<&'static str>,
}

fn lib() -> &'static [LibModule] {
    static LIB: std::sync::LazyLock<Vec<LibModule>> = std::sync::LazyLock::new(|| {
        LIB_SOURCES
            .iter()
            .map(|&(name, text)| {
                let mut imports = Vec::new();
                let source = blank_imports(text, &mut imports).into_owned();
                LibModule { name, source, imports }
            })
            .collect()
    });
    &LIB
}

/// The modules `#import` knows, by name.
pub fn lib_module_names() -> impl Iterator<Item = &'static str> {
    LIB_SOURCES.iter().map(|m| m.0)
}

/// Every module's text: part of what a compiled effect is made of (the probe's
/// verdict stamp hashes it beside the prelude).
pub fn lib_sources() -> impl Iterator<Item = &'static str> {
    LIB_SOURCES.iter().map(|m| m.1)
}

/// The word after `#import` on a line that holds nothing else (a trailing `;` or
/// `//` comment aside).
fn import_word(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("#import")?;
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let word = rest.split("//").next().unwrap_or("").trim().trim_end_matches(';').trim_end();
    (!word.is_empty() && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(word)
}

/// `text` with every `#import <known module>` line blanked (the line stays, empty),
/// the modules added to `found` once each. A line naming no module is left as it is:
/// naga then fails on that very line, and [`explain_error`] says why.
fn blank_imports<'a>(text: &'a str, found: &mut Vec<&'static str>) -> std::borrow::Cow<'a, str> {
    if !text.contains("#import") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let module = import_word(line).and_then(|w| LIB_SOURCES.iter().find(|m| m.0 == w));
        match module {
            Some(&(name, _)) => {
                if !found.contains(&name) {
                    found.push(name);
                }
                if line.ends_with('\n') {
                    out.push('\n');
                }
            }
            None => out.push_str(line),
        }
    }
    std::borrow::Cow::Owned(out)
}

/// A body with its imports resolved: the body as it compiles (import lines blanked)
/// and the modules to append, each once, a module's own imports after it.
fn resolve_imports(body: &str) -> (std::borrow::Cow<'_, str>, Vec<&'static LibModule>) {
    let mut names = Vec::new();
    let body = blank_imports(body, &mut names);
    let mut k = 0;
    while k < names.len() {
        if let Some(m) = lib().iter().find(|m| m.name == names[k]) {
            for dep in &m.imports {
                if !names.contains(dep) {
                    names.push(dep);
                }
            }
        }
        k += 1;
    }
    let modules = names.iter().filter_map(|n| lib().iter().find(|m| m.name == *n)).collect();
    (body, modules)
}

pub fn compose_shader(effect_body: &str) -> String {
    let prelude = full_prelude();
    let (body, modules) = resolve_imports(effect_body);
    let lib_len: usize = modules.iter().map(|m| m.source.len() + 1).sum();
    let mut s = String::with_capacity(prelude.len() + body.len() + MAIN_WGSL.len() + lib_len + 4);
    s.push_str(prelude);
    s.push('\n');
    s.push_str(&body);
    s.push('\n');
    s.push_str(MAIN_WGSL);
    for m in modules {
        s.push('\n');
        s.push_str(&m.source);
    }
    s
}

/// Where a line of the composed shader comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineOrigin {
    /// The author's body, at this line (1-based).
    Body(u32),
    /// An imported module, at this line of it.
    Module(&'static str, u32),
    /// The prelude or an entry point: the engine's own text.
    Engine,
}

/// Line `composed_line` (1-based) of what [`compose_shader`] (or [`parse_effect`])
/// makes of `body`: prelude, `\n`, body, `\n`, main, then `\n` + each module.
pub fn line_origin(body: &str, composed_line: u32) -> LineOrigin {
    let lines = |s: &str| s.bytes().filter(|b| *b == b'\n').count() as u32 + 1;
    let Some(line) = composed_line.checked_sub(prelude_newlines() + 1).filter(|l| *l >= 1) else {
        return LineOrigin::Engine;
    };
    let body_lines = lines(body);
    if line <= body_lines {
        return LineOrigin::Body(line);
    }
    let mut line = line - body_lines;
    let main_lines = lines(MAIN_WGSL);
    if line <= main_lines {
        return LineOrigin::Engine;
    }
    line -= main_lines;
    for m in resolve_imports(body).1 {
        let n = lines(&m.source);
        if line <= n {
            return LineOrigin::Module(m.name, line);
        }
        line -= n;
    }
    LineOrigin::Engine
}

/// A compile error's message with what the author needs when it is about an import:
/// a `#import` line naming no module (naga fails on the line itself), or an error
/// that lands inside a module (a name the shader and the module both define).
pub fn explain_error(body: &str, origin: LineOrigin, message: &str) -> String {
    match origin {
        LineOrigin::Body(n) => {
            let line = body.lines().nth(n as usize - 1).unwrap_or("");
            if line.trim_start().starts_with("#import") {
                let known: Vec<&str> = lib_module_names().collect();
                return format!(
                    "`{}` names no shader module. `#import <name>` goes on a line of its own, and <name> is one of: {}",
                    line.trim(),
                    known.join(", ")
                );
            }
            message.to_string()
        }
        LineOrigin::Module(name, n) => format!(
            "{message} (at line {n} of the imported module `{name}`: your shader defines a name the module \
             defines too. Rename yours, or drop the `#import {name}` and keep your own)"
        ),
        LineOrigin::Engine => message.to_string(),
    }
}
