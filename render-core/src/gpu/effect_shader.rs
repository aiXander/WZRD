//! An effect's shader: composing a body with the prelude and the entries it
//! needs (`fs_update` / `fs_tick` / `fs_prepare`), the one naga parse every
//! reader shares (`EffectSource`), and the render pipelines built from it.

use super::*;

/// An effect's pipelines, from one shader module: `fs_main` into the composite,
/// `fs_update` into its memory when the body defines `fn update(uv)` (shader-memory
/// K1), `fs_tick` into its slots when it defines `fn tick(i)` (K12), `fs_prepare` into
/// its bake when it defines `fn prepare(uv)` (P1). Derefs to the composite pipeline,
/// so a draw reads like any pipeline.
pub struct EffectPipeline {
    pub draw: wgpu::RenderPipeline,
    pub update: Option<wgpu::RenderPipeline>,
    pub tick: Option<wgpu::RenderPipeline>,
    /// `fs_prepare` into a bake (shader-memory P1), when the body defines `fn prepare`.
    pub prepare: Option<wgpu::RenderPipeline>,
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
    /// `fn effect`'s `mask` argument feeds something (naga's ref counts): what
    /// `Bounds::infer` reads. False when the module fails validation.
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

/// Parse a body once: compose ([`compose_shader`] + the entries it needs), parse, and
/// validate for the analyses. `Err` is naga's parse error with the composed source it
/// spans (line mapping: [`prelude_newlines`]).
pub fn parse_effect(body: &str) -> std::result::Result<ParsedEffect, (naga::front::wgsl::ParseError, String)> {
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
    let module = match naga::front::wgsl::parse_str(&source) {
        Ok(m) => m,
        Err(e) => return Err((e, source)),
    };
    let mask_used = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .ok()
        .is_some_and(|info| effect_mask_used(&module, &info));
    Ok(ParsedEffect { source, module, memory, slots, prepare, mask_used })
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
            .get_or_init(|| parse_effect(&self.body).map(Arc::new).map_err(|(e, src)| e.emit_to_string(&src)))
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
            "\n(the effect prelude reserves that name: the surface reads, `MAP_*`, the wall model's `wall_*`, `sample_feedback`; rename yours)"
        } else if msg.contains("fs_update") || msg.contains("update(") {
            "\n(`fn update` is the memory's writer: it must be `fn update(uv: vec2<f32>) -> vec4<f32>`)"
        } else if msg.contains("fs_tick") || msg.contains("tick(") {
            "\n(`fn tick` is the slots' writer: it must be `fn tick(i: u32) -> vec4<f32>`)"
        } else {
            ""
        };
        anyhow::anyhow!("WGSL parse failure in {label}: {msg}{hint}")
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
    // Additive blending — the load-bearing decision behind the whole
    // "scene-aware additive projection-mapping" thesis (architecture review
    // v1 #1). Effects return premultiplied RGBA — i.e. `vec4(rgb * a, a)` —
    // and the GPU accumulates `dst += src` so dark pixels stay dark on the
    // projector and stacked layers genuinely add light. The Rgba16Float
    // composite (see `COMPOSITE_FORMAT`) makes overdrive safe; the final sRGB
    // swapchain write clamps to [0, 1].
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let draw = pipeline("vs_main", "fs_main", COMPOSITE_FORMAT, Some(wgpu::BlendState { color: additive, alpha: additive }));
    // The memory is replaced, never blended: what `update` returns is the picture.
    // `vs_update` carries the draw's instance index (steps still to run this frame, K13).
    let update = memory.then(|| pipeline("vs_update", "fs_update", MEMORY_FORMAT, None));
    // The slots too (K12): `Rgba32Float` is renderable but never blendable in core.
    let tick = slots.then(|| pipeline("vs_tick", "fs_tick", SLOTS_FORMAT, None));
    // A bake is replaced too, tile by tile (P2).
    let prepare = parsed.prepare.then(|| pipeline("vs_main", "fs_prepare", PREPARED_FORMAT, None));
    Ok(EffectPipeline { draw, update, tick, prepare })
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
/// shader (what turns a naga error back into the author's line).
pub fn prelude_newlines() -> u32 {
    full_prelude().bytes().filter(|b| *b == b'\n').count() as u32
}

pub fn compose_shader(effect_body: &str) -> String {
    let prelude = full_prelude();
    let mut s = String::with_capacity(prelude.len() + effect_body.len() + MAIN_WGSL.len() + 4);
    s.push_str(prelude);
    s.push('\n');
    s.push_str(effect_body);
    s.push('\n');
    s.push_str(MAIN_WGSL);
    s
}
