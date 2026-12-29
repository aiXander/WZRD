use super::*;

/// The Rust struct must byte-match the WGSL `LayerParams` uniform:
/// 16 (u32 header) + 8 (seed + pad) + 8 (centroid vec2) + 16 (bbox vec4)
/// + 128 (params_f) + 64 (params_c) + 16 (image_box) + 16 (image_meta)
/// + 32 (image_from_*) + 16 (fade) = 320, and 16-aligned throughout.
#[test]
fn layer_params_layout_matches_wgsl() {
    assert_eq!(std::mem::size_of::<LayerParamsGpu>(), 512);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, layer_box), 480);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, memory_meta), 496);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_i), 352);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, sdf), 320);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, bypass), 336);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_from_box), 272);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, fade), 304);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_box), 240);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, image_meta), 256);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, centroid_uv), 24);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, bbox_uv), 32);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_f), 48);
    assert_eq!(std::mem::offset_of!(LayerParamsGpu, params_c), 176);
}

/// `FrameState` in the prelude: ten scalars + depth_bound + pad (48), then
/// resolution, surface_flags, wall as vec4s, then beats.
#[test]
fn frame_state_layout_matches_wgsl() {
    assert_eq!(std::mem::offset_of!(FrameStateGpu, depth_bound), 40);
    assert_eq!(std::mem::offset_of!(FrameStateGpu, resolution), 48);
    assert_eq!(std::mem::offset_of!(FrameStateGpu, surface_flags), 64);
    assert_eq!(std::mem::offset_of!(FrameStateGpu, wall), 80);
    assert_eq!(std::mem::offset_of!(FrameStateGpu, beats), 96);
    assert_eq!(std::mem::size_of::<FrameStateGpu>(), 112);
    let p = PRELUDE_WGSL;
    assert_eq!(std::mem::offset_of!(FrameStateGpu, dt), 44);
    let order = ["depth_bound: f32", "dt: f32", "resolution: vec4<f32>", "surface_flags: vec4<u32>", "wall: vec4<f32>", "beats: f32"];
    let at: Vec<usize> = order.iter().map(|f| p.find(f).unwrap_or_else(|| panic!("{f} in the prelude"))).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "FrameState field order");
    assert!(p.find("fade: vec4<f32>").unwrap() < p.find("sdf: vec4<f32>").unwrap());
    assert!(p.find("sdf: vec4<f32>").unwrap() < p.find("    bypass: f32,").unwrap());
    assert!(p.find("    bypass: f32,").unwrap() < p.find("params_i: array<vec4<f32>, 8>").unwrap());
    assert!(p.find("params_i: array<vec4<f32>, 8>").unwrap() < p.find("layer_box: vec4<f32>").unwrap());
    assert!(p.find("layer_box: vec4<f32>").unwrap() < p.find("memory_meta: vec4<u32>").unwrap());
}

/// §5.14 — the bake uniform must byte-match `WarpBake` in
/// `warp_bake.wgsl`: 3 padded rows (48) + meta vec4 (16) + two
/// vec4[MAX_POINTS] arrays, 16-aligned throughout.
#[test]
fn warp_bake_layout_matches_wgsl() {
    assert_eq!(std::mem::offset_of!(WarpBakeUniforms, counts), 48);
    assert_eq!(std::mem::offset_of!(WarpBakeUniforms, points), 64);
    assert_eq!(
        std::mem::offset_of!(WarpBakeUniforms, weights),
        64 + 16 * MAX_WARP_POINTS
    );
    assert_eq!(
        std::mem::size_of::<WarpBakeUniforms>(),
        64 + 32 * MAX_WARP_POINTS
    );
    // The handle cap is asserted in three places; keep them one number.
    assert_eq!(MAX_WARP_POINTS, crate::alignment::MAX_POINTS);
    assert!(WARP_BAKE_WGSL.contains("const MAX_POINTS: u32 = 64u;"));
}

/// The output-side shaders only ever compile on a real device, which is
/// exactly where a typo is most expensive to discover (mid-show, on a
/// ladder). naga parses + validates them here for free.
#[test]
fn builtin_effect_shader_parses_and_validates() {
    // The prelude (incl. `sample_image`) + built-ins + main, exactly as
    // the device compiles them at boot — and a user body that calls
    // `sample_image` from non-uniform control flow, which only the
    // explicit-LOD sample keeps legal.
    let user = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                if (mask > 0.5) { return sample_image(uv * 2.0); }\n\
                return vec4<f32>(0.0);\n}";
    // The `region_*` accessors, and their old `layer_*` names: existing
    // shows' shaders call those and must keep compiling.
    let accessors = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                let r = region_seed() + f32(region_index() + region_count()) + region_centroid().x + region_bbox().x;\n\
                let l = layer_seed() + f32(layer_index() + layer_count()) + layer_centroid().x + layer_bbox().x;\n\
                return vec4<f32>(r + l);\n}";
    // Every surface read (shader-memory S3) and its old aliases compose, from a branch.
    let surface = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n\
                if (mask < 0.5) { return vec4<f32>(0.0); }\n\
                var c = surface_lit(uv, 0.0) + surface_dark(uv, 0.01) + surface_albedo(uv, 0.02);\n\
                c += vec3<f32>(surface_depth(uv, 0.0) + surface_relief(uv, 0.02) + surface_coverage(uv, 0.1) + region_sdf(uv) + region_inset(uv));\n\
                c += surface_normal(uv, 0.0) + surface_flow(uv, 0.05).xyz + conditioning(MAP_LINEART_XDOG, uv, 0.0).rgb;\n\
                c += vec3<f32>(f32(depth_bound()) + f32(relief_bound()) + f32(surface_dark_bound()) + f32(conditioning_bound(MAP_EDGES_CANNY)));\n\
                c += sample_image_alt(uv).rgb * f32(image_alt_bound()) + vec3<f32>(sample_depth(uv));\n\
                return vec4<f32>(c, 1.0);\n}";
    for (name, body) in [("builtin", BUILTIN_BODY_WGSL), ("user", user), ("accessors", accessors), ("surface", surface)] {
        let composed = compose_shader(body);
        let module = naga::front::wgsl::parse_str(&composed)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&composed)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
    }
}

/// skill `shader-craft`'s reference files (`surface.md`, `state.md`) promise every
/// `fn effect` block compiles on this engine as it stands: each carries whatever
/// `update` / `tick` / `prepare` and helpers it needs, through the real prelude.
#[test]
fn skill_reference_blocks_compile() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wzrd_mcp/skills/shader-craft/references");
    let mut n = 0;
    for file in ["surface.md", "state.md"] {
        let md = std::fs::read_to_string(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let blocks = md.split("```wgsl\n").skip(1).map(|b| b.split("```").next().unwrap_or(""));
        for body in blocks.filter(|b| b.contains("fn effect(")) {
            let composed = compose_shader(body);
            let module = naga::front::wgsl::parse_str(&composed)
                .unwrap_or_else(|e| panic!("{file}: {}\n{body}", e.emit_to_string(&composed)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{file}: {e:?}\n{body}"));
            n += 1;
        }
    }
    assert!(n >= 8, "only {n} reference effects found");
}

/// Every `#import` module compiles through the real prelude, alone and all together
/// (so no two modules, and no module and the prelude, define one name), and stays
/// plain helpers: the text checks on an effect body (`effects::check_memory`,
/// `Bounds`, `SoftReads`) never look inside a module, so one that defined a writer or
/// read the mask, the memory, the slots, the bake or a blurred image would slip past
/// them.
#[test]
fn shader_modules_compile_and_stay_plain_helpers() {
    let effect = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(mask); }";
    let names: Vec<&str> = lib_module_names().collect();
    let all: String = names.iter().map(|n| format!("#import {n}\n")).collect();
    let alone = names.iter().map(|n| format!("#import {n}\n{effect}"));
    for body in alone.chain([format!("{all}{effect}"), format!("{all}{all}{effect}")]) {
        let composed = compose_shader(&body);
        let module = naga::front::wgsl::parse_str(&composed).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&composed)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{body}: {e:?}"));
    }
    for (name, source) in lib_module_names().zip(lib_sources()) {
        let code: String = source.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        for taken in [
            "fn update(", "fn tick(", "fn prepare(", "fn blur_source(", "fn effect(", "sample_mask", "mask_atlas", "region_sdf", "region_inset", "sample_feedback",
            "load_feedback", "feedback_age", "feedback_texel", "sample_prepared", "sample_image_blur", "slot(", "slots_age", "i_param(",
        ] {
            assert!(!code.contains(taken), "module `{name}` uses `{taken}`: the checks on an effect body would miss it");
        }
    }
}

/// The prelude's names are reserved: a shader redefining one fails to parse, and
/// the error names it.
#[test]
fn prelude_names_are_reserved() {
    for name in ["surface_lit", "conditioning_field", "region_sdf", "wall_albedo", "wall_weight", "i_param", "sample_prepared", "MAP_EDGES_CANNY", "load_feedback", "feedback_texel", "slot", "slots_age", "sample_image_blur", "sample_feedback_blur", "blue_noise"] {
        let body = if name.starts_with("MAP_") {
            format!("const {name}: u32 = 7u;\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(mask); }}")
        } else {
            format!("fn {name}(x: f32) -> f32 {{ return x; }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>(mask); }}")
        };
        let composed = compose_shader(&body);
        let err = naga::front::wgsl::parse_str(&composed).expect_err(name).emit_to_string(&composed);
        assert!(err.contains("redefinition") && err.contains(name), "{name}: {err}");
    }
}

#[test]
fn output_shaders_parse_and_validate() {
    let final_pass = format!("{}\n{FINAL_PASS_WGSL}", crate::wall_model::WALL_MODEL_WGSL);
    for (name, src) in [
        ("final_pass", final_pass.as_str()),
        ("warp_bake", WARP_BAKE_WGSL),
        ("downscale", DOWNSCALE_WGSL),
        ("file_preview", FILE_PREVIEW_WGSL),
        ("prepare_mips", PREPARE_MIPS_WGSL),
    ] {
        let composed = compose_output_shader(src);
        let module = naga::front::wgsl::parse_str(&composed)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&composed)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
    }
}

/// The bake pass must agree with `alignment::AlignmentSolution::warp` at
/// every pixel — same projective base, same kernel, and crucially the
/// **same dest-uv convention**. A Y-flip mismatch between the two renders
/// as a vertically mirrored warp, which looks plausible enough on a wall
/// to cost an evening; this catches it on the desk instead.
///
/// Skips (rather than fails) when no adapter is available, so the suite
/// still runs on a headless box.
#[test]
fn baked_lut_matches_the_cpu_model() {
    use crate::alignment::{AlignmentDoc, WarpPoint};

    const W: u32 = 64;
    const H: u32 = 48;

    let Some((device, queue)) = test_device() else {
        eprintln!("no GPU device — skipping baked_lut_matches_the_cpu_model");
        return;
    };

    // Top-vs-bottom asymmetric keystone plus an off-centre handle, so
    // neither a Y flip nor a dropped residual can pass unnoticed.
    let solution = crate::alignment::solve(AlignmentDoc {
        corners: [[0.12, 0.02], [0.94, 0.10], [0.99, 0.88], [0.03, 0.97]],
        points: vec![WarpPoint {
            id: "p1".into(),
            anchor: [0.5, 0.5],
            dest: [0.55, 0.35],
            radius: 0.3,
        }],
        ..Default::default()
    })
    .expect("test doc solves");

    let warp = create_warp_target(&device, W, H);
    queue.write_buffer(
        &warp.buffer,
        0,
        bytemuck::bytes_of(&solution.bake_uniforms()),
    );

    // Rg32Float = 8 B/px; 64 px → 512 B/row, already 256-aligned.
    let bytes_per_row = W * 8;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("warp LUT readback"),
        size: (bytes_per_row * H) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("warp bake test pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &warp.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&warp.pipeline);
        pass.set_bind_group(0, &warp.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &warp.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map callback").expect("map succeeded");
    let data = slice.get_mapped_range().expect("buffer is mapped");
    let texels: &[f32] = bytemuck::cast_slice(&data);

    // The fullscreen triangle interpolates dest uv at the pixel centre,
    // with uv.y increasing downward — same direction as the framebuffer
    // row index. That equivalence is the thing under test.
    let mut worst = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let uv = [
                (x as f32 + 0.5) / W as f32,
                (y as f32 + 0.5) / H as f32,
            ];
            let want = solution.warp(uv);
            let i = ((y * W + x) * 2) as usize;
            let got = [texels[i] + uv[0], texels[i + 1] + uv[1]];
            worst = worst
                .max((got[0] - want[0]).abs())
                .max((got[1] - want[1]).abs());
        }
    }
    drop(data);
    readback.unmap();
    assert!(
        worst < 2e-4,
        "baked LUT diverges from the CPU model by {worst} in source uv"
    );
}

/// Headless adapter+device, or `None` on a machine without one.
fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = crate::gpu::new_instance();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("render-core test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        },
    ))
    .ok()
}

/// f32 → f16 bits. Exact for the dyadic values this test uploads.
fn f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mant = ((x >> 13) & 0x03ff) as u16;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | mant
    }
}

/// The other half of the Y-flip trap: `baked_lut_matches_the_cpu_model`
/// proves the LUT holds the right offsets, this proves the **final pass
/// reads them at the right texel and in the right direction** — and that
/// out-of-source pixels get the background rather than a wrapped sample.
///
/// The warp under test is a pure +0.25 translation in dest space, so every
/// output pixel must show the composite from exactly 16 texels to its left
/// (at 64 px wide) and the left quarter must be pure background. A
/// vertical flip anywhere in the chain moves the sampled row and fails.
#[test]
fn final_pass_samples_through_the_warp() {
    warp_sample_case(false, 64, 64);
}

/// D4: the preview's program view reads the projector-sized LUT **by uv**
/// from a target of a different size, and lands on the same image.
#[test]
fn program_preview_samples_through_the_warp_at_another_size() {
    // 128-px LUT read from a 64-px target (rows stay 256-byte aligned).
    warp_sample_case(true, 128, 64);
}

/// Composite and LUT are `n` px square. `preview = false`: the
/// projector pipeline (`fs_main`, LUT by pixel) at the LUT's own size.
/// `preview = true`: the preview pipeline (`fs_preview`, LUT by uv) at
/// `out` px, light only, no dim.
fn warp_sample_case(preview: bool, n: u32, out: u32) {
    use crate::alignment::AlignmentDoc;

    assert!(preview || out == n, "the projector pass indexes the LUT by pixel");

    // Corners translated +0.25 in x ⇒ W(dest) = dest − (0.25, 0).
    let solution = crate::alignment::solve(AlignmentDoc {
        corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
        background: "#ffffff".into(),
        ..Default::default()
    })
    .expect("translation solves");
    let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
        .with_warp(true, solution.background_linear);
    let Some(px) = render_final_case(FinalCase {
        composite: (n, n),
        lut: (n, n),
        out: (out, out),
        preview,
        bake: solution.bake_uniforms(),
        uniforms,
    }) else {
        eprintln!("no GPU device — skipping warp sample case (preview={preview})");
        return;
    };
    // Texel t of the composite holds t/N at its centre, so a bilinear
    // sample at source u reads u − 0.5/N. Output pixel x sits at dest
    // u = (x+½)/out and samples source u − 0.25 (the translation). At
    // out == N that is exactly 16 texels to the left; a vertical flip
    // anywhere in the chain moves the sampled row and fails.
    let quarter = out / 4;
    for y in [1u32, out / 8, out / 2, out - 2] {
        for x in [quarter + 1, quarter + 5, out - 1] {
            let got = px(x, y);
            let want_r = (x as f32 + 0.5) / out as f32 - 0.25 - 0.5 / n as f32;
            let want_g = (y as f32 + 0.5) / out as f32 - 0.5 / n as f32;
            assert!(
                (got[0] - want_r).abs() < 0.015,
                "({x},{y}) column: got r={} want {want_r}",
                got[0]
            );
            assert!(
                (got[1] - want_g).abs() < 0.015,
                "({x},{y}) row (Y flip?): got g={} want {want_g}",
                got[1]
            );
        }
    }
    // Left quarter maps outside the composite ⇒ background, not a wrap.
    for y in [0u32, out / 2, out - 1] {
        for x in [0u32, quarter / 2, quarter - 2] {
            assert_background(px(x, y), x, y);
        }
    }
}

fn assert_background(got: [f32; 3], x: u32, y: u32) {
    assert!(
        got[0] > 0.98 && got[1] > 0.98 && got[2] > 0.98,
        "({x},{y}) should be background white, got {got:?}"
    );
}

/// §2.8 output flip — `flip_h` mirrors the projector output, and it is
/// applied in dest space **before** the LUT lookup. The warp is the same
/// +0.25 translation as above, so the order is observable: flip-first
/// puts the background quarter on the *right* (the wall-space image,
/// mirrored as a whole); flipping the composite uv after the warp would
/// leave it on the left. Rows must be untouched.
/// Output px per axis for the edge-fade cases; both multiples of 64.
const FADE_OUT: (u32, u32) = (128, 64);

/// One final pass over the coordinate-coded composite: red rises across x
/// and green down y, so the right and bottom edges are the ones that show
/// a fade.
fn edge_case(uniforms: FinalPassUniforms, preview: bool) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
    render_final_case(FinalCase {
        composite: FADE_OUT,
        lut: FADE_OUT,
        out: FADE_OUT,
        preview,
        bake: WarpBakeUniforms::zeroed(),
        uniforms,
    })
}

#[test]
fn edge_fade_is_black_at_the_raster_edge_and_clear_past_its_width() {
    for preview in [false, true] {
        // 0.25 of mean(128, 64) = 24 px on both axes.
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0).with_warp(false, [0.0; 3]);
        let plain = uniforms;
        let faded = uniforms.with_edge_fade(0.25, FADE_OUT);
        assert_eq!(faded.edge[0], 24.0 / 128.0);
        assert_eq!(faded.edge[1], 24.0 / 64.0);
        let (Some(p), Some(f)) = (edge_case(plain, preview), edge_case(faded, preview)) else {
            eprintln!("no GPU device — skipping edge fade case");
            return;
        };
        let (w, h) = FADE_OUT;
        // Every outermost pixel reaches black; red rises across x so the
        // right edge is the informative one, green across y the bottom.
        for y in [0, h / 2, h - 1] {
            assert!(f(w - 1, y)[0] < 0.01, "right edge {y}: {:?}", f(w - 1, y));
        }
        for x in [0, w / 2, w - 1] {
            assert!(f(x, h - 1)[1] < 0.01, "bottom edge {x}: {:?}", f(x, h - 1));
        }
        // The same px width on both axes, and nothing touched past it.
        for d in [24u32, 30] {
            let (x, y) = (w - 1 - d, h / 2);
            assert!((f(x, y)[0] - p(x, y)[0]).abs() < 0.01, "x inset {d}");
            let (x, y) = (w / 2, h - 1 - d);
            assert!((f(x, y)[1] - p(x, y)[1]).abs() < 0.01, "y inset {d}");
        }
        // In between it climbs monotonically, and it dims more than a plain
        // S-curve in linear light would: half way across is well under half
        // a linear gain, because the ramp is even to the eye, not the meter.
        let across: Vec<f32> = (0..24).map(|d| f(w - 1 - d, h / 2)[0]).collect();
        assert!(across.windows(2).all(|a| a[0] <= a[1] + 0.005), "{across:?}");
        let gain = f(w - 1 - 12, h / 2)[0] / p(w - 1 - 12, h / 2)[0];
        assert!((0.15..0.35).contains(&gain), "half way: {gain}");
    }
}

/// The rectangle the audience sees is wherever the light stops: with the
/// corners pulled in, or letterboxed, that's the content's own edge.
#[test]
fn edge_fade_follows_the_content_rect_inside_the_raster() {
    let (w, _) = FADE_OUT;
    // Fit: a 4:1 composite on 2:1 output leaves bars above and below.
    let rect = crate::alignment::fit_rect(crate::alignment::FitMode::Fit, (128, 32), FADE_OUT);
    let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
        .with_warp(false, [0.0; 3])
        .with_output_transform(false, false, rect)
        .with_edge_fade(0.05, FADE_OUT);
    let Some(px) = render_final_case(FinalCase {
        composite: (128, 32),
        lut: FADE_OUT,
        out: FADE_OUT,
        preview: false,
        bake: WarpBakeUniforms::zeroed(),
        uniforms,
    }) else {
        eprintln!("no GPU device — skipping edge fade rect case");
        return;
    };
    // Band is y in [16, 48). Its lower edge is dark though far from the
    // raster's, and the fade is clear again a ramp (4.8 px) further in.
    assert!(px(w / 2, 47)[1] < 0.02, "band edge: {:?}", px(w / 2, 47));
    assert!(px(w / 2, 40)[1] > 0.5, "inside the band: {:?}", px(w / 2, 40));
}

/// The line patterns are for lining the source rect up against the wall and
/// white is for photographing the full throw: a fade would hide both.
#[test]
fn edge_fade_leaves_test_patterns_alone() {
    for mode in [2.0, 4.0] {
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(false, [0.0; 3])
            .with_pattern(mode, 0.05, 8.0)
            .with_edge_fade(0.25, FADE_OUT);
        let Some(px) = edge_case(uniforms, false) else {
            eprintln!("no GPU device — skipping edge fade pattern case");
            return;
        };
        assert!(px(0, 32)[0] > 0.99, "mode {mode}: {:?}", px(0, 32));
    }
}

/// Show setup photographs the raw throw: white lights and black blanks every
/// projector pixel, whatever corner pin the open show carries and whatever
/// its composite plays.
#[test]
fn white_and_black_cover_the_raster_past_the_warp() {
    const N: u32 = 64;
    let solution = crate::alignment::solve(crate::alignment::AlignmentDoc {
        corners: [[0.25, 0.1], [0.8, 0.0], [0.9, 0.9], [0.1, 0.8]],
        background: "#ffffff".into(),
        ..Default::default()
    })
    .unwrap();
    for (mode, want) in [(4.0, 1.0), (5.0, 0.0)] {
        let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
            .with_warp(true, solution.background_linear)
            .with_pattern(mode, 0.05, 8.0)
            .with_edge_fade(0.05, (N, N));
        let Some(px) = render_final_case(FinalCase {
            composite: (N, N),
            lut: (N, N),
            out: (N, N),
            preview: false,
            bake: solution.bake_uniforms(),
            uniforms,
        }) else {
            eprintln!("no GPU device — skipping white/black raster case");
            return;
        };
        for y in 0..N {
            for x in 0..N {
                let p = px(x, y);
                assert!((0..3).all(|c| (p[c] - want).abs() < 0.01), "mode {mode} ({x},{y}): {p:?}");
            }
        }
    }
}

#[test]
fn flip_h_mirrors_the_final_pass_before_the_warp() {
    const N: u32 = 64;
    let solution = crate::alignment::solve(crate::alignment::AlignmentDoc {
        corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
        background: "#ffffff".into(),
        ..Default::default()
    })
    .unwrap();
    let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
        .with_warp(true, solution.background_linear)
        .with_output_transform(true, false, ([1.0, 1.0], [0.0, 0.0]));
    let Some(px) = render_final_case(FinalCase {
        composite: (N, N),
        lut: (N, N),
        out: (N, N),
        preview: false,
        bake: solution.bake_uniforms(),
        uniforms,
    }) else {
        eprintln!("no GPU device — skipping flip_h case");
        return;
    };
    for y in [1u32, N / 2, N - 2] {
        // Output x shows wall pixel N−1−x, which samples source
        // (N−1−x + ½)/N − 0.25.
        for x in [0u32, 5, N / 2, N - N / 4 - 2] {
            let got = px(x, y);
            let mx = (N - 1 - x) as f32;
            let want_r = (mx + 0.5) / N as f32 - 0.25 - 0.5 / N as f32;
            let want_g = (y as f32 + 0.5) / N as f32 - 0.5 / N as f32;
            assert!((got[0] - want_r).abs() < 0.015, "({x},{y}) r={} want {want_r}", got[0]);
            assert!((got[1] - want_g).abs() < 0.015, "({x},{y}) g={} want {want_g}", got[1]);
        }
        for x in [N - N / 4 + 1, N - 1] {
            assert_background(px(x, y), x, y);
        }
    }
}

/// `flip_v` mirrors rows, and both flips apply with the warp **off**
/// (they describe the projector, not the warp).
#[test]
fn flip_v_mirrors_rows_with_the_warp_disabled() {
    const N: u32 = 64;
    let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
        .with_warp(false, [0.0; 3])
        .with_output_transform(false, true, ([1.0, 1.0], [0.0, 0.0]));
    let Some(px) = render_final_case(FinalCase {
        composite: (N, N),
        lut: (N, N),
        out: (N, N),
        preview: false,
        bake: WarpBakeUniforms::zeroed(),
        uniforms,
    }) else {
        eprintln!("no GPU device — skipping flip_v case");
        return;
    };
    for (x, y) in [(3u32, 0u32), (10, 9), (40, 33), (60, 63)] {
        let got = px(x, y);
        let want_r = x as f32 / N as f32;
        let want_g = (N - 1 - y) as f32 / N as f32;
        assert!((got[0] - want_r).abs() < 0.015, "({x},{y}) r={} want {want_r}", got[0]);
        assert!((got[1] - want_g).abs() < 0.015, "({x},{y}) g={} want {want_g}", got[1]);
    }
}

/// §2.8 `fit: "fit"` — a 2:1 composite on a square output letterboxes:
/// the top and bottom quarters are background bars, the middle half
/// shows the whole composite at its own aspect. Warp off on purpose (fit
/// is enabled-independent). The program view (`fs_preview`) gets the
/// same fit but **not** the flip, which is set here to prove it.
#[test]
fn fit_letterboxes_with_background_bars() {
    fit_case(false);
}

#[test]
fn program_preview_applies_fit_but_not_flip() {
    fit_case(true);
}

fn fit_case(preview: bool) {
    let (cw, ch) = (64u32, 32u32);
    const OUT: u32 = 64;
    let rect = crate::alignment::fit_rect(crate::alignment::FitMode::Fit, (cw, ch), (OUT, OUT));
    let uniforms = FinalPassUniforms::new(1.0, 1.0, 0.0)
        .with_warp(false, [1.0; 3])
        .with_output_transform(preview, false, rect);
    let Some(px) = render_final_case(FinalCase {
        composite: (cw, ch),
        lut: (OUT, OUT),
        out: (OUT, OUT),
        preview,
        bake: WarpBakeUniforms::zeroed(),
        uniforms,
    }) else {
        eprintln!("no GPU device — skipping fit case (preview={preview})");
        return;
    };
    for x in [0u32, 20, OUT - 1] {
        for y in [0u32, 8, 14, 50, OUT - 1] {
            assert_background(px(x, y), x, y);
        }
        // Inside the bar-free band: composite uv = ((x+½)/64, (s.y − ¼)·2).
        for y in [17u32, 32, 46] {
            let got = px(x, y);
            let want_r = (x as f32 + 0.5) / OUT as f32 - 0.5 / cw as f32;
            let cy = ((y as f32 + 0.5) / OUT as f32 - 0.25) * 2.0;
            let want_g = cy - 0.5 / ch as f32;
            assert!((got[0] - want_r).abs() < 0.02, "({x},{y}) r={} want {want_r} (flipped?)", got[0]);
            assert!((got[1] - want_g).abs() < 0.02, "({x},{y}) g={} want {want_g}", got[1]);
            assert!(got[2] < 0.02, "({x},{y}) should be composite, got {got:?}");
        }
    }
}

struct FinalCase {
    /// Composite px; texel (x, y) carries (x/w, y/h) in (r, g).
    composite: (u32, u32),
    /// Warp LUT px (`fs_main` indexes it by pixel, so == `out` there).
    lut: (u32, u32),
    /// Target px; width a multiple of 64 (256-byte readback rows).
    out: (u32, u32),
    /// `fs_preview` (light only, no dim) instead of `fs_main`.
    preview: bool,
    bake: WarpBakeUniforms,
    uniforms: FinalPassUniforms,
}

/// Bake the LUT, run one final pass (projector or preview entry), read
/// the linear RGB back. `None` without a GPU adapter.
fn render_final_case(case: FinalCase) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
    render_final_case_over(case, [0, 0, 0, 0])
}

/// [`render_final_case`] with a 1×1 `overlay` image bound.
fn render_final_case_over(case: FinalCase, overlay: [u8; 4]) -> Option<impl Fn(u32, u32) -> [f32; 3]> {
    let (device, queue) = test_device()?;
    let (cw, ch) = case.composite;
    let (ow, oh) = case.out;

    // Composite: texel (x, y) carries its own coordinates as (r, g), so a
    // sample landing on the wrong texel is self-identifying.
    let size = wgpu::Extent3d { width: cw, height: ch, depth_or_array_layers: 1 };
    let composite = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test composite"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COMPOSITE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut texels = Vec::with_capacity((cw * ch * 4) as usize);
    for y in 0..ch {
        for x in 0..cw {
            texels.push(f16(x as f32 / cw as f32));
            texels.push(f16(y as f32 / ch as f32));
            texels.push(f16(0.0));
            texels.push(f16(1.0));
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &composite,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(cw * 8),
            rows_per_image: Some(ch),
        },
        size,
    );
    let composite_view = composite.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let warp = create_warp_target(&device, case.lut.0, case.lut.1);
    queue.write_buffer(&warp.buffer, 0, bytemuck::bytes_of(&case.bake));

    // Non-sRGB target so the readback is the shader's own linear values.
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test output"),
        size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());

    let (bgl, final_pipeline) = create_final_pipeline(&device, wgpu::TextureFormat::Rgba8Unorm);
    let (extra_bgl, preview_pipeline) =
        create_preview_pipeline(&device, wgpu::TextureFormat::Rgba8Unorm, &bgl);
    let (_photo, photo_view) = create_photo_texture(&device, &queue, 1, 1, &[0, 0, 0, 255]);
    let extra_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("test preview extra"),
        contents: bytemuck::bytes_of(&PreviewExtraUniforms::new(1.0, 0.0, 1.0)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let extra_group = create_preview_extra_bind_group(&device, &extra_bgl, &photo_view, &photo_view, &extra_buf);
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("test final uniform"),
        contents: bytemuck::bytes_of(&case.uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let (_overlay, overlay_view) = create_photo_texture(&device, &queue, 1, 1, &overlay);
    let bind_group = create_final_bind_group(
        &device,
        &bgl,
        "test final bind group",
        &composite_view,
        &sampler,
        &ubuf,
        &composite_view, // mix is 0
        &warp.view,
        &overlay_view,
        &overlay_view, // no correction photo: `wall.x` is 0
    );

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size: (ow * oh * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test bake"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &warp.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&warp.pipeline);
        pass.set_bind_group(0, &warp.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test final"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        if case.preview {
            pass.set_pipeline(&preview_pipeline);
            pass.set_bind_group(1, &extra_group, &[]);
        } else {
            pass.set_pipeline(&final_pipeline);
        }
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ow * 4),
                rows_per_image: Some(oh),
            },
        },
        wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map callback").expect("map succeeded");
    let data = slice.get_mapped_range().expect("buffer is mapped").to_vec();
    readback.unmap();
    Some(move |x: u32, y: u32| -> [f32; 3] {
        let i = ((y * ow + x) * 4) as usize;
        [
            data[i] as f32 / 255.0,
            data[i + 1] as f32 / 255.0,
            data[i + 2] as f32 / 255.0,
        ]
    })
}

/// The cached wall photo: a linear-light mix (a sRGB-space or double-encoded
/// mix would land elsewhere), row 0 staying row 0 (the preview samples it
/// exactly like the photos, so a flip here would mirror the wall).
#[test]
fn photo_blend_bakes_a_geometric_mix_without_flipping() {
    let Some((device, queue)) = test_device() else {
        eprintln!("no GPU device — skipping photo blend case");
        return;
    };
    let srgb = |l: f32| ((if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }) * 255.0).round();
    // One column, two rows. Top row: black → sRGB 188 (≈ 0.50 linear).
    // Bottom row: sRGB 188 in both, so it must not move.
    let dark = [0, 0, 0, 255, 188, 188, 188, 255];
    let lit = [188, 188, 188, 255, 188, 188, 188, 255];
    let (dark_tex, dark_view) = create_photo_texture(&device, &queue, 1, 2, &dark);
    let (lit_tex, lit_view) = create_photo_texture(&device, &queue, 1, 2, &lit);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let mut blend =
        create_photo_blend(&device, &dark_view, dark_tex.size(), lit_tex, lit_view, 0.5, &sampler);
    encode_photo_blend_bake(&device, &queue, &mut blend, 0.5, None);

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size: 512,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        blend.target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(2) },
        },
        blend.target.size(),
    );
    queue.submit(std::iter::once(encoder.finish()));
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map succeeded"));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("buffer is mapped");

    let linear_188 = ((188.0f32 / 255.0 + 0.055) / 1.055).powf(2.4);
    // Geometric from the black floor: √(floor · lit), far below the 0.25 a
    // linear mix would give.
    let want_top = srgb((linear_188 / 4096.0).sqrt());
    assert!((data[0] as f32 - want_top).abs() <= 1.0, "top row {} want {want_top}", data[0]);
    assert!((data[256] as f32 - 188.0).abs() <= 1.0, "bottom row {} want 188", data[256]);
}

/// `overlay.set` in the final pass itself. It's in source space, so it moves
/// with the warp; it replaces pixels past the masters and the edge fade; and
/// opacity mixes with what's under it.
#[test]
fn overlay_replaces_pixels_in_source_space_past_masters_and_edge_fade() {
    use crate::alignment::AlignmentDoc;
    let n = 64;
    let identity = WarpBakeUniforms::zeroed();
    let case = |bake: WarpBakeUniforms, uniforms: FinalPassUniforms| FinalCase {
        composite: (n, n),
        lut: (n, n),
        out: (n, n),
        preview: false,
        bake,
        uniforms,
    };
    // A rect over source x 0.25..0.5, y 0.25..0.5.
    let rect = Some(([0.25, 0.25, 4.0, 4.0], 1.0));
    const WHITE: [u8; 4] = [255; 4];
    const BLACK: [u8; 4] = [0, 0, 0, 255];
    let (inside, outside) = ((24, 24), (48, 48));

    // Brightness 0: the composite is gone, the overlay is at full.
    let dark = FinalPassUniforms::new(0.0, 1.0, 0.0).with_overlay(rect);
    let Some(px) = render_final_case_over(case(identity, dark), WHITE) else {
        eprintln!("no GPU device — skipping overlay case");
        return;
    };
    assert!(px(inside.0, inside.1).iter().all(|v| *v > 0.99), "{:?}", px(inside.0, inside.1));
    assert!(px(outside.0, outside.1).iter().all(|v| *v < 0.01));

    // Opaque black over a lit composite stays black: this is the QR's whole point.
    let lit = FinalPassUniforms::new(1.0, 1.0, 0.0).with_overlay(rect);
    let px = render_final_case_over(case(identity, lit), BLACK).unwrap();
    assert!(px(inside.0, inside.1).iter().all(|v| *v < 0.01), "{:?}", px(inside.0, inside.1));
    assert!(px(outside.0, outside.1)[0] > 0.5, "the composite shows outside the rect");

    // Opacity 0.5: half of what's under it.
    let half = FinalPassUniforms::new(1.0, 1.0, 0.0).with_overlay(Some(([0.25, 0.25, 4.0, 4.0], 0.5)));
    let px = render_final_case_over(case(identity, half), BLACK).unwrap();
    let want = 0.5 * (inside.0 as f32 + 0.5 - 0.5) / n as f32;
    assert!((px(inside.0, inside.1)[0] - want).abs() < 0.02, "{:?} want {want}", px(inside.0, inside.1));

    // The edge fade darkens the composite at the raster's edge, not the overlay.
    let corner = Some(([0.0, 0.0, 4.0, 4.0], 1.0));
    let faded = FinalPassUniforms::new(1.0, 1.0, 0.0).with_edge_fade(0.25, (n, n)).with_overlay(corner);
    let px = render_final_case_over(case(identity, faded), WHITE).unwrap();
    assert!(px(1, 1).iter().all(|v| *v > 0.99), "{:?}", px(1, 1));

    // Corners translated +0.25 in x: source x 0.25..0.5 lands at dest x 0.5..0.75.
    let solution = crate::alignment::solve(AlignmentDoc {
        corners: [[0.25, 0.0], [1.25, 0.0], [1.25, 1.0], [0.25, 1.0]],
        ..Default::default()
    })
    .expect("translation solves");
    let warped = FinalPassUniforms::new(0.0, 1.0, 0.0).with_warp(true, solution.background_linear).with_overlay(rect);
    let px = render_final_case_over(case(solution.bake_uniforms(), warped), WHITE).unwrap();
    assert!(px(40, 24).iter().all(|v| *v > 0.99), "moved with the warp: {:?}", px(40, 24));
    assert!(px(24, 24).iter().all(|v| *v < 0.01), "left its old place: {:?}", px(24, 24));
}

#[test]
fn final_pass_uniform_layout_matches_wgsl() {
    assert_eq!(std::mem::size_of::<FinalPassUniforms>(), 144);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, background), 16);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, pattern), 32);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, fit), 48);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, flip), 64);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, edge), 80);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, overlay_rect), 96);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, overlay_mix), 112);
    assert_eq!(std::mem::offset_of!(FinalPassUniforms, wall), 128);
    // The Wall correction stays off at 0, and without a photo to divide by.
    assert_eq!(FinalPassUniforms::identity().with_wall_correction(0.0, Some([0.2, 4.0, 1.0])).wall, [0.0; 4]);
    assert_eq!(FinalPassUniforms::identity().with_wall_correction(1.0, None).wall, [0.0; 4]);
    // Identity output transform: no flip, unit fit rect.
    assert_eq!(FinalPassUniforms::identity().fit, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(FinalPassUniforms::identity().flip, [0.0; 4]);
    // Defaults never enable the warp: the per-leg preview groups bind a
    // 1×1 dummy LUT (`render_preview` also clears the flag for them).
    assert_eq!(FinalPassUniforms::identity().adjust[3], 0.0);
    assert_eq!(FinalPassUniforms::new(0.5, 1.0, 0.0).adjust[3], 0.0);
    assert_eq!(std::mem::size_of::<PreviewExtraUniforms>(), 64);
    // The legacy weights stay in charge until a surface amount is set.
    assert_eq!(PreviewExtraUniforms::new(1.0, 0.0, 1.0).with_surface(None, 0.2, 0.25, Default::default()).surface[2], 0.0);
    assert_eq!(PreviewExtraUniforms::new(1.0, 0.0, 1.0).with_surface(Some(2.0), 0.2, 0.25, Default::default()).surface[0], 1.0);
    // sRGB mid-grey (128) is ~0.216 linear.
    assert!((mean_linear_luma(&[128, 128, 128, 255]) - 0.216).abs() < 0.01);
    // The wall's luminance ignores what no mask covers (a bright sky) and
    // falls back to the whole frame when the masks cover nothing.
    let n = crate::pack::COVERAGE_GRID;
    let (mut photo, mut coverage) = (vec![255u8; n * n * 4], vec![0u8; n * n]);
    for i in 0..n * n / 2 {
        photo[i * 4..i * 4 + 3].copy_from_slice(&[128, 128, 128]);
        coverage[i] = 255;
    }
    assert!((wall_luma(&photo, n as u32, n as u32, &coverage) - 0.216).abs() < 0.01);
    assert!(wall_luma(&photo, n as u32, n as u32, &vec![0u8; n * n]) > 0.5);
}
