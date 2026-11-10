//! `render-core --simulate`: what the audience will see, on files, with no window,
//! no app and no pack. Its own process and device, like `--still`, so it can't stall
//! a running engine; it runs the same `wall_model.wgsl` the engine's preview does.
//! The caller (`wzrd/wall_model.py`) prepares canvas-sized inputs.
//!
//! The manifest (JSON file): `{width, height, lit, dark, ambient, regions: [{id,
//! label, mask}], gate: [region ids] | null, calibration, correction}`; at least one
//! photo. No `gate` = the regions' union, no regions = light lands everywhere.
//! `correction` is the Wall correction master (0..1, default 0), applied to the light
//! the way the projector's final pass does; the ideal stays the uncorrected light.
//!
//! stdout: one JSON line `{wall_luma, albedo_from, room_from}`, then the room's
//! linear light, then per input frame its outputs. stdin: per frame one flag byte (0 =
//! seen only, 1 = also ideal, intended, sent, reflected, in that order) + width ×
//! height × 3 bytes of sRGB RGB. An output is width × height × 4 × f16 (RGBA, little
//! endian, row by row). EOF ends the run; a refused manifest exits non-zero with the
//! reason on stderr, before the JSON line.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use clap::Parser;
use serde::Deserialize;

use crate::gpu::{compose_output_shader, new_instance, wall_luma};
use crate::pack::{add_coverage, COVERAGE_GRID};
use crate::wall_model::{Calibration, RegionMask, WallDials, DARK_FROM_LIT, WALL_MODEL_WGSL};

const SHADER: &str = include_str!("shaders/wall_simulate.wgsl");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const BYTES_PER_PIXEL: u32 = 8;

// `output` in `wall_simulate.wgsl`.
const SEEN: f32 = 0.0;
const IDEAL: f32 = 1.0;
const INTENDED: f32 = 2.0;
const SENT: f32 = 3.0;
const REFLECTED: f32 = 4.0;
const ROOM: f32 = 5.0;

#[derive(Parser, Debug, Clone)]
#[command(name = "render-core --simulate", about = "Projector light on a wall, from stdin to stdout")]
pub struct SimulateArgs {
    #[arg(long)]
    pub simulate: bool,
    /// The manifest (see the module docs).
    #[arg(long)]
    pub manifest: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    width: u32,
    height: u32,
    lit: Option<PathBuf>,
    dark: Option<PathBuf>,
    ambient: Option<PathBuf>,
    #[serde(default)]
    regions: Vec<Region>,
    gate: Option<Vec<String>>,
    #[serde(default)]
    calibration: serde_json::Value,
    #[serde(default)]
    correction: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Region {
    id: String,
    label: Option<String>,
    mask: PathBuf,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    dials: WallDials,
    wall: [f32; 4],
    /// (Wall correction strength, _, _, _)
    correct: [f32; 4],
}

fn open_rgba(path: &Path, width: u32, height: u32) -> Result<Vec<u8>> {
    let img = image::open(path).with_context(|| format!("opening {}", path.display()))?.into_rgba8();
    if img.dimensions() != (width, height) {
        bail!("{} is {}x{}, not {width}x{height}", path.display(), img.width(), img.height());
    }
    Ok(img.into_raw())
}

fn texture(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32, format: wgpu::TextureFormat, data: &[u8]) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("simulate input"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write(queue, &tex, width, height, data);
    tex
}

fn write(queue: &wgpu::Queue, tex: &wgpu::Texture, width: u32, height: u32, rgba: &[u8]) {
    queue.write_texture(
        tex.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
}

pub fn run(args: SimulateArgs) -> Result<()> {
    let text = std::fs::read_to_string(&args.manifest).with_context(|| format!("reading {}", args.manifest.display()))?;
    let m: Manifest = serde_json::from_str(&text).context("parsing the manifest")?;
    let cal = Calibration::from_value(if m.calibration.is_null() { serde_json::json!({}) } else { m.calibration.clone() })?;
    let (w, h) = (m.width, m.height);
    if !(0.0..=1.0).contains(&m.correction) {
        bail!("correction is {}, not 0..1", m.correction);
    }

    let mut masks: Vec<Vec<u8>> = Vec::with_capacity(m.regions.len());
    let mut coverage = vec![0u8; COVERAGE_GRID * COVERAGE_GRID];
    for region in &m.regions {
        let img = image::open(&region.mask)
            .with_context(|| format!("opening {}", region.mask.display()))?
            .into_luma8();
        if img.dimensions() != (w, h) {
            bail!("mask {} is {}x{}, not {w}x{h}", region.mask.display(), img.width(), img.height());
        }
        add_coverage(&mut coverage, img.as_raw(), w as usize, h as usize);
        masks.push(img.into_raw());
    }

    // Which photo does which job: `wall_model.wgsl` says why.
    let (albedo_from, albedo_path) = match (&m.lit, &m.ambient, &m.dark) {
        (Some(p), _, _) => ("lit", p),
        (_, Some(p), _) => ("ambient", p),
        (_, _, Some(p)) => ("dark", p),
        _ => bail!("the wall model needs a surface photo: lit, ambient or dark"),
    };
    let mut reflectance = open_rgba(albedo_path, w, h)?;
    // Before the region gains: they correct a material, not the exposure.
    let luma = wall_luma(&reflectance, w, h, &coverage);

    let room_from;
    let room_gain;
    let room = if let Some(p) = &m.dark {
        room_from = "dark";
        room_gain = cal.room_level;
        open_rgba(p, w, h)?
    } else {
        room_from = albedo_from;
        room_gain = cal.room_level * DARK_FROM_LIT;
        reflectance.clone()
    };

    let named: Vec<RegionMask> = m.regions.iter().zip(&masks).map(|(r, mask)| RegionMask {
        id: &r.id,
        label: r.label.as_deref(),
        mask,
        width: w as usize,
        height: h as usize,
    }).collect();
    let missing = cal.bake_region_gain(&mut reflectance, w, h, &named);
    if !missing.is_empty() {
        let known: Vec<&str> = m.regions.iter().flat_map(|r| [Some(r.id.as_str()), r.label.as_deref()]).flatten().collect();
        bail!("region_gain names {missing:?}, not regions (regions: {known:?})");
    }

    // What the Wall correction divides by: the same picture the engine builds.
    let union = (!masks.is_empty()).then(|| {
        let mut union = vec![0u8; (w * h) as usize];
        for mask in &masks {
            for (u, v) in union.iter_mut().zip(mask) {
                *u = (*u).max(*v);
            }
        }
        union
    });
    let (blurred, bw, bh) = crate::wall_model::correction_photo(&reflectance, w, h, union.as_deref());

    // Where light lands.
    let mut gate = vec![0u8; (w * h) as usize];
    let chosen: Vec<&Vec<u8>> = match &m.gate {
        Some(ids) => {
            let mut out = Vec::new();
            for id in ids {
                let Some(i) = m.regions.iter().position(|r| &r.id == id) else {
                    bail!("gate names {id:?}, not a region");
                };
                out.push(&masks[i]);
            }
            out
        }
        None => masks.iter().collect(),
    };
    if chosen.is_empty() {
        gate.fill(255);
    }
    for mask in chosen {
        for (g, v) in gate.iter_mut().zip(mask) {
            *g = g.saturating_add(*v);
        }
    }

    let instance = new_instance();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .context("no compatible GPU adapter found")?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("simulate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .context("creating the GPU device")?;

    let srgb = wgpu::TextureFormat::Rgba8UnormSrgb;
    let light = texture(&device, &queue, w, h, srgb, &vec![0u8; (w * h * 4) as usize]);
    let reflect_tex = texture(&device, &queue, w, h, srgb, &reflectance);
    let room_tex = texture(&device, &queue, w, h, srgb, &room);
    let gate_rgba: Vec<u8> = gate.iter().flat_map(|&g| [g, g, g, 255]).collect();
    let gate_tex = texture(&device, &queue, w, h, wgpu::TextureFormat::Rgba8Unorm, &gate_rgba);
    let blur_tex = texture(&device, &queue, bw, bh, srgb, &blurred);
    // The final pass's sampler: the correction photo is smaller than the frame.
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("simulate correction"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("simulate target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let row = (w * BYTES_PER_PIXEL).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("simulate readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("simulate uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = compose_output_shader(&format!("{WALL_MODEL_WGSL}\n{SHADER}"));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("simulate"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("simulate"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_simulate"),
            targets: &[Some(FORMAT.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let views = [&light, &reflect_tex, &room_tex, &gate_tex, &blur_tex].map(|t| t.create_view(&Default::default()));
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("simulate"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[1]) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[2]) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[3]) },
            wgpu::BindGroupEntry { binding: 4, resource: uniforms.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&views[4]) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });

    let mut out = std::io::stdout().lock();
    let emit = |output: f32, out: &mut std::io::StdoutLock| -> Result<()> {
        queue.write_buffer(&uniforms, 0, bytemuck::bytes_of(&Uniforms {
            dials: cal.dials(),
            wall: [luma.max(1e-3), room_gain, output, 0.0],
            correct: [m.correction, 0.0, 0.0, 0.0],
        }));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("simulate"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().context("the readback never finished")?.context("mapping the readback")?;
        {
            let data = readback.slice(..).get_mapped_range().context("reading the readback")?;
            for y in 0..h as usize {
                out.write_all(&data[y * row as usize..][..(w * BYTES_PER_PIXEL) as usize])?;
            }
        }
        readback.unmap();
        Ok(())
    };

    writeln!(out, "{}", serde_json::json!({ "wall_luma": luma, "albedo_from": albedo_from, "room_from": room_from }))?;
    emit(ROOM, &mut out)?;
    out.flush()?;

    let mut stdin = std::io::stdin().lock();
    let mut frame = vec![0u8; (w * h * 3) as usize];
    let mut rgba = vec![255u8; (w * h * 4) as usize];
    loop {
        let mut flag = [0u8; 1];
        if stdin.read(&mut flag)? == 0 {
            return Ok(());
        }
        stdin.read_exact(&mut frame).context("a short frame on stdin")?;
        for (px, rgb) in rgba.chunks_exact_mut(4).zip(frame.chunks_exact(3)) {
            px[..3].copy_from_slice(rgb);
        }
        write(&queue, &light, w, h, &rgba);
        emit(SEEN, &mut out)?;
        if flag[0] == 1 {
            for output in [IDEAL, INTENDED, SENT, REFLECTED] {
                emit(output, &mut out)?;
            }
        }
        out.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_shader_parses_and_validates() {
        let composed = compose_output_shader(&format!("{WALL_MODEL_WGSL}\n{SHADER}"));
        let module = naga::front::wgsl::parse_str(&composed).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&composed)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("wall_simulate validates");
    }
}
