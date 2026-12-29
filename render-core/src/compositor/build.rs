//! Building a plan: scene → run order → one pass per resolved region, with its
//! image, memory, slots and bake wired up ([`PassPlan::build`]).

use super::*;

pub(super) fn run_order(scene: &SceneFile) -> Vec<RunLayer> {
    let mut out = Vec::new();
    for layer in &scene.layers {
        for (k, stage) in layer.stages.iter().enumerate() {
            out.push(RunLayer {
                spec: layer.stage_as_layer(stage),
                feeds: Some(layer.stages.get(k + 1).map_or(&layer.id, |next| &next.id).clone()),
                fed: k > 0,
                post: false,
                chain: layer.id.clone(),
            });
        }
        out.push(RunLayer { spec: layer.clone(), feeds: None, fed: !layer.stages.is_empty(), post: false, chain: layer.id.clone() });
    }
    // The master effects, each fed by the one before (the first by the composite).
    for (k, post) in scene.post.iter().enumerate() {
        out.push(RunLayer {
            spec: crate::scene::post_as_layer(post),
            feeds: scene.post.get(k + 1).map(|next| next.id.clone()),
            fed: true,
            post: true,
            chain: post.id.clone(),
        });
    }
    out
}

/// What a [`PassPlan::build_with`] takes besides its carry.
#[derive(Default)]
pub struct BuildExtras<'p> {
    /// Images opened already, as (run entry, result).
    pub opened: Option<Vec<(usize, Result<ImageSource>)>>,
    /// The other leg's plan: a clip new to this leg starts where that leg's copy is.
    pub phase: Option<&'p PassPlan>,
}

impl PassPlan {
    /// Build a fresh plan. `gpu` is `&mut` because new user-authored effects
    /// trigger pipeline compilation into the cache.
    ///
    /// On error the caller keeps the previous plan rendering (swap on
    /// success); see `core.rs::rebuild_plan`.
    ///
    /// `scene_dir` resolves the relative clip paths of C5 `image` params;
    /// `carry` says what the plan inherits from its predecessor (clip
    /// streams + playhead continuity — see [`Carry`]).
    pub fn build(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        carry: Carry<'_>,
    ) -> Result<Self> {
        Self::build_with(gpu, pack, scene, registry, scene_dir, carry, BuildExtras::default())
    }

    /// A [`Carry::Fresh`] build whose images [`fresh_image_jobs`] listed and the
    /// caller has opened already, in the same order.
    pub fn build_opened(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        opened: Vec<(usize, Result<ImageSource>)>,
    ) -> Result<Self> {
        let extras = BuildExtras { opened: Some(opened), phase: None };
        Self::build_with(gpu, pack, scene, registry, scene_dir, Carry::Fresh, extras)
    }

    /// [`Self::build`] with what the caller brings: images it opened off the
    /// render thread (listed by [`image_jobs_for`] under the same carry; a slot
    /// the carry now hands on, or one missing, falls back to the carry or an
    /// inline open), and the other leg's plan a new clip takes its phase from
    /// (see `image_target`).
    ///
    /// Every resource the build creates is under one validation scope: a plan
    /// the device refuses (a bind group, texture or pipeline it can't make) is
    /// an `Err`, so the caller keeps the previous plan (§2.14).
    pub fn build_with(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        carry: Carry<'_>,
        extras: BuildExtras<'_>,
    ) -> Result<Self> {
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = Self::build_unscoped(gpu, pack, scene, registry, scene_dir, carry, extras);
        let Some(e) = crate::gpu_guard::ready(scope.pop()).flatten() else { return built };
        let message = gpu.guard.scoped("plan build", e);
        built?;
        crate::gpu_guard::note_plan_rejected();
        Err(anyhow!("the GPU rejected the plan: {message}"))
    }

    fn build_unscoped(
        gpu: &mut GpuContext,
        pack: &LoadedPack,
        scene: &SceneFile,
        registry: &EffectRegistry,
        scene_dir: &Path,
        carry: Carry<'_>,
        extras: BuildExtras<'_>,
    ) -> Result<Self> {
        let BuildExtras { opened, phase } = extras;
        let clock = carry.plan().map_or(ClipClock::ZERO, |p| p.clock);
        // Before any bind group exists: they capture the surface textures' views.
        // A changed photo or depth map re-bakes (inline here, on a worker in `Core`).
        gpu.ensure_surface_bundle(pack);
        let mut sdf_shapes: Vec<Vec<u32>> = Vec::new();
        let mut passes: Vec<LayerPass> = Vec::new();
        let mut picks: Vec<PickGroup> = Vec::new();
        let mut integrators: Vec<Integrator> = Vec::new();
        let mut memories: Vec<LayerMemory> = Vec::new();
        let mut slot_sets: Vec<LayerSlots> = Vec::new();
        let mut bakes: Vec<LayerBake> = Vec::new();
        let mut softs: Vec<LayerSoft> = Vec::new();
        let mut images: Vec<LayerImage> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        // One uniform buffer for the whole plan (see `uniforms`), sized up
        // front: slot 0 + one slot per resolved region.
        let run = run_order(scene);
        let mut pass_count = 0usize;
        for entry in &run {
            let regions = resolve_selector(&entry.spec.select, pack)?.len();
            pass_count += if entry.feeds.is_some() || entry.post { regions.min(1) } else { regions };
        }
        let mut uniforms = PlanUniforms::new(gpu, pass_count);

        // C5 — every image this plan opens afresh, opened up front and in
        // parallel (per layer index; the loop below takes them in order,
        // so warnings stay deterministic).
        let mut opened: Vec<Option<Result<ImageSource>>> = match opened {
            None => open_new_images(gpu, scene, pack, registry, scene_dir, carry, phase),
            Some(done) => {
                let mut slots: Vec<_> = run.iter().map(|_| None).collect();
                for (bi, r) in done {
                    if let Some(slot) = slots.get_mut(bi) {
                        *slot = Some(r);
                    }
                }
                slots
            }
        };

        let canvas = (gpu.composite_width, gpu.composite_height);
        // What the previous run entry rendered into, for the entry it feeds.
        let mut stage_input: Option<usize> = None;
        // The master effects' input (the layers' composite), and whether their mask
        // is white: a `canvas` layer lights between the regions on purpose.
        let mut post_input: Option<usize> = None;
        let post_spill = scene.layers.iter().any(|l| l.select.canvas);
        for (bi, entry) in run.iter().enumerate() {
            let layer = &entry.spec;
            let def = resolve_effect_def(layer, registry)?;
            let (pipeline_key, effect_id) = ensure_pipeline(gpu, &def)?;
            // A blend other than `add` draws through its own variant: build it now,
            // not on the first frame (stages and master effects always add).
            if let Some(p) = gpu.pipeline_cache.get(&pipeline_key) {
                p.composite(&gpu.device, layer.blend);
            }
            let bounds = def.bounds;
            let resolved = LayerEffect::from_params(def, &layer.params)
                .map_err(|e| anyhow!("layer {:?}: {e:#}", layer.id))?;

            let scalar_names: Vec<String> = resolved
                .def
                .inputs
                .iter()
                .filter_map(|i| match i {
                    crate::effects::InputSlot::Scalar { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            // D1: this layer's integrated dials, one integrator each, shared by its passes.
            let integrated: Vec<(usize, usize)> = resolved
                .def
                .inputs
                .iter()
                .filter(|i| matches!(i, crate::effects::InputSlot::Scalar { .. }))
                .enumerate()
                .filter_map(|(k, i)| match i {
                    crate::effects::InputSlot::Scalar { name, meta, .. } => meta.integrate.map(|how| (k, name, how)),
                    _ => None,
                })
                .map(|(k, name, how)| {
                    integrators.push(Integrator::new(&layer.id, &resolved.def.name, name, how, carry.plan()));
                    (k, integrators.len() - 1)
                })
                .collect();

            let mut slices = resolve_selector(&layer.select, pack)?;
            let mut target_shape = slices.clone();
            target_shape.sort_unstable();
            target_shape.dedup();
            // G4: `merge` on one member is a no-op — it keeps its own frame. A stage
            // is always one surface: it renders once, over the layer's whole box.
            let is_post = entry.post;
            let is_stage = entry.feeds.is_some() && !is_post;
            let merged = ((layer.select.merge || is_stage) && slices.len() > 1).then(|| merged_surface(pack, &slices));
            if is_stage {
                slices.truncate(1);
            }
            // `canvas`: one surface, the whole frame (its stages render over all of it too).
            let canvas_surface = layer.select.canvas.then(canvas_surface);
            let is_canvas = layer.select.canvas && !is_stage && !is_post;
            let sibling_count = slices.len() as u32;

            // C5 — open the layer's image once; every resolved region
            // samples the same texture, each placed in its own box. A bad
            // clip is a warning, never a plan failure. A clip the
            // predecessor already plays keeps its position (and, on the same
            // leg, its very stream — see `Carry`).
            if is_post && post_input.is_none() {
                // Where the layers composite when the scene has master effects: handed
                // on like a stage's output, so an edit reallocates nothing.
                let path = PathBuf::from("post:input");
                let prev = match carry {
                    Carry::Replace(p) => p.post_input.map(|i| &p.images[i]).filter(|i| i.source().size() == canvas),
                    _ => None,
                };
                let source = prev.map_or_else(
                    || Arc::new(Mutex::new(ImageSource::stage_output(gpu))),
                    |i| Arc::clone(&i.source),
                );
                images.push(LayerImage::fixed(&layer.id, path, source, None));
                post_input = Some(images.len() - 1);
                stage_input = post_input;
            }
            let fed_by = stage_input.take().filter(|_| entry.fed);
            let image_param = if fed_by.is_some() { None } else { layer_image(&resolved, pack, &layer.id) };
            // A feed's target: the `stage:` pattern one level up, shared by every
            // reader on either leg, and always the whole canvas.
            let feed_image = image_param.as_ref().and_then(|p| p.feed.as_ref()).map(|name| {
                let path = PathBuf::from(format!("feed:{name}"));
                images.push(LayerImage::fixed(&layer.id, path, gpu.feed_target(name), Some(name.clone())));
                (images.len() - 1, ImagePlace::canvas_stretch(), ImageEncoding::Premultiplied, canvas)
            });
            let image = image_param.as_ref().filter(|p| p.feed.is_none()).and_then(|param| {
                let path = scene_dir.join(&param.clip);
                let (prev, raw) = image_target(carry, phase, (&layer.id, &entry.chain), &path, param, clock, 0.0);
                let source = match (carry, prev) {
                    (Carry::Replace(_), Some(i)) => Ok(Arc::clone(&i.source)),
                    _ => opened[bi]
                        .take()
                        .unwrap_or_else(|| ImageSource::open(gpu, &path, opens_at(raw, param, clock), param.window))
                        .map(|s| Arc::new(Mutex::new(s))),
                };
                match source {
                    Ok(source) => {
                        let (encoding, size, duration_sec, has_frame) = {
                            let mut s = source.lock().unwrap_or_else(|e| e.into_inner());
                            // A carried clip that just became a seamless loop.
                            s.ensure_seam(gpu, param.window);
                            (s.encoding(), s.size(), s.clip_timing().map_or(0.0, |(_, _, d)| d), s.has_frame())
                        };
                        // The very stream the replaced plan showed: its picture stays
                        // up through the rebuild. A frame the decoder still owes (a
                        // new trim, a seamless fade's second stream) holds the old one
                        // like a seek does, never blinks the layer dark.
                        let held = matches!(carry, Carry::Replace(_)) && prev.is_some_and(|i| i.current) && has_frame;
                        let mut image = LayerImage {
                            layer_id: layer.id.clone(),
                            path,
                            source,
                            rate: param.rate,
                            beats: param.beats,
                            offset_sec: 0.0,
                            glide: Glide::default(),
                            window: param.window,
                            duration_sec,
                            step_sec: prev.map_or(0.0, |i| i.step_sec),
                            current: false,
                            seam_mix: 0.0,
                            target: deck_target(&layer.select),
                            feed: None,
                            // A pause holds across any rebuild or TAKE (the same
                            // file on the same layer); `raw` is its frame.
                            paused: prev.and_then(|i| i.paused).and(raw),
                            seeking: false,
                        };
                        // `None` joins the free-running clock: no offset.
                        if let Some(raw) = raw {
                            image.play_from(raw, prev.map(|i| i.speed(clock)), clock);
                        }
                        // A beat-synced clip that joins the clock opened at its start.
                        let held = held || (raw.is_none() && param.beats.is_some() && has_frame);
                        let (on, seam) = image.shows(&image.source(), clock);
                        image.current = (on && seam.is_some()) || held;
                        image.seeking = held && !on;
                        image.seam_mix = seam.unwrap_or(0.0);
                        images.push(image);
                        Some((images.len() - 1, param.place, encoding, size))
                    }
                    Err(e) => {
                        warnings.push(format!(
                            "layer {:?}: image {:?} not loaded, layer draws nothing: {e:#}",
                            layer.id, param.clip
                        ));
                        None
                    }
                }
            });
            // A stage's output is a canvas-sized picture in canvas uv: it lands
            // exactly where the stage drew it.
            let image = match fed_by {
                Some(i) => Some((i, ImagePlace::canvas_stretch(), ImageEncoding::Premultiplied, canvas)),
                None => feed_image.or(image),
            };
            // Where a stage renders: handed on from the plan it replaces by the stage's
            // id alone (unique in a scene), whoever reads it now, so an edit reallocates
            // nothing and a fade's outgoing picture is the one the stage keeps drawing.
            let stage_output = entry.feeds.as_ref().map(|reader| {
                let path = PathBuf::from(format!("stage:{}", layer.id));
                let prev = match carry {
                    Carry::Replace(p) => p.images.iter().find(|i| i.path == path && i.source().size() == canvas),
                    _ => None,
                };
                let source = prev.map_or_else(
                    || Arc::new(Mutex::new(ImageSource::stage_output(gpu))),
                    |i| Arc::clone(&i.source),
                );
                images.push(LayerImage::fixed(reader, path, source, None));
                images.len() - 1
            });
            stage_input = stage_output;

            // §5.2 pick — one group per picked layer. Members start
            // inactive; the first tick() runs the initial pick.
            let pick_group = match layer.select.pick.as_ref().filter(|_| !is_stage) {
                Some(pick) => {
                    let rate = match pick.mode {
                        PickMode::RandomEach => {
                            // rate presence is enforced at scene parse.
                            let raw = pick.rate.as_ref().ok_or_else(|| {
                                anyhow!("layer {:?}: pick.rate missing", layer.id)
                            })?;
                            Some(PickRate::parse(raw).map_err(|e| {
                                anyhow!("layer {:?}: {e:#}", layer.id)
                            })?)
                        }
                        PickMode::RandomStatic => None,
                    };
                    picks.push(PickGroup {
                        layer_id: layer.id.clone(),
                        pick_seed: fnv1a(&layer.id),
                        rate,
                        pass_indices: Vec::new(),
                        last_cycle: None,
                    });
                    Some(picks.len() - 1)
                }
                None => None,
            };

            // K4: the layer's memory covers the union of its regions' boxes (a canvas,
            // merged layer or stage: its one surface's), a texel wider each way.
            let surface_box = |slice: u32| canvas_surface.or(merged).map_or_else(|| pack.geoms[slice as usize].region_box_uv(), |(_, b)| b);
            let union = slices.iter().map(|&s| surface_box(s)).fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |a, b| {
                [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
            });
            let memory_index = if resolved.def.memory {
                let shape = resolved.def.memory_shape;
                memory::memory_rect(union, canvas, shape.divisor()).map(|rect| {
                    let mut lm = LayerMemory {
                        layer_id: layer.id.clone(),
                        effect: resolved.def.name.clone(),
                        shape,
                        mips: resolved.def.soft.memory,
                        rect,
                        canvas,
                        box_uv: memory::rect_uv(rect, canvas),
                        memory: None,
                        bound_front: 0,
                        drawn: false,
                        run: false,
                        age: 0,
                    };
                    // Only the same leg's rebuild hands a memory on (K9, K10).
                    if let Carry::Replace(prev) = carry {
                        if let Some(old) = prev.memories.iter().find(|m| m.same_memory(&lm)) {
                            lm.memory = old.memory.clone();
                        }
                    }
                    memories.push(lm);
                    memories.len() - 1
                })
            } else {
                None
            };
            // K12: the layer's slots, carried by the same leg's rebuild (K9, K10).
            let slots_index = resolved.def.slots.then(|| {
                let carried = match carry {
                    Carry::Replace(prev) => prev
                        .slot_sets
                        .iter()
                        .find(|s| s.same_slots(&layer.id, &resolved.def.name))
                        .map(|s| Arc::clone(&s.slots)),
                    _ => None,
                };
                slot_sets.push(LayerSlots {
                    layer_id: layer.id.clone(),
                    effect: resolved.def.name.clone(),
                    slots: carried.unwrap_or_else(|| Arc::new(Slots::new(gpu, &layer.id))),
                    bound_front: 0,
                    drawn: false,
                    run: false,
                    tick_pass: None,
                    age: 0,
                });
                slot_sets.len() - 1
            });
            // The layer's soft image (`sample_image_blur`): this plan's own, so a plan
            // it retires keeps drawing from the one it has.
            let soft_index = (resolved.def.soft.image && (image.is_some() || resolved.def.soft.source)).then(|| {
                let scalars = resolved.def.inputs.iter().filter_map(|i| match i {
                    crate::effects::InputSlot::Scalar { meta, .. } => Some(meta.gates_blur),
                    _ => None,
                });
                let gates = scalars.enumerate().filter_map(|(i, gate)| gate.then_some(i)).collect();
                softs.push(LayerSoft { soft: crate::mips::SoftImage::new(gpu, &layer.id), drawn: false, gates });
                softs.len() - 1
            });
            // Slots, a soft image (and a carried memory) bind once the plan is built (`rebind`).
            let pass_textures = PassTextures::default();
            // P1–P3: the layer's bake covers the same box, once for the whole target (its
            // identity, its distance field), shared through the engine's bakes. The very
            // rect of the memory (same divisor, so whole memory texels): `layer_box` is one
            // box for `sample_feedback` and `sample_prepared` alike.
            let bake_rect = memory::memory_rect(union, canvas, resolved.def.memory_shape.divisor());
            let bake_index = match (resolved.def.prepare, bake_rect) {
                (true, Some(rect)) => gpu.pipeline_cache.get(&pipeline_key).and_then(|p| p.prepare.clone()).map(|pipeline| {
                    let identity = if let Some((identity, _)) = canvas_surface {
                        identity
                    } else if target_shape.len() > 1 {
                        merged_surface(pack, &target_shape).0
                    } else {
                        let s = target_shape[0] as usize;
                        RegionIdentity {
                            region_seed: seed01(&pack.manifest.regions[s].id),
                            region_index: 0,
                            region_count: 1,
                            centroid_uv: pack.geoms[s].centroid_uv,
                            bbox_uv: pack.geoms[s].bbox_uv,
                        }
                    };
                    let g: &GpuContext = gpu;
                    let key = BakeKey {
                        pipeline_key: pipeline_key.clone(),
                        rect,
                        canvas,
                        shape: target_shape.clone(),
                        whole_canvas: layer.select.canvas,
                        pack: pack.pack_dir.clone(),
                        surface: g.bake_surface_version(),
                    };
                    let label = format!("{} ({})", layer.id, resolved.def.name);
                    let want = g.bakes.get_or_make(g, key.clone(), &pipeline, identity, &label);
                    // What this layer showed before keeps drawing until `want` lands (P2).
                    let shown = if want.is_done() {
                        Some(Arc::clone(&want))
                    } else {
                        carry
                            .plan()
                            .and_then(|p| {
                                p.bakes.iter().find(|b| {
                                    b.layer_id == layer.id && b.effect == resolved.def.name && b.key.rect == rect && b.key.canvas == canvas
                                })
                            })
                            .and_then(|b| b.shown.clone())
                    };
                    if !sdf_shapes.contains(&target_shape) {
                        sdf_shapes.push(target_shape.clone());
                    }
                    bakes.push(LayerBake {
                        layer_id: layer.id.clone(),
                        effect: resolved.def.name.clone(),
                        key,
                        identity,
                        label,
                        want,
                        shown,
                    });
                    bakes.len() - 1
                }),
                _ => None,
            };

            for (region_index, slice) in slices.iter().copied().enumerate() {
                let z = pack.manifest.regions[slice as usize].z;
                let geom = pack.geoms[slice as usize];
                let (identity, region_box) = canvas_surface.or(merged).unwrap_or_else(|| {
                    let identity = RegionIdentity {
                        region_seed: seed01(&pack.manifest.regions[slice as usize].id),
                        region_index: region_index as u32,
                        region_count: sibling_count,
                        centroid_uv: geom.centroid_uv,
                        bbox_uv: geom.bbox_uv,
                    };
                    (identity, geom.region_box_uv())
                });
                let scissor = match bounds {
                    _ if is_canvas || is_post => None,
                    _ if is_stage => Some(box_scissor(region_box, canvas)),
                    Bounds::Region => Some(region_scissor(
                        geom.support_uv,
                        (pack.atlas_width, pack.atlas_height),
                        canvas,
                    )),
                    Bounds::Canvas => None,
                };
                let pass_image = image.map(|(i, place, encoding, size)| {
                    (i, image_box(place, region_box, identity.bbox_uv, size, canvas), encoding)
                });
                let group = layer.select.group.clone();
                // A stage's mask is the one-slice white one, and so is a canvas layer's.
                let draw_slice = if is_stage || is_canvas || is_post { 0 } else { pack.feather.draw_slice(group.as_deref(), slice) };
                let mut initial = LayerParamsGpu::build(
                    draw_slice,
                    effect_id,
                    &identity,
                    &vec![0.0; resolved.scalars.len()],
                    &resolved.colors,
                );
                if let Some((i, b, enc)) = pass_image {
                    if images[i].current {
                        initial = initial.with_image(b, enc);
                    }
                }
                let slot = passes.len() + 1;
                uniforms.write(slot, bytemuck::bytes_of(&initial));
                let source = image.map(|(i, ..)| images[i].source());
                let post = is_post.then_some(PostPass { spill: post_spill });
                let binding = PassBinding {
                    layer_id: &layer.id,
                    slot,
                    stage: is_stage,
                    canvas: is_canvas,
                    slice: draw_slice,
                    post: post.map(|p| p.spill),
                };
                let textures = PassTextures { image_seam: source.as_ref().and_then(|s| s.seam_view()), ..pass_textures };
                let bind_group = uniforms.bind_group(gpu, binding, source.as_ref().map(|s| s.view()), None, textures);
                drop(source);
                let sdf_shape = if is_stage || is_canvas || is_post || merged.is_some() { target_shape.clone() } else { vec![slice] };
                let update_scissor = memory_index.map_or([0; 4], |m| {
                    let draw = if is_canvas || is_post { [0, 0, canvas.0, canvas.1] } else { box_scissor(region_box, canvas) };
                    memory::scissor_in(memories[m].rect, draw, memories[m].shape.divisor())
                });
                if !sdf_shapes.contains(&sdf_shape) {
                    sdf_shapes.push(sdf_shape.clone());
                }

                passes.push(LayerPass {
                    layer_id: layer.id.clone(),
                    pipeline_key: pipeline_key.clone(),
                    effect_id,
                    slice: draw_slice,
                    region_slice: slice,
                    group,
                    canvas: is_canvas,
                    z,
                    rank: bi,
                    blend: layer.blend,
                    scalars: resolved.scalars.clone(),
                    scalar_names: scalar_names.clone(),
                    integrated: integrated.clone(),
                    colors: resolved.colors.clone(),
                    sibling_count,
                    identity,
                    pick_group,
                    // Picked passes start dark until the first tick() picks.
                    active: pick_group.is_none(),
                    stage: if is_post { None } else { stage_output },
                    stage_out: None,
                    post,
                    opacity: 1.0,
                    bypass: false,
                    dry: 0.0,
                    image: pass_image,
                    fade: None,
                    sdf_shape,
                    scissor,
                    memory: memory_index,
                    update_scissor,
                    bake: bake_index,
                    memory_read: None,
                    slots: slots_index,
                    slots_alt: None,
                    soft: soft_index,
                    soften: None,
                    slot,
                    bind_group,
                });
            }
        }

        // Stages first (upstream first), then the layers in scene (row) order, each
        // layer's passes by region z; the master effects last, in order.
        passes.sort_by_key(|p| (p.post.is_some(), p.stage.is_none(), p.rank, p.z));

        // Pick groups address passes by post-sort index. The stable sort
        // keeps member order deterministic, which the pick hash relies on.
        for (i, pass) in passes.iter().enumerate() {
            if let Some(g) = pass.pick_group {
                picks[g].pass_indices.push(i);
            }
        }

        // Build-time upload of every slot's initial contents (one staging
        // buffer); per-frame ticks then rewrite only what draws.
        uniforms.upload(gpu);
        gpu.request_region_sdf(pack, sdf_shapes);
        let drawn = vec![false; images.len()];
        let clip_follows = plan_follows(&passes, &images, pack, &mut warnings);
        let mut plan = Self {
            layer_passes: passes,
            integrators,
            memories,
            slot_sets,
            bakes,
            softs,
            dt: 0.0,
            diagnose_memory: carry.plan().is_some_and(|p| p.diagnose_memory),
            picks,
            clear_color: wgpu::Color::BLACK,
            images,
            warnings,
            clock,
            time_origin: ClipClock::ZERO,
            held_until: None,
            clips_ready: true,
            draws_clips: false,
            draws_feeds: false,
            uniforms_fresh: false,
            clip_follows,
            fades: Vec::new(),
            retiring: Vec::new(),
            leaving: None,
            scene: scene.clone(),
            stages_only: false,
            post_input,
            drawn,
            uniforms,
            gpu_rejected_at: None,
            spike_invalid: 0,
        };
        // A carried memory binds from the start (a new one on its first draw), and so
        // do the slots (made with the plan or carried).
        for m in 0..plan.memories.len() {
            if let Some(mem) = plan.memories[m].memory.clone() {
                plan.memories[m].bound_front = memory::lock(&mem).front;
            }
        }
        for ls in &mut plan.slot_sets {
            ls.bound_front = ls.slots.state().front;
        }
        for k in 0..plan.layer_passes.len() {
            let pass = &plan.layer_passes[k];
            if pass.slots.is_some() || pass.soft.is_some() || pass.memory.is_some_and(|m| plan.memories[m].memory.is_some()) {
                plan.rebind(gpu, k);
            }
        }
        // So does a bake that has landed (or the one carried while it re-bakes).
        for b in 0..plan.bakes.len() {
            if plan.bakes[b].shown.is_some() {
                plan.rebind_bake(gpu, b);
            }
        }
        Ok(plan)
    }
}

/// Make sure the pipeline for this effect is compiled. Returns the cache
/// key + effect_id the pass should set in its uniform.
fn ensure_pipeline(gpu: &mut GpuContext, def: &EffectDef) -> Result<(String, u32)> {
    match &def.kind {
        EffectKind::BuiltIn { effect_id } => {
            Ok((BUILTIN_PIPELINE_KEY.to_string(), *effect_id))
        }
        EffectKind::User {
            pipeline_key,
            wgsl,
            source_path: _,
        } => {
            if !gpu.pipeline_cache.contains_key(pipeline_key) {
                gpu.upsert_user_pipeline(pipeline_key, wgsl)
                    .map_err(|e| anyhow!("compiling effect {:?}: {e:#}", def.name))?;
                log::info!("compiled user effect pipeline {:?}", pipeline_key);
            }
            // effect_id is irrelevant for user shaders — the user effect()
            // function has its own behaviour. We still pass 0 so the uniform
            // has a defined value.
            Ok((pipeline_key.clone(), 0))
        }
    }
}
