use super::*;
use crate::surface::{DEPTH_FILE, RELIEF_FILE};
use crate::drivers::SliderBank;
use crate::osc::AudioFeatures;

/// A one-region 64×32 pack in a fresh temp dir.
fn test_pack() -> LoadedPack {
    let dir = std::env::temp_dir().join(format!(
        "wzrd-compositor-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    image::GrayImage::from_pixel(64, 32, image::Luma([255]))
        .save(dir.join("a.png"))
        .unwrap();
    std::fs::write(
        dir.join("pack.json"),
        r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
    )
    .unwrap();
    LoadedPack::load(&dir).unwrap()
}

/// An effect whose image input defaults to the surface draws the pack's lit
/// photo over the whole canvas with nothing in the scene, its dark surface if
/// the pack has no lit one, and a scene `image` param still wins.
#[test]
fn surface_default_binds_the_packs_photo() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no adapter — skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("wzrd-surface-default-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
    for name in ["surface.png", "surface_lit.png", "other.png"] {
        image::RgbaImage::from_pixel(16, 16, image::Rgba([9, 9, 9, 255])).save(dir.join(name)).unwrap();
    }
    let manifest = |lit: &str| {
        format!(r#"{{"version":1,"projector_resolution":[64,32],"surface":"surface.png",{lit}"regions":[{{"id":"a","mask":"a.png"}}]}}"#)
    };
    let registry = EffectRegistry::new(Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects")));
    let scene = |params: &str| {
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":".","layers":[{{"id":"w","select":{{"region":"a"}},"effect":"surfaceWarp","params":{params}}}]}}"#
        ))
        .unwrap()
    };
    let mut bound = |manifest_json: String, params: &str| {
        std::fs::write(dir.join("pack.json"), manifest_json).unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        let plan = PassPlan::build(&mut gpu, &pack, &scene(params), &registry, &dir, Carry::Fresh).unwrap();
        let name = plan.images[0].path.file_name().unwrap().to_string_lossy().into_owned();
        (name, plan.layer_passes[0].image.unwrap().1.uv)
    };

    let canvas = [0.0, 0.0, 1.0, 1.0];
    assert_eq!(bound(manifest(r#""surface_lit":"surface_lit.png","#), "{}"), ("surface_lit.png".into(), canvas));
    assert_eq!(bound(manifest(""), "{}"), ("surface.png".into(), canvas));
    // `tint` is retired but stays declared: shows saved with it must still load.
    assert_eq!(bound(manifest(""), r##"{"tint":"#ff0000"}"##), ("surface.png".into(), canvas));
    let explicit = r#"{"image":{"clip":"other.png","placement":"canvas","fit":"stretch"}}"#;
    assert_eq!(bound(manifest(r#""surface_lit":"surface_lit.png","#), explicit).0, "other.png");

    // The dark photo (`surface_dark`, `sample_image_alt`): whenever the pack has
    // both photos, on every layer, whatever its `image` (surface reads S3).
    let mut alt = |manifest_json: String, params: &str| {
        std::fs::write(dir.join("pack.json"), manifest_json).unwrap();
        let pack = LoadedPack::load(&dir).unwrap();
        PassPlan::build(&mut gpu, &pack, &scene(params), &registry, &dir, Carry::Fresh).unwrap();
        gpu.surface.flags().bundle.dark
    };
    assert!(alt(manifest(r#""surface_lit":"surface_lit.png","#), "{}"));
    assert!(!alt(manifest(""), "{}"));
    assert!(alt(manifest(r#""surface_lit":"surface_lit.png","#), explicit));
}

/// Offscreen device for plan/clip tests; `None` (skip) without an
/// adapter or without BC (HAP) support.
pub(crate) fn test_gpu() -> Option<GpuContext> {
    let pack = test_pack();
    let gpu = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &pack, false, false)).ok()?;
    gpu.bc_supported.then_some(gpu)
}

/// A leg's clock `sec` in, at 120 BPM from beat 0.
fn at(sec: f64) -> ClipClock {
    ClipClock { sec, beats: sec * 2.0, beats_per_sec: 2.0 }
}

fn clip_scene(file: &str, rate: f32) -> SceneFile {
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
    SceneFile::parse(&format!(
        r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},
           "effect":"videoClip","params":{{"image":{{"clip":{clip:?},"rate":{rate}}}}}}}]}}"#
    ))
    .unwrap()
}

fn clip_scene_with(file: &str, image: &str) -> SceneFile {
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
    SceneFile::parse(&format!(
        r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},
           "effect":"videoClip","params":{{"image":{{"clip":{clip:?},{image}}}}}}}]}}"#
    ))
    .unwrap()
}

/// `clip.energy` reads the curve at the source layer's own playhead (a rate
/// shows up as time running faster), keeps going while the source is muted,
/// and reads 0 with nothing on its target. A target the pack doesn't have
/// also warns; a stopped clip is normal and doesn't.
#[test]
fn clip_energy_follows_the_targets_playhead() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap.mov");
    let scene = |target: &str, source: Option<f32>| {
        let source = source.map_or(String::new(), |rate| {
            format!(
                r#"{{"id":"c","select":{{"region":"a"}},"effect":"videoClip","params":{{"image":{{"clip":{clip:?},"rate":{rate}}}}}}},"#
            )
        });
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[{source}{{"id":"f","select":{{"region":"a"}},"effect":"flash",
               "params":{{"envelope":{{"driver":"clip.energy","target":"{target}"}}}}}}]}}"#
        ))
        .unwrap()
    };
    let dir = Path::new("/");
    let envelope = crate::clip_envelope::envelope_for(&clip);
    let start = std::time::Instant::now();
    while !envelope.is_ready() {
        assert!(start.elapsed().as_secs() < 10, "scan never landed");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut build = |s: SceneFile| PassPlan::build(&mut gpu, &pack, &s, &registry, dir, Carry::Fresh).unwrap();
    let mut normal = build(scene("a", Some(1.0)));
    let mut fast = build(scene("a", Some(2.0)));
    let mut silent = build(scene("a", None));
    let mut wrong = build(scene("nope", Some(1.0)));
    drop(build);
    let read = |plan: &PassPlan, ctx: &FrameContext| {
        let pass = plan.layer_passes.iter().find(|p| p.layer_id == "f").unwrap();
        pass.scalars[pass.scalar_names.iter().position(|n| n == "envelope").unwrap()].eval(ctx)
    };
    let mut distinct = std::collections::HashSet::new();
    for t in [0.25f32, 0.5, 0.75] {
        normal.tick(&gpu, &ctx(2.0 * t), &overrides, true);
        fast.tick(&gpu, &ctx(t), &overrides, true);
        let (a, b) = (read(&normal, &ctx(2.0 * t)), read(&fast, &ctx(t)));
        assert!((a - b).abs() < 1e-5, "at {t}: rate 1 reads {a}, rate 2 reads {b}");
        distinct.insert((a * 1e4) as i32);
    }
    assert!(distinct.len() > 1, "not vacuous: the curve moves over the clip");

    // A full-clip loop's raw playhead keeps counting past the clip's end
    // (2 s here): the second time round reads the same as the first.
    normal.tick(&gpu, &ctx(0.5), &overrides, true);
    let first = read(&normal, &ctx(0.5));
    normal.tick(&gpu, &ctx(4.5), &overrides, true);
    assert!((first - read(&normal, &ctx(4.5))).abs() < 1e-5, "looped: {first} vs {}", read(&normal, &ctx(4.5)));

    // Muted: its stream doesn't decode, the curve still moves on.
    overrides.set("c", LAYER_MUTE, 1.0);
    normal.tick(&gpu, &ctx(0.25), &overrides, true);
    let muted = read(&normal, &ctx(0.25));
    overrides.clear("c", LAYER_MUTE);
    normal.tick(&gpu, &ctx(0.25), &overrides, true);
    assert_eq!(muted, read(&normal, &ctx(0.25)));

    silent.tick(&gpu, &ctx(0.5), &overrides, true);
    assert_eq!(read(&silent, &ctx(0.5)), 0.0);
    assert!(silent.warnings.is_empty(), "{:?}", silent.warnings);
    wrong.tick(&gpu, &ctx(0.5), &overrides, true);
    assert_eq!(read(&wrong, &ctx(0.5)), 0.0);
    assert!(wrong.warnings.iter().any(|w| w.contains("nope")), "{:?}", wrong.warnings);
}

/// `live.setParam`: a dial rewired in place reads the new source on the
/// very plan that's playing, and a `clip.energy` route gets its clip wired
/// exactly as a plan built with that scene would.
#[test]
fn set_scalar_rewires_a_dial_on_the_running_plan() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 0.5,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap.mov");
    let envelope = crate::clip_envelope::envelope_for(&clip);
    let start = std::time::Instant::now();
    while !envelope.is_ready() {
        assert!(start.elapsed().as_secs() < 10, "scan never landed");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let scene = |value: &str| {
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[
               {{"id":"c","select":{{"region":"a"}},"effect":"videoClip","params":{{"image":{{"clip":{clip:?}}}}}}},
               {{"id":"f","select":{{"region":"a"}},"effect":"flash","params":{{"envelope":{value}}}}}]}}"#
        ))
        .unwrap()
    };
    let energy = r#"{"driver":"clip.energy","target":"a"}"#;
    let dir = Path::new("/");
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene("0.25"), &registry, dir, Carry::Fresh).unwrap();
    let mut built = PassPlan::build(&mut gpu, &pack, &scene(energy), &registry, dir, Carry::Fresh).unwrap();
    let read = |plan: &PassPlan, ctx: &FrameContext| {
        let pass = plan.layer_passes.iter().find(|p| p.layer_id == "f").unwrap();
        pass.scalars[pass.scalar_names.iter().position(|n| n == "envelope").unwrap()].eval(ctx)
    };
    let parse = |json: &str| ScalarValue::parse(&serde_json::from_str(json).unwrap()).unwrap();
    let mut warnings = Vec::new();

    let mapped = parse(r#"{"driver":"const","value":1,"range":[0.2,0.8]}"#);
    assert!(plan.set_scalar("f", "envelope", &mapped, &pack, &mut warnings));
    assert!((read(&plan, &ctx) - 0.8).abs() < 1e-6);

    assert!(plan.set_scalar("f", "envelope", &parse(energy), &pack, &mut warnings));
    plan.tick(&gpu, &ctx, &overrides, true);
    built.tick(&gpu, &ctx, &overrides, true);
    assert!(read(&built, &ctx) > 0.0, "not vacuous: the clip has energy here");
    assert_eq!(read(&plan, &ctx), read(&built, &ctx));

    assert!(!plan.set_scalar("f", "nope", &mapped, &pack, &mut warnings));
    assert!(!plan.set_scalar("nope", "envelope", &mapped, &pack, &mut warnings));
}

/// A deck clip's `restart` + trim: triggered, it starts at its in point
/// wherever the clock is, and is on screen at once (the frame it opens on
/// is inside the window). A trim edit never moves it off the running
/// stream or jumps its picture; TAKE's mirror keeps its position.
#[test]
fn a_restart_clip_starts_at_its_in_point_and_stays_inside_its_trim() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let dir = Path::new("/");
    // 2 s clip; `a` plays another file first, so the clock is at 7 s when `b` is triggered.
    let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    a.tick(&gpu, &ctx(7.0), &overrides, true);

    let trimmed = r#""rate":1,"restart":true,"in":0.5,"out":1.0"#;
    let mut b = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", trimmed), &registry, dir, Carry::Replace(&a)).unwrap();
    assert!((b.images[0].playhead(at(7.0)) - 1.0).abs() < 1e-6, "in point: {}", b.images[0].playhead(at(7.0)));
    assert!(b.images[0].current, "opens on a frame inside its window");
    b.tick(&gpu, &ctx(7.0), &overrides, true);
    assert!((b.images[0].playhead(at(7.5)) - 1.5).abs() < 1e-6);
    assert!((b.images[0].playhead(at(8.0)) - 1.0).abs() < 1e-6, "wraps at the out point");

    // Widening the trim on the playing clip: same stream, the picture held (1 s
    // at 7 s on both), then on through the wider window.
    let wider = r#""rate":1,"restart":true,"in":0.25,"out":1.0"#;
    let c = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", wider), &registry, dir, Carry::Replace(&b)).unwrap();
    assert!(Arc::ptr_eq(&b.images[0].source, &c.images[0].source));
    assert!((c.images[0].playhead(at(7.0)) - 1.0).abs() < 1e-6, "{}", c.images[0].playhead(at(7.0)));
    assert!((c.images[0].playhead(at(8.0)) - 0.5).abs() < 1e-6, "wraps to the new in point");

    // The other leg opens its own stream at the same position.
    let d = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", wider), &registry, dir, Carry::Mirror(&c)).unwrap();
    assert!(!Arc::ptr_eq(&c.images[0].source, &d.images[0].source));
    assert!((d.images[0].playhead(at(7.5)) - c.images[0].playhead(at(7.5))).abs() < 1e-6);
}

/// A fire's draft copy runs in phase with the wall (video audit #4): the wall
/// fires a `restart` clip at 7 s, the draft copy is built 0.2 s later on the
/// design leg, which had another clip there. With the wall's plan as the phase
/// source the copy joins the wall's position instead of starting at its in
/// point, so the next TAKE doesn't step the wall back. Its images, opened off
/// the render thread first, are the streams the build uses.
#[test]
fn a_fires_draft_copy_runs_in_phase_with_the_wall() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let dir = Path::new("/");
    let restart = r#""rate":1,"restart":true"#;
    let position = |plan: &mut PassPlan| plan.clip_transport("c", None, None).expect("a clip").position_sec;

    // Live: hap.mov plays, then the fire swaps in hap_q.mov at 7 s.
    let mut live_old = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    live_old.tick(&gpu, &ctx(7.0), &overrides, true);
    let mut live = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", restart), &registry, dir, Carry::Replace(&live_old)).unwrap();
    live.tick(&gpu, &ctx(7.2), &overrides, true);
    assert!((position(&mut live) - 0.2).abs() < 1e-6, "the fire restarts: {}", position(&mut live));

    // Design still plays hap.mov; the draft copy lands at 7.2 s.
    let mut design = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    design.tick(&gpu, &ctx(7.2), &overrides, true);
    let copy_scene = clip_scene_with("hap_q.mov", restart);

    // Without a phase source (the old behaviour) the copy trails the wall by 0.2 s.
    let mut alone = PassPlan::build(&mut gpu, &pack, &copy_scene, &registry, dir, Carry::Replace(&design)).unwrap();
    assert!(position(&mut alone).abs() < 1e-6, "{}", position(&mut alone));

    // With the wall's plan: opened off-thread at the wall's position, built on it.
    let jobs = image_jobs_for(&copy_scene, &pack, &registry, dir, Carry::Replace(&design), Some(&live), 0.0);
    assert_eq!(jobs.len(), 1, "the new clip is the only open");
    assert!((jobs[0].1 .1 - 0.2).abs() < 1e-6, "opens on the wall's frame: {}", jobs[0].1 .1);
    let opened = ImageOpens::start(&gpu, jobs).expect("open thread").wait();
    let extras = BuildExtras { opened, phase: Some(&live) };
    let mut copy = PassPlan::build_with(&mut gpu, &pack, &copy_scene, &registry, dir, Carry::Replace(&design), extras).unwrap();
    assert!(copy.images[0].current, "the opened stream holds the playhead frame");
    copy.tick(&gpu, &ctx(7.2), &overrides, true);
    assert!((position(&mut copy) - position(&mut live)).abs() < 1e-6, "in phase: {} vs {}", position(&mut copy), position(&mut live));
    live.tick(&gpu, &ctx(7.7), &overrides, true);
    copy.tick(&gpu, &ctx(7.7), &overrides, true);
    assert!((position(&mut copy) - position(&mut live)).abs() < 1e-6, "and stays so");

    // A clip design already plays keeps its own stream and position: the phase
    // source is only for a clip new to the leg.
    let same = PassPlan::build_with(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Replace(&design), BuildExtras { opened: None, phase: Some(&live) }).unwrap();
    assert!(Arc::ptr_eq(&design.images[0].source, &same.images[0].source));
}

/// Beat sync: a clip of `beats` meets the grid's beats, and nobody sees it get there.
/// Whatever moves it or the grid (a fire or a seek off the beat, sync switched on, a new
/// bar line), its picture never jumps, holds or runs back: it bends its speed and ends
/// up on the beat.
#[test]
fn a_beat_synced_clip_eases_onto_the_beat_and_never_jumps() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32, beat_offset: f32| FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    let dir = Path::new("/");
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{a} is not {b}");
    let raw = |p: &PassPlan| p.images[0].raw_playhead(p.clock);
    // The 2 s clip lasts 8 beats: 0.25 s of clip a beat, 0.5 s a second at 120. Plays the
    // glide out frame by frame and returns the slowest and fastest it ran.
    let ride = |p: &PassPlan, direction: f64| {
        let img = &p.images[0];
        let (mut last, mut lo, mut hi) = (raw(p), f64::MAX, f64::MIN);
        for k in 1..=250 {
            let clock = p.clock.later(k as f64 / 60.0);
            let now = img.raw_playhead(clock);
            let speed = (now - last) * 60.0;
            assert!((speed - img.speed(clock)).abs() < 0.02, "it reports the speed it runs at");
            (last, lo, hi) = (now, lo.min(speed), hi.max(speed));
        }
        let off = last / 0.25 - direction * p.clock.later(250.0 / 60.0).beats;
        near(off, off.round());
        (lo, hi)
    };
    let gentle = |(lo, hi): (f64, f64)| assert!(lo > 0.45 && hi < 0.55, "{lo}..{hi}");
    let synced = r#""beats":8,"restart":true"#;

    // Fired a little late and a little early (beats 14.2 and 14.8).
    for t in [7.1, 7.4] {
        let mut old = PassPlan::build(&mut gpu, &pack, &clip_scene("hap_q.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
        old.tick(&gpu, &ctx(t, 0.0), &overrides, true);
        let mut p = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap.mov", synced), &registry, dir, Carry::Replace(&old)).unwrap();
        near(raw(&p), 0.0);
        assert!(p.images[0].current, "on screen at once");
        gentle(ride(&p, 1.0));
        // A seek goes exactly where it was put.
        p.clip_transport("c", None, Some(1.3));
        near(raw(&p), 1.3);
        gentle(ride(&p, 1.0));
        // The grid jumps 1.6 beats under it (a new bar line, a draft on the wall's clock).
        p.tick(&gpu, &ctx(t + 0.016, 1.6), &overrides, true);
        near(raw(&p), 1.3 + 0.008);
        gentle(ride(&p, 1.0));
        // An edit of the scene in the middle of a glide.
        let q = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap.mov", synced), &registry, dir, Carry::Replace(&p)).unwrap();
        near(raw(&q), raw(&p));
        near(q.images[0].speed(q.clock), p.images[0].speed(p.clock));
    }

    // Sync switched on while a clip plays at 1×: from there, down to the beat's 0.5×.
    let mut old = PassPlan::build(&mut gpu, &pack, &clip_scene("hap_q.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    old.tick(&gpu, &ctx(7.1, 0.0), &overrides, true);
    let on = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", r#""beats":8"#), &registry, dir, Carry::Replace(&old)).unwrap();
    near(raw(&on), 7.1);
    near(on.images[0].speed(on.clock), 1.0);
    let (lo, hi) = ride(&on, 1.0);
    assert!(lo > 0.45 && hi < 1.05, "{lo}..{hi}");
    // Turned around, it plays backwards at once, and still meets every beat.
    let back = PassPlan::build(&mut gpu, &pack, &clip_scene_with("hap_q.mov", r#""beats":8,"rate":-1"#), &registry, dir, Carry::Replace(&old)).unwrap();
    near(raw(&back), 7.1);
    let (lo, hi) = ride(&back, -1.0);
    assert!(lo > -0.55 && hi < -0.45, "{lo}..{hi}");
}

/// The clip-continuity rule (`Carry`): a same-leg rebuild hands the very
/// stream on, a rate edit holds the position, a cross-leg mirror opens
/// its own stream at the same position.
#[test]
fn rebuilds_carry_clips_without_reopening_or_jumping() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let dir = Path::new("/");

    let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    a.tick(&gpu, &ctx(1.0), &overrides, true);
    assert!(a.images[0].current && a.clips_ready());

    // Same leg, rate 1 → 2 at t = 1 s: same stream, playhead still 1 s.
    let b = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 2.0), &registry, dir, Carry::Replace(&a)).unwrap();
    assert!(Arc::ptr_eq(&a.images[0].source, &b.images[0].source));
    assert!((b.images[0].playhead(at(1.0)) - 1.0).abs() < 1e-9);
    assert!((b.images[0].playhead(at(1.5)) - 2.0).abs() < 1e-9); // then 2× on
    assert!(b.images[0].current, "carried clip binds on the first frame");

    // Other leg: own stream, same position, current from the start.
    let c = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 2.0), &registry, dir, Carry::Mirror(&b)).unwrap();
    assert!(!Arc::ptr_eq(&b.images[0].source, &c.images[0].source));
    assert!((c.images[0].playhead(at(1.0)) - 1.0).abs() < 1e-9);
    assert!(c.images[0].current);

    // A different file on the layer is a new clip: its own stream on
    // the stateless playhead (clock × rate), still current at once.
    let d = PassPlan::build(&mut gpu, &pack, &clip_scene("hap_q.mov", 2.0), &registry, dir, Carry::Replace(&b)).unwrap();
    assert!(!Arc::ptr_eq(&b.images[0].source, &d.images[0].source));
    assert!((d.images[0].playhead(at(1.0)) - 2.0).abs() < 1e-9);
    assert!(d.images[0].current);

    // An effect added in front of the clip moves it onto a stage of the same
    // layer: the same stream plays on, so the effect fades in over the same moment.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hap.mov");
    let chained = SceneFile::parse(&format!(
        r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},"effect":"videoClip",
           "stages":[{{"id":"c_clip","effect":"videoClip","params":{{"image":{{"clip":{fixture:?},"rate":2}}}}}}]}}]}}"#
    ))
    .unwrap();
    let h = PassPlan::build(&mut gpu, &pack, &chained, &registry, dir, Carry::Replace(&b)).unwrap();
    let staged = h.images.iter().find(|i| i.layer_id == "c_clip").unwrap();
    assert!(Arc::ptr_eq(&b.images[0].source, &staged.source), "the clip keeps its stream");
    assert!((staged.playhead(at(1.0)) - 1.0).abs() < 1e-9 && staged.current);

    // Dialing a seamless loop's Fade (or the trim) on the wall: the picture never
    // goes dark and never jumps. A 20 s clip at 2 fps, so a jump is more frames
    // than a stream's lag tolerance. Each frame: tick, upload, submit.
    let clip = std::env::temp_dir().join(format!("wzrd-carry-window-{}.mov", std::process::id()));
    crate::video::tests::write_solid_hap(&clip, &(0..40u16).map(|i| i * 1600).collect::<Vec<_>>());
    let seamless = |extra: &str| {
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},"effect":"videoClip",
               "params":{{"image":{{"clip":{clip:?},"loop":"seamless"{extra}}}}}}}]}}"#
        ))
        .unwrap()
    };
    let frame = |gpu: &GpuContext, plan: &mut PassPlan, t: f32| {
        plan.tick(gpu, &ctx(t), &overrides, true);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_uploads(gpu, &mut enc);
        gpu.queue.submit(Some(enc.finish()));
        plan.after_submit();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    };
    let mut e = PassPlan::build(&mut gpu, &pack, &seamless(r#","seam":1"#), &registry, dir, Carry::Fresh).unwrap();
    for _ in 0..500 {
        frame(&gpu, &mut e, 5.0);
        if e.images[0].current {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    frame(&gpu, &mut e, 5.0); // the playhead at rest: a step of 0, the tightest lag tolerance
    assert!(e.images[0].current);
    // A longer fade: the same clip time (6 s), whose frame is already up.
    let f = PassPlan::build(&mut gpu, &pack, &seamless(r#","seam":4"#), &registry, dir, Carry::Replace(&e)).unwrap();
    assert!((f.images[0].playhead(at(5.0)) - 6.0).abs() < 1e-9, "the fade dial doesn't jump the clip");
    assert!(f.images[0].current, "nor blinks it dark");
    // A trim past the playhead (in at 10 s) needs a frame the decoder doesn't
    // have yet: the old one stays up until it lands.
    let mut g = PassPlan::build(&mut gpu, &pack, &seamless(r#","seam":1,"in":0.5"#), &registry, dir, Carry::Replace(&f)).unwrap();
    assert!(g.images[0].current && g.images[0].seeking);
    for _ in 0..500 {
        frame(&gpu, &mut g, 5.0);
        assert!(g.images[0].current, "the old frame holds while the new one decodes");
        if !g.images[0].seeking {
            std::fs::remove_file(&clip).ok();
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("the decoder never delivered the trimmed playhead's frame");
}

/// A clip whose upload lands this frame binds **this** frame (unmute,
/// TAKE, a stream waking from idle): `tick` judges it before the
/// upload and writes the pass unbound; `encode_uploads` makes it
/// current and patches the slot, so the composite in the same submit
/// samples it. While it isn't current it stays unbound (dark).
#[test]
fn a_clip_binds_on_the_frame_its_upload_makes_it_current() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    // 32 frames at 16 fps: a 1 s jump is half the loop away.
    let scene = clip_scene("hap_long.mov", 1.0);
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Fresh).unwrap();
    let bound = |plan: &PassPlan| {
        let p = plan.uniforms.params(plan.layer_passes[0].slot);
        p.image_meta[0] != 0.0
    };
    // The texture holds the open frame (0); the playhead jumps to frame
    // 16 with a small last step, so it reads as not current.
    plan.tick(&gpu, &ctx(0.99), &overrides, true);
    plan.tick(&gpu, &ctx(1.0), &overrides, true);
    assert!(!plan.images[0].current && !bound(&plan) && !plan.clips_ready());
    let unbound = render_composite(&gpu, &plan);

    for _ in 0..500 {
        plan.tick(&gpu, &ctx(1.0), &overrides, true);
        assert!(!plan.images[0].current, "only an upload makes it current");
        assert!(!bound(&plan));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_uploads(&gpu, &mut enc);
        gpu.queue.submit(Some(enc.finish()));
        plan.after_submit();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if plan.images[0].current {
            assert!(bound(&plan), "the slot is patched on the upload frame");
            assert!(plan.clips_ready());
            assert!(
                render_composite(&gpu, &plan) != unbound,
                "the same frame's composite samples the clip"
            );
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("the decoder never delivered the wanted frame");
}

/// A seamless loop cross-fades its end into its start live, with no baked
/// file: mid-fade the layer shows both in equal parts (two streams decoded,
/// bound and mixed), and the loop is the fade shorter.
#[test]
fn a_seamless_loop_blends_its_end_into_its_start() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    // 4 s at 2 fps, red for 2 s, then blue; a 1 s fade. The loop plays 1 s..4 s
    // and over its last second blue (3 s..4 s) fades into red (0 s..1 s).
    let clip = std::env::temp_dir().join(format!("wzrd-seamless-{}.mov", std::process::id()));
    let (red, blue) = (0xF800u16, 0x001Fu16);
    crate::video::tests::write_solid_hap(&clip, &[red, red, red, red, blue, blue, blue, blue]);
    let scene = SceneFile::parse(&format!(
        r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},"effect":"videoClip",
           "params":{{"image":{{"clip":{clip:?},"placement":"canvas","fit":"stretch","loop":"seamless","seam":1}}}}}}]}}"#
    ))
    .unwrap();
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Fresh).unwrap();
    // The layer at raw playhead `t`, once both decoders have caught up.
    let mut shows = |t: f32, want: [f32; 3], what: &str| {
        let ctx = FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        let mut got = [0.0; 3];
        for _ in 0..500 {
            plan.tick(&gpu, &ctx, &overrides, true);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            plan.encode_uploads(&gpu, &mut enc);
            gpu.queue.submit(Some(enc.finish()));
            plan.after_submit();
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            plan.tick(&gpu, &ctx, &overrides, true);
            got = rgb_at(&render_composite(&gpu, &plan), 32);
            if got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.02) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("{what}: got {got:?}, want {want:?}");
    };
    shows(1.0, BLUE, "the body, before the fade (3 s)");
    shows(2.5, [0.5, 0.0, 0.5], "half way through the fade (3.5 s over 0.5 s)");
    shows(3.2, RED, "after the wrap: 1.2 s, where a plain loop would be at 3.2 s");
    std::fs::remove_file(&clip).ok();
}

#[test]
fn fit_modes_resize_into_the_box() {
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
    let target = [0.0, 0.0, 1.0, 1.0];
    // A square image in a 2:1 box.
    assert!(close(fit_uv(ImageFit::Fill, target, (100, 100), (200, 100)), [0.0, -0.5, 1.0, 1.5]));
    assert!(close(fit_uv(ImageFit::Stretch, target, (100, 100), (200, 100)), target));
    assert!(close(fit_uv(ImageFit::Original, target, (50, 50), (200, 100)), [0.375, 0.25, 0.625, 0.75]));
}

#[test]
fn placement_picks_the_box_and_transforms_apply_after_the_fit() {
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
    let source_box = [0.0, 0.0, 1.0, 1.0];
    let bbox = [0.25, 0.25, 0.75, 0.75];
    let place = ImagePlace {
        placement: ImagePlacement::Bounds,
        fit: ImageFit::Stretch,
        rotate: ImageRotate::None,
        rotate_auto: false,
        zoom: 1.0,
        pan: [0.0, 0.0],
        flip_h: false,
        flip_v: false,
        mirror_blend: 0.0,
    };
    let canvas = (100, 100);
    let image_box = |p, s, b, i, c| image_box(p, s, b, i, c).uv;
    // `bounds` is the tight rectangle, not the padded render frame.
    assert!(close(image_box(place, source_box, bbox, (10, 10), canvas), bbox));
    let region = ImagePlace { placement: ImagePlacement::Region, ..place };
    assert!(close(image_box(region, source_box, bbox, (10, 10), canvas), source_box));
    // Zoom around the centre, pan in units of the box.
    let zoomed = ImagePlace { zoom: 2.0, pan: [0.5, 0.0], ..place };
    assert!(close(image_box(zoomed, source_box, bbox, (10, 10), canvas), [0.25, 0.0, 1.25, 1.0]));
    // A flip inverts the rect; `with_image` keeps the scale signed.
    let flipped = ImagePlace { flip_h: true, ..place };
    let b = image_box(flipped, source_box, bbox, (10, 10), canvas);
    assert!(close(b, [0.75, 0.25, 0.25, 0.75]));
    let gpu = <crate::gpu::LayerParamsGpu as bytemuck::Zeroable>::zeroed().with_image(b, ImageEncoding::Rgba);
    assert!((gpu.image_meta[2] + 2.0).abs() < 1e-5, "{:?}", gpu.image_meta);
}

/// A portrait clip on a landscape canvas: `mirror` shows it twice about the centre
/// line instead of cutting two thirds of it, and a quarter turn fills the canvas.
#[test]
fn mirror_and_rotate_fill_a_box_of_the_other_orientation() {
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
    let full = [0.0, 0.0, 1.0, 1.0];
    let place = ImagePlace { placement: ImagePlacement::Canvas, fit: ImageFit::Mirror, ..ImagePlace::canvas_stretch() };
    let (portrait, landscape, canvas) = ((90, 160), (160, 90), (1600, 900));

    // The pair (180×160) covers the canvas by width; the rect is its left copy.
    let r = image_box(place, full, full, portrait, canvas);
    let h = 0.5 * (1600.0 / 180.0 * 160.0) / 900.0;
    assert!(close(r.uv, [0.0, 0.5 - h, 0.5, 0.5 + h]), "{r:?}");
    assert_eq!(r.mode, IMAGE_MIRROR_X);
    // The uniform carries the mode beside the bound flag.
    let gpu = <crate::gpu::LayerParamsGpu as bytemuck::Zeroable>::zeroed().with_image(r, ImageEncoding::Rgba);
    assert_eq!(gpu.image_meta[0], 3.0);
    // A blend overlaps the copies at the centre: the pair is 1.75 images wide (158×160
    // after rounding), so the cover zooms in; the rect is still one whole copy, and
    // the blend rides in the mode's fraction.
    let r = image_box(ImagePlace { mirror_blend: 0.25, ..place }, full, full, portrait, canvas);
    let h = 0.5 * (1600.0 / 158.0 * 160.0) / 900.0;
    assert!(close(r.uv, [0.0, 0.5 - h, 1.0 / 1.75, 0.5 + h]), "{r:?}");
    let gpu = <crate::gpu::LayerParamsGpu as bytemuck::Zeroable>::zeroed().with_image(r, ImageEncoding::Rgba);
    assert_eq!(gpu.image_meta[0], 3.25);
    // A flip along the mirror can't run the symmetric pair backwards (that looks the
    // same): the rect stays put and each copy reads the clip backwards.
    let r = image_box(ImagePlace { flip_h: true, mirror_blend: 0.25, ..place }, full, full, portrait, canvas);
    assert!(close(r.uv, [0.0, 0.5 - h, 1.0 / 1.75, 0.5 + h]) && r.mode == IMAGE_MIRROR_X | IMAGE_READ_FLIP_X, "{r:?}");
    // A clip that already matches its box plays as a plain fill.
    let r = image_box(place, full, full, landscape, canvas);
    assert!(close(r.uv, full) && r.mode == 0, "{r:?}");

    // Clockwise: read transposed, x running backwards; the turned clip fills exactly.
    let turn = ImagePlace { fit: ImageFit::Fill, rotate: ImageRotate::Cw, ..place };
    let r = image_box(turn, full, full, portrait, canvas);
    assert!(close(r.uv, [1.0, 0.0, 0.0, 1.0]) && r.mode == IMAGE_TRANSPOSE, "{r:?}");
    // As a show's default it only turns a clip of the other orientation.
    let auto = ImagePlace { rotate_auto: true, ..turn };
    assert_eq!(image_box(auto, full, full, portrait, canvas), r);
    let r = image_box(auto, full, full, landscape, canvas);
    assert!(close(r.uv, full) && r.mode == 0, "{r:?}");
}

#[test]
fn contain_fits_by_pixel_aspect_and_centres() {
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
    // 16:9 clip on a 16:9 canvas fills it exactly.
    assert!(close(fit_uv(ImageFit::Contain, [0.0, 0.0, 1.0, 1.0], (1920, 1080), (1920, 1080)), [0.0, 0.0, 1.0, 1.0]));
    // Square clip on a 2:1 canvas → pillarboxed, centred.
    assert!(close(fit_uv(ImageFit::Contain, [0.0, 0.0, 1.0, 1.0], (100, 100), (200, 100)), [0.25, 0.0, 0.75, 1.0]));
    // 9:16 clip into a 200×400 px box (on a 400×400 canvas): the box
    // (1:2) is narrower than the clip (0.5625) → full width, height
    // 200 / 0.5625 = 355.6 px, centred.
    let h = 200.0 / 0.5625 / 400.0;
    let b = fit_uv(ImageFit::Contain, [0.25, 0.0, 0.75, 1.0], (9, 16), (400, 400));
    assert!(close(b, [0.25, 0.5 - h / 2.0, 0.75, 0.5 + h / 2.0]), "{b:?}");
    // A 100×400 box (1:4) is narrower still → full width, centred.
    let b = fit_uv(ImageFit::Contain, [0.0, 0.0, 0.25, 1.0], (9, 16), (400, 400));
    let h = 100.0 / 0.5625 / 400.0;
    assert!(close(b, [0.0, 0.5 - h / 2.0, 0.25, 0.5 + h / 2.0]), "{b:?}");
    // 9:16 clip into a wide 400×200 box → full height, width 112.5 px.
    let b = fit_uv(ImageFit::Contain, [0.0, 0.25, 1.0, 0.75], (9, 16), (400, 400));
    let w = 200.0 * 0.5625 / 400.0;
    assert!(close(b, [0.5 - w / 2.0, 0.25, 0.5 + w / 2.0, 0.75]), "{b:?}");
    // Wide clip into a tall box → letterboxed vertically.
    let b = fit_uv(ImageFit::Contain, [0.0, 0.0, 0.5, 1.0], (16, 9), (400, 400));
    assert!(close(b, [0.0, 0.5 - 56.25 / 400.0, 0.5, 0.5 + 56.25 / 400.0]), "{b:?}");
}

/// Read the live composite back (Rgba16Float bytes) after encoding
/// `plan`'s composite pass on its own.
pub(crate) fn render_composite(gpu: &GpuContext, plan: &PassPlan) -> Vec<u8> {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    plan.encode_stages(gpu, &mut enc, &mut None);
    plan.encode_picture(gpu, &mut enc, &gpu.composite_view, &mut None, crate::perf::GpuPass::CompositeLive);
    gpu.queue.submit(Some(enc.finish()));
    read_texture(gpu, &gpu.composite_texture)
}

/// A composite-sized Rgba16Float texture's bytes.
fn read_texture(gpu: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (gpu.composite_width, gpu.composite_height);
    let row = w * 8;
    assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0, "pick an aligned test width");
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scissor test readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit(Some(enc.finish()));
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let bytes = buf.slice(..).get_mapped_range().expect("buffer is mapped").to_vec();
    bytes
}

/// §2.4 output bounds, proven on every shipped effect: with each
/// region pass scissored to its padded mask support the composite is
/// **bit-identical** to the same plan drawn full-canvas. Masks cover a
/// soft edge with a faint tail past the >=128 bbox, a region touching
/// the canvas border, a thin diagonal (low bbox fill) and an all-zero
/// mask (its pass is skipped).
#[test]
fn region_scissor_is_bit_identical_for_every_shipped_effect() {
    let (w, h) = (128u32, 64u32);
    let dir = std::env::temp_dir().join(format!("wzrd-scissor-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mask = |name: &str, f: &dyn Fn(f32, f32) -> u8| {
        image::GrayImage::from_fn(w, h, |x, y| image::Luma([f(x as f32, y as f32)]))
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    mask("soft", &|x, y| {
        let d = ((x - 40.0).powi(2) + (y - 24.0).powi(2)).sqrt();
        if d < 14.0 { ((254.0 * (1.0 - d / 14.0)) as u8).saturating_add(1) } else if d < 18.0 { 1 } else { 0 }
    });
    mask("edge", &|x, y| if x >= 112.0 && y < 20.0 { 255 } else { 0 });
    mask("diag", &|x, y| if y >= 30.0 && (x - 2.0 * y + 10.0).abs() < 2.0 { 200 } else { 0 });
    mask("empty", &|_, _| 0);
    std::fs::write(
        dir.join("pack.json"),
        r#"{"version":1,"projector_resolution":[128,64],"regions":[
            {"id":"soft","mask":"soft.png","tags":["t"]},
            {"id":"edge","mask":"edge.png","tags":["t"]},
            {"id":"diag","mask":"diag.png","tags":["t"]},
            {"id":"empty","mask":"empty.png","tags":["t"]}]}"#,
    )
    .unwrap();
    image::RgbaImage::from_fn(32, 24, |x, y| image::Rgba([(x * 8) as u8, (y * 10) as u8, 180, 200 + y as u8]))
        .save(dir.join("still.png"))
        .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(w, h, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 1.37,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let hap_q = root.join("tests/fixtures/hap_q.mov");
    // One registry per effects folder, shared by its cases: a load parses every
    // shader in the folder, so a registry per case made this test quadratic.
    let mut cases: Vec<(std::rc::Rc<EffectRegistry>, String, String)> = Vec::new();
    for fx_dir in [None, Some(root.join("../library/effects")), Some(root.join("examples/effects"))] {
        let reg = std::rc::Rc::new(EffectRegistry::new(fx_dir.clone()));
        let mut names: Vec<String> = reg
            .effects
            .iter()
            .filter(|(_, d)| fx_dir.is_none() == matches!(d.kind, EffectKind::BuiltIn { .. }))
            .map(|(n, _)| n.clone())
            .collect();
        names.sort();
        for n in names {
            cases.push((reg.clone(), n.clone(), "still.png".into()));
            // HAP Q (scaled YCoCg) through the image path, where BC exists.
            if gpu.bc_supported && matches!(n.as_str(), "edgeGlow" | "waveWarp") {
                cases.push((reg.clone(), n, hap_q.display().to_string()));
            }
        }
    }
    assert!(cases.len() >= 5 + 15 + 8, "expected every shipped effect, got {}", cases.len());

    let (mut lit, mut bounded) = (0, 0);
    for (registry, name, clip) in &cases {
        let def = registry.resolve_named(name).unwrap();
        let has_image = def.inputs.iter().any(|i| matches!(i, crate::effects::InputSlot::Image { .. }));
        let params = if has_image {
            serde_json::json!({ "image": { "clip": clip } })
        } else {
            serde_json::json!({})
        };
        let scene = SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "b", "select": { "group": "t" }, "effect": name, "params": params }]
            })
            .to_string(),
        )
        .unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, registry, &dir, Carry::Fresh)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert!(plan.warnings.is_empty(), "{name}: {:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        let scissored = render_composite(&gpu, &plan);
        let n = plan.layer_passes.iter().filter(|p| p.scissor.is_some()).count();
        assert!(n == 0 || n == plan.layer_passes.len(), "{name}: bounds are per effect");
        assert_eq!(n == 0, def.bounds == Bounds::Canvas, "{name}: scissor follows bounds");
        bounded += (n > 0) as usize;
        for p in &mut plan.layer_passes {
            p.scissor = None;
        }
        let full = render_composite(&gpu, &plan);
        let diff = scissored.chunks(2).zip(full.chunks(2)).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{name} ({clip}): {diff} channels differ between scissored and full-canvas");
        lit += full.iter().any(|&b| b != 0) as usize;
    }
    std::fs::remove_dir_all(&dir).ok();
    // Not vacuous: nearly everything drew light, nearly everything is bounded.
    assert!(lit * 4 >= cases.len() * 3, "only {lit}/{} effects lit any pixel", cases.len());
    assert!(bounded + 1 >= cases.len(), "only {bounded}/{} effects region-bounded", cases.len());
}

/// A pack's `depth.png` reaches every effect as `sample_depth`, as one linear
/// channel (a 16-bit file too), `depth_bound()` says whether there is one, and a
/// plan rebuild notices it arriving or leaving (show setup adds it late). Its
/// `relief.png` the same, signed, through `surface_relief` / `relief_bound()`.
#[test]
fn pack_depth_map_reaches_sample_depth() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no adapter — skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("wzrd-depth-{}", std::process::id()));
    let fx = dir.join("effects").join("depthProbe");
    std::fs::create_dir_all(&fx).unwrap();
    image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
    std::fs::write(
        dir.join("pack.json"),
        r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"}]}"#,
    )
    .unwrap();
    std::fs::write(fx.join("descriptor.json"), r#"{"name":"depthProbe","inputs":[]}"#).unwrap();
    std::fs::write(
        fx.join("shader.wgsl"),
        "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    var v = 0.25;\n    if (depth_bound()) { v = sample_depth(uv); }\n    var r = 0.5 + 0.5 * surface_relief(uv, 0.0);\n    if (!relief_bound()) { r += 0.25; }\n    return vec4<f32>(v, r, v, 1.0) * mask;\n}\n",
    )
    .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    let registry = EffectRegistry::new(Some(dir.join("effects")));
    let scene = SceneFile::parse(
        r#"{"version":1,"pack":".","layers":[{"id":"d","select":{"region":"a"},"effect":"depthProbe"}]}"#,
    )
    .unwrap();
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 1.0,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    // (red = depth, green = 0.5 + 0.5·relief, + 0.25 while `relief_bound()` is false)
    let mut centre = || -> (f32, f32) {
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        let bytes = render_composite(&gpu, &plan);
        let at = 16 * (64 * 8) + 32 * 8;
        let [r, g] = [at, at + 2].map(|i| half::f16::from_bits(u16::from_le_bytes([bytes[i], bytes[i + 1]])).to_f32());
        (r, g)
    };
    let (v, r) = centre();
    assert!((v - 0.25).abs() < 1e-3, "no depth map: depth_bound() is false");
    assert!((r - 0.75).abs() < 1e-3, "no relief map: surface_relief reads 0 and relief_bound() is false ({r})");
    image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(16, 8, image::Luma([128 * 257]))
        .save(dir.join(DEPTH_FILE))
        .unwrap();
    // 8192 / 65535 · 2 − 1 ≈ −0.75: recessed.
    image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(16, 8, image::Luma([8192])).save(dir.join(RELIEF_FILE)).unwrap();
    let (v, r) = centre();
    assert!((v - 128.0 / 255.0).abs() < 5e-4, "16-bit depth 128·257 reads {v}, not 128/255 (linear, not sRGB, not 8-bit)");
    assert!((r - 0.125).abs() < 5e-4, "16-bit relief 8192 reads {}, not −0.75 (signed, 16-bit)", r * 2.0 - 1.0);
    std::fs::remove_file(dir.join(RELIEF_FILE)).unwrap();
    let (v, r) = centre();
    assert!((r - 0.75).abs() < 1e-3 && (v - 128.0 / 255.0).abs() < 5e-4, "a removed relief map unbinds on the next build");
    std::fs::remove_file(dir.join(DEPTH_FILE)).unwrap();
    assert!((centre().0 - 0.25).abs() < 1e-3, "a removed depth map unbinds on the next build");
    std::fs::remove_dir_all(&dir).ok();
}

/// `lit_dark` reaches the pack's second photo, raised to the lit one's brightness.
#[test]
fn surface_photos_blend_at_matched_brightness() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no adapter — skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("wzrd-surface-alt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    image::GrayImage::from_pixel(64, 32, image::Luma([255])).save(dir.join("a.png")).unwrap();
    let photo = |name: &str, rgb: [u8; 3]| {
        image::RgbaImage::from_pixel(16, 16, image::Rgba([rgb[0], rgb[1], rgb[2], 255])).save(dir.join(name)).unwrap();
    };
    photo("surface_lit.png", [128, 128, 128]);
    photo("surface.png", [40, 10, 10]);
    std::fs::write(
        dir.join("pack.json"),
        r#"{"version":1,"projector_resolution":[64,32],"surface":"surface.png","surface_lit":"surface_lit.png","regions":[{"id":"a","mask":"a.png"}]}"#,
    )
    .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    let registry = EffectRegistry::new(Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects")));
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 1.0,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    // The photo straight: no warp, no compensation, no grade.
    let mut centre = |lit_dark: f32| -> [f32; 3] {
        let scene = SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": ".",
                "layers": [{ "id": "w", "select": { "region": "a" }, "effect": "surfaceWarp", "params": {
                    "amount": 0.0, "compensate": 0.0, "gain": 1.0, "lit_dark": lit_dark
                }}]
            })
            .to_string(),
        )
        .unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        let bytes = render_composite(&gpu, &plan);
        // Rgba16Float: decode the positive half-floats of pixel (32, 16).
        let at = 16 * (64 * 8) + 32 * 8;
        std::array::from_fn(|c| {
            let bits = u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]);
            let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
            (1.0 + frac) * 2f32.powi(exp - 15)
        })
    };
    let (lit, dark) = (centre(0.0), centre(1.0));
    std::fs::remove_dir_all(&dir).ok();
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    assert!((lit[0] - lit[1]).abs() < 0.01, "lit is the grey photo: {lit:?}");
    assert!(dark[0] > dark[1] * 3.0, "dark is the red photo: {dark:?}");
    assert!((luma(dark) / luma(lit) - 1.0).abs() < 0.1, "same brightness: {lit:?} {dark:?}");
}

/// A 128×128 pack: `tl` lights the top-left quadrant at half value, `br`
/// the bottom-right one at full value. The `whole` group's union is the
/// canvas, itself a native aspect, so its box is exactly the canvas.
fn merge_fixture(name: &str) -> (PathBuf, LoadedPack) {
    let dir = std::env::temp_dir().join(format!("wzrd-merge-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let quadrant = |file: &str, lit: u8, x: std::ops::Range<u32>, y: std::ops::Range<u32>| {
        image::GrayImage::from_fn(128, 128, |px, py| {
            image::Luma([if x.contains(&px) && y.contains(&py) { lit } else { 0 }])
        })
        .save(dir.join(file))
        .unwrap();
    };
    quadrant("tl.png", 128, 0..64, 0..64);
    quadrant("br.png", 255, 64..128, 64..128);
    image::RgbaImage::from_fn(32, 32, |x, _| image::Rgba([(x * 8) as u8, 255 - (x * 8) as u8, 60, 255]))
        .save(dir.join("gradient.png"))
        .unwrap();
    std::fs::write(
        dir.join("pack.json"),
        serde_json::json!({
            "version": 1, "projector_resolution": [128, 128],
            "regions": [
                { "id": "br", "mask": "br.png", "z": 2 },
                { "id": "tl", "mask": "tl.png", "z": 1 }
            ],
            "groups": [
                { "id": "whole", "members": ["tl", "br"] },
                { "id": "one", "members": ["tl"] }
            ]
        })
        .to_string(),
    )
    .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    (dir, pack)
}

fn clip_layer(select: serde_json::Value, placement: &str) -> SceneFile {
    SceneFile::parse(
        &serde_json::json!({
            "version": 1, "pack": "pack",
            "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                "params": { "image": { "clip": "gradient.png", "placement": placement } } }]
        })
        .to_string(),
    )
    .unwrap()
}

fn inline_fx(body: &str, takes_image: bool) -> serde_json::Value {
    serde_json::json!({
        "inline": true,
        "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {body} }}"),
        "inputs": if takes_image { serde_json::json!([{ "name": "image", "type": "image" }]) } else { serde_json::json!([]) },
    })
}

/// Red channel of the composite at a pixel of a 128-wide `render_composite`.
fn composite_rgb(bytes: &[u8], x: usize, y: usize) -> [f32; 3] {
    let at = y * (128 * 8) + x * 8;
    std::array::from_fn(|c| {
        let bits = u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]);
        let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
        if exp == 0 { 0.0 } else { (1.0 + frac) * 2f32.powi(exp - 15) }
    })
}

fn stage_ctx<'a>(audio: &'a AudioFeatures, sliders: &'a SliderBank) -> FrameContext<'a> {
    FrameContext { elapsed_sec: 1.0, bpm: 120.0, beat_offset: 0.0, audio, sliders, audio_listen: 1.0 }
}

/// The master effects (`post`): they run first to last over the whole composite, each
/// reading the one before; their mask is the union of the regions, so nothing they
/// add reaches the dark between regions unless a `canvas` layer lights it anyway; and
/// bypassing them all draws exactly the bare composite.
#[test]
fn master_effects_run_over_the_composite_and_keep_the_gaps_dark() {
    let (dir, pack) = merge_fixture("post");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
    let ctx = stage_ctx(&audio, &sliders);
    let red = inline_fx("return vec4<f32>(1.0, 0.0, 0.0, 1.0) * mask;", false);
    let to_green = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, c.r, 0.0, c.a) * mask;", true);
    let to_blue = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, 0.0, c.g, c.a) * mask;", true);
    let fill = inline_fx("return vec4<f32>(1.0, 1.0, 1.0, 1.0) * mask;", true);
    let mut render = |layers: serde_json::Value, post: serde_json::Value, overrides: &ParamOverrides| {
        let scene = SceneFile::parse(
            &serde_json::json!({ "version": 1, "pack": "pack", "layers": layers, "post": post }).to_string(),
        )
        .unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, overrides, true);
        render_composite(&gpu, &plan)
    };
    let none = ParamOverrides::new();
    let br = serde_json::json!([{ "id": "lit", "select": { "region": "br" }, "effect": red }]);
    let (inside, gap) = ((96, 96), (96, 32));

    // In order: red → green → blue. Reversed, the blue one would read no green.
    let chain = serde_json::json!([{ "id": "g", "effect": to_green }, { "id": "b", "effect": to_blue }]);
    let out = render(br.clone(), chain.clone(), &none);
    assert_eq!(composite_rgb(&out, inside.0, inside.1), [0.0, 0.0, 1.0], "first to last over the composite");

    // A master effect that lights everything is cut back to the regions.
    let filled = render(br.clone(), serde_json::json!([{ "id": "f", "effect": fill }]), &none);
    assert_eq!(composite_rgb(&filled, inside.0, inside.1), [1.0, 1.0, 1.0]);
    assert_eq!(composite_rgb(&filled, gap.0, gap.1), [0.0, 0.0, 0.0], "the dark between regions stays dark");
    let half = composite_rgb(&filled, 32, 32);
    assert!((half[0] - 0.5).abs() < 0.01, "the union keeps a region's own mask: {half:?}");

    // …unless a canvas layer lights the whole frame anyway.
    let with_canvas = serde_json::json!([
        { "id": "lit", "select": { "region": "br" }, "effect": red },
        { "id": "frame", "select": { "canvas": true }, "effect": inline_fx("return vec4<f32>(0.0);", false) }
    ]);
    let spilled = render(with_canvas, serde_json::json!([{ "id": "f", "effect": fill }]), &none);
    assert_eq!(composite_rgb(&spilled, gap.0, gap.1), [1.0, 1.0, 1.0], "white mask beside a canvas layer");

    // Between 0 and 1, `@bypass` mixes the input back in (the strength slider): half
    // dry over red → half red, half green.
    let half_dry = ParamOverrides::new();
    half_dry.set("g", LAYER_BYPASS, 0.5);
    let mixed = render(br.clone(), serde_json::json!([{ "id": "g", "effect": to_green }]), &half_dry);
    let m = composite_rgb(&mixed, inside.0, inside.1);
    assert!((m[0] - 0.5).abs() < 0.01 && (m[1] - 0.5).abs() < 0.01 && m[2] == 0.0, "half dry: {m:?}");

    // Every master effect bypassed: the bare composite, bit for bit.
    let bare = render(br.clone(), serde_json::json!([]), &none);
    let bypassed = ParamOverrides::new();
    bypassed.set("g", LAYER_BYPASS, 1.0);
    bypassed.set("b", LAYER_BYPASS, 1.0);
    assert_eq!(render(br.clone(), chain.clone(), &bypassed), bare);

    // One at strength 0 has no pass: the picture is the chain without it, bit for bit
    // (the first: the layers composite into what the second reads; the last: the
    // first renders straight into the leg's picture).
    for (off, kept) in [("g", &to_blue), ("b", &to_green)] {
        let one_off = ParamOverrides::new();
        one_off.set(off, LAYER_BYPASS, 1.0);
        let without = render(br.clone(), serde_json::json!([{ "id": "k", "effect": kept }]), &none);
        assert_eq!(render(br.clone(), chain.clone(), &one_off), without, "{off} at strength 0");
    }

    // Master effect ids share the layer id space.
    let clash = serde_json::json!({ "version": 1, "pack": "pack", "layers": br, "post": [{ "id": "lit", "effect": fill }] });
    assert!(SceneFile::parse(&clash.to_string()).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// A generator through a clip effect: the generator paints its whole box unmasked
/// (alpha 0 still reads as light), only the layer's own effect is cut to the
/// region, and the stage itself never reaches the composite. A second stage reads
/// the first's output.
#[test]
fn a_stage_feeds_the_layers_effect() {
    let (dir, pack) = merge_fixture("stage");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let gen = inline_fx("return vec4<f32>(mask, 0.0, 0.0, 0.0);", false);
    let read = inline_fx("return sample_image(uv) * mask;", true);
    let swap = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, c.r, 0.0, c.a);", true);

    let mut render = |stages: serde_json::Value, select: serde_json::Value| {
        let scene = SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "fx", "select": select, "stages": stages, "effect": read }]
            })
            .to_string(),
        )
        .unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        render_composite(&gpu, &plan)
    };

    // `tl`'s mask is half: one cut by the layer's effect, not two.
    let one = render(serde_json::json!([{ "id": "gen", "effect": gen }]), serde_json::json!({ "region": "tl" }));
    let lit = composite_rgb(&one, 32, 32);
    assert!(lit[0] > 0.4 && lit[0] < 0.6, "masked once: {lit:?}");
    assert_eq!(composite_rgb(&one, 96, 96)[0], 0.0, "nothing outside the region");

    // Without its stage the same effect has nothing to read.
    let none = render(serde_json::json!([]), serde_json::json!({ "region": "tl" }));
    assert_eq!(composite_rgb(&none, 32, 32)[0], 0.0);

    // Two stages, and a group lit member by member from one source.
    let two = render(
        serde_json::json!([{ "id": "gen", "effect": gen }, { "id": "swap", "effect": swap }]),
        serde_json::json!({ "group": "whole" }),
    );
    let (tl, br) = (composite_rgb(&two, 32, 32), composite_rgb(&two, 96, 96));
    assert!(tl[0] == 0.0 && tl[1] > 0.4 && tl[1] < 0.6, "the second stage read the first: {tl:?}");
    assert!(br[1] > 0.9, "each member reads the one source: {br:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `@bypass` takes one effect out of a chain with no rebuild: a bypassed stage hands
/// its input on, a bypassed layer effect shows what its stage made (still masked),
/// and clearing the pin brings the effect back on the same plan.
#[test]
fn a_bypassed_stage_hands_its_input_on() {
    let (dir, pack) = merge_fixture("stage-bypass");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let gen = inline_fx("return vec4<f32>(1.0, 0.0, 0.0, 1.0);", false);
    let swap = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, c.r, 0.0, c.a);", true);
    let blue = inline_fx("let c = sample_image(uv); return vec4<f32>(0.0, 0.0, c.r + c.g, c.a) * mask;", true);
    let scene = SceneFile::parse(
        &serde_json::json!({
            "version": 1, "pack": "pack",
            "layers": [{ "id": "fx", "select": { "region": "br" },
                         "stages": [{ "id": "gen", "effect": gen }, { "id": "swap", "effect": swap }],
                         "effect": blue }]
        })
        .to_string(),
    )
    .unwrap();
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    let at = |plan: &mut PassPlan| {
        plan.tick(&gpu, &ctx, &overrides, true);
        composite_rgb(&render_composite(&gpu, plan), 96, 96)
    };
    let on = at(&mut plan);
    assert!(on[2] > 0.9 && on[0] == 0.0 && on[1] == 0.0, "whole chain: {on:?}");

    // A deck tile's thumbnail (`layer.snapshot` with `bypass`): the source alone, and
    // the plan plays on as it was, with no tick in between.
    let (raw, rect) = plan.render_layer_raw(&gpu, "fx", &["swap".to_string(), "fx".to_string()]).unwrap();
    let shot = composite_rgb(&read_texture(&gpu, &raw), 96, 96);
    assert!(shot[0] > 0.9 && shot[1] == 0.0 && shot[2] == 0.0, "the raw generator, no effects: {shot:?}");
    assert!(rect[0] >= 32 && rect[1] >= 32, "cropped to the layer's region: {rect:?}");
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    plan.encode_picture(&gpu, &mut enc, &gpu.composite_view, &mut None, crate::perf::GpuPass::CompositeLive);
    gpu.queue.submit(Some(enc.finish()));
    let after = composite_rgb(&read_texture(&gpu, &gpu.composite_texture), 96, 96);
    assert_eq!(after, on, "the snapshot left the effects on: stages redrawn, uniforms restored");

    overrides.set("swap", LAYER_BYPASS, 1.0);
    let mid = at(&mut plan);
    assert!(mid[2] > 0.9, "the layer's effect reads the generator straight through: {mid:?}");
    // At strength 0 the stage has no pass: the generator renders into its output.
    let stage = |plan: &PassPlan, id: &str| plan.layer_passes.iter().find(|p| p.layer_id == id).map(|p| (p.stage, p.stage_out)).unwrap();
    assert_eq!(stage(&plan, "swap").1, None, "a stage at strength 0 behind another stage doesn't run");
    assert_eq!(stage(&plan, "gen").1, stage(&plan, "swap").0, "the stage before it renders in its place");

    overrides.set("fx", LAYER_BYPASS, 1.0);
    let top = at(&mut plan);
    assert!(top[0] > 0.9 && top[2] == 0.0, "the layer shows its first stage: {top:?}");
    assert_eq!(composite_rgb(&render_composite(&gpu, &plan), 32, 32), [0.0; 3], "still masked to its region");

    overrides.clear("swap", LAYER_BYPASS);
    let only_top = at(&mut plan);
    assert!(only_top[1] > 0.9 && only_top[0] == 0.0, "the stage is back, the layer's effect still out: {only_top:?}");
    assert_eq!(stage(&plan, "gen").1, stage(&plan, "gen").0, "and the generator renders into its own output again");
    std::fs::remove_dir_all(&dir).ok();
}

/// A muted layer costs nothing upstream, and a layer that leaves its stage keeps
/// it rendering for the fade (offscreen: the raw generator never shows).
#[test]
fn stages_run_only_for_a_reader_and_through_a_fade() {
    let (dir, pack) = merge_fixture("stage-fade");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let gen = inline_fx("return vec4<f32>(1.0, 1.0, 1.0, 1.0);", false);
    let read = inline_fx("return sample_image(uv) * mask;", true);
    let scene = |stages: serde_json::Value| {
        SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "fx", "select": { "region": "br" }, "stages": stages, "effect": read }]
            })
            .to_string(),
        )
        .unwrap()
    };
    let with = scene(serde_json::json!([{ "id": "gen", "effect": gen }]));
    let mut a = PassPlan::build(&mut gpu, &pack, &with, &registry, &dir, Carry::Fresh).unwrap();
    a.tick(&gpu, &ctx, &overrides, true);
    assert_eq!(a.layer_passes[0].layer_id, "gen", "stages sort first");
    assert!(a.layer_passes[0].active);

    overrides.set("fx", LAYER_MUTE, 1.0);
    a.tick(&gpu, &ctx, &overrides, true);
    assert!(!a.layer_passes[0].active, "muted: the stage doesn't run");
    overrides.clear("fx", LAYER_MUTE);
    a.tick(&gpu, &ctx, &overrides, true);

    // The same output is handed on through an edit.
    let mut b = PassPlan::build(&mut gpu, &pack, &with, &registry, &dir, Carry::Replace(&a)).unwrap();
    assert!(Arc::ptr_eq(&a.images[0].source, &b.images[0].source), "an edit reallocates nothing");
    b.tick(&gpu, &ctx, &overrides, true);

    // The clip a stage's effect reads changes (a deck click on a row with an FX
    // chain): the stage blends old into new itself. It used to cut.
    for (name, colour) in [("red", [255, 0, 0, 255]), ("blue", [0, 0, 255, 255])] {
        image::RgbaImage::from_pixel(8, 8, image::Rgba(colour)).save(dir.join(format!("{name}.png"))).unwrap();
    }
    let reads = |clip: &str| scene(serde_json::json!([{ "id": "st", "effect": read, "params": { "image": { "clip": format!("{clip}.png") } } }]));
    let mut red = PassPlan::build(&mut gpu, &pack, &reads("red"), &registry, &dir, Carry::Fresh).unwrap();
    red.tick(&gpu, &ctx, &overrides, true);
    let mut blue = PassPlan::build(&mut gpu, &pack, &reads("blue"), &registry, &dir, Carry::Replace(&red)).unwrap();
    blue.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut red, ClipFadeSpec { seconds: 1000.0, mode: 0 }, None, &ParamOverrides::default());
    blue.tick(&gpu, &ctx, &overrides, true);
    blue.tick(&gpu, &ctx, &overrides, true);
    let px = composite_rgb(&render_composite(&gpu, &blue), 96, 96);
    assert!(px[0] > 0.5 && px[2] < 0.5, "a stage's clip change starts from the old clip: {px:?}");

    // Leaving the stage: a fade from its still-moving output, nothing composited raw.
    let without = scene(serde_json::json!([]));
    let mut c = PassPlan::build(&mut gpu, &pack, &without, &registry, &dir, Carry::Replace(&b)).unwrap();
    c.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut b, ClipFadeSpec { seconds: 10.0, mode: 0 }, None, &ParamOverrides::default());
    assert_eq!(c.retiring.len(), 1);
    assert!(c.retiring[0].plan.stages_only);
    c.tick(&gpu, &ctx, &overrides, true);
    c.tick(&gpu, &ctx, &overrides, true);
    assert!(c.retiring[0].plan.layer_passes[0].active, "the old stage still runs");
    let bytes = render_composite(&gpu, &c);
    let r = composite_rgb(&bytes, 96, 96)[0];
    assert!(r > 0.5, "mid-fade the old source still shows: {r}");
    assert_eq!(composite_rgb(&bytes, 32, 32)[0], 0.0, "and never raw, outside the region");
    std::fs::remove_dir_all(&dir).ok();
}

/// The FX stack's last effect removed on the wall: the stage before it (here at 40%,
/// a `@bypass` pin of 0.6) now runs as the layer, and the app moves its pin to the
/// layer's id in the same load. The fade used to read the old stage's output under
/// the new pins, where it had none: it showed at full, then eased down to 40%.
#[test]
fn removing_the_last_effect_keeps_the_one_before_it_at_its_strength() {
    let (dir, pack) = merge_fixture("stage-top-removed");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let white = inline_fx("return vec4<f32>(1.0, 1.0, 1.0, 1.0);", false);
    let red_only = inline_fx("return sample_image(uv) * vec4<f32>(1.0, 0.0, 0.0, 1.0) * mask;", true);
    let read = inline_fx("return sample_image(uv) * mask;", true);
    let scene = |stages: serde_json::Value, effect: &serde_json::Value| {
        SceneFile::parse(
            &serde_json::json!({ "version": 1, "pack": "pack", "layers": [{ "id": "fx", "select": { "region": "br" }, "stages": stages, "effect": effect }] })
                .to_string(),
        )
        .unwrap()
    };
    let before = scene(serde_json::json!([{ "id": "gen", "effect": white }, { "id": "fx_riso", "effect": red_only }]), &read);
    let mut a = PassPlan::build(&mut gpu, &pack, &before, &registry, &dir, Carry::Fresh).unwrap();
    overrides.set("fx_riso", LAYER_BYPASS, 0.6);
    a.tick(&gpu, &ctx, &overrides, true);
    let green = |gpu: &GpuContext, plan: &PassPlan| composite_rgb(&render_composite(gpu, plan), 96, 96)[1];
    assert!((green(&gpu, &a) - 0.6).abs() < 0.02, "40% red-only over white");

    let after = scene(serde_json::json!([{ "id": "gen", "effect": white }]), &red_only);
    let mut b = PassPlan::build(&mut gpu, &pack, &after, &registry, &dir, Carry::Replace(&a)).unwrap();
    b.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut a, ClipFadeSpec { seconds: LONG_FADE, mode: 0 }, None, &overrides);
    drop(a);
    // The load's pins land after the swap: the strength moves to the layer's id.
    overrides.clear("fx_riso", LAYER_BYPASS);
    overrides.set("fx", LAYER_BYPASS, 0.6);
    b.tick(&gpu, &ctx, &overrides, true);
    b.tick(&gpu, &ctx, &overrides, true);
    let g = green(&gpu, &b);
    assert!((g - 0.6).abs() < 0.05, "mid-fade the picture holds at 40%, never full strength: {g}");
    std::fs::remove_dir_all(&dir).ok();
}

/// The backlog crash: a memory stage whose reader leaves the chain. The old chain
/// retires over the clip fade (a `stages_only` plan, the memory stage included: the
/// stage that left reads it) while the new plan carries the stage's memory.
/// Both used to tick the one shared pair, flipping its front twice a frame, so an
/// update rendered into the texture its own bind group read (fatal wgpu validation).
/// The retiring chain keeps a copy of its own: the new chain's memory carries on
/// unbroken, the old one fades out from where it was.
#[test]
fn a_memory_stage_upstream_of_a_leaving_stage_keeps_both_memories_apart() {
    let (dir, pack) = merge_fixture("stage-memory-fade");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let trail = memory_fx("trail", ACC_UPDATE, "return sample_image(uv) + sample_feedback(uv) * mask;", serde_json::json!([{ "name": "image", "type": "image" }]));
    let read = inline_fx("return sample_image(uv) * mask;", true);
    let scene = |stages: serde_json::Value| {
        memory_scene(serde_json::json!([{ "id": "fx", "select": { "region": "br" }, "stages": stages, "effect": read }]))
    };
    let one = scene(serde_json::json!([{ "id": "trail", "effect": trail }, { "id": "after", "effect": read }]));
    let mut a = PassPlan::build(&mut gpu, &pack, &one, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut a, &overrides, 0..31);
    let carried = channel_range(&gpu, &a, "trail", 0).1;
    assert!((carried - 0.5).abs() < 2e-3, "30 updates before the edit: {carried}");

    let two = scene(serde_json::json!([{ "id": "trail", "effect": trail }]));
    let mut b = PassPlan::build(&mut gpu, &pack, &two, &registry, &dir, Carry::Replace(&a)).unwrap();
    b.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut a, ClipFadeSpec { seconds: LONG_FADE, mode: 0 }, None, &ParamOverrides::default());
    drop(a);
    assert_eq!(b.retiring.len(), 1, "the old chain plays out");
    assert!(b.retiring[0].plan.stages_only);
    // Every frame used to panic on the first update here; odd and even counts both.
    run_frames(&gpu, &mut b, &overrides, 31..41);
    let new = channel_range(&gpu, &b, "trail", 0).1;
    // f16 rounding: 40 accumulations of 1/60 drift ~2e-3; a double update would be +1/6.
    assert!((new - (0.5 + 10.0 / 60.0)).abs() < 4e-3, "the new chain's memory carried on, once a frame: {new}");
    let old = channel_range(&gpu, &b.retiring[0].plan, "trail", 0).1;
    assert!((old - (0.5 + 10.0 / 60.0)).abs() < 4e-3, "the old chain's copy ran on its own: {old}");

    // Slots (K12) carry the same way: each chain ticks its own, once a frame.
    let counter = slots_fx("count", COUNT_TICK, None, "return sample_image(uv) * mask;", serde_json::json!([{ "name": "image", "type": "image" }]));
    let one = scene(serde_json::json!([{ "id": "count", "effect": counter }, { "id": "after", "effect": read }]));
    let mut c = PassPlan::build(&mut gpu, &pack, &one, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut c, &overrides, 0..31);
    let before = slot_of(&gpu, &c, "count", 0)[0];
    let two = scene(serde_json::json!([{ "id": "count", "effect": counter }]));
    let mut d = PassPlan::build(&mut gpu, &pack, &two, &registry, &dir, Carry::Replace(&c)).unwrap();
    d.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut c, ClipFadeSpec { seconds: LONG_FADE, mode: 0 }, None, &ParamOverrides::default());
    drop(c);
    run_frames(&gpu, &mut d, &overrides, 31..41);
    assert_eq!(slot_of(&gpu, &d, "count", 0)[0], before + 10.0, "the new chain ticked once a frame");
    assert_eq!(slot_of(&gpu, &d.retiring[0].plan, "count", 0)[0], before + 10.0, "and so did the old chain's copy");
    std::fs::remove_dir_all(&dir).ok();
}

/// G4: every pass of a merged layer reads the same frame (union bbox,
/// area-weighted centroid, joint seed, index 0 of 1, shared image box) but
/// still masks and scissors to its own region, in its own `z` order. On
/// one member it changes nothing.
#[test]
fn merged_passes_share_a_frame_but_keep_own_slice_and_scissor() {
    let (dir, pack) = merge_fixture("frame");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let group = serde_json::json!({ "group": "whole", "merge": true });
    let plan = PassPlan::build(&mut gpu, &pack, &clip_layer(group, "region"), &registry, &dir, Carry::Fresh).unwrap();

    let [tl, br] = [&plan.layer_passes[0], &plan.layer_passes[1]];
    assert_eq!((tl.slice, tl.z, br.slice, br.z), (1, 1, 0, 2));
    assert_eq!(tl.scissor, Some([0, 0, 66, 66]));
    assert_eq!(br.scissor, Some([62, 62, 66, 66]));
    for pass in [tl, br] {
        let id = pass.identity;
        assert_eq!(id.region_seed, seed01("br,tl"), "sorted member ids, whatever the group's order");
        assert_eq!((id.region_index, id.region_count), (0, 1));
        assert_eq!(id.bbox_uv, [0.0, 0.0, 1.0, 1.0]);
        // Own centroids 31.5 and 95.5 of 128; `br` holds 255/383 of the
        // mask weight.
        let centroid = (31.5 + 64.0 * 255.0 / 383.0) / 128.0;
        assert!((id.centroid_uv[0] - centroid).abs() < 1e-5, "{:?}", id.centroid_uv);
        assert!((id.centroid_uv[1] - centroid).abs() < 1e-5, "{:?}", id.centroid_uv);
        assert_eq!(pass.image.unwrap().1.uv, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(pass.sibling_count, 2, "the rack's affects count stays the region count");
    }

    // One member: exactly the plain layer.
    let merged = serde_json::json!({ "group": "one", "merge": true });
    let plain = serde_json::json!({ "group": "one" });
    let merged = PassPlan::build(&mut gpu, &pack, &clip_layer(merged, "region"), &registry, &dir, Carry::Fresh).unwrap();
    let plain = PassPlan::build(&mut gpu, &pack, &clip_layer(plain, "region"), &registry, &dir, Carry::Fresh).unwrap();
    let (a, b) = (&merged.layer_passes[0], &plain.layer_passes[0]);
    assert_eq!(a.identity.region_seed, seed01("tl"));
    assert_eq!(a.identity.region_seed, b.identity.region_seed);
    assert_eq!(a.identity.bbox_uv, b.identity.bbox_uv);
    assert_eq!(a.image.unwrap().1, b.image.unwrap().1);
    std::fs::remove_dir_all(dir).ok();
}

/// The point of `merge`: a region-placed clip spans the union. With a group
/// box equal to the canvas, the merged composite must be bit-identical to
/// the same masks showing that clip placed on the whole canvas — and not
/// the per-region placement, where the clip restarts in each member.
#[test]
fn a_merged_clip_shows_one_image_across_the_union() {
    let (dir, pack) = merge_fixture("clip");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 0.0,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let mut composite = |select: serde_json::Value, placement: &str| {
        let scene = clip_layer(select, placement);
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        render_composite(&gpu, &plan)
    };
    let merged = composite(serde_json::json!({ "group": "whole", "merge": true }), "region");
    let on_canvas = composite(serde_json::json!({ "group": "whole" }), "canvas");
    let per_region = composite(serde_json::json!({ "group": "whole" }), "region");
    std::fs::remove_dir_all(&dir).ok();
    assert!(merged.iter().any(|&b| b != 0), "the clip lit nothing");
    assert!(merged == on_canvas, "a merged clip must be one image across the union");
    assert!(merged != per_region, "not vacuous: separate placement restarts the clip per region");
}

/// Two solid stills on one full-canvas region, and the render bench the
/// clip-fade tests share.
struct FadeBench {
    dir: PathBuf,
    gpu: GpuContext,
    pack: LoadedPack,
    registry: EffectRegistry,
    audio: Arc<AudioFeatures>,
    sliders: Arc<SliderBank>,
    overrides: Arc<ParamOverrides>,
}

impl FadeBench {
    fn new(name: &str) -> Option<Self> {
        let pack = test_pack();
        let gpu = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &pack, false, false)).ok()?;
        let dir = std::env::temp_dir().join(format!("wzrd-fade-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 0, 0, 255])).save(dir.join("red.png")).unwrap();
        image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 255, 255])).save(dir.join("blue.png")).unwrap();
        image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 255, 0, 255])).save(dir.join("green.png")).unwrap();
        Some(Self {
            dir,
            gpu,
            pack,
            registry: EffectRegistry::new(None),
            audio: AudioFeatures::new(),
            sliders: SliderBank::new(),
            overrides: ParamOverrides::new(),
        })
    }

    fn scene(clip: Option<&str>) -> SceneFile {
        let image = clip.map_or(String::new(), |c| {
            format!(r#","params":{{"image":{{"clip":"{c}.png","placement":"canvas","fit":"stretch"}}}}"#)
        });
        SceneFile::parse(&format!(
            r#"{{"version":1,"pack":"pack","layers":[{{"id":"c","select":{{"region":"a"}},"effect":"videoClip"{image}}}]}}"#
        ))
        .unwrap()
    }

    /// The plan replacing `prev` once `clip` is clicked.
    fn click(&mut self, prev: Option<&mut PassPlan>, clip: Option<&str>, spec: ClipFadeSpec) -> PassPlan {
        self.apply(prev, &Self::scene(clip), spec)
    }

    fn apply(&mut self, prev: Option<&mut PassPlan>, scene: &SceneFile, spec: ClipFadeSpec) -> PassPlan {
        let carry = prev.as_deref().map_or(Carry::Fresh, Carry::Replace);
        let mut plan = PassPlan::build(&mut self.gpu, &self.pack, scene, &self.registry, &self.dir, carry).unwrap();
        if let Some(prev) = prev {
            plan.begin_clip_fades(&mut self.gpu, &self.pack, &self.registry, &self.dir, prev, spec, None, &ParamOverrides::default());
        }
        plan
    }

    fn tick(&self, plan: &mut PassPlan) {
        let ctx = FrameContext {
            elapsed_sec: 0.0,
            bpm: 120.0,
            beat_offset: 0.0,
            audio: &self.audio,
            sliders: &self.sliders,
            audio_listen: 1.0,
        };
        plan.tick(&self.gpu, &ctx, &self.overrides, true);
    }

    /// Tick with all of the plan's fades at `mix`, render, and read (red, green,
    /// blue) at the left and right ends of the canvas.
    fn at_mix(&self, plan: &mut PassPlan, mix: f32) -> ([f32; 3], [f32; 3]) {
        let ago = |seconds: f32| Some(Instant::now() - std::time::Duration::from_secs_f32(mix * seconds));
        assert!(!plan.fades.is_empty() || !plan.retiring.is_empty(), "a fade in flight");
        for fade in plan.fades.iter_mut().flatten() {
            fade.started = ago(fade.seconds);
        }
        for r in &mut plan.retiring {
            r.started = ago(r.seconds);
        }
        self.tick(plan);
        let bytes = render_composite(&self.gpu, plan);
        (rgb_at(&bytes, 2), rgb_at(&bytes, 61))
    }
}

impl Drop for FadeBench {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// Red, green, blue of the Rgba16Float composite at column `x` (row 16).
fn rgb_at(bytes: &[u8], x: usize) -> [f32; 3] {
    let at = (16 * 64 + x) * 8;
    let lane = |i: usize| {
        let bits = u16::from_le_bytes([bytes[at + i * 2], bytes[at + i * 2 + 1]]);
        let (exponent, fraction) = (((bits >> 10) & 0x1f) as i32, (bits & 0x3ff) as f32 / 1024.0);
        // The composite holds no negatives or infinities; denormals read as 0 here.
        if exponent == 0 { 0.0 } else { (1.0 + fraction) * 2f32.powi(exponent - 15) }
    };
    [lane(0), lane(1), lane(2)]
}

fn assert_rgb(got: [f32; 3], want: [f32; 3], what: &str) {
    let close = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.02);
    assert!(close, "{what}: got {got:?}, want {want:?}");
}

const LONG_FADE: f32 = 1000.0;
const RED: [f32; 3] = [1.0, 0.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

/// Every mode is exactly the old clip at its start and the new one at its
/// end, and does its own thing in between.
#[test]
fn every_clip_fade_mode_goes_from_the_old_clip_to_the_new() {
    let Some(mut bench) = FadeBench::new("modes") else {
        eprintln!("no adapter — skipping");
        return;
    };
    for mode in 0..crate::drivers::ClipFade::MODES {
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode };
        let mut a = bench.click(None, Some("red"), spec);
        bench.tick(&mut a);
        let mut b = bench.click(Some(&mut a), Some("blue"), spec);
        let what = format!("mode {mode}");

        let (left, right) = bench.at_mix(&mut b, 0.0);
        assert_rgb(left, RED, &what);
        assert_rgb(right, RED, &what);

        let (left, right) = bench.at_mix(&mut b, 0.5);
        let (want_left, want_right) = match mode {
            0 => ([0.5, 0.0, 0.5], [0.5, 0.0, 0.5]), // alpha
            1 => ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]), // add: both at full light
            // Luma: one mix keyed on the brighter (red, luma .46), a third across;
            // the light stays a dissolve's, it doesn't dip.
            2 => ([0.66, 0.0, 0.34], [0.66, 0.0, 0.34]),
            3 => ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), // black: the dip's floor
            // Lighten, screen: both at full light, like add (red and blue share no channel).
            4 | 5 => ([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]),
            6 => ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), // multiply: red × blue = black
            _ => unreachable!(),
        };
        assert_rgb(left, want_left, &what);
        assert_rgb(right, want_right, &what);
        // A quarter in: halfway from red to the two blended.
        if let Some(quarter) = match mode {
            1 | 4 | 5 => Some([1.0, 0.0, 0.5]),
            6 => Some([0.5, 0.0, 0.0]),
            _ => None,
        } {
            assert_rgb(bench.at_mix(&mut b, 0.25).0, quarter, &what);
        }
        if mode == 3 {
            // Out over the first 40%, black through the middle 20%, in over the last 40%.
            assert_rgb(bench.at_mix(&mut b, 0.2).0, [0.5, 0.0, 0.0], &what);
            assert_rgb(bench.at_mix(&mut b, 0.42).0, [0.0, 0.0, 0.0], &what);
            assert_rgb(bench.at_mix(&mut b, 0.58).0, [0.0, 0.0, 0.0], &what);
            assert_rgb(bench.at_mix(&mut b, 0.8).0, [0.0, 0.0, 0.5], &what);
        }

        let (left, right) = bench.at_mix(&mut b, 0.9999);
        assert_rgb(left, BLUE, &what);
        assert_rgb(right, BLUE, &what);
    }
}

/// A finished fade leaves plain `incoming`: no pass fading, the outgoing
/// stream released. A dial edit mid-fade changes nothing about it.
#[test]
fn a_clip_fade_survives_edits_then_retires() {
    let Some(mut bench) = FadeBench::new("life") else {
        eprintln!("no adapter — skipping");
        return;
    };
    let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
    let mut a = bench.click(None, Some("red"), spec);
    bench.tick(&mut a);
    assert!(a.fades.is_empty(), "boot doesn't fade");
    let red = Arc::clone(&a.images[0].source);

    let mut b = bench.click(Some(&mut a), Some("blue"), spec);
    drop(a);
    bench.tick(&mut b);
    let started = b.fades[0].as_ref().unwrap().started;
    assert!(started.is_some(), "a still is current at once");

    // The same clip again (any other edit): the running fade goes on.
    let mut c = bench.click(Some(&mut b), Some("blue"), spec);
    drop(b);
    assert_eq!(c.fades[0].as_ref().unwrap().started, started);
    assert_rgb(bench.at_mix(&mut c, 0.5).0, [0.5, 0.0, 0.5], "after an edit");

    let fade = c.fades[0].as_mut().unwrap();
    fade.started = Some(Instant::now() - std::time::Duration::from_secs_f32(LONG_FADE));
    bench.tick(&mut c);
    assert!(c.fades.is_empty());
    assert!(c.layer_passes[0].fade.is_none());
    assert_eq!(Arc::strong_count(&red), 1, "the outgoing stream is released");
    assert_rgb(rgb_at(&render_composite(&bench.gpu, &c), 2), BLUE, "after the fade");

    // Fade time 0 is a cut.
    let cut = ClipFadeSpec { seconds: 0.0, mode: 0 };
    let d = bench.click(Some(&mut c), Some("red"), cut);
    assert!(d.fades.is_empty());
}

/// Two images at most: a third click keeps whichever of the two shows more.
#[test]
fn a_click_mid_fade_keeps_the_clip_that_shows_more() {
    let Some(mut bench) = FadeBench::new("third") else {
        eprintln!("no adapter — skipping");
        return;
    };
    let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
    let mut a = bench.click(None, Some("red"), spec);
    bench.tick(&mut a);
    let outgoing_of = |plan: &PassPlan| {
        let path = &plan.fades[0].as_ref().unwrap().outgoing.as_ref().unwrap().path;
        path.file_stem().unwrap().to_str().unwrap().to_string()
    };

    let mut early = bench.click(Some(&mut a), Some("blue"), spec);
    bench.at_mix(&mut early, 0.2);
    assert_eq!(outgoing_of(&bench.click(Some(&mut early), Some("green"), spec)), "red");
    // Back to the clip it was leaving: that one can't fade from itself.
    assert_eq!(outgoing_of(&bench.click(Some(&mut early), Some("red"), spec)), "blue");

    let mut late = bench.click(Some(&mut a), Some("blue"), spec);
    bench.at_mix(&mut late, 0.8);
    assert_eq!(outgoing_of(&bench.click(Some(&mut late), Some("green"), spec)), "blue");
}

/// A layer gaining or losing its image fades from or to nothing.
#[test]
fn a_layer_fades_from_and_to_no_image() {
    let Some(mut bench) = FadeBench::new("none") else {
        eprintln!("no adapter — skipping");
        return;
    };
    let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
    let mut empty = bench.click(None, None, spec);
    bench.tick(&mut empty);

    let mut fade_in = bench.click(Some(&mut empty), Some("red"), spec);
    assert_rgb(bench.at_mix(&mut fade_in, 0.5).0, [0.5, 0.0, 0.0], "fade in");

    let mut fade_out = bench.click(Some(&mut fade_in), None, spec);
    // Mid fade-in the clip shows as much as the nothing: it plays out.
    assert_rgb(bench.at_mix(&mut fade_out, 0.5).0, [0.5, 0.0, 0.0], "fade out");
}

/// A shader clip is its own layer that enters or leaves the scene, and it
/// fades as a clip does, in every mode and in both directions (luma's middle
/// differs: two layers can't key on each other's light).
#[test]
fn a_shader_clip_crossfades_with_a_clip_in_every_mode() {
    let Some(mut bench) = FadeBench::new("shader") else {
        eprintln!("no adapter — skipping");
        return;
    };
    let scene = |json: &str| SceneFile::parse(&format!(r#"{{"version":1,"pack":"pack","layers":[{json}]}}"#)).unwrap();
    let clip = r#"{"id":"c","select":{"region":"a"},"effect":"videoClip","params":{"image":{"clip":"red.png","placement":"canvas","fit":"stretch"}}}"#;
    let bare = r#"{"id":"c","select":{"region":"a"},"effect":"videoClip"}"#;
    let shader = |colour: &str| {
        format!(r##"{{"id":"gen_x","select":{{"region":"a"}},"effect":"tint","params":{{"color":"{colour}"}}}}"##)
    };
    for mode in 0..crate::drivers::ClipFade::MODES {
        let spec = ClipFadeSpec { seconds: LONG_FADE, mode };
        let want_mid = match mode {
            0 => [0.5, 0.0, 0.5],
            1 => [1.0, 0.0, 1.0],
            3 | 6 => [0.0, 0.0, 0.0],
            4 | 5 => [1.0, 0.0, 1.0],
            // Luma, two layers each keyed on its own light: red (luma .46) is a
            // third gone, darker blue (.27) not in yet.
            _ => [0.66, 0.0, 0.0],
        };
        // Clip on a plain layer → shader clip: the clip's layer goes.
        let mut from = bench.apply(None, &scene(clip), spec);
        bench.tick(&mut from);
        let mut to = bench.apply(Some(&mut from), &scene(&shader("#0000ff")), spec);
        assert_eq!(to.retiring.len(), 1);
        assert_rgb(bench.at_mix(&mut to, 0.0).0, RED, "clip → shader, start");
        assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "clip → shader, middle");
        assert_rgb(bench.at_mix(&mut to, 0.9999).0, BLUE, "clip → shader, end");

        // Clip on an author's layer → shader clip: the layer stays, loses its image.
        let mut from = bench.apply(None, &scene(clip), spec);
        bench.tick(&mut from);
        let both = format!("{bare},{}", shader("#0000ff"));
        let mut to = bench.apply(Some(&mut from), &scene(&both), spec);
        assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "image out, shader in");

        // Shader clip → clip: the shader's layer goes, the clip's arrives.
        let red_shader = shader("#ff0000");
        let mut from = bench.apply(None, &scene(&red_shader), spec);
        bench.tick(&mut from);
        let blue = clip.replace("red.png", "blue.png");
        let mut to = bench.apply(Some(&mut from), &scene(&blue), spec);
        assert_rgb(bench.at_mix(&mut to, 0.5).0, want_mid, "shader → clip, middle");
    }

    // Done: nothing retiring, nothing fading, the wall is the new layer alone.
    let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
    let mut from = bench.apply(None, &scene(clip), spec);
    bench.tick(&mut from);
    let mut to = bench.apply(Some(&mut from), &scene(&shader("#0000ff")), spec);
    // An edit mid-fade: the layer on its way out keeps going.
    let mut edited = bench.apply(Some(&mut to), &scene(&shader("#0000ff")), spec);
    assert_eq!(edited.retiring.len(), 1, "an edit doesn't cut what's leaving");
    assert_rgb(bench.at_mix(&mut edited, 0.5).0, [0.5, 0.0, 0.5], "after an edit");
    bench.at_mix(&mut edited, 1.0);
    assert!(edited.retiring.is_empty() && edited.fades.is_empty());
    assert_rgb(rgb_at(&render_composite(&bench.gpu, &edited), 2), BLUE, "after the fade");

    // Time 0 is a cut, both ways.
    let cut = ClipFadeSpec { seconds: 0.0, mode: 0 };
    let to = bench.apply(Some(&mut edited), &scene(clip), cut);
    assert!(to.retiring.is_empty() && to.fades.is_empty());
}

/// A draft nobody previews ticks but never uploads, so a clip it keeps goes stale and
/// `clips_ready` never holds. Layers taken off it must leave all the same: they used to
/// stay for good, each with its decoder thread and open file, one more per fire.
#[test]
fn layers_leave_a_draft_nobody_previews() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    let (pack, registry) = (test_pack(), EffectRegistry::new(None));
    let kept = clip_scene("hap_long.mov", 1.0);
    let mut both = kept.clone();
    let mut leaving = kept.layers[0].clone();
    leaving.id = "leaving".into();
    both.layers.push(leaving);
    let mut from = PassPlan::build(&mut gpu, &pack, &both, &registry, Path::new("/"), Carry::Fresh).unwrap();
    from.tick(&gpu, &ctx(0.0), &overrides, false);
    from.tick(&gpu, &ctx(0.98), &overrides, false);
    let mut to = PassPlan::build(&mut gpu, &pack, &kept, &registry, Path::new("/"), Carry::Replace(&from)).unwrap();
    let spec = ClipFadeSpec { seconds: 0.01, mode: 0 };
    to.begin_clip_fades(&mut gpu, &pack, &registry, Path::new("/"), &mut from, spec, None, &overrides);
    to.tick(&gpu, &ctx(1.0), &overrides, false);
    assert!(!to.clips_ready() && to.retiring.len() == 1, "it waits for the clips first");
    to.retiring[0].since -= fades::RETIRE_WAIT;
    to.tick(&gpu, &ctx(1.0), &overrides, false);
    std::thread::sleep(std::time::Duration::from_millis(15));
    to.tick(&gpu, &ctx(1.0), &overrides, false);
    assert!(to.retiring.is_empty(), "but not for ever");
}

/// Changing which regions a layer lights fades like a clip change: a region that
/// joins fades in, one that leaves fades out, and one that stays holds steady.
#[test]
fn a_layers_regions_changing_fade_in_and_out() {
    let (dir, pack) = merge_fixture("retarget");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let scene = |select: &str| {
        SceneFile::parse(&format!(
            r##"{{"version":1,"pack":"pack","layers":[{{"id":"b","select":{select},"effect":"tint","params":{{"color":"#ffffff"}}}}]}}"##
        ))
        .unwrap()
    };
    let spec = ClipFadeSpec { seconds: LONG_FADE, mode: 0 };
    // (red at `tl`, red at `br`) with every fade at `mix`.
    let look = |gpu: &GpuContext, plan: &mut PassPlan, mix: f32| {
        let ago = |seconds: f32| Some(Instant::now() - std::time::Duration::from_secs_f32(mix * seconds));
        for fade in plan.fades.iter_mut().flatten() {
            fade.started = ago(fade.seconds);
        }
        for r in &mut plan.retiring {
            r.started = ago(r.seconds);
        }
        plan.tick(gpu, &ctx, &overrides, true);
        let bytes = render_composite(gpu, plan);
        (composite_rgb(&bytes, 32, 32)[0], composite_rgb(&bytes, 96, 96)[0])
    };
    let near = |got: f32, want: f32, what: &str| assert!((got - want).abs() < 0.02, "{what}: got {got}, want {want}");

    let mut one = PassPlan::build(&mut gpu, &pack, &scene(r#"{"region":"tl"}"#), &registry, &dir, Carry::Fresh).unwrap();
    let (tl, _) = look(&gpu, &mut one, 0.0);
    assert!(tl > 0.1, "`tl` is lit");

    // `br` joins.
    let both = scene(r#"{"group":"whole"}"#);
    let mut two = PassPlan::build(&mut gpu, &pack, &both, &registry, &dir, Carry::Replace(&one)).unwrap();
    two.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut one, spec, None, &ParamOverrides::default());
    let (tl_mid, br_mid) = look(&gpu, &mut two, 0.5);
    two.fades.iter_mut().flatten().for_each(|f| f.seconds = 1.0);
    two.retiring.iter_mut().for_each(|r| r.seconds = 1.0);
    let (tl_end, br_end) = look(&gpu, &mut two, 1.0);
    assert!(two.fades.is_empty() && two.retiring.is_empty(), "the fade is over");
    near(tl_mid, tl, "the region that stays, mid-fade");
    near(tl_end, tl, "the region that stays, after");
    near(br_mid, br_end / 2.0, "the region that joins, mid-fade");
    assert!(br_end > 0.1, "`br` is lit");

    // `br` leaves again.
    let mut back = PassPlan::build(&mut gpu, &pack, &scene(r#"{"region":"tl"}"#), &registry, &dir, Carry::Replace(&two)).unwrap();
    back.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut two, spec, None, &ParamOverrides::default());
    let (tl_mid, br_mid) = look(&gpu, &mut back, 0.5);
    near(tl_mid, tl, "the region that stays while one leaves");
    near(br_mid, br_end / 2.0, "the region that leaves, mid-fade");

    // The fade master at 0 is a cut, as before.
    let cut = ClipFadeSpec { seconds: 0.0, mode: 0 };
    let mut now = PassPlan::build(&mut gpu, &pack, &both, &registry, &dir, Carry::Replace(&one)).unwrap();
    now.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut one, cut, None, &ParamOverrides::default());
    assert!(now.fades.is_empty() && now.retiring.is_empty());
    std::fs::remove_dir_all(dir).ok();
}

/// The outgoing clip keeps playing through the fade, its decoder fed and
/// its uploads recycled along with the incoming one's.
#[test]
fn a_fade_keeps_the_outgoing_clip_playing() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext {
        elapsed_sec: t,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let dir = Path::new("/");
    let frame = |gpu: &GpuContext, plan: &mut PassPlan, t: f32| {
        plan.tick(gpu, &ctx(t), &overrides, true);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_uploads(gpu, &mut enc);
        plan.encode_composite(gpu, &mut enc, &gpu.composite_view, None);
        gpu.queue.submit(Some(enc.finish()));
        plan.after_submit();
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let mut a = PassPlan::build(&mut gpu, &pack, &clip_scene("hap.mov", 1.0), &registry, dir, Carry::Fresh).unwrap();
    frame(&gpu, &mut a, 0.0);
    let b_scene = clip_scene("hap_q.mov", 1.0);
    let mut b = PassPlan::build(&mut gpu, &pack, &b_scene, &registry, dir, Carry::Replace(&a)).unwrap();
    b.begin_clip_fades(&mut gpu, &pack, &registry, dir, &mut a, ClipFadeSpec { seconds: LONG_FADE, mode: 0 }, None, &ParamOverrides::default());
    drop(a);

    let t = 0.5;
    let mut outgoing_current = false;
    for _ in 0..400 {
        frame(&gpu, &mut b, t);
        let fade = b.fades[0].as_ref().unwrap();
        let out = fade.outgoing.as_ref().unwrap();
        outgoing_current = out.source().is_current(out.playhead(at(t as f64)), 0.0, out.window);
        if outgoing_current && fade.started.is_some() {
            break;
        }
    }
    assert!(outgoing_current, "the outgoing clip reached the playhead");
    assert!(b.fades[0].as_ref().unwrap().started.is_some(), "the incoming clip landed, so the fade began");
}

/// An edge fade from boot through live edits: `identity.json` at load, then
/// a group fade on plans already built (which grows the atlas), then back
/// to hard edges. Two touching regions with a 1 px crack between them.
#[test]
fn edge_fades_reach_running_plans() {
    let dir = std::env::temp_dir().join(format!("wzrd-fade-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let half = |file: &str, x: std::ops::Range<u32>| {
        image::GrayImage::from_fn(128, 128, |px, _| image::Luma([if x.contains(&px) { 255 } else { 0 }]))
            .save(dir.join(file))
            .unwrap();
    };
    half("l.png", 0..63);
    half("r.png", 64..128);
    image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
    std::fs::write(
        dir.join("pack.json"),
        serde_json::json!({
            "version": 1, "projector_resolution": [128, 128],
            "regions": [{ "id": "l", "mask": "l.png" }, { "id": "r", "mask": "r.png" }],
            "groups": [{ "id": "both", "members": ["l", "r"] }]
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.join("identity.json"), r#"{"version":1,"feather":{"l":16}}"#).unwrap();
    let mut pack = LoadedPack::load(&dir).unwrap();
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 0.0,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let scene = |select: serde_json::Value| {
        SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                    "params": { "image": { "clip": "white.png", "placement": "canvas" } } }]
            })
            .to_string(),
        )
        .unwrap()
    };
    let build = |gpu: &mut GpuContext, pack: &LoadedPack, select| {
        PassPlan::build(gpu, pack, &scene(select), &registry, &dir, Carry::Fresh).unwrap()
    };
    let mut on_region = build(&mut gpu, &pack, serde_json::json!({ "region": "l" }));
    let mut on_group = build(&mut gpu, &pack, serde_json::json!({ "group": "both", "merge": true }));
    // Red channel at mid height (the composite is RGBA16F).
    let row = |gpu: &GpuContext, plan: &mut PassPlan| {
        plan.tick(gpu, &ctx, &overrides, true);
        let bytes = render_composite(gpu, plan);
        move |x: usize| {
            let at = (64 * 128 + x) * 8;
            let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as i32;
            if bits == 0 {
                return 0.0f32;
            }
            (1.0 + (bits & 1023) as f32 / 1024.0) * 2f32.powi((bits >> 10) - 15)
        }
    };

    // Boot: a region's fade is in the atlas, and a group at 0 uses it.
    let r = row(&gpu, &mut on_region);
    let full = r(32);
    assert!(full > 0.0, "the clip lit nothing");
    assert!(r(62) < full / 2.0 && r(0) < full / 2.0, "faded at its edge and at the canvas border");
    assert_eq!(r(80), 0.0, "and only inside its own mask");
    let g = row(&gpu, &mut on_group);
    assert!(g(62) < full / 2.0, "a group at 0: members keep their own fades");
    assert_eq!(g(127), full, "a member with none stays hard");

    // A group fade lands on running plans; the atlas grows for it.
    let group_fade = |px| Some([("both".to_string(), px)].into_iter().collect());
    pack.apply_edge_fade_delta(None, group_fade(Some(0.125))).unwrap();
    let bake = |pack: &LoadedPack| {
        let layout = pack.feather_layout();
        let changes = layout.changes(&pack.feather_baked, pack.region_count);
        crate::feather::spawn_bake(layout, changes, pack.mask_paths(), 128, 128).recv().unwrap()
    };
    let baked = bake(&pack);
    assert!(crate::gpu::land_feather(&mut gpu, &mut pack, baked), "two more slices");
    on_region.feather_landed(&gpu, &pack, true);
    on_group.feather_landed(&gpu, &pack, true);
    let g = row(&gpu, &mut on_group);
    assert_eq!((g(62), g(64)), (full, full), "the seam is inside the group's outline: lit");
    assert!(g(1) < full / 2.0 && g(126) < full / 2.0, "the outline fades");
    assert!(row(&gpu, &mut on_region)(62) < full / 2.0, "the region alone keeps its own fade");

    // Back to hard edges: raw masks return, no growth.
    pack.apply_edge_fade_delta(Some([("l".to_string(), None)].into_iter().collect()), group_fade(Some(0.0))).unwrap();
    let baked = bake(&pack);
    assert!(!crate::gpu::land_feather(&mut gpu, &mut pack, baked));
    on_region.feather_landed(&gpu, &pack, false);
    on_group.feather_landed(&gpu, &pack, false);
    let (r, g) = (row(&gpu, &mut on_region), row(&gpu, &mut on_group));
    assert_eq!((r(0), r(62)), (full, full), "the raw mask is back");
    assert_eq!((g(0), g(127)), (full, full));
    std::fs::remove_dir_all(&dir).ok();
}

/// `canvas`: the whole frame, unmasked and unscissored, where a region's
/// layer lights only its mask. One region on the left half of the frame.
#[test]
fn a_canvas_layer_lights_the_whole_frame() {
    let dir = std::env::temp_dir().join(format!("wzrd-canvas-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    image::GrayImage::from_fn(128, 128, |px, _| image::Luma([if px < 64 { 255 } else { 0 }]))
        .save(dir.join("l.png"))
        .unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
    std::fs::write(
        dir.join("pack.json"),
        serde_json::json!({ "version": 1, "projector_resolution": [128, 128], "regions": [{ "id": "l", "mask": "l.png" }] })
            .to_string(),
    )
    .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext {
        elapsed_sec: 0.0,
        bpm: 120.0,
        beat_offset: 0.0,
        audio: &audio,
        sliders: &sliders,
        audio_listen: 1.0,
    };
    let mut lit = |select: serde_json::Value| {
        let scene = SceneFile::parse(
            &serde_json::json!({
                "version": 1, "pack": "pack",
                "layers": [{ "id": "b", "select": select, "effect": "videoClip",
                    "params": { "image": { "clip": "white.png", "placement": "region", "fit": "fill" } } }]
            })
            .to_string(),
        )
        .unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        plan.tick(&gpu, &ctx, &overrides, true);
        let bytes = render_composite(&gpu, &plan);
        // Red channel (RGBA16F) at a few points on the middle row.
        [2usize, 60, 70, 125].map(|x| u16::from_le_bytes([bytes[(64 * 128 + x) * 8], bytes[(64 * 128 + x) * 8 + 1]]) != 0)
    };
    assert_eq!(lit(serde_json::json!({ "region": "l" })), [true, true, false, false], "a region lights its mask only");
    assert_eq!(lit(serde_json::json!({ "canvas": true })), [true, true, true, true], "canvas lights every pixel");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn region_scissor_pads_for_the_filter_and_clamps() {
    // Same-size atlas: support texels [10, 20) x [4, 8) → ±2 px.
    let s = region_scissor([10.0 / 64.0, 4.0 / 32.0, 20.0 / 64.0, 8.0 / 32.0], (64, 32), (64, 32));
    assert_eq!(s, [8, 2, 14, 8]);
    // Touching the canvas edge clamps instead of going negative / past.
    assert_eq!(region_scissor([0.0, 0.0, 1.0, 1.0], (64, 32), (64, 32)), [0, 0, 64, 32]);
    // Empty support → zero-area rect (the pass is skipped).
    assert_eq!(region_scissor([0.0; 4], (64, 32), (64, 32)), [0, 0, 0, 0]);
    // A 2x-upscaled composite pads by one *mask* texel = 2 px, plus 1.
    let s = region_scissor([0.5, 0.5, 0.75, 0.75], (64, 32), (128, 64));
    assert_eq!(s, [61, 29, 38, 22]);
}

#[test]
fn layer_opacity_folds_mute_and_solo() {
    let o = crate::drivers::ParamOverrides::new();
    assert_eq!(layer_opacity(&o, "a", false), 1.0);
    o.set("a", LAYER_OPACITY, 0.4);
    assert!((layer_opacity(&o, "a", false) - 0.4).abs() < 1e-6);
    o.set("a", LAYER_OPACITY, 3.0);
    assert_eq!(layer_opacity(&o, "a", false), 1.0);
    o.set("a", LAYER_MUTE, 1.0);
    assert_eq!(layer_opacity(&o, "a", false), 0.0);
    o.clear("a", LAYER_MUTE);
    // Another layer soloed silences this one; soloing it restores it.
    assert_eq!(layer_opacity(&o, "a", true), 0.0);
    o.set("a", LAYER_SOLO, 1.0);
    assert_eq!(layer_opacity(&o, "a", true), 1.0);
}

/// D1: an integrated dial starts at the closed form (value × clock), then follows
/// ∫ value · d(clock) through a ride, an operator pin and a rebuild, while
/// `f_param` keeps reading the dial.
#[test]
fn integrated_dial_rides_smoothly_and_carries() {
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &test_pack(), false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    let scene = SceneFile::parse(
        &serde_json::json!({
            "version": 1, "pack": "pack",
            "layers": [{ "id": "w", "select": { "region": "a" }, "params": { "speed": 2.0 }, "effect": {
                "inline": true,
                "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(fract(i_param(1u)) * mask); }",
                "inputs": [
                    { "name": "gain", "type": "float", "default": 1.0 },
                    { "name": "speed", "type": "float", "default": 1.0, "integrate": true }
                ] } }]
        })
        .to_string(),
    )
    .unwrap();
    let read = |plan: &PassPlan| -> (f32, f32) {
        let p = plan.uniforms.params(plan.layer_passes[0].slot);
        (p.params_f[0][1], p.params_i[0][1])
    };
    let mut a = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Fresh).unwrap();
    a.tick(&gpu, &ctx(1.0), &overrides, true);
    assert_eq!(read(&a), (2.0, 2.0), "first tick: the closed form, speed × time");
    // The operator rides speed to 4: the phase bends, it doesn't jump to 4 × 1.5.
    overrides.set("w", "speed", 4.0);
    a.tick(&gpu, &ctx(1.5), &overrides, true);
    assert_eq!(read(&a), (4.0, 4.0)); // 2 + 4 × 0.5
    // Integrates on frames that don't upload too.
    a.tick(&gpu, &ctx(1.75), &overrides, false);
    // A rebuild (same leg) carries the integral; so does the other leg's mirror.
    let mut b = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Replace(&a)).unwrap();
    b.tick(&gpu, &ctx(2.0), &overrides, true);
    assert_eq!(read(&b), (4.0, 6.0)); // 4 + 4 × 0.5
    let mut c = PassPlan::build(&mut gpu, &pack, &scene, &registry, Path::new("/"), Carry::Mirror(&b)).unwrap();
    c.tick(&gpu, &ctx(2.0), &overrides, true);
    assert_eq!(read(&c).1, 6.0);
}

/// D1: in a running show (a plan to follow), a layer that arrives — a fired generator —
/// starts its integral at 0, from the top of its cycle, and so does a change of effect
/// on the same layer; the same effect on the same layer carries on.
#[test]
fn integrated_dial_starts_over_on_a_new_layer_or_effect() {
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(64, 32, None, &test_pack(), false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let pack = test_pack();
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = |t: f32| FrameContext { elapsed_sec: t, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    let scene = |layers: serde_json::Value| {
        SceneFile::parse(&serde_json::json!({ "version": 1, "pack": "pack", "layers": layers }).to_string()).unwrap()
    };
    let layer = |fx: &str| {
        serde_json::json!({ "id": "w", "select": { "region": "a" }, "params": { "speed": 2.0 }, "effect": {
            "inline": true, "name": fx,
            "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(fract(i_param(0u)) * mask); }",
            "inputs": [{ "name": "speed", "type": "float", "default": 1.0, "integrate": true }] } })
    };
    let read = |plan: &PassPlan| plan.uniforms.params(plan.layer_passes[0].slot).params_i[0][0];
    let empty = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!([])), &registry, Path::new("/"), Carry::Fresh).unwrap();
    let mut a = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!([layer("fx_a")])), &registry, Path::new("/"), Carry::Replace(&empty)).unwrap();
    a.tick(&gpu, &ctx(100.0), &overrides, true);
    assert_eq!(read(&a), 0.0, "a layer added to a running show starts at 0, not 2 × 100");
    a.tick(&gpu, &ctx(101.0), &overrides, true);
    assert_eq!(read(&a), 2.0);
    let mut same = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!([layer("fx_a")])), &registry, Path::new("/"), Carry::Replace(&a)).unwrap();
    same.tick(&gpu, &ctx(102.0), &overrides, true);
    assert_eq!(read(&same), 4.0, "the same effect carries on");
    let mut b = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!([layer("fx_b")])), &registry, Path::new("/"), Carry::Replace(&same)).unwrap();
    b.tick(&gpu, &ctx(103.0), &overrides, true);
    assert_eq!(read(&b), 0.0, "another effect on the layer starts over");
}

/// D1 bars clock: a tempo change mid-ride leaves the integral continuous (the
/// transport holds the beat position), and `wrap` folds it.
#[test]
fn bars_integral_survives_a_bpm_change() {
    let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
    let bars = Integrate { clock: IntegrateClock::Bars, wrap: Some(1.0) };
    let mut it = Integrator::new("l", "fx", "speed", bars, None);
    let mut tr = crate::drivers::Transport::new(120.0);
    tr.seek(2.0); // 1 bar in at 120 bpm
    it.step(3.0, it.clock(&tr.frame_context(&audio, &sliders, 1.0)));
    assert!((it.acc - 3.0).abs() < 1e-5);
    tr.set_bpm(60.0, 0.0);
    it.step(3.0, it.clock(&tr.frame_context(&audio, &sliders, 1.0)));
    assert!((it.acc - 3.0).abs() < 1e-5, "a bpm change alone moves nothing: {}", it.acc);
    assert!(it.shader_value().abs() < 1e-5, "wrap 1 folds 3 bars to 0");
}


/// Hours into a night, a tap eases `bpm` by a few percent: `time * bpm / 60` then runs
/// through hundreds of beats, and every shader that counted that way re-rolled each frame,
/// a full strobe for seconds. The uniform's own `beats` runs on, and the shaders read it.
#[test]
fn a_tap_late_in_the_night_never_races_the_shaders_beats() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no BC-capable adapter — skipping");
        return;
    };
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let registry = EffectRegistry::new(None);
    let mut plan = PassPlan::build(&mut gpu, &test_pack(), &clip_scene("hap_long.mov", 1.0), &registry, Path::new("/"), Carry::Fresh).unwrap();
    let mut tr = crate::drivers::Transport::new(124.0);
    tr.seek(4.0 * 3600.0);
    tr.tap(126.0, 0.2, 0.5);
    let mut last: Option<FrameStateGpu> = None;
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        tr.step(4.0);
        plan.tick(&gpu, &tr.frame_context(&audio, &sliders, 1.0), &overrides, true);
        let now: FrameStateGpu = bytemuck::pod_read_unaligned(&plan.uniforms.bytes[..FRAME_STATE_SIZE]);
        if let Some(last) = last {
            let true_beats = (now.time - last.time) * 126.0 / 60.0;
            let ran = now.beats - last.beats;
            assert!(ran > 0.0 && (ran - true_beats).abs() < 0.2 * true_beats + 0.01, "{ran} beats in the time of {true_beats}");
        }
        last = Some(now);
    }
    let effects = Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects");
    for dir in std::fs::read_dir(effects).unwrap().flatten() {
        let Ok(wgsl) = std::fs::read_to_string(dir.path().join("shader.wgsl")) else { continue };
        for bad in ["state.time * state.bpm", "state.time * max(state.bpm", "state.time * bpm", "state.time * bps"] {
            assert!(!wgsl.contains(bad), "{:?} counts beats as `{bad}`: read `state.beats`", dir.file_name());
        }
    }
}

// ---------- shader-memory Phase 3 (M1) ----------

/// An inline memory effect: `update` and `effect` bodies, a stable `name` (K9's
/// effect identity) and optionally a dial / an image input.
fn memory_fx(name: &str, update: &str, effect: &str, inputs: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "inline": true,
        "name": name,
        "wgsl": format!(
            "fn update(uv: vec2<f32>) -> vec4<f32> {{ {update} }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
        ),
        "inputs": inputs,
    })
}

/// Adds `dt` to red each update, writes the age it read into green.
const ACC_UPDATE: &str = "let m = sample_feedback(uv); return vec4<f32>(m.r + state.dt, f32(feedback_age()), 0.0, 0.0);";
const ACC_EFFECT: &str = "return vec4<f32>(sample_feedback(uv).r, 0.0, 0.0, 0.0) * mask;";

fn memory_scene(layers: serde_json::Value) -> SceneFile {
    SceneFile::parse(&serde_json::json!({ "version": 1, "pack": "pack", "layers": layers }).to_string()).unwrap()
}

/// Ticks `plan` at transport time `frame / 60` for each frame in `frames`, rendering
/// each (stages + updates + composite), as a leg does.
fn run_frames(gpu: &GpuContext, plan: &mut PassPlan, overrides: &ParamOverrides, frames: std::ops::Range<u32>) {
    let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
    for k in frames {
        let ctx = FrameContext { elapsed_sec: k as f32 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        plan.tick(gpu, &ctx, overrides, true);
        render_composite(gpu, plan);
    }
}

/// The memory's (min, max) of one channel over the whole texture.
fn channel_range(gpu: &GpuContext, plan: &PassPlan, layer: &str, c: usize) -> (f32, f32) {
    let (_, _, texels) = plan.memory_texels(gpu, layer).expect("a memory");
    texels.iter().fold((f32::MAX, f32::MIN), |(lo, hi), t| (lo.min(t[c]), hi.max(t[c])))
}

/// K1/K2/K8: an update accumulates frame over frame (reading last frame's memory),
/// `effect()` draws this frame's, `feedback_age` counts updates, and at `dt` 0 no
/// update runs: the memory is byte-identical a second of frames later.
#[test]
fn memory_persists_and_holds_still_when_paused() {
    let (dir, pack) = merge_fixture("memory-persist");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let fx = memory_fx("acc", ACC_UPDATE, ACC_EFFECT, serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    assert_eq!(plan.memory_layers().collect::<Vec<_>>(), ["m"]);
    run_frames(&gpu, &mut plan, &overrides, 0..31); // frame 0: dt 0, then 30 updates
    let (lo, hi) = channel_range(&gpu, &plan, "m", 0);
    assert!((lo - 0.5).abs() < 2e-3 && (hi - 0.5).abs() < 2e-3, "30 × 1/60: {lo}..{hi}");
    assert_eq!(channel_range(&gpu, &plan, "m", 1), (29.0, 29.0), "the last update read age 29");
    // effect() reads this frame's memory: the composite shows the 30th update.
    let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96)[0];
    assert!((lit - 0.5).abs() < 2e-3, "{lit}");

    let before = plan.memory_texels(&gpu, "m").unwrap().2;
    for _ in 0..60 {
        run_frames(&gpu, &mut plan, &overrides, 30..31); // the clock holds: dt 0
    }
    assert_eq!(plan.memory_texels(&gpu, "m").unwrap().2, before, "paused memory is frozen");
    std::fs::remove_dir_all(&dir).ok();
}

/// K9: a rebuild keeping effect + box + canvas keeps the memory (a dial change, a
/// clip change); a new effect id starts it at 0; so does the operator's Clear
/// (`feedback_age` back to 0). `Carry::Mirror` (the other leg) never shares it.
#[test]
fn memory_survives_dials_and_clips_and_clears_on_effect_change() {
    let (dir, pack) = merge_fixture("memory-k9");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }, { "name": "image", "type": "image" }]);
    let layer = |name: &str, gain: f32, clip: &str| {
        memory_scene(serde_json::json!([{
            "id": "m", "select": { "region": "br" },
            "effect": memory_fx(name, ACC_UPDATE, ACC_EFFECT, inputs.clone()),
            "params": { "gain": gain, "image": { "clip": clip } }
        }]))
    };
    let mut plan = PassPlan::build(&mut gpu, &pack, &layer("acc", 1.0, "gradient.png"), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..31);
    assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.5).abs() < 2e-3);

    for (what, scene) in [("a dial", layer("acc", 0.3, "gradient.png")), ("a clip", layer("acc", 0.3, "white.png"))] {
        let next = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&plan)).unwrap();
        plan = next;
        assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.5).abs() < 2e-3, "{what} change keeps the memory");
    }
    run_frames(&gpu, &mut plan, &overrides, 31..37);
    assert!((channel_range(&gpu, &plan, "m", 0).1 - 0.6).abs() < 2e-3, "and it carries on: {}", channel_range(&gpu, &plan, "m", 0).1);

    let mirrored = PassPlan::build(&mut gpu, &pack, &layer("acc", 0.3, "white.png"), &registry, &dir, Carry::Mirror(&plan)).unwrap();
    assert!(mirrored.memory_texels(&gpu, "m").is_none(), "the other leg never shares a memory");

    assert!(plan.clear_memory("m") && !plan.clear_memory("nope"));
    run_frames(&gpu, &mut plan, &overrides, 37..38);
    assert!((channel_range(&gpu, &plan, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "Clear: regrows from 0, {}", channel_range(&gpu, &plan, "m", 0).1);
    assert_eq!(channel_range(&gpu, &plan, "m", 1), (0.0, 0.0), "feedback_age restarts");

    let renamed = PassPlan::build(&mut gpu, &pack, &layer("other", 0.3, "white.png"), &registry, &dir, Carry::Replace(&plan)).unwrap();
    plan = renamed;
    run_frames(&gpu, &mut plan, &overrides, 38..39);
    assert!((channel_range(&gpu, &plan, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a new effect id starts at 0: {}", channel_range(&gpu, &plan, "m", 0).1);
    std::fs::remove_dir_all(&dir).ok();
}

/// K6/K10: operator dials never reach memory and a layer that doesn't draw runs no
/// update: opacity 0 → 1 and a mute leave the memory where it was.
#[test]
fn faders_and_mute_leave_memory_waiting() {
    let (dir, pack) = merge_fixture("memory-fader");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let fx = memory_fx("acc", ACC_UPDATE, ACC_EFFECT, serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..13);
    overrides.set("m", LAYER_OPACITY, 0.0);
    run_frames(&gpu, &mut plan, &overrides, 13..40);
    overrides.set("m", LAYER_OPACITY, 1.0);
    overrides.set("m", LAYER_MUTE, 1.0);
    run_frames(&gpu, &mut plan, &overrides, 40..70);
    let held = channel_range(&gpu, &plan, "m", 0).1;
    assert!((held - 0.2).abs() < 2e-3, "12 updates only: {held}");
    overrides.clear("m", LAYER_MUTE);
    run_frames(&gpu, &mut plan, &overrides, 70..76);
    let held = channel_range(&gpu, &plan, "m", 0).1;
    assert!((held - 0.3).abs() < 2e-3, "resumes where it waited: {held}");
    std::fs::remove_dir_all(&dir).ok();
}

/// K6: an update returning NaN or Inf leaves 0 (and the clamp under `--still`'s
/// diagnosis, where it reads as "blew up"); a runaway value stops at ±65 000.
#[test]
fn a_nan_update_leaves_zero() {
    let (dir, pack) = merge_fixture("memory-nan");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let bad = "let z = state.dt * 0.0; return vec4<f32>(z / z, 1.0 / z, -1.0 / z, 1.0e30 * (state.dt + 1.0));";
    let fx = memory_fx("nan", bad, ACC_EFFECT, serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..3);
    for (c, want) in [(0, 0.0), (1, 0.0), (2, 0.0), (3, 65000.0)] {
        let got = channel_range(&gpu, &plan, "m", c);
        assert!((got.0 - want).abs() <= 32.0 && (got.1 - want).abs() <= 32.0, "channel {c}: {got:?}");
    }
    plan.diagnose_memory = true;
    run_frames(&gpu, &mut plan, &overrides, 3..4);
    assert!(channel_range(&gpu, &plan, "m", 0).0 > 60000.0, "diagnosing: a NaN marks the clamp");
    std::fs::remove_dir_all(&dir).ok();
}

// ---------- shader-memory Phase 4 (M3): steps + scale ----------

/// A canvas-layer memory effect with a `"memory"` block (K13).
fn shaped_fx(name: &str, update: &str, effect: &str, memory: serde_json::Value) -> serde_json::Value {
    let mut fx = memory_fx(name, update, effect, serde_json::json!([]));
    fx["memory"] = memory;
    fx
}

fn canvas_layer(fx: serde_json::Value) -> SceneFile {
    memory_scene(serde_json::json!([{ "id": "m", "select": { "canvas": true }, "effect": fx }]))
}

/// K13: `steps` updates run back to back, step n + 1 reading step n's picture (a
/// +1 per update lands `steps` per frame, for odd and even step counts alike), and
/// `feedback_age()` counts steps: the last update of frame f reads `steps·f − 1`,
/// and `effect()` reads that too.
#[test]
fn steps_run_in_order_and_age_counts_them() {
    let (dir, pack) = merge_fixture("memory-steps");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let update = "let m = sample_feedback(uv); return vec4<f32>(m.r + 1.0, f32(feedback_age()), 0.0, 0.0);";
    let effect = "return vec4<f32>(sample_feedback(uv).r / 1000.0, f32(feedback_age()) / 1000.0, 0.0, 0.0);";
    for steps in [1u32, 2, 3, 4] {
        let fx = shaped_fx(&format!("steps{steps}"), update, effect, serde_json::json!({ "steps": steps, "scale": 0.5 }));
        let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..10); // frame 0: dt 0, then 9 frames
        // The 10th by hand, keeping its composite (a second render of one tick would
        // run its steps again).
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        let ctx = FrameContext { elapsed_sec: 10.0 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        plan.tick(&gpu, &ctx, &overrides, true);
        let composite = render_composite(&gpu, &plan);
        let want = (10 * steps) as f32;
        assert_eq!(channel_range(&gpu, &plan, "m", 0), (want, want), "{steps} steps × 10 frames, each reading the last");
        assert_eq!(channel_range(&gpu, &plan, "m", 1), (want - 1.0, want - 1.0), "{steps} steps: the last update's age");
        let lit = composite_rgb(&composite, 64, 64);
        assert!((lit[0] - want / 1000.0).abs() < 1e-3 && (lit[1] - (want - 1.0) / 1000.0).abs() < 1e-3, "{steps}: effect() {lit:?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// K13: the scale code reaches `memory_meta.w` and `feedback_texel()`: on a
/// 128-px canvas a ½-scale memory is 64 texels of 2 px, a ¼ one 32 of 4 px.
#[test]
fn scale_code_reaches_memory_meta_and_feedback_texel() {
    let (dir, pack) = merge_fixture("memory-scale");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let update = "let t = feedback_texel(); return vec4<f32>(t.x * 128.0, t.y * 128.0, f32(layer.memory_meta.w), 0.0);";
    for (scale, size, code) in [(1.0, 128u32, 0.0f32), (0.5, 64, 1.0), (0.25, 32, 2.0)] {
        let fx = shaped_fx("texel", update, ACC_EFFECT, serde_json::json!({ "scale": scale }));
        let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..2);
        let (w, h, _) = plan.memory_texels(&gpu, "m").unwrap();
        assert_eq!((w, h), (size, size), "scale {scale}");
        let px = 1.0 / scale as f32;
        assert_eq!(channel_range(&gpu, &plan, "m", 0), (px, px), "feedback_texel().x at {scale}");
        assert_eq!(channel_range(&gpu, &plan, "m", 1), (px, px), "feedback_texel().y at {scale}");
        assert_eq!(channel_range(&gpu, &plan, "m", 2), (code, code), "memory_meta.w at {scale}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// K13: `load_feedback` reads one texel exactly (no filtering), 0 out of range.
/// Step 0 seeds each texel with its own index; step 1 reads it back and its right
/// neighbour's (the last column's neighbour is out of range).
#[test]
fn load_feedback_is_exact() {
    let (dir, pack) = merge_fixture("memory-load");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let update = "let me = vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel())); \
        if (feedback_age() == 0u) { return vec4<f32>(vec2<f32>(me), 0.0, 0.0); } \
        let own = load_feedback(me); let right = load_feedback(me + vec2<i32>(1, 0)); \
        return vec4<f32>(own.xy, right.x, select(0.0, 1.0, all(own.xy == vec2<f32>(me))));";
    let fx = shaped_fx("load", update, ACC_EFFECT, serde_json::json!({ "steps": 2, "scale": 0.5 }));
    let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..2);
    let (w, h, texels) = plan.memory_texels(&gpu, "m").unwrap();
    assert_eq!((w, h), (64, 64));
    for y in 0..h as usize {
        for x in 0..w as usize {
            let t = texels[y * w as usize + x];
            let right = if x + 1 < w as usize { (x + 1) as f32 } else { 0.0 };
            assert_eq!(t, [x as f32, y as f32, right, 1.0], "texel ({x}, {y})");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// K9 + K13: a rebuild keeping steps and scale keeps the memory; a change of
/// either is a new memory shape and starts at 0.
#[test]
fn a_memory_shape_change_clears() {
    let (dir, pack) = merge_fixture("memory-shape");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let scene = |memory: serde_json::Value| canvas_layer(shaped_fx("acc", ACC_UPDATE, ACC_EFFECT, memory));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!({ "steps": 2, "scale": 0.5 })), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..16);
    let kept = channel_range(&gpu, &plan, "m", 0).1;
    assert!((kept - 0.5).abs() < 2e-3, "2 steps × 15 frames × 1/60: {kept}");
    plan = PassPlan::build(&mut gpu, &pack, &scene(serde_json::json!({ "steps": 2, "scale": 0.5 })), &registry, &dir, Carry::Replace(&plan)).unwrap();
    assert!((channel_range(&gpu, &plan, "m", 0).1 - kept).abs() < 1e-6, "same shape: kept");
    for (k, memory) in [serde_json::json!({ "steps": 3, "scale": 0.5 }), serde_json::json!({ "steps": 3, "scale": 0.25 })].into_iter().enumerate() {
        plan = PassPlan::build(&mut gpu, &pack, &scene(memory.clone()), &registry, &dir, Carry::Replace(&plan)).unwrap();
        assert!(plan.memory_texels(&gpu, "m").is_none(), "{memory}: a new shape starts over");
        let f = 16 + k as u32;
        run_frames(&gpu, &mut plan, &overrides, f..f + 1);
        let got = channel_range(&gpu, &plan, "m", 0).1;
        assert!((got - 3.0 / 60.0).abs() < 1e-3, "{memory}: regrows from 0, {got}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// K4: one scissored update per region, each with its own `LayerParams`, so on a
/// two-region layer the memory under each region holds that region's own clip
/// placement (the gradient restarts in each box), and `sample_image` reads in
/// `update` what `effect()` reads there.
#[test]
fn each_region_writes_its_own_clip_placement_into_memory() {
    let (dir, pack) = merge_fixture("memory-regions");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let fx = memory_fx(
        "copy",
        "return sample_image(uv);",
        "return sample_feedback(uv) * mask;",
        serde_json::json!([{ "name": "image", "type": "image" }]),
    );
    let scene = memory_scene(serde_json::json!([{
        "id": "m", "select": { "group": "whole" }, "effect": fx,
        "params": { "image": { "clip": "gradient.png", "placement": "region", "fit": "stretch" } }
    }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..2);
    let (w, _, texels) = plan.memory_texels(&gpu, "m").unwrap();
    assert_eq!(w, 128, "the union of both boxes");
    let at = |x: usize, y: usize| texels[y * w as usize + x];
    // Same place in each box, same colour; across one box the gradient moves.
    for (a, b) in [((8, 32), (72, 96)), ((40, 16), (104, 80))] {
        let (ta, tb) = (at(a.0, a.1), at(b.0, b.1));
        assert!((0..3).all(|c| (ta[c] - tb[c]).abs() < 0.02), "{a:?} {ta:?} vs {b:?} {tb:?}");
    }
    assert!((at(8, 32)[0] - at(40, 32)[0]).abs() > 0.1, "the gradient runs across tl's box");
    let composite = render_composite(&gpu, &plan);
    let (lit, mem) = (composite_rgb(&composite, 104, 80), at(104, 80));
    assert!((0..3).all(|c| (lit[c] - mem[c]).abs() < 0.01), "effect() drew the memory: {lit:?} {mem:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// K10: a TAKE seeds the plan going live from live's memories when its ramp
/// starts. A dial tweak keeps live's memory (the trails continue on the wall); a
/// changed effect id, or a layer live never had, starts at 0 there.
#[test]
fn take_keeps_lives_memory_for_the_same_effect_and_starts_new_ones_at_zero() {
    let (dir, pack) = merge_fixture("memory-take");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, true, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }]);
    let layers = |name: &str, gain: f32, extra: bool| {
        let mut l = vec![serde_json::json!({
            "id": "m", "select": { "region": "br" },
            "effect": memory_fx(name, ACC_UPDATE, ACC_EFFECT, inputs.clone()), "params": { "gain": gain }
        })];
        if extra {
            l.push(serde_json::json!({ "id": "n", "select": { "region": "tl" }, "effect": memory_fx("acc", ACC_UPDATE, ACC_EFFECT, inputs.clone()) }));
        }
        memory_scene(serde_json::Value::Array(l))
    };
    let mut live = PassPlan::build(&mut gpu, &pack, &layers("acc", 1.0, false), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut live, &overrides, 0..31);

    // Design was edited a while ago and grew its own memories.
    let mut design = PassPlan::build(&mut gpu, &pack, &layers("acc", 0.5, true), &registry, &dir, Carry::Mirror(&live)).unwrap();
    run_frames(&gpu, &mut design, &overrides, 0..7);
    design.seed_memory_from(&gpu, &live);
    assert!((channel_range(&gpu, &design, "m", 0).1 - 0.5).abs() < 2e-3, "a dial tweak keeps live's: {}", channel_range(&gpu, &design, "m", 0).1);
    run_frames(&gpu, &mut design, &overrides, 7..8);
    assert!((channel_range(&gpu, &design, "n", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a layer new to live starts at 0: {}", channel_range(&gpu, &design, "n", 0).1);
    assert!((channel_range(&gpu, &design, "m", 0).1 - (0.5 + 1.0 / 60.0)).abs() < 2e-3);

    let mut other = PassPlan::build(&mut gpu, &pack, &layers("swirl", 1.0, false), &registry, &dir, Carry::Mirror(&live)).unwrap();
    run_frames(&gpu, &mut other, &overrides, 0..10);
    other.seed_memory_from(&gpu, &live);
    run_frames(&gpu, &mut other, &overrides, 10..11);
    assert!((channel_range(&gpu, &other, "m", 0).1 - 1.0 / 60.0).abs() < 1e-3, "a changed effect id starts at 0: {}", channel_range(&gpu, &other, "m", 0).1);
    std::fs::remove_dir_all(&dir).ok();
}

// ---------- shader-memory Phase 4 (P1–P3) ----------

/// An inline effect with a bake: `prepare` and `effect` bodies, a stable `name`.
fn prepare_fx(name: &str, prepare: &str, effect: &str) -> serde_json::Value {
    serde_json::json!({
        "inline": true,
        "name": name,
        "wgsl": format!(
            "fn prepare(uv: vec2<f32>) -> vec4<f32> {{ {prepare} }}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
        ),
    })
}

/// One engine frame of bakes: a tile (or the mips) of the oldest unfinished bake.
fn bake_frame(gpu: &GpuContext) {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    gpu.bakes.encode_step(gpu, &mut enc, &mut None);
    gpu.queue.submit(Some(enc.finish()));
    gpu.bakes.after_submit();
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
}

fn bake_layer<'p>(plan: &'p PassPlan, layer: &str) -> &'p LayerBake {
    plan.bakes.iter().find(|b| b.layer_id == layer).expect("a bake")
}

const READ_BAKE: &str = "return sample_prepared(uv, 0.0) * mask;";

/// P1/P2: the bake covers the layer's box at canvas uv (`sample_prepared` maps into
/// it, 0 outside); a new layer draws nothing until its bake lands, and the bake
/// takes several one-tile frames; the layer draws once its plan takes it.
#[test]
fn a_bake_lands_tile_by_tile_and_reads_at_canvas_uv() {
    let (dir, pack) = merge_fixture("prepare-land");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    // The bake is its own uv; effect() reads it here and half a canvas up-left (outside the box).
    let fx = prepare_fx(
        "uvbake",
        "return vec4<f32>(uv, 0.25, 1.0);",
        "return (sample_prepared(uv, 0.0) + vec4<f32>(0.0, 0.0, sample_prepared(uv - vec2<f32>(0.5), 0.0).b, 0.0)) * mask;",
    );
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..2);
    assert!(bake_layer(&plan, "p").shown.is_none());
    assert_eq!(composite_rgb(&render_composite(&gpu, &plan), 96, 96), [0.0; 3], "no bake, no light");
    let mut frames = 0;
    while !bake_layer(&plan, "p").want.is_done() {
        bake_frame(&gpu);
        frames += 1;
        assert!(frames < 100, "the bake finishes");
    }
    assert!(frames > 2, "a box of ~66×66 px takes several 1024 px tiles plus the mips: {frames}");
    run_frames(&gpu, &mut plan, &overrides, 2..3);
    let got = composite_rgb(&render_composite(&gpu, &plan), 96, 96);
    let want = [96.5 / 128.0, 96.5 / 128.0, 0.25];
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 4e-3), "the bake at canvas uv: {got:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// P2: a box wider than a tile bakes in spans of a row (the tile in a scratch
/// texture's corner, copied to its column), and the spans land where whole rows
/// would: each texel holds its own canvas uv.
#[test]
fn a_wide_box_bakes_in_row_spans_to_the_right_texels() {
    let (w, h) = (2048u32, 8u32);
    let dir = std::env::temp_dir().join(format!("wzrd-prepare-spans-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    image::GrayImage::from_pixel(w, h, image::Luma([255])).save(dir.join("all.png")).unwrap();
    let pack = serde_json::json!({ "version": 1, "projector_resolution": [w, h], "regions": [{ "id": "all", "mask": "all.png" }] });
    std::fs::write(dir.join("pack.json"), pack.to_string()).unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    // No GPU timing: every tile is the first size (1024 px), so a 2048-px row is two spans.
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(w, h, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let fx = prepare_fx("uvspans", "return vec4<f32>(uv, 0.25, 1.0);", READ_BAKE);
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "all" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    while !bake_layer(&plan, "p").want.is_done() {
        bake_frame(&gpu);
        assert!(bake_layer(&plan, "p").want.tiles() < 100, "the bake finishes");
    }
    assert_eq!(bake_layer(&plan, "p").want.tiles(), 2 * h, "two spans a row");
    run_frames(&gpu, &mut plan, &ParamOverrides::new(), 0..1);
    let bytes = render_composite(&gpu, &plan);
    let rg = |x: u32, y: u32| -> [f32; 2] {
        let at = (y * w * 8 + x * 8) as usize;
        std::array::from_fn(|c| half::f16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]]).to_f32())
    };
    for (x, y) in [(5, 1), (1023, 3), (1024, 3), (2000, 6), (2047, 7)] {
        let (got, want) = (rg(x, y), [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]);
        assert!((got[0] - want[0]).abs() < 2e-3 && (got[1] - want[1]).abs() < 4e-3, "({x},{y}): {got:?} vs {want:?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// P2: an edit to `effect()` (a new shader, so a new bake key) never blanks the
/// layer: the old bake keeps drawing until the new one lands, then swaps. A surface
/// change (the wall dials) re-bakes the same way. P3: both legs and a TAKE share
/// one bake (no re-bake), and the old one is freed once nothing holds it.
#[test]
fn an_edit_keeps_the_old_bake_drawing_until_the_new_one_lands() {
    let (dir, pack) = merge_fixture("prepare-edit");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let layer = |effect: &str| {
        memory_scene(serde_json::json!([{
            "id": "p", "select": { "region": "br" },
            "effect": prepare_fx("cells", "return vec4<f32>(0.25);", effect)
        }]))
    };
    let mut plan = PassPlan::build(&mut gpu, &pack, &layer(READ_BAKE), &registry, &dir, Carry::Fresh).unwrap();
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 0..1);
    let lit = |gpu: &GpuContext, plan: &PassPlan| composite_rgb(&render_composite(gpu, plan), 96, 96)[0];
    assert!((lit(&gpu, &plan) - 0.25).abs() < 2e-3);

    // The other leg (a TAKE's rebuild, a pull) shares the very bake.
    let mirrored = PassPlan::build(&mut gpu, &pack, &layer(READ_BAKE), &registry, &dir, Carry::Mirror(&plan)).unwrap();
    assert!(Arc::ptr_eq(&bake_layer(&mirrored, "p").want, &bake_layer(&plan, "p").want), "TAKE never re-bakes");
    assert!(bake_layer(&mirrored, "p").shown.is_some(), "and draws it from its first frame");
    drop(mirrored);
    assert_eq!(gpu.bakes.alive(), 1);

    // An effect() edit: a new key, baking; the old bake draws meanwhile (doubled).
    let next = PassPlan::build(&mut gpu, &pack, &layer("return sample_prepared(uv, 0.0) * 2.0 * mask;"), &registry, &dir, Carry::Replace(&plan)).unwrap();
    plan = next;
    assert!(!bake_layer(&plan, "p").want.is_done());
    assert_eq!(gpu.bakes.alive(), 2, "the old bake, held while the new one bakes");
    for k in 1..4 {
        run_frames(&gpu, &mut plan, &overrides, k..k + 1);
        assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3, "frame {k}: never blank, {}", lit(&gpu, &plan));
        bake_frame(&gpu);
    }
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 4..5);
    assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3);
    assert_eq!(gpu.bakes.alive(), 1, "swapped: the old bake is freed");

    // A surface change (the wall dials move `surface_albedo`) re-bakes, old one up.
    let mut calibration = crate::wall_model::Calibration::default();
    calibration.albedo_max += 0.5;
    gpu.set_wall_calibration(&calibration);
    run_frames(&gpu, &mut plan, &overrides, 5..6);
    assert!(!bake_layer(&plan, "p").want.is_done() && bake_layer(&plan, "p").shown.is_some());
    assert!((lit(&gpu, &plan) - 0.5).abs() < 2e-3, "a re-bake never blanks");
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 6..7);
    assert!(Arc::ptr_eq(bake_layer(&plan, "p").shown.as_ref().unwrap(), &bake_layer(&plan, "p").want));
    assert_eq!(gpu.bakes.alive(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

/// P3's drop rule: 50 edits of a `prepare` (each a new key, some landing before the
/// next edit, some not) leave one bake alive and the bakes' GPU bytes where one
/// bake puts them.
#[test]
fn fifty_edits_leave_one_bake_alive() {
    let (dir, pack) = merge_fixture("prepare-churn");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let layer = |k: u32| {
        memory_scene(serde_json::json!([{
            "id": "p", "select": { "region": "br" },
            "effect": prepare_fx("cells", &format!("return vec4<f32>({}.0 / 100.0);", k), READ_BAKE)
        }]))
    };
    let mut plan = PassPlan::build(&mut gpu, &pack, &layer(0), &registry, &dir, Carry::Fresh).unwrap();
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 0..1);
    let one = gpu.bakes.gpu_bytes();
    for k in 1..=50u32 {
        let next = PassPlan::build(&mut gpu, &pack, &layer(k), &registry, &dir, Carry::Replace(&plan)).unwrap();
        plan = next;
        // Every third edit lands before the next one; the others are overtaken.
        for _ in 0..if k % 3 == 0 { 40 } else { 1 } {
            bake_frame(&gpu);
        }
        run_frames(&gpu, &mut plan, &overrides, k..k + 1);
        assert!(gpu.bakes.alive() <= 2, "edit {k}: {} bakes alive", gpu.bakes.alive());
    }
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 51..52);
    assert_eq!(gpu.bakes.alive(), 1);
    assert_eq!(gpu.bakes.gpu_bytes(), one, "flat GPU memory");
    let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96)[0];
    assert!((lit - 0.5).abs() < 2e-3, "the last edit's bake: {lit}");
    std::fs::remove_dir_all(&dir).ok();
}

/// P2: a bake whose total passes 1 s of GPU is refused, whether the probe priced
/// it before a tile ran or its own timed tiles say so; a new layer with a refused
/// bake never draws, and says why.
#[test]
fn a_bake_over_a_second_is_refused() {
    let (dir, pack) = merge_fixture("prepare-refuse");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let scene = |prepare: &str| {
        memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": prepare_fx("heavy", prepare, READ_BAKE) }]))
    };
    // The probe's price (the engine notes it by pipeline key): 1 ms a pixel.
    let probed = scene("return vec4<f32>(1.0);");
    let key = PassPlan::build(&mut gpu, &pack, &probed, &registry, &dir, Carry::Fresh).unwrap().layer_passes[0].pipeline_key.clone();
    gpu.bakes.note_cost(&key, 1e6);
    let mut plan = PassPlan::build(&mut gpu, &pack, &probed, &registry, &dir, Carry::Fresh).unwrap();
    let why = bake_layer(&plan, "p").want.refused().expect("refused before a tile ran");
    assert!(why.contains("belongs offline"), "{why}");
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 0..2);
    assert_eq!(composite_rgb(&render_composite(&gpu, &plan), 96, 96), [0.0; 3], "never draws");
    // …and says so to the desk (`bakes` telemetry): which layer, dark, priced over the limit.
    let refusals = plan.bake_refusals();
    assert!(
        matches!(refusals.as_slice(), [r] if r.layer == "p" && r.effect == "heavy" && r.dark && r.ms > r.limit_ms),
        "{refusals:?}"
    );

    // Without a probe price, its own timed tiles: small ones (they don't fill the
    // GPU, so their time per pixel overstates the cost) never refuse; a big one at
    // 50 µs a pixel projects ~0.2 s on this box, fine; one at 1 ms a pixel refuses.
    let plan = PassPlan::build(&mut gpu, &pack, &scene("return vec4<f32>(0.5);"), &registry, &dir, Carry::Fresh).unwrap();
    let bake = &bake_layer(&plan, "p").want;
    bake.note_tile_ms(1000, 1000.0);
    assert!(bake.refused().is_none(), "a 1000 px tile proves nothing");
    bake.note_tile_ms(100_000, 5000.0);
    bake.note_tile_ms(100_000, 100_000.0);
    assert!(bake.refused().is_none(), "the best big tile is the cost (noise only adds time)");
    let plan = PassPlan::build(&mut gpu, &pack, &scene("return vec4<f32>(0.75);"), &registry, &dir, Carry::Fresh).unwrap();
    let bake = &bake_layer(&plan, "p").want;
    bake.note_tile_ms(100_000, 100_000.0);
    assert!(bake.refused().is_some_and(|w| w.contains("1000 ms")), "{:?}", bake.refused());
    std::fs::remove_dir_all(&dir).ok();
}

/// P2: a new layer's fade-in starts when its bake lands, not while it waits.
#[test]
fn a_new_layer_fades_in_once_its_bake_lands() {
    let (dir, pack) = merge_fixture("prepare-fade");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, true)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let empty = memory_scene(serde_json::json!([]));
    let mut prev = PassPlan::build(&mut gpu, &pack, &empty, &registry, &dir, Carry::Fresh).unwrap();
    let fx = prepare_fx("cells", "return vec4<f32>(1.0);", READ_BAKE);
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&prev)).unwrap();
    plan.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut prev, ClipFadeSpec { seconds: 0.5, mode: 0 }, None, &ParamOverrides::default());
    run_frames(&gpu, &mut plan, &overrides, 0..3);
    let fade = plan.fades.iter().flatten().next().expect("an entering fade");
    assert!(fade.enters && fade.started.is_none(), "the fade waits for the bake");
    gpu.bakes.finish(&gpu);
    run_frames(&gpu, &mut plan, &overrides, 3..4);
    assert!(plan.fades.iter().flatten().next().is_some_and(|f| f.started.is_some()), "then starts");
    std::fs::remove_dir_all(&dir).ok();
}

/// A layer that doesn't keep a memory renders exactly as before: no memory, no
/// update pass, the dummy at binding 8 (the byte-identity check of every library
/// effect against HEAD is the strong form of this, run with `fx_still`).
#[test]
fn a_plain_effect_keeps_no_memory() {
    let (dir, pack) = merge_fixture("memory-none");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": inline_fx("return vec4<f32>(mask);", false) }]));
    let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    assert_eq!(plan.memory_layers().count(), 0);
    assert!(gpu.pipeline_cache.values().all(|p| p.update.is_none()));
    std::fs::remove_dir_all(&dir).ok();
}

// ---------- shader-memory Phase 4 (M2): slots ----------

/// An inline slots effect: `tick` and `effect` bodies (+ an optional `update`), a
/// stable `name` (K9's effect identity) and its inputs.
fn slots_fx(name: &str, tick: &str, update: Option<&str>, effect: &str, inputs: serde_json::Value) -> serde_json::Value {
    let update = update.map_or(String::new(), |u| format!("fn update(uv: vec2<f32>) -> vec4<f32> {{ {u} }}\n"));
    serde_json::json!({
        "inline": true,
        "name": name,
        "wgsl": format!(
            "fn tick(i: u32) -> vec4<f32> {{ {tick} }}\n{update}fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {effect} }}"
        ),
        "inputs": inputs,
    })
}

/// Adds 1 to x each tick, keeps its own index in y and the age it read in z, adds
/// `dt` in w.
const COUNT_TICK: &str = "let s = slot(i); return vec4<f32>(s.x + 1.0, f32(i), f32(slots_age()), s.w + state.dt);";
/// Draws slot 0's count / 100 in red, `slots_age()` / 100 in green.
const COUNT_EFFECT: &str = "return vec4<f32>(slot(0u).x / 100.0, f32(slots_age()) / 100.0, 0.0, 0.0) * mask;";

/// Ticks + encodes `plan`'s stages (ticks and updates) for each frame, without a
/// composite or a readback: the fast path for long runs.
fn tick_frames(gpu: &GpuContext, plan: &mut PassPlan, overrides: &ParamOverrides, frames: std::ops::Range<u32>) {
    let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
    for k in frames {
        let ctx = FrameContext { elapsed_sec: k as f32 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        plan.tick(gpu, &ctx, overrides, true);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        plan.encode_stages(gpu, &mut enc, &mut None);
        gpu.queue.submit(Some(enc.finish()));
        if k % 500 == 0 {
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
}

/// Slot `i`'s value (x, y, z, w).
fn slot_of(gpu: &GpuContext, plan: &PassPlan, layer: &str, i: usize) -> [f32; 4] {
    plan.slot_values(gpu, layer).expect("slots")[i]
}

/// K12: a tick doing `slot(i) + 1` counts exactly over 10 000 frames (f32, no
/// drift), on every one of the 64 slots, each seeing its own index; `slots_age()`
/// counts ticks from 0; `effect()` reads this frame's values; a paused clock (`dt`
/// 0) ticks nothing.
#[test]
fn slots_count_exactly_over_ten_thousand_frames() {
    let (dir, pack) = merge_fixture("slots-count");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let fx = slots_fx("count", COUNT_TICK, None, COUNT_EFFECT, serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "s", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    assert_eq!(plan.slot_layers().collect::<Vec<_>>(), ["s"]);
    assert_eq!(plan.memory_layers().count(), 0, "slots alone keep no memory");

    run_frames(&gpu, &mut plan, &overrides, 0..30); // frame 0: dt 0, then 29 ticks
    // The 30th by hand, keeping its composite (a second render of one tick would
    // tick again).
    let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
    let ctx = FrameContext { elapsed_sec: 30.0 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    plan.tick(&gpu, &ctx, &overrides, true);
    let lit = composite_rgb(&render_composite(&gpu, &plan), 96, 96);
    assert!((lit[0] - 0.30).abs() < 1e-3 && (lit[1] - 0.29).abs() < 1e-3, "effect() reads this frame's: {lit:?}");

    tick_frames(&gpu, &mut plan, &overrides, 31..10_001);
    let values = plan.slot_values(&gpu, "s").unwrap();
    assert_eq!(values.len(), 64);
    for (i, v) in values.iter().enumerate() {
        assert_eq!([v[0], v[1], v[2]], [10_000.0, i as f32, 9_999.0], "slot {i}");
    }
    assert!((values[0][3] - 10_000.0 / 60.0).abs() < 0.05, "dt sums: {}", values[0][3]);

    let before = plan.slot_values(&gpu, "s").unwrap();
    for _ in 0..30 {
        run_frames(&gpu, &mut plan, &overrides, 10_000..10_001); // the clock holds: dt 0
    }
    assert_eq!(plan.slot_values(&gpu, "s").unwrap(), before, "paused slots hold");
    std::fs::remove_dir_all(&dir).ok();
}

/// K12 + K9: a same-leg rebuild keeping layer id + effect name keeps the slots
/// (a dial, a clip, even a new target: slots have no box); a layer that doesn't
/// draw ticks nothing (opacity 0, mute); Clear and a new effect name start them at
/// 0; `Carry::Mirror` never shares them.
#[test]
fn slots_survive_dials_and_clips_and_clear_on_effect_change() {
    let (dir, pack) = merge_fixture("slots-k9");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 255, 255, 255])).save(dir.join("white.png")).unwrap();
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }, { "name": "image", "type": "image" }]);
    let layer = |name: &str, region: &str, gain: f32, clip: &str| {
        memory_scene(serde_json::json!([{
            "id": "s", "select": { "region": region },
            "effect": slots_fx(name, COUNT_TICK, None, COUNT_EFFECT, inputs.clone()),
            "params": { "gain": gain, "image": { "clip": clip } }
        }]))
    };
    let mut plan = PassPlan::build(&mut gpu, &pack, &layer("count", "br", 1.0, "gradient.png"), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..13);
    assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0);
    for (what, scene) in [
        ("a dial", layer("count", "br", 0.3, "gradient.png")),
        ("a clip", layer("count", "br", 0.3, "white.png")),
        ("a new target", layer("count", "tl", 0.3, "white.png")),
    ] {
        plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Replace(&plan)).unwrap();
        assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0, "{what} keeps the slots");
    }
    overrides.set("s", LAYER_OPACITY, 0.0);
    run_frames(&gpu, &mut plan, &overrides, 13..20);
    overrides.set("s", LAYER_OPACITY, 1.0);
    overrides.set("s", LAYER_MUTE, 1.0);
    run_frames(&gpu, &mut plan, &overrides, 20..30);
    overrides.clear("s", LAYER_MUTE);
    assert_eq!(slot_of(&gpu, &plan, "s", 5)[0], 12.0, "a layer that doesn't draw ticks nothing");
    run_frames(&gpu, &mut plan, &overrides, 30..36);
    assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [18.0, 5.0, 17.0], "and resumes where it waited");

    let mirrored = PassPlan::build(&mut gpu, &pack, &layer("count", "tl", 0.3, "white.png"), &registry, &dir, Carry::Mirror(&plan)).unwrap();
    assert_eq!(slot_of(&gpu, &mirrored, "s", 5)[0], 0.0, "the other leg never shares slots");

    assert!(plan.clear_memory("s") && !plan.clear_memory("nope"), "Clear reaches a slots-only layer");
    run_frames(&gpu, &mut plan, &overrides, 36..37);
    assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [1.0, 5.0, 0.0], "Clear: counts from 0, slots_age restarts");

    plan = PassPlan::build(&mut gpu, &pack, &layer("other", "tl", 0.3, "white.png"), &registry, &dir, Carry::Replace(&plan)).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 37..38);
    assert_eq!(slot_of(&gpu, &plan, "s", 5)[..3], [1.0, 5.0, 0.0], "a new effect name starts at 0");
    std::fs::remove_dir_all(&dir).ok();
}

/// K10 for slots, unchanged: when a TAKE's ramp starts, design's slots copy live's
/// for the same layer + effect, and start at 0 for a layer or effect live lacks.
#[test]
fn take_keeps_lives_slots_for_the_same_effect_and_starts_new_ones_at_zero() {
    let (dir, pack) = merge_fixture("slots-take");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, true, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let inputs = serde_json::json!([{ "name": "gain", "type": "float", "default": 1.0 }]);
    let layers = |name: &str, gain: f32, extra: bool| {
        let mut l = vec![serde_json::json!({
            "id": "s", "select": { "region": "br" },
            "effect": slots_fx(name, COUNT_TICK, None, COUNT_EFFECT, inputs.clone()), "params": { "gain": gain }
        })];
        if extra {
            l.push(serde_json::json!({ "id": "n", "select": { "region": "tl" }, "effect": slots_fx("count", COUNT_TICK, None, COUNT_EFFECT, inputs.clone()) }));
        }
        memory_scene(serde_json::Value::Array(l))
    };
    let mut live = PassPlan::build(&mut gpu, &pack, &layers("count", 1.0, false), &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut live, &overrides, 0..31);

    // Design was edited a while ago and ticked on its own.
    let mut design = PassPlan::build(&mut gpu, &pack, &layers("count", 0.5, true), &registry, &dir, Carry::Mirror(&live)).unwrap();
    run_frames(&gpu, &mut design, &overrides, 0..7);
    design.seed_memory_from(&gpu, &live);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(slot_of(&gpu, &design, "s", 0)[0], 30.0, "a dial tweak keeps live's");
    run_frames(&gpu, &mut design, &overrides, 7..8);
    assert_eq!(slot_of(&gpu, &design, "s", 0)[..3], [31.0, 0.0, 30.0], "and carries on, age included");
    assert_eq!(slot_of(&gpu, &design, "n", 0)[..3], [1.0, 0.0, 0.0], "a layer new to live starts at 0");

    let mut other = PassPlan::build(&mut gpu, &pack, &layers("swirl", 1.0, false), &registry, &dir, Carry::Mirror(&live)).unwrap();
    run_frames(&gpu, &mut other, &overrides, 0..10);
    other.seed_memory_from(&gpu, &live);
    run_frames(&gpu, &mut other, &overrides, 10..11);
    assert_eq!(slot_of(&gpu, &other, "s", 0)[0], 1.0, "a changed effect name starts at 0");
    std::fs::remove_dir_all(&dir).ok();
}

/// K12 order: tick → update(s) → effect. The tick runs once a frame however many
/// steps the memory takes (M3), inside it `sample_feedback` is last frame's memory,
/// and every update step reads this frame's slots. It runs with the LayerParams of
/// the layer's first region (`region_index` 0 of `region_count`).
#[test]
fn a_tick_runs_once_a_frame_before_the_updates() {
    let (dir, pack) = merge_fixture("slots-order");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let tick = "let s = slot(i); return vec4<f32>(s.x + 1.0, sample_feedback(vec2<f32>(0.5)).g, f32(region_index()), f32(region_count()));";
    let update = "let m = sample_feedback(uv); return vec4<f32>(slot(0u).x, m.g + 1.0, 0.0, 0.0);";
    for steps in [1u32, 2] {
        let mut fx = slots_fx(&format!("order{steps}"), tick, Some(update), "return vec4<f32>(0.0);", serde_json::json!([]));
        fx["memory"] = serde_json::json!({ "steps": steps, "scale": 0.5 });
        let scene = memory_scene(serde_json::json!([{ "id": "m", "select": { "group": "whole" }, "effect": fx }]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..11); // 10 frames that tick
        let s = slot_of(&gpu, &plan, "m", 0);
        let n = 10.0;
        assert_eq!(s[0], n, "{steps} steps: one tick a frame");
        assert_eq!(s[1], (n - 1.0) * steps as f32, "{steps} steps: tick reads last frame's memory");
        assert_eq!([s[2], s[3]], [0.0, 2.0], "the first region's LayerParams");
        // Every region's update wrote this frame's count (texels no region covers stay 0).
        assert_eq!(channel_range(&gpu, &plan, "m", 0).1, n, "{steps} steps: updates read this frame's slots");
        assert_eq!(channel_range(&gpu, &plan, "m", 1).1, n * steps as f32);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// K12's sanitizer: a tick returning NaN or Inf leaves 0; a runaway value stops at
/// ±1e30 (not K6's ±65 000: counters and pixel positions must pass that).
#[test]
fn a_nan_tick_leaves_zero_and_big_values_pass() {
    let (dir, pack) = merge_fixture("slots-nan");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    let bad = "let z = state.dt * 0.0; return vec4<f32>(z / z, 1.0 / z, 1.0e35 * (state.dt + 1.0), 100000.0);";
    let fx = slots_fx("nan", bad, None, "return vec4<f32>(0.0);", serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "s", "select": { "region": "br" }, "effect": fx }]));
    let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    run_frames(&gpu, &mut plan, &overrides, 0..3);
    assert_eq!(slot_of(&gpu, &plan, "s", 7), [0.0, 0.0, 1.0e30, 100_000.0]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The probe prices a slots effect with its tick (and its updates): a slots +
/// memory effect probes to a verdict without a wgpu validation error.
#[test]
fn the_probe_runs_a_tick() {
    let (dir, pack) = merge_fixture("slots-probe");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let tick = "return slot(i) + vec4<f32>(state.dt);";
    let update = "return sample_feedback(uv) * 0.5 + slot(0u);";
    let fx = slots_fx("probed", tick, Some(update), "return sample_feedback(uv) * slot(1u).x * mask;", serde_json::json!([]));
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": fx }]));
    let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    let key = plan.layer_passes[0].pipeline_key.clone();
    assert!(gpu.pipeline_cache.get(&key).is_some_and(|p| p.tick.is_some() && p.update.is_some()));
    let identity = plan.layer_passes[0].identity;
    let spec = crate::probe::ProbeItemSpec {
        key: key.clone(),
        cache_key: key,
        label: "probed".into(),
        layer_params: LayerParamsGpu::build(0, 0, &identity, &[], &[]),
        memory: MemoryShape::ONE,
        thumbnail: true,
    };
    let mut session = crate::probe::ProbeSession::new(&gpu, 128, 128, vec![spec], false, 0.1);
    while !session.step(&gpu, None, std::time::Duration::from_millis(50)) {}
    let result = session.finalize(Some(0.1), &crate::probe::ProbeThresholds::new());
    assert_eq!(result.verdicts.len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

/// The probe fails closed: an item it could not measure (here its pipeline left
/// the cache mid-session) comes out red and named as unmeasured, never as a
/// free green verdict that would clear an untested shader.
#[test]
fn an_unmeasured_probe_item_is_refused_not_green() {
    let (dir, pack) = merge_fixture("probe-unmeasured");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": inline_fx("return vec4<f32>(mask);", false) }]));
    let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    let key = plan.layer_passes[0].pipeline_key.clone();
    let identity = plan.layer_passes[0].identity;
    let spec = crate::probe::ProbeItemSpec {
        key: key.clone(),
        cache_key: key.clone(),
        label: "gone".into(),
        layer_params: LayerParamsGpu::build(0, 0, &identity, &[], &[]),
        memory: MemoryShape::ONE,
        thumbnail: false,
    };
    let mut session = crate::probe::ProbeSession::new(&gpu, 128, 128, vec![spec], false, 0.1);
    gpu.pipeline_cache.remove(&key);
    while !session.step(&gpu, None, std::time::Duration::from_millis(50)) {}
    let result = session.finalize(Some(0.1), &crate::probe::ProbeThresholds::new());
    assert_eq!(result.worst_band, crate::probe::Band::Red);
    assert_eq!(result.verdicts[0].band, "red");
    assert_eq!(result.unmeasured, vec!["gone".to_string()]);
    std::fs::remove_dir_all(&dir).ok();
}

/// A layer without `tick` keeps no slots and binds the 1×1 dummy (bit-identity of
/// every library effect against HEAD is the strong form, run with `fx_still`).
#[test]
fn a_plain_effect_keeps_no_slots() {
    let (dir, pack) = merge_fixture("slots-none");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let scene = memory_scene(serde_json::json!([{ "id": "p", "select": { "region": "br" }, "effect": inline_fx("return vec4<f32>(mask);", false) }]));
    let plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
    assert_eq!(plan.slot_layers().count(), 0);
    assert!(gpu.pipeline_cache.values().all(|p| p.tick.is_none()));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn fnv1a_is_stable() {
    // Pinned value — if this changes, every scene's region_seed and pick
    // history changes with it. Do not "fix" the constant; fix the code.
    assert_eq!(fnv1a("leaf_01"), 0xd237_6961);
}

#[test]
fn seed01_in_unit_range_and_distinct() {
    let a = seed01("leaf_01");
    let b = seed01("leaf_02");
    assert!((0.0..1.0).contains(&a));
    assert!((0.0..1.0).contains(&b));
    assert_ne!(a, b);
}

#[test]
fn pick_choice_is_deterministic_and_in_range() {
    let seed = fnv1a("bloom");
    for cycle in 0..1000u64 {
        let c = pick_choice(seed, cycle, 20);
        assert!(c < 20);
        assert_eq!(c, pick_choice(seed, cycle, 20));
    }
    // Sanity: over 1000 cycles a 20-member pick should touch most members.
    let mut hit = [false; 20];
    for cycle in 0..1000u64 {
        hit[pick_choice(seed, cycle, 20)] = true;
    }
    assert!(hit.iter().filter(|h| **h).count() >= 18);
}

#[test]
fn pick_choice_degenerate_sets() {
    assert_eq!(pick_choice(fnv1a("x"), 7, 0), 0);
    assert_eq!(pick_choice(fnv1a("x"), 7, 1), 0);
}

/// Surface reads (shader-memory S1–S4) against their sources, on a 64×32 pack
/// whose one region `a` is the left half (x < 32): the lit crop is two greys
/// on the region and white "sky" beside it; the show folder holds every catalog
/// map. One effect, `probe`, returns the read its `which` dial picks.
#[test]
fn surface_reads_match_their_sources() {
    let Some(mut gpu) = test_gpu() else {
        eprintln!("no adapter — skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("wzrd-surface-reads-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    let fx = dir.join("effects").join("probe");
    std::fs::create_dir_all(&fx).unwrap();
    image::GrayImage::from_fn(64, 32, |x, _| image::Luma([if x < 32 { 255 } else { 0 }])).save(dir.join("a.png")).unwrap();
    // Region: 150 on the left quarter, 220 on the second; sky 255.
    let tone = |x: u32| if x < 16 { 150u8 } else if x < 32 { 220 } else { 255 };
    image::RgbaImage::from_fn(64, 32, |x, _| image::Rgba([tone(x), tone(x), tone(x), 255])).save(dir.join("surface_lit.png")).unwrap();
    std::fs::write(
        dir.join("pack.json"),
        r#"{"version":1,"projector_resolution":[64,32],"surface_lit":"surface_lit.png","regions":[{"id":"a","mask":"a.png"}]}"#,
    )
    .unwrap();
    // Every catalog map, each its own pattern, so a wrong layer can't pass.
    let cond = dir.join(crate::surface::FOLDER);
    std::fs::create_dir_all(&cond).unwrap();
    let map_px = |i: u32, x: u32, y: u32| -> [u8; 4] {
        [((x * 7 + i * 31) % 256) as u8, ((y * 13 + i * 17) % 256) as u8, ((x + y + i * 5) * 3 % 256) as u8, 255]
    };
    let ids: Vec<(String, u32)> = crate::surface::catalog().iter().map(|m| (m.id.clone(), m.index)).collect();
    for (id, i) in &ids {
        image::RgbaImage::from_fn(64, 32, |x, y| image::Rgba(map_px(*i, x, y))).save(cond.join(format!("{id}.png"))).unwrap();
    }
    let write_index = |pack: &str| {
        let all: Vec<&str> = ids.iter().map(|(id, _)| id.as_str()).collect();
        std::fs::write(cond.join("maps.json"), serde_json::json!({ "pack": pack, "maps": all }).to_string()).unwrap();
    };
    write_index(".");
    std::fs::write(
        fx.join("descriptor.json"),
        r#"{"name":"probe","inputs":[{"name":"which","type":"float","default":0,"min":0,"max":9},{"name":"map","type":"float","default":0,"min":0,"max":31}]}"#,
    )
    .unwrap();
    std::fs::write(
        fx.join("shader.wgsl"),
        "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
            let w = u32(f_param(0u));
            if (w == 0u) { return vec4<f32>(surface_lit(uv, 6.0 / state.resolution.y), 1.0); }
            if (w == 1u) { return vec4<f32>(surface_albedo(uv, 0.0), 1.0); }
            if (w == 2u) { return conditioning(u32(f_param(1u)), uv, 0.0); }
            if (w == 3u) { let d = region_sdf(uv); return vec4<f32>(max(d, 0.0), max(-d, 0.0), region_inset(uv), 1.0); }
            return vec4<f32>(f32(conditioning_bound(MAP_EDGES_CANNY)), surface_depth(uv, 0.0), 0.0, 1.0);
        }\n",
    )
    .unwrap();
    let pack = LoadedPack::load(&dir).unwrap();
    gpu.ensure_conditioning(&dir, &pack);
    let registry = EffectRegistry::new(Some(dir.join("effects")));
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = FrameContext { elapsed_sec: 1.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
    let scene = |which: u32, map: u32| {
        SceneFile::parse(
            &serde_json::json!({ "version": 1, "pack": ".", "layers": [{ "id": "p", "select": { "region": "a" },
                "effect": "probe", "params": { "which": which, "map": map } }] })
            .to_string(),
        )
        .unwrap()
    };
    let px = |bytes: &[u8], x: usize, y: usize| -> [f32; 4] {
        let at = (y * 64 + x) * 8;
        std::array::from_fn(|c| half::f16::from_bits(u16::from_le_bytes([bytes[at + c * 2], bytes[at + c * 2 + 1]])).to_f32())
    };
    let render = |gpu: &mut GpuContext, plan: &mut PassPlan| {
        plan.tick(gpu, &ctx, &overrides, true);
        render_composite(gpu, plan)
    };
    let build = |gpu: &mut GpuContext, which: u32, map: u32| {
        let mut plan = PassPlan::build(gpu, &pack, &scene(which, map), &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        let bytes = render(gpu, &mut plan);
        (plan, bytes)
    };
    let lin = |v: u8| crate::surface::tests::srgb(v);

    // A blurred read beside the region edge keeps the wall's tone: the white sky
    // beyond x = 32 carries weight 0.02, so it barely leaks in.
    let (_, b) = build(&mut gpu, 0, 0);
    let near_edge = px(&b, 29, 16)[0];
    assert!((near_edge - lin(220)).abs() < 0.04 * lin(220), "blur took in the sky: {near_edge} vs {}", lin(220));

    // `surface_albedo` = the wall model's `wall_albedo` of the lit crop: reflectance
    // over the wall's luminance under the regions (contrast and cap from the wall dials).
    let wall_luma = gpu.surface.flags().bundle.wall_luma;
    assert!((wall_luma - (lin(150) + lin(220)) / 2.0).abs() < 0.03, "wall luma {wall_luma}");
    let d = gpu.wall_dials(); // levels = [black, albedo_max, contrast, gamma]
    let (_, b) = build(&mut gpu, 1, 0);
    for (x, v) in [(8, 150u8), (24, 220)] {
        let r = lin(v) / wall_luma; // a grey: its luminance is r itself
        let want = (r * r.powf(d.levels[2] - 1.0)).clamp(0.0, d.levels[1]);
        assert!((px(&b, x, 16)[0] - want).abs() < 0.01 * want.max(1.0), "albedo at {x}: {:?} vs {want}", px(&b, x, 16));
    }

    // Every catalog map reads its PNG's stored values at texel centres.
    for (_, i) in &ids {
        let (_, b) = build(&mut gpu, 2, *i);
        for (x, y) in [(3usize, 5usize), (20, 30), (31, 0)] {
            let got = px(&b, x, y);
            let want = map_px(*i, x as u32, y as u32);
            for c in 0..3 {
                assert!((got[c] - want[c] as f32 / 255.0).abs() < 1.5 / 255.0, "map {i} at ({x},{y}) ch {c}: {got:?} vs {want:?}");
            }
        }
    }

    // Region distance: + inside, − outside, canvas heights (one px = 1/32).
    let (_, b) = build(&mut gpu, 3, 0);
    let inside = px(&b, 10, 16);
    assert!((inside[0] - 21.5 / 32.0).abs() < 1.5 / 32.0, "sdf inside {inside:?}");
    assert!(inside[2] > 0.5 && inside[2] <= 1.0, "inset {inside:?}");

    // An index naming another pack: every map reads absent.
    write_index("../elsewhere");
    gpu.ensure_conditioning(&dir, &pack);
    let (_, b) = build(&mut gpu, 4, 0);
    assert_eq!(px(&b, 8, 16)[0], 0.0, "maps of another pack read absent");
    assert_eq!(px(&b, 8, 16)[1], 0.0, "no depth map yet");

    // Live landing: the index rewritten (and a depth map arriving with it) after
    // the plan was built reaches it without a rebuild, through poll + surface_landed.
    gpu.surface.async_loads = true;
    let (mut plan, _) = build(&mut gpu, 4, 0);
    image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(64, 32, image::Luma([32768])).save(dir.join(DEPTH_FILE)).unwrap();
    write_index(".");
    gpu.ensure_conditioning(&dir, &pack);
    gpu.ensure_surface_bundle(&pack);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut rebind = false;
    while !gpu.surface.settled() && std::time::Instant::now() < deadline {
        rebind |= gpu.poll_surface();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(gpu.surface.settled() && rebind, "the loads landed");
    plan.surface_landed(&gpu);
    let b = render(&mut gpu, &mut plan);
    assert_eq!(px(&b, 8, 16)[0], 1.0, "maps present again");
    assert!((px(&b, 8, 16)[1] - 0.5).abs() < 1e-3, "depth landed: {:?}", px(&b, 8, 16));
    gpu.surface.async_loads = false;
    std::fs::remove_dir_all(&dir).ok();
}

/// `sample_image_blur` reads a blur of exactly what `sample_image` reads, wherever the
/// image comes from: a still in its box (a layer), the stage upstream (a stage's
/// output, read by a second stage and by the layer), the composite (a master effect);
/// or of what the effect's own `fn blur_source` returns, image or not.
/// Each is its own place in the frame where the soft image is copied and its mips
/// made; a missing or late one reads sharp (no light beyond the picture) or black.
#[test]
fn a_blurred_image_read_spreads_the_picture_past_its_edge() {
    let (dir, pack) = merge_fixture("soft-image");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    // 0.1 canvas heights = 13 px: the B-spline on the 16 px level.
    let blur = inline_fx("return sample_image_blur(uv, 0.1);", true);
    let sharp = inline_fx("return sample_image(uv);", true);
    // Light in the bottom-right quadrant only (x, y ≥ 64).
    let quadrant = inline_fx("return vec4<f32>(step(0.5, uv.x) * step(0.5, uv.y));", false);
    let mut render = |scene: serde_json::Value| {
        let scene = SceneFile::parse(&scene.to_string()).unwrap();
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        plan.tick(&gpu, &ctx, &overrides, true);
        render_composite(&gpu, &plan)
    };
    let still = |fx: &serde_json::Value| {
        serde_json::json!({ "version": 1, "pack": "pack", "layers": [{
            "id": "l", "select": { "region": "br" }, "effect": fx,
            "params": { "image": { "clip": "gradient.png", "placement": "region", "fit": "stretch" } }
        }] })
    };
    let staged = |fx: &serde_json::Value| {
        serde_json::json!({ "version": 1, "pack": "pack", "layers": [{
            "id": "l", "select": { "canvas": true }, "effect": fx,
            "stages": [{ "id": "gen", "effect": quadrant }, { "id": "mid", "effect": fx }]
        }] })
    };
    let master = |fx: &serde_json::Value| {
        serde_json::json!({ "version": 1, "pack": "pack",
            "layers": [{ "id": "l", "select": { "canvas": true }, "effect": quadrant }],
            "post": [{ "id": "p", "effect": fx }] })
    };
    // An effect's own `blur_source` is the picture instead, with no image at all: the
    // sharp twin draws the same shape itself.
    let own = |fx: &serde_json::Value| {
        let source = "fn blur_source(uv: vec2<f32>) -> vec4<f32> { return vec4<f32>(step(0.5, uv.x) * step(0.5, uv.y)); }";
        let body = if fx == &sharp { "return blur_source(uv);" } else { "return sample_image_blur(uv, 0.1);" };
        let wgsl = format!("{source}\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {body} }}");
        serde_json::json!({ "version": 1, "pack": "pack", "layers": [{
            "id": "l", "select": { "canvas": true }, "effect": { "inline": true, "wgsl": wgsl, "inputs": [] }
        }] })
    };
    // (58, 96): six pixels left of the picture's edge; (8, 8): the far corner.
    for (what, scene) in [
        ("a still", &still as &dyn Fn(&serde_json::Value) -> serde_json::Value),
        ("a stage", &staged),
        ("the composite", &master),
        ("its own blur_source", &own),
    ] {
        let (soft, hard) = (render(scene(&blur)), render(scene(&sharp)));
        let lum = |bytes: &[u8], x, y| composite_rgb(bytes, x, y).iter().sum::<f32>();
        assert_eq!(lum(&hard, 58, 96), 0.0, "{what}: the sharp read ends at the edge");
        let (spill, inside, far) = (lum(&soft, 58, 96), lum(&soft, 100, 100), lum(&soft, 8, 8));
        assert!(spill > 0.05 && spill < 0.6 * inside, "{what}: light past the edge, less than inside: {spill} vs {inside}");
        assert!(far < 1e-3, "{what}: nothing far from the picture: {far}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A dial marked `"gates_blur"` switches the soft image off while it rests at 0: the
/// pass isn't drawn (the read here, unscaled on purpose, finds an empty picture), and it
/// is back on the frame the dial leaves 0, by its scene value or by a knob.
#[test]
fn a_gated_blur_is_skipped_while_its_dial_rests_at_zero() {
    let (dir, pack) = merge_fixture("soft-gate");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let (audio, sliders, overrides) = (AudioFeatures::new(), SliderBank::new(), ParamOverrides::new());
    let ctx = stage_ctx(&audio, &sliders);
    let scene = |body: &str, glow: f32| {
        let fx = serde_json::json!({
            "inline": true,
            "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ {body} }}"),
            "inputs": [{ "name": "image", "type": "image" }, { "name": "glow", "type": "float", "gates_blur": true }],
        });
        let scene = serde_json::json!({ "version": 1, "pack": "pack", "layers": [{
            "id": "l", "select": { "region": "br" }, "effect": fx,
            "params": { "glow": glow, "image": { "clip": "gradient.png", "placement": "region", "fit": "stretch" } }
        }] });
        SceneFile::parse(&scene.to_string()).unwrap()
    };
    let read = "return sample_image_blur(uv, 0.1);";
    let mut lit = |glow: f32, knob: Option<f32>| {
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene(read, glow), &registry, &dir, Carry::Fresh).unwrap();
        if let Some(v) = knob {
            overrides.set("l", "glow", v);
        }
        plan.tick(&gpu, &ctx, &overrides, true);
        composite_rgb(&render_composite(&gpu, &plan), 100, 100).iter().sum::<f32>()
    };
    assert_eq!(lit(0.0, None), 0.0, "dial at 0: no soft image was drawn");
    assert!(lit(0.5, None) > 0.05, "dial up in the scene: the blurred picture is there");
    assert!(lit(0.0, Some(0.5)) > 0.05, "dial raised by a knob: drawn that same frame");
    // A gate on a shader with no blurred read gates nothing: a load error.
    let err = PassPlan::build(&mut gpu, &pack, &scene("return sample_image(uv);", 0.0), &registry, &dir, Carry::Fresh);
    assert!(format!("{:#}", err.err().expect("refused")).contains("gates_blur"));
    std::fs::remove_dir_all(&dir).ok();
}

/// `sample_feedback_blur` is a blur of the memory as it stands: of last frame's inside
/// `update`, of this frame's inside `effect`, at every step. The update here keeps a
/// lit square and adds what a blurred read of the previous picture gives beside it, so
/// stale mips (never remade, or one step behind) leave the neighbourhood black or thin.
#[test]
fn a_blurred_memory_read_follows_every_update() {
    let (dir, pack) = merge_fixture("soft-memory");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    // Red: a square lit from the first update on. Green: the blurred red the update read.
    let update = "let on = step(0.5, uv.x) * step(0.5, uv.y); return vec4<f32>(on, sample_feedback_blur(uv, 0.1).r, 0.0, 1.0);";
    let effect = "return vec4<f32>(sample_feedback_blur(uv, 0.1).r, sample_feedback(uv).g, 0.0, 1.0);";
    for steps in [1u32, 2] {
        let fx = shaped_fx(&format!("soft{steps}"), update, effect, serde_json::json!({ "steps": steps, "scale": 0.5 }));
        let mut plan = PassPlan::build(&mut gpu, &pack, &canvas_layer(fx), &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &overrides, 0..3); // frame 0: dt 0, then two frames of updates
        let out = render_composite(&gpu, &plan);
        let [now, before, _] = composite_rgb(&out, 58, 96);
        assert!(now > 0.05 && now < 0.6, "steps {steps}: effect() reads this frame's memory, blurred: {now}");
        assert!((before - now).abs() < 0.02, "steps {steps}: the last update read the step before's, blurred: {before} vs {now}");
        assert!(composite_rgb(&out, 8, 8)[0] < 1e-3, "steps {steps}: nothing far from the square");

        // The operator's Clear empties the blur too, on the frame it lands.
        assert!(plan.clear_memory("m"));
        let (audio, sliders) = (AudioFeatures::new(), SliderBank::new());
        let hold = FrameContext { elapsed_sec: 2.0 / 60.0, bpm: 120.0, beat_offset: 0.0, audio: &audio, sliders: &sliders, audio_listen: 1.0 };
        plan.tick(&gpu, &hold, &overrides, true); // the clock holds: no update, only the clear
        let cleared = render_composite(&gpu, &plan);
        assert_eq!(composite_rgb(&cleared, 96, 96)[0], 0.0, "steps {steps}: a cleared memory blurs to nothing");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The freeze on a row whose FX stack is all bypassed: a generator swap's old chain
/// retires to feed the fade, and used to hand its output past the bypassed stage as
/// a live plan does, so the fade read the old generator's last frame, frozen.
#[test]
fn a_generator_swapped_behind_a_bypassed_stage_keeps_moving_through_the_fade() {
    let (dir, pack) = merge_fixture("gen-swap-bypassed");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let overrides = ParamOverrides::new();
    overrides.set("filt", LAYER_BYPASS, 1.0);
    let gen = |name: &str| serde_json::json!({
        "inline": true, "name": name,
        "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(fract(i_param(0u)), 0.0, 0.0, 1.0); }",
        "inputs": [{ "name": "speed", "type": "float", "default": 1.0, "integrate": true }] });
    let read = inline_fx("return sample_image(uv) * mask;", true);
    let scene = |g: &str| SceneFile::parse(&serde_json::json!({
        "version": 1, "pack": "pack",
        "layers": [{ "id": "fx", "select": { "region": "br" },
            "stages": [{ "id": format!("gen_{g}"), "effect": gen(g) }, { "id": "filt", "effect": read }],
            "effect": read }]
    }).to_string()).unwrap();
    let base = PassPlan::build(&mut gpu, &pack, &memory_scene(serde_json::json!([])), &registry, &dir, Carry::Fresh).unwrap();
    let mut a = PassPlan::build(&mut gpu, &pack, &scene("a"), &registry, &dir, Carry::Replace(&base)).unwrap();
    run_frames(&gpu, &mut a, &overrides, 0..20);
    let mut b = PassPlan::build(&mut gpu, &pack, &scene("b"), &registry, &dir, Carry::Replace(&a)).unwrap();
    b.begin_clip_fades(&mut gpu, &pack, &registry, &dir, &mut a, ClipFadeSpec { seconds: LONG_FADE, mode: 0 }, None, &ParamOverrides::default());
    run_frames(&gpu, &mut b, &overrides, 20..21);
    let before = composite_rgb(&render_composite(&gpu, &b), 96, 96)[0];
    run_frames(&gpu, &mut b, &overrides, 21..30);
    let after = composite_rgb(&render_composite(&gpu, &b), 96, 96)[0];
    assert!((after - before - 9.0 / 60.0).abs() < 0.01, "mid-fade the old generator still runs: {before} -> {after}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Layer blend modes, in row order: a full-frame layer, then a region layer over it
/// blending each way. The full-frame layer must draw first although it is `canvas`
/// (once forced last), and each mode must land its formula on the premultiplied
/// colours: under A = (0.5, 0.25, 0, α 1), over B = (0.25, 0.5, 1) at α 0.5 (luma
/// replaces that α by B's brightness).
#[test]
fn layer_blend_modes_combine_in_row_order() {
    let (dir, pack) = merge_fixture("blend");
    let Ok(mut gpu) = pollster::block_on(GpuContext::new_offscreen(128, 128, None, &pack, false, false)) else {
        eprintln!("no adapter — skipping");
        return;
    };
    let registry = EffectRegistry::new(None);
    let solid = |name: &str, rgba: &str| {
        serde_json::json!({ "inline": true, "name": name, "inputs": [],
            "wgsl": format!("fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {{ return vec4<f32>({rgba}); }}") })
    };
    for (mode, want) in [
        ("add", [0.625, 0.5, 0.5]),
        ("lighten", [0.5, 0.25, 0.5]),
        ("screen", [0.5625, 0.4375, 0.5]),
        ("multiply", [0.3125, 0.1875, 0.0]),
        ("alpha", [0.375, 0.375, 0.5]),
        // α = luma(0.125, 0.25, 0.5) = 0.2415, so A shows through by 0.7585.
        ("luma", [0.5043, 0.4396, 0.5]),
    ] {
        let scene = memory_scene(serde_json::json!([
            { "id": "under", "select": { "canvas": true }, "effect": solid("under", "0.5, 0.25, 0.0, 1.0") },
            { "id": "over", "select": { "region": "tl" }, "blend": mode, "effect": solid("over", "0.125, 0.25, 0.5, 0.5") },
        ]));
        let mut plan = PassPlan::build(&mut gpu, &pack, &scene, &registry, &dir, Carry::Fresh).unwrap();
        run_frames(&gpu, &mut plan, &ParamOverrides::new(), 0..1);
        let got = composite_rgb(&render_composite(&gpu, &plan), 10, 10);
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 2e-3), "{mode}: {got:?}, want {want:?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
