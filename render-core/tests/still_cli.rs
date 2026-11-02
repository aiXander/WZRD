//! `render-core --still` from the outside, the way the Gate runs it: the binary, a
//! scene on disk, `still.json` and the exit code. Skips without a GPU adapter.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

const OK_SHADER: &str =
    "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    return vec4<f32>(0.0, 0.0, mask, mask);\n}\n";

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name).to_string_lossy().into_owned()
}

fn library_effects() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../library/effects")
}

/// A folder with a two-region pack (left and right half) and `scene.json`.
fn piece(name: &str, layers: Value) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wzrd-still-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("pack")).unwrap();
    for (region, left) in [("a", true), ("b", false)] {
        image::GrayImage::from_fn(64, 32, |x, _| image::Luma([if (x < 32) == left { 255 } else { 0 }]))
            .save(dir.join("pack").join(format!("{region}.png")))
            .unwrap();
    }
    std::fs::write(
        dir.join("pack/pack.json"),
        r#"{"version":1,"projector_resolution":[64,32],"regions":[{"id":"a","mask":"a.png"},{"id":"b","mask":"b.png"}]}"#,
    )
    .unwrap();
    std::fs::write(dir.join("scene.json"), json!({"version": 1, "pack": "pack", "layers": layers}).to_string()).unwrap();
    dir
}

/// Runs it; `None` (skip) without an adapter. Returns the exit code and `still.json`.
fn still(dir: &Path, effects: &Path, at: &str) -> Option<(i32, Value)> {
    let status = Command::new(env!("CARGO_BIN_EXE_render-core"))
        .args(["--still", "--at", at])
        .arg("--scene")
        .arg(dir.join("scene.json"))
        .arg("--effects")
        .arg(effects)
        .arg("--out")
        .arg(dir.join("out"))
        .env("RUST_LOG", "error")
        .status()
        .unwrap();
    let report: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("out/still.json")).unwrap()).unwrap();
    if report["errors"].to_string().contains("no compatible GPU adapter") {
        eprintln!("no GPU adapter — skipping");
        return None;
    }
    Some((status.code().unwrap(), report))
}

/// Mean absolute difference per channel over the left half (the clip's region).
fn clip_side_difference(a: &str, b: &str) -> f32 {
    let (a, b) = (image::open(a).unwrap().to_rgb8(), image::open(b).unwrap().to_rgb8());
    let mut sum = 0.0;
    for x in 0..a.width() / 2 {
        for y in 0..a.height() {
            for c in 0..3 {
                sum += (a.get_pixel(x, y)[c] as f32 - b.get_pixel(x, y)[c] as f32).abs();
            }
        }
    }
    sum / (a.width() / 2 * a.height() * 3) as f32
}

/// Mean level over the right half.
fn right_side_level(path: &str) -> f32 {
    let img = image::open(path).unwrap().to_rgb8();
    let mut sum = 0.0;
    for x in img.width() / 2..img.width() {
        for y in 0..img.height() {
            sum += img.get_pixel(x, y).0.iter().map(|v| *v as f32).sum::<f32>();
        }
    }
    sum / (img.width() / 2 * img.height() * 3) as f32
}

/// A clip, an inline shader and a library effect through `--effects`. Moments are
/// asked out of order: seeking back must land on the same picture, and another moment
/// on another one. Nothing lands in the scene's folder but what the caller asked for.
#[test]
fn renders_each_moment_with_its_clip_frame_and_a_library_effect() {
    let dir = piece(
        "render",
        json!([
            {"id": "clip", "select": {"region": "a"}, "effect": "videoClip",
             "params": {"image": {"clip": fixture("hap.mov")}}},
            {"id": "inline", "select": {"region": "b"}, "effect": {"inline": true, "wgsl": OK_SHADER}},
            {"id": "library", "select": {"region": "b"}, "effect": "heat",
             "params": {"image": {"clip": fixture("hap_q.mov")}}}
        ]),
    );
    let Some((code, report)) = still(&dir, &library_effects(), "0.25,1.25,0.25") else { return };
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["ok"], json!(true), "{report}");
    assert_eq!(report["errors"], json!([]));
    assert_eq!(report["warnings"], json!([]));
    assert_eq!((report["layers"].as_u64(), report["clips"].as_u64()), (Some(3), Some(2)));
    let total = report["gpu_ms"]["total"].as_f64().expect("this adapter has timestamps");
    assert!(total > 0.0 && report["gpu_ms"]["passes"]["composite.live"].is_number(), "{report}");

    let stills = report["stills"].as_array().unwrap();
    let at: Vec<f64> = stills.iter().map(|s| s["at"].as_f64().unwrap()).collect();
    assert_eq!(at, [0.25, 1.25, 0.25]);
    let path = |i: usize| stills[i]["path"].as_str().unwrap().to_string();
    let moved = clip_side_difference(&path(0), &path(1));
    assert!(moved > 1.0, "another moment, another frame: {moved}");
    let back = clip_side_difference(&path(0), &path(2));
    assert!(back < moved / 4.0, "seeking back lands on the same frame: {back} vs {moved}");
    let drawn = right_side_level(&path(0));
    assert!(drawn > 5.0, "the library effect and the inline shader draw: {drawn}");

    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    assert_eq!(names, ["out", "pack", "scene.json"], "wrote into the scene's folder");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The trap `--effects` being required exists for: the built-in `videoClip` renders
/// with an effects dir holding nothing, while a library effect must be refused by name.
#[test]
fn a_library_effect_needs_the_effects_dir_and_the_built_in_does_not() {
    let dir = piece(
        "fxdir",
        json!([{"id": "clip", "select": {"region": "a"}, "effect": "videoClip",
                "params": {"image": {"clip": fixture("hap.mov")}}}]),
    );
    let empty = dir.join("no_effects");
    std::fs::create_dir_all(&empty).unwrap();
    let Some((code, report)) = still(&dir, &empty, "0") else { return };
    assert_eq!((code, &report["ok"]), (0, &json!(true)), "{report}");

    let dir = piece("fxdir2", json!([{"id": "lib", "select": {"region": "a"}, "effect": "heat"}]));
    let empty = dir.join("no_effects");
    std::fs::create_dir_all(&empty).unwrap();
    let (code, report) = still(&dir, &empty, "0").unwrap();
    assert_ne!(code, 0);
    assert_eq!(report["ok"], json!(false));
    assert_eq!(report["errors"][0]["layer"], json!("lib"), "{report}");
    assert_eq!(report["stills"], json!([]));

    let (code, report) = still(&dir, &library_effects(), "0").unwrap();
    assert_eq!((code, &report["ok"]), (0, &json!(true)), "the same scene with the library: {report}");
}

/// Exit code and `errors` on a broken shader; every broken layer is named at once, so
/// one hand-in can fix them all. A clip that won't open only warns: it rendered.
#[test]
fn a_broken_shader_fails_with_its_own_line_and_a_missing_clip_only_warns() {
    let broken = "// first line\nfn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    let a = 1.0 +;\n    return vec4<f32>(a);\n}\n";
    let dir = piece(
        "broken",
        json!([
            {"id": "dormer_eyes", "select": {"region": "a"}, "effect": {"inline": true, "wgsl": broken}},
            {"id": "unknown", "select": {"region": "b"}, "effect": "noSuchEffect"}
        ]),
    );
    let Some((code, report)) = still(&dir, &library_effects(), "0") else { return };
    assert_ne!(code, 0);
    assert_eq!(report["ok"], json!(false));
    let errors = report["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 2, "{report}");
    assert_eq!(errors[0]["layer"], json!("dormer_eyes"));
    assert_eq!((errors[0]["line"].as_u64(), errors[0]["col"].as_u64()), (Some(3), Some(18)), "{report}");
    assert_eq!(errors[1]["layer"], json!("unknown"));
    assert!(errors[1]["line"].is_null());

    let dir = piece(
        "noclip",
        json!([{"id": "gone", "select": {"region": "a"}, "effect": "videoClip",
                "params": {"image": {"clip": "no_such.mov"}}}]),
    );
    let (code, report) = still(&dir, &library_effects(), "0").unwrap();
    assert_eq!(code, 0, "{report}");
    assert!(report["warnings"][0].as_str().unwrap().contains("gone"), "{report}");
    assert_eq!(report["stills"].as_array().unwrap().len(), 1);
}

/// A crash must not read as the last run's verdict.
#[test]
fn an_old_report_does_not_survive_a_run() {
    let dir = piece("stale", json!([{"id": "x", "select": {"region": "a"}, "effect": "noSuchEffect"}]));
    std::fs::create_dir_all(dir.join("out")).unwrap();
    std::fs::write(dir.join("out/still.json"), r#"{"ok":true}"#).unwrap();
    let Some((_, report)) = still(&dir, &library_effects(), "0") else { return };
    assert_eq!(report["ok"], json!(false), "{report}");
}
