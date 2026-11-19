//! Tauri command surface — every command is a thin wrapper around the same
//! engine RPC the WS clients call. The webview can therefore exercise the
//! exact §3.11 method set, and Phase 7's MCP wrapper later proxies the
//! identical surface remotely with no shim code in between.

use std::time::Duration;

use serde_json::{json, Value};
use tauri::State;

use crate::{files, AppState};

// A plain `#[tauri::command]` runs on the main thread, so it blocks the whole
// app (every other IPC reply, AppKit events, the preview placement) while it
// waits. So `command(async)` (a worker thread) is the default for anything
// that waits on the render thread (a queued method: up to one frame, more for
// a rebuild, a shader compile or a thumbnail render) or reads more than a
// small file. Plain commands are the exceptions, on purpose:
// - inline engine methods (`engine.rs::INLINE_METHODS`: atomics and reads,
//   no render-thread wait) — the knobs' hot path;
// - window / AppKit work, which must run on the main thread;
// - file writes whose order matters but which the webview fires without
//   awaiting (`write_scene_file`, `effect_library_write`): the main thread runs
//   them in arrival order, worker threads could swap two that arrive together.
// Queued writes the webview fires in bursts (`live_set_param`, `transport_set`,
// `preview_set_source`, `preview_file`) are async too: worker threads may run
// two concurrent calls in either order, so `api/ipc.ts::serial` keeps at most one
// in flight per key (newest value wins) and the order is the webview's.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
const LONG_TIMEOUT: Duration = Duration::from_secs(15);

#[tauri::command]
pub fn engine_status(state: State<AppState>) -> Value {
    match state.engine() {
        Ok(engine) => serde_json::to_value(engine.status()).unwrap_or(Value::Null),
        Err(e) => json!({ "running": false, "ws_addr": null, "last_error": e, "build": crate::engine::BUILD_PROFILE }),
    }
}

#[tauri::command]
pub fn pack_info(state: State<AppState>) -> Result<Value, String> {
    state.request("pack.info", json!({}), DEFAULT_TIMEOUT)
}

/// §5.13 — per-key delta into the pack's `identity.json` (region names, groups, edge fades).
/// Async: queued, and an edge-fade drag sends one after another (the webview
/// awaits each, so they stay in order).
#[tauri::command(async)]
pub fn identity_set(
    state: State<AppState>,
    groups: Option<Value>,
    labels: Option<Value>,
    edge_fade: Option<Value>,
    group_edge_fade: Option<Value>,
) -> Result<Value, String> {
    state.request(
        "identity.setGroups",
        json!({ "groups": groups, "labels": labels, "edge_fade": edge_fade, "group_edge_fade": group_edge_fade }),
        DEFAULT_TIMEOUT,
    )
}

/// `leg`: "design" (engine default) | "live" — the deck compares the two to
/// light TAKE when design holds something the crowd hasn't seen.
#[tauri::command]
pub fn scene_get_state(state: State<AppState>, leg: Option<String>) -> Result<Value, String> {
    state.request("scene.getState", json!({ "leg": leg }), DEFAULT_TIMEOUT)
}

/// Live tempo / downbeat (`transport.set`). `leg: None` = both legs. Async
/// (queued); a tempo drag's order is kept by `ipc.ts::serial`.
#[tauri::command(async)]
pub fn transport_set(
    state: State<AppState>,
    bpm: Option<f64>,
    resync: Option<bool>,
    sync: Option<bool>,
    leg: Option<String>,
) -> Result<Value, String> {
    state.request(
        "transport.set",
        json!({
            "bpm": bpm,
            "resync": resync.unwrap_or(false),
            "sync": sync.unwrap_or(false),
            "leg": leg,
        }),
        DEFAULT_TIMEOUT,
    )
}

/// `clip.transport` — pause / resume / seek one layer's clip on a leg, and
/// read its position. Async: the inspector polls it while a clip layer is open,
/// and a sync command would park the main thread on the render thread's reply.
#[tauri::command(async)]
pub fn clip_transport(
    state: State<AppState>,
    layer: String,
    leg: Option<String>,
    pause: Option<bool>,
    seek: Option<f64>,
) -> Result<Value, String> {
    state.request(
        "clip.transport",
        json!({ "layer": layer, "leg": leg, "pause": pause, "seek": seek }),
        DEFAULT_TIMEOUT,
    )
}

/// `layer.clearMemory` — wipe one memory layer's kept picture on a leg so it
/// regrows from empty (runtime only: no scene write, no rev bump). Errors when
/// the layer has no memory on that leg. Async, like `clip_transport`.
#[tauri::command(async)]
pub fn layer_clear_memory(state: State<AppState>, layer: String, leg: String) -> Result<Value, String> {
    state.request("layer.clearMemory", json!({ "layer": layer, "leg": leg }), DEFAULT_TIMEOUT)
}

/// `param.list` — one leg's knob values + override table (incl. the
/// reserved `@opacity`/`@mute`/`@solo` layer-mixer entries).
#[tauri::command]
pub fn param_list(state: State<AppState>, leg: Option<String>) -> Result<Value, String> {
    state.request("param.list", json!({ "leg": leg }), DEFAULT_TIMEOUT)
}

#[tauri::command(async)]
pub fn scene_load(state: State<AppState>, json_text: String) -> Result<Value, String> {
    state.request("scene.load", json!({ "json": json_text }), LONG_TIMEOUT)
}

/// Live knob path — sets a named `ui.slider` value inside the engine. No
/// scene rebuild, no disk write; the bound params pick it up next frame.
/// §5.6: `leg` targets the deck-toggle leg (engine default: design).
#[tauri::command]
pub fn param_set(
    state: State<AppState>,
    name: String,
    value: f64,
    leg: Option<String>,
) -> Result<Value, String> {
    state.request(
        "param.set",
        json!({ "name": name, "value": value, "leg": leg }),
        DEFAULT_TIMEOUT,
    )
}

/// §5.5 live per-layer override — `param.set { layer, param, value }`.
/// `value: None` clears the override (the param falls back to its scene
/// value / driver next frame). Zero rebuild, persisted via the session
/// sidecar. §5.6: per-leg via `leg`.
#[tauri::command]
pub fn param_override(
    state: State<AppState>,
    layer: String,
    param: String,
    value: Option<f64>,
    leg: Option<String>,
    feed: Option<String>,
) -> Result<Value, String> {
    state.request(
        "param.set",
        json!({ "layer": layer, "param": param, "value": value, "leg": leg, "feed": feed }),
        DEFAULT_TIMEOUT,
    )
}

/// `live.setParam` — route or re-route one scalar on the wall (the Live room's
/// modulation editor), no rebuild. `value` is a number or a driver object.
/// Async (queued); a drag's order is kept by `ipc.ts::serial`, per layer + param.
#[tauri::command(async)]
pub fn live_set_param(state: State<AppState>, layer: String, param: String, value: Value) -> Result<Value, String> {
    state.request("live.setParam", json!({ "layer": layer, "param": param, "value": value }), DEFAULT_TIMEOUT)
}

/// `live.load` — the Live room's scene edit straight onto the wall, no TAKE.
/// Refused with `needs_probe: …` when it needs a shader the draft hasn't tested.
/// Async: a wall drag sends one rebuild after another (`sceneCommit.ts`
/// awaits each, so they stay in order).
#[tauri::command(async)]
pub fn live_load(state: State<AppState>, json: String, pins: Option<Value>) -> Result<Value, String> {
    state.request("live.load", json!({ "json": json, "pins": pins.unwrap_or_else(|| json!([])) }), DEFAULT_TIMEOUT)
}

/// §5.4 masters — operator-owned globals (brightness / speed / saturation /
/// audioListen), per leg since §5.6 (the deck toggle picks the target).
/// Both legs' values come back on the sticky `masters` telemetry channel.
#[tauri::command]
pub fn master_set(
    state: State<AppState>,
    name: String,
    value: f64,
    leg: Option<String>,
) -> Result<Value, String> {
    state.request(
        "master.set",
        json!({ "name": name, "value": value, "leg": leg }),
        DEFAULT_TIMEOUT,
    )
}

/// §5.5 — effect input descriptors (ranges/steps/widgets) so controls render
/// without guessing. `name: None` returns the whole catalog. Async: queued,
/// and re-read after every effect edit.
#[tauri::command(async)]
pub fn effect_describe(state: State<AppState>, name: Option<String>) -> Result<Value, String> {
    state.request("effect.describe", json!({ "name": name }), DEFAULT_TIMEOUT)
}

/// §5.3 — explicit session sidecar save (masters + knobs + calibration).
#[tauri::command(async)]
pub fn session_save(state: State<AppState>) -> Result<Value, String> {
    state.request("session.save", json!({}), DEFAULT_TIMEOUT)
}

/// §5.6 — crossfade the projector to the design composite, then adopt
/// design's plan into the live slot. `quantize`: "bar" (default — fade
/// starts on the next bar boundary) | "now". Long timeout: the reply may
/// wait on a bar boundary decision but not on the fade itself.
#[tauri::command(async)]
pub fn promote(
    state: State<AppState>,
    fade_ms: Option<f64>,
    quantize: Option<String>,
) -> Result<Value, String> {
    state.request(
        "promote",
        json!({ "fade_ms": fade_ms, "quantize": quantize }),
        DEFAULT_TIMEOUT,
    )
}

/// §5.6 — hard-copy live's scene back into design (the explicit reverse).
#[tauri::command(async)]
pub fn pull(state: State<AppState>) -> Result<Value, String> {
    state.request("pull", json!({}), DEFAULT_TIMEOUT)
}

/// §5.6 — LIVE ⇄ DESIGN toggle: which composite the native preview samples.
/// Async (queued; it runs on every aim flip).
#[tauri::command(async)]
pub fn preview_set_source(state: State<AppState>, source: String) -> Result<Value, String> {
    state.request("preview.setSource", json!({ "source": source }), DEFAULT_TIMEOUT)
}

/// Studio monitor (studio plan P1): open one HAP clip / still for the
/// `"studio"` preview slot, or close it (`path: None`). Never touches a leg.
/// Async (queued; an open decodes the first frame). Switching files sends a
/// close and an open back to back: `ipc.ts::serial` sends only the newest.
#[tauri::command(async)]
pub fn preview_file(state: State<AppState>, path: Option<String>) -> Result<Value, String> {
    state.request("preview.file", json!({ "path": path }), DEFAULT_TIMEOUT)
}

/// The Studio monitor's scrub bar: hold the open file's playhead at `t` seconds
/// (`play: false`) or play on from there. Engine `preview.seek`.
#[tauri::command(async)]
pub fn preview_seek(state: State<AppState>, t: f64, play: bool) -> Result<Value, String> {
    state.request("preview.seek", json!({ "t": t, "play": play }), DEFAULT_TIMEOUT)
}

/// §5.6 — pre-flight probe thresholds A < B (ms of predicted full-res p95).
#[tauri::command]
pub fn probe_get_thresholds(state: State<AppState>) -> Result<Value, String> {
    state.request("probe.getThresholds", json!({}), DEFAULT_TIMEOUT)
}

#[tauri::command]
pub fn probe_set_thresholds(state: State<AppState>, a_ms: f64, b_ms: f64, limit_ms: f64) -> Result<Value, String> {
    state.request(
        "probe.setThresholds",
        json!({ "a_ms": a_ms, "b_ms": b_ms, "limit_ms": limit_ms }),
        DEFAULT_TIMEOUT,
    )
}

/// §5.14 — the full alignment document plus `{output, points_max}`.
#[tauri::command]
pub fn alignment_get(state: State<AppState>) -> Result<Value, String> {
    state.request("alignment.get", json!({}), DEFAULT_TIMEOUT)
}

/// §5.14 — partial merge. Sending `corners` alone carries the extra handles
/// with the content (the engine recomputes their dest positions); sending
/// `points` replaces the handle list outright. A point with no `anchor` is
/// anchored at the current field, making an add a no-op on the rendered
/// image. Rejections are prescriptive and the previous alignment keeps
/// rendering.
#[tauri::command]
pub fn alignment_set(
    state: State<AppState>,
    enabled: Option<bool>,
    background: Option<String>,
    corners: Option<Value>,
    points: Option<Value>,
    flip_h: Option<bool>,
    flip_v: Option<bool>,
    fit: Option<String>,
    edge_fade: Option<f32>,
) -> Result<Value, String> {
    state.request(
        "alignment.set",
        json!({
            "enabled": enabled,
            "background": background,
            "corners": corners,
            "points": points,
            "flip_h": flip_h,
            "flip_v": flip_v,
            "fit": fit,
            "edge_fade": edge_fade,
        }),
        DEFAULT_TIMEOUT,
    )
}

/// §5.14 — identity corners, no handles, black background. Leaves the
/// enabled flag alone.
#[tauri::command]
pub fn alignment_reset(state: State<AppState>) -> Result<Value, String> {
    state.request("alignment.reset", json!({}), DEFAULT_TIMEOUT)
}

/// §3.6 — "none" | "grid" | "border" | "corners". Generated in source space,
/// so it warps with the content; runtime-only, never persisted.
#[tauri::command]
pub fn alignment_set_test_pattern(state: State<AppState>, pattern: String) -> Result<Value, String> {
    state.request(
        "alignment.setTestPattern",
        json!({ "pattern": pattern }),
        DEFAULT_TIMEOUT,
    )
}

/// Frame-watch: the webview's 1 Hz frame stats (`frameMonitor.ts`), echoed
/// into `perf.snapshot` as `ui.webview`. Inline (one mutex store), so a plain
/// command.
#[tauri::command]
pub fn perf_ui_report(state: State<AppState>, webview: Value) -> Result<Value, String> {
    state.request("perf.ui_report", json!({ "webview": webview }), DEFAULT_TIMEOUT)
}

#[tauri::command]
pub fn wgsl_validate(state: State<AppState>, source: String) -> Result<Value, String> {
    state.request(
        "wgsl.validate",
        json!({ "source": source }),
        DEFAULT_TIMEOUT,
    )
}

#[tauri::command(async)]
pub fn effect_upsert(
    state: State<AppState>,
    name: String,
    wgsl: String,
    descriptor: Option<Value>,
) -> Result<Value, String> {
    state.request(
        "effect.upsert",
        json!({
            "name": name,
            "wgsl": wgsl,
            "descriptor": descriptor,
        }),
        LONG_TIMEOUT,
    )
}

#[tauri::command(async)]
pub fn effect_remove(state: State<AppState>, name: String) -> Result<Value, String> {
    state.request("effect.remove", json!({ "name": name }), LONG_TIMEOUT)
}

/// Render one design layer alone and save it as `effect`'s `preview.jpg` (the
/// layer's own effect or one of its chain stages).
/// Async: the render + JPEG write can take a while on the render thread.
#[tauri::command(async)]
pub fn effect_thumbnail(state: State<AppState>, layer: String, effect: Option<String>) -> Result<Value, String> {
    state.request("effect.thumbnail", json!({ "layer": layer, "effect": effect }), LONG_TIMEOUT)
}

/// Re-take a deck clip's thumbnail from the layer that plays it on `leg`: the
/// engine renders that layer alone (`layer.snapshot`) and the JPEG replaces
/// the clip's library thumbnail (shared by every file of its render), or
/// lands as the `<stem>.thumb.jpg` the library reads for a clip without one.
/// Returns the path written.
#[tauri::command(async)]
pub fn clip_thumbnail(state: State<AppState>, layer: String, leg: String, path: String) -> Result<Value, String> {
    use base64::Engine as _;
    let snap = state.request("layer.snapshot", json!({ "layer": layer, "leg": leg }), LONG_TIMEOUT)?;
    let jpeg = snap["jpeg_b64"]
        .as_str()
        .ok_or("the engine sent no picture")
        .and_then(|b| base64::engine::general_purpose::STANDARD.decode(b).map_err(|_| "the engine sent a bad picture"))?;
    let item = crate::library::items_for(std::slice::from_ref(&path))?.pop().unwrap_or(Value::Null);
    let dest = match item["thumb"].as_str() {
        Some(t) => std::path::PathBuf::from(t),
        None => std::path::Path::new(&path).with_extension("thumb.jpg"),
    };
    files::write_atomic(&dest, &jpeg)?;
    Ok(json!({ "ok": true, "thumb": dest.display().to_string() }))
}

/// Every project effect's thumbnail as `{name: data-URL}` (only effects that
/// have a `preview.jpg`). A few KB each, so one call serves the whole picker.
/// Async: the whole library is several MB of reads + base64, re-read after
/// every effect edit.
#[tauri::command(async)]
pub fn effect_thumbs(state: State<AppState>) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    let Ok(entries) = std::fs::read_dir(&state.session().effects_dir) else { return Ok(json!({})) };
    use base64::Engine;
    for entry in entries.flatten() {
        let p = entry.path().join("preview.jpg");
        let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
        if let Ok(bytes) = std::fs::read(&p) {
            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            out.insert(name, json!(format!("data:image/jpeg;base64,{b64}")));
        }
    }
    Ok(Value::Object(out))
}

/// The effect picker's groups, `<effects>/library.json`, written only by the
/// webview (`src/state/effectLibrary.ts`). Null when the project has none.
#[tauri::command(async)]
pub fn effect_library_read(state: State<AppState>) -> Result<Value, String> {
    Ok(files::read_json_object(&state.session().effects_dir.join("library.json")).unwrap_or(Value::Null))
}

/// The agents' own picker groups, `<effects>/agent_groups.json` (written only by the
/// hub's `file_effects`; `wzrd_mcp/shelf_tools.py`). Null when there are none.
#[tauri::command(async)]
pub fn effect_agent_groups_read(state: State<AppState>) -> Result<Value, String> {
    Ok(files::read_json_object(&state.session().effects_dir.join("agent_groups.json")).unwrap_or(Value::Null))
}

/// Replace `<effects>/library.json` (atomic: tmp + rename). `scene_path`
/// names the project it was made in, so a late write after a project switch
/// is dropped instead of landing in the other show. Sync on purpose: the
/// last write must win (see the top of this file).
#[tauri::command]
pub fn effect_library_write(state: State<AppState>, scene_path: String, doc: Value) -> Result<(), String> {
    if !doc.is_object() {
        return Err("library doc must be a JSON object".into());
    }
    let session = state.session();
    if session.scene_path.to_string_lossy() != scene_path {
        return Err("project switched — library write dropped".into());
    }
    std::fs::create_dir_all(&session.effects_dir).map_err(|e| format!("{e}"))?;
    files::write_json_atomic(&session.effects_dir.join("library.json"), &doc)
}

#[tauri::command]
pub fn last_payload(state: State<AppState>, channel: String) -> Option<Value> {
    state.engine().ok()?.last_payload(&channel)
}

/// Place the native preview over a `<NativeSlot>` rect (CSS px,
/// viewport-relative) with what it should show, or hide it.
#[tauri::command]
pub fn preview_set_slot(
    app: tauri::AppHandle,
    state: State<AppState>,
    slot: crate::engine::PreviewSlot,
) -> Result<(), String> {
    let engine = state.engine().ok();
    state
        .windows
        .set_preview_slot(&app, engine.as_deref(), &slot)
        .map_err(|e| format!("{e:#}"))
}

/// `"underlay"` (HTML draws over the native preview; every room uses it)
/// or `"window"` (`WZRD_PREVIEW=window`: Perform only, JPEG elsewhere).
#[tauri::command]
pub fn preview_mode(state: State<AppState>) -> &'static str {
    state.windows.preview_mode()
}

/// The streaming telemetry channels the webview displays right now (the
/// full set — `preview`, `audio`, `transport`, `drivers`, `frame_stats`,
/// `perf`). The webview refcounts its consumers (`api/telemetryDemand.ts`)
/// and sends the union on every change; sticky channels + `log` always
/// flow. See `engine::ChannelDemand`.
#[tauri::command]
pub fn telemetry_demand(state: State<AppState>, channels: Vec<String>) {
    state.windows.telemetry_demand(channels);
}

/// Convenience for the front-end: read the project-local effects directory
/// into a list of names so the Monaco tab list doesn't need its own watcher.
#[tauri::command(async)]
pub fn list_effects(state: State<AppState>) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    let entries = std::fs::read_dir(&state.session().effects_dir).map_err(|e| format!("{e}"))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && p.join("shader.wgsl").exists() {
            if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                names.push(n.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}

#[tauri::command(async)]
pub fn read_effect(state: State<AppState>, name: String) -> Result<Value, String> {
    render_core::rpc::check_effect_name(&name).map_err(|e| format!("{e:#}"))?;
    let path = state.session().effects_dir.join(&name);
    let shader_path = path.join("shader.wgsl");
    let shader = std::fs::read_to_string(&shader_path)
        .map_err(|e| format!("reading shader.wgsl: {e}"))?;
    let descriptor = std::fs::read_to_string(path.join("descriptor.json")).ok();
    Ok(json!({
        "name": name,
        // Absolute, for "Copy for agent" (`src/ui/agentRef.ts`).
        "path": shader_path,
        "wgsl": shader,
        "descriptor": descriptor,
    }))
}

#[tauri::command(async)]
pub fn read_scene_file(state: State<AppState>) -> Result<String, String> {
    std::fs::read_to_string(&state.session().scene_path).map_err(|e| format!("{e}"))
}

#[tauri::command]
pub fn write_scene_file(state: State<AppState>, contents: String) -> Result<(), String> {
    files::write_atomic(&state.session().scene_path, contents)
}

/// `async`: one call per mask at hydrate — file reads (and a `pack.info`
/// round trip on a cold cache) stay off the main thread.
#[tauri::command]
pub async fn read_mask_png(state: State<'_, AppState>, mask_path: String) -> Result<String, String> {
    read_mask_png_in(&state, mask_path)
}

/// `read_mask_png` body — also the devport's entry.
pub fn read_mask_png_in(state: &AppState, mask_path: String) -> Result<String, String> {
    use std::path::PathBuf;
    // mask_path is relative to the pack directory. The pack dir is static
    // for the engine's lifetime, so resolve it once and cache it instead of
    // paying one RPC round trip per mask load.
    let session = state.session();
    let pack_dir = match session.pack_dir.get() {
        Some(p) => p.clone(),
        None => {
            // Not cached on failure, so a mask load during boot can retry.
            let p = session
                .engine
                .as_ref()
                .and_then(|e| e.request("pack.info", json!({}), DEFAULT_TIMEOUT).ok())
                .and_then(|v| v.get("pack_dir").and_then(Value::as_str).map(PathBuf::from))
                .ok_or_else(|| "pack.info unavailable — engine not ready".to_string())?;
            session.pack_dir.get_or_init(|| p).clone()
        }
    };
    let full = pack_dir.join(&mask_path);
    let bytes = std::fs::read(&full).map_err(|e| format!("reading {}: {e}", full.display()))?;
    use base64::Engine;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

// Looks (saved scenes in `<scene_dir>/looks/`) were removed with the one Show room
// (2026-11): their files stay on disk, untouched; nothing reads, copies or relinks them.
