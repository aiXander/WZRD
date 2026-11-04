//! JSON-RPC dispatch (§3.11).
//!
//! One logical method set, two consumers: the WS server thread routes
//! requests through `dispatch_inline` for synchronous, side-effect-free
//! methods (`wgsl.validate`, `pack.info`, `scene.getState`), and queues
//! state-mutating methods (`scene.load`, `effect.upsert`, `effect.remove`)
//! as `EngineCommand`s that the render thread drains at frame boundary in
//! `Core::poll_inbound`. Same method names, same params, same error shapes —
//! Phase 7's MCP wrapper proxies the same surface unchanged.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

use anyhow::{anyhow, Result};
use crossbeam_channel::Sender;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::core::Core;
use crate::drivers::{Masters, ParamOverrides, SliderBank};
use crate::pack::LoadedPack;
use crate::session;
use crate::telemetry::{Bus, ChangeLog};

/// §5.10 — who a design mutation came from. Declared **per connection**
/// (never per call — per-call tagging is forgettable and accident-spoofable):
/// Tauri direct dispatch passes `Ui`, WS connections default to `Agent` and
/// may re-declare via `hello {actor}`. Engine-internal mutations (file
/// watcher, autosave restore) are `System`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Actor {
    Ui,
    Agent,
    System,
}

impl Actor {
    pub fn as_str(&self) -> &'static str {
        match self {
            Actor::Ui => "ui",
            Actor::Agent => "agent",
            Actor::System => "system",
        }
    }

    pub fn parse(s: &str) -> Result<Self, RpcError> {
        match s {
            "ui" => Ok(Actor::Ui),
            "agent" => Ok(Actor::Agent),
            "system" => Ok(Actor::System),
            other => Err(RpcError::message(format!(
                "unknown actor {other:?} (\"ui\" | \"agent\" | \"system\")"
            ))),
        }
    }
}

/// Swappable current `pack.info` snapshot. Static for the engine's lifetime
/// *except* §5.13 `identity.setGroups`, which refreshes it so every client
/// (and the §5.10 MCP digest) reads the merged groups/labels immediately.
pub struct PackInfoCell {
    inner: RwLock<Arc<PackInfo>>,
}

impl PackInfoCell {
    pub fn new(info: PackInfo) -> Self {
        Self {
            inner: RwLock::new(Arc::new(info)),
        }
    }

    pub fn get(&self) -> Arc<PackInfo> {
        Arc::clone(&self.inner.read().expect("pack info lock"))
    }

    pub fn set(&self, info: PackInfo) {
        *self.inner.write().expect("pack info lock") = Arc::new(info);
    }
}

/// One queued mutation as it travels the command channel: the command
/// plus its enqueue stamp, so the render thread can report `rpc.queue`
/// latency (perf-monitor PM1) without touching any variant.
pub struct EngineCommand {
    pub cmd: Command,
    pub queued_at: std::time::Instant,
}

impl EngineCommand {
    pub fn new(cmd: Command) -> Self {
        Self {
            cmd,
            queued_at: std::time::Instant::now(),
        }
    }
}

/// A command that mutates engine state. Issued from the WS server thread;
/// processed on the render thread.
pub enum Command {
    /// Replace the current scene with the given JSON. Doesn't touch disk.
    /// §5.10: `base_rev` is a compare-and-swap guard — the engine rejects
    /// the apply when the design rev moved since the caller's read.
    SceneLoad {
        json: String,
        base_rev: Option<u64>,
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// Reload the scene from `scene_path` (same path the engine was started
    /// with). Useful when the UI saved to disk and wants an explicit
    /// reload trigger without waiting on the file watcher debounce.
    SceneReload {
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// Write `wgsl` to the user-effects directory under `name/shader.wgsl`,
    /// optionally write a `descriptor.json`, then re-scan the registry and
    /// re-apply the design scene so the new pipeline is probed — §5.10
    /// verdict-in-reply: the reply defers through the probe session and
    /// carries the verdict + thumbnail, exactly like `scene.load`.
    EffectUpsert {
        name: String,
        wgsl: String,
        descriptor: Option<Value>,
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// Remove a project-local effect directory and invalidate its pipeline.
    EffectRemove {
        name: String,
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// Rename a project-local effect's folder. Scenes still naming `from`
    /// keep building (the registry keeps the old definition until restart);
    /// the caller rewrites its layers.
    EffectRename {
        from: String,
        to: String,
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// Render one design layer alone (current params, no surface photo),
    /// crop to its regions and save `<effects>/<effect>/preview.jpg` — the
    /// effect library's thumbnail.
    EffectThumbnail {
        layer: String,
        width: Option<u32>,
        reply: Sender<Result<Value, String>>,
    },
    /// §5.13 — merge a delta into the pack's identity sidecar (groups +
    /// labels + edge fades), write it, refresh `pack.info`, re-resolve selectors.
    IdentitySet {
        groups: Option<BTreeMap<String, Option<Vec<String>>>>,
        labels: Option<BTreeMap<String, Option<String>>>,
        edge_fade: Option<BTreeMap<String, Option<f32>>>,
        group_edge_fade: Option<BTreeMap<String, Option<f32>>>,
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// §5.5 — describe one effect's inputs (or the whole catalog). Queued
    /// because the registry lives on the render thread.
    EffectDescribe {
        name: Option<String>,
        reply: Sender<Result<Value, String>>,
    },
    /// §5.3 — explicit session sidecar save (masters + knobs + calibration).
    SessionSave {
        reply: Sender<Result<Value, String>>,
    },
    /// §5.6 — crossfade the projector from the live composite to the design
    /// composite, then adopt design's plan into the live slot. `quantize`
    /// "bar" defers the ramp start to the next bar boundary; "now" starts
    /// immediately. Re-entrancy: a *pending* quantized promote is replaced
    /// by a newer one; while a fade is actively ramping, promote and pull
    /// are rejected.
    Promote {
        fade_ms: f32,
        quantize: crate::core::Quantize,
        reply: Sender<Result<Value, String>>,
    },
    /// §5.6 — hard-copy live's scene back into design (the explicit
    /// reverse of promote).
    Pull {
        actor: Actor,
        reply: Sender<Result<Value, String>>,
    },
    /// §5.6 — select which leg's composite the native preview samples.
    PreviewSource {
        source: crate::gpu::Leg,
        reply: Sender<Result<Value, String>>,
    },
    /// `preview.snapshot` — one-shot image of exactly what the native preview
    /// slot shows (its current `PreviewParams`). Replies once the readback
    /// is encoded, a few frames later.
    PreviewSnapshot {
        width: Option<u32>,
        reply: Sender<Result<Value, String>>,
    },
    /// `preview.file` — open (or with `None` close) the Studio monitor's
    /// file source (studio plan P1). Never touches a leg.
    PreviewFile {
        path: Option<String>,
        reply: Sender<Result<Value, String>>,
    },
    /// `overlay.set`: the image is decoded on the caller's thread, so a big one
    /// never stalls the projector.
    OverlaySet {
        patch: crate::overlay::OverlayPatch,
        image: Option<crate::overlay::OverlayImage>,
        reply: Sender<Result<Value, String>>,
    },
    /// `live.setParam` — rewire one scalar on the wall without a rebuild.
    LiveSetParam {
        layer: String,
        param: String,
        value: Value,
        reply: Sender<Result<Value, String>>,
    },
    /// `live.load` — the Live room's scene edit, straight onto the wall (no TAKE).
    LiveLoad {
        json: String,
        reply: Sender<Result<Value, String>>,
    },
    /// Live tempo / downbeat resync (`transport.set`). `leg: None` = both.
    Transport {
        bpm: Option<f32>,
        resync: bool,
        sync: bool,
        leg: Option<crate::gpu::Leg>,
        reply: Sender<Result<Value, String>>,
    },
    /// `clip.transport` — pause / resume / seek one layer's clip (runtime only).
    ClipTransport {
        leg: Option<crate::gpu::Leg>,
        layer: String,
        pause: Option<bool>,
        seek: Option<f64>,
        reply: Sender<Result<Value, String>>,
    },
    /// `layer.clearMemory` — wipe one layer's memory on a leg (shader-memory M1c).
    ClearMemory {
        leg: Option<crate::gpu::Leg>,
        layer: String,
        reply: Sender<Result<Value, String>>,
    },
    /// `feed.cue` — prepare a piece on a feed (`feeds.rs`). The reply waits for its
    /// shaders to compile off-thread.
    FeedCue {
        cue: crate::feeds::Cue,
        reply: Sender<Result<Value, String>>,
    },
    /// `feed.go` — swap in the cued piece, or clear the feed.
    FeedGo {
        go: crate::feeds::Go,
        reply: Sender<Result<Value, String>>,
    },
    /// `feed.get` — every feed's `{playing, cued, reading}`.
    FeedGet {
        reply: Sender<Result<Value, String>>,
    },
}

impl Command {
    /// The RPC method that queued this command — the perf spike report's
    /// "what ran in this frame" (static, so recording it never allocates).
    pub fn kind(&self) -> &'static str {
        match self {
            Command::SceneLoad { .. } => "scene.load",
            Command::SceneReload { .. } => "scene.reload",
            Command::EffectUpsert { .. } => "effect.upsert",
            Command::EffectRemove { .. } => "effect.remove",
            Command::EffectRename { .. } => "effect.rename",
            Command::EffectThumbnail { .. } => "effect.thumbnail",
            Command::IdentitySet { .. } => "identity.setGroups",
            Command::EffectDescribe { .. } => "effect.describe",
            Command::SessionSave { .. } => "session.save",
            Command::Promote { .. } => "promote",
            Command::Pull { .. } => "pull",
            Command::PreviewSource { .. } => "preview.setSource",
            Command::PreviewSnapshot { .. } => "preview.snapshot",
            Command::PreviewFile { .. } => "preview.file",
            Command::OverlaySet { .. } => "overlay.set",
            Command::LiveSetParam { .. } => "live.setParam",
            Command::LiveLoad { .. } => "live.load",
            Command::Transport { .. } => "transport.set",
            Command::ClipTransport { .. } => "clip.transport",
            Command::ClearMemory { .. } => "layer.clearMemory",
            Command::FeedCue { .. } => "feed.cue",
            Command::FeedGo { .. } => "feed.go",
            Command::FeedGet { .. } => "feed.get",
        }
    }
}

/// Bound bag of references used to answer the synchronous (read-only)
/// requests. Held by the WS server alongside the command channel.
#[derive(Clone)]
pub struct RpcContext {
    /// Current pack info snapshot. Static except §5.13 `identity.setGroups`,
    /// which swaps in a refreshed merge (see [`PackInfoCell`]).
    pub pack: Arc<PackInfoCell>,
    /// §5.10 — design rev counter + boot epoch + change ring, shared with
    /// the render thread (which records) and every read surface.
    pub changes: Arc<ChangeLog>,
    /// Most recent **design-leg** scene JSON (§5.6 blanket leg rule: reads
    /// follow design). Headless single-leg, this is the one live scene.
    pub scene_state: Arc<parking_lot_lite::SwapValue>,
    /// §5.6 — the **live-leg** scene JSON, served by
    /// `scene.getState { leg: "live" }` so `pull` is verifiable over RPC.
    /// Updated at boot and on every promote completion.
    pub live_scene_state: Arc<parking_lot_lite::SwapValue>,
    /// The scene file's directory — what C5 clip paths (`image.clip`)
    /// resolve against. Served on `scene.getState` so an authoring client
    /// can list the project's clips.
    pub scene_dir: PathBuf,
    pub effects_dir: Option<PathBuf>,
    pub bus: Bus,
    /// **Live-leg** `ui.slider` values. `param.set` writes here directly (no
    /// render-thread hop) — the render thread reads it on its next tick, so
    /// knob latency is bounded by one frame.
    pub sliders: Arc<SliderBank>,
    /// §5.4 **live-leg** masters — written inline by `master.set`, same
    /// latency contract as the slider bank.
    pub masters: Arc<Masters>,
    /// §5.5 **live-leg** per-layer scalar overrides — written inline by
    /// the `param.set {layer, param, value}` form.
    pub overrides: Arc<ParamOverrides>,
    /// §5.6 full-control-switch: the design leg's own control state. On
    /// single-leg (headless) runs these alias the live Arcs, so the `leg`
    /// param is a no-op there. `param.set`/`master.set` default to the
    /// design leg (blanket leg rule); the UI passes `leg` explicitly from
    /// the deck toggle.
    pub design_sliders: Arc<SliderBank>,
    pub design_masters: Arc<Masters>,
    pub design_overrides: Arc<ParamOverrides>,
    /// The piece playing on each feed: `param.set {feed, layer, param, value}`,
    /// inline like the tables above.
    pub feed_knobs: Arc<crate::feeds::FeedKnobs>,
    /// §5.4 crossfade-time master — the engine-wide default promote fade
    /// (seconds). Not per leg: `master.set {name:"crossfade"}` ignores `leg`.
    pub crossfade: Arc<crate::drivers::Crossfade>,
    /// The clip-fade master. Engine-wide: `master.set {name:"clipFade"|"clipFadeMode"}` ignores `leg`.
    pub clip_fade: Arc<crate::drivers::ClipFade>,
    /// §5.3 dirty stamp (epoch ms of last operator-state change; 0 = clean).
    /// The render thread debounces session sidecar writes on it.
    pub session_dirty: Arc<AtomicU64>,
    /// §5.6 probe thresholds A < B — written inline by
    /// `probe.setThresholds`, read by the render thread at probe verdicts,
    /// persisted in the session sidecar.
    pub probe_thresholds: Arc<crate::probe::ProbeThresholds>,
    /// §5.14 alignment layer. Written inline (a drag must not queue behind
    /// the render thread) and engine-wide: never per leg, never touched by
    /// `scene.load`, promote/pull or any authoring verb.
    pub alignment: Arc<crate::alignment::AlignmentState>,
    /// Perf-monitor PM1 — knob-write stamps (`knob→submit` latency), the
    /// spike trigger (`perf.setTrigger`) and the latest aggregate
    /// (`perf.snapshot`).
    pub perf: Arc<crate::perf::Shared>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PackInfo {
    pub pack_dir: String,
    pub width: u32,
    pub height: u32,
    pub regions: Vec<RegionInfo>,
    pub region_count: u32,
    pub groups: Vec<GroupInfo>,
    /// The pack carries `surface_lit`, so `PreviewParams::surface_lit` works.
    pub has_surface_lit: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionInfo {
    pub id: String,
    pub slice: u32,
    pub mask_path: String,
    pub label: Option<String>,
    pub bbox: Option<[i32; 4]>,
    /// Gig plan C4 — the padded box region clips are placed in (absent →
    /// clips use `bbox`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_box: Option<[i32; 4]>,
    pub centroid: Option<[f32; 2]>,
    pub z: i32,
    /// Edge fade as a fraction of `mean(width, height)`; 0 = hard.
    pub edge_fade: f32,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GroupInfo {
    pub id: String,
    pub members: Vec<String>,
    /// The box the group's clips are rendered for and placed in
    /// ([`LoadedPack::group_box`]).
    pub source_box: [i32; 4],
    /// Edge fade of the group's outline, same units; 0 = its members' own.
    pub edge_fade: f32,
}

impl PackInfo {
    pub fn from_pack(pack: &LoadedPack) -> Self {
        let regions = pack
            .manifest
            .regions
            .iter()
            .enumerate()
            .map(|(i, l)| RegionInfo {
                id: l.id.clone(),
                slice: i as u32,
                mask_path: l.mask.clone(),
                // §5.13 — identity-sidecar label override wins.
                label: pack.merged_label(i),
                bbox: l.bbox,
                source_box: l.source_box,
                centroid: l.centroid,
                z: l.z,
                edge_fade: pack.identity.edge_fade.get(&l.id).copied().unwrap_or(0.0),
            })
            .collect();
        let groups = pack
            .merged_groups
            .iter()
            .map(|g| GroupInfo {
                id: g.id.clone(),
                members: g.members.clone(),
                source_box: pack.group_box(&pack.group_to_slices[&g.id]),
                edge_fade: pack.identity.group_edge_fade.get(&g.id).copied().unwrap_or(0.0),
            })
            .collect();
        Self {
            pack_dir: pack.pack_dir.display().to_string(),
            width: pack.atlas_width,
            height: pack.atlas_height,
            regions,
            region_count: pack.region_count,
            groups,
            has_surface_lit: pack.manifest.surface_lit.is_some(),
        }
    }
}

/// §5.6 — the leg a control-surface write targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegSel {
    Live,
    Design,
}

impl LegSel {
    fn as_str(&self) -> &'static str {
        match self {
            LegSel::Live => "live",
            LegSel::Design => "design",
        }
    }
}

/// Default is design (blanket leg rule — agents/authoring never touch the
/// crowd by accident); the UI passes the deck toggle's leg explicitly.
/// Single-leg runs alias both legs to the same state, so this is a no-op
/// there.
fn parse_leg(leg: Option<&str>) -> Result<LegSel, RpcError> {
    match leg {
        None | Some("design") => Ok(LegSel::Design),
        Some("live") => Ok(LegSel::Live),
        Some(other) => Err(RpcError::message(format!(
            "unknown leg {other:?} (\"design\" | \"live\")"
        ))),
    }
}

/// Both legs' masters — the `masters` telemetry / `master.list` payload.
pub fn masters_state(ctx: &RpcContext) -> crate::telemetry::MastersState {
    crate::telemetry::MastersState {
        live: ctx.masters.snapshot(),
        design: ctx.design_masters.snapshot(),
        crossfade: ctx.crossfade.seconds(),
        clip_fade: ctx.clip_fade.seconds(),
        clip_fade_mode: ctx.clip_fade.mode(),
    }
}

/// Parsed JSON-RPC 2.0 request envelope.
#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

/// Route a request. For synchronous methods (read-only or strictly local
/// compute) return the result immediately; for mutation methods queue an
/// `EngineCommand` and block on its reply (the caller's WS thread blocks,
/// the render thread never blocks).
///
/// `actor` is the per-connection identity (§5.10): the WS server holds one
/// per connection (default `Agent`, re-declared by `hello`); the Tauri host
/// passes `Ui`. Queued design mutations carry it into the change ring.
pub fn dispatch(
    ctx: &RpcContext,
    cmd_tx: &Sender<EngineCommand>,
    req: &JsonRpcRequest,
    actor: &mut Actor,
) -> Result<Value, RpcError> {
    match req.method.as_str() {
        "pack.info" => {
            Ok(serde_json::to_value(ctx.pack.get().as_ref()).expect("pack info"))
        }

        // §5.10 — declare this connection's actor identity, once per
        // session. Returns the boot epoch + current design rev so a client
        // can seed its `since_rev` cursor in the same round-trip.
        "hello" => {
            #[derive(Deserialize)]
            struct Params {
                actor: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            *actor = Actor::parse(&p.actor)?;
            Ok(json!({
                "ok": true,
                "actor": actor.as_str(),
                "epoch": ctx.changes.epoch(),
                "rev": ctx.changes.rev(),
            }))
        }

        // §5.10 — change-ring backfill (sticky `changes` replay only carries
        // the last entry). `since_rev` from another epoch or older than the
        // ring's tail returns everything the ring holds with an explicit
        // note — never a silently-partial diff.
        "changes.list" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                since_rev: Option<u64>,
                epoch: Option<u64>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            Ok(ctx.changes.list_json(p.since_rev, p.epoch))
        }

        // §5.13 — identity sidecar delta: groups + labels. Queued (mutates
        // the pack + selector maps owned by the render thread).
        "identity.setGroups" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                groups: Option<BTreeMap<String, Option<Vec<String>>>>,
                labels: Option<BTreeMap<String, Option<String>>>,
                edge_fade: Option<BTreeMap<String, Option<f32>>>,
                group_edge_fade: Option<BTreeMap<String, Option<f32>>>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            if p.groups.is_none() && p.labels.is_none() && p.edge_fade.is_none() && p.group_edge_fade.is_none() {
                return Err(RpcError::message(
                    "identity.setGroups takes { groups?: { id: [regionIds] | null }, \
                     labels?: { regionId: label | null }, edge_fade?: { regionId: fraction | null }, \
                     group_edge_fade?: { groupId: fraction | null } } — provide at least one",
                ));
            }
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::IdentitySet {
                    groups: p.groups,
                    labels: p.labels,
                    edge_fade: p.edge_fade,
                    group_edge_fade: p.group_edge_fade,
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "scene.getState" => {
            // §5.6 blanket leg rule: reads follow design by default; the
            // optional `leg` param makes `pull` verifiable over RPC.
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                leg: Option<String>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            let state = match p.leg.as_deref() {
                None | Some("design") => &ctx.scene_state,
                Some("live") => &ctx.live_scene_state,
                Some(other) => {
                    return Err(RpcError::message(format!(
                        "unknown leg {other:?} (\"design\" | \"live\")"
                    )))
                }
            };
            let raw = state
                .get()
                .ok_or_else(|| RpcError::message("no scene loaded"))?;
            // §5.10 — the read carries the design rev so a read-modify-write
            // caller can pass it back as `scene.load`'s `base_rev` CAS guard.
            Ok(json!({
                "json": raw,
                "leg": p.leg.unwrap_or_else(|| "design".into()),
                "scene_dir": ctx.scene_dir.display().to_string(),
                "epoch": ctx.changes.epoch(),
                "rev": ctx.changes.rev(),
            }))
        }

        // §5.6 probe thresholds — inline like the masters (venue state,
        // written from the GUI, persisted in the session sidecar).
        "probe.getThresholds" => {
            Ok(serde_json::to_value(ctx.probe_thresholds.snapshot()).expect("thresholds"))
        }

        "probe.setThresholds" => {
            #[derive(Deserialize)]
            struct Params {
                a_ms: f32,
                b_ms: f32,
                limit_ms: Option<f32>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            ctx.probe_thresholds
                .set(p.a_ms, p.b_ms, p.limit_ms.unwrap_or(ctx.probe_thresholds.limit_ms()))
                .map_err(|e| RpcError::message(format!("{e:#}")))?;
            session::touch(&ctx.session_dirty);
            Ok(serde_json::to_value(ctx.probe_thresholds.snapshot()).expect("thresholds"))
        }

        // §5.6 two-deck verbs — queued: they mutate render-thread state and
        // the re-entrancy rules (pending replaced / mid-ramp rejected) must
        // be evaluated on the thread that owns the fade.
        "promote" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                fade_ms: Option<f32>,
                quantize: Option<String>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            // Default to the §5.4 crossfade-time master when the caller omits
            // an explicit fade (headless/MCP promotes, and the UI once it
            // hands the slider off to the master).
            let fade_ms = p.fade_ms.unwrap_or_else(|| ctx.crossfade.ms());
            if !fade_ms.is_finite() || fade_ms < 0.0 {
                return Err(RpcError::message("fade_ms must be finite and >= 0"));
            }
            let quantize = match p.quantize.as_deref() {
                None | Some("bar") => crate::core::Quantize::Bar,
                Some("now") => crate::core::Quantize::Now,
                Some(other) => {
                    return Err(RpcError::message(format!(
                        "unknown quantize {other:?} (\"bar\" | \"now\")"
                    )))
                }
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::Promote {
                    fade_ms,
                    quantize,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "pull" => {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::Pull {
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "transport.set" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                bpm: Option<f32>,
                resync: bool,
                sync: bool,
                leg: Option<String>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            let leg = match p.leg.as_deref() {
                None | Some("both") => None,
                Some("live") => Some(crate::gpu::Leg::Live),
                Some("design") => Some(crate::gpu::Leg::Design),
                Some(other) => {
                    return Err(RpcError::message(format!(
                        "unknown leg {other:?} (\"live\" | \"design\" | \"both\")"
                    )))
                }
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::Transport {
                    bpm: p.bpm,
                    resync: p.resync,
                    sync: p.sync,
                    leg,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // shader-memory M1c: the operator's Clear, runtime only (no scene write, no rev).
        "layer.clearMemory" => {
            #[derive(Deserialize)]
            struct Params {
                layer: String,
                #[serde(default)]
                leg: Option<String>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let leg = match p.leg.as_deref() {
                None | Some("live") => None,
                Some("design") => Some(crate::gpu::Leg::Design),
                Some(other) => return Err(RpcError::message(format!("unknown leg {other:?} (\"live\" | \"design\")"))),
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::ClearMemory { leg, layer: p.layer, reply: reply_tx }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // Runtime clip pause / seek: the playheads live on the leg plans.
        "clip.transport" => {
            #[derive(Deserialize)]
            struct Params {
                layer: String,
                #[serde(default)]
                leg: Option<String>,
                #[serde(default)]
                pause: Option<bool>,
                #[serde(default)]
                seek: Option<f64>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let leg = match p.leg.as_deref() {
                None | Some("live") => None,
                Some("design") => Some(crate::gpu::Leg::Design),
                Some(other) => return Err(RpcError::message(format!("unknown leg {other:?} (\"live\" | \"design\")"))),
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::ClipTransport {
                    leg,
                    layer: p.layer,
                    pause: p.pause,
                    seek: p.seek,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // Feeds (`feeds.rs`): queued, since both plans and the swap belong to the
        // render thread.
        "feed.cue" | "feed.go" | "feed.get" => {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            let parse = |e: serde_json::Error| RpcError::message(format!("params: {e}"));
            let cmd = match req.method.as_str() {
                "feed.cue" => Command::FeedCue {
                    cue: serde_json::from_value(req.params.clone()).map_err(parse)?,
                    reply: reply_tx,
                },
                "feed.go" => Command::FeedGo {
                    go: serde_json::from_value(req.params.clone()).map_err(parse)?,
                    reply: reply_tx,
                },
                _ => Command::FeedGet { reply: reply_tx },
            };
            cmd_tx
                .send(EngineCommand::new(cmd))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "live.setParam" => {
            #[derive(Deserialize)]
            struct Params {
                layer: String,
                param: String,
                value: Value,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            if p.value.is_null() {
                return Err(RpcError::message("live.setParam: value is a number or a driver object"));
            }
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::LiveSetParam {
                    layer: p.layer,
                    param: p.param,
                    value: p.value,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "live.load" => {
            #[derive(Deserialize)]
            struct Params {
                json: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::LiveLoad { json: p.json, reply: reply_tx }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "preview.setSource" => {
            #[derive(Deserialize)]
            struct Params {
                source: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let source = match p.source.as_str() {
                "live" => crate::gpu::Leg::Live,
                "design" => crate::gpu::Leg::Design,
                other => {
                    return Err(RpcError::message(format!(
                        "unknown preview source {other:?} (\"live\" | \"design\")"
                    )))
                }
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::PreviewSource {
                    source,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // What the native preview slot shows right now, as an image — the
        // agent's way to verify the underlay (program view, photo blend…),
        // which no webview screenshot can see. Errors when no slot is
        // visible rather than returning a blank image.
        "preview.snapshot" => {
            #[derive(Deserialize, Default)]
            struct Params {
                width: Option<u32>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::PreviewSnapshot {
                    width: p.width,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // Studio monitor (studio plan P1): one HAP clip / still outside any
        // scene, shown by a slot whose params set `file`. `path: null`
        // closes it (its decode thread exits).
        "preview.file" => {
            #[derive(Deserialize)]
            struct Params {
                path: Option<String>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::PreviewFile {
                    path: p.path,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // An image over everything in the final pass. Runtime-only and engine-wide:
        // no scene load or TAKE touches it.
        "overlay.set" => {
            let patch: crate::overlay::OverlayPatch = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let image = patch
                .image
                .as_deref()
                .map(|path| crate::overlay::load_image(path, &ctx.scene_dir))
                .transpose()
                .map_err(RpcError::message)?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::OverlaySet { patch, image, reply: reply_tx }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        // §5.14 alignment layer — all inline: a corner drag must not queue
        // behind the render thread, and none of these rebuild a plan. No
        // `base_rev` CAS either: unlike the scene this has one human editor at
        // a time and last-write-wins is the right semantics for a drag.
        "alignment.get" => Ok(ctx.alignment.to_json()),

        "alignment.set" => {
            let patch: crate::alignment::AlignmentPatch = if req.params.is_null() {
                Default::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            // Rejections are prescriptive and the previous alignment keeps
            // rendering — swap-on-success, like every other mutation here.
            let _ = ctx.alignment.apply_patch(patch).map_err(RpcError::message)?;
            let payload = ctx.alignment.to_json();
            ctx.bus.emit_alignment(payload.clone());
            Ok(payload)
        }

        "alignment.reset" => {
            ctx.alignment.reset();
            let payload = ctx.alignment.to_json();
            ctx.bus.emit_alignment(payload.clone());
            Ok(payload)
        }

        // §3.6 — swap the composite for a generated pattern *in source space*,
        // so it warps with the content and reveals misalignment against
        // physical edges. Runtime-only: never persisted, so a restart can't
        // leave a grid on the wall.
        "alignment.setTestPattern" => {
            #[derive(Deserialize)]
            struct Params {
                pattern: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let pattern = crate::alignment::TestPattern::parse(&p.pattern).ok_or_else(|| {
                RpcError::message(format!(
                    "unknown test pattern {:?} (\"none\" | \"grid\" | \"border\" | \"corners\" | \"white\")",
                    p.pattern
                ))
            })?;
            ctx.alignment.set_test_pattern(pattern);
            // The pattern lives in the final-pass uniform, which is rewritten
            // every presented frame — no rebake needed.
            let payload = ctx.alignment.to_json();
            ctx.bus.emit_alignment(payload.clone());
            Ok(payload)
        }

        "wgsl.validate" => {
            #[derive(Deserialize)]
            struct Params {
                source: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let diagnostics = validate_wgsl(&p.source);
            Ok(serde_json::to_value(diagnostics).expect("diagnostics"))
        }

        // Perf-monitor PM1 — the latest 2 Hz `perf` aggregate (same object
        // the channel carries) and the spike-capture trigger. Inline: both
        // are plain shared reads/writes, never a render-thread hop.
        "perf.snapshot" => ctx.perf.snapshot().map_err(RpcError::message),

        "perf.setTrigger" => {
            #[derive(Deserialize)]
            struct Params {
                ms: f32,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let ms = ctx.perf.set_trigger_ms(p.ms).map_err(RpcError::message)?;
            Ok(json!({ "ok": true, "trigger_ms": ms }))
        }

        "telemetry.channels" => {
            Ok(json!({ "channels": crate::telemetry::ALL_CHANNELS }))
        }

        // Live tuning surface (§4 of the design spec — "tune by feel, not by
        // re-prompting"). Two addressing forms, both zero-rebuild:
        //   { name, value }            → named ui.slider (scene-authored
        //                                shared knob, SliderBank)
        //   { layer, param, value }  → §5.5 override of any scalar param
        //                                on a layer — const or driver
        //                                output alike; value: null clears.
        // §5.6 full-control-switch: each leg owns its knobs. Optional
        // `leg: "design"` (default) | "live" picks the target; the UI passes
        // it from the deck toggle. Both forms mark the §5.3 session sidecar
        // dirty so tuning survives a restart.
        "param.set" => {
            #[derive(Deserialize)]
            struct Params {
                #[serde(default)]
                name: Option<String>,
                #[serde(default)]
                layer: Option<String>,
                #[serde(default)]
                param: Option<String>,
                #[serde(default)]
                value: Option<f32>,
                #[serde(default)]
                leg: Option<String>,
                #[serde(default)]
                feed: Option<String>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            if let Some(v) = p.value {
                if !v.is_finite() {
                    return Err(RpcError::message("value must be finite"));
                }
            }
            // A layer inside the piece playing on a feed (`feeds.rs`): no leg, and
            // nothing for the session sidecar, because it ends with the piece.
            if let Some(feed) = p.feed {
                let (None, Some(layer), Some(param)) = (p.name, p.layer, p.param) else {
                    return Err(RpcError::message("param.set with `feed` takes { feed, layer, param, value }"));
                };
                ctx.feed_knobs.set(&feed, &layer, &param, p.value).map_err(RpcError::message)?;
                ctx.perf.knob_written();
                return Ok(json!({ "ok": true, "feed": feed, "layer": layer, "param": param, "value": p.value }));
            }
            let leg = parse_leg(p.leg.as_deref())?;
            let (sliders, overrides) = match leg {
                LegSel::Live => (&ctx.sliders, &ctx.overrides),
                LegSel::Design => (&ctx.design_sliders, &ctx.design_overrides),
            };
            match (p.name, p.layer, p.param) {
                (Some(name), None, None) => {
                    let value = p.value.ok_or_else(|| {
                        RpcError::message("slider form requires `value`")
                    })?;
                    sliders.set(&name, value);
                    ctx.perf.knob_written();
                    session::touch(&ctx.session_dirty);
                    Ok(json!({ "ok": true, "name": name, "value": value, "leg": leg.as_str() }))
                }
                (None, Some(layer), Some(param)) => {
                    match p.value {
                        Some(v) => overrides.set(&layer, &param, v),
                        None => {
                            overrides.clear(&layer, &param);
                        }
                    }
                    ctx.perf.knob_written();
                    session::touch(&ctx.session_dirty);
                    Ok(json!({
                        "ok": true,
                        "layer": layer,
                        "param": param,
                        "value": p.value,
                        "leg": leg.as_str(),
                    }))
                }
                _ => Err(RpcError::message(
                    "param.set takes either { name, value } or { layer, param, value } \
                     (value: null clears an override; optional leg: \"design\" | \"live\"), \
                     or { feed, layer, param, value } for a layer inside a playing piece",
                )),
            }
        }

        "param.list" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                leg: Option<String>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            let leg = parse_leg(p.leg.as_deref())?;
            let (bank, table) = match leg {
                LegSel::Live => (&ctx.sliders, &ctx.overrides),
                LegSel::Design => (&ctx.design_sliders, &ctx.design_overrides),
            };
            let sliders: serde_json::Map<String, Value> = bank
                .snapshot()
                .into_iter()
                .map(|(k, v)| (k, json!(v)))
                .collect();
            let mut overrides = serde_json::Map::new();
            for (layer, param, value) in table.snapshot() {
                overrides
                    .entry(layer)
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .expect("override entry is object")
                    .insert(param, json!(value));
            }
            Ok(json!({ "sliders": sliders, "overrides": overrides, "leg": leg.as_str() }))
        }

        // §5.4 masters — operator-owned globals, deliberately not reachable
        // through scene.json. Inline write, one-frame latency, sticky
        // `masters` telemetry so every client converges on the same values.
        // §5.6: per-leg (`leg` optional, design default); the telemetry
        // payload carries both legs.
        "master.set" => {
            #[derive(Deserialize)]
            struct Params {
                name: String,
                value: f32,
                #[serde(default)]
                leg: Option<String>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            if !p.value.is_finite() {
                return Err(RpcError::message("value must be finite"));
            }
            // §5.4 crossfade-time master is engine-wide, not per leg — a
            // promote is one global action. `leg` is ignored for it.
            if p.name == "crossfade" {
                let stored = ctx.crossfade.set(p.value);
                session::touch(&ctx.session_dirty);
                ctx.bus.emit_masters(masters_state(ctx));
                return Ok(json!({ "ok": true, "name": p.name, "value": stored }));
            }
            // The clip-fade master is engine-wide too.
            if p.name == "clipFade" || p.name == "clipFadeMode" {
                let stored = if p.name == "clipFade" {
                    ctx.clip_fade.set_seconds(p.value)
                } else {
                    ctx.clip_fade.set_mode(p.value as u32) as f32
                };
                session::touch(&ctx.session_dirty);
                ctx.bus.emit_masters(masters_state(ctx));
                return Ok(json!({ "ok": true, "name": p.name, "value": stored }));
            }
            let leg = parse_leg(p.leg.as_deref())?;
            let masters = match leg {
                LegSel::Live => &ctx.masters,
                LegSel::Design => &ctx.design_masters,
            };
            let stored = masters
                .set(&p.name, p.value)
                .map_err(|e| RpcError::message(format!("{e:#}")))?;
            ctx.perf.knob_written();
            session::touch(&ctx.session_dirty);
            ctx.bus.emit_masters(masters_state(ctx));
            Ok(json!({ "ok": true, "name": p.name, "value": stored, "leg": leg.as_str() }))
        }

        "master.list" => {
            Ok(serde_json::to_value(masters_state(ctx)).expect("masters"))
        }

        "scene.load" => {
            #[derive(Deserialize)]
            struct Params {
                json: String,
                #[serde(default)]
                base_rev: Option<u64>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::SceneLoad {
                    json: p.json,
                    base_rev: p.base_rev,
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "scene.reload" => {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::SceneReload {
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "effect.upsert" => {
            #[derive(Deserialize)]
            struct Params {
                name: String,
                wgsl: String,
                #[serde(default)]
                descriptor: Option<Value>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::EffectUpsert {
                    name: p.name,
                    wgsl: p.wgsl,
                    descriptor: p.descriptor,
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "effect.describe" => {
            #[derive(Deserialize, Default)]
            #[serde(default)]
            struct Params {
                name: Option<String>,
            }
            let p: Params = if req.params.is_null() {
                Params::default()
            } else {
                serde_json::from_value(req.params.clone())
                    .map_err(|e| RpcError::message(format!("params: {e}")))?
            };
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::EffectDescribe {
                    name: p.name,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "session.save" => {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::SessionSave { reply: reply_tx }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "effect.remove" => {
            #[derive(Deserialize)]
            struct Params {
                name: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::EffectRemove {
                    name: p.name,
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "effect.rename" => {
            #[derive(Deserialize)]
            struct Params {
                from: String,
                to: String,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::EffectRename {
                    from: p.from,
                    to: p.to,
                    actor: *actor,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        "effect.thumbnail" => {
            #[derive(Deserialize)]
            struct Params {
                layer: String,
                #[serde(default)]
                width: Option<u32>,
            }
            let p: Params = serde_json::from_value(req.params.clone())
                .map_err(|e| RpcError::message(format!("params: {e}")))?;
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            cmd_tx
                .send(EngineCommand::new(Command::EffectThumbnail {
                    layer: p.layer,
                    width: p.width,
                    reply: reply_tx,
                }))
                .map_err(|_| RpcError::message("engine command channel closed"))?;
            reply_rx
                .recv()
                .map_err(|_| RpcError::message("engine reply channel closed"))?
                .map_err(RpcError::message)
        }

        other => Err(RpcError {
            code: -32601,
            message: format!("method not found: {other}"),
            data: None,
        }),
    }
}

/// Process an [`EngineCommand`] on the render thread. Sends the reply via
/// the embedded channel so the WS worker can unblock.
pub fn handle(core: &mut Core, cmd: EngineCommand) {
    match cmd.cmd {
        Command::SceneLoad {
            json,
            base_rev,
            actor,
            reply,
        } => {
            // §5.6 — authoring targets the design leg; the reply may be
            // deferred through a probe session (new pipelines are probed
            // before they may enter design). §5.10: base_rev CAS first.
            core.scene_load_rpc(json, base_rev, actor, reply);
        }
        Command::SceneReload { actor, reply } => {
            match std::fs::read_to_string(core.scene_path()) {
                Ok(raw) => core.scene_load_rpc(raw, None, actor, reply),
                Err(e) => {
                    let _ = reply.send(Err(format!("read scene file: {e}")));
                }
            }
        }
        Command::EffectUpsert {
            name,
            wgsl,
            descriptor,
            actor,
            reply,
        } => {
            // §5.10 verdict-in-reply: naga-validate before anything touches
            // disk — a broken shader comes back as prescriptive diagnostics
            // in this reply, never as a watcher-side log line.
            let (diags, parsed) = validate_and_parse(&wgsl);
            if !diags.ok {
                let lines: Vec<String> = diags
                    .diagnostics
                    .iter()
                    .map(|d| format!("line {}:{}: {}", d.line, d.column, d.message))
                    .collect();
                let _ = reply.send(Err(format!(
                    "WGSL rejected for effect {name:?} — {}",
                    lines.join("; ")
                )));
                return;
            }
            // shader-memory K13: a bad `"memory"` block (over K7's budget, on an effect
            // without `update`) is refused here too: on disk it would only log.
            if let Some(desc) = descriptor.as_ref() {
                let has_update = crate::effects::check_memory(&wgsl).unwrap_or(false);
                if let Err(e) = crate::effects::MemoryShape::parse(desc.get("memory"), has_update) {
                    let _ = reply.send(Err(format!("descriptor rejected for effect {name:?} — {e:#}")));
                    return;
                }
            }
            match write_effect(core, &name, &wgsl, descriptor.as_ref()) {
                Ok(()) => {
                    // shader-memory P0: the rescan below loads this body with the
                    // parse just made, so the edit is parsed once.
                    if let Some(parsed) = parsed {
                        core.prime_effect_source(parsed);
                    }
                    // Registry rescan here records the new mtimes, so the
                    // watcher's echo of our own write rescans to an empty
                    // change set (§3.5-style self-write dedupe). The design
                    // re-apply routes the new pipeline through the §2.6
                    // probe and defers `reply` until the verdict is in.
                    core.after_effect_upsert(&name, actor, reply);
                }
                Err(e) => {
                    let _ = reply.send(Err(format!("{e:#}")));
                }
            }
        }
        Command::EffectRemove { name, actor, reply } => {
            match remove_effect(core, &name) {
                Ok(()) => {
                    core.after_effect_remove(&name, actor, reply);
                }
                Err(e) => {
                    let _ = reply.send(Err(format!("{e:#}")));
                }
            }
        }
        Command::EffectRename { from, to, actor, reply } => {
            match rename_effect(core, &from, &to) {
                Ok(()) => core.after_effect_rename(&from, &to, actor, reply),
                Err(e) => {
                    let _ = reply.send(Err(format!("{e:#}")));
                }
            }
        }
        Command::EffectThumbnail { layer, width, reply } => {
            let _ = reply.send(core.cmd_effect_thumbnail(&layer, width).map_err(|e| format!("{e:#}")));
        }
        Command::IdentitySet {
            groups,
            labels,
            edge_fade,
            group_edge_fade,
            actor,
            reply,
        } => {
            let _ = reply.send(core.cmd_identity_set(groups, labels, edge_fade, group_edge_fade, actor));
        }
        Command::EffectDescribe { name, reply } => {
            let res = core
                .describe_effects(name.as_deref())
                .map_err(|e| format!("{e:#}"));
            let _ = reply.send(res);
        }
        Command::SessionSave { reply } => {
            let res = core
                .save_session()
                .map(|path| json!({ "ok": true, "path": path.display().to_string() }))
                .map_err(|e| format!("{e:#}"));
            let _ = reply.send(res);
        }
        Command::Promote {
            fade_ms,
            quantize,
            reply,
        } => {
            let _ = reply.send(core.cmd_promote(fade_ms, quantize));
        }
        Command::Pull { actor, reply } => {
            let _ = reply.send(core.cmd_pull(actor));
        }
        Command::PreviewSource { source, reply } => {
            let _ = reply.send(core.cmd_preview_source(source));
        }
        Command::PreviewSnapshot { width, reply } => {
            core.cmd_preview_snapshot(width, reply);
        }
        Command::PreviewFile { path, reply } => {
            let _ = reply.send(core.cmd_preview_file(path));
        }
        Command::OverlaySet { patch, image, reply } => {
            let _ = reply.send(core.cmd_overlay_set(patch, image));
        }
        Command::LiveSetParam { layer, param, value, reply } => {
            let _ = reply.send(core.cmd_live_set_param(&layer, &param, value));
        }
        Command::LiveLoad { json, reply } => {
            let _ = reply.send(core.cmd_live_load(json));
        }
        Command::Transport {
            bpm,
            resync,
            sync,
            leg,
            reply,
        } => {
            let _ = reply.send(core.cmd_transport(bpm, resync, sync, leg));
        }
        Command::ClipTransport { leg, layer, pause, seek, reply } => {
            let _ = reply.send(core.cmd_clip_transport(leg, &layer, pause, seek));
        }
        Command::ClearMemory { leg, layer, reply } => {
            let _ = reply.send(core.cmd_clear_memory(leg, &layer));
        }
        Command::FeedCue { cue, reply } => core.cmd_feed_cue(cue, reply),
        Command::FeedGo { go, reply } => {
            let _ = reply.send(core.cmd_feed_go(go));
        }
        Command::FeedGet { reply } => {
            let _ = reply.send(Ok(core.cmd_feed_get()));
        }
    }
}

fn write_effect(core: &mut Core, name: &str, wgsl: &str, descriptor: Option<&Value>) -> Result<()> {
    let dir = core
        .effects_dir()
        .ok_or_else(|| anyhow!("no effects directory bound — re-run with --effects"))?
        .to_path_buf();
    let effect_dir = dir.join(name);
    std::fs::create_dir_all(&effect_dir)?;
    std::fs::write(effect_dir.join("shader.wgsl"), wgsl)?;
    if let Some(desc) = descriptor {
        std::fs::write(
            effect_dir.join("descriptor.json"),
            serde_json::to_vec_pretty(desc)?,
        )?;
    }
    Ok(())
}

fn remove_effect(core: &mut Core, name: &str) -> Result<()> {
    check_effect_name(name)?;
    let dir = core
        .effects_dir()
        .ok_or_else(|| anyhow!("no effects directory bound — re-run with --effects"))?
        .to_path_buf();
    let effect_dir = dir.join(name);
    if effect_dir.exists() {
        std::fs::remove_dir_all(&effect_dir)?;
    }
    Ok(())
}

/// A project effect name doubles as its folder name and the identifier a
/// scene uses: letters, digits, `_` and `-` only, so it can't escape the
/// effects directory.
fn check_effect_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if ok {
        Ok(())
    } else {
        Err(anyhow!("invalid effect name {name:?} — use letters, digits, _ or -"))
    }
}

fn rename_effect(core: &mut Core, from: &str, to: &str) -> Result<()> {
    check_effect_name(from)?;
    check_effect_name(to)?;
    let dir = core
        .effects_dir()
        .ok_or_else(|| anyhow!("no effects directory bound — re-run with --effects"))?
        .to_path_buf();
    let src = dir.join(from);
    let dst = dir.join(to);
    if !src.join("shader.wgsl").is_file() {
        return Err(anyhow!("no project effect {from:?}"));
    }
    // Case-only renames are the same folder on a case-insensitive disk.
    let same_folder = from.eq_ignore_ascii_case(to);
    if !same_folder && (dst.exists() || core.effect_listed(to)) {
        return Err(anyhow!("an effect named {to:?} already exists"));
    }
    std::fs::rename(&src, &dst)?;
    Ok(())
}

// ---------- WGSL diagnostics ----------

#[derive(Debug, Clone, serde::Serialize)]
pub struct WgslDiagnostic {
    pub severity: String, // "error" | "warning"
    pub line: u32,
    pub column: u32,
    pub end_line: u32,
    pub end_column: u32,
    pub message: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct WgslDiagnostics {
    pub ok: bool,
    pub diagnostics: Vec<WgslDiagnostic>,
}

/// Compose the user's body with the engine prelude + main entry, then run
/// the result through `naga`. Diagnostics are returned in *user-source*
/// line/column space (offset back by the prelude length) so Monaco markers
/// point at the right line in the user's editor.
pub fn validate_wgsl(body: &str) -> WgslDiagnostics {
    validate_and_parse(body).0
}

/// [`validate_wgsl`], keeping the parse when it passes (shader-memory P0): the
/// upsert hands it to the registry, so the loader and both compiles share it.
pub fn validate_and_parse(body: &str) -> (WgslDiagnostics, Option<std::sync::Arc<crate::gpu::EffectSource>>) {
    match crate::gpu::parse_effect(body) {
        // shader-memory K3: a memory reader without its writer, or an `update` of the
        // wrong shape, is refused here too, before anything touches disk (and K12's
        // slots: `slot` / `slots_age` without `tick`, a misshapen `tick`); so is a
        // `prepare` that isn't a pure function of the wall (P1, on this one parse).
        Ok(parsed) => {
            let source = crate::gpu::EffectSource::with_parse(body, parsed);
            let checked = crate::effects::check_memory(body)
                .and_then(|_| crate::effects::check_slots(body))
                .and_then(|_| crate::effects::check_prepare(&source));
            match checked {
                Ok(_) => (
                    WgslDiagnostics { ok: true, diagnostics: Vec::new() },
                    Some(source),
                ),
                Err(e) => (
                    WgslDiagnostics {
                        ok: false,
                        diagnostics: vec![WgslDiagnostic {
                            severity: "error".into(),
                            line: 1,
                            column: 1,
                            end_line: 1,
                            end_column: 1,
                            message: format!("{e:#}"),
                        }],
                    },
                    None,
                ),
            }
        }
        Err((e, composed)) => {
            let diag = parse_error_to_diag(&e, &composed, crate::gpu::prelude_newlines());
            (WgslDiagnostics { ok: false, diagnostics: vec![diag] }, None)
        }
    }
}

fn parse_error_to_diag(
    e: &naga::front::wgsl::ParseError,
    composed: &str,
    prelude_lines: u32,
) -> WgslDiagnostic {
    let labels: Vec<_> = e.labels().collect();
    if let Some((span, _msg)) = labels.first() {
        let loc = span.location(composed);
        // The +1 accounts for the '\n' we add between prelude and body.
        let line_in_user = loc.line_number.saturating_sub(prelude_lines + 1);
        let col = loc.line_position;
        return WgslDiagnostic {
            severity: "error".into(),
            line: line_in_user.max(1),
            column: col,
            end_line: line_in_user.max(1),
            end_column: col + 1,
            message: e.message().to_string(),
        };
    }
    WgslDiagnostic {
        severity: "error".into(),
        line: 1,
        column: 1,
        end_line: 1,
        end_column: 2,
        message: e.message().to_string(),
    }
}

// ---------- error type ----------

#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub fn message(msg: impl Into<String>) -> Self {
        Self {
            code: -32000,
            message: msg.into(),
            data: None,
        }
    }

    pub fn to_json(&self, id: &Value) -> Value {
        let mut err = json!({
            "code": self.code,
            "message": self.message,
        });
        if let Some(data) = &self.data {
            err["data"] = data.clone();
        }
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": err,
        })
    }
}

// Small lockless current-value holder so the WS thread can read the latest
// scene JSON without grabbing a mutex shared with the render thread.
pub mod parking_lot_lite {
    use std::sync::{Arc, RwLock};

    #[derive(Default)]
    pub struct SwapValue {
        inner: RwLock<Option<Arc<String>>>,
    }

    impl SwapValue {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn set(&self, v: String) {
            *self.inner.write().expect("swap value lock") = Some(Arc::new(v));
        }
        pub fn get(&self) -> Option<String> {
            self.inner
                .read()
                .expect("swap value lock")
                .as_ref()
                .map(|s| (**s).clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wire shape the hub and the UI build against: every group carries its
    /// box, tags are gone (folded into groups), an empty group isn't served.
    #[test]
    fn pack_info_serves_groups_with_their_box_and_no_region_tags() {
        let (dir, mut pack) = crate::pack::tests::fixture_pack(
            "info",
            json!({
                "version": 1, "projector_resolution": [1376, 768],
                "regions": [
                    { "id": "a", "mask": "a.png", "tags": ["t"], "bbox": [100, 100, 200, 200], "centroid": [150, 150] },
                    { "id": "b", "mask": "b.png", "tags": ["gone"], "bbox": [200, 100, 300, 200], "centroid": [250, 150] }
                ],
                "groups": [{ "id": "t", "members": ["b"] }]
            }),
        );
        std::fs::remove_dir_all(dir).ok();
        let removal = BTreeMap::from([("gone".to_string(), None)]);
        pack.apply_identity_delta(Some(removal), None).unwrap();

        let info = serde_json::to_value(PackInfo::from_pack(&pack)).unwrap();
        assert_eq!(
            info["groups"],
            json!([{ "id": "t", "members": ["b", "a"], "source_box": [100, 94, 300, 206], "edge_fade": 0.0 }])
        );
        assert!(info["regions"][0].get("tags").is_none());
        assert_eq!(info["regions"][0]["id"], "a");
    }
}
