//! Driver bus (§3.7) — anything that produces a per-frame value lives here.
//!
//! Drivers are values, not callbacks: the runtime ticks them once per frame
//! and substitutes the result into the consuming effect's params. v1 ships
//! only scalar-valued (`f32`) drivers — enough to cover the audio-reactive
//! tree scene from §1.2. `Event`-typed drivers (raw onsets, MIDI noteOn) are
//! consumed as decaying envelopes by `audio.onset`; full discrete-event
//! plumbing waits for Phase 6+ cue editing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clip_envelope::ClipFeature;
use crate::osc::{AudioBand, AudioFeatures};

/// Live values for `ui.slider` drivers, keyed by slider name. Written by the
/// IPC layer (`param.set`, handled inline on the WS thread — no render-thread
/// hop, so knob latency is one frame at most) and read once per frame per
/// bound slider by the render thread.
#[derive(Default)]
pub struct SliderBank {
    values: RwLock<HashMap<String, f32>>,
}

impl SliderBank {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn set(&self, name: &str, value: f32) {
        self.values
            .write()
            .expect("slider bank lock")
            .insert(name.to_string(), value);
    }

    pub fn get(&self, name: &str) -> Option<f32> {
        self.values
            .read()
            .expect("slider bank lock")
            .get(name)
            .copied()
    }

    pub fn snapshot(&self) -> Vec<(String, f32)> {
        self.values
            .read()
            .expect("slider bank lock")
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }

    /// §5.6 full-control-switch: replace this bank's contents with a copy of
    /// `other` (promote copies design→live; pull copies live→design).
    pub fn copy_from(&self, other: &SliderBank) {
        let src = other.values.read().expect("slider bank lock").clone();
        *self.values.write().expect("slider bank lock") = src;
    }

    /// §5.6 a TAKE landing on this (live) bank: `take`, design's values at the
    /// press, except the knobs this bank moved since `before` (its own values
    /// at the press): those were played on the wall during the wait and stay.
    pub fn adopt_take(&self, take: &SliderBank, before: &SliderBank) {
        let mut now = self.values.write().expect("slider bank lock");
        let before = before.values.read().expect("slider bank lock");
        let mut out = take.values.read().expect("slider bank lock").clone();
        for name in now.keys().chain(before.keys()) {
            if now.get(name) != before.get(name) {
                match now.get(name) {
                    Some(v) => out.insert(name.clone(), *v),
                    None => out.remove(name),
                };
            }
        }
        *now = out;
    }
}

/// §5.4 masters — engine-level, operator-owned globals. Deliberately outside
/// `scene.json` (the AI's editing surface): a scene rewrite can never touch
/// them. Written inline on the WS thread by `master.set` (same pattern as
/// [`SliderBank`]), read once per frame by the render thread, persisted via
/// the §5.3 session sidecar. Values are f32 bits in atomics so no lock sits
/// on the frame path.
pub struct Masters {
    brightness: AtomicU32,
    speed: AtomicU32,
    saturation: AtomicU32,
    audio_listen: AtomicU32,
}

/// Plain-value view of [`Masters`] — the shape used by the `masters`
/// telemetry channel and the session sidecar.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MastersSnapshot {
    pub brightness: f32,
    pub speed: f32,
    pub saturation: f32,
    pub audio_listen: f32,
}

impl Default for MastersSnapshot {
    fn default() -> Self {
        Self {
            brightness: 1.0,
            speed: 1.0,
            saturation: 1.0,
            audio_listen: 1.0,
        }
    }
}

impl Masters {
    pub fn new() -> Arc<Self> {
        let one = 1.0f32.to_bits();
        Arc::new(Self {
            brightness: AtomicU32::new(one),
            speed: AtomicU32::new(one),
            saturation: AtomicU32::new(one),
            audio_listen: AtomicU32::new(one),
        })
    }

    fn cell(&self, name: &str) -> Option<(&AtomicU32, f32, f32)> {
        match name {
            "brightness" => Some((&self.brightness, 0.0, 2.0)),
            "speed" => Some((&self.speed, 0.0, 8.0)),
            "saturation" => Some((&self.saturation, 0.0, 2.0)),
            "audioListen" | "audio_listen" => Some((&self.audio_listen, 0.0, 1.0)),
            _ => None,
        }
    }

    /// Set a master by name. Clamps into the master's legal range and
    /// returns the value actually stored; unknown names fail loudly.
    pub fn set(&self, name: &str, value: f32) -> Result<f32> {
        let (cell, lo, hi) = self.cell(name).ok_or_else(|| {
            anyhow!("unknown master {name:?} (brightness | speed | saturation | audioListen)")
        })?;
        let v = value.clamp(lo, hi);
        cell.store(v.to_bits(), Ordering::Relaxed);
        Ok(v)
    }

    pub fn brightness(&self) -> f32 {
        f32::from_bits(self.brightness.load(Ordering::Relaxed))
    }
    pub fn speed(&self) -> f32 {
        f32::from_bits(self.speed.load(Ordering::Relaxed))
    }
    pub fn saturation(&self) -> f32 {
        f32::from_bits(self.saturation.load(Ordering::Relaxed))
    }
    pub fn audio_listen(&self) -> f32 {
        f32::from_bits(self.audio_listen.load(Ordering::Relaxed))
    }

    pub fn snapshot(&self) -> MastersSnapshot {
        MastersSnapshot {
            brightness: self.brightness(),
            speed: self.speed(),
            saturation: self.saturation(),
            audio_listen: self.audio_listen(),
        }
    }

    /// Restore from a sidecar snapshot (clamped through the same ranges as
    /// `set` so a hand-edited session.json can't smuggle wild values in).
    pub fn restore(&self, snap: &MastersSnapshot) {
        let _ = self.set("brightness", snap.brightness);
        let _ = self.set("speed", snap.speed);
        let _ = self.set("saturation", snap.saturation);
        let _ = self.set("audioListen", snap.audio_listen);
    }

    /// §5.6 full-control-switch: adopt `other`'s values wholesale.
    pub fn copy_from(&self, other: &Masters) {
        self.restore(&other.snapshot());
    }

    /// §5.6 a TAKE landing on these (live) masters: `take`, design's at the
    /// press, except a master moved here since `before` (live's at the press).
    /// The Masters panel writes both legs, so a BLACKOUT during the wait stays.
    pub fn adopt_take(&self, take: &MastersSnapshot, before: &MastersSnapshot) {
        let now = self.snapshot();
        let pick = |now: f32, before: f32, take: f32| if now.to_bits() != before.to_bits() { now } else { take };
        self.restore(&MastersSnapshot {
            brightness: pick(now.brightness, before.brightness, take.brightness),
            speed: pick(now.speed, before.speed, take.speed),
            saturation: pick(now.saturation, before.saturation, take.saturation),
            audio_listen: pick(now.audio_listen, before.audio_listen, take.audio_listen),
        });
    }
}

/// The clip-fade master, read when a plan replaces another: how long a change of
/// clip takes on a layer, or a layer entering or leaving the scene (a shader clip
/// is its own layer), and how ([`crate::compositor`]), and the default TAKE
/// (`promote`) fade: one fade time for the whole desk. Engine-wide, not per leg
/// and not scene content: the same click fades the same way whichever look is up.
///
/// `mode` indexes the fades in `effect_prelude.wgsl`: 0 alpha, 1 add, 2 luma,
/// 3 black (a dip through black, with a held black middle), 4 lighten, 5 screen,
/// 6 multiply. Add, lighten, screen and multiply pass through the layer blend of
/// the same name (`scene.rs::BlendMode`), so the desk offers the layer blend
/// modes here too; black stays for `feed.go` (the crowd conductor's turns) and
/// old sessions. Persisted in `session.json`, so new modes go at the end.
pub struct ClipFade {
    seconds: FadeSeconds,
    mode: AtomicU32,
}

/// One reading of the [`ClipFade`] master.
#[derive(Debug, Clone, Copy)]
pub struct ClipFadeSpec {
    pub seconds: f32,
    pub mode: u32,
}

impl ClipFadeSpec {
    /// The fade's mix at which an entering layer starts to show: a black dip
    /// holds it back until the old one is gone and the black has passed.
    pub fn shows_from(&self) -> f32 {
        match self.mode {
            ClipFade::BLACK => 1.0 - ClipFade::DIP_EDGE,
            // Through black too: an entering layer shows from the second half.
            ClipFade::MULTIPLY => 0.5,
            _ => 0.0,
        }
    }
}

/// A fade time, f32 bits in an atomic: `0..=30` s, 0 = cut, a non-finite write
/// = the 0.5 s default.
struct FadeSeconds(AtomicU32);

impl FadeSeconds {
    const DEFAULT: f32 = 0.5;
    const MAX: f32 = 30.0;

    fn new() -> Self {
        Self(AtomicU32::new(Self::DEFAULT.to_bits()))
    }

    /// Returns what was stored.
    fn set(&self, seconds: f32) -> f32 {
        let v = if seconds.is_finite() { seconds.clamp(0.0, Self::MAX) } else { Self::DEFAULT };
        self.0.store(v.to_bits(), Ordering::Relaxed);
        v
    }

    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

impl ClipFade {
    pub const DEFAULT_SECONDS: f32 = FadeSeconds::DEFAULT;
    pub const MAX_SECONDS: f32 = FadeSeconds::MAX;
    pub const MODES: u32 = 7;
    /// The names `feed.go`'s `mode` takes, in index order.
    pub const MODE_NAMES: [&'static str; 7] = ["alpha", "add", "luma", "black", "lighten", "screen", "multiply"];
    /// `multiply`: `_FADE_MULTIPLY` in `effect_prelude.wgsl`.
    pub const MULTIPLY: u32 = 6;
    /// `black`: out over the first `DIP_EDGE` of the mix, black, in over the last
    /// (`_DIP_EDGE` in `effect_prelude.wgsl`; keep the two equal).
    pub const BLACK: u32 = 3;
    pub const DIP_EDGE: f32 = 0.4;

    pub fn new() -> Arc<Self> {
        Arc::new(Self { seconds: FadeSeconds::new(), mode: AtomicU32::new(0) })
    }

    /// Clamps into `0..=30` s (0 = cut; non-finite = the default); returns what was stored.
    pub fn set_seconds(&self, seconds: f32) -> f32 {
        self.seconds.set(seconds)
    }

    /// An unknown mode falls back to alpha; returns what was stored.
    pub fn set_mode(&self, mode: u32) -> u32 {
        let v = if mode < Self::MODES { mode } else { 0 };
        self.mode.store(v, Ordering::Relaxed);
        v
    }

    pub fn seconds(&self) -> f32 {
        self.seconds.get()
    }

    pub fn mode(&self) -> u32 {
        self.mode.load(Ordering::Relaxed)
    }

    pub fn spec(&self) -> ClipFadeSpec {
        ClipFadeSpec { seconds: self.seconds(), mode: self.mode() }
    }

    /// The promote path speaks milliseconds.
    pub fn ms(&self) -> f32 {
        self.seconds() * 1000.0
    }
}

/// The Wall correction master: how far the projector's final pass divides the light
/// by the wall's colours (`wall_compensate`), 0 = off (today's light, the default) to
/// 1 = full correction (pale stone dimmed, dark and coloured patches boosted). One per
/// engine like [`ClipFade`]: it describes the wall, not a leg, and is never copied on
/// promote. Persisted per show in the §5.3 session sidecar; on the `masters` channel.
pub struct WallCorrection {
    strength: AtomicU32,
}

impl WallCorrection {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { strength: AtomicU32::new(0.0f32.to_bits()) })
    }

    /// Clamps into 0..=1 (non-finite → 0) and returns the value stored.
    pub fn set(&self, strength: f32) -> f32 {
        let v = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
        self.strength.store(v.to_bits(), Ordering::Relaxed);
        v
    }

    pub fn get(&self) -> f32 {
        f32::from_bits(self.strength.load(Ordering::Relaxed))
    }
}

/// Picks which ticks of a faster loop do work: the native preview's rate on
/// the render loop's display refresh.
///
/// A slot is due up to [`Self::TOLERANCE`] early, which absorbs refresh jitter.
/// A late slot keeps the grid, so 24 Hz on 60 Hz alternates 2, 3 refreshes and
/// averages 24; an early one re-anchors. A stall restarts the grid.
#[derive(Default)]
pub struct RateGate {
    interval: Option<Duration>,
    next: Option<Instant>,
}

impl RateGate {
    const TOLERANCE: Duration = Duration::from_millis(4);

    /// `0` = always due.
    pub fn set_hz(&mut self, hz: u32) {
        let interval = (hz > 0).then(|| Duration::from_secs_f64(1.0 / hz as f64));
        if interval != self.interval {
            self.interval = interval;
            self.next = None;
        }
    }

    pub fn interval(&self) -> Option<Duration> {
        self.interval
    }

    pub fn due(&mut self, now: Instant) -> bool {
        let Some(interval) = self.interval else { return true };
        let next = *self.next.get_or_insert(now);
        if now + Self::TOLERANCE < next {
            return false;
        }
        self.next = Some(if now > next + interval { now } else { now.min(next) } + interval);
        true
    }
}

/// §5.5 per-layer param override table. `param.set {layer, param, value}`
/// pins any *scalar* param — const or driver-bound — to a live value without
/// a plan rebuild; the compositor consults this table each tick before
/// evaluating the underlying [`ScalarValue`]. Keyed by (layer id, param
/// name), which is also the carry-forward rule: when the AI regenerates an
/// effect, an override survives exactly as long as a scalar param with the
/// same name still exists on the layer (spec §4: hand-tuning carries
/// forward; a vanished param's override just sits inert).
#[derive(Default)]
pub struct ParamOverrides {
    // Nested (layer → param → value) so the per-frame lookup borrows
    // &str keys instead of allocating a (String, String) tuple per param.
    values: RwLock<HashMap<String, HashMap<String, f32>>>,
}

impl ParamOverrides {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn set(&self, layer: &str, param: &str, value: f32) {
        self.values
            .write()
            .expect("param overrides lock")
            .entry(layer.to_string())
            .or_default()
            .insert(param.to_string(), value);
    }

    /// Returns true if an override existed.
    pub fn clear(&self, layer: &str, param: &str) -> bool {
        let mut map = self.values.write().expect("param overrides lock");
        let Some(inner) = map.get_mut(layer) else {
            return false;
        };
        let existed = inner.remove(param).is_some();
        if inner.is_empty() {
            map.remove(layer);
        }
        existed
    }

    pub fn get(&self, layer: &str, param: &str) -> Option<f32> {
        self.values
            .read()
            .expect("param overrides lock")
            .get(layer)
            .and_then(|m| m.get(param))
            .copied()
    }

    pub fn snapshot(&self) -> Vec<(String, String, f32)> {
        self.values
            .read()
            .expect("param overrides lock")
            .iter()
            .flat_map(|(b, m)| {
                m.iter()
                    .map(move |(p, v)| (b.clone(), p.clone(), *v))
            })
            .collect()
    }

    /// §5.6 full-control-switch: replace this table with a copy of `other`.
    pub fn copy_from(&self, other: &ParamOverrides) {
        let src = other.values.read().expect("param overrides lock").clone();
        *self.values.write().expect("param overrides lock") = src;
    }

    /// §5.6 a TAKE landing on this (live) table: `take`, design's pins at the
    /// press, except the pins this table changed since `before` (its own at the
    /// press). A pin played on the wall during the wait stays: the UI writes it
    /// to the draft too, but the draft's copy came after the press.
    pub fn adopt_take(&self, take: &ParamOverrides, before: &ParamOverrides) {
        let mut now = self.values.write().expect("param overrides lock");
        let before = before.values.read().expect("param overrides lock");
        let mut out = take.values.read().expect("param overrides lock").clone();
        let get = |m: &HashMap<String, HashMap<String, f32>>, layer: &str, param: &str| {
            m.get(layer).and_then(|row| row.get(param)).copied()
        };
        let keys = now.iter().chain(before.iter()).flat_map(|(layer, row)| row.keys().map(move |p| (layer, p)));
        for (layer, param) in keys {
            let v = get(&now, layer, param);
            if v == get(&before, layer, param) {
                continue;
            }
            match v {
                Some(v) => {
                    out.entry(layer.clone()).or_default().insert(param.clone(), v);
                }
                None => {
                    if let Some(row) = out.get_mut(layer) {
                        row.remove(param);
                        if row.is_empty() {
                            out.remove(layer);
                        }
                    }
                }
            }
        }
        *now = out;
    }
}

/// Scalar (f32) parameter value — either a literal or a driver.
#[derive(Debug, Clone)]
pub enum ScalarValue {
    Const(f32),
    Driver(DriverSpec),
    /// A driver remapped onto the param's own range: `"range": [from, to]`
    /// on the driver object makes the param sweep `from → to` as the driver
    /// moves 0 → 1 (the modulation depth a VJ dials in: "bright 0.3 → 1.5 on
    /// the kick"). Without `range` the raw driver value goes straight in.
    Mapped { driver: DriverSpec, from: f32, to: f32 },
}

impl ScalarValue {
    pub fn parse(v: &Value) -> Result<Self> {
        match v {
            Value::Null => Ok(Self::Const(0.0)),
            Value::Bool(b) => Ok(Self::Const(if *b { 1.0 } else { 0.0 })),
            Value::Number(n) => Ok(Self::Const(
                n.as_f64()
                    .ok_or_else(|| anyhow!("scalar must be finite, got {n}"))?
                    as f32,
            )),
            Value::Object(_) => {
                let driver = DriverSpec::parse(v)?;
                match v.get("range") {
                    None | Some(Value::Null) => Ok(Self::Driver(driver)),
                    Some(r) => {
                        let pair = r
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?)))
                            .ok_or_else(|| {
                                anyhow!("driver `range` must be [from, to] numbers, got {r}")
                            })?;
                        Ok(Self::Mapped {
                            driver,
                            from: pair.0 as f32,
                            to: pair.1 as f32,
                        })
                    }
                }
            }
            other => bail!("expected scalar or driver object, got {other}"),
        }
    }

    pub fn eval(&self, frame: &FrameContext) -> f32 {
        match self {
            ScalarValue::Const(v) => *v,
            ScalarValue::Driver(d) => d.eval(frame),
            ScalarValue::Mapped { driver, from, to } => from + (to - from) * driver.eval(frame),
        }
    }

    /// The `clip.energy` this value reads, if any: the plan keeps its cell fed.
    pub fn clip_follow(&self) -> Option<&ClipFollow> {
        match self {
            ScalarValue::Driver(DriverSpec::ClipEnergy(f))
            | ScalarValue::Mapped { driver: DriverSpec::ClipEnergy(f), .. } => Some(f),
            _ => None,
        }
    }

    pub fn describe(&self) -> String {
        match self {
            ScalarValue::Const(v) => format!("const({v})"),
            ScalarValue::Driver(d) => d.describe(),
            ScalarValue::Mapped { driver, from, to } => {
                format!("{} → {from}..{to}", driver.describe())
            }
        }
    }
}

/// A `clip.energy` driver: the brightness or warmth of what `target` (a region
/// id or `group:<id>`) plays. The value comes from outside the frame context:
/// the plan looks it up at the source layer's playhead each tick and leaves it
/// in `cell`, because playheads are per plan. No clip on the target reads 0.
#[derive(Debug, Clone)]
pub struct ClipFollow {
    pub target: String,
    pub feature: ClipFeature,
    cell: Arc<AtomicU32>,
}

impl ClipFollow {
    pub fn set(&self, value: f32) {
        self.cell.store(value.to_bits(), Ordering::Relaxed);
    }

    fn get(&self) -> f32 {
        f32::from_bits(self.cell.load(Ordering::Relaxed))
    }
}

/// All built-in drivers. Each evaluates to a single f32 in (loosely) [0,1] or
/// a small positive range. Effect shaders treat these as plain floats; they
/// don't need to know whether the value came from a literal, the clock, or
/// the audio thread.
#[derive(Debug, Clone)]
pub enum DriverSpec {
    Const(f32),
    /// One `shape` cycle (0..1) across `n` bars.
    ClockBars { n: f32, shape: Shape, at: ClockAt },
    /// One `shape` cycle (0..1) across `n` beats.
    ClockBeats { n: f32, shape: Shape, at: ClockAt },
    /// Hz-based: one `shape` cycle (0..1) across `1/rate` seconds.
    ClockPhase { rate: f32, shape: Shape, at: ClockAt },
    /// Wallclock seconds since engine start (unbounded; for raw `time`).
    ClockTime,
    AudioBand(AudioBand),
    AudioOnset {
        band: AudioBand,
        decay: f32,
    },
    /// Any feature the audio server broadcasts, by OSC address and value index
    /// (see `AudioFeatures::feature`). Reads 0 until that address is heard.
    AudioFeature {
        addr: String,
        index: usize,
        decay: f32,
    },
    /// UI slider — reads the live value from the [`SliderBank`] (fed by the
    /// `param.set` RPC); falls back to `default` until first touched.
    UiSlider { name: String, default: f32 },
    /// What another target's clip is showing right now (see [`ClipFollow`]).
    ClipEnergy(ClipFollow),
}

impl DriverSpec {
    pub fn parse(v: &Value) -> Result<Self> {
        let driver = v
            .get("driver")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("driver object missing `driver` field: {v}"))?;
        match driver {
            "clock.bars" => Ok(Self::ClockBars { n: clock_n(v), shape: Shape::parse(v)?, at: ClockAt::parse(v) }),
            "clock.beats" => Ok(Self::ClockBeats { n: clock_n(v), shape: Shape::parse(v)?, at: ClockAt::parse(v) }),
            "clock.phase" => Ok(Self::ClockPhase { rate: clock_rate(v), shape: Shape::parse(v)?, at: ClockAt::parse(v) }),
            // These have no cycle to shape — a `shape` here is a mistake
            // worth surfacing, not silently ignoring.
            "const" | "clock.time" | "audio.band" | "audio.onset" | "audio.feature" | "ui.slider" | "clip.energy"
                if v.get("shape").is_some_and(|s| !s.is_null()) =>
            {
                bail!(
                "`shape` only applies to the periodic clocks (clock.bars / clock.beats / \
                 clock.phase), not {driver:?} — to invert an audio or slider driver, \
                 swap the `range` ends instead ([to, from])"
                )
            }
            "const" => {
                let value = v.get("value").and_then(Value::as_f64).unwrap_or(0.0);
                Ok(Self::Const(value as f32))
            }
            "clock.time" => Ok(Self::ClockTime),
            "audio.rms" => bail!(
                "audio.rms removed in OSC refactor — bind audio.band(\"low|mid|high\") instead"
            ),
            "audio.band" => {
                let band = parse_band(v)?;
                Ok(Self::AudioBand(band))
            }
            "audio.onset" => {
                let band = parse_band(v)?;
                let decay = v.get("decay").and_then(Value::as_f64).unwrap_or(0.15) as f32;
                Ok(Self::AudioOnset { band, decay })
            }
            "audio.feature" => {
                let addr = v
                    .get("addr")
                    .and_then(Value::as_str)
                    .filter(|a| a.starts_with('/'))
                    .ok_or_else(|| anyhow!("audio.feature requires `addr` (an OSC address, e.g. \"/audio/flux\")"))?
                    .to_string();
                let index = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let decay = v.get("decay").and_then(Value::as_f64).unwrap_or(0.15) as f32;
                Ok(Self::AudioFeature { addr, index, decay })
            }
            "ui.slider" => {
                let name = v
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("ui.slider requires `name`"))?
                    .to_string();
                let default = v.get("default").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                Ok(Self::UiSlider { name, default })
            }
            "clip.energy" => {
                let target = v
                    .get("target")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .ok_or_else(|| anyhow!("clip.energy requires `target` (a region id or group:<id>)"))?
                    .to_string();
                let feature = match v.get("feature") {
                    None | Some(Value::Null) => ClipFeature::Level,
                    Some(f) => f.as_str().and_then(ClipFeature::parse).ok_or_else(|| {
                        anyhow!("clip.energy `feature` must be {}, got {f}", ClipFeature::NAMES)
                    })?,
                };
                Ok(Self::ClipEnergy(ClipFollow { target, feature, cell: Arc::default() }))
            }
            other => bail!("unknown driver {other:?}"),
        }
    }

    pub fn eval(&self, frame: &FrameContext) -> f32 {
        match self {
            DriverSpec::Const(v) => *v,
            DriverSpec::ClockBars { n, shape, at } => shape.eval(at.pos(frame.bar_time() / n.max(1e-6))),
            DriverSpec::ClockBeats { n, shape, at } => shape.eval(at.pos(frame.beat_time() / n.max(1e-6))),
            DriverSpec::ClockPhase { rate, shape, at } => shape.eval(at.pos(frame.elapsed_sec * rate.max(1e-6))),
            DriverSpec::ClockTime => frame.elapsed_sec,
            DriverSpec::AudioBand(b) => frame.band(*b),
            DriverSpec::AudioOnset { band, decay } => frame.onset(*band, *decay),
            DriverSpec::AudioFeature { addr, index, decay } => frame.feature(addr, *index, *decay),
            DriverSpec::UiSlider { name, default } => {
                frame.sliders.get(name).unwrap_or(*default)
            }
            DriverSpec::ClipEnergy(f) => f.get(),
        }
    }

    /// Short human-readable source label for telemetry ("clock.bars(8)",
    /// "audio.band(low)", "ui.slider(glow)"). Shown in the UI driver rack.
    pub fn describe(&self) -> String {
        match self {
            DriverSpec::Const(v) => format!("const({v})"),
            DriverSpec::ClockBars { n, shape, at } => format!("clock.bars({n}){}{}", shape.suffix(), at.suffix()),
            DriverSpec::ClockBeats { n, shape, at } => format!("clock.beats({n}){}{}", shape.suffix(), at.suffix()),
            DriverSpec::ClockPhase { rate, shape, at } => {
                format!("clock.phase({rate}){}{}", shape.suffix(), at.suffix())
            }
            DriverSpec::ClockTime => "clock.time".to_string(),
            DriverSpec::AudioBand(b) => format!("audio.band({})", band_name(*b)),
            DriverSpec::AudioOnset { band, .. } => {
                format!("audio.onset({})", band_name(*band))
            }
            DriverSpec::AudioFeature { addr, index, .. } => format!("audio.feature({addr}[{index}])"),
            DriverSpec::UiSlider { name, .. } => format!("ui.slider({name})"),
            DriverSpec::ClipEnergy(f) => match f.feature {
                ClipFeature::Level => format!("clip.energy({})", f.target),
                other => format!("clip.energy({} {})", f.target, other.name()),
            },
        }
    }
}

/// Re-pick cadence for §5.2 `pick` selectors. Deliberately restricted to
/// transport-derived clocks: the pick cycle must be a pure function of
/// transport time so runs are deterministic and the §5.6 design-leg preview
/// picks the same region its promote will. Audio-driven rates would make the
/// pick history depend on live signal state — rejected at parse.
#[derive(Debug, Clone)]
pub enum PickRate {
    Bars { n: f32 },
    Beats { n: f32 },
    /// From `clock.phase { rate }` — period is `1/rate` seconds.
    Seconds { period: f32 },
}

impl PickRate {
    pub fn parse(v: &Value) -> Result<Self> {
        let driver = v
            .get("driver")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("pick rate object missing `driver` field: {v}"))?;
        match driver {
            "clock.bars" => Ok(Self::Bars { n: clock_n(v) }),
            "clock.beats" => Ok(Self::Beats { n: clock_n(v) }),
            "clock.phase" => Ok(Self::Seconds { period: 1.0 / clock_rate(v).max(1e-6) }),
            other => bail!(
                "pick rate must be a clock.bars / clock.beats / clock.phase driver \
                 (got {other:?}) — picks are transport-locked so runs stay deterministic"
            ),
        }
    }

    /// Monotonic cycle counter: how many whole periods have elapsed. The
    /// pick re-rolls when this changes.
    pub fn cycle(&self, frame: &FrameContext) -> u64 {
        let (t, period) = match self {
            Self::Bars { n } => (frame.bar_time(), *n),
            Self::Beats { n } => (frame.beat_time(), *n),
            Self::Seconds { period } => (frame.elapsed_sec, *period),
        };
        (t / period.max(1e-6)).floor().max(0.0) as u64
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Bars { n } => format!("clock.bars({n})"),
            Self::Beats { n } => format!("clock.beats({n})"),
            Self::Seconds { period } => format!("clock.phase({})", 1.0 / period.max(1e-6)),
        }
    }
}

/// A `clock.bars` / `clock.beats` object's `n` (default 1, at least 1e-3).
fn clock_n(v: &Value) -> f32 {
    v.get("n").and_then(Value::as_f64).unwrap_or(1.0).max(1e-3) as f32
}

/// Where a periodic clock sits beyond the transport: `offset` cycles added to
/// its position, or `hold` — stand still at that position (a paused
/// modulation). The operator's pause writes `hold`; play swaps it for the
/// `offset` that continues from the same spot. Both stay pure functions of the
/// transport, so legs and TAKEs trace the same curve.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClockAt {
    pub offset: f32,
    pub hold: Option<f32>,
}

impl ClockAt {
    fn parse(v: &Value) -> Self {
        Self {
            offset: v.get("offset").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            hold: v.get("hold").and_then(Value::as_f64).map(|h| h as f32),
        }
    }

    /// The clock's position in cycles, given the transport's.
    fn pos(&self, running: f32) -> f32 {
        self.hold.unwrap_or(running + self.offset)
    }

    fn suffix(&self) -> &'static str {
        if self.hold.is_some() { " paused" } else { "" }
    }
}

/// A `clock.phase` object's `rate` in Hz (default 0.1).
fn clock_rate(v: &Value) -> f32 {
    v.get("rate").and_then(Value::as_f64).unwrap_or(0.1) as f32
}

fn band_name(b: AudioBand) -> &'static str {
    match b {
        AudioBand::Low => "low",
        AudioBand::Mid => "mid",
        AudioBand::High => "high",
    }
}

fn parse_band(v: &Value) -> Result<AudioBand> {
    let band = v
        .get("band")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("audio driver requires `band` (\"low\" | \"mid\" | \"high\")"))?;
    AudioBand::parse(band).ok_or_else(|| anyhow!("unknown band {band:?}"))
}

/// Waveform a periodic clock driver traces over one cycle — `"shape"` on a
/// `clock.bars` / `clock.beats` / `clock.phase` object. Every shape maps
/// into [0, 1] (so `range` and the probe's `max(from, to)` stay valid) and
/// is a pure function of the clock *position* (cycles elapsed, unbounded):
/// both §5.6 legs, a TAKE and a re-run trace the identical curve, the same
/// transport-purity rule [`PickRate::cycle`] keeps for picks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// 0 → 1 ramp, then a jump back to 0. The default: a driver without
    /// `shape` behaves exactly as before shapes existed.
    Saw,
    /// 1 → 0 ramp, then a jump back to 1.
    RampDown,
    /// Triangle 0 → 1 → 0 — no jump, constant speed both ways.
    PingPong,
    /// `0.5 − 0.5·cos 2πx`: 0 → 1 → 0, eased at both turnarounds — the
    /// smoothest shape.
    Sine,
    /// 1 for the first half of the cycle, 0 for the second.
    Square,
    /// A fresh random target every cycle, eased (smoothstep) from the
    /// previous one — wandering but never jumping. Targets are a hash of
    /// (cycle index, seed), so `seed` picks a different (still
    /// deterministic) wander for params that share a rate.
    Random { seed: u32 },
}

impl Shape {
    pub const NAMES: &'static str = "saw | ramp_down | pingpong | sine | square | random";

    /// Read `shape` (+ `seed` for `random`) off a clock driver object.
    /// Missing / null → [`Shape::Saw`]; an unknown name is a parse error.
    pub fn parse(v: &Value) -> Result<Self> {
        let name = match v.get("shape") {
            None | Some(Value::Null) => return Ok(Self::Saw),
            Some(Value::String(s)) => s.as_str(),
            Some(other) => bail!("driver `shape` must be a string ({}), got {other}", Self::NAMES),
        };
        Ok(match name {
            "saw" | "ramp_up" => Self::Saw,
            "ramp_down" => Self::RampDown,
            "pingpong" | "triangle" => Self::PingPong,
            "sine" => Self::Sine,
            "square" => Self::Square,
            "random" => Self::Random {
                seed: v.get("seed").and_then(Value::as_f64).unwrap_or(0.0) as i64 as u32,
            },
            other => bail!("unknown driver shape {other:?} (expected {})", Self::NAMES),
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Saw => "saw",
            Self::RampDown => "ramp_down",
            Self::PingPong => "pingpong",
            Self::Sine => "sine",
            Self::Square => "square",
            Self::Random { .. } => "random",
        }
    }

    /// Telemetry label suffix: empty for the default saw, so pre-shape
    /// labels ("clock.bars(4)") are unchanged.
    fn suffix(&self) -> String {
        match self {
            Self::Saw => String::new(),
            other => format!(" {}", other.name()),
        }
    }

    /// Evaluate at clock position `pos` (cycles elapsed; may be negative
    /// right after a resync pulls the grid back).
    pub fn eval(&self, pos: f32) -> f32 {
        let cycle = pos.floor();
        let x = (pos - cycle).clamp(0.0, 1.0);
        match self {
            Self::Saw => x,
            Self::RampDown => 1.0 - x,
            Self::PingPong => 1.0 - (2.0 * x - 1.0).abs(),
            Self::Sine => 0.5 - 0.5 * (std::f32::consts::TAU * x).cos(),
            Self::Square => {
                if x < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Random { seed } => {
                let k = cycle as i64;
                let a = hash_unit(k, *seed);
                let b = hash_unit(k + 1, *seed);
                let s = x * x * (3.0 - 2.0 * x);
                a + (b - a) * s
            }
        }
    }
}

/// splitmix64 of (cycle, seed) → uniform [0, 1). Stateless on purpose.
fn hash_unit(cycle: i64, seed: u32) -> f32 {
    let mut z = (cycle as u64) ^ (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(32);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// Sampled-once-per-frame view of clock + audio state. Passed by reference
/// to every driver `eval()` and the FrameState uniform builder.
pub struct FrameContext<'a> {
    pub elapsed_sec: f32,
    /// The tempo of this moment, while [`Transport`] eases to a new one.
    pub bpm: f32,
    /// Beats on top of `elapsed_sec·bpm/60`.
    pub beat_offset: f32,
    pub audio: &'a AudioFeatures,
    pub sliders: &'a SliderBank,
    /// §5.4 audio-listen master — scales every `audio.*` read toward 0. Use
    /// [`FrameContext::band`]/[`FrameContext::onset`] instead of touching
    /// `audio` directly so the master applies uniformly (drivers, FrameState
    /// uniform, telemetry all see the same scaled value).
    pub audio_listen: f32,
}

impl<'a> FrameContext<'a> {
    pub fn beat_time(&self) -> f32 {
        self.elapsed_sec * self.bpm / 60.0 + self.beat_offset
    }
    /// [`Self::beat_time`] without the `f32` rounding, for a clip's playhead.
    pub fn beats(&self) -> f64 {
        self.elapsed_sec as f64 * self.bpm as f64 / 60.0 + self.beat_offset as f64
    }
    pub fn bar_time(&self) -> f32 {
        // 4 beats per bar, the assumption hard-coded in Phase 3. Time-signature
        // overrides land alongside the cue editor in Phase 6+.
        self.beat_time() / 4.0
    }
    pub fn band(&self, b: AudioBand) -> f32 {
        self.audio.band(b) * self.audio_listen
    }
    pub fn onset(&self, b: AudioBand, decay: f32) -> f32 {
        self.audio.onset_envelope(b, decay) * self.audio_listen
    }
    pub fn feature(&self, addr: &str, index: usize, decay: f32) -> f32 {
        self.audio.feature(addr, index, decay) * self.audio_listen
    }
}

/// A course correction nobody sees: a position that must end up elsewhere, at another
/// speed, gets there by running a little fast or slow for `span` seconds, never by a
/// jump. [`Glide::at`] is what to add to the course it joins: the lag at the start, 0
/// from the end on.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Glide {
    from: f64,
    span: f64,
    /// Speed at the start on top of the new course's; fades out over the span.
    lead: f64,
    /// Ground made up on the way, by a hump of extra speed (at most `1.5 · shift / span`).
    shift: f64,
}

impl Glide {
    /// The least a glide takes. The nearest beat is at most half a beat off, so
    /// catching up never changes the speed by more than 10% (`1.5 · 0.5 / 8`).
    pub const BEATS: f64 = 8.0;

    pub fn new(from: f64, span: f64, lead: f64, shift: f64) -> Self {
        Self { from, span, lead, shift }
    }

    fn progress(&self, sec: f64) -> f64 {
        if self.span > 0.0 { ((sec - self.from) / self.span).clamp(0.0, 1.0) } else { 1.0 }
    }

    pub fn at(&self, sec: f64) -> f64 {
        let s = self.progress(sec);
        -(self.lead * self.span * (0.5 - s + s.powi(3) - 0.5 * s.powi(4)) + self.shift * (1.0 - s * s * (3.0 - 2.0 * s)))
    }

    /// The extra speed at `sec`: the slope of [`Self::at`].
    pub fn speed(&self, sec: f64) -> f64 {
        let s = self.progress(sec);
        if s >= 1.0 {
            return 0.0;
        }
        self.lead * (1.0 - s * s * (3.0 - 2.0 * s)) + self.shift * 6.0 * s * (1.0 - s) / self.span
    }
}

/// Musical clock owned by the render thread. Since §5.4 it *integrates* time
/// per frame instead of reading a wall clock: `time += dt · speed`, where
/// `speed` is the operator's speed master. A speed change therefore bends
/// time (phases keep continuity) instead of jumping the absolute clock —
/// the difference between a smooth half-time drop and every phase-driven
/// effect snapping to a new position.
pub struct Transport {
    bpm: f32,
    time_sec: f64,
    /// Beats added on top of `time·bpm/60`. Lets a tempo change or a
    /// downbeat resync move the musical grid without jumping `time_sec`
    /// (which also drives `clock.time`/`clock.phase`).
    beat_offset: f64,
    /// Eases the beats onto a new tempo or a tapped beat: whatever plays to them
    /// drifts there instead of jumping.
    glide: Glide,
    last_step: Instant,
}

impl Transport {
    pub fn new(bpm: f32) -> Self {
        Self {
            bpm: bpm.max(1.0),
            time_sec: 0.0,
            beat_offset: 0.0,
            glide: Glide::default(),
            last_step: Instant::now(),
        }
    }

    /// Change tempo: the beats ease from the speed they run at now to `bpm`, over
    /// `ease_sec` or [`Glide::BEATS`], whichever is longer, and end on the grid that has
    /// the new tempo from this moment on: a tapped beat still being eased to is kept.
    pub fn set_bpm(&mut self, bpm: f32, ease_sec: f32) {
        if bpm.max(1.0) != self.bpm {
            let grid = self.beats() - self.glide.at(self.time_sec);
            self.head_for(bpm, ease_sec, |beats, _| (grid - beats) - (grid - beats).round());
        }
    }

    /// Glide onto the grid at `bpm`, moved by `shift(beats now, beats per second)` of
    /// where the tempo change alone would leave it (at most half a beat, or it shows).
    fn head_for(&mut self, bpm: f32, ease_sec: f32, shift: impl FnOnce(f64, f64) -> f64) {
        let (beats, speed) = (self.beats(), self.beats_per_sec());
        self.bpm = bpm.max(1.0);
        let per_sec = self.bpm as f64 / 60.0;
        let span = (ease_sec as f64).max(Glide::BEATS / per_sec);
        let lead = speed - per_sec;
        let on_course = beats + lead * span / 2.0;
        let shift = shift(on_course, per_sec);
        self.beat_offset = on_course + shift - self.time_sec * per_sec;
        self.glide = Glide::new(self.time_sec, span, lead, shift);
    }

    /// Musical position in beats (4 per bar).
    pub fn beats(&self) -> f64 {
        self.time_sec * self.bpm as f64 / 60.0 + self.beat_offset + self.glide.at(self.time_sec)
    }

    /// How fast the beats run now: the tempo, or on its way there.
    fn beats_per_sec(&self) -> f64 {
        self.bpm as f64 / 60.0 + self.glide.speed(self.time_sec)
    }

    /// "This is the one": a bar starts right now, the nearer bar line. The count
    /// changes at once, by whole beats; the part of a beat left over is eased.
    pub fn resync(&mut self, ease_sec: f32) {
        let mut count = 0.0;
        self.head_for(self.bpm, ease_sec, |beats, _| {
            let move_by = (beats / 4.0).round() * 4.0 - beats;
            count = move_by.round();
            move_by - count
        });
        self.beat_offset += count;
    }

    /// A tap: the tempo is `bpm` and `ago_sec` ago was a beat. The grid eases onto
    /// it by the smallest move (at most half a beat).
    pub fn tap(&mut self, bpm: f32, ago_sec: f64, ease_sec: f32) {
        self.head_for(bpm, ease_sec, |beats, per_sec| {
            let then = beats - ago_sec * per_sec;
            then.round() - then
        });
    }

    /// Advance the clock by the wall time since the previous step, scaled by
    /// `speed`. Called exactly once per frame by the render thread before
    /// the plan tick.
    pub fn step(&mut self, speed: f32) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_step).as_secs_f64();
        self.last_step = now;
        self.step_by(dt, speed);
    }

    fn step_by(&mut self, dt: f64, speed: f32) {
        self.time_sec += dt * speed.max(0.0) as f64;
    }

    /// Jump to `sec`, on a fresh beat grid. Only `--still` does this: a running
    /// show's clock is integrated and never jumps.
    pub fn seek(&mut self, sec: f64) {
        self.time_sec = sec;
        self.beat_offset = 0.0;
        self.glide = Glide::default();
        self.last_step = Instant::now();
    }

    pub fn elapsed_sec(&self) -> f32 {
        self.time_sec as f32
    }

    /// The tempo set (a glide may still be on its way there).
    pub fn bpm(&self) -> f32 {
        self.bpm
    }

    /// §5.6 full-control-switch: adopt `other`'s musical position + tempo.
    /// On promote the live leg adopts the design clock wholesale, so the
    /// promoted content continues *exactly* as it looked in the design
    /// preview (phases, picks and all — the old live content is gone, so
    /// its phase continuity no longer matters).
    pub fn sync_from(&mut self, other: &Transport) {
        self.bpm = other.bpm;
        self.time_sec = other.time_sec;
        self.beat_offset = other.beat_offset;
        self.glide = other.glide;
        self.last_step = Instant::now();
    }

    pub fn frame_context<'a>(
        &self,
        audio: &'a AudioFeatures,
        sliders: &'a SliderBank,
        audio_listen: f32,
    ) -> FrameContext<'a> {
        // The speed of this moment, and the offset that puts the frame on this
        // moment's beat with it.
        let (elapsed_sec, bpm) = (self.elapsed_sec(), (self.beats_per_sec() * 60.0) as f32);
        FrameContext {
            elapsed_sec,
            bpm,
            beat_offset: (self.beats() - elapsed_sec as f64 * bpm as f64 / 60.0) as f32,
            audio,
            sliders,
            audio_listen,
        }
    }
}

/// Parse a colour parameter — only literals for now. Driver-controlled
/// colours are a follow-up if it ever feels missed; most "make this colour
/// pulse" cases are already covered by feeding a scalar driver into the
/// effect.
pub fn parse_color_value(v: &Value) -> Result<[f32; 4]> {
    match v {
        Value::String(s) => parse_hex_color(s),
        Value::Array(arr) => {
            let nums: Vec<f32> = arr
                .iter()
                .map(|n| {
                    n.as_f64()
                        .map(|x| x as f32)
                        .ok_or_else(|| anyhow!("colour array entry {n} is not a number"))
                })
                .collect::<Result<_>>()?;
            match nums.as_slice() {
                [r, g, b] => Ok([*r, *g, *b, 1.0]),
                [r, g, b, a] => Ok([*r, *g, *b, *a]),
                _ => bail!("colour arrays must be length 3 or 4, got {}", nums.len()),
            }
        }
        other => bail!("unsupported colour value: {other}"),
    }
}

/// `#rgb`, `#rgba`, `#rrggbb` or `#rrggbbaa` (the `#` optional). Digits are
/// checked before any slicing: a multi-byte character used to split mid-char
/// and panic the thread parsing the scene.
fn parse_hex_color(s: &str) -> Result<[f32; 4]> {
    let s = s.trim_start_matches('#');
    if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("hex colour {s:?} has a character that isn't a hex digit");
    }
    // Digits per channel: one (doubled: `f` is `ff`) or two.
    let digits = match s.len() {
        3 | 4 => 1,
        6 | 8 => 2,
        n => bail!("hex colour must be 3/4/6/8 chars long, got {n}"),
    };
    let mut rgba = [1.0f32; 4];
    for (channel, hex) in rgba.iter_mut().zip(s.as_bytes().chunks(digits)) {
        let v = u8::from_str_radix(std::str::from_utf8(hex)?, 16)?;
        *channel = if digits == 1 { v * 17 } else { v } as f32 / 255.0;
    }
    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masters_clamp_and_reject_unknown() {
        let m = Masters::new();
        assert_eq!(m.set("brightness", 5.0).unwrap(), 2.0);
        assert_eq!(m.set("audioListen", -1.0).unwrap(), 0.0);
        assert_eq!(m.set("audio_listen", 0.5).unwrap(), 0.5);
        assert!(m.set("volume", 1.0).is_err());
        assert_eq!(m.brightness(), 2.0);
        assert_eq!(m.audio_listen(), 0.5);
    }

    #[test]
    fn clip_fade_clamps_time_and_mode() {
        let c = ClipFade::new();
        assert_eq!(c.spec().mode, 0, "alpha is the default");
        assert_eq!(c.set_seconds(100.0), ClipFade::MAX_SECONDS);
        assert_eq!(c.set_seconds(-1.0), 0.0);
        assert_eq!(c.set_seconds(f32::NAN), ClipFade::DEFAULT_SECONDS);
        assert_eq!(c.set_mode(2), 2);
        assert_eq!(c.set_mode(ClipFade::MODES), 0, "unknown mode falls back to alpha");
    }


    #[test]
    fn hex_colours_parse_every_length_and_never_panic() {
        let c = |s: &str| parse_color_value(&Value::String(s.into()));
        assert_eq!(c("#f80").unwrap(), [1.0, 136.0 / 255.0, 0.0, 1.0]);
        assert_eq!(c("f808").unwrap()[3], 136.0 / 255.0);
        assert_eq!(c("#ff8800").unwrap(), c("#f80").unwrap());
        assert_eq!(c("#ff880080").unwrap()[3], 128.0 / 255.0);
        for bad in ["#aé", "#ffé1", "#+f+f+f", "#12345", "#ggg"] {
            assert!(c(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn overrides_set_get_clear() {
        let o = ParamOverrides::new();
        assert_eq!(o.get("b1", "amp"), None);
        o.set("b1", "amp", 0.7);
        assert_eq!(o.get("b1", "amp"), Some(0.7));
        assert_eq!(o.get("b1", "freq"), None);
        assert!(o.clear("b1", "amp"));
        assert!(!o.clear("b1", "amp"));
        assert_eq!(o.get("b1", "amp"), None);
        assert!(o.snapshot().is_empty());
    }

    #[test]
    fn transport_speed_bends_time() {
        let mut t = Transport::new(120.0);
        t.step_by(1.0, 1.0);
        t.step_by(1.0, 0.5);
        t.step_by(1.0, 0.0);
        assert!((t.elapsed_sec() - 1.5).abs() < 1e-6);
    }

    /// Nobody may see a tap: whatever is tapped, and however often, the beats never
    /// jump, stall or run back; they bend within 10% of the two tempos and then sit
    /// on the tapped beat exactly.
    #[test]
    fn a_tap_a_tempo_and_a_downbeat_ease_the_beats_and_never_jump() {
        const DT: f64 = 1.0 / 60.0;
        // Runs `sec` and returns the slowest and fastest tempo a frame saw.
        let run = |t: &mut Transport, sec: f64| {
            (0..(sec / DT).round() as usize).fold((f64::MAX, 0.0f64), |(lo, hi), _| {
                let before = t.beats();
                t.step_by(DT, 1.0);
                let bpm = (t.beats() - before) / DT * 60.0;
                (lo.min(bpm), hi.max(bpm))
            })
        };
        let off_beat = |b: f64| (b - b.round()).abs();
        for (bpm, ago, fade) in [(128.0, 0.21, 0.5), (96.0, 0.0, 0.5), (120.0, 0.25, 0.0), (174.0, 0.1, 6.0)] {
            let mut t = Transport::new(120.0);
            t.step_by(10.3, 1.0);
            let before = t.beats();
            t.tap(bpm, ago, fade);
            assert!((t.beats() - before).abs() < 1e-9, "a tap itself moves nothing");
            assert_eq!(t.bpm(), bpm, "the tempo shown is the one tapped");
            let tapped_at = t.time_sec - ago;
            let (lo, hi) = run(&mut t, (fade as f64).max(Glide::BEATS * 60.0 / bpm as f64) + 0.1);
            assert!(lo > bpm.min(120.0) as f64 * 0.9 && hi < bpm.max(120.0) as f64 * 1.1, "{bpm}: {lo}..{hi}");
            assert!(off_beat(t.beats() - (t.time_sec - tapped_at) * bpm as f64 / 60.0) < 1e-6, "on the tapped beat");
            // The frame's view reads the same beats.
            let (audio, sliders) = (AudioFeatures::new(), SliderBank::default());
            assert!((t.frame_context(&audio, &sliders, 1.0).beats() - t.beats()).abs() < 1e-4);
        }

        // Tapped again and again mid-glide, a scene edit with the same tempo between.
        let mut t = Transport::new(120.0);
        t.step_by(10.0, 1.0);
        for (bpm, ago) in [(126.0, 0.1), (127.0, 0.3), (128.0, 0.05)] {
            t.tap(bpm, ago, 0.5);
            t.set_bpm(bpm, 0.0);
            let (lo, hi) = run(&mut t, 0.5);
            assert!(lo > 108.0 && hi < 141.0, "{lo}..{hi}");
        }
        let tapped_at = t.time_sec - 0.55;
        // A stale scene push, then the right one: the beat still owed isn't forgotten.
        t.set_bpm(127.0, 0.5);
        t.set_bpm(128.0, 0.5);
        run(&mut t, 4.0);
        assert!(off_beat(t.beats() - (t.time_sec - tapped_at) * 128.0 / 60.0) < 1e-6);

        // The one: the bar counter moves by whole beats at once, the rest is eased.
        let before = t.beats();
        t.resync(0.5);
        let one_at = t.time_sec;
        assert!(off_beat(t.beats() - before) < 1e-6);
        run(&mut t, 4.0);
        let bars = (t.beats() - (t.time_sec - one_at) * 128.0 / 60.0) / 4.0;
        assert!(off_beat(bars) < 1e-6, "{bars}");
    }

    #[test]
    fn range_maps_driver_onto_param_span() {
        let v = ScalarValue::parse(&serde_json::json!({
            "driver": "ui.slider", "name": "k", "default": 0.25, "range": [2.0, 10.0]
        }))
        .unwrap();
        assert!(matches!(v, ScalarValue::Mapped { .. }));
        let sliders = SliderBank::default();
        let audio = AudioFeatures::new();
        let t = Transport::new(120.0);
        let ctx = t.frame_context(&audio, &sliders, 1.0);
        assert!((v.eval(&ctx) - 4.0).abs() < 1e-5);
        assert!(ScalarValue::parse(&serde_json::json!({
            "driver": "clock.bars", "range": [1.0]
        }))
        .is_err());
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn shapes_trace_their_waveforms() {
        use Shape::*;
        // (shape, [x=0, 0.25, 0.5, 0.75])
        let cases: [(Shape, [f32; 4]); 5] = [
            (Saw, [0.0, 0.25, 0.5, 0.75]),
            (RampDown, [1.0, 0.75, 0.5, 0.25]),
            (PingPong, [0.0, 0.5, 1.0, 0.5]),
            (Sine, [0.0, 0.5, 1.0, 0.5]),
            (Square, [1.0, 1.0, 0.0, 0.0]),
        ];
        for (shape, want) in cases {
            for (i, w) in want.iter().enumerate() {
                // Cycle 3 (and a negative one) must look like cycle 0.
                for base in [0.0, 3.0, -2.0] {
                    let got = shape.eval(base + i as f32 * 0.25);
                    assert!(close(got, *w), "{shape:?} at {}: {got} != {w}", base + i as f32 * 0.25);
                }
            }
        }
        // The smooth shapes never jump across the cycle boundary.
        for shape in [PingPong, Sine, Random { seed: 7 }] {
            assert!((shape.eval(4.0 - 1e-3) - shape.eval(4.0)).abs() < 0.02, "{shape:?} jumps");
        }
    }

    #[test]
    fn random_shape_is_pure_bounded_and_seeded() {
        let r = Shape::Random { seed: 1 };
        let mut distinct = std::collections::HashSet::new();
        for i in 0..400 {
            let pos = i as f32 * 0.137 - 10.0;
            let v = r.eval(pos);
            assert!((0.0..=1.0).contains(&v), "out of range at {pos}: {v}");
            assert_eq!(v, r.eval(pos), "not a pure function of position");
            distinct.insert((r.eval(pos.floor()) * 1e4) as i32);
        }
        assert!(distinct.len() > 10, "targets don't vary per cycle");
        // Lands exactly on each cycle's target at the boundary.
        assert!(close(r.eval(5.0), hash_unit(5, 1)));
        assert!(close(r.eval(5.5), 0.5 * (hash_unit(5, 1) + hash_unit(6, 1))));
        let other = Shape::Random { seed: 2 };
        assert!((0..8).any(|k| r.eval(k as f32) != other.eval(k as f32)), "seed ignored");
    }

    #[test]
    fn shape_parses_defaults_and_rejects() {
        let p = |v: serde_json::Value| DriverSpec::parse(&v);
        // Back-compat: no shape = the old saw, label unchanged.
        let d = p(serde_json::json!({"driver": "clock.bars", "n": 4})).unwrap();
        assert!(matches!(d, DriverSpec::ClockBars { shape: Shape::Saw, .. }));
        assert_eq!(d.describe(), "clock.bars(4)");
        let d = p(serde_json::json!({"driver": "clock.beats", "n": 2, "shape": "pingpong"})).unwrap();
        assert_eq!(d.describe(), "clock.beats(2) pingpong");
        let d = p(serde_json::json!({"driver": "clock.phase", "rate": 0.5, "shape": "random", "seed": 9}))
            .unwrap();
        assert!(matches!(d, DriverSpec::ClockPhase { shape: Shape::Random { seed: 9 }, .. }));
        let err = p(serde_json::json!({"driver": "clock.bars", "shape": "wobbly"})).unwrap_err();
        assert!(err.to_string().contains("pingpong"), "{err}");
        let err = p(serde_json::json!({"driver": "audio.band", "band": "low", "shape": "sine"}))
            .unwrap_err();
        assert!(err.to_string().contains("range"), "{err}");
        assert!(p(serde_json::json!({"driver": "audio.band", "band": "low", "shape": null})).is_ok());
    }

    #[test]
    fn clip_energy_needs_a_target_and_a_known_feature() {
        let p = |v: serde_json::Value| DriverSpec::parse(&v);
        assert!(p(serde_json::json!({"driver": "clip.energy"})).is_err());
        assert!(p(serde_json::json!({"driver": "clip.energy", "target": "a", "feature": "loudness"})).is_err());
        let d = p(serde_json::json!({"driver": "clip.energy", "target": "group:a", "feature": "warmth"})).unwrap();
        assert_eq!(d.describe(), "clip.energy(group:a warmth)");
    }

    #[test]
    fn shaped_clock_maps_through_range() {
        let v = ScalarValue::parse(&serde_json::json!({
            "driver": "clock.bars", "n": 1, "shape": "pingpong", "range": [0.2, 1.0]
        }))
        .unwrap();
        let sliders = SliderBank::default();
        let audio = AudioFeatures::new();
        let mut t = Transport::new(120.0); // 1 bar = 2 s
        let at = |t: &Transport| v.eval(&t.frame_context(&audio, &sliders, 1.0));
        assert!(close(at(&t), 0.2)); // bar line = rest
        t.step_by(1.0, 1.0); // half a bar = peak
        assert!(close(at(&t), 1.0));
        t.step_by(0.5, 1.0); // three quarters = halfway back down
        assert!(close(at(&t), 0.6));
        assert_eq!(v.describe(), "clock.bars(1) pingpong → 0.2..1");
    }

    #[test]
    fn held_clock_stands_still_and_offset_resumes_there() {
        let audio = AudioFeatures::new();
        let sliders = SliderBank::default();
        let mut t = Transport::new(120.0); // 1 bar = 2 s
        let at = |v: &ScalarValue, t: &Transport| v.eval(&t.frame_context(&audio, &sliders, 1.0));
        let p = |j: serde_json::Value| ScalarValue::parse(&j).unwrap();
        let held = p(serde_json::json!({"driver": "clock.bars", "n": 1, "shape": "saw", "hold": 0.25}));
        assert!(close(at(&held, &t), 0.25));
        t.step_by(1.5, 1.0); // the transport moves on (0.75 bar) ...
        assert!(close(at(&held, &t), 0.25)); // ... the held clock doesn't
        assert!(held.describe().ends_with("paused"));
        // Play: offset = hold − now's position, so it picks up at 0.25 and runs on.
        let resumed = p(serde_json::json!({"driver": "clock.bars", "n": 1, "shape": "saw", "offset": 0.25 - 0.75}));
        assert!(close(at(&resumed, &t), 0.25));
        t.step_by(0.5, 1.0);
        assert!(close(at(&resumed, &t), 0.5));
    }

    #[test]
    fn audio_listen_scales_audio_drivers_only() {
        let audio = AudioFeatures::new();
        let sliders = SliderBank::new();
        let t = Transport::new(120.0);
        let ctx = t.frame_context(&audio, &sliders, 0.0);
        // Bands are 0 on null audio anyway; the point is the scaling path
        // compiles and clock drivers ignore the listen master.
        assert_eq!(ctx.band(AudioBand::Low), 0.0);
        let clock = DriverSpec::ClockPhase { rate: 1.0, shape: Shape::Saw, at: ClockAt::default() };
        let _ = clock.eval(&ctx);
    }
}

#[cfg(test)]
mod rate_gate_tests {
    use super::*;

    /// Slots a `hz` gate fires over 60 s of a `display_hz` loop, and the
    /// longest run of ticks between two of them.
    fn run(hz: u32, display_hz: f64, jitter_ms: f64) -> (u32, u32) {
        let mut gate = RateGate::default();
        gate.set_hz(hz);
        let t0 = Instant::now();
        let ticks = (60.0 * display_hz) as u32;
        let (mut fired, mut gap, mut max_gap) = (0, 0, 0);
        for i in 0..ticks {
            let wobble = if i % 2 == 0 { jitter_ms } else { 0.0 };
            let at = t0 + Duration::from_secs_f64(i as f64 / display_hz + wobble / 1000.0);
            gap += 1;
            if gate.due(at) {
                fired += 1;
                max_gap = max_gap.max(gap);
                gap = 0;
            }
        }
        (fired, max_gap)
    }

    #[test]
    fn each_rate_averages_its_target_on_an_even_cadence() {
        // (rate, display, longest gap in refreshes)
        for (hz, display, longest) in [(24, 60.0, 3), (24, 120.0, 5)] {
            let (fired, max_gap) = run(hz, display, 0.5);
            let want = 60 * hz as i32;
            assert!((fired as i32 - want).abs() <= 2, "{hz} on {display}: fired {fired}, want {want}");
            assert!(max_gap <= longest, "{hz} on {display}: gap {max_gap} > {longest}");
        }
    }

    #[test]
    fn a_stall_restarts_the_grid_instead_of_bursting() {
        let mut gate = RateGate::default();
        gate.set_hz(30);
        let t0 = Instant::now();
        assert!(gate.due(t0));
        let late = t0 + Duration::from_secs(1);
        assert!(gate.due(late));
        assert!(!gate.due(late + Duration::from_millis(17)));
    }

    #[test]
    fn no_rate_is_always_due() {
        let mut gate = RateGate::default();
        let t = Instant::now();
        assert!(gate.due(t) && gate.due(t));
    }
}
