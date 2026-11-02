//! OSC receiver — pulls per-frame audio features from the standalone
//! Realtime Audio Feature Server (Python, separate process). See
//! `Realtime_PyAudio_FFT/README.md` for the wire contract. We bind a UDP
//! socket on the configured port, decode rosc packets on a dedicated
//! thread, and write into `AudioFeatures` via relaxed atomic stores. The
//! render thread never blocks.
//!
//! Lifecycle: socket is bound at startup whether or not the server is
//! running. Packets flow when the server is up; atomics freeze when it's
//! down. Restart in either direction is invisible to the rest of the
//! engine — the only side-effect is a single watchdog log line per
//! fresh ↔ stale transition (see `audio_refactor_plan.md` §3.1).
//! Dropping the `OscListener` stops the thread and releases the port, so an
//! embedding host can tear one engine down and boot another in-process.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

/// Shared atomic snapshot of the latest audio features ingested over OSC.
/// f32 fields stored as `AtomicU32` bit patterns so the render thread can
/// load them without locks.
pub struct AudioFeatures {
    /// From `/audio/meta`; diagnostic only (not used in render math today).
    sample_rate: AtomicU32,
    /// `/audio/lmh` args — already auto-scaled by the server into ~[0, 1].
    band_low: AtomicU32,
    band_mid: AtomicU32,
    band_high: AtomicU32,
    /// Engine-local millisecond timestamps stamped on `/audio/onset/<band>`.
    onset_low_ms: AtomicU64,
    onset_mid_ms: AtomicU64,
    onset_high_ms: AtomicU64,
    /// Engine-local ms of the most-recently-dispatched OSC packet. Powers
    /// the fresh ↔ stale watchdog in the recv loop. `0` until the first
    /// packet arrives.
    last_packet_ms: AtomicU64,
    /// Every feature the server has broadcast so far, learned from the wire:
    /// a new `/audio/...` address needs no engine change to become a
    /// modulation source (`audio.feature` driver, `audio_features` channel).
    features: RwLock<HashMap<String, Feature>>,
    /// Bumped when `features` gains or reshapes an entry.
    features_rev: AtomicU64,
    start: Instant,
}

/// More values than this on one address is a spectrum (`/audio/fft`), not
/// something to route onto a dial.
const MAX_FEATURE_VALUES: usize = 8;

#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FeatureKind {
    /// Floats, updated continuously (`/audio/lmh`).
    Level,
    /// No args or a single integer, sent only when it fires (`/audio/onset/low 1`).
    Event,
}

/// One entry of the `audio_features` telemetry channel.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct FeatureInfo {
    pub addr: String,
    pub kind: FeatureKind,
    /// Values per message: an `audio.feature` driver's `index` is below this.
    pub count: usize,
}

struct Feature {
    kind: FeatureKind,
    slots: Vec<FeatureSlot>,
}

/// One value of a feature. Written by the OSC thread only.
struct FeatureSlot {
    value: AtomicU32,
    /// The range seen so far, for a feature that doesn't send 0..1.
    lo: AtomicU32,
    hi: AtomicU32,
    /// When an event last fired (engine-local ms).
    stamp_ms: AtomicU64,
}

impl FeatureSlot {
    fn new() -> Self {
        Self {
            value: AtomicU32::new(0f32.to_bits()),
            lo: AtomicU32::new(f32::INFINITY.to_bits()),
            hi: AtomicU32::new(f32::NEG_INFINITY.to_bits()),
            stamp_ms: AtomicU64::new(0),
        }
    }

    fn store(&self, v: f32) {
        if !v.is_finite() {
            return;
        }
        self.value.store(v.to_bits(), Ordering::Relaxed);
        if v < f32::from_bits(self.lo.load(Ordering::Relaxed)) {
            self.lo.store(v.to_bits(), Ordering::Relaxed);
        }
        if v > f32::from_bits(self.hi.load(Ordering::Relaxed)) {
            self.hi.store(v.to_bits(), Ordering::Relaxed);
        }
    }

    /// The value as a modulation reads it: 0..1 as sent; anything that leaves
    /// that range (a BPM, a frequency in Hz) scales by what it has shown so far.
    fn level(&self) -> f32 {
        let v = f32::from_bits(self.value.load(Ordering::Relaxed));
        let lo = f32::from_bits(self.lo.load(Ordering::Relaxed));
        let hi = f32::from_bits(self.hi.load(Ordering::Relaxed));
        if lo >= 0.0 && hi <= 1.0 {
            return v;
        }
        ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)
    }
}

fn decay_envelope(stamp_ms: u64, now_ms: u64, decay_seconds: f32) -> f32 {
    if stamp_ms == 0 {
        return 0.0;
    }
    let dt_s = (now_ms.saturating_sub(stamp_ms) as f32) * 1e-3;
    (-dt_s / decay_seconds.max(1e-3)).exp().clamp(0.0, 1.0)
}

impl AudioFeatures {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            sample_rate: AtomicU32::new(0),
            band_low: AtomicU32::new(0),
            band_mid: AtomicU32::new(0),
            band_high: AtomicU32::new(0),
            onset_low_ms: AtomicU64::new(0),
            onset_mid_ms: AtomicU64::new(0),
            onset_high_ms: AtomicU64::new(0),
            last_packet_ms: AtomicU64::new(0),
            features: RwLock::new(HashMap::new()),
            features_rev: AtomicU64::new(0),
            start: Instant::now(),
        })
    }

    pub fn band(&self, band: AudioBand) -> f32 {
        let raw = match band {
            AudioBand::Low => self.band_low.load(Ordering::Relaxed),
            AudioBand::Mid => self.band_mid.load(Ordering::Relaxed),
            AudioBand::High => self.band_high.load(Ordering::Relaxed),
        };
        f32::from_bits(raw)
    }

    /// Returns a decaying onset envelope in [0,1]. 1.0 right after the
    /// trigger fires, exponentially decays with the given time constant.
    /// Matches the prior cpal-driven shape so shaders need no changes.
    pub fn onset_envelope(&self, band: AudioBand, decay_seconds: f32) -> f32 {
        let stamp = match band {
            AudioBand::Low => self.onset_low_ms.load(Ordering::Relaxed),
            AudioBand::Mid => self.onset_mid_ms.load(Ordering::Relaxed),
            AudioBand::High => self.onset_high_ms.load(Ordering::Relaxed),
        };
        decay_envelope(stamp, self.now_ms(), decay_seconds)
    }

    /// An `audio.feature` driver's raw reading. 0 until the address has been
    /// heard (or when `index` is past what it sends).
    pub fn feature(&self, addr: &str, index: usize, decay_seconds: f32) -> f32 {
        let map = self.features.read().expect("audio features lock");
        let Some(feature) = map.get(addr) else {
            return 0.0;
        };
        let Some(slot) = feature.slots.get(index) else {
            return 0.0;
        };
        match feature.kind {
            FeatureKind::Level => slot.level(),
            FeatureKind::Event => {
                decay_envelope(slot.stamp_ms.load(Ordering::Relaxed), self.now_ms(), decay_seconds)
            }
        }
    }

    /// Changes whenever [`Self::feature_list`] would.
    pub fn features_rev(&self) -> u64 {
        self.features_rev.load(Ordering::Relaxed)
    }

    /// Everything heard so far, sorted by address.
    pub fn feature_list(&self) -> Vec<FeatureInfo> {
        let map = self.features.read().expect("audio features lock");
        let mut list: Vec<FeatureInfo> = map
            .iter()
            .map(|(addr, f)| FeatureInfo { addr: addr.clone(), kind: f.kind, count: f.slots.len() })
            .collect();
        list.sort_by(|a, b| a.addr.cmp(&b.addr));
        list
    }

    /// Learn and record one message. Allocation-free once the address is known
    /// (this runs at the server's block rate).
    fn observe(&self, addr: &str, args: &[rosc::OscType]) {
        if !addr.starts_with("/audio/") || addr == "/audio/meta" || args.len() > MAX_FEATURE_VALUES {
            return;
        }
        let kind = match args {
            [] | [rosc::OscType::Int(_) | rosc::OscType::Long(_) | rosc::OscType::Bool(_)] => FeatureKind::Event,
            _ if args.iter().all(|a| arg_f32(a).is_some()) => FeatureKind::Level,
            _ => return,
        };
        let count = args.len().max(1);
        let known = |f: &Feature| f.kind == kind && f.slots.len() == count;
        {
            let map = self.features.read().expect("audio features lock");
            if let Some(f) = map.get(addr).filter(|f| known(f)) {
                self.record(f, args);
                return;
            }
        }
        let mut map = self.features.write().expect("audio features lock");
        let f = Feature { kind, slots: (0..count).map(|_| FeatureSlot::new()).collect() };
        self.record(&f, args);
        log::info!("OSC: new audio feature {addr} ({kind:?}, {count} value(s))");
        map.insert(addr.to_string(), f);
        self.features_rev.fetch_add(1, Ordering::Relaxed);
    }

    fn record(&self, feature: &Feature, args: &[rosc::OscType]) {
        match feature.kind {
            FeatureKind::Level => {
                for (slot, arg) in feature.slots.iter().zip(args) {
                    if let Some(v) = arg_f32(arg) {
                        slot.store(v);
                    }
                }
            }
            FeatureKind::Event => feature.slots[0].stamp_ms.store(self.now_ms().max(1), Ordering::Relaxed),
        }
    }

    /// True if a packet arrived in the last `stale_after_ms` ms.
    pub fn is_fresh(&self, stale_after_ms: u64) -> bool {
        let stamp = self.last_packet_ms.load(Ordering::Relaxed);
        if stamp == 0 {
            return false;
        }
        self.now_ms().saturating_sub(stamp) <= stale_after_ms
    }

    /// Engine-local timestamp of the most-recently-dispatched OSC packet
    /// (millis since `AudioFeatures::new`). `0` until the first packet
    /// arrives. Used by the Phase 4 audio_freshness telemetry channel.
    pub fn last_packet_ms(&self) -> u64 {
        self.last_packet_ms.load(Ordering::Relaxed)
    }

    /// Age of the newest OSC packet in ms (`None` until the first one) —
    /// the perf monitor's `osc→tick` latency, read at tick time.
    pub fn packet_age_ms(&self) -> Option<u64> {
        let stamp = self.last_packet_ms.load(Ordering::Relaxed);
        (stamp != 0).then(|| self.now_ms().saturating_sub(stamp))
    }

    /// `/audio/meta`-reported sample rate. `0` until the audio server sends
    /// one. Diagnostic-only; not used in render math.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Relaxed)
    }

    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn store_f32(&self, slot: &AtomicU32, value: f32) {
        slot.store(value.to_bits(), Ordering::Relaxed);
    }

    fn stamp_onset_ms(&self, slot: &AtomicU64) {
        // No refractory clamp here — the server already enforces per-band
        // refractory windows. Trust the wire.
        let now_ms = self.now_ms().max(1);
        slot.store(now_ms, Ordering::Relaxed);
    }

    fn mark_packet(&self) {
        let now_ms = self.now_ms().max(1);
        self.last_packet_ms.store(now_ms, Ordering::Relaxed);
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioBand {
    Low,
    Mid,
    High,
}

impl AudioBand {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "mid" => Some(Self::Mid),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Owns the recv thread. Dropped when the engine shuts down. The thread
/// itself runs the OS event loop on UDP recv and never exits during normal
/// operation — we rely on process exit to clean it up.
pub struct OscListener {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for OscListener {
    /// Stop + join (≤ one 250 ms read tick) so the UDP port is free when
    /// this returns — a re-rooted in-process engine binds it again.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Bind the UDP socket + spawn the recv thread. Failure is informational:
/// the render path keeps running with zeroed features so a busy port or a
/// permission denial doesn't take the projector down.
pub fn try_spawn(state: Arc<AudioFeatures>, addr: SocketAddr) -> Option<OscListener> {
    match spawn(state, addr) {
        Ok(listener) => {
            log::info!("OSC listening on {addr} (waiting for packets…)");
            Some(listener)
        }
        Err(err) => {
            log::warn!("OSC disabled: {err:#}");
            None
        }
    }
}

fn spawn(state: Arc<AudioFeatures>, addr: SocketAddr) -> Result<OscListener> {
    let socket = UdpSocket::bind(addr).with_context(|| format!("binding UDP {addr}"))?;
    socket
        .set_read_timeout(Some(Duration::from_millis(250)))
        .context("setting socket read timeout")?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let join = thread::Builder::new()
        .name("osc-recv".into())
        .spawn(move || recv_loop(state, socket, stop_c))
        .context("spawning osc-recv thread")?;

    Ok(OscListener {
        stop,
        join: Some(join),
    })
}

fn recv_loop(state: Arc<AudioFeatures>, socket: UdpSocket, stop: Arc<AtomicBool>) {
    let mut buf = [0u8; 8192]; // rosc decode_udp expects a contiguous packet
    let mut was_fresh = false;
    let mut cpu = crate::perf::ThreadCpu::register("osc-recv");
    while !stop.load(Ordering::Relaxed) {
        cpu.tick();
        match socket.recv_from(&mut buf) {
            Ok((n, _peer)) => match rosc::decoder::decode_udp(&buf[..n]) {
                Ok((_, rosc::OscPacket::Message(msg))) => dispatch(&state, &msg),
                Ok((_, rosc::OscPacket::Bundle(bundle))) => dispatch_bundle(&state, &bundle),
                Err(e) => log::trace!("osc decode: {e}"),
            },
            Err(e)
                if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
            {
                // Tick: no packet this interval, fall through to watchdog edge check.
            }
            Err(e) => {
                log::warn!("osc recv: {e}");
                thread::sleep(Duration::from_millis(50));
            }
        }

        // Watchdog: one log line per fresh ↔ stale transition.
        let fresh = state.is_fresh(2_000);
        if fresh != was_fresh {
            if fresh {
                log::info!("OSC: connected (packets arriving)");
            } else if state.last_packet_ms.load(Ordering::Relaxed) != 0 {
                log::warn!(
                    "OSC: stale (no packets for >2s) — is the audio server running?"
                );
            }
            was_fresh = fresh;
        }
    }
}

fn dispatch_bundle(state: &AudioFeatures, bundle: &rosc::OscBundle) {
    for packet in &bundle.content {
        match packet {
            rosc::OscPacket::Message(m) => dispatch(state, m),
            rosc::OscPacket::Bundle(b) => dispatch_bundle(state, b),
        }
    }
}

fn dispatch(state: &AudioFeatures, msg: &rosc::OscMessage) {
    state.mark_packet();
    state.observe(&msg.addr, &msg.args);
    // The dedicated fields behind `audio.band` / `audio.onset` and the shaders'
    // FrameState. Everything else reaches the render side through `observe`.
    match msg.addr.as_str() {
        "/audio/lmh" => {
            if let (Some(low), Some(mid), Some(high)) = (
                msg.args.first().and_then(arg_f32),
                msg.args.get(1).and_then(arg_f32),
                msg.args.get(2).and_then(arg_f32),
            ) {
                state.store_f32(&state.band_low, low);
                state.store_f32(&state.band_mid, mid);
                state.store_f32(&state.band_high, high);
            } else {
                log::trace!("/audio/lmh: expected 3 floats, got {:?}", msg.args);
            }
        }
        "/audio/onset/low" => state.stamp_onset_ms(&state.onset_low_ms),
        "/audio/onset/mid" => state.stamp_onset_ms(&state.onset_mid_ms),
        "/audio/onset/high" => state.stamp_onset_ms(&state.onset_high_ms),
        "/audio/meta" => {
            if let Some(sr) = msg.args.first().and_then(arg_i32) {
                let prev = state.sample_rate.swap(sr as u32, Ordering::Relaxed);
                if prev != sr as u32 {
                    log::info!("OSC /audio/meta: sample_rate = {sr} Hz");
                }
            }
        }
        _ => {}
    }
}

fn arg_f32(t: &rosc::OscType) -> Option<f32> {
    match t {
        rosc::OscType::Float(v) => Some(*v),
        rosc::OscType::Double(v) => Some(*v as f32),
        rosc::OscType::Int(v) => Some(*v as f32),
        _ => None,
    }
}

fn arg_i32(t: &rosc::OscType) -> Option<i32> {
    match t {
        rosc::OscType::Int(v) => Some(*v),
        rosc::OscType::Long(v) => Some(*v as i32),
        rosc::OscType::Float(v) => Some(*v as i32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(addr: &str, args: Vec<rosc::OscType>) -> rosc::OscMessage {
        rosc::OscMessage {
            addr: addr.to_string(),
            args,
        }
    }

    #[test]
    fn lmh_updates_band_atomics() {
        let state = AudioFeatures::new();
        dispatch(
            &state,
            &msg(
                "/audio/lmh",
                vec![
                    rosc::OscType::Float(0.25),
                    rosc::OscType::Float(0.50),
                    rosc::OscType::Float(0.75),
                ],
            ),
        );
        assert!((state.band(AudioBand::Low) - 0.25).abs() < 1e-6);
        assert!((state.band(AudioBand::Mid) - 0.50).abs() < 1e-6);
        assert!((state.band(AudioBand::High) - 0.75).abs() < 1e-6);
        assert!(state.last_packet_ms.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn onset_stamps_and_envelope_decays() {
        let state = AudioFeatures::new();
        // Fresh state — envelope is zero before any onset arrives.
        assert_eq!(state.onset_envelope(AudioBand::Low, 0.1), 0.0);
        dispatch(&state, &msg("/audio/onset/low", vec![rosc::OscType::Int(1)]));
        // Right after the trigger, envelope should be ~1.0 (some sub-ms drift OK).
        let v = state.onset_envelope(AudioBand::Low, 0.5);
        assert!(v > 0.95, "expected near 1.0 right after trigger, got {v}");
    }

    #[test]
    fn meta_records_sample_rate() {
        let state = AudioFeatures::new();
        dispatch(&state, &msg("/audio/meta", vec![rosc::OscType::Int(48_000)]));
        assert_eq!(state.sample_rate.load(Ordering::Relaxed), 48_000);
    }

    #[test]
    fn features_are_learned_from_the_wire() {
        use rosc::OscType::{Float, Int};
        let state = AudioFeatures::new();
        assert!(state.feature_list().is_empty());
        dispatch(&state, &msg("/audio/lmh", vec![Float(0.1), Float(0.2), Float(0.3)]));
        dispatch(&state, &msg("/audio/onset/low", vec![Int(1)]));
        dispatch(&state, &msg("/audio/flux", vec![Float(0.5)]));
        // Not features: the metadata, a spectrum, another app's address.
        dispatch(&state, &msg("/audio/meta", vec![Int(48_000)]));
        dispatch(&state, &msg("/audio/fft", vec![Float(0.1); 64]));
        dispatch(&state, &msg("/other/thing", vec![Float(0.1)]));
        let list = state.feature_list();
        let names: Vec<_> = list.iter().map(|f| (f.addr.as_str(), f.kind, f.count)).collect();
        assert_eq!(
            names,
            [
                ("/audio/flux", FeatureKind::Level, 1),
                ("/audio/lmh", FeatureKind::Level, 3),
                ("/audio/onset/low", FeatureKind::Event, 1),
            ]
        );
    }

    #[test]
    fn features_rev_moves_only_when_the_list_changes() {
        let state = AudioFeatures::new();
        dispatch(&state, &msg("/audio/flux", vec![rosc::OscType::Float(0.5)]));
        let rev = state.features_rev();
        dispatch(&state, &msg("/audio/flux", vec![rosc::OscType::Float(0.6)]));
        assert_eq!(state.features_rev(), rev);
        dispatch(&state, &msg("/audio/flux", vec![rosc::OscType::Float(0.6), rosc::OscType::Float(0.7)]));
        assert_ne!(state.features_rev(), rev);
    }

    #[test]
    fn feature_reads_level_by_index_and_event_as_envelope() {
        use rosc::OscType::{Float, Int};
        let state = AudioFeatures::new();
        assert_eq!(state.feature("/audio/lmh", 0, 0.1), 0.0);
        dispatch(&state, &msg("/audio/lmh", vec![Float(0.1), Float(0.2), Float(0.3)]));
        assert!((state.feature("/audio/lmh", 2, 0.1) - 0.3).abs() < 1e-6);
        assert_eq!(state.feature("/audio/lmh", 3, 0.1), 0.0);
        dispatch(&state, &msg("/audio/drop", vec![Int(1)]));
        assert!(state.feature("/audio/drop", 0, 0.5) > 0.95);
    }

    #[test]
    fn feature_outside_unit_range_scales_by_what_it_has_shown() {
        use rosc::OscType::Float;
        let state = AudioFeatures::new();
        for v in [100.0, 200.0, 150.0] {
            dispatch(&state, &msg("/audio/centroid", vec![Float(v)]));
        }
        assert!((state.feature("/audio/centroid", 0, 0.1) - 0.5).abs() < 1e-6);
    }
}
