//! Clip sound: the clip on the wall plays its file's own audio track through a speaker.
//!
//! The picture leads. Once per tick the render thread says which clip sounds and where its
//! playhead is ([`ClipSound::tick`]); the audio callback follows that and never drives it. The
//! render thread only ever `try_lock`s, and nothing here reaches it: no file, no device, no speaker
//! and a dead sound thread all end as silence with the picture running.
//!
//! **Which clips sound:** the paths the desk sent with `sound.clips` (the decks marked ♪), on the live
//! leg, one at a time (the newest wins), once per firing: a clip that loops is silent after its
//! first pass until it is fired, retriggered or sought again. Reverse and held clips are silent.
//!
//! **Volume** 0 = off, the default: no thread starts and no device opens. The speaker is the
//! system's output at the moment the volume leaves 0, held by name from then on (`session.json`), so an
//! unplugged one goes silent and comes back, and never falls over to the laptop's own.
//!
//! Playing needs the `clip-sound` cargo feature (the app has it); headless builds have no audio
//! dependency.

// Without the feature only the bookkeeping runs.
#![cfg_attr(not(feature = "clip-sound"), allow(dead_code))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use anyhow::Result;

use crate::video::{read_sound, Sound};

/// Every clip is brought to this loudness (integrated, BS.1770): generated clips differ by 25 dB.
const TARGET_LUFS: f64 = -16.0;
/// A quiet clip is raised at most this far, and never so far that its peak passes `PEAK`.
const MAX_BOOST_DB: f64 = 12.0;
const PEAK: f64 = 0.89;
const FADE_IN_SEC: f64 = 0.03;
const FADE_OUT_SEC: f64 = 0.15;
/// Further than this from the picture (a seek, a hitch): jump, crossfaded. Closer: catch up by a
/// pitch change too small to hear. Loose on purpose: a jump is heard, 100 ms at a facade isn't.
const JUMP_SEC: f64 = 0.12;
const MAX_NUDGE: f64 = 0.01;
/// How long the pitch takes to follow the speed: a ridden fader glides instead of stepping per frame.
const GLIDE_SEC: f64 = 0.03;
/// The render thread hasn't said anything for this long: silence.
const STALE_SEC: f64 = 1.5;

/// One clip playing on the wall this tick, as the plan sees it.
pub struct Playing<'a> {
    pub layer: &'a str,
    pub path: &'a Path,
    /// The raw playhead (unwrapped) and how much of it one pass takes, seconds.
    pub raw: f64,
    pub pass_sec: f64,
    /// Where that is in the clip, seconds.
    pub position: f64,
    /// Clip seconds per leg-clock second; 0 when paused.
    pub rate: f64,
    /// A jump of the playhead beyond this is a seek or a retrigger.
    pub refire_sec: f64,
    /// The layer's fader; 0 when it doesn't draw.
    pub gain: f32,
}

/// What the callback should be playing, as of `at`.
#[derive(Clone)]
struct Cue {
    /// New for every firing.
    id: u64,
    path: Arc<Path>,
    position: f64,
    at: Instant,
    rate: f64,
    gain: f32,
}

/// A clip on the wall, followed from tick to tick to know when its first pass is over.
struct Followed {
    layer: String,
    path: Arc<Path>,
    raw: f64,
    /// The pass it arrived in: a cued clip may have looped in the draft before its TAKE.
    pass: f64,
    id: u64,
    seen: bool,
}

#[derive(Default)]
struct Follow {
    clips: Vec<Followed>,
    last: Option<Instant>,
    next_id: u64,
}

struct Shared {
    volume: AtomicU32,
    clips: Mutex<HashSet<PathBuf>>,
    cue: Mutex<Option<Cue>>,
    speaker: Mutex<Option<String>>,
    /// The speaker is open and playing.
    open: AtomicBool,
    quit: AtomicBool,
}

/// One `Arc` shared by `Core` and the RPC context.
pub struct ClipSound {
    shared: Arc<Shared>,
    follow: Mutex<Follow>,
    started: AtomicBool,
    /// `open` as last reported ([`Self::status_changed`]).
    reported: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl ClipSound {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared {
                volume: AtomicU32::new(0),
                clips: Mutex::default(),
                cue: Mutex::default(),
                speaker: Mutex::default(),
                open: AtomicBool::new(false),
                quit: AtomicBool::new(false),
            }),
            follow: Mutex::default(),
            started: AtomicBool::new(false),
            reported: AtomicBool::new(false),
        })
    }

    pub fn volume(&self) -> f32 {
        self.shared.volume()
    }

    /// The fader, 0..=1. Leaving 0 takes the system's output of that moment as the speaker.
    pub fn set_volume(&self, volume: f32) -> f32 {
        let v = if volume.is_finite() { volume.clamp(0.0, 1.0) } else { 0.0 };
        if v > 0.0 && self.volume() == 0.0 {
            *lock(&self.shared.speaker) = None;
        }
        self.store(v);
        v
    }

    /// From the session: the saved speaker, waited for when it isn't there.
    pub fn restore(&self, volume: f32, speaker: Option<String>) {
        *lock(&self.shared.speaker) = speaker;
        self.store(if volume.is_finite() { volume.clamp(0.0, 1.0) } else { 0.0 });
    }

    fn store(&self, v: f32) {
        self.shared.volume.store(v.to_bits(), Ordering::Relaxed);
        if v > 0.0 && !self.started.swap(true, Ordering::Relaxed) {
            start(Arc::clone(&self.shared));
        }
    }

    pub fn speaker(&self) -> Option<String> {
        lock(&self.shared.speaker).clone()
    }

    pub fn open(&self) -> bool {
        self.shared.open.load(Ordering::Relaxed)
    }

    /// `sound.clips`: the files that may be heard.
    pub fn set_clips(&self, clips: HashSet<PathBuf>) {
        *lock(&self.shared.clips) = clips;
    }

    /// The speaker came or went since the last call.
    pub fn status_changed(&self) -> bool {
        let open = self.open();
        self.reported.swap(open, Ordering::Relaxed) != open
    }

    /// Render thread, once per tick: the clips on the wall (`playing` calls back with each), the leg's
    /// `speed` master, and whether the wall is dark. One atomic load while the sound is off.
    pub fn tick(&self, speed: f32, dark: bool, playing: impl FnOnce(&mut dyn FnMut(Playing))) {
        if self.volume() == 0.0 {
            return;
        }
        let (Ok(mut follow), Ok(clips)) = (self.follow.try_lock(), self.shared.clips.try_lock()) else { return };
        let cue = follow.step(Instant::now(), speed as f64, |visit| {
            playing(&mut |p| {
                if clips.contains(p.path) {
                    visit(p)
                }
            })
        });
        if let Ok(mut shared) = self.shared.cue.try_lock() {
            *shared = cue.map(|c| Cue { gain: if dark { 0.0 } else { c.gain }, ..c });
        }
    }
}

impl Drop for ClipSound {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
    }
}

impl Shared {
    fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Ordering::Relaxed))
    }
}

impl Follow {
    /// The clip to hear now: of those still in their first pass, the last one fired.
    fn step(&mut self, now: Instant, speed: f64, playing: impl FnOnce(&mut dyn FnMut(Playing))) -> Option<Cue> {
        let dt = self.last.replace(now).map_or(0.0, |last| (now - last).as_secs_f64());
        let Self { clips, next_id, .. } = self;
        clips.iter_mut().for_each(|c| c.seen = false);
        let mut best: Option<Cue> = None;
        playing(&mut |p| {
            let rate = p.rate * speed;
            // A hair of slack: a clip can arrive just before its own start.
            let pass = ((p.raw + 0.1) / p.pass_sec).floor();
            let known = clips.iter_mut().find(|c| c.layer == p.layer && *c.path == *p.path);
            let clip = match known {
                Some(c) => {
                    // Sought or retriggered: as good as fired again.
                    if (p.raw - (c.raw + dt * rate)).abs() > p.refire_sec {
                        (c.pass, c.id) = (pass, *next_id);
                        *next_id += 1;
                    }
                    c
                }
                None => {
                    clips.push(Followed { layer: p.layer.to_string(), path: p.path.into(), raw: 0.0, pass, id: *next_id, seen: true });
                    *next_id += 1;
                    clips.last_mut().expect("just pushed")
                }
            };
            (clip.raw, clip.seen) = (p.raw, true);
            let first_pass = (p.raw / p.pass_sec).floor() <= clip.pass;
            if first_pass && best.as_ref().is_none_or(|b| b.id < clip.id) {
                best = Some(Cue { id: clip.id, path: Arc::clone(&clip.path), position: p.position, at: now, rate, gain: p.gain });
            }
        });
        clips.retain(|c| c.seen);
        best
    }
}

/// A clip's sound in memory, with the gain that brings it to [`TARGET_LUFS`].
struct Track {
    path: Arc<Path>,
    sound: Sound,
    gain: f32,
}

impl Track {
    fn load(path: &Arc<Path>) -> Result<Option<Self>> {
        Ok(read_sound(path)?.map(|sound| Self { path: Arc::clone(path), gain: level_gain(&sound), sound }))
    }

    /// Left and right at `t` seconds, for an output that moves `step` seconds a sample; silent outside
    /// the clip, faded over its last moments so a film cut off mid-sound doesn't click.
    fn at(&self, t: f64, step: f64) -> [f32; 2] {
        // Sped up, the output skips over samples: average what it passes, or the top folds back as hiss.
        let n = (step * self.sound.rate as f64).ceil().clamp(1.0, 16.0) as usize;
        let mut sum = [0.0; 2];
        for i in 0..n {
            let s = self.sample(t + step * i as f64 / n as f64);
            (sum[0], sum[1]) = (sum[0] + s[0], sum[1] + s[1]);
        }
        sum.map(|x| x / n as f32)
    }

    fn sample(&self, t: f64) -> [f32; 2] {
        let s = &self.sound;
        let x = t * s.rate as f64;
        let frames = s.samples.len() / s.channels;
        if x < 0.0 || x as usize + 1 >= frames {
            return [0.0; 2];
        }
        let (i, f) = (x as usize, x.fract() as f32);
        let tail = ((frames as f64 - x) / (FADE_IN_SEC * s.rate as f64)).min(1.0) as f32;
        let one = |c: usize| {
            let (a, b) = (s.samples[i * s.channels + c] as f32, s.samples[(i + 1) * s.channels + c] as f32);
            (a + (b - a) * f) / 32768.0 * self.gain * tail
        };
        [one(0), one(1.min(s.channels - 1))]
    }
}

/// What to multiply a clip by so it lands on [`TARGET_LUFS`].
fn level_gain(sound: &Sound) -> f32 {
    let Some(lufs) = loudness(sound) else { return 1.0 };
    let peak = sound.samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0) as f64 / 32768.0;
    let gain = 10f64.powf((TARGET_LUFS - lufs).min(MAX_BOOST_DB) / 20.0);
    gain.min(PEAK / peak.max(1e-6)) as f32
}

/// Integrated loudness (ITU-R BS.1770: K-weighting, 400 ms blocks, both gates). `None` = silence.
fn loudness(sound: &Sound) -> Option<f64> {
    let fs = sound.rate as f64;
    let filter = |f0: f64, q: f64| {
        let k = (std::f64::consts::PI * f0 / fs).tan();
        let a0 = 1.0 + k / q + k * k;
        (k, a0, [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    };
    let q = 0.707_175_236_955_419_6;
    let (k, a0, shelf_a) = filter(1_681.974_450_955_533, q);
    let vh = 10f64.powf(3.999_843_853_973_347 / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let shelf_b = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0];
    let (_, _, pass_a) = filter(38.135_470_876_024_44, 0.500_327_037_323_877_3);
    let biquad = |x: f64, b: [f64; 3], a: [f64; 2], z: &mut [f64; 2]| {
        let y = b[0] * x + z[0];
        *z = [b[1] * x - a[0] * y + z[1], b[2] * x - a[1] * y];
        y
    };
    // Energy per 100 ms, channels summed; a block is four of them.
    let hop = (sound.rate as usize / 10).max(1);
    let mut energy = vec![0.0f64; sound.samples.len() / sound.channels / hop];
    for c in 0..sound.channels {
        let (mut z1, mut z2) = ([0.0; 2], [0.0; 2]);
        for (i, s) in sound.samples.iter().skip(c).step_by(sound.channels).enumerate() {
            let x = biquad(*s as f64 / 32768.0, shelf_b, shelf_a, &mut z1);
            let y = biquad(x, [1.0, -2.0, 1.0], pass_a, &mut z2);
            if let Some(e) = energy.get_mut(i / hop) {
                *e += y * y / hop as f64;
            }
        }
    }
    let blocks: Vec<f64> = energy.windows(4).map(|w| w.iter().sum::<f64>() / 4.0).collect();
    let lufs = |e: f64| -0.691 + 10.0 * e.log10();
    let mean_over = |gate: f64| {
        let loud: Vec<f64> = blocks.iter().copied().filter(|&e| lufs(e) > gate).collect();
        (!loud.is_empty()).then(|| lufs(loud.iter().sum::<f64>() / loud.len() as f64))
    };
    mean_over(mean_over(-70.0)? - 10.0)
}

struct Voice {
    id: u64,
    track: Arc<Track>,
    head: f64,
    level: f64,
}

/// The audio callback's state: the clip that plays and the one fading out under it.
#[derive(Default)]
struct Mixer {
    now: Option<Voice>,
    old: Option<Voice>,
    /// Fader × layer × blackout, smoothed.
    gain: f32,
    /// Clip seconds per second, smoothed.
    speed: f64,
}

impl Mixer {
    /// Fill `out` (interleaved) with what is heard from `play` on.
    fn fill(&mut self, out: &mut [f32], channels: usize, rate: f64, play: Instant, volume: f32, cue: Option<&Cue>, track: Option<&Arc<Track>>) {
        let cue = cue.zip(track).filter(|(c, t)| *t.path == *c.path && c.rate > 0.0);
        let cue = cue.map(|(c, t)| (c, t, play.saturating_duration_since(c.at).as_secs_f64())).filter(|(_, _, age)| *age < STALE_SEC);
        let mut speed = self.speed;
        let mut goal = self.gain;
        match cue {
            Some((c, track, age)) => {
                let want = c.position + age * c.rate;
                // A fader's travel is felt in ratios (rule 16): squared, so its low end is usable.
                goal = volume * volume * c.gain;
                let off = self.now.as_ref().filter(|v| v.id == c.id).map(|v| want - v.head);
                match off {
                    Some(off) if off.abs() <= JUMP_SEC * c.rate.max(1.0) => {
                        speed = c.rate * (1.0 + (off * 0.5).clamp(-MAX_NUDGE, MAX_NUDGE));
                    }
                    _ => {
                        self.old = self.now.take();
                        self.now = Some(Voice { id: c.id, track: Arc::clone(track), head: want, level: 0.0 });
                        (speed, self.speed) = (c.rate, c.rate);
                    }
                }
            }
            None if self.now.is_some() => self.old = self.now.take(),
            None => {}
        }
        let smooth = (1.0 / (0.02 * rate)) as f32;
        let glide = 1.0 / (GLIDE_SEC * rate);
        for frame in out.chunks_exact_mut(channels) {
            self.gain += (goal - self.gain) * smooth;
            self.speed += (speed - self.speed) * glide;
            let step = self.speed / rate;
            let mut lr = [0.0f32; 2];
            for (voice, fade) in [(&mut self.now, 1.0 / (FADE_IN_SEC * rate)), (&mut self.old, -1.0 / (FADE_OUT_SEC * rate))] {
                let Some(v) = voice else { continue };
                v.level = (v.level + fade).clamp(0.0, 1.0);
                let s = v.track.at(v.head, step);
                lr[0] += s[0] * v.level as f32;
                lr[1] += s[1] * v.level as f32;
                v.head += step;
            }
            let lr = lr.map(|s| (s * self.gain).clamp(-1.0, 1.0));
            frame.fill(0.0);
            match frame {
                [mono] => *mono = (lr[0] + lr[1]) / 2.0,
                [l, r, ..] => (*l, *r) = (lr[0], lr[1]),
                [] => {}
            }
        }
        if self.old.as_ref().is_some_and(|v| v.level <= 0.0) {
            self.old = None;
        }
    }
}

#[cfg(not(feature = "clip-sound"))]
fn start(_: Arc<Shared>) {
    log::warn!("clip sound: this build has no audio output (cargo feature `clip-sound`)");
}

#[cfg(feature = "clip-sound")]
fn start(shared: Arc<Shared>) {
    if let Err(e) = std::thread::Builder::new().name("clip-sound".into()).spawn(move || output::run(shared)) {
        log::warn!("clip sound: no thread, silent: {e}");
    }
}

#[cfg(feature = "clip-sound")]
mod output {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    use std::time::Duration;

    use super::*;

    /// How often a missing speaker is looked for.
    const RETRY: Duration = Duration::from_secs(2);

    /// The sound thread: loads each clip's track, opens the speaker and re-opens a lost one.
    pub(super) fn run(shared: Arc<Shared>) {
        let track: Arc<Mutex<Option<Arc<Track>>>> = Arc::default();
        // Tracks are freed here, never in the callback: this keeps one alive while it plays.
        let mut held: Vec<Arc<Track>> = Vec::new();
        let mut loaded: Option<Arc<Path>> = None;
        let lost = Arc::new(AtomicBool::new(false));
        let mut stream: Option<cpal::Stream> = None;
        let mut opened: Option<String> = None;
        let mut tried: Option<Instant> = None;
        while !shared.quit.load(Ordering::Relaxed) {
            let on = shared.volume() > 0.0;
            let wanted = lock(&shared.speaker).clone();
            if stream.is_some() && (!on || lost.load(Ordering::Relaxed) || wanted != opened) {
                if on && wanted == opened {
                    log::warn!("clip sound: {} is gone; silent until it is back", opened.as_deref().unwrap_or("the speaker"));
                }
                stream = None;
                tried = None;
            }
            if on && stream.is_none() && tried.is_none_or(|t| t.elapsed() >= RETRY) {
                match open(&shared, &track, &lost, wanted.as_deref()) {
                    Ok((s, name)) => {
                        log::info!("clip sound: playing on {name}");
                        let mut speaker = lock(&shared.speaker);
                        // The operator may have reset it meanwhile: the next round follows that.
                        if *speaker == wanted {
                            *speaker = Some(name.clone());
                        }
                        (stream, opened) = (Some(s), Some(name));
                    }
                    Err(e) if tried.is_none() => log::warn!("clip sound: silent, no speaker: {e:#}"),
                    Err(_) => {}
                }
                tried = Some(Instant::now());
            }
            shared.open.store(stream.is_some(), Ordering::Relaxed);

            let path = lock(&shared.cue).as_ref().map(|c| Arc::clone(&c.path));
            if let Some(path) = path.filter(|p| on && loaded.as_ref() != Some(p)) {
                let next = Track::load(&path).unwrap_or_else(|e| {
                    log::warn!("clip sound: {} plays silent: {e:#}", path.display());
                    None
                });
                loaded = Some(path);
                let next = next.map(Arc::new);
                held.extend(next.clone());
                *lock(&track) = next;
            }
            held.retain(|t| Arc::strong_count(t) > 1);
            std::thread::sleep(Duration::from_millis(if on { 10 } else { 100 }));
        }
    }

    fn open(
        shared: &Arc<Shared>,
        track: &Arc<Mutex<Option<Arc<Track>>>>,
        lost: &Arc<AtomicBool>,
        speaker: Option<&str>,
    ) -> Result<(cpal::Stream, String)> {
        let host = cpal::default_host();
        let name = match speaker {
            Some(name) => name.to_string(),
            None => host.default_output_device().ok_or_else(|| anyhow::anyhow!("this machine has no sound output"))?.to_string(),
        };
        // By name even when it is the default: a stream on "the default" follows it to the laptop.
        let device = host
            .output_devices()?
            .find(|d| d.to_string() == name)
            .ok_or_else(|| anyhow::anyhow!("{name:?} isn't connected"))?;
        let config: cpal::StreamConfig = device.default_output_config()?.into();
        let (channels, rate) = (config.channels as usize, config.sample_rate as f64);
        lost.store(false, Ordering::Relaxed);
        let (shared, track, lost) = (Arc::clone(shared), Arc::clone(track), Arc::clone(lost));
        let mut mixer = Mixer::default();
        let (mut cue, mut sound) = (None, None);
        let stream = device.build_output_stream(
            config,
            move |out: &mut [f32], info: &cpal::OutputCallbackInfo| {
                let t = info.timestamp();
                let play = Instant::now() + t.playback.duration_since(t.callback);
                if let Ok(c) = shared.cue.try_lock() {
                    cue.clone_from(&*c);
                }
                if let Ok(t) = track.try_lock() {
                    sound.clone_from(&*t);
                }
                // A panic may not leave the audio system's own thread: it would take the wall down.
                let fill = || mixer.fill(out, channels, rate, play, shared.volume(), cue.as_ref(), sound.as_ref());
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(fill)).is_err() {
                    out.fill(0.0);
                    mixer = Mixer::default();
                }
            },
            move |e| {
                use cpal::ErrorKind::*;
                if matches!(e.kind(), DeviceNotAvailable | StreamInvalidated | HostUnavailable) {
                    lost.store(true, Ordering::Relaxed);
                } else {
                    log::debug!("clip sound: {e}");
                }
            },
            None,
        )?;
        stream.play()?;
        Ok((stream, name))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn tone(hz: f64, amp: f64, secs: f64) -> Sound {
        let rate = 32_000;
        let samples = (0..(secs * rate as f64) as usize)
            .flat_map(|i| [(amp * 32767.0 * (i as f64 / rate as f64 * hz * std::f64::consts::TAU).sin()) as i16; 2])
            .collect();
        Sound { rate, channels: 2, samples }
    }

    /// Once per firing: the first pass sounds, the loop after it is silent, a retrigger sounds
    /// again, a clip that looped in the draft sounds from its TAKE, and the newest clip wins.
    #[test]
    fn a_clip_sounds_once_per_firing() {
        let mut f = Follow::default();
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let clip = |layer: &'static str, path: &'static str, raw: f64| Playing {
            layer, path: Path::new(path), raw, pass_sec: 8.0, position: raw.rem_euclid(8.0), rate: 1.0, refire_sec: 0.25, gain: 1.0,
        };
        let mut heard = |t: f64, clips: Vec<Playing<'static>>| {
            f.step(at(t), 1.0, |visit| clips.into_iter().for_each(visit)).map(|c| (c.path.to_string_lossy().into_owned(), c.id))
        };
        let first = heard(0.0, vec![clip("a", "x", 0.0)]).expect("fired");
        for i in 1..80 {
            assert_eq!(heard(i as f64 / 10.0, vec![clip("a", "x", i as f64 / 10.0)]), Some(first.clone()));
        }
        assert_eq!(heard(8.05, vec![clip("a", "x", 8.05)]), None, "the loop is silent");
        let again = heard(8.15, vec![clip("a", "x", 0.0)]).expect("retriggered");
        assert_ne!(again.1, first.1);
        // Taken to the wall in its third pass.
        assert_eq!(heard(8.25, vec![clip("a", "x", 0.1), clip("b", "y", 20.0)]).expect("taken").0, "y");
        assert_eq!(heard(8.35, vec![clip("a", "x", 0.2), clip("b", "y", 20.1)]).expect("still").0, "y");
        assert_eq!(heard(8.45, vec![clip("a", "x", 0.3)]).expect("back to the one left").0, "x");
        assert_eq!(heard(8.55, vec![]), None);
    }

    /// The meter reads a 997 Hz tone as the standard says, so every clip lands on the target;
    /// a loud peak caps the boost.
    #[test]
    fn clips_are_brought_to_one_loudness() {
        let quiet = tone(997.0, 0.1, 3.0);
        // BS.1770: a full-scale 997 Hz sine in one channel is -3.01 LUFS; two channels add 3.01.
        assert!((loudness(&quiet).unwrap() - -20.0).abs() < 0.1);
        for amp in [0.1, 0.9] {
            let mut s = tone(997.0, amp, 3.0);
            let gain = level_gain(&s) as f64;
            s.samples.iter_mut().for_each(|x| *x = (*x as f64 * gain) as i16);
            assert!((loudness(&s).unwrap() - TARGET_LUFS).abs() < 0.1);
        }
        let mut spiky = tone(997.0, 0.01, 3.0);
        spiky.samples[1000] = 32767;
        assert!(level_gain(&spiky) <= PEAK as f32 + 1e-3);
    }

    /// The mixer follows the picture without a step in the wave: start, a seek, a pause, blackout.
    #[test]
    fn the_mix_follows_without_clicks() {
        let path: Arc<Path> = Path::new("x").into();
        let track = Arc::new(Track { path: Arc::clone(&path), sound: tone(200.0, 0.5, 8.0), gain: 1.0 });
        let (rate, n) = (48_000.0, 512);
        let t0 = Instant::now();
        let mut m = Mixer::default();
        let mut wave = Vec::new();
        for b in 0..200 {
            let t = b as f64 * n as f64 / rate;
            let (position, speed, gain) = match b {
                0..60 => (t, 1.0, 1.0),
                60..120 => (t + 3.3, 1.0, 1.0),
                120..150 => (t + 3.3, 0.0, 1.0),
                _ => (t, 1.0, if b < 175 { 1.0 } else { 0.0 }),
            };
            let play = t0 + Duration::from_secs_f64(t);
            let cue = Cue { id: 0, path: Arc::clone(&path), position, at: play, rate: speed, gain };
            let mut out = vec![0.0; n * 2];
            m.fill(&mut out, 2, rate, play, 1.0, Some(&cue), Some(&track));
            if b == 100 {
                assert!((m.now.as_ref().unwrap().head - (position + n as f64 / rate)).abs() < 0.002, "in step after the seek");
            }
            wave.extend(out.iter().step_by(2).copied());
        }
        let quiet = |from: usize, to: usize| wave[from * n..to * n].iter().fold(0.0f32, |a, s| a.max(s.abs()));
        assert!(quiet(30, 59) > 0.4, "it plays");
        assert!(quiet(140, 149) < 1e-3, "paused is silent");
        assert!(quiet(195, 200) < 1e-3, "a dark wall is silent");
        // 200 Hz at 0.5 moves at most 0.0131 a sample; two voices crossfading, twice that.
        let step = wave.windows(2).fold(0.0f32, |a, w| a.max((w[1] - w[0]).abs()));
        assert!(step < 0.03, "a click of {step}");
    }

    /// The speed master ridden from freeze to 4x and back while a film plays: no click, no jump
    /// cut, the pitch follows, and it ends in step with the picture.
    #[test]
    fn a_ridden_speed_glides() {
        let path: Arc<Path> = Path::new("x").into();
        let track = Arc::new(Track { path: Arc::clone(&path), sound: tone(100.0, 0.5, 30.0), gain: 1.0 });
        let (rate, n) = (48_000.0, 512);
        let block = n as f64 / rate;
        let t0 = Instant::now();
        let (mut m, mut wave, mut pos, mut jumps) = (Mixer::default(), Vec::new(), 0.0, 0);
        for b in 0..600 {
            let t = b as f64 * block;
            let speed = match b {
                0..50 => 1.0,
                50..150 => 1.0 + (b - 50) as f64 * 0.03, // to 4x
                150..350 => (4.0 - (b - 150) as f64 * 0.02f64).max(0.0), // to a freeze
                350..400 => 0.0,
                _ => 1.0,
            };
            let play = t0 + Duration::from_secs_f64(t);
            // What the picture says is a frame old, at the speed of that frame.
            let cue = Cue { id: 0, path: Arc::clone(&path), position: pos, at: play, rate: speed, gain: 1.0 };
            let before = m.now.is_some();
            let mut out = vec![0.0; n * 2];
            m.fill(&mut out, 2, rate, play, 1.0, Some(&cue), Some(&track));
            jumps += usize::from(before && m.now.as_ref().is_some_and(|v| v.level < 0.4));
            wave.extend(out.iter().step_by(2).copied());
            pos += speed * block;
            if (60..340).contains(&b) || b > 410 {
                assert!((m.now.as_ref().unwrap().head - pos).abs() < JUMP_SEC, "block {b}: in step");
            }
        }
        assert_eq!(jumps, 0, "never cut");
        // 100 Hz at 0.5 and 4x moves at most 0.026 a sample.
        let step = wave.windows(2).fold(0.0f32, |a, w| a.max((w[1] - w[0]).abs()));
        assert!(step < 0.03, "a click of {step}");
        let crossings = |from: usize, to: usize| wave[from * n..to * n].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f64 / ((to - from) as f64 * block);
        assert!((crossings(20, 50) - 100.0).abs() < 5.0);
        assert!((crossings(140, 155) - 390.0).abs() < 20.0, "pitch follows the speed: {}", crossings(140, 155));
    }
}
