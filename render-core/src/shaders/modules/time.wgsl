// #import time — clocks. `state.time` is transport seconds, `state.bpm` the tempo
// the operator set; nothing here follows the audio.

// A step sequencer's clock: (step index, seconds since the step began, steps per
// second). `rate` steps per beat; `roll` > 0 ratchets it ×2 then ×4 over the bar's
// last quarter / eighth.
fn seq_clock(rate: f32, roll: f32) -> vec3<f32> {
    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;
    let bp = fract(beats / 4.0);
    var r = max(rate, 0.0625);
    if (roll > 0.0) {
        if (bp > 1.0 - 0.25 * roll) { r *= 2.0; }
        if (bp > 1.0 - 0.125 * roll) { r *= 2.0; }
    }
    let s = beats * r;
    return vec3<f32>(floor(s), fract(s) / (r * bps), r * bps);
}

// A whole number that changes `rate` times a beat, offset per `seed`: a hash key
// for "re-roll on the beat".
fn beat_step(rate: f32, seed: f32) -> f32 {
    return floor((state.time * state.bpm / 60.0 * rate) % 4096.0) + floor(seed * 97.0);
}

// A memory's per-frame keep factor from a 0..1 decay dial, the same at any frame
// rate: 1 holds forever, 0 clears at once, between it is `decay^4` per second.
fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}
