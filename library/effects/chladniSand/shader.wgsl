fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hu(a: u32, b: u32) -> f32 {
  return f32(pcg(a * 1973u + pcg(b))) / 4294967295.0;
}
fn plate(p: vec2<f32>, n: f32, m: f32) -> f32 {
  let PI = 3.14159265;
  return cos(n * PI * p.x) * cos(m * PI * p.y) - cos(m * PI * p.x) * cos(n * PI * p.y);
}
fn tone_nm(t: f32, rs: u32, cx: f32) -> vec2<f32> {
  let tu = u32(t - floor(t / 65536.0) * 65536.0);
  let n = 1.0 + floor(hu(tu, rs) * cx * 0.6);
  let m = n + 1.0 + floor(hu(tu + 7u, rs) * cx * 0.5);
  return vec2<f32>(n, m);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
  if (mask <= 0.0) { return vec4<f32>(0.0); }
  let cx = f_param(1u);
  let glide = f_param(2u);
  let gsize = f_param(3u);
  let kick = f_param(4u);
  let chord = f_param(5u);
  let gain = f_param(6u);
  let res = state.resolution.xy;
  let bb = region_bbox();
  let q = (uv - bb.xy) / max(bb.zw - bb.xy, vec2<f32>(1e-4));
  let p = q * 2.0 - 1.0;
  let tc = i_param(0u);
  let tone = floor(tc);
  let ph = fract(tc);
  let rs = u32(region_seed() * 1000.0);
  let a = tone_nm(tone - 1.0, rs, cx);
  let b = tone_nm(tone, rs, cx);
  let morph = smoothstep(0.0, max(glide, 0.001), ph);
  let nm = mix(b, a + (b - a) * morph, glide);
  let c2 = tone_nm(tone + 31.0, rs, cx * 1.5);
  let f = plate(p, nm.x, nm.y) + chord * state.audio_mid * plate(p, c2.x, c2.y);
  let throw_ = 1.0 - glide;
  let settle = smoothstep(0.0, 0.35, ph);
  let loose = (1.0 - settle) * (1.0 - settle) * throw_;
  let w = 0.02 + 0.2 * kick * state.onset_low + 0.6 * loose;
  let dens = exp(-abs(f) / w);
  let s2 = mix(1.0, settle, throw_);
  let goal = mix(0.03, dens, s2 * 0.8 + 0.2);
  let cell = vec2<u32>(floor(uv * res / gsize));
  let tm = state.time - floor(state.time / 3600.0) * 3600.0;
  let tick = u32(floor(tm * 15.0));
  let still = hu(cell.x, cell.y);
  let jump = hu(cell.x + tick * 7919u, cell.y);
  let g = select(jump, still, dens > 0.35);
  let grain = select(0.0, 1.0, g < goal);
  let sandc = c_param(0u).rgb * c_param(0u).rgb;
  let flyc = c_param(1u).rgb * c_param(1u).rgb;
  let landed = smoothstep(0.25, 0.7, dens) * (0.2 + 0.8 * s2);
  let c = mix(flyc, sandc * (0.35 + 0.65 * dens), landed);
  var out = c * grain * gain;
  let amount = f_param(9u);
  if (amount > 0.0) {
    let field = conditioning_field(u32(f_param(7u)), uv, 0.004);
    let mode = u32(f_param(8u));
    if (mode == 0u) { out *= mix(1.0, field, amount); }
    else if (mode == 1u) { out *= smoothstep(amount - 0.1, amount, field); }
  }
  let lit = max(out, vec3<f32>(0.0)) * mask;
  return vec4<f32>(lit, max(lit.r, max(lit.g, lit.b)));
}