// #import color — colour in linear light (what `effect()` returns and `sample_image`
// gives). Hues are radians.

// Oklch → linear RGB: `l` lightness 0..1, `c` chroma (0 grey, ~0.15 vivid, ~0.3 the
// gamut's edge), `h` hue. Equal steps look equal and a hue sweep keeps its brightness,
// which HSV does not. Out-of-gamut results clamp at 0.
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}

// Linear RGB → Oklch as (l, c, h): take a clip's colour apart, turn its hue or
// chroma, put it back with `oklch`.
fn to_oklch(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    let lms = pow(vec3<f32>(
        0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b,
        0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b,
        0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b), vec3<f32>(1.0 / 3.0));
    let l = 0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z;
    let a = 1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z;
    let b = 0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z;
    return vec3<f32>(l, length(vec2<f32>(a, b)), atan2(b, a));
}

// HSV → linear RGB, `h` in turns (0..1): the fully saturated primaries a projector
// shows hardest.
fn hsv(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = abs(fract(vec3<f32>(h) + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0;
    return v * mix(vec3<f32>(1.0), clamp(k, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

// A cosine palette: `a + b * cos(2π (c t + d))`, a smooth looping ramp from four
// colours' worth of numbers.
fn cos_palette(t: f32, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return a + b * cos(6.2831853 * (c * t + d));
}

// Luminance of linear RGB (Rec. 709).
fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

// A colour at full strength: its largest channel scaled to 1 (white for black).
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

// A tone curve for footage, x^c / (x^c + (1-x)^c) after a lift that puts the pivot
// near 0.38 (footage sits low): c = 1 is identity, above it adds contrast.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}
