// #import maps — the surface-map trio every effect carries (dials `map`, `map_mode`,
// `map_amount`): one of the show's conditioning maps shapes where the effect lands.

// The two shared modes on a field `f` (0..1): Mask (0) scales by the field, Reveal
// (1) wipes in along it as `amount` rises. 1 for an effect's own modes (2+).
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

// The whole trio applied to a colour: the dials sit at slots `mi`, `mi + 1`, `mi + 2`.
fn surface_trio(col: vec3<f32>, uv: vec2<f32>, mi: u32) -> vec3<f32> {
    let amount = f_param(mi + 2u);
    if (amount <= 0.0) { return col; }
    let field = conditioning_field(u32(f_param(mi) + 0.5), uv, 0.004);
    if (u32(f_param(mi + 1u) + 0.5) == 0u) { return col * mix(1.0, field, amount); }
    return col * smoothstep(amount - 0.1, amount, field);
}
