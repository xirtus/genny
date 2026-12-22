// SPDX-License-Identifier: GPL-3.0-only
// Foreplay skin surface detail: dynamic wrinkle normal-map blend (3 layers)
// + pore parallax "micro-displacement".
//
// Drop-in fragment helper for the unified material shader.  It is NOT a
// complete material: the caller supplies the interpolated per-vertex strain
// (SkinStrainTensor::principal / blend / restline), the mesh UV, and the view
// direction in TBN space, and receives a tangent-space detail normal (xyz,
// +Z = geometric normal) plus the signed pore displacement in w.
//
// Layer directions (rest tangent frame):
//   Tension      normal map's +U axis -> major principal stretch axis theta.
//   Compression  ridge pattern's +U axis -> theta + 90 deg (minor axis).
//                Weighted by sqrt-shaped w_compression from cs_skin_strain.
//   RestLine     fixed per-vertex direction phi_r = atan2(restline.y,x).
//   Pore         UV-scrolled tile + one-step height-field parallax, weighted
//                by pore_open * pore_gain * strength.
//
// Normal maps are assumed RGB/UNORM tangent-space maps with +Y up (if a map
// uses DirectX green-down, flip its y before use).  All samples are taken
// unconditionally so derivative-based mip selection stays in uniform control
// flow.  The pore "micro-displacement" is a shading-space parallax offset; it
// writes no geometry (see docs/genny/04-skin.md, limitations).
//
// Bindings (group 0): 0 tension normal, 1 compression normal, 2 restline
// normal, 3 pore normal, 4 pore height (r), 5 sampler, 6 uniform.  Change the
// @group/@binding numbers or merge into the host shader as needed.
// Inter-stage inputs:
//   @location(0) uv
//   @location(1) strain_principal  = SkinStrainTensor::principal
//   @location(2) strain_blend      = SkinStrainTensor::blend
//   @location(3) detail_restline   = SkinStrainTensor::restline
//   @location(4) view_dir_tangent  = normalize(view vector in TBN space)
// Output @location(0): xyz = detail TBN unit normal, w = pore height.

struct SkinDetailUniforms {
    tile_tension_compression: vec4<f32>, // xy tension UV tile; zw compression UV tile
    tile_rest_pore: vec4<f32>,           // xy restline UV tile; zw pore UV tile
    strengths: vec4<f32>,                // x tension, y compression, z restline, w pore
    pore_params: vec4<f32>,              // x depth (uv), y height contrast, z min view z, w reserved
};

struct SkinDetailIn {
    @location(0) uv: vec2<f32>,
    @location(1) strain_principal: vec4<f32>,
    @location(2) strain_blend: vec4<f32>,
    @location(3) detail_restline: vec4<f32>,
    @location(4) view_dir_tangent: vec3<f32>,
};

@group(0) @binding(0) var t_wrinkle_tension: texture_2d<f32>;
@group(0) @binding(1) var t_wrinkle_compression: texture_2d<f32>;
@group(0) @binding(2) var t_wrinkle_restline: texture_2d<f32>;
@group(0) @binding(3) var t_pore_normal: texture_2d<f32>;
@group(0) @binding(4) var t_pore_height: texture_2d<f32>;
@group(0) @binding(5) var s_detail: sampler;
@group(0) @binding(6) var<uniform> u: SkinDetailUniforms;

fn rot2(v: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * v.x - s * v.y, s * v.x + c * v.y);
}

fn decode_normal(sample_rgb: vec3<f32>) -> vec3<f32> {
    let n = sample_rgb * 2.0 - vec3<f32>(1.0);
    return normalize(vec3<f32>(n.xy, max(n.z, 0.25)));
}

// Alpha-style "whiteout" partial blend: w=0 leaves `base` unchanged.
fn blend_layer(base: vec3<f32>, layer: vec3<f32>, w_in: f32) -> vec3<f32> {
    let w = clamp(w_in, 0.0, 1.0);
    return normalize(vec3<f32>(
        base.xy + layer.xy * w,
        base.z * mix(1.0, max(layer.z, 0.0), w),
    ));
}

@fragment
fn fs_skin_surface_detail(in: SkinDetailIn) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let theta = in.strain_principal.z;
    let w_tension = clamp(in.strain_blend.y, 0.0, 1.0) * u.strengths.x;
    let w_compression = clamp(in.strain_blend.x, 0.0, 1.0) * u.strengths.y;
    let w_restline = clamp(in.strain_blend.z, 0.0, 1.0) * u.strengths.z;
    let phi_r = atan2(in.detail_restline.y, in.detail_restline.x);
    let phi_c = theta + 1.57079632679;

    // All texture samples are unconditional (uniform control flow).
    let uv_t = rot2(uv * u.tile_tension_compression.xy, -theta);
    let n_t_raw = decode_normal(textureSample(t_wrinkle_tension, s_detail, uv_t).xyz);
    let n_t = vec3<f32>(rot2(n_t_raw.xy, theta), n_t_raw.z);

    let uv_c = rot2(uv * u.tile_tension_compression.zw, -phi_c);
    let n_c_raw = decode_normal(textureSample(t_wrinkle_compression, s_detail, uv_c).xyz);
    let n_c = vec3<f32>(rot2(n_c_raw.xy, phi_c), n_c_raw.z);

    let uv_r = rot2(uv * u.tile_rest_pore.xy, -phi_r);
    let n_r_raw = decode_normal(textureSample(t_wrinkle_restline, s_detail, uv_r).xyz);
    let n_r = vec3<f32>(rot2(n_r_raw.xy, phi_r), n_r_raw.z);

    // Pore micro-displacement: single-step parallax of the height field.
    let view_t = normalize(in.view_dir_tangent + vec3<f32>(0.0, 0.0, 1e-4));
    let vz = max(view_t.z, max(u.pore_params.z, 0.05));
    let uv_p = uv * u.tile_rest_pore.zw;
    let pore_amount = clamp(in.strain_blend.w * in.detail_restline.w, 0.0, 2.0);
    let h0 = textureSample(t_pore_height, s_detail, uv_p).r - 0.5;
    let shift = -(view_t.xy / vz) * (h0 * u.pore_params.y) * u.pore_params.x * pore_amount;
    let uv_p2 = uv_p + shift;
    let n_p_raw = decode_normal(textureSample(t_pore_normal, s_detail, uv_p2).xyz);
    let pore_h = textureSample(t_pore_height, s_detail, uv_p2).r - 0.5;
    let pore_w = clamp(u.strengths.w * pore_amount, 0.0, 1.0);

    var n = vec3<f32>(0.0, 0.0, 1.0);
    n = blend_layer(n, n_t, w_tension);
    n = blend_layer(n, n_c, w_compression);
    n = blend_layer(n, n_r, w_restline);
    n = blend_layer(n, n_p_raw, pore_w);
    return vec4<f32>(n, pore_h * pore_amount);
}
