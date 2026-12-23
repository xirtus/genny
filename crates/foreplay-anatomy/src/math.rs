// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tiny deterministic 3D math helpers (f32, no external math crates).

pub(crate) type V3 = [f32; 3];

#[inline]
pub(crate) fn v3(x: f32, y: f32, z: f32) -> V3 {
    [x, y, z]
}

#[inline]
pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn add_scaled(a: V3, b: V3, s: f32) -> V3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn len_sq(a: V3) -> f32 {
    dot(a, a)
}

#[inline]
pub(crate) fn len(a: V3) -> f32 {
    len_sq(a).sqrt()
}

#[inline]
pub(crate) fn dist(a: V3, b: V3) -> f32 {
    len(sub(a, b))
}

/// Normalises `a`; returns `fallback` if the vector is zero or not finite.
#[inline]
pub(crate) fn normalize_or(a: V3, fallback: V3) -> V3 {
    let l = len(a);
    if l > 1e-12 && l.is_finite() {
        mul(a, 1.0 / l)
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn normalize(a: V3) -> V3 {
    normalize_or(a, [0.0, 0.0, 1.0])
}

#[inline]
pub(crate) fn lerp(a: V3, b: V3, t: f32) -> V3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub(crate) fn lerp_f(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// GLSL-style smoothstep for `x` in `[edge0, edge1]`; clamped.
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 == edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Piecewise-linear interpolation over a table sorted by ascending x.
pub(crate) fn interp_table(table: &[(f32, f32)], x: f32) -> f32 {
    if x <= table[0].0 {
        return table[0].1;
    }
    let last = table[table.len() - 1];
    if x >= last.0 {
        return last.1;
    }
    for pair in table.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        if x <= x1 {
            let t = if (x1 - x0).abs() > 0.0 {
                (x - x0) / (x1 - x0)
            } else {
                0.0
            };
            return y0 + (y1 - y0) * t;
        }
    }
    last.1
}

#[inline]
pub(crate) fn to4(p: V3) -> [f32; 4] {
    [p[0], p[1], p[2], 1.0]
}

#[inline]
pub(crate) fn dir4(d: V3) -> [f32; 4] {
    [d[0], d[1], d[2], 0.0]
}

#[inline]
pub(crate) fn from4(p: [f32; 4]) -> V3 {
    [p[0], p[1], p[2]]
}

/// Row-major 4x4 identity.
pub(crate) const IDENTITY4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Row-major 4x4 with columns `x_axis`, `y_axis`, `z_axis` and translation `t`.
pub(crate) fn mat4_from_columns(x: V3, y: V3, z: V3, t: V3) -> [f32; 16] {
    [
        x[0], y[0], z[0], t[0], x[1], y[1], z[1], t[1], x[2], y[2], z[2], t[2], 0.0, 0.0, 0.0, 1.0,
    ]
}

#[inline]
pub(crate) fn mat4_translation(t: V3) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, t[0], 0.0, 1.0, 0.0, t[1], 0.0, 0.0, 1.0, t[2], 0.0, 0.0, 0.0, 1.0,
    ]
}

/// Returns `a * b` for row-major 4x4 matrices.
pub(crate) fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
    out
}

/// Transforms point `p` (w = 1) by a row-major 4x4 matrix (perspective divide ignored).
pub(crate) fn mat4_point(m: &[f32; 16], p: V3) -> V3 {
    let w = m[12] * p[0] + m[13] * p[1] + m[14] * p[2] + m[15];
    let w = if w.abs() > 1e-20 { w } else { 1.0 };
    [
        (m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3]) / w,
        (m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7]) / w,
        (m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]) / w,
    ]
}

/// Transforms direction `d` (w = 0).
pub(crate) fn mat4_dir(m: &[f32; 16], d: V3) -> V3 {
    [
        m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
        m[4] * d[0] + m[5] * d[1] + m[6] * d[2],
        m[8] * d[0] + m[9] * d[1] + m[10] * d[2],
    ]
}

/// Builds the world-space rest matrix of a bone: origin at `head`, local +Y
/// along the bone, +X from a stable reference axis, +Z = X × Y.
pub(crate) fn bone_rest_frame(head: V3, tail: V3) -> [f32; 16] {
    let y = normalize_or(sub(tail, head), [0.0, 1.0, 0.0]);
    // Prefer world +X for the roll reference, but for arm-like bones that run
    // close to ±X use world +Z (anterior) instead.
    let reference = if y[0].abs() < 0.85 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut x = add_scaled(reference, y, -dot(reference, y));
    x = normalize_or(x, if y[2].abs() < 0.85 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] });
    let z = cross(x, y);
    mat4_from_columns(x, y, z, head)
}

/// Inverse of a rigid row-major 4x4 rest frame (orthonormal rotation assumed).
pub(crate) fn mat4_rigid_inverse(m: &[f32; 16]) -> [f32; 16] {
    let t = [m[3], m[7], m[11]];
    let mut out = [0.0f32; 16];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 4 + c] = m[c * 4 + r];
        }
        out[r * 4 + 3] = -(out[r * 4] * t[0] + out[r * 4 + 1] * t[1] + out[r * 4 + 2] * t[2]);
    }
    out[15] = 1.0;
    out
}

/// Rodrigues rotation (row-major 3x3) about a unit axis.
pub(crate) fn mat3_rotation(axis: V3, angle: f32) -> [f32; 9] {
    let a = normalize_or(axis, [0.0, 1.0, 0.0]);
    let c = angle.cos();
    let s = angle.sin();
    let t = 1.0 - c;
    let (x, y, z) = (a[0], a[1], a[2]);
    [
        t * x * x + c,
        t * x * y - s * z,
        t * x * z + s * y,
        t * x * y + s * z,
        t * y * y + c,
        t * y * z - s * x,
        t * x * z - s * y,
        t * y * z + s * x,
        t * z * z + c,
    ]
}

/// Rotation about `axis` through `center`, as a row-major 4x4 delta matrix.
pub(crate) fn mat4_rotation_about(center: V3, axis: V3, angle: f32) -> [f32; 16] {
    let r = mat3_rotation(axis, angle);
    let rot = [
        r[0], r[1], r[2], 0.0, r[3], r[4], r[5], 0.0, r[6], r[7], r[8], 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    // T(center) * R * T(-center)
    let a = mat4_mul(
        &mat4_translation(center),
        &mat4_mul(&rot, &mat4_translation(mul(center, -1.0))),
    );
    a
}

/// Deterministically picks a unit vector perpendicular to `t`.
pub(crate) fn perpendicular(t: V3) -> V3 {
    let reference = if t[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = cross(t, reference);
    normalize_or(u, [1.0, 0.0, 0.0])
}

/// Reciprocal basis test helper (used by fallback sphere/loft code).
pub(crate) fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}
