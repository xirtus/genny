#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Convert Meta's MHR (Apache-2.0) rig.npz + lod1.npz into Genny's small
rigged-mesh file (.grig) so Genny can carry its tissue onto a Persona body.

Usage: python3 -I scripts/genny/mhr_to_grig.py rig.npz lod1.npz out.grig

The mesh is MHR's mean body (base_shape), metres, +Y up, +Z front, +X left,
MHR's own A-pose. Get the npz files with scripts/persona/fetch_mhr.sh (or
the two release zips, sha256 pinned there). Never commit the output.

.grig layout (little endian):
  magic b"GRIG0001", u32 vertex_count, u32 triangle_count, u32 joint_count,
  u32 influences (8)
  f32[V*3] positions, u32[T*3] triangles,
  per joint: i32 parent, f32[3] rest world position, u8[32] name (NUL padded)
  u16[V*8] joint indices (all vertices), then f32[V*8] weights
"""
import struct
import sys

import numpy as np


def qmat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main(rig_path, lod_path, out_path):
    rig = np.load(rig_path, allow_pickle=False)
    lod = np.load(lod_path, allow_pickle=False)
    pos = (lod["base_shape"].astype(np.float64) / 100.0).astype("<f4")
    tris = lod["faces"].astype("<u4")
    names = [str(n) for n in rig["joint_names"]]
    parents = rig["joint_parents"].astype(np.int32)
    ib = rig["inverse_bind_pose"].astype(np.float64)
    joints = []
    for i in range(len(names)):
        t, q, s = ib[i, :3], ib[i, 3:7], ib[i, 7]
        # inverse bind maps world -> joint: s R x + t; joint origin = -R^T t / s
        origin = -(qmat(q).T @ t) / s / 100.0
        joints.append(origin)
    si = lod["skin_indices"].astype(np.int64)
    sw = lod["skin_weights"].astype(np.float32)
    assert si.shape[1] == 8 and sw.shape == si.shape
    si[sw <= 0.0] = 0
    with open(out_path, "wb") as f:
        f.write(b"GRIG0001")
        f.write(struct.pack("<4I", pos.shape[0], tris.shape[0], len(names), 8))
        f.write(pos.tobytes())
        f.write(tris.tobytes())
        for i, n in enumerate(names):
            b = n.encode("ascii")[:31]
            f.write(struct.pack("<i3f", int(parents[i]), *[float(v) for v in joints[i]]))
            f.write(b + b"\0" * (32 - len(b)))
        f.write(si.astype("<u2").tobytes())
        f.write(sw.astype("<f4").tobytes())
    print(f"{out_path}: {pos.shape[0]} vertices, {tris.shape[0]} triangles, {len(names)} joints")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
