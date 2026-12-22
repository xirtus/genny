#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook Meta's MHR v1 lod1 release (Apache-2.0) into foreplay-people's
built-in body basis, crates/foreplay-people/data/mhr_people.fpb.

Usage: python3 -I scripts/people/cook_mhr_people.py rig.npz lod1.npz out.fpb

Get rig.npz and lod1.npz from the MHR release zips (sha256 pinned in
scripts/people/fetch_mhr.sh). Reads plain arrays only (allow_pickle=False),
runs no MHR code.

Layout (little endian):
  b"FPPL0001"
  u32 nv, nt, nuv, nj, k_body, n_blocks
  f32 base[nv*3]                 mean body, metres, +Y up, +Z front, A-pose
  f32 scale[k_body]; i16 body[k_body*nv*3]       value = q * scale
  f32 joint_rest[nj*3]; f32 joint_delta[k_body*nj*3]
  per joint: i32 parent, u8 name[24]
  u16 tris[nt*3]; f32 uv[nuv*2]; u16 uv_tris[nt*3]
  u8 skin_joint[nv*8]; u8 skin_weight[nv*8]      weights sum to 255
  per block: u32 kind (1 head identity, 3 expression), u32 k, u32 count,
             u32 index[count], f32 scale[k], i16 vec[k*count*3]
"""
import struct
import sys

import numpy as np

K_BODY = 20


def qmat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quant(d):
    """d: (k, n, 3) float64 -> per-component scale f32[k], i16[k*n*3]."""
    m = np.abs(d).reshape(d.shape[0], -1).max(axis=1)
    s = np.where(m > 0, m / 32767.0, 1.0)
    q = np.round(d / s[:, None, None]).astype("<i2")
    return s.astype("<f4"), q


def main(rig_path, lod_path, out_path):
    R = np.load(rig_path, allow_pickle=False)
    L = np.load(lod_path, allow_pickle=False)
    base = L["base_shape"].astype(np.float64) * 0.01
    S = L["shape_vectors"].astype(np.float64) * 0.01
    nv = base.shape[0]
    tris = L["faces"].astype(np.int64)
    uv = L["texcoords"].astype("<f4")
    uvt = L["texcoord_faces"].astype(np.int64)
    assert nv < 65536 and uv.shape[0] < 65536
    names = [str(n) for n in R["joint_names"]]
    nj = len(names)
    parents = R["joint_parents"].astype(np.int32)
    ib = R["inverse_bind_pose"].astype(np.float64)
    rest = np.array([-(qmat(ib[i, 3:7]).T @ ib[i, :3]) / ib[i, 7] / 100.0 for i in range(nj)])
    si = L["skin_indices"].astype(np.int64)
    sw = L["skin_weights"].astype(np.float64)
    sw[sw < 0] = 0
    # Joint regressor: a joint moves with the weighted centroid of its skin.
    W = np.zeros((nv, nj))
    for k in range(8):
        np.add.at(W, (np.arange(nv), si[:, k]), sw[:, k])
    colsum = W.sum(0)
    colsum[colsum < 1e-9] = 1.0
    body = S[:K_BODY]
    jdelta = np.einsum("vj,kvc->kjc", W, body) / colsum[None, :, None]
    # 8 weights as u8 summing to 255.
    tot = sw.sum(1, keepdims=True)
    tot[tot <= 0] = 1
    w8 = np.floor(sw / tot * 255.0).astype(np.int64)
    short = 255 - w8.sum(1)
    w8[np.arange(nv), sw.argmax(1)] += short
    si[w8 == 0] = 0
    bs, bq = quant(body)
    blocks = []
    for kind, lo, hi in [(1, 20, 40), (3, 45, S.shape[0])]:
        d = S[lo:hi]
        idx = np.where(np.abs(d).max(axis=(0, 2)) > 1e-6)[0]
        s, q = quant(d[:, idx, :])
        blocks.append((kind, hi - lo, idx, s, q))
        print(f"  block {kind}: {hi - lo} shapes over {len(idx)} verts")
    with open(out_path, "wb") as f:
        f.write(b"FPPL0001")
        f.write(struct.pack("<6I", nv, tris.shape[0], uv.shape[0], nj, K_BODY, len(blocks)))
        f.write(base.astype("<f4").tobytes())
        f.write(bs.tobytes())
        f.write(bq.tobytes())
        f.write(rest.astype("<f4").tobytes())
        f.write(jdelta.astype("<f4").tobytes())
        for i, n in enumerate(names):
            b = n.encode("ascii")[:23]
            f.write(struct.pack("<i", int(parents[i])) + b + b"\0" * (24 - len(b)))
        f.write(tris.astype("<u2").tobytes())
        f.write(uv.tobytes())
        f.write(uvt.astype("<u2").tobytes())
        f.write(si.astype("u1").tobytes())
        f.write(w8.astype("u1").tobytes())
        for kind, k, idx, s, q in blocks:
            f.write(struct.pack("<3I", kind, k, len(idx)))
            f.write(idx.astype("<u4").tobytes())
            f.write(s.tobytes())
            f.write(q.tobytes())
    print(f"{out_path}: {nv} verts, {tris.shape[0]} tris, {nj} joints, {K_BODY} body components")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
