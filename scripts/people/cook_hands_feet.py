#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook the real hands and feet of foreplay-people.

Input: the folder written by the foreplay-persona example `cook_hands_feet`
(our own hand and foot anatomy on the MHR mean body). This softens the tendons
to a relaxed, everyday hand, decimates, mirrors the left side to the right and
binds every vertex to nearby triangles of the people mesh, so the detail
follows any body shape and pose.

  python3 cook_hands_feet.py IN_DIR OUT.fphf        (numpy scipy trimesh rtree fast-simplification)
"""
import json
import struct
import sys

import fast_simplification
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph
import trimesh
from scipy.spatial import cKDTree

HAND_TRIS, FOOT_TRIS = 7000, 6000
BIND = 6  # triangles per vertex


def load(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[:4])[0]
    v = np.frombuffer(b, "<f4", 3 * n, 4).reshape(-1, 3).astype(float)
    val = np.frombuffer(b, "<f4", n, 4 + 12 * n).astype(float)
    t = np.frombuffer(b, "<u4", -1, 4 + 16 * n).reshape(-1, 3).astype(np.int64)
    return v, val, t


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def averager(n, t):
    i = np.r_[t[:, 0], t[:, 1], t[:, 2]]
    j = np.r_[t[:, 1], t[:, 2], t[:, 0]]
    m = sp.coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    m = ((m + m.T) > 0).astype(float)
    return sp.diags(1 / np.maximum(m.sum(1).A1, 1)) @ m


def fair(v, t, rounds, weight=1.0):
    """Taubin smoothing: removes ripples, keeps volume."""
    m = averager(len(v), t)
    w = np.broadcast_to(np.asarray(weight, float).reshape(-1, 1), (len(v), 1))
    for _ in range(rounds):
        v = v + 0.5 * w * (m @ v - v)
        v = v - 0.53 * w * (m @ v - v)
    return v


def normals(v, t):
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, t[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def biggest(v, t):
    """Largest connected piece (drops specks)."""
    lab = sp.csgraph.connected_components(
        sp.coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (len(v),) * 2)
    )[1]
    return t[lab[t[:, 0]] == np.bincount(lab[t[:, 0]]).argmax()]


def limb(v, t, keep_relief, skin, rounds, target, nail):
    """Soften `v` toward the smooth body surface `skin`, then decimate."""
    t = biggest(v, t)
    v = fair(v, t, 6)
    q, dist, _ = trimesh.proximity.closest_point(skin, v)
    r = np.where(dist < 0.006, keep_relief, 1.0)[:, None]
    # blend smoothly to full relief where there is no body surface near
    r = r + (1 - r) * ease(0.004, 0.006, dist)[:, None]
    m = averager(len(v), t)
    for _ in range(12):
        r = m @ r
    v = q + (v - q) * r
    v = fair(v, t, *rounds)
    n = normals(v, t)
    n[~np.isfinite(n).all(1)] = 0
    sv, st = fast_simplification.simplify(v.astype("f4"), t.astype("i4"), target_reduction=1 - target / len(t), agg=3)
    sv = sv.astype(float)
    i = cKDTree(v).query(sv)[1]
    return sv, st.astype(np.int64), n[i], nail[i]


def frames(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    x = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1, keepdims=True), 1e-12)
    return (a + b + c) / 3, np.stack([x, np.cross(n, x), n], 1)


def main():
    src, out = sys.argv[1], sys.argv[2]
    fr = json.load(open(f"{src}/frames.json"))
    v0, _, t0 = load(f"{src}/lod0.bin")
    v1, _, t1 = load(f"{src}/lod1.bin")
    wrist, along, dorsal = (np.array(fr[k]) for k in ("wrist", "along", "dorsal"))
    # --- hand -----------------------------------------------------------------
    v, nail, t = load(f"{src}/hand.bin")
    near = np.linalg.norm(v0 - wrist, axis=1) < 0.33
    skin = trimesh.Trimesh(v0, t0[near[t0].all(1)], process=False)
    x = (v - wrist) @ along
    # Relaxed hands show faint tendons and clear finger joints.
    relief = 0.12 + 0.26 * ease(-0.02, 0.03, x) + 0.55 * ease(0.075, 0.1, x)
    hv, ht, hn, hnail = limb(v, t, relief, skin, (25, 1.0), HAND_TRIS, nail)
    # --- foot -----------------------------------------------------------------
    v, nail, t = load(f"{src}/foot.bin")
    low = (v0[:, 1] < 0.24) & (v0[:, 0] > 0)
    skin = trimesh.Trimesh(v0, t0[low[t0].all(1)], process=False)
    toe = v0[low][:, 2].max()
    heel = v0[low][:, 2].min()
    s = (v[:, 2] - heel) / (toe - heel)
    relief = 0.3 + 0.5 * ease(0.45, 0.68, s) + 0.2 * ease(0.78, 0.86, s)
    fv, ft, fn, fnail = limb(v, t, relief, skin, (160, 1.0 - 0.7 * np.clip(nail, 0, 1)), FOOT_TRIS, nail)
    # Wide smoothing over the instep, where the body surface hands over to tissue.
    s = (fv[:, 2] - heel) / (toe - heel)
    zone = ease(0.42, 0.52, s) * (1 - ease(0.66, 0.76, s))
    fv = fair(fv, ft, 25, zone)
    fn = fn * (1 - zone[:, None]) + normals(fv, ft) * zone[:, None]
    fv[:, 1] = np.maximum(fv[:, 1], 0.0)

    parts = []
    c1, f1 = frames(v1, t1)
    n1 = normals(v1, t1)
    whole = trimesh.Trimesh(v1, t1, process=False)
    for kind, (pv, pt, pn, pnail) in enumerate(((hv, ht, hn, hnail), (fv, ft, fn, fnail))):
        for side in (1, -1):
            m = np.array([side, 1, 1])
            p, n = pv * m, pn * m
            tri = pt if side == 1 else pt[:, ::-1]
            if kind == 0:
                u = ((p * m - wrist) @ along) - fr["hand_cut"]
                zone = np.linalg.norm(c1 * m - wrist, axis=1) < 0.33
                over = ((v1 * m - wrist) @ along > fr["hand_cut"]) & (np.linalg.norm(v1 * m - wrist, axis=1) < 0.33)
            else:
                u = fr["foot_cut"] - p[:, 1]
                zone = (c1[:, 1] < 0.24) & (c1[:, 0] * side > 0)
                over = (v1[:, 1] < fr["foot_cut"]) & (v1[:, 0] * side > 0)
            hidden = over[t1].all(1)
            # The rim tucks just under the body skin and shares its shading.
            rim = 1 - ease(0.012, 0.035, u)
            zi = np.flatnonzero(zone)
            _, vi = cKDTree(v1).query(p, 4)
            near_n = n1[vi].mean(1)
            n = n * (1 - rim[:, None]) + near_n * rim[:, None]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            # On the rim, sit on the body surface itself, a hair inside it.
            q, _, f_id = trimesh.proximity.closest_point(whole, p)
            p = p + (q - near_n * 0.0002 - p) * rim[:, None]
            d, k = cKDTree(c1[zi]).query(p, BIND + 1)
            w = np.maximum(1 - d[:, :BIND] / np.maximum(d[:, BIND:], 1e-9), 0) ** 2 + 1e-4
            w /= w.sum(1, keepdims=True)
            parts.append((kind, side, p, n, pnail, tri, zi[k[:, :BIND]], w, np.flatnonzero(hidden)))
            print("hand" if kind == 0 else "foot", side, len(p), "vertices", len(tri), "triangles,", hidden.sum(), "body triangles hidden")
    with open(out, "wb") as f:
        f.write(b"FPHF0001" + struct.pack("<I", len(parts)))
        for kind, _, p, n, nl, tri, k, w, hid in parts:
            f.write(struct.pack("<4I", kind, len(p), len(tri), len(hid)))
            f.write(p.astype("<f4").tobytes())
            f.write(np.round(n * 127).astype("i1").tobytes())
            f.write(np.round(np.clip(nl, 0, 1) * 255).astype("u1").tobytes())
            f.write(k.astype("<u2").tobytes())
            f.write(np.round(w * 255).astype("u1").tobytes())
            f.write(tri.astype("<u2").tobytes())
            f.write(hid.astype("<u2").tobytes())
    if len(sys.argv) > 3:  # debug: one mesh for looking at
        keep = np.ones(len(t1), bool)
        vs, ts, off = [v1], [], len(v1)
        for _, _, p, _, _, tri, _, _, hid in parts:
            keep[hid] = False
            vs.append(p)
            ts.append(tri + off)
            off += len(p)
        np.savez(sys.argv[3], V=np.vstack(vs), T=np.vstack([t1[keep]] + ts))


main()
