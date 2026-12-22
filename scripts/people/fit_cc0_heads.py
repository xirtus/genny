#!/usr/bin/env python3
"""Fit Blender Studio's CC0 realistic heads onto the MHR lod1 people mesh.

Blender Studio's "Human Base Meshes" bundle (v1.4.1, CC0, realistic bodies
sculpted by Dan Ulrich) has artist-sculpted female and male heads with crisp
noses, lids, lips and jaws. The MHR mean face is an average of scans and comes
out soft. This script deforms the MHR mean head (keeping MHR's topology, so
rigging, UVs, expressions and identity components all still work) onto each
CC0 head and writes the per-vertex offsets.

Only the head's *shape* is taken: each CC0 head is first matched to the MHR
head by a similarity transform (move, turn, uniform scale), so head size and
placement stay MHR's.

usage: fit_cc0_heads.py LOD1.npz RIG.npz BLENDER_OUT_DIR OUT.bin
  BLENDER_OUT_DIR holds GEO-body_{female,male}_realistic[.eye.L/.eye.R].npz
  from export_blender_base_meshes.py.
"""
import struct
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def vnormals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def blender_to_mhr(v):
    # Blender: Z up, the character faces -Y, its left is +X.
    # MHR: Y up, faces +Z, its left is +X.
    return np.c_[v[:, 0], v[:, 2], -v[:, 1]]


def load_target(d, sex):
    parts = [np.load(f"{d}/GEO-body_{sex}_realistic{s}.npz") for s in ("", ".eye.L", ".eye.R")]
    vs, fs, off = [], [], 0
    for p in parts:
        vs.append(blender_to_mhr(p["v"].astype(float)))
        fs.append(p["t"] + off)
        off += len(p["v"])
    return np.vstack(vs), np.vstack(fs)


def similarity(src, dst):
    """Least-squares s, R, t with dst ~ s R src + t (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def main():
    lod, rig, bdir, out = sys.argv[1:5]
    L = np.load(lod, allow_pickle=False)
    R = np.load(rig, allow_pickle=False)
    V0 = L["base_shape"].astype(float) * 0.01
    V0[:, 1] -= V0[:, 1].min()
    F = L["faces"].astype(int)
    names = [str(n) for n in R["joint_names"]]
    si, sw = L["skin_indices"], L["skin_weights"]

    def wsum(keys):
        j = np.array([any(k in n for k in keys) for n in names])
        return (sw * j[si]).sum(1)

    headw = np.clip(wsum(["c_head", "c_jaw", "eye", "teeth", "tongue"]), 0, 1)
    neckw = np.clip(wsum(["c_neck"]), 0, 1)
    # Vertices that may move: head plus upper neck; the lower neck is pinned.
    region = (headw + 0.5 * neckw) > 0.02
    ids = np.nonzero(region)[0]
    loc = -np.ones(len(V0), int)
    loc[ids] = np.arange(len(ids))
    Fh = F[region[F].all(1)]
    Fl = loc[Fh]
    S = V0[ids]
    n = len(ids)
    # How strongly each vertex follows the CC0 surface (0 on the lower neck).
    follow = np.clip(headw[ids] + 0.35 * neckw[ids], 0, 1)
    face_pts = headw[ids] > 0.9  # cranium + face for the rigid match
    results = {}
    for sex in ("female", "male"):
        TV, TF = load_target(bdir, sex)
        # Initial guess: match head top, and the most forward point (nose tip).
        top_t = TV[:, 1].max()
        th = TV[TV[:, 1] > top_t - 0.32]
        tip_t = th[th[:, 2].argmax()]
        top_s = S[:, 1].max()
        tip_s = S[face_pts][S[face_pts][:, 2].argmax()]
        sc = (top_t - tip_t[1]) / (top_s - tip_s[1])
        X = (S - np.array([tip_s[0], top_s, tip_s[2]])) * sc + np.array([tip_t[0], top_t, tip_t[2]])
        keep = TV[:, 1] > top_t - 0.36
        tsel = np.nonzero(keep)[0]
        TN = vnormals(TV, TF)[tsel]
        T = TV[tsel]
        tree = cKDTree(T)
        # Rigid + scale ICP on cranium and face.
        P = X[face_pts]
        s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)
        for _ in range(30):
            d, i = tree.query(P)
            ok = d < np.percentile(d, 85)
            s, Rm, t = similarity(P[ok], T[i[ok]])
            P = s * P @ Rm.T + t
            X = s * X @ Rm.T + t
        d, _ = tree.query(P)
        print(f"{sex}: rigid fit mean {d.mean()*1000:.1f} mm", flush=True)
        # Non-rigid: per-vertex affine with edge stiffness (Amberg NICP).
        E = np.unique(np.sort(np.r_[Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]], axis=1), axis=0)
        m = len(E)
        Mi = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n))
        MG = sp.kron(Mi, sp.eye(4)).tocsr()
        D = sp.csr_matrix((np.c_[X, np.ones(n)].ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
        A0 = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
        Xa = A0.copy()
        pin = sp.diags(np.where(follow < 0.05, 50.0, 0.0)) @ D
        for alpha in [60, 30, 15, 8, 4, 2, 1]:
            for _ in range(3):
                V = D @ Xa
                d, i = tree.query(V)
                w = follow.copy()
                w[np.einsum("ij,ij->i", vnormals(V, Fl), TN[i]) < 0.5] = 0
                w[d > 0.02] = 0
                A = sp.vstack([alpha * MG, sp.diags(w) @ D, pin]).tocsc()
                B = np.r_[np.zeros((MG.shape[0], 3)), w[:, None] * T[i], pin @ A0]
                Xa = splu((A.T @ A).tocsc()).solve(A.T @ B)
            d, _ = tree.query(D @ Xa)
            print(f"{sex}: stiffness {alpha}: mean {d[follow > 0.5].mean()*1000:.2f} mm", flush=True)
        Vf = D @ Xa
        # Back into MHR head space (undo the similarity), so only shape changes.
        s, Rm, t = similarity(S, X)
        back = ((Vf - t) @ Rm) / s
        delta = (back - S) * follow[:, None]
        results[sex] = delta
        print(f"{sex}: max offset {np.linalg.norm(delta, axis=1).max()*1000:.1f} mm, mean {np.linalg.norm(delta, axis=1).mean()*1000:.2f} mm")
    with open(out, "wb") as f:
        f.write(b"FPHD0001" + struct.pack("<I", n))
        f.write(ids.astype("<u4").tobytes())
        for sex in ("female", "male"):
            f.write(results[sex].astype("<f4").tobytes())
    print(f"wrote {out}: {n} head vertices")


if __name__ == "__main__":
    main()
