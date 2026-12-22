#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Carries Google GNM Head's face shapes onto the people mesh.

    python3 -I scripts/people/cook_gnm_face.py GNM_HEAD.npz GNM_BODY.npz GNM_REPO/gnm/shape/data \
        crates/foreplay-people/data/mhr_people.fpb crates/foreplay-people/data/gnm_face.fpgf

GNM_HEAD.npz and GNM_BODY.npz are Google's published `gnm_head.npz` and
`gnm_body.npz` (huggingface.co/google) and
GNM_REPO a checkout of github.com/google/GNM (both Apache-2.0). Needs NumPy and
SciPy; takes about half a minute.

1. Fit GNM (its 170 head identity shapes, move, turn, scale) to the mean head
   of the people mesh: landmarks first, then point-to-plane.
2. For every head vertex of the people mesh take the closest point on the
   fitted GNM skin that faces the same way, and read GNM's shapes there.
   Vertices without a good partner (eyeball cover, deep ear folds) are filled
   in smoothly from their neighbours. Everything fades out down the neck.
3. The fitted coefficients are stored as `origin`: `mean + shapes * (c - origin)`
   is the head GNM would give for `c`, with our mesh's own fine detail kept.
4. GNM Body starts from the same head, so the way its first two shapes (mostly
   body mass and sex) move the face is solved for as head coefficients. The mix
   that leaves the male/female difference alone is `weight`, per BMI point.
"""

import struct
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

K = 170  # head identity shapes (the rest are eyes and teeth)
FADE_CM = (144.5, 150.5)  # neck height over which the shapes fade in

# Face points of the people mesh's mean head, cm (x to the side, y up, z front).
POINTS = {
    "canthus_in": (2.0, 162.09, 11.8), "canthus_out": (4.59, 162.06, 11.17),
    "up_mid": (3.17, 162.75, 12.12), "lo_mid": (3.25, 161.87, 12.01),
    "nasion": (0, 163.1, 13.15), "tip": (0, 159.25, 15.57), "subnasale": (0, 157.85, 14.09),
    "corner": (2.45, 155.45, 12.71), "lip_up": (0, 156.34, 14.4), "lip_lo": (0, 154.85, 14.16),
    "seam": (0, 155.76, 13.59), "menton": (0, 151.15, 12.95),
}
# The same points among GNM's 68 sparse landmarks (left and right).
SPARSE68 = {
    "canthus_in": [39, 42], "canthus_out": [36, 45], "up_mid": [37, 38, 43, 44],
    "lo_mid": [40, 41, 46, 47], "nasion": [27], "tip": [30], "subnasale": [33],
    "corner": [48, 54], "lip_up": [51], "lip_lo": [57], "seam": [62, 66], "menton": [8],
}  # fmt: skip


def read_people(path):
    """Mean mesh of the FPPL0001 basis: vertices (cm) and triangles."""
    b = open(path, "rb").read()
    assert b[:8] == b"FPPL0001"
    nv, nt, nuv, nj, kb, _ = struct.unpack("<6I", b[8:32])
    v = np.frombuffer(b, "<f4", nv * 3, 32).reshape(-1, 3).astype(float) * 100
    at = 32 + nv * 12 + kb * 4 + kb * nv * 6 + nj * 12 + kb * nj * 12 + nj * 28
    return v, np.frombuffer(b, "<u2", nt * 3, at).reshape(-1, 3).astype(int)


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def sample(v, f, step=0.06):
    """Points and normals spread over a mesh, about `step` cm apart."""
    nv, t = normals(v, f)[f], v[f]
    k = np.clip(np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / step), 1, 16)
    p, q = [], []
    for m in np.unique(k).astype(int):
        s = k == m
        for i in range(m + 1):
            for j in range(m + 1 - i):
                w = np.array([i, j, m - i - j]) / m
                p.append(np.einsum("k,nkd->nd", w, t[s]))
                q.append(np.einsum("k,nkd->nd", w, nv[s]))
    p, q = np.concatenate(p), np.concatenate(q)
    return p, q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)


def similarity(a, b):
    """Scale, turn about x and move that take points `a` to `b`."""
    best = None
    for ang in np.linspace(-0.5, 0.5, 201):
        c, s = np.cos(ang), np.sin(ang)
        r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        p = a @ r.T
        ma, mb = p.mean(0), b.mean(0)
        ma[0] = mb[0] = 0
        k = ((p - ma) * (b - mb)).sum() / ((p - ma) ** 2).sum()
        e = ((k * (p - ma) - b + mb) ** 2).sum()
        if best is None or e < best[0]:
            best = (e, k, r, mb - k * ma)
    return best[1:]


def closest(p, a, b, c):
    """Barycentric weights of the closest points of triangles abc to p."""
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    dot = lambda x, y: (x * y).sum(-1)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    w = np.stack([va, vb, vc], -1) / (va + vb + vc + 1e-30)[..., None]
    o = np.zeros_like(d1)

    def put(m, *x):
        w[m] = np.stack(x, -1)[m]

    t = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30)
    put((va <= 0) & (d4 >= d3) & (d5 >= d6), o, 1 - t, t)
    t = d2 / (d2 - d6 + 1e-30)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, o, t)
    t = d1 / (d1 - d3 + 1e-30)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, o)
    put((d6 >= 0) & (d5 <= d6), o, o, o + 1)
    put((d3 >= 0) & (d4 <= d3), o, o + 1, o)
    put((d1 <= 0) & (d2 <= 0), o + 1, o, o)
    return w


def fit(template, shapes, tris, groups, lm_index, lm_weight, target, target_tris, points, ridge=0.01):
    """GNM coefficients (then move, scale, tilt) for a head in GNM's frame."""
    p, q = sample(target, target_tris)
    tree, centre = cKDTree(p), np.array([0, 28, 8.0])
    d, one, o = template - centre, np.ones(len(template)), np.zeros(len(template))
    rigid = np.stack([
        np.c_[one, o, o], np.c_[o, one, o], np.c_[o, o, one], d / 10, np.c_[o, -d[:, 2], d[:, 1]] / 10,
    ])  # fmt: skip
    jac = np.concatenate([shapes, rigid]).transpose(1, 0, 2)
    weight = np.where(groups["skin_exterior"], np.where(groups["hockey_mask"], 1.5, 0.5), 0)
    weight[(template[:, 1] < target[:, 1].min() + 1) | groups["mouth_sock"] | groups["eye_sockets"]] = 0
    idx = np.random.default_rng(0).permutation(np.flatnonzero(weight > 0))[:9000]
    rows, goal, strength = [], [], []
    for name, at in SPARSE68.items():
        for i in at:
            a = (jac[lm_index[i]] * lm_weight[i][:, None, None]).sum(0)
            here = (template[lm_index[i]] * lm_weight[i][:, None]).sum(0)
            want = points[name].copy()
            paired = len(at) > 1 and name != "seam"
            want[0] *= np.sign(here[0]) if paired else 1
            for axis in (0, 1) if name in ("canthus_in", "canthus_out", "corner") else (1,):
                rows.append(a[:, axis])
                goal.append(want[axis] - here[axis])
                strength.append({"seam": 2, "corner": 1.5, "canthus_in": 2, "canthus_out": 2}.get(name, 1) / len(at) ** 0.5)
    strength = np.array(strength) * np.sqrt(len(idx) / len(rows)) * 0.12
    rows, goal = np.array(rows) * strength[:, None], np.array(goal) * strength
    n = jac.shape[1]
    reg = np.r_[np.full(n - 5, ridge) * np.sqrt(len(idx)) * 0.3, np.full(5, 1e-3)]
    cur, r = template.copy(), np.arange(len(idx))
    for step in range(15):
        mine = normals(cur, tris)[idx]
        dist, j = tree.query(cur[idx], k=8)
        s = np.where((q[j] * mine[:, None]).sum(2) > 0.55, dist, 9)
        best = s.argmin(1)
        w = np.where(s[r, best] < (1.5 if step < 4 else 0.8), weight[idx], 0)
        hit, tn = p[j[r, best]], q[j[r, best]]
        a = np.einsum("nkd,nd->nk", jac[idx], tn) * w[:, None]
        x = np.r_[a, rows, np.diag(reg)]
        y = np.r_[((hit - template[idx]) * tn).sum(1) * w, goal, np.zeros(n)]
        sol = np.linalg.solve(x.T @ x, x.T @ y)
        cur = template + np.einsum("nkd,k->nd", jac, sol)
    face = groups["hockey_mask"][idx] & (w > 0)
    err = 10 * np.sqrt((((cur[idx] - hit) * tn).sum(1)[face] ** 2).mean())
    return cur, sol[: n - 5], err


def decode(path, labels, draws=4000):
    """Coefficients the semantic sampler gives for each row of label weights."""
    z = np.load(path)
    latent = np.random.default_rng(1).normal(size=(draws, int(z["latent_dim"])))
    out = []
    for lab in labels:
        x = np.concatenate([latent, np.tile(lab, (draws, 1))], 1)
        for i, a in enumerate(z["activations"]):
            x = x @ z[f"kernel_{i}"] + z[f"bias_{i}"]
            x = np.maximum(x, 0) if str(a) == "relu" else x
        out.append(x)
    return np.array(out)


def close_lips(move, p, n):
    """Takes the lips' parting out of an expression, keeping the rest of it.

    `p` and `n` are the mean head's vertices (cm) and normals. Along the mouth
    the upper and lower lip meet halfway between where the expression puts
    them; the correction fades out about a centimetre away from the seam.
    """
    u = np.clip(p[:, 0] / 2.45, -1, 1)
    high = p[:, 1] - (155.77 - 0.29 * u * u)
    # Near the seam the lips curl past each other, so the way a vertex faces
    # tells upper (down) from lower (up) better than its height.
    side = np.tanh(2 * (high / 0.3 - n[:, 1]))
    lips = (np.abs(p[:, 0]) < 2.6) & (p[:, 2] > 11.5) & (np.abs(high) < 0.3)
    x = np.linspace(-2.6, 2.6, 27)

    def along(m, s):
        near = lips & (s * side > 0.8)
        w = np.exp(-(((x[:, None] - p[near, 0]) / 0.25) ** 2)) + 1e-9
        return w @ m[near] / w.sum(1, keepdims=True)

    fade = side * np.exp(-((high / 0.9) ** 2)) * (p[:, 2] > 10.5)
    for _ in range(4):
        gap = (along(move, 1) - along(move, -1)) / 2
        move = move - np.stack([np.interp(p[:, 0], x, gap[:, a], 0, 0) for a in range(3)], 1) * fade[:, None]
    return move


def curl_lips(move, p, n):
    """Turns the inside of parted lips away from the opening.

    The people mesh has no inside of the mouth: its lips run back to a weld.
    GNM's partner points thin out in there, so the back of each lip lags and
    hangs in the gap like a skirt. Behind the rim, each lip is lifted off the
    opening, more the further back it is and only where the lips have parted.
    `p` and `n` are the mean head's vertices (cm) and normals.
    """
    ax = np.abs(p[:, 0])
    u = np.clip(ax / 2.45, 0, 1)
    high = p[:, 1] - (155.77 - 0.29 * u * u)
    side = np.sign(high / 0.3 - n[:, 1])
    rim = np.interp(ax, [0, 0.5, 1, 1.4, 1.73, 2.1, 2.4], [13.9, 13.85, 13.7, 13.5, 13.3, 13.0, 12.75])
    lips = (ax < 2.5) & (np.abs(high) < 0.25) & (p[:, 2] > 11.5)
    depth = rim - p[:, 2]
    x, y = np.linspace(-2.5, 2.5, 41), p[:, 1] + move[:, 1]

    def edge(s):
        near = lips & (side == s) & (np.abs(depth) < 0.12)
        w = np.exp(-(((x[:, None] - p[near, 0]) / 0.12) ** 2)) + 1e-9
        return w @ y[near] / w.sum(1)

    upper, lower = edge(1), edge(-1)
    parted = np.interp(p[:, 0], x, np.clip((upper - lower - 0.15) / 0.3, 0, 1))
    out = move.copy()
    for s, at in ((1, upper), (-1, lower)):
        back = lips & (side == s) & (depth > 0)
        clear = np.interp(p[:, 0], x, at) + s * 0.35 * depth
        lift = np.maximum(s * (clear - y), 0) * parted
        out[back, 1] += s * lift[back]
    return out


def body_weight(path, template, ident, skin, sexes):
    """Head coefficients per BMI point, and the BMI of the average body.

    `sexes` is the coefficient difference between the average man and woman.
    """
    z = np.load(path)
    v, tris = z["template_vertex_positions"].astype(float) * 100, z["triangles"].astype(int)
    first = [i for i, n in enumerate(z["identity_names"]) if str(n).startswith("body")][:2]
    moves = z["vertex_identity_basis"][first].astype(float) * 100
    # The two templates share their head; only the origin differs.
    at = template + v[v[:, 1].argmax()] - template[template[:, 1].argmax()]
    gap, j = cKDTree(v).query(at)
    same = np.flatnonzero(skin & (gap < 1e-3) & (template[:, 1] > 16))
    assert len(same) > 5000, "the head and body files do not share a head"
    d, o = at[same] - at[same].mean(0), np.zeros(len(same))
    rigid = [np.eye(3)[k] + 0 * d for k in range(3)] + [np.c_[o, -d[:, 2], d[:, 1]] / 10]
    a = np.concatenate([ident[:, same], np.array(rigid)]).reshape(K + 4, -1).T
    reg = np.diag(np.r_[np.full(K, 0.005 * len(same) ** 0.5), np.zeros(4)])
    want = moves[:, j[same]].reshape(2, -1).T
    c = np.linalg.solve(a.T @ a + reg.T @ reg, a.T @ want)
    left, c = np.sqrt(((a @ c - want) ** 2).mean() * 3) * 10, c[:K].T
    print(f"body mass on the head: {np.sqrt((want**2).mean() * 3) * 10:.1f} mm rms, {left:.2f} mm not covered")
    mix = np.array([-(c[1] @ sexes), c[0] @ sexes])
    mix *= np.sign(mix[0]) / np.linalg.norm(mix)

    # BMI from the volume of the outer skin at about 1010 kg/m^3.
    edges = sp.coo_matrix((np.ones(2 * len(tris)), (tris[:, :2].T.ravel(), tris[:, 1:].T.ravel())), shape=(len(v),) * 2)
    part = connected_components(edges, False)[1]
    outer = tris[part[tris[:, 0]] == np.bincount(part).argmax()]

    def bmi(s):
        p = (v + s * np.tensordot(mix, moves, 1)) / 100
        x, y, w = (p[outer[:, k]] for k in range(3))
        return (x * np.cross(y, w)).sum() / 6 * 1010 / np.ptp(p[:, 1]) ** 2

    per_step = (bmi(1) - bmi(-1)) / 2
    print(f"average BMI {bmi(0):.1f}, {per_step:.1f} per step, mix {mix.round(2)}")
    return mix @ c / per_step, bmi(0)


def main():
    head, body, data, people, dest = sys.argv[1:6]
    z = np.load(head)
    groups = {str(n): z["vertex_groups"][i] > 0.5 for i, n in enumerate(z["vertex_group_names"])}
    template = z["template_vertex_positions"].astype(float) * 100
    ident = z["vertex_identity_basis"][:K].astype(float) * 100
    tris = z["triangles"].astype(int)
    tris = tris[groups["skin_exterior"][tris].all(1)]
    lm = np.array([[float(x) for x in l.split()] for l in open(f"{data}/landmarks/head_sparse_68.txt")])
    lm_index, lm_weight = lm[:, [0, 2, 4]].astype(int), lm[:, [1, 3, 5]]

    # The mean head of the people mesh in GNM's frame.
    v, f = read_people(people)
    f = f[(v[f][:, :, 1] > 143).all(1)]
    used = np.unique(f)
    f, mean = np.searchsorted(used, f), v[used]
    marks = (template[lm_index] * lm_weight[..., None]).sum(1)
    theirs = {}
    for name, at in SPARSE68.items():
        p = marks[at].copy()
        p[:, 0] = np.abs(p[:, 0]) if len(at) > 1 and name != "seam" else 0
        theirs[name] = p.mean(0)
    k, r, t = similarity(np.array([POINTS[n] for n in SPARSE68], float), np.array(list(theirs.values())))
    target = k * mean @ r.T + t
    points = {n: k * r @ np.array(POINTS[n], float) + t for n in SPARSE68}
    cur, origin, err = fit(template, ident, tris, groups, lm_index, lm_weight, target, f, points)
    print(f"GNM on the mean head: {err:.2f} mm rms over the face")

    # Partner point on GNM's skin for each vertex.
    n, r_ = len(target), np.arange(len(target))
    nv, ng = normals(target, f), normals(cur, tris)
    _, near = cKDTree(cur[tris].mean(1)).query(target, k=40)
    cand = tris[near]
    w = closest(target[:, None], cur[cand[..., 0]], cur[cand[..., 1]], cur[cand[..., 2]])
    dist = np.linalg.norm(np.einsum("nkc,nkcd->nkd", w, cur[cand]) - target[:, None], axis=2)
    nq = np.einsum("nkc,nkcd->nkd", w, ng[cand])
    same = (nq / (np.linalg.norm(nq, axis=2, keepdims=True) + 1e-9) * nv[:, None]).sum(2)
    j = (dist + 0.6 * (1 - same).clip(0) + np.where(same < 0.2, 9, 0)).argmin(1)
    dist, same, tri, w = dist[r_, j], same[r_, j], cand[r_, j], w[r_, j]
    trust = np.exp(-((dist / 0.12) ** 2)) * np.clip((same - 0.3) / 0.5, 0, 1) ** 2
    e = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0)
    at = np.einsum("nc,ncd->nd", w, template[tri])
    here = np.linalg.norm(target[e[:, 0]] - target[e[:, 1]], axis=1)
    there = np.linalg.norm(at[e[:, 0]] - at[e[:, 1]], axis=1)
    np.multiply.at(trust, e[there > 2.2 * here + 0.15].ravel(), 0.3)
    print(f"{(trust > 0.5).mean():.0%} of head vertices have a close partner")

    y = mean[:, 1]
    trust[y < 146] = 1
    s = np.clip((y - FADE_CM[0]) / (FADE_CM[1] - FADE_CM[0]), 0, 1)
    fade = (s * s * (3 - 2 * s))[:, None]
    adj = sp.coo_matrix((np.r_[1 / here, 1 / here], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    lap = sp.eye(n) - sp.diags(1 / np.asarray(adj.sum(1)).ravel()) @ adj
    solve = splu((sp.diags(trust + 1e-4) + 0.05 * lap.T @ lap).tocsc()).solve

    def carry(shapes):
        """GNM shapes (cm, its frame) on our vertices (metres, our frame)."""
        out = np.stack([solve((trust + 1e-4)[:, None] * np.einsum("nc,ncd->nd", w, x[tri]) * fade) for x in shapes])
        out[:, y < FADE_CM[0]] = 0
        return (out @ r) / k / 100

    ours = carry(ident)
    # Average face of each sampler label: 2 sexes by 4 groups.
    labels = [np.r_[np.eye(2)[g], np.eye(4)[h]] for g in range(2) for h in range(4)]
    faces = decode(f"{data}/semantic_sampler/identity_decoder_model.npz", labels)[:, :, :K]
    average = faces.mean(1)
    weight, bmi = body_weight(body, template, ident, groups["skin_exterior"], average[4:].mean(0) - average[:4].mean(0))
    # Average coefficients of each of the sampler's 20 expressions, as shapes.
    exprs = decode(f"{data}/semantic_sampler/expression_decoder_model.npz", np.eye(20)).mean(1)
    exprs = np.tensordot(exprs, z["expression_basis"].astype(float) * 100, 1)
    moves = carry(exprs)
    # A twenty-first: "happy" with the lips closed, the everyday smile.
    facing = normals(mean, f)
    smile = close_lips(moves[5] * 100, mean, facing) / 100
    moves = np.stack([curl_lips(m * 100, mean, facing) / 100 for m in moves] + [smile])

    keep = np.flatnonzero(np.abs(ours).max((0, 2)) > 0)
    blob = [b"FPGF0002", struct.pack("<4I", len(keep), K, len(labels), len(moves)), used[keep].astype("<u4").tobytes()]
    blob += [origin.astype("<f4").tobytes(), average.astype("<f4").tobytes(), faces.std(1).mean(0).astype("<f4").tobytes()]
    blob += [weight.astype("<f4").tobytes(), struct.pack("<f", bmi)]
    for block in (ours[:, keep], moves[:, keep]):
        scale = np.abs(block).max((1, 2)) / 32767
        blob += [scale.astype("<f4").tobytes(), np.round(block / scale[:, None, None]).astype("<i2").tobytes()]
    open(dest, "wb").write(b"".join(blob))
    print(f"{dest}: {len(keep)} vertices, {K} identity and {len(moves)} expression shapes, {sum(map(len, blob))} bytes")


if __name__ == "__main__":
    main()
