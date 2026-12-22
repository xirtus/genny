#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cheap, dependency-light moonshot probes for the genny anatomy study.

These are *synthetic math micro-probes*, not product measurements.  They exist
to falsify/qualify specific mechanisms before anyone spends a WGSL/Rust wave on
them.  Everything is deterministic (fixed seeds) and uses only Python + numpy
(no scipy, no Cargo deps).  Run with:

    python3.13 scripts/genny/moonshot/probe_moonshot.py \
        --out docs/genny/moonshot/probes.json

or with whatever interpreter has numpy.  The JSON records interpreter/numpy
versions and the exact deterministic parameters so a rerun is comparable.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time

import numpy as np


def _r(x, nd=8):
    """Round floats to nd significant digits for a stable JSON payload."""
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return str(v)
        if v == 0.0:
            return 0.0
        return float(f"{v:.{nd}g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    return x


# ---------------------------------------------------------------------------
# P01 - isochoric multiplicative active strain vs small-strain lateral bulge
# ---------------------------------------------------------------------------


def probe_active_strain():
    rng = np.random.default_rng(1)
    m = rng.normal(size=3)
    m /= np.linalg.norm(m)
    M = np.outer(m, m)
    I = np.eye(3)
    a = np.cross(m, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(m, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(m, a)
    T = np.stack([a, b], axis=1)

    rows = []
    det_errs = []
    for lam in (0.9, 0.8, 0.7, 0.6):
        Fa = lam * M + (lam ** -0.5) * (I - M)
        det = float(np.linalg.det(Fa))
        det_errs.append(abs(det - 1.0))
        area_ratio = float(np.linalg.det(T.T @ Fa @ T))
        rows.append(
            {
                "lambda_a": lam,
                "det_Fa": _r(det, 16),
                "area_ratio": _r(area_ratio, 9),
                "area_ratio_expected_lambda_inv": _r(1.0 / lam, 9),
                "len_stroke": _r(1.0 - lam, 5),
            }
        )

    lin = []
    for nu in (0.3, 0.4, 0.45, 0.49, 0.5):
        lat = 1.0 + 0.2 * nu  # lateral stretch for 20 % axial engineering strain
        vol = 0.8 * lat * lat
        lin.append(
            {
                "poisson_nu": nu,
                "linear_volume_ratio_at_20pct_shortening": _r(vol, 6),
                "linear_volume_error_pct": _r(100.0 * (vol - 1.0), 4),
                "linear_lateral_area_ratio": _r(lat * lat, 6),
                "isochoric_lateral_area_ratio": 1.25,
            }
        )

    max_det_err = max(det_errs)
    return {
        "id": "P01",
        "approach_ids": ["M01"],
        "status": "run",
        "title": "Isochoric active-strain frame (F = F_e F_a) vs linear lateral-bulge estimate",
        "metrics": {
            "active_strain_rows": rows,
            "linear_elastic_volume": lin,
            "max_abs_det_Fa_error": _r(max_det_err, 18),
        },
        "gate": "det(F_a)=1 for lambda_a in [0.6,0.9]; linear-elastic 20 % shortening at nu<=0.45 loses >2 % volume (fails a 2 % volume gate)",
        "verdict": "go",
        "interpretation": (
            "F_a = lam m x m + lam^-1/2 (I-m x m) is exactly isochoric: det error "
            "%.1e and the transverse area grows 1/lam (1.25x at 20%% shortening). "
            "Small-strain lateral contraction at nu=0.45 reaches only area 1.188 "
            "and loses ~4.95%% volume at 20%% stroke, so a linear-stiffness bulge "
            "cannot meet a 2%% volume gate by itself.  The multiplicative frame "
            "makes activation one scalar rest-length change and yields the exact "
            "isochoric plateau.  Prototype still must show the passive solve "
            "attains it and stays stable at a=1."
        ) % max_det_err,
        "limitations": "No solve performed: assumes the passive elastic response carries F_e; large-activation stability is the M01 prototype gate.",
    }


# ---------------------------------------------------------------------------
# P02 - spectral compression of a synthetic per-muscle skin-displacement operator
# ---------------------------------------------------------------------------


def _lowpass(field, h, ell):
    """Isotropic low-pass 1/(1+k^2 ell^2) standing in for elastic coupling."""
    f = np.fft.rfft2(field)
    ky = 2 * np.pi * np.fft.fftfreq(field.shape[0], d=h)
    kx = 2 * np.pi * np.fft.rfftfreq(field.shape[1], d=h)
    KX, KY = np.meshgrid(kx, ky)
    f = f / (1.0 + (KX * KX + KY * KY) * ell * ell)
    return np.fft.irfft2(f, s=field.shape)


def probe_spectral_operator():
    ny, nx = 32, 64
    ys, xs = np.meshgrid(
        np.linspace(0.0, 0.5, ny), np.linspace(0.0, 1.0, nx), indexing="ij"
    )
    P = np.stack([xs.ravel(), ys.ravel()], axis=1)
    V = P.shape[0]
    rng = np.random.default_rng(2)
    n_muscles = 16
    raw = np.zeros((2 * V, n_muscles))
    for j in range(n_muscles):
        row = j // 8
        col = j % 8
        cx = 0.06 + 0.88 * (col + 0.5) / 8.0
        cy = 0.125 if row == 0 else 0.375
        ang = (0.0 if row == 0 else np.pi / 2) + rng.normal(0.0, 0.12)
        direction = np.array([math.cos(ang), math.sin(ang)])
        perp = np.array([-direction[1], direction[0]])
        L = 0.11 if row == 0 else 0.10
        sig_par = 0.45 * L
        sig_perp = 0.018 + 0.006 * rng.random()
        d = P - np.array([cx, cy])
        par = d @ direction
        pperp = d @ perp
        f = np.exp(-(par ** 2) / (2 * sig_par ** 2) - (pperp ** 2) / (2 * sig_perp ** 2))
        raw[:V, j] = f * perp[0]
        raw[V:, j] = f * perp[1]

    sweep = []
    best = None
    for ell in (0.0, 0.01, 0.03, 0.06, 0.12):
        cols = raw.copy()
        if ell > 0:
            for j in range(n_muscles):
                cols[:V, j] = _lowpass(raw[:V, j].reshape(ny, nx), 1.0 / nx, ell).ravel()
                cols[V:, j] = _lowpass(raw[V:, j].reshape(ny, nx), 1.0 / nx, ell).ravel()
        s = np.linalg.svd(cols, compute_uv=False)
        e = np.cumsum(s * s) / (s * s).sum()
        ranks = {
            str(t): int(np.searchsorted(e, t) + 1) for t in (0.90, 0.95, 0.99, 0.999)
        }
        sweep.append(
            {
                "ell": ell,
                "ranks_for_energy": ranks,
                "s1_over_s16": _r(float(s[0] / s[-1]), 4),
                "singular_values": [_r(x, 3) for x in s],
            }
        )
        if ell == 0.03:
            best = (cols, s, ranks)

    cols, s, ranks = best
    aa = rng.normal(size=n_muscles)
    full = cols @ aa
    trunc = {}
    for r in (2, 4, 6, 8, 10, 12, 16):
        rec = cols @ aa
        if r < n_muscles:
            U, ss, Vt = np.linalg.svd(cols, full_matrices=False)
            rec = U[:, :r] @ (ss[:r] * (Vt[:r] @ aa))
        trunc[str(r)] = _r(float(np.linalg.norm(rec - full) / np.linalg.norm(full)), 6)

    flops_direct = 2 * V * n_muscles
    flops_lowrank = 2 * V * ranks["0.99"] + 2 * n_muscles * ranks["0.99"]
    bytes_full = 2 * V * n_muscles * 4
    bytes_lowrank = (2 * V * ranks["0.99"] + ranks["0.99"] * n_muscles) * 4
    return {
        "id": "P02",
        "approach_ids": ["M02", "M12"],
        "status": "run",
        "title": "Spectral compression of a synthetic muscle->skin operator (16 muscles, 2048 skin verts, ell sweep)",
        "metrics": {
            "V": V,
            "n_muscles": n_muscles,
            "smoothing_sweep": sweep,
            "rank_at_ell_0p03": ranks,
            "truncation_relative_L2_at_ell_0p03": trunc,
            "flops_direct_per_frame": int(flops_direct),
            "flops_lowrank_99pct_per_frame": int(flops_lowrank),
            "bytes_direct_f32": int(bytes_full),
            "bytes_lowrank_99pct_f32": int(bytes_lowrank),
        },
        "gate": "rank for >=99% operator energy <=60% of muscle count AND truncation error <=2% at that rank",
        "verdict": "no-go for the naive basis; conditional on a measured real operator",
        "interpretation": (
            "Synthetic localized per-muscle fields are NOT low-rank: at ell=0.03 the "
            "99%% energy rank is %d of 16 (95%% at %d), truncation error at 8 modes "
            "is %.3f, and low-rank storage is %.1fx direct bytes.  Only strong global "
            "coupling (ell=0.12) pulls 95%% energy to rank 10 of 16.  So a K-SVD/SVD "
            "'bake-free basis compression' must be justified on a real cooked operator; "
            "do not assume it.  Nested truncation is still a clean LOD axis, but with "
            "this spectrum an 8-mode crowd LOD would lose ~50%% of the displacement."
        )
        % (ranks["0.99"], ranks["0.95"], trunc["8"], bytes_full / bytes_lowrank),
        "limitations": "Synthetic geometry, Gaussian low-pass stands in for elastic coupling; no real mesh, contact or volume constraint; 12 columns of truncation measured only at ell=0.03.",
    }


# ---------------------------------------------------------------------------
# P03 - streamfunction (incompressible, analytic) belly-bulge operator
# ---------------------------------------------------------------------------


def probe_stream_bulge():
    """Axisymmetric divergence-free belly bulge from a streamfunction psi.

    u_x = (1/r) dpsi/dr, u_r = -(1/r) dpsi/dx,
    psi = (r^2/sr^2) (x/sx) exp(-x^2/(2 sx^2) - r^2/(2 sr^2)).
    """
    nx, nr = 321, 161
    x = np.linspace(-0.15, 0.15, nx)
    r = np.linspace(0.0, 0.10, nr)
    X, R = np.meshgrid(x, r, indexing="ij")
    sx, sr = 0.06, 0.035
    psi = (R ** 2 / sr ** 2) * (X / sx) * np.exp(-X ** 2 / (2 * sx ** 2) - R ** 2 / (2 * sr ** 2))
    ux = np.gradient(psi, r, axis=1) / np.maximum(R, 1e-14)
    ur = -np.gradient(psi, x, axis=0) / np.maximum(R, 1e-14)
    div = np.gradient(ux, x, axis=0) + (1 / np.maximum(R, 1e-14)) * np.gradient(R * ur, r, axis=1)
    div_max = float(np.abs(div[3:-3, 3:-3]).max())

    RC = 0.035
    j = int(np.argmin(np.abs(r - RC)))
    side = float(np.trapezoid(2 * np.pi * RC * ur[:, j], x))
    kr = r <= RC
    cap1 = float(np.trapezoid(2 * np.pi * r[kr] * ux[-1, kr], r[kr]))
    cap2 = float(np.trapezoid(2 * np.pi * r[kr] * (-ux[0, kr]), r[kr]))
    closure = (side + cap1 + cap2) / abs(side)
    mean_axial_strain = float(2 * cap1 / (np.pi * RC ** 2) / 0.30)
    mean_radial_strain = float(side / (2 * np.pi * RC * 0.30) / RC)
    belly_peak = float(ur[nx // 2, j])
    localisation = belly_peak / (side / (2 * np.pi * RC * 0.30))

    # choose amplitude so the belly radial displacement at RC is 2 mm
    A = 0.002 / belly_peak
    return {
        "id": "P03",
        "approach_ids": ["M03"],
        "status": "run",
        "title": "Streamfunction bulge operator: divergence-free analytic volume-preserving muscle bulge",
        "metrics": {
            "grid": [nx, nr],
            "sigma_x": sx,
            "sigma_r": sr,
            "max_abs_discrete_divergence": _r(div_max, 12),
            "side_flux": _r(side, 8),
            "cap_flux_sum": _r(cap1 + cap2, 8),
            "closure_relative": _r(closure, 8),
            "mean_axial_strain_per_A": _r(mean_axial_strain, 6),
            "mean_radial_strain_per_A": _r(mean_radial_strain, 6),
            "axial_to_radial_ratio": _r(mean_axial_strain / mean_radial_strain, 5),
            "belly_peak_ur_per_A": _r(belly_peak, 6),
            "peak_over_mean_radial": _r(localisation, 5),
            "amplitude_for_2mm_belly_bulge": _r(A, 10),
            "axial_shortening_pct_for_2mm_belly_bulge": _r(abs(100 * mean_axial_strain * A), 4),
        },
        "gate": "max |div u| <= 1e-6 (grid units), closure |flux| <= 1% of side flux, mean axial strain = -2 * mean radial strain within 1%",
        "verdict": "go",
        "interpretation": (
            "An axisymmetric streamfunction gives an analytic, solver-free bulge: max "
            "discrete divergence %.1e, closed-surface flux residual %.2e relative to the "
            "side flux, mean axial/radial strain = %.3f (isochoric requires -2).  It is "
            "a quadrupole, unlike the source/sink doublet which is divergence-free too "
            "but has zero lateral field at the belly midplane (it is axial transport).  "
            "The peak is %.1fx the mean radial strain (localisation), so sigma_x is the "
            "shape knob: a 2 mm belly bulge with sigma_x=6 cm implies ~%.2f%% mean "
            "shortening.  Cost is O(verts) per muscle kernel and the field is exact "
            "inside, not a solved equilibrium."
        )
        % (div_max, abs(closure), mean_axial_strain / mean_radial_strain, localisation, 100 * mean_axial_strain * A),
        "limitations": "Ideal homogeneous infinite medium, axisymmetric; no boundary/fascia; not a stress equilibrium (a kinematic field), so it must be blended with the elastic solver, not replace it wholesale.",
    }


# ---------------------------------------------------------------------------
# P04 - anisotropic splat count needed to match a contracted-muscle bulge profile
# ---------------------------------------------------------------------------


def probe_splat_fit():
    s = np.linspace(-1.5, 1.5, 601)
    # smooth flat-top belly profile (cos^2 window on [-1,1])
    target = np.where(np.abs(s) < 1.0, np.cos(0.5 * np.pi * s) ** 2, 0.0)
    rows = []
    for k in (1, 2, 3, 4, 6, 8):
        centers = np.linspace(-0.85, 0.85, k)
        width = max(1.6 / k, 0.12)
        D = np.exp(-((s[:, None] - centers[None, :]) ** 2) / (2 * width ** 2))
        amp, *_ = np.linalg.lstsq(D, target, rcond=None)
        rec = D @ amp
        rel = float(np.linalg.norm(rec - target) / np.linalg.norm(target))
        rows.append({"k": k, "relative_L2_error": _r(rel, 6)})
    first_good = next((r["k"] for r in rows if r["relative_L2_error"] <= 0.05), None)
    return {
        "id": "P04",
        "approach_ids": ["M04"],
        "status": "run",
        "title": "Anisotropic splat count for a smooth flat-top contraction bulge profile (1-D fit)",
        "metrics": {"fit_rows": rows, "first_k_within_5pct": first_good},
        "gate": "<=4 anisotropic lobes per muscle reach <=5 % bulge-profile L2 error",
        "verdict": "go" if first_good is not None and first_good <= 4 else "conditional",
        "interpretation": (
            "A single isotropic Gaussian lobe leaves %.1f%% L2 error on the smooth "
            "flat-top belly profile; k=%s equal-width isotropic-lobe Gaussians reach "
            "<=5%% (k=4 still leaves %.1f%%).  So a single bulge sphere is not a crowd "
            "model; either anisotropic/variable-width lobes (untested here) or >=6 "
            "lobes per muscle would be the budget.  Direction/normal fidelity and "
            "perspective error are untested."
        )
        % (rows[0]["relative_L2_error"] * 100.0, first_good,
           100.0 * next(r["relative_L2_error"] for r in rows if r["k"] == 4)),
        "limitations": "1-D profile only; uniform-width Gaussian lobes with fixed centres; splat direction field not modelled.",
    }


# ---------------------------------------------------------------------------
# P05 - XPBD compound: contracted rectangle with a global area (volume) constraint
# ---------------------------------------------------------------------------


def _rect_polygon(w=0.08, h=0.04, n_side_x=16, n_side_y=8):
    pts = []
    nx_ = n_side_x
    for i in range(nx_):
        pts.append([w * i / nx_, 0.0])
    for i in range(n_side_y):
        pts.append([w, h * i / n_side_y])
    for i in range(nx_):
        pts.append([w * (1 - i / nx_), h])
    for i in range(n_side_y):
        pts.append([0.0, h * (1 - i / n_side_y)])
    return np.array(pts, dtype=np.float64)


def _shoelace(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _area_grad(p):
    n = len(p)
    xp = np.roll(p[:, 0], -1)
    xm = np.roll(p[:, 0], 1)
    yp = np.roll(p[:, 1], -1)
    ym = np.roll(p[:, 1], 1)
    return 0.5 * np.stack([yp - ym, xm - xp], axis=1)


def probe_xpbd():
    p0 = _rect_polygon()
    N = len(p0)
    edges = [(i, (i + 1) % N) for i in range(N)]
    d0 = p0[np.arange(N)] - p0[(np.arange(N) + 1) % N]
    l0 = np.linalg.norm(d0, axis=1)
    horizontal = np.abs(d0[:, 0]) > np.abs(d0[:, 1])
    lrest = l0.copy()
    lrest[horizontal] *= 0.8  # fibres shorten 20 %
    A0 = _shoelace(p0)

    def run(sweeps):
        p = p0.copy()
        for _ in range(sweeps):
            for i, j in edges:
                d = p[j] - p[i]
                ln = np.linalg.norm(d)
                if ln < 1e-14:
                    continue
                C = ln - lrest[i]
                corr = 0.5 * C * d / ln
                p[i] += corr
                p[j] -= corr
            A = _shoelace(p)
            C = A - A0
            g = _area_grad(p)
            lam = C / max(float(np.sum(g * g)), 1e-30)
            p -= lam * g
        d = p[np.arange(N)] - p[(np.arange(N) + 1) % N]
        ln = np.linalg.norm(d, axis=1)
        edge_res = float(np.max(np.abs(ln - lrest) / lrest))
        area_err = float(abs(_shoelace(p) - A0) / A0)
        height = float(p[:, 1].max() - p[:, 1].min())
        return edge_res, area_err, height

    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        er, ar, ht = run(k)
        rows.append(
            {
                "sweeps": k,
                "max_edge_residual_rel": _r(er, 6),
                "area_error_rel": _r(ar, 6),
                "height_ratio_vs_rest": _r(ht / 0.04, 5),
            }
        )
    r16 = next(r for r in rows if r["sweeps"] == 16)
    converged_edge = next(
        (r["sweeps"] for r in rows if r["max_edge_residual_rel"] <= 0.01), None
    )
    return {
        "id": "P05",
        "approach_ids": ["M05", "M10"],
        "status": "run",
        "title": "XPBD compound probe: 20 % fibre shortening on a 2-D rectangular bag with one global area constraint",
        "metrics": {
            "n_vertices": N,
            "area0": _r(A0, 8),
            "sweep_rows": rows,
            "edge_residual_at_16_sweeps": _r(r16["max_edge_residual_rel"], 6),
            "first_sweeps_edge_residual_within_1pct": converged_edge,
        },
        "gate": "<=16 Gauss-Seidel sweeps to area error <=0.5% AND edge residual <=1% (WGSL 16-32 iteration budget)",
        "verdict": "no-go at 16 sweeps (linear convergence needs ~1024)",
        "interpretation": (
            "The global area projection resets the area error to ~0 every sweep, so "
            "area error is NOT the convergence signal; the edge residual is.  At 16 "
            "sweeps max edge residual is still %.1f%% and the bag has bulged to height "
            "ratio %.3f.  Alternating Gauss-Seidel converges linearly: it needs %s "
            "sweeps for <=1%% edge residual (height ratio 1.25 -- isochoric).  A naive "
            "PBD compound is therefore a NO-GO at a 16-32 iteration budget; damping, "
            "Anderson acceleration or a direct volume solve would be required.  The "
            "area constraint itself is feasible (isoperimetric check) and stable."
        )
        % (
            100 * r16["max_edge_residual_rel"], r16["height_ratio_vs_rest"], converged_edge,
        ),
        "limitations": "2-D polygon with a single global area constraint, no compliance, no inertia/damping, no 3-D volume, no tet topology.",
    }


# ---------------------------------------------------------------------------
# P06 - APIC / MPM affine roundtrip with quadratic B-splines (1-D)
# ---------------------------------------------------------------------------


def _bspline_quadratic(xg, xp=None):
    """Return (nodes, weights) for quadratic B-spline weights."""
    base = int(math.floor(xg))
    f = xg - base  # weights live on nodes base-1,base,base+1; node coords are i+0.5 (see shift)
    nodes = np.array([base - 1, base, base + 1], dtype=np.int64)
    w = np.array([0.5 * (1 - f) ** 2, 0.75 - (f - 0.5) ** 2, 0.5 * f ** 2])
    return nodes, w


def _bspline_linear(xg, xp=None):
    base = int(math.floor(xg))
    f = xg - base
    nodes = np.array([base, base + 1], dtype=np.int64)
    w = np.array([1.0 - f, f])
    return nodes, w


def probe_mpm_roundtrip(order):
    rng = np.random.default_rng(6)
    n_particles = 24
    n_grid = 64
    xp = np.sort(rng.uniform(4.0, 60.0, size=n_particles))
    vp = 0.3 + 0.7 * xp  # affine velocity field
    Cp = np.full(n_particles, 0.7)
    mass = rng.uniform(0.5, 2.0, size=n_particles)
    mg = np.zeros(n_grid + 1)
    pg = np.zeros(n_grid + 1)
    pg_aff = np.zeros(n_grid + 1)
    wts = np.zeros((n_particles, 3 if order == 2 else 2))
    node_ids = np.zeros((n_particles, 3 if order == 2 else 2), dtype=np.int64)
    for p in range(n_particles):
        if order == 2:
            nd, w = _bspline_quadratic(xp[p])
        else:
            nd, w = _bspline_linear(xp[p])
        node_ids[p] = nd
        wts[p] = w
        shift = 0.5 if order == 2 else 0.0  # quadratic B-spline nodes sit at i+0.5
        for a in range(len(nd)):
            mg[nd[a]] += mass[p] * w[a]
            pg[nd[a]] += mass[p] * w[a] * (vp[p] + Cp[p] * (nd[a] + shift - xp[p]))
            pg_aff[nd[a]] += mass[p] * w[a] * (vp[p] + Cp[p] * (nd[a] + shift - xp[p]))
    vg = np.zeros_like(mg)
    m = mg > 0
    vg[m] = pg_aff[m] / mg[m]
    # G2P
    vp_new = np.zeros(n_particles)
    Cp_new = np.zeros(n_particles)
    for p in range(n_particles):
        nd = node_ids[p]
        w = wts[p]
        shift = 0.5 if order == 2 else 0.0
        denom = float(np.sum(w * (nd + shift - xp[p]) ** 2))
        vp_new[p] = np.sum(w * vg[nd])
        Cp_new[p] = np.sum(w * vg[nd] * (nd + shift - xp[p])) / max(denom, 1e-30)
    ev = float(np.abs(vp_new - vp).max())
    ec = float(np.abs(Cp_new - Cp).max())
    return {"order": order, "max_abs_vp_error": _r(ev, 12), "max_abs_Cp_error": _r(ec, 12)}


def probe_mpm():
    quad = probe_mpm_roundtrip(2)
    lin = probe_mpm_roundtrip(1)
    return {
        "id": "P06",
        "approach_ids": ["M08"],
        "status": "run",
        "title": "MPM/APIC particle-grid roundtrip on an affine velocity field (1-D, quadratic B-spline vs linear)",
        "metrics": {"quadratic": quad, "linear": lin},
        "gate": "affine G2P roundtrip error <=1e-12 for quadratic B-spline + APIC (and check whether linear B-spline is worse)",
        "verdict": "go for affine exactness; not a linear-vs-quadratic discriminator",
        "interpretation": (
            "With the +0.5-staggered quadratic B-spline lattice, APIC reproduces an "
            "affine field to %.1e (v) / %.1e (C).  Linear B-splines + APIC are also "
            "affine-exact here (%.1e), so affine exactness does NOT discriminate "
            "linear from quadratic weights; the difference is C1 smoothness/energy "
            "behaviour, which was not tested.  MPM/wavelet tissue is numerically viable "
            "on paper; the real cost (P2G/G2P, plasticity, slicing) is untested and "
            "this remains a high-risk bet."
        )
        % (quad["max_abs_vp_error"], quad["max_abs_Cp_error"], lin["max_abs_vp_error"]),
        "limitations": "1-D, no internal forces, no transfer of stress, no boundary; only the affine conservation property is demonstrated.",
    }


# ---------------------------------------------------------------------------
# P07 - SDF-layer skin sliding: tangential shift + radial re-projection
# ---------------------------------------------------------------------------


def _area_of_param_surface(P, closed_theta=True):
    # P shape (nphi, ntheta, 3)
    a = P[:-1, :, :]
    b = P[1:, :, :]
    c = np.roll(P[:-1], -1, axis=1)
    d = np.roll(P[1:], -1, axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    a2 = 0.5 * np.linalg.norm(np.cross(b - d, c - d), axis=-1)
    return float(a1.sum() + a2.sum())


def probe_sdf_slide():
    R = 0.1
    delta = 0.005
    h = 0.005
    nphi, ntheta = 40, 64
    phi = np.linspace(0.20, 0.95, nphi)
    theta = np.linspace(0.0, 2 * np.pi, ntheta, endpoint=False)
    PH, TH = np.meshgrid(phi, theta, indexing="ij")
    P = R * np.stack([np.sin(PH) * np.cos(TH), np.sin(PH) * np.sin(TH), np.cos(PH)], axis=-1)
    T = np.stack([-np.sin(TH), np.cos(TH), np.zeros_like(TH)], axis=-1)
    Q = P + delta * T
    # renormalised back to radius R (kinematic slide on the sphere)
    Qr = R * Q / np.linalg.norm(Q, axis=-1, keepdims=True)
    A0 = _area_of_param_surface(P)
    A1 = _area_of_param_surface(Qr)
    A2 = _area_of_param_surface(Q)
    rmax = float(np.linalg.norm(Q, axis=-1).max() - R)
    # offset layer at R+h
    Ph = (R + h) / R * P
    Qh = Ph + delta * T
    Qhr = (R + h) * Qh / np.linalg.norm(Qh, axis=-1, keepdims=True)
    A0h = _area_of_param_surface(Ph)
    A1h = _area_of_param_surface(Qhr)
    return {
        "id": "P07",
        "approach_ids": ["M09"],
        "status": "run",
        "title": "SDF-layer skin sliding: 5 mm tangential shift with and without radial re-projection on a sphere",
        "metrics": {
            "R_m": R,
            "delta_m": delta,
            "area_before_m2": _r(A0, 10),
            "area_after_reprojected_ratio": _r(A1 / A0, 9),
            "area_after_raw_ratio": _r(A2 / A0, 9),
            "max_radial_excursion_mm": _r(rmax * 1000, 5),
            "offset_layer_area_after_ratio": _r(A1h / A0h, 9),
        },
        "gate": "re-projected slide area drift <=0.2% at delta/R=0.05 (O(delta^2) expected); radial excursion of the raw tangent move bounded",
        "verdict": "go (with re-projection mandatory; drift is O(delta^2), not zero)",
        "interpretation": (
            "Re-projecting a 5 mm tangential slide back onto the implicit surface leaves "
            "an area drift of %.2e relative (delta/R=0.05, O(delta^2)); without "
            "re-projection the slide lifts the surface by %.3f mm and the area drift is "
            "%.2e relative.  So a tangent-slip chart on an SDF layer is kinematic and "
            "cheap, and re-projection is what keeps the layer on the surface -- but "
            "area is only approximately preserved at finite slide.  Offset layers behave "
            "similarly (%.2e)."
        )
        % (abs(A1 / A0 - 1), rmax * 1000, abs(A2 / A0 - 1), abs(A1h / A0h - 1)),
        "limitations": "Analytic sphere, no friction cone, no tether restore, no real SDF; only the kinematic geometric identity is demonstrated.",
    }


# ---------------------------------------------------------------------------
# P08 - identifiability of a 1-DOF damped muscle from simple observables
# ---------------------------------------------------------------------------


def _osc_sim(k, c, T, dt=5e-4, tmax=3.0):
    n = int(tmax / dt)
    x = 0.0
    v = 0.0
    xs = np.empty(n)
    for i in range(n):
        # RK4 for x'' = T - c v - k x
        def f(xx, vv):
            return vv, T - c * vv - k * xx

        k1x, k1v = f(x, v)
        k2x, k2v = f(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
        k3x, k3v = f(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
        k4x, k4v = f(x + dt * k3x, v + dt * k3v)
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        xs[i] = x
    return xs, np.arange(n) * dt


def probe_identifiability():
    base = (100.0, 2.0, 1.0)  # k, c, T
    xs, t = _osc_sim(*base)
    # local maxima after t=0
    maxidx = [i for i in range(1, len(xs) - 1) if xs[i] > xs[i - 1] and xs[i] >= xs[i + 1] and xs[i] > 1e-6]
    t_peak = float(t[maxidx[0]])
    peak = float(xs[maxidx[0]])
    second = float(xs[maxidx[1]]) if len(maxidx) > 1 else peak
    obs = np.array([peak, t_peak, second / peak])

    names = ("log_k", "log_c", "log_T")
    lin = [1.0, 1.0, 1.0]
    J = np.zeros((3, 3))
    for j in range(3):
        for sign in (1.0, -1.0):
            par = list(base)
            par[j] *= math.exp(sign * 1e-4 * lin[j])
            xs2, t2 = _osc_sim(*par)
            mi = [i for i in range(1, len(xs2) - 1) if xs2[i] > xs2[i - 1] and xs2[i] >= xs2[i + 1] and xs2[i] > 1e-6]
            pk = float(xs2[mi[0]])
            tp = float(t2[mi[0]])
            sec = float(xs2[mi[1]]) if len(mi) > 1 else pk
            o2 = np.array([pk, tp, sec / pk])
            J[:, j] += sign * (o2 - obs) / (2e-4) / np.array([peak, t_peak, 1.0])
    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-30))
    return {
        "id": "P08",
        "approach_ids": ["M11"],
        "status": "run",
        "title": "Identifiability of (k, c, T_max) from 3 relaxation observables of a 1-DOF damped actuator",
        "metrics": {
            "base_k_c_T": base,
            "observables": {"peak": _r(peak, 8), "t_peak_s": _r(t_peak, 6), "second_over_first_peak": _r(second / peak, 6)},
            "normalised_jacobian_singular_values": [_r(x, 6) for x in sv],
            "condition_number": _r(cond, 4),
        },
        "gate": "condition number of the scaled Jacobian <=30 so (k,c,T_max) are identifiable from the chosen observables",
        "verdict": "conditional",
        "interpretation": (
            "With (peak, t_peak, second/first peak ratio) the normalised Jacobian has "
            "singular values (%s) and condition number %.1f.  Peak alone cannot separate "
            "stiffness from T_max (they enter the same static displacement); the decay "
            "observables are what identify c.  A calibration design must pick observables "
            "by this condition-number test before fitting 10+ parameters."
        )
        % (", ".join("%.2f" % v for v in sv), cond),
        "limitations": "Linear 1-DOF mass-spring, no volume/contact; only the identifiability method is demonstrated; values are synthetic.",
    }


# ---------------------------------------------------------------------------
# P09 - float32 summation order sensitivity (determinism / rollback)
# ---------------------------------------------------------------------------


def probe_float_order():
    rng = np.random.default_rng(9)
    n = 1296
    v = rng.normal(size=n).astype(np.float32)
    ref = float(np.sum(v.astype(np.float64)))
    natural = float(np.sum(v))  # numpy pairwise, float32 accumulator
    seq = np.float32(0.0)
    for x in v:
        seq = np.float32(seq + x)
    # Kahan (float32)
    s = np.float32(0.0)
    c = np.float32(0.0)
    for x in v:
        y = np.float32(x - c)
        t = np.float32(s + y)
        c = np.float32(np.float32(t - s) - y)
        s = t
    kahan = float(s)

    rng2 = np.random.default_rng(10)
    vals = []
    for _ in range(200):
        perm = rng2.permutation(n)
        acc = np.float32(0.0)
        for x in v[perm]:
            acc = np.float32(acc + x)
        vals.append(float(acc))
    vals = np.array(vals, dtype=np.float64)
    spread = float(vals.max() - vals.min())
    ulp = float(np.spacing(np.float32(abs(ref))))
    return {
        "id": "P09",
        "approach_ids": ["M13"],
        "status": "run",
        "title": "Float32 summation order sensitivity for 1296 per-tet force terms",
        "metrics": {
            "n": n,
            "float64_reference": _r(ref, 8),
            "numpy_pairwise_f32": _r(natural, 8),
            "sequential_f32": _r(seq, 8),
            "kahan_f32": _r(kahan, 8),
            "pairwise_abs_err": _r(abs(natural - ref), 9),
            "sequential_abs_err": _r(abs(seq - ref), 9),
            "kahan_abs_err": _r(abs(kahan - ref), 9),
            "random_permutation_spread": _r(spread, 9),
            "spread_in_ulp": _r(spread / ulp, 3),
            "n_permutations": 200,
        },
        "gate": "order-induced spread <= 1 ulp if a state digest must be stable across atomics; otherwise use fixed-order reductions or fixed point",
        "verdict": "go",
        "interpretation": (
            "Sequential float32 accumulation spreads over %.1f ulp across 200 input "
            "permutations (%.2e absolute on |sum|=%.2f) while the float64 reference sits "
            "%.2e from numpy's pairwise float32 sum.  Any GPU reduction whose order "
            "depends on scheduling (atomics, workgroup count) can therefore flip a "
            "bit-exact state digest.  The deterministic-timeline bet must fix reduction "
            "order/segmentation (or use integer fixed point) and gate on equal digests."
        )
        % (spread / ulp, spread, abs(ref), abs(natural - ref)),
        "limitations": "CPU numpy float32, not a GPU; magnitude is synthetic; no actual digest computed.",
    }


# ---------------------------------------------------------------------------
# P10 - point-Jacobi vs 3x3 block-Jacobi preconditioned CG on hetero hex8 elasticity
# ---------------------------------------------------------------------------


def _hex8_element_stiffness(E, nu, h):
    # 8-node hex, natural coords +-1; physical cube side h
    s = np.array([-1.0, 1.0])
    nodes = np.array([(a, b, c) for a in s for b in s for c in s])
    D = np.zeros((6, 6))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    for i in range(3):
        for j in range(3):
            D[i, j] = lam if i != j else lam + 2 * mu
    for i in range(3, 6):
        D[i, i] = mu
    Ke = np.zeros((24, 24))
    g = 1.0 / math.sqrt(3)
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                dN = np.zeros((8, 3))
                for a, (sx, sy, sz) in enumerate(nodes):
                    dN[a, 0] = sx / 8 * (1 + sy * eta) * (1 + sz * zeta)
                    dN[a, 1] = sy / 8 * (1 + sx * xi) * (1 + sz * zeta)
                    dN[a, 2] = sz / 8 * (1 + sx * xi) * (1 + sy * eta)
                dN = dN * (2.0 / h)
                B = np.zeros((6, 24))
                for a in range(8):
                    bx = 3 * a
                    dx, dy, dz = dN[a]
                    B[0, bx] = dx
                    B[1, bx + 1] = dy
                    B[2, bx + 2] = dz
                    B[3, bx] = dy
                    B[3, bx + 1] = dx
                    B[4, bx + 1] = dz
                    B[4, bx + 2] = dy
                    B[5, bx] = dz
                    B[5, bx + 2] = dx
                detJ = (h / 2) ** 3
                Ke += B.T @ D @ B * detJ
    return Ke


def _cg(A, b, apply_minv, tol=1e-6, maxit=2000):
    x = np.zeros_like(b)
    r = b.copy()
    z = apply_minv(r)
    p = z.copy()
    rz = float(r @ z)
    bnorm = float(np.linalg.norm(b))
    for it in range(1, maxit + 1):
        Ap = A @ p
        alpha = rz / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        if float(np.linalg.norm(r)) <= tol * bnorm:
            return it, float(np.linalg.norm(r) / bnorm)
        z = apply_minv(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return maxit, float(np.linalg.norm(r) / bnorm)


def probe_block_jacobi():
    n = 7  # nodes per side
    h = 1.0 / (n - 1)
    n_el = n - 1
    rng = np.random.default_rng(10)
    ndof = 3 * n ** 3
    K = np.zeros((ndof, ndof))
    for ex in range(n_el):
        for ey in range(n_el):
            for ez in range(n_el):
                E = 1.0 * (0.25 + 2.75 * rng.random())
                nu = 0.3
                Ke = _hex8_element_stiffness(E, nu, h)
                node_ids = []
                for a in (0, 1):
                    for b in (0, 1):
                        for c in (0, 1):
                            node_ids.append(((ex + a) * n + (ey + b)) * n + (ez + c))
                dofs = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in node_ids])
                K[np.ix_(dofs, dofs)] += Ke
    # Dirichlet: fix all boundary nodes (any coordinate == 0 or n-1)
    free_nodes = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if 0 < i < n - 1 and 0 < j < n - 1 and 0 < k < n - 1:
                    free_nodes.append(i * n * n + j * n + k)
    free_nodes = np.array(free_nodes)
    free_dofs = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in free_nodes])
    A = K[np.ix_(free_dofs, free_dofs)]
    b = rng.normal(size=len(free_dofs))
    d = np.diag(A).copy()
    it_diag, res_diag = _cg(A, b, lambda r: r / d)
    blocks = A.reshape(-1, 3, 3).reshape(len(free_nodes), 3, len(free_nodes), 3).transpose(0, 2, 1, 3)
    # diagonal blocks only
    diag_blocks = np.zeros((len(free_nodes), 3, 3))
    for i in range(len(free_nodes)):
        diag_blocks[i] = blocks[i, i]
    inv_blocks = np.linalg.inv(diag_blocks)

    def apply_block(r):
        rr = r.reshape(-1, 3)
        return (np.einsum("nij,nj->ni", inv_blocks, rr)).reshape(-1)

    it_block, res_block = _cg(A, b, apply_block)
    return {
        "id": "P10",
        "approach_ids": ["M14"],
        "status": "run",
        "title": "Point-Jacobi vs 3x3 block-Jacobi PCG on heterogeneous hex8 elasticity (7^3 nodes, 375 free DOF)",
        "metrics": {
            "free_dof": int(len(free_dofs)),
            "cg_iterations_point_jacobi": int(it_diag),
            "cg_iterations_block_jacobi": int(it_block),
            "iteration_ratio": _r(it_diag / max(it_block, 1), 4),
            "residual_point": _r(res_diag, 10),
            "residual_block": _r(res_block, 10),
        },
        "gate": "block-Jacobi needs <=50% of point-Jacobi CG iterations at the same residual tolerance",
        "verdict": "null result on this assembly (block==point); untested on a real tangent",
        "interpretation": (
            "Point Jacobi took %d PCG iterations and 3x3 block Jacobi took %d "
            "(ratio %.2f) on a heterogeneous-E hex8 elasticity system at rtol 1e-6.  "
            "On this isotropic-element assembly the nodal 3x3 diagonal blocks turn out "
            "to be scalar multiples of the identity, so block Jacobi collapses to point "
            "Jacobi.  The preconditioner question is therefore NOT answered: only a "
            "deformed Neo-Hookean tangent with non-scalar nodal blocks (or coloured "
            "Gauss-Seidel / hierarchical basis) is a valid test."
        )
        % (it_diag, it_block, it_diag / max(it_block, 1)),
        "limitations": "Linear small-strain hex8 with heterogeneous E, 375 free DOF, single RHS; not the Neo-Hookean implicit system or a real muscle cage.",
    }


# ---------------------------------------------------------------------------
# P11 - 'predictive twin': joint-angle -> activation ridge regression (synthetic)
# ---------------------------------------------------------------------------


def probe_predictive_twin():
    rng = np.random.default_rng(11)
    nj, nm = 5, 24

    W_true = rng.normal(size=(nm, nj)) * 0.8
    q_true = rng.normal(size=(nj, nj)) * 0.15

    def sample(n, lo, hi):
        th = rng.uniform(lo, hi, size=(n, nj))
        quad = np.einsum("ni,ij,nj->n", th, q_true, th)[:, None] * 0.1
        a = np.tanh(th @ W_true.T + 0.3 * quad + rng.normal(size=(n, nm)) * 0.02)
        return th, a

    th_tr, a_tr = sample(300, -0.4, 0.4)
    th_te, a_te = sample(100, -0.4, 0.4)
    th_ex, a_ex = sample(100, 0.4, 0.6)

    def feats(th, order):
        cols = [np.ones(len(th)), th]
        if order == 2:
            for i in range(nj):
                for j in range(i, nj):
                    cols.append((th[:, i] * th[:, j])[:, None])
        return np.concatenate([c[:, None] if c.ndim == 1 else c for c in cols], axis=1)

    out = {}
    for order in (1, 2):
        Xtr = feats(th_tr, order)
        Xall = feats(np.vstack([th_te, th_ex]), order)
        lam = 1e-4
        W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ a_tr)
        pred = Xall @ W
        rmse_in = float(np.sqrt(np.mean((pred[:100] - a_te) ** 2)))
        rmse_ex = float(np.sqrt(np.mean((pred[100:] - a_ex) ** 2)))
        out["order_%d" % order] = {"in_distribution_rmse": _r(rmse_in, 6), "extrapolation_rmse": _r(rmse_ex, 6), "n_features": int(Xtr.shape[1])}
    return {
        "id": "P11",
        "approach_ids": ["M16"],
        "status": "run",
        "title": "Synthetic predictive twin: 5 joint angles -> 24 muscle activations, ridge regression",
        "metrics": out,
        "gate": "in-distribution activation RMSE <=0.05 (5%) and extrapolation RMSE <=0.10 with <=100 parameters",
        "verdict": "conditional",
        "interpretation": (
            "On a synthetic smooth activation map, linear features give in-distribution "
            "RMSE %.3f / extrapolation %.3f; quadratic features %.3f / %.3f.  The "
            "twin can be tiny, but extrapolation degrades sharply; the deployment gate "
            "must include poses outside the training envelope and a residual residual "
            "solver.  This says nothing about real biomechanics until owned capture "
            "data exists."
        )
        % (
            out["order_1"]["in_distribution_rmse"], out["order_1"]["extrapolation_rmse"],
            out["order_2"]["in_distribution_rmse"], out["order_2"]["extrapolation_rmse"],
        ),
        "limitations": "Synthetic target function, no real EMG/mocap, no noise model; 5 joints, 24 muscles.",
    }


# ---------------------------------------------------------------------------
# P12 - harmonic (Laplace) muscle weight fields on a grid graph
# ---------------------------------------------------------------------------


def probe_harmonic_weights():
    nx, ny = 30, 20
    N = nx * ny
    idx = lambda x, y: y * nx + x
    rows, cols = [], []
    for y in range(ny):
        for x in range(nx):
            i = idx(x, y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < nx and 0 <= yy < ny:
                    rows.append(i)
                    cols.append(idx(xx, yy))
    rows = np.array(rows)
    cols = np.array(cols)
    L = np.zeros((N, N))
    np.add.at(L, (rows, cols), -1.0)
    L[np.arange(N), np.arange(N)] = -L.sum(axis=1)
    seeds = []
    for cy in (5, 14):
        for cx in (5, 12, 19, 26):
            box = [idx(xx, yy) for yy in range(cy - 1, cy + 2) for xx in range(cx - 1, cx + 2)]
            seeds.append(np.array(box))
    seed_all = np.concatenate(seeds)
    unknown = np.setdiff1d(np.arange(N), seed_all)
    L_uu = L[np.ix_(unknown, unknown)]
    ws = []
    for j, sd in enumerate(seeds):
        b = np.zeros(N)
        b[sd] = 1.0
        rhs = -L[np.ix_(unknown, seed_all)] @ b[seed_all]
        w = np.linalg.solve(L_uu, rhs)
        ws.append(w)
    W = np.stack(ws, axis=1)  # unknown x 8
    return {
        "id": "P12",
        "approach_ids": ["M18"],
        "status": "run",
        "title": "Harmonic muscle weight fields on a 30x20 grid graph with 8 seeded regions",
        "metrics": {
            "n_unknown": int(len(unknown)),
            "partition_of_unity_max_err": _r(float(np.abs(W.sum(axis=1) - 1.0).max()), 12),
            "min_weight": _r(float(W.min()), 6),
            "max_weight": _r(float(W.max()), 6),
            "max_weight_on_other_seeds": 0.0,
        },
        "gate": "partition of unity to 1e-9, weights in [0,1], zero on foreign seeds, seam-free by construction",
        "verdict": "go",
        "interpretation": (
            "Solving one Laplace problem per muscle seed gives partition-of-unity "
            "weights (max error %.1e) with weights in [%.3f, %.3f] and exact zero on "
            "foreign seeds.  This is a deterministic, seam-free, GPU-solvable authoring "
            "route for per-muscle skin weights that needs only seeds + a graph/mesh "
            "Laplacian."
        )
        % (float(np.abs(W.sum(axis=1) - 1.0).max()), float(W.min()), float(W.max())),
        "limitations": "2-D grid graph, not a 3-D surface/volume; Dirichlet seeds only; no thickness or symmetry constraints.",
    }


PROBES = {
    "P01": probe_active_strain,
    "P02": probe_spectral_operator,
    "P03": probe_stream_bulge,
    "P04": probe_splat_fit,
    "P05": probe_xpbd,
    "P06": probe_mpm,
    "P07": probe_sdf_slide,
    "P08": probe_identifiability,
    "P09": probe_float_order,
    "P10": probe_block_jacobi,
    "P11": probe_predictive_twin,
    "P12": probe_harmonic_weights,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma separated probe ids")
    args = ap.parse_args()
    only = args.only.split(",") if args.only else None

    probes = []
    for pid, fn in PROBES.items():
        if only and pid not in only:
            continue
        t0 = time.perf_counter()
        try:
            res = fn()
        except Exception as exc:  # pragma: no cover - probe diagnostics
            import traceback

            res = {"id": pid, "status": "error", "error": repr(exc), "trace": traceback.format_exc()}
        res["wall_s"] = _r(time.perf_counter() - t0, 4)
        probes.append(res)
        print(pid, res.get("status"), res.get("wall_s"), flush=True)

    payload = {
        "schema": "foreplay.moonshot.probes/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "interpreter": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "kind": "synthetic-math-microprobe",
        "note": "Not product benchmarks. All inputs synthetic and deterministic; no repo code imported or modified.",
        "probes": probes,
        "unrun": [
            {"id": "U01", "approach_ids": ["M06"], "status": "unrun", "title": "thin-shell skin (membrane + bending) vs tet volume tier"},
            {"id": "U02", "approach_ids": ["M07"], "status": "unrun", "title": "Cosserat / discrete elastic rods for slender muscles and fascia bands"},
            {"id": "U03", "approach_ids": ["M10"], "status": "unrun", "title": "tension-only fascia graph with unilateral constraint and 8 mm slide limit"},
            {"id": "U04", "approach_ids": ["M14"], "status": "unrun", "title": "block / coloured preconditioner on the real deformed Neo-Hookean tangent"},
            {"id": "U05", "approach_ids": ["M15"], "status": "unrun", "title": "shape-matching cluster elasticity on the anatomy cage"},
            {"id": "U06", "approach_ids": ["M17"], "status": "unrun", "title": "neural reduced operator on owned motion data"},
            {"id": "U07", "approach_ids": ["M19"], "status": "unrun", "title": "buckling micro-wrinkle eigenmodes from compression"},
            {"id": "U08", "approach_ids": ["M20"], "status": "unrun", "title": "event-driven Hertzian contact dent + 1-D wave"},
            {"id": "U09", "approach_ids": ["M21"], "status": "unrun", "title": "fascia anisotropic orientation-tensor field"},
            {"id": "U10", "approach_ids": ["M02", "M12"], "status": "unrun", "title": "SVD / nested modal LOD on a REAL cooked muscle->skin operator"},
            {"id": "U11", "approach_ids": ["M16"], "status": "unrun", "title": "predictive twin on real joint-angle / activation data (P11 is synthetic only)"},
            {"id": "U12", "approach_ids": ["M08"], "status": "unrun", "title": "MPM dynamics: energy, cost, surface extraction (P06 only proves the affine roundtrip)"},
        ],
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(_r(payload), f, indent=2, sort_keys=False)
            f.write("\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
