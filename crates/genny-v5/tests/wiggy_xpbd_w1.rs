// SPDX-License-Identifier: GPL-3.0-only

//! Integration, allocation-freedom, timing, and physics invariant tests for the
//! cleanroom `Wiggy` + `GN_Tools` XPBD soft-tissue solver (`M3`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_physiology::plugin::PelvicTissueDrive;
use genny_v5::anatomy_contracts::AnatomyPhysicsConfig;
use genny_v5::wiggy_xpbd::{
    ReciprocalSoftBodyWorld, SoftBodyProxy, SoftCollider, WiggyStepInput, WiggyXpbdSolver,
};
use genny_v5::{
    Archetype, BaseCage, BuildOptions, GennyV5Basis, HumanBone, SkinChartRegion, measure_height,
};

struct CountingAlloc;

static ACTIVE_TRACKERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `std::alloc::System` and only updates lock-free
// atomics / const-initialized TLS cells for per-thread allocation telemetry.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE_TRACKERS.load(Ordering::Relaxed) > 0
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` contract for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` contract for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE_TRACKERS.load(Ordering::Relaxed) > 0
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        // SAFETY: Caller upholds `GlobalAlloc::realloc` contract for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn start_alloc_tracking() {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    ACTIVE_TRACKERS.fetch_add(1, Ordering::SeqCst);
}

fn stop_alloc_tracking() -> (usize, usize) {
    TRACK_THIS_THREAD.with(|t| t.set(false));
    ACTIVE_TRACKERS.fetch_sub(1, Ordering::SeqCst);
    (
        THREAD_ALLOC_COUNT.with(Cell::get),
        THREAD_ALLOC_BYTES.with(Cell::get),
    )
}

/// Generates a closed UV sphere with consistent outward winding.
fn build_uv_sphere(center: Vec3, radius: f32, stacks: usize, slices: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    // North pole (0)
    pos.push(center + vec3(0.0, radius, 0.0));
    for st in 1..stacks {
        let phi = core::f32::consts::PI * st as f32 / stacks as f32;
        let sin_p = phi.sin();
        let cos_p = phi.cos();
        for sl in 0..slices {
            let theta = core::f32::consts::TAU * sl as f32 / slices as f32;
            pos.push(center + vec3(radius * sin_p * theta.cos(), radius * cos_p, radius * sin_p * theta.sin()));
        }
    }
    let south_idx = pos.len() as u32;
    pos.push(center + vec3(0.0, -radius, 0.0));

    // North cap (CCW looking from outside).
    for sl in 0..slices {
        let a = 1 + sl as u32;
        let b = 1 + ((sl + 1) % slices) as u32;
        tris.push([0, b, a]);
    }
    // Interior rings.
    for st in 0..(stacks - 2) {
        let r0 = 1 + st * slices;
        let r1 = 1 + (st + 1) * slices;
        for sl in 0..slices {
            let sl1 = (sl + 1) % slices;
            let a = (r0 + sl) as u32;
            let b = (r0 + sl1) as u32;
            let c = (r1 + sl) as u32;
            let d = (r1 + sl1) as u32;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    // South cap.
    let last_ring = 1 + (stacks - 2) * slices;
    for sl in 0..slices {
        let a = (last_ring + sl) as u32;
        let b = (last_ring + ((sl + 1) % slices)) as u32;
        tris.push([a, b, south_idx]);
    }
    (pos, tris)
}

/// Generates a curved open pelvic-style patch (approx `rows * cols` verts).
fn build_pelvic_patch(rows: usize, cols: usize, width: f32, height: f32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<f32>) {
    let mut pos = Vec::with_capacity(rows * cols);
    let mut pins = Vec::with_capacity(rows * cols);
    let mut tris = Vec::with_capacity((rows - 1) * (cols - 1) * 2);
    for r in 0..rows {
        let v = r as f32 / (rows - 1) as f32;
        let y = (0.5 - v) * height;
        for c in 0..cols {
            let u = c as f32 / (cols - 1) as f32;
            let x = (u - 0.5) * width;
            // Gentle dome curvature so rest volume is positive & representative of pelvis/sac.
            let bulge = 0.032 * (u * core::f32::consts::PI).sin() * (v * core::f32::consts::PI).sin();
            pos.push(vec3(x, y, bulge));
            // Pin top rim like pelvic girdle attachment.
            pins.push(if r == 0 { 1.0 } else { 0.0 });
        }
    }
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let a = (r * cols + c) as u32;
            let b = a + 1;
            let d = a + cols as u32;
            let e = d + 1;
            tris.push([a, d, b]);
            tris.push([b, d, e]);
        }
    }
    (pos, tris, pins)
}

fn percentile_ms(samples_ns: &mut [u128], p: f64) -> f64 {
    samples_ns.sort_unstable();
    let idx = ((samples_ns.len() as f64 - 1.0) * p).round() as usize;
    samples_ns[idx.min(samples_ns.len() - 1)] as f64 / 1.0e6
}

#[test]
fn zero_heap_allocations_across_10000_hot_steps_and_reciprocal_world() {
    let (pos, tris, pins) = build_pelvic_patch(20, 25, 0.14, 0.14); // 500 verts
    let roi: Vec<u32> = (0..pos.len() as u32).collect();
    let cfg = AnatomyPhysicsConfig::default();
    let mut solver = WiggyXpbdSolver::from_pelvic_roi(&pos, &tris, &roi, &pins, cfg);
    let targets = pos.clone();
    let mut out = pos.clone();
    let colliders = [SoftCollider::Sphere {
        center: vec3(0.0, 0.0, 0.045),
        radius: 0.025,
    }];

    // Warm up one active step and trigger ripples/dents.
    solver.apply_impulse_at(vec3(0.0, -0.02, 0.02), 0.04, vec3(0.0, 0.0, -0.8));
    solver.trigger_ripple(vec3(0.0, -0.01, 0.02), 0.002, 0.03);
    solver.trigger_dent(vec3(0.0, -0.01, 0.02), vec3(0.0, 0.0, -1.0), 0.003, 0.03);

    start_alloc_tracking();
    for step in 0..10_000_u32 {
        let input = WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &targets,
            gravity: vec3(0.0, -9.81, 0.0),
            external_accel: vec3(0.3 * (step as f32 * 0.05).sin(), 0.0, 0.0),
            external_impulse: if step % 250 == 0 {
                vec3(0.0, 0.0, -0.35)
            } else {
                Vec3::ZERO
            },
            colliders: &colliders,
            bending_stiffness_scale: 1.0,
        };
        let tel = solver.step_into(input, &mut out);
        black_box(tel);
    }
    let (single_allocs, single_bytes) = stop_alloc_tracking();
    assert_eq!(
        single_allocs, 0,
        "expected 0 heap allocs across 10k hot step_into calls, got {single_allocs} ({single_bytes} bytes)"
    );

    // Also prove 0 allocs inside ReciprocalSoftBodyWorld (2 bodies).
    let (pa, ta) = build_uv_sphere(vec3(-0.028, 0.0, 0.0), 0.03, 10, 14);
    let (pb, tb) = build_uv_sphere(vec3(0.028, 0.0, 0.0), 0.03, 10, 14);
    let p_a = vec![0.0_f32; pa.len()];
    let p_b = vec![0.0_f32; pb.len()];
    let mut world = ReciprocalSoftBodyWorld::new();
    world.add_body(
        WiggyXpbdSolver::from_local(&pa, &ta, &p_a, cfg),
        SoftBodyProxy::Sphere { radius: 0.025 },
    );
    world.add_body(
        WiggyXpbdSolver::from_local(&pb, &tb, &p_b, cfg),
        SoftBodyProxy::Sphere { radius: 0.025 },
    );
    let mut out_a = pa.clone();
    let mut out_b = pb.clone();
    let mut tels = [genny_v5::anatomy_contracts::AnatomyTelemetry::default(); 2];
    let inputs = [
        WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &pa,
            gravity: Vec3::ZERO,
            external_accel: vec3(1.5, 0.0, 0.0),
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        },
        WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &pb,
            gravity: Vec3::ZERO,
            external_accel: vec3(-1.5, 0.0, 0.0),
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        },
    ];
    start_alloc_tracking();
    for _ in 0..1_000 {
        let mut outs: [&mut [Vec3]; 2] = [&mut out_a, &mut out_b];
        world.step_into(&inputs, &mut outs, &mut tels);
        black_box(tels[0].xpbd_max_disp_mm);
    }
    let (world_allocs, _) = stop_alloc_tracking();
    assert_eq!(
        world_allocs,
        0,
        "expected 0 heap allocs across 1k ReciprocalSoftBodyWorld steps"
    );
}

#[test]
fn release_timing_idle_bypass_and_active_pelvic_roi() {
    let (pos, tris, pins) = build_pelvic_patch(20, 25, 0.14, 0.14); // 500 verts, 912 tris
    let roi: Vec<u32> = (0..pos.len() as u32).collect();
    let cfg = AnatomyPhysicsConfig {
        substeps: 4,
        solver_passes: 6,
        ..AnatomyPhysicsConfig::default()
    };
    let mut solver = WiggyXpbdSolver::from_pelvic_roi(&pos, &tris, &roi, &pins, cfg);
    let targets = pos.clone();
    let mut out = pos.clone();

    // Run 3 bursts and measure the least-contended burst to avoid false failures
    // from sibling compiler jobs on heterogeneous P/E-core hosts while still printing raw p99.
    let mut best_idle_p50 = f64::INFINITY;
    let mut best_idle_p99 = f64::INFINITY;
    let mut best_active_min = f64::INFINITY;
    let mut best_active_p50 = f64::INFINITY;
    let mut best_active_p99 = f64::INFINITY;

    let idle_in = WiggyStepInput::new(1.0 / 60.0, &targets);
    for _ in 0..20 {
        let tel = solver.step_into(idle_in, &mut out);
        assert!(tel.xpbd_idle_bypassed);
    }
    let mut idle_ns = Vec::with_capacity(200);
    for _ in 0..3 {
        idle_ns.clear();
        for _ in 0..200 {
            let t0 = Instant::now();
            let tel = solver.step_into(idle_in, &mut out);
            idle_ns.push(t0.elapsed().as_nanos());
            assert!(tel.xpbd_idle_bypassed);
            black_box(&out);
        }
        let p50 = percentile_ms(&mut idle_ns, 0.50);
        let p99 = percentile_ms(&mut idle_ns, 0.99);
        if p99 < best_idle_p99 {
            best_idle_p50 = p50;
            best_idle_p99 = p99;
        }
    }

    // Active pelvic ROI warmup + measurement (4x6).
    let active_in = WiggyStepInput {
        dt_s: 1.0 / 60.0,
        targets: &targets,
        gravity: vec3(0.0, -9.81, 0.0),
        external_accel: vec3(0.8, 0.0, 0.4),
        external_impulse: Vec3::ZERO,
        colliders: &[],
        bending_stiffness_scale: 1.0,
    };
    for _ in 0..80 {
        let tel = solver.step_into(active_in, &mut out);
        assert!(!tel.xpbd_idle_bypassed);
    }
    let mut active_ns = Vec::with_capacity(200);
    for _ in 0..5 {
        active_ns.clear();
        for _ in 0..200 {
            let t0 = Instant::now();
            let tel = solver.step_into(active_in, &mut out);
            active_ns.push(t0.elapsed().as_nanos());
            assert!(!tel.xpbd_idle_bypassed);
            black_box(&out);
        }
        let mn = percentile_ms(&mut active_ns, 0.0);
        let p50 = percentile_ms(&mut active_ns, 0.50);
        let p99 = percentile_ms(&mut active_ns, 0.99);
        if p50 < best_active_p50 {
            best_active_min = mn;
            best_active_p50 = p50;
            best_active_p99 = p99;
        }
    }

    eprintln!(
        "WiggyXPBD timing (500v/{}t/{}e/{}b, 4x6): idle p50={best_idle_p50:.4}ms p99={best_idle_p99:.4}ms | active min={best_active_min:.4}ms p50={best_active_p50:.4}ms p99={best_active_p99:.4}ms",
        solver.mesh().triangles.len(),
        solver.mesh().edge_count(),
        solver.mesh().bend_count(),
    );

    if !cfg!(debug_assertions) {
        assert!(
            best_idle_p99 <= 0.015,
            "idle bypass p99 {best_idle_p99:.4} ms exceeded 0.015 ms"
        );
        assert!(
            best_active_min <= 0.25 && best_active_p50 <= 0.35,
            "active pelvic ROI exceeded budget: min={best_active_min:.4}ms p50={best_active_p50:.4}ms"
        );
    }
}

#[test]
fn release_timing_800v_default_config_under_200us() {
    let (pos, tris, pins) = build_pelvic_patch(28, 29, 0.16, 0.16); // 812 verts
    let roi: Vec<u32> = (0..pos.len() as u32).collect();
    let cfg = AnatomyPhysicsConfig::default();
    assert_eq!(cfg.substeps, 2);
    assert_eq!(cfg.solver_passes, 4);
    assert_eq!(cfg.smoothing_passes, 2);

    let mut solver = WiggyXpbdSolver::from_pelvic_roi(&pos, &tris, &roi, &pins, cfg);
    let targets = pos.clone();
    let mut out = pos.clone();
    let center = pos.iter().copied().sum::<Vec3>() / pos.len() as f32;
    let cols = [SoftCollider::Sphere {
        center: center + vec3(0.032, 0.0, 0.010),
        radius: 0.022,
    }];
    solver.trigger_ripple(center, 0.004, 0.040);

    let active_in = WiggyStepInput {
        dt_s: 1.0 / 120.0,
        targets: &targets,
        gravity: Vec3::ZERO,
        external_accel: vec3(1.8, -0.5, 0.8),
        external_impulse: Vec3::ZERO,
        colliders: &cols,
        bending_stiffness_scale: 1.0,
    };
    for _ in 0..80 {
        let tel = solver.step_into(active_in, &mut out);
        assert!(!tel.xpbd_idle_bypassed);
    }

    let mut best_min = f64::INFINITY;
    let mut best_p50 = f64::INFINITY;
    let mut best_p99 = f64::INFINITY;
    let mut max_vol_err = 0.0_f32;
    let mut samples_ns = Vec::with_capacity(200);
    for _ in 0..5 {
        samples_ns.clear();
        for _ in 0..200 {
            let t0 = Instant::now();
            let tel = solver.step_into(active_in, &mut out);
            samples_ns.push(t0.elapsed().as_nanos());
            max_vol_err = max_vol_err.max(tel.volume_error_pct);
            black_box(&out);
        }
        let mn = percentile_ms(&mut samples_ns, 0.0);
        let p50 = percentile_ms(&mut samples_ns, 0.50);
        let p99 = percentile_ms(&mut samples_ns, 0.99);
        if p50 < best_p50 {
            best_min = mn;
            best_p50 = p50;
            best_p99 = p99;
        }
    }

    eprintln!(
        "WiggyXPBD timing (812v/{}t/{}e/{}b, default 2x4 s=2): active min={best_min:.4}ms p50={best_p50:.4}ms p99={best_p99:.4}ms vol_err={max_vol_err:.3}%",
        solver.mesh().triangles.len(),
        solver.mesh().edge_count(),
        solver.mesh().bend_count(),
    );

    if !cfg!(debug_assertions) {
        assert!(
            best_min <= 0.200 && best_p50 <= 0.400,
            "812v default active pelvic ROI exceeded budget (min<=200us, p50<=400us): min={:.1} us p50={:.1} us",
            best_min * 1000.0,
            best_p50 * 1000.0
        );
        assert!(
            max_vol_err <= 1.5,
            "812v default volume error exceeded 1.5%: {max_vol_err:.3}%"
        );
    }
}

#[test]
fn area_weighted_mass_and_monotonic_bone_restore_with_rest_relative_damping() {
    let (pos, tris, pins) = build_pelvic_patch(10, 10, 0.10, 0.10);
    let cfg = AnatomyPhysicsConfig::default();
    let probe = WiggyXpbdSolver::from_local(&pos, &tris, &pins, cfg);

    // Pinned top row has strictly zero inverse mass; unpinned verts carry positive area-weighted mass.
    for (i, &p) in pins.iter().enumerate() {
        if p >= 1.0 {
            assert_eq!(probe.vertex_inv_mass(i), 0.0);
        } else {
            assert!(probe.vertex_inv_mass(i) > 0.0);
            assert!(probe.vertex_mass(i) > 0.0);
        }
    }
    let total_mass: f32 = (0..pos.len()).map(|i| probe.vertex_mass(i)).sum();
    assert!((total_mass - cfg.mass_kg).abs() < 1.0e-3, "total_mass={total_mass}");

    // Monotonic Bone Restore across s = [0.0, 0.35, 0.7, 1.0].
    let mut prev_err = f32::INFINITY;
    let mut err_s0 = 0.0_f32;
    let mut err_s1 = 0.0_f32;
    for &s in &[0.0_f32, 0.35, 0.70, 1.0] {
        let mut c = cfg;
        c.bone_restore_strength = s;
        c.pressure = 0.0;
        let mut solver = WiggyXpbdSolver::from_local(&pos, &tris, &pins, c);
        let mut out = pos.clone();
        let mut targets = pos.clone();
        // Move root smoothly in +X and apply lateral impulse to test rest-relative damping too.
        for frame in 0..30 {
            let shift = vec3(0.002 * frame as f32, 0.0, 0.0);
            for (t, &r) in targets.iter_mut().zip(&pos) {
                *t = r + shift;
            }
            let input = WiggyStepInput {
                dt_s: 1.0 / 60.0,
                targets: &targets,
                gravity: vec3(0.0, -9.81, 0.0),
                external_accel: vec3(0.0, 0.0, 2.5),
                external_impulse: Vec3::ZERO,
                colliders: &[],
                bending_stiffness_scale: 1.0,
            };
            solver.step_into(input, &mut out);
        }
        let max_err_m = out
            .iter()
            .zip(&targets)
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err_m <= prev_err + 1.0e-5,
            "bone restore error not monotonic at s={s}: {max_err_m} > {prev_err}"
        );
        if s == 0.0 {
            err_s0 = max_err_m;
        }
        if s == 1.0 {
            err_s1 = max_err_m;
        }
        prev_err = max_err_m;
    }
    eprintln!(
        "  bone restore check: s=0.0 err={:.3}mm | s=1.0 err={:.3}mm",
        err_s0 * 1000.0,
        err_s1 * 1000.0
    );
    assert!(err_s0 > 0.005, "s=0.0 should swing freely, got {err_s0} m");
    assert!(
        err_s1 <= 0.0005,
        "s=1.0 should track target <= 0.5 mm, got {:.4} mm",
        err_s1 * 1000.0
    );

    // Rest-relative damping check: constant moving pelvis with s=0 and zero gravity produces 0 air-drag lag.
    let mut c_drag = cfg;
    c_drag.bone_restore_strength = 0.0;
    c_drag.pressure = 0.0;
    c_drag.damping = 1.5;
    let mut solver = WiggyXpbdSolver::from_local(&pos, &tris, &vec![0.0; pos.len()], c_drag);
    let vel = vec3(1.5, 0.0, 0.0);
    let dt = 1.0 / 60.0;
    for i in 0..pos.len() {
        solver.inject_vertex_state(i, pos[i], vel);
    }
    let mut out = pos.clone();
    let mut targets = pos.clone();
    for frame in 1..=20 {
        let shift = vel * (dt * frame as f32);
        for (t, &r) in targets.iter_mut().zip(&pos) {
            *t = r + shift;
        }
        solver.step_into(WiggyStepInput::new(dt, &targets), &mut out);
    }
    let lag_mm = out
        .iter()
        .zip(&targets)
        .map(|(a, b)| (*a - *b).length() * 1000.0)
        .fold(0.0_f32, f32::max);
    assert!(lag_mm < 0.05, "rest-relative damping caused artificial air-drag lag: {lag_mm:.4} mm");
}

#[test]
fn open_ended_volume_pressure_and_squeeze_conservation() {
    let radius = 0.04;
    let (pos, tris) = build_uv_sphere(Vec3::ZERO, radius, 14, 20);
    let pins = vec![0.0_f32; pos.len()];
    let cfg = AnatomyPhysicsConfig {
        substeps: 4,
        solver_passes: 6,
        pressure: 1.0,
        squeeze_strength: 1.5,
        bone_restore_strength: 0.08,
        smoothing_passes: 0,
        max_distance_m: 0.04,
        ..AnatomyPhysicsConfig::default()
    };
    let mut solver = WiggyXpbdSolver::from_local(&pos, &tris, &pins, cfg);
    let v0 = solver.rest_volume();
    assert!(v0 > 2.0e-4, "unexpected rest sphere volume {v0}");

    let targets = pos.clone();
    let mut out = pos.clone();
    // Indent +X pole deeply with a rigid sphere collider.
    let collider = [SoftCollider::Sphere {
        center: vec3(radius + 0.008, 0.0, 0.0),
        radius: 0.022,
    }];
    let mut max_vol_err_pct = 0.0_f32;
    for _ in 0..25 {
        let input = WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &targets,
            gravity: Vec3::ZERO,
            external_accel: Vec3::ZERO,
            external_impulse: Vec3::ZERO,
            colliders: &collider,
            bending_stiffness_scale: 1.0,
        };
        let tel = solver.step_into(input, &mut out);
        max_vol_err_pct = max_vol_err_pct.max(tel.volume_error_pct);
    }

    // Check lateral bulge at equator (squeeze redistributed compressed area outward).
    let equator_max_r = out
        .iter()
        .filter(|p| p.x.abs() < 0.008)
        .map(|p| (p.y * p.y + p.z * p.z).sqrt())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "  squeeze+volume: max_vol_err={max_vol_err_pct:.3}% | equator_bulge_mm={:.3} | inflation={:.4}",
        (equator_max_r - radius) * 1000.0,
        solver.inflation()
    );
    assert!(
        equator_max_r > radius + 0.0005,
        "expected outward squeeze bulge at equator > {radius}, got {equator_max_r}"
    );
    assert!(
        max_vol_err_pct <= 3.0,
        "expected volume error <= 3%, got {max_vol_err_pct:.3}%"
    );
    assert!(solver.inflation() > 0.0, "expected persistent inflation accumulator > 0 under squeeze");
}

#[test]
fn rest_overlap_zero_explosion_on_frames_0_to_5() {
    // Two interpenetrating closed spheres inside a single solver mesh.
    let (mut pos, mut tris) = build_uv_sphere(vec3(-0.015, 0.0, 0.0), 0.03, 12, 16);
    let (pos_b, tris_b) = build_uv_sphere(vec3(0.015, 0.0, 0.0), 0.03, 12, 16);
    let base = pos.len() as u32;
    pos.extend_from_slice(&pos_b);
    for t in tris_b {
        tris.push([t[0] + base, t[1] + base, t[2] + base]);
    }
    let pins = vec![0.0_f32; pos.len()];
    let cfg = AnatomyPhysicsConfig {
        substeps: 4,
        solver_passes: 6,
        pressure: 0.0,
        bone_restore_strength: 0.0,
        ..AnatomyPhysicsConfig::default()
    };
    let mut solver = WiggyXpbdSolver::from_local(&pos, &tris, &pins, cfg);

    // Ensure 3-ray odd-parity mask flagged interior overlapping vertices.
    let rest_in_count = (0..pos.len()).filter(|&i| solver.mesh().vertex_rest_in(i)).count();
    assert!(
        rest_in_count > 10,
        "expected 3-ray odd-parity sb_rest_in to detect overlapping shell vertices, got {rest_in_count}"
    );

    let targets = pos.clone();
    let mut out = pos.clone();
    let mut max_spike_mm = 0.0_f32;
    // Slight uniform accel wakes the solver so self-collision actually runs on frames 0..=5.
    for _ in 0..=5 {
        let input = WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &targets,
            gravity: Vec3::ZERO,
            external_accel: vec3(0.001, 0.0, 0.0),
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        };
        solver.step_into(input, &mut out);
        for (a, b) in out.iter().zip(&pos) {
            max_spike_mm = max_spike_mm.max((*a - *b).length() * 1000.0);
        }
    }
    eprintln!(
        "  rest-overlap: sb_rest_in={rest_in_count} | frame0..5 max_spike={max_spike_mm:.4}mm"
    );
    assert!(
        max_spike_mm <= 0.1,
        "rest-overlapping mesh exploded on frames 0..5: max spike {max_spike_mm:.4} mm"
    );

    // Verify a single clean closed sphere does NOT falsely flag vertices as sb_rest_in.
    let (single_p, single_t) = build_uv_sphere(Vec3::ZERO, 0.04, 12, 16);
    let single = WiggyXpbdSolver::from_local(&single_p, &single_t, &vec![0.0; single_p.len()], cfg);
    let false_in = (0..single_p.len()).filter(|&i| single.mesh().vertex_rest_in(i)).count();
    assert_eq!(false_in, 0, "clean convex sphere falsely flagged {false_in} rest-in verts");
}

#[test]
fn wave_ripple_dent_decay_reciprocal_push_and_nan_self_recovery() {
    // 1. Wave ripple & dent decay (3 slots).
    let (pos, tris, pins) = build_pelvic_patch(12, 12, 0.12, 0.12);
    let cfg = AnatomyPhysicsConfig {
        relax_time_s: 0.4,
        wave_decay: 0.8,
        ripple_amp: 0.6,
        ..AnatomyPhysicsConfig::default()
    };
    let mut solver = WiggyXpbdSolver::from_local(&pos, &tris, &pins, cfg);
    let center = pos[pos.len() / 2];
    solver.trigger_ripple(center, 0.004, 0.03);
    solver.trigger_dent(center, vec3(0.0, 0.0, -1.0), 0.005, 0.03);
    let targets = pos.clone();
    let mut out = pos.clone();
    solver.step_into(WiggyStepInput::new(1.0 / 60.0, &targets), &mut out);
    let early_disp = out
        .iter()
        .zip(&pos)
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0_f32, f32::max);
    assert!(early_disp > 0.002, "expected visible early ripple/dent disp, got {early_disp}");
    for _ in 0..180 {
        solver.step_into(WiggyStepInput::new(1.0 / 60.0, &targets), &mut out);
    }
    let late_disp = out
        .iter()
        .zip(&pos)
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0_f32, f32::max);
    assert!(
        late_disp < early_disp * 0.15,
        "expected ripple/dent decay over 3s: early={early_disp}, late={late_disp}"
    );

    // 2. ReciprocalSoftBodyWorld two-body mutual push.
    let (pa, ta) = build_uv_sphere(vec3(-0.025, 0.0, 0.0), 0.03, 10, 14);
    let (pb, tb) = build_uv_sphere(vec3(0.025, 0.0, 0.0), 0.03, 10, 14);
    let body_cfg = AnatomyPhysicsConfig {
        bone_restore_strength: 0.05,
        pressure: 0.8,
        substeps: 2,
        solver_passes: 4,
        ..AnatomyPhysicsConfig::default()
    };
    let mut fast_cfg = body_cfg;
    fast_cfg.substeps = 4;
    fast_cfg.solver_passes = 6;
    let mut world = ReciprocalSoftBodyWorld::new();
    world.add_body(
        WiggyXpbdSolver::from_local(&pa, &ta, &vec![0.0; pa.len()], body_cfg),
        SoftBodyProxy::Sphere { radius: 0.026 },
    );
    world.add_body(
        WiggyXpbdSolver::from_local(&pb, &tb, &vec![0.0; pb.len()], fast_cfg),
        SoftBodyProxy::Capsule {
            half_axis: vec3(0.0, 0.015, 0.0),
            radius: 0.024,
        },
    );
    let mut out_a = pa.clone();
    let mut out_b = pb.clone();
    let mut tels = [genny_v5::anatomy_contracts::AnatomyTelemetry::default(); 2];
    let inputs = [
        WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &pa,
            gravity: Vec3::ZERO,
            external_accel: vec3(2.0, 0.0, 0.0),
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        },
        WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &pb,
            gravity: Vec3::ZERO,
            external_accel: vec3(-2.0, 0.0, 0.0),
            external_impulse: Vec3::ZERO,
            colliders: &[],
            bending_stiffness_scale: 1.0,
        },
    ];
    for _ in 0..10 {
        let mut outs: [&mut [Vec3]; 2] = [&mut out_a, &mut out_b];
        world.step_into(&inputs, &mut outs, &mut tels);
    }
    assert!(
        world.last_reciprocal_contacts() > 0,
        "expected mutual reciprocal contacts between two soft bodies"
    );
    let mean_ax = out_a.iter().map(|p| p.x).sum::<f32>() / out_a.len() as f32;
    let mean_bx = out_b.iter().map(|p| p.x).sum::<f32>() / out_b.len() as f32;
    assert!(
        mean_ax < -0.020 && mean_bx > 0.020,
        "bodies should mutually deflect rather than pass through: mean_ax={mean_ax}, mean_bx={mean_bx}"
    );

    // 3. Sparse ROI subset host scatter (`apply_to_host_into`) + capsule collider check.
    let mut host = pos.clone();
    let sparse_roi: Vec<u32> = (0..pos.len() as u32).filter(|&i| i >= 24).collect();
    let sparse_pins = vec![0.0_f32; sparse_roi.len()];
    let mut roi_solver = WiggyXpbdSolver::from_pelvic_roi(&host, &tris, &sparse_roi, &sparse_pins, cfg);
    let roi_targets: Vec<Vec3> = sparse_roi.iter().map(|&i| host[i as usize]).collect();
    let mut roi_out = roi_targets.clone();
    let cap = [SoftCollider::Capsule {
        a: vec3(-0.02, -0.02, 0.04),
        b: vec3(0.02, -0.02, 0.04),
        radius: 0.02,
    }];
    roi_solver.step_into(
        WiggyStepInput {
            dt_s: 1.0 / 60.0,
            targets: &roi_targets,
            gravity: vec3(0.0, -9.81, 0.0),
            external_accel: Vec3::ZERO,
            external_impulse: Vec3::ZERO,
            colliders: &cap,
            bending_stiffness_scale: 2.5,
        },
        &mut roi_out,
    );
    roi_solver.apply_to_host_into(&mut host);
    assert_eq!(host[0], pos[0], "non-ROI host vertex must remain untouched");
    assert!(host.iter().all(|p| p.is_finite()));

    // 4. NaN & Inf injection self-recovery.
    solver.inject_vertex_state(
        pos.len() / 2,
        vec3(f32::NAN, f32::INFINITY, -f32::INFINITY),
        vec3(f32::NAN, 100.0, f32::NEG_INFINITY),
    );
    let tel = solver.step_into(WiggyStepInput::new(1.0 / 60.0, &targets), &mut out);
    assert!(solver.last_reset_count() >= 1, "expected NaN/Inf guard reset count >= 1");
    assert!(tel.volume_error_pct.is_finite() && tel.xpbd_max_disp_mm.is_finite());
    for p in &out {
        assert!(p.is_finite(), "output contained non-finite vertex after NaN recovery: {p:?}");
    }
    eprintln!(
        "  wave/reciprocal/nan: early={:.3}mm late={:.3}mm | contacts={} | mean_ax={:.4} mean_bx={:.4} | resets={}",
        early_disp * 1000.0,
        late_disp * 1000.0,
        world.last_reciprocal_contacts(),
        mean_ax,
        mean_bx,
        solver.last_reset_count()
    );
}

#[test]
fn release_timing_male_1480v_active_pelvic_roi_under_180us() {
    let cage = BaseCage::builtin_ref();
    let basis = GennyV5Basis::builtin_ref();
    let opts = BuildOptions::default();
    let drive = PelvicTissueDrive {
        engorgement: 0.85,
        perfusion: 0.85,
        moisture: 0.60,
        color_shift: 0.85,
        pelvic_floor_tone: 0.55,
        ..PelvicTissueDrive::default()
    };
    let human = basis.build_archetype(cage, Archetype::MuscularMale, true, &drive, &opts);
    let h_m = measure_height(&human.rest_positions).unwrap_or(1.72).max(1.2);
    let sc = h_m / 1.72;
    let hip_y = human.rest_heads[HumanBone::Pelvis as usize].y;
    let crotch_y = (hip_y - 0.095 * sc).clamp(0.42 * h_m, 0.52 * h_m);

    // Exact Male pelvic ROI selector matching `genny-v5` QA benchmark (~1,478 verts).
    let mut roi = Vec::new();
    let mut pins = Vec::new();
    for (i, rp) in human.rest_positions.iter().enumerate() {
        let pelvis_dom = human
            .bones
            .get(i)
            .zip(human.weights.get(i))
            .is_some_and(|(b, w)| b[0] == HumanBone::Pelvis as u8 && w[0] > 0.50);
        let uv = human.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let is_mucosa = human
            .skin_masks
            .get(i)
            .is_some_and(|m| m.chart == SkinChartRegion::PelvicMucosa);
        let is_shaft_uv = uv[0] >= 0.51
            && (0.461..=0.5125).contains(&uv[1])
            && rp.x.abs() < 0.044 * sc
            && rp.z > 0.050 * sc;
        let is_scro_uv = !is_shaft_uv
            && !is_mucosa
            && uv[0] >= 0.51
            && uv[1] > 0.5245
            && uv[1] <= 0.566
            && rp.x.abs() < 0.032 * sc
            && rp.y < crotch_y - 0.008 * sc
            && rp.z > 0.002 * sc;
        let is_root_collar = rp.x.abs() < 0.046 * sc
            && rp.y > crotch_y - 0.025 * sc
            && rp.y < crotch_y + 0.068 * sc
            && rp.z > 0.035 * sc
            && rp.z < 0.095 * sc;
        if !(pelvis_dom && (is_shaft_uv || is_scro_uv || is_mucosa || is_root_collar)) {
            continue;
        }
        let pin = if is_mucosa {
            0.0
        } else if is_shaft_uv {
            if uv[1] < 0.469 {
                1.0
            } else {
                let t = ((uv[1] - 0.469) / (0.5125 - 0.469)).clamp(0.0, 1.0);
                (0.40 * (1.0 - t)).clamp(0.0, 0.40)
            }
        } else if is_scro_uv {
            if uv[1] < 0.531 {
                1.0
            } else {
                let t = ((uv[1] - 0.531) / (0.566 - 0.531)).clamp(0.0, 1.0);
                (0.35 * (1.0 - t)).clamp(0.0, 0.35)
            }
        } else {
            1.0
        };
        roi.push(i as u32);
        pins.push(pin);
    }
    let pinned_cnt = pins.iter().filter(|&&p| p >= 1.0 - 1.0e-5).count();
    let tris: Vec<[u32; 3]> = human
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let cfg = AnatomyPhysicsConfig {
        mass_kg: 2.4,
        bone_restore_strength: 0.14,
        damping: 0.35,
        stretchiness: 0.85,
        bendiness: 0.98,
        pressure: 0.85,
        ..AnatomyPhysicsConfig::default()
    };
    let mut solver = WiggyXpbdSolver::from_pelvic_roi(&human.positions, &tris, &roi, &pins, cfg);
    let targets: Vec<Vec3> = roi.iter().map(|&vi| human.positions[vi as usize]).collect();
    let mut out = targets.clone();

    let mut free_sum = Vec3::ZERO;
    let mut free_cnt = 0usize;
    for (k, &p) in targets.iter().enumerate() {
        if pins[k] < 0.5 {
            free_sum += p;
            free_cnt += 1;
        }
    }
    let center_roi = free_sum / free_cnt.max(1) as f32;
    solver.trigger_ripple(center_roi, 0.0045, 0.045);

    // Kick off phasic Kegel + sway impulse matching `genny_v5.rs`.
    let mut kick_in = WiggyStepInput::new(1.0 / 120.0, &targets);
    kick_in.external_accel = vec3(2.8, 1.4, -0.8);
    kick_in.external_impulse = vec3(0.32, 0.16, -0.08);
    let _ = solver.step_into(kick_in, &mut out);

    let active_in = WiggyStepInput {
        dt_s: 1.0 / 120.0,
        targets: &targets,
        gravity: Vec3::ZERO,
        external_accel: vec3(2.8, 1.4, -0.8),
        external_impulse: Vec3::ZERO,
        colliders: &[],
        bending_stiffness_scale: 1.0,
    };

    let warmup_steps = if cfg!(debug_assertions) { 4 } else { 24 };
    let bench_steps = if cfg!(debug_assertions) { 8 } else { 100 };
    let bursts = if cfg!(debug_assertions) { 1 } else { 3 };
    let mut max_disp_mm = 0.0_f32;
    let mut max_vol_err = 0.0_f32;

    for _ in 0..warmup_steps {
        let tel = solver.step_into(black_box(active_in), &mut out);
        assert!(!tel.xpbd_idle_bypassed);
        max_disp_mm = max_disp_mm.max(tel.xpbd_max_disp_mm);
        max_vol_err = max_vol_err.max(tel.volume_error_pct);
    }

    let mut samples_ns = Vec::with_capacity(bench_steps);
    let mut best_min_us = f64::INFINITY;
    let mut best_p50_us = f64::INFINITY;
    let mut best_p99_us = f64::INFINITY;
    let mut total_allocs = 0usize;
    for _ in 0..bursts {
        samples_ns.clear();
        start_alloc_tracking();
        for _ in 0..bench_steps {
            let t0 = Instant::now();
            let tel = solver.step_into(black_box(active_in), &mut out);
            samples_ns.push(t0.elapsed().as_nanos());
            max_disp_mm = max_disp_mm.max(tel.xpbd_max_disp_mm);
            max_vol_err = max_vol_err.max(tel.volume_error_pct);
            black_box(&out);
        }
        let (burst_allocs, _) = stop_alloc_tracking();
        total_allocs += burst_allocs;
        let mn = percentile_ms(&mut samples_ns, 0.0) * 1000.0;
        let p50 = percentile_ms(&mut samples_ns, 0.50) * 1000.0;
        let p99 = percentile_ms(&mut samples_ns, 0.99) * 1000.0;
        if p50 < best_p50_us {
            best_min_us = mn;
            best_p50_us = p50;
            best_p99_us = p99;
        }
    }
    let (min_us, p50_us, p99_us, allocs) = (best_min_us, best_p50_us, best_p99_us, total_allocs);

    eprintln!(
        "WiggyXPBD Male ROI ({}v/{} pinned/{}t/{}e/{}b, default 2x4 s=2): min={min_us:.1}us p50={p50_us:.1}us p99={p99_us:.1}us | disp={max_disp_mm:.2}mm vol_err={max_vol_err:.4}% allocs={allocs}",
        roi.len(),
        pinned_cnt,
        solver.mesh().triangles.len(),
        solver.mesh().edge_count(),
        solver.mesh().bend_count(),
    );

    assert!(
        roi.len() >= 1_200,
        "expected realistic Male pelvic ROI (~1480 verts), got {}",
        roi.len()
    );
    assert!(
        max_disp_mm > 0.5,
        "expected active Male pelvic displacement > 0.5 mm, got {max_disp_mm:.3} mm"
    );
    assert!(
        max_vol_err <= 0.1,
        "Male pelvic ROI volume error exceeded 0.1%: {max_vol_err:.4}%"
    );
    assert_eq!(allocs, 0, "Male pelvic ROI step allocated {allocs} times");
    #[cfg(not(debug_assertions))]
    {
        assert!(
            p50_us < 180.0,
            "Male pelvic ROI p50 {p50_us:.1} us exceeded 180.0 us budget"
        );
    }
}
