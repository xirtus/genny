// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) Andreas Xirtus and the Genny contributors. See LICENSE.

//! wgpu 30 device module for the anatomy compute core: buffer creation,
//! bind-group layouts, compute pipelines, dispatch plan and readback.
//!
//! Public surface is intentionally small: build an [`AnatomyMesh`] (CPU),
//! call [`AnatomySolver::new`], then each frame mutate bones / activation
//! targets and call [`AnatomySolver::encode_frame`].  The renderer consumes
//! [`AnatomySolver::output_positions_buffer`] (length V, `vec4<f32>`).
//! [`CrowdCapsuleSolver`] is the analytical LOD path and has its own, smaller
//! bind group.

use std::borrow::Cow;

use bytemuck::{Pod, bytes_of, cast_slice};
use wgpu::util::DeviceExt;

use super::color::{
    AnatomySchedule, ColorPlan, greedy_color_vertices, pack_index_words, vertex_tet_csr,
};
use super::contract::*;
use super::{ANATOMY_WGSL_CROWD, ANATOMY_WGSL_VBD, AnatomyError};

fn align_up(v: u64, a: u64) -> u64 {
    if a == 0 { v } else { v.div_ceil(a) * a }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, dynamic: bool, size: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: std::num::NonZeroU64::new(size as u64),
        },
        count: None,
    }
}

fn compute_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &'static str,
    entry: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn groups_from_counts(d: u32) -> u32 {
    d.div_ceil(ANATOMY_WORKGROUP_SIZE).max(0)
}

fn zeros_buffer<T: Pod>(device: &wgpu::Device, label: &str, count: usize) -> wgpu::Buffer {
    let size = (count.max(1) * std::mem::size_of::<T>()) as u64;
    let data = vec![0u8; size as usize];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &data,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    })
}

fn storage_buffer_init<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: if data.is_empty() { &[0u8; 0] } else { cast_slice(data) },
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    })
}

/// Frame description handed to `encode_frame`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyFrame {
    /// Frame delta time in seconds (clamped by the solver to >= 1e-5).
    pub dt: f32,
    /// Substep / sweep / capsule-iteration counts.
    pub schedule: AnatomySchedule,
    /// See [`frame_flags`].
    pub flags: u32,
}

impl AnatomyFrame {
    /// Default hero frame: `schedule = AnatomySchedule::HERO`, no diagnostics.
    pub fn new(dt: f32) -> Self {
        Self { dt, schedule: AnatomySchedule::HERO, flags: 0 }
    }
    /// Same dt with an explicit schedule.
    pub fn with_schedule(dt: f32, schedule: AnatomySchedule) -> Self {
        Self { dt, schedule, flags: 0 }
    }
    /// Enable the per-tet energy diagnostic pass.
    pub fn with_energy_diagnostic(mut self) -> Self {
        self.flags |= frame_flags::ENERGY_DIAGNOSTIC;
        self
    }
}

/// Per-solver tunables (mostly solver-level constants that never change per frame).
#[derive(Clone, Copy, Debug)]
pub struct AnatomySolverConfig {
    /// Gravity acceleration (m/s^2).
    pub gravity: [f32; 3],
    /// Velocity damping (1/s), applied as `v *= exp(-damping * h)` in finalize.
    pub velocity_damping: f32,
    /// Stiffness multiplier for soft pins (`weight` in (0,1)).
    pub pin_stiffness: f32,
    /// Skip a vertex update when `|det H| <= determinant_guard`.
    pub determinant_guard: f32,
    /// Relaxation omega in [0,1] for the block Newton step (1 = full step).
    pub relaxation: f32,
    /// Floor on fiber stretch `|F a|` used by the fiber Hessian.
    pub fiber_lambda_floor: f32,
}

impl Default for AnatomySolverConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            velocity_damping: 0.0,
            pin_stiffness: 1.0e5,
            determinant_guard: 1e-12,
            relaxation: 1.0,
            fiber_lambda_floor: 1e-4,
        }
    }
}

/// Hero (VBD tet) solver with all GPU resources.
pub struct AnatomySolver {
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) tets: wgpu::Buffer,
    pub(crate) tet_scratch: wgpu::Buffer,
    pub(crate) indices: wgpu::Buffer,
    pub(crate) groups: wgpu::Buffer,
    pub(crate) bones: wgpu::Buffer,
    pub(crate) output_positions: wgpu::Buffer,
    pub(crate) params: wgpu::Buffer,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) pipeline_predict: wgpu::ComputePipeline,
    pub(crate) pipeline_activate: wgpu::ComputePipeline,
    pub(crate) pipeline_tension: wgpu::ComputePipeline,
    pub(crate) pipeline_block: wgpu::ComputePipeline,
    pub(crate) pipeline_finalize: wgpu::ComputePipeline,
    pub(crate) pipeline_energy: wgpu::ComputePipeline,
    pub(crate) config: AnatomySolverConfig,
    pub(crate) counts: AnatomyCounts,
    pub(crate) color_offsets: Vec<u32>,
    pub(crate) param_stride: u64,
    pub(crate) rest_states: Vec<VertexState>,
}

impl core::fmt::Debug for AnatomySolver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AnatomySolver")
            .field("counts", &self.counts)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Counts of all hero solver arrays, exposed for dispatch planning / docs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnatomyCounts {
    pub vertex_count: u32,
    pub tet_count: u32,
    pub group_count: u32,
    pub color_count: u32,
    pub pin_count: u32,
}

impl AnatomySolver {
    /// The vertex output buffer (`V` x `vec4<f32>`; xyz = position after the
    /// last finalize pass).  Bind it directly in the renderer or copy it.
    pub fn output_positions_buffer(&self) -> &wgpu::Buffer {
        &self.output_positions
    }
    /// Live vertex state buffer (`V` x [`VertexState`], 96 B).
    pub fn vertices_buffer(&self) -> &wgpu::Buffer {
        &self.vertices
    }
    /// Counts used by the encode plan.
    pub fn counts(&self) -> AnatomyCounts {
        self.counts
    }
    /// CPU copy of the colour CSR offsets (length C+1).
    pub fn color_offsets(&self) -> &[u32] {
        &self.color_offsets
    }

    /// Static tet records (`T` x [`TetData`], 96 B).
    pub fn tets_buffer(&self) -> &wgpu::Buffer {
        &self.tets
    }
    /// Packed `indices` buffer (see [`IndexLayout`]).
    pub fn indices_buffer(&self) -> &wgpu::Buffer {
        &self.indices
    }

    /// Build every buffer, bind group and pipeline for a hero mesh.
    pub fn new(device: &wgpu::Device, mesh: &AnatomyMesh, config: &AnatomySolverConfig) -> Result<Self, AnatomyError> {
        mesh.validate().map_err(AnatomyError::Invalid)?;
        let v = mesh.vertex_count();
        let t = mesh.tet_count();
        let g = mesh.group_count();
        let p = mesh.pins.len();

        let (v_offsets, v_tets) = vertex_tet_csr(v, &mesh.tets).map_err(AnatomyError::Invalid)?;
        let colors: ColorPlan = greedy_color_vertices(v, &mesh.tets).map_err(AnatomyError::Invalid)?;
        let index_words = pack_index_words(v, &mesh.tets, &v_offsets, &v_tets, &colors, &mesh.pins)
            .map_err(AnatomyError::Invalid)?;

        // --- vertex state (pos = predicted = previous = rest, velocity = 0)
        let mut pin_of_vertex = vec![NO_PIN; v];
        for (i, pin) in mesh.pins.iter().enumerate() {
            pin_of_vertex[pin.vertex as usize] = i as u32;
        }
        let rest_states: Vec<VertexState> = (0..v)
            .map(|i| {
                let r = mesh.rest_positions[i];
                let r = [r[0], r[1], r[2], 0.0];
                VertexState {
                    pos: r,
                    predicted: r,
                    previous: r,
                    velocity: [0.0; 4],
                    rest_position: r,
                    mass: mesh.vertex_mass[i],
                    pin: pin_of_vertex[i],
                    flags: 0,
                    pad: 0,
                }
            })
            .collect();

        // --- static tet records
        let tet_data: Vec<TetData> = (0..t)
            .map(|i| {
                let f = mesh.fibers[i];
                let flen = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                TetData {
                    verts: mesh.tets[i],
                    inv_rest: mesh.tet_inv_rest[i],
                    fiber_gain: [f[0] / flen, f[1] / flen, f[2] / flen, f[3].clamp(0.0, 1.0)],
                    group: mesh.tet_group[i],
                    volume: mesh.tet_volume[i],
                    pad: [0; 2],
                }
            })
            .collect();

        let vertices = storage_buffer_init(device, "anatomy.vertices", &rest_states);
        let tets = storage_buffer_init(device, "anatomy.tets", &tet_data);
        let tet_scratch = zeros_buffer::<TetScratch>(device, "anatomy.tet_scratch", t);
        let indices = storage_buffer_init(device, "anatomy.indices", &index_words);
        let groups = storage_buffer_init(device, "anatomy.groups", &mesh.groups);
        let bones = storage_buffer_init(device, "anatomy.bones", &mesh.bones);
        let output_positions = zeros_buffer::<Vec4f>(device, "anatomy.output_written_positions", v);
        let tet_scratch = tet_scratch;

        let stride = align_up(std::mem::size_of::<SolverParams>() as u64, device.limits().min_uniform_buffer_offset_alignment as u64);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anatomy.params"),
            size: stride * (1 + colors.color_count as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("anatomy.vbd.bgl"),
            entries: &[
                uniform_entry(0, true, std::mem::size_of::<SolverParams>() as u32),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
                storage_entry(7, false),
            ],
        });
        let params_resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &params,
            offset: 0,
            size: wgpu::BufferSize::new(std::mem::size_of::<SolverParams>() as u64),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("anatomy.vbd.bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_resource },
                wgpu::BindGroupEntry { binding: 1, resource: vertices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tets.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: tet_scratch.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: indices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: groups.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: bones.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: output_positions.as_entire_binding() },
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("anatomy.vbd"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(ANATOMY_WGSL_VBD)),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("anatomy.vbd.layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline_predict = compute_pipeline(device, &module, &layout, "anatomy.predict", "predict");
        let pipeline_activate = compute_pipeline(device, &module, &layout, "anatomy.activate", "activate");
        let pipeline_tension = compute_pipeline(device, &module, &layout, "anatomy.tension", "tension");
        let pipeline_block = compute_pipeline(device, &module, &layout, "anatomy.vbd_block", "vbd_block");
        let pipeline_finalize = compute_pipeline(device, &module, &layout, "anatomy.finalize", "finalize");
        let pipeline_energy = compute_pipeline(device, &module, &layout, "anatomy.energy", "energy");

        Ok(Self {
            vertices,
            tets,
            tet_scratch,
            indices,
            groups,
            bones,
            output_positions,
            params,
            bind_group,
            pipeline_predict,
            pipeline_activate,
            pipeline_tension,
            pipeline_block,
            pipeline_finalize,
            pipeline_energy,
            config: *config,
            counts: AnatomyCounts {
                vertex_count: v as u32,
                tet_count: t as u32,
                group_count: g as u32,
                color_count: colors.color_count,
                pin_count: p as u32,
            },
            color_offsets: colors.color_offsets,
            param_stride: stride,
            rest_states,
        })
    }

    fn base_params(&self, frame: &AnatomyFrame) -> SolverParams {
        let schedule = frame.schedule.sanitized();
        let dt = frame.dt.max(1e-5);
        let substeps = schedule.substeps.max(1);
        let h = dt / substeps as f32;
        let mut p = SolverParams::default();
        p.gravity_and_dt = [self.config.gravity[0], self.config.gravity[1], self.config.gravity[2], dt];
        p.timing = [h, 1.0 / h, self.config.pin_stiffness, self.config.velocity_damping];
        p.counts = [
            self.counts.vertex_count,
            self.counts.tet_count,
            self.counts.group_count,
            self.counts.color_count,
        ];
        p.counts2 = [self.counts.pin_count, schedule.sweeps.max(1), substeps, frame.flags];
        p.misc = [
            self.config.determinant_guard,
            self.config.relaxation.clamp(0.0, 1.0),
            self.config.fiber_lambda_floor.max(1e-6),
            0.0,
        ];
        p.runtime = [0, schedule.capsule_iterations, 0, 0];
        p
    }

    /// Record one full frame of VBD passes.
    ///
    /// Pass order per substep: predict -> activate -> tension ->
    /// (vbd_block per colour, in ascending colour order) x sweeps -> finalize.
    /// Optional energy diagnostic runs once after the last substep.
    pub fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        frame: &AnatomyFrame,
    ) {
        self.encode_frame_with_timestamp(encoder, queue, frame, None);
    }

    /// Record one full frame and bracket its single compute pass with two
    /// timestamp queries.  The caller creates a timestamp query set (device
    /// feature `TIMESTAMP_QUERY`) and resolves/reads it after submission.
    /// This is the path for trustworthy GPU-only timing; `encode_frame`
    /// remains the zero-diagnostic render path.
    pub fn encode_frame_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        frame: &AnatomyFrame,
        query_set: &wgpu::QuerySet,
        begin_query: u32,
        end_query: u32,
    ) {
        self.encode_frame_with_timestamp(
            encoder,
            queue,
            frame,
            Some(wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(begin_query),
                end_of_pass_write_index: Some(end_query),
            }),
        );
    }

    fn encode_frame_with_timestamp(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        frame: &AnatomyFrame,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let p = self.base_params(frame);
        queue.write_buffer(&self.params, 0, bytes_of(&p));
        for c in 0..self.counts.color_count {
            let mut pc = p;
            pc.runtime[2] = c;
            queue.write_buffer(&self.params, (1 + c as u64) * self.param_stride, bytes_of(&pc));
        }

        let v = self.counts.vertex_count;
        let t = self.counts.tet_count;
        let g = self.counts.group_count;
        let c = self.counts.color_count;
        let substeps = frame.schedule.sanitized().substeps;
        let sweeps = frame.schedule.sanitized().sweeps;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("anatomy.vbd.frame"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bind_group, &[0]);

        for _ in 0..substeps {
            pass.set_pipeline(&self.pipeline_predict);
            pass.dispatch_workgroups(groups_from_counts(v), 1, 1);
            pass.set_pipeline(&self.pipeline_activate);
            pass.dispatch_workgroups(groups_from_counts(g), 1, 1);
            pass.set_pipeline(&self.pipeline_tension);
            pass.dispatch_workgroups(groups_from_counts(t), 1, 1);
            pass.set_pipeline(&self.pipeline_block);
            for _sweep in 0..sweeps {
                for ci in 0..c {
                    let n = self.color_offsets[ci as usize + 1] - self.color_offsets[ci as usize];
                    pass.set_bind_group(0, &self.bind_group, &[((1 + ci as u64) * self.param_stride) as u32]);
                    pass.dispatch_workgroups(groups_from_counts(n), 1, 1);
                }
            }
            pass.set_bind_group(0, &self.bind_group, &[0]);
            pass.set_pipeline(&self.pipeline_finalize);
            pass.dispatch_workgroups(groups_from_counts(v), 1, 1);
        }
        if frame.flags & frame_flags::ENERGY_DIAGNOSTIC != 0 {
            pass.set_pipeline(&self.pipeline_energy);
            pass.dispatch_workgroups(groups_from_counts(t), 1, 1);
        }
        drop(pass);
    }

    /// Restore every vertex to its rest state and zero velocity.
    pub fn reset_to_rest(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.vertices, 0, cast_slice(&self.rest_states));
    }

    /// Rewrite the bone matrices (world-from-bind, 48 B each).
    pub fn write_bones(&self, queue: &wgpu::Queue, bones: &[BoneAffine]) -> Result<(), AnatomyError> {
        let len = self.bones.size() as usize / std::mem::size_of::<BoneAffine>();
        if bones.len() > len {
            return Err(AnatomyError::Invalid(format!("write_bones: {} > capacity {len}", bones.len())));
        }
        if !bones.is_empty() {
            queue.write_buffer(&self.bones, 0, cast_slice(bones));
        }
        Ok(())
    }

    /// Set `GroupState.activation_target` for all groups (4-byte strided writes
    /// keep the GPU-owned `active_strain` untouched).
    pub fn write_activation_targets(&self, queue: &wgpu::Queue, targets: &[f32]) -> Result<(), AnatomyError> {
        if targets.len() != self.counts.group_count as usize {
            return Err(AnatomyError::Invalid(format!(
                "write_activation_targets: {} != group_count {}",
                targets.len(),
                self.counts.group_count
            )));
        }
        let base = std::mem::offset_of!(GroupState, activation_target) as u64;
        let stride = std::mem::size_of::<GroupState>() as u64;
        for (i, &t) in targets.iter().enumerate() {
            queue.write_buffer(&self.groups, base + i as u64 * stride, &t.to_bits().to_le_bytes());
        }
        Ok(())
    }

    /// Set `GroupState.active_strain` directly (manual drive, flags bit 0 clear).
    pub fn write_active_strains(&self, queue: &wgpu::Queue, strains: &[f32]) -> Result<(), AnatomyError> {
        if strains.len() != self.counts.group_count as usize {
            return Err(AnatomyError::Invalid(format!(
                "write_active_strains: {} != group_count {}",
                strains.len(),
                self.counts.group_count
            )));
        }
        let base = std::mem::offset_of!(GroupState, active_strain) as u64;
        let stride = std::mem::size_of::<GroupState>() as u64;
        for (i, &s) in strains.iter().enumerate() {
            queue.write_buffer(&self.groups, base + i as u64 * stride, &s.clamp(0.0, 1.0).to_bits().to_le_bytes());
        }
        Ok(())
    }

    /// Read back `output_written_positions` (blocking; diagnostics/tests only).
    pub fn read_positions(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<Vec4f>, AnatomyError> {
        read_pod_buffer(device, queue, &self.output_positions, self.counts.vertex_count as usize)
    }

    /// Read back the full vertex state buffer (blocking; diagnostics/tests only).
    pub fn read_vertices(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<VertexState>, AnatomyError> {
        read_pod_buffer(device, queue, &self.vertices, self.counts.vertex_count as usize)
    }

    /// Read back per-tet scratch (tension, lambda, energy) (blocking).
    pub fn read_tet_scratch(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<TetScratch>, AnatomyError> {
        read_pod_buffer(device, queue, &self.tet_scratch, self.counts.tet_count as usize)
    }

    /// Read back group states (activation etc.) (blocking).
    pub fn read_groups(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<GroupState>, AnatomyError> {
        read_pod_buffer(device, queue, &self.groups, self.counts.group_count as usize)
    }
}

/// Copy `count` `T` values out of `src` (blocking).  `src` needs `COPY_SRC`.
pub(crate) fn read_pod_buffer<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, AnatomyError> {
    let bytes = count * std::mem::size_of::<T>();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("anatomy.readback"),
        size: bytes.max(4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("anatomy.readback.encoder") });
    if bytes > 0 {
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, bytes as u64);
    }
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(0..bytes.max(4) as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| AnatomyError::Gpu(format!("device poll: {e:?}")))?;
    rx.recv()
        .map_err(|_| AnatomyError::Readback("map channel closed".into()))?
        .map_err(|e| AnatomyError::Readback(format!("buffer map failed: {e:?}")))?;
    let view = slice
        .get_mapped_range()
        .map_err(|e| AnatomyError::Readback(format!("get_mapped_range: {e:?}")))?;
    let out: Vec<T> = cast_slice::<u8, T>(&view[..bytes]).to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Crowd analytical capsule LOD solver
// ---------------------------------------------------------------------------

/// GPU solver for crowd LOD capsules (analytical, no tet mesh).
pub struct CrowdCapsuleSolver {
    groups: wgpu::Buffer,
    bones: wgpu::Buffer,
    crowd_in: wgpu::Buffer,
    crowd_out: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline_activate: wgpu::ComputePipeline,
    pipeline_capsules: wgpu::ComputePipeline,
    counts: AnatomyCounts,
    capsule_count: u32,
}

impl core::fmt::Debug for CrowdCapsuleSolver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrowdCapsuleSolver")
            .field("counts", &self.counts)
            .field("capsule_count", &self.capsule_count)
            .finish_non_exhaustive()
    }
}

/// Per-frame crowd config.
#[derive(Clone, Copy, Debug)]
pub struct CrowdSolverConfig {
    /// Default capsule Newton iterations when a schedule is not used.
    pub capsule_iterations: u32,
}

impl Default for CrowdSolverConfig {
    fn default() -> Self {
        Self { capsule_iterations: 6 }
    }
}

impl CrowdCapsuleSolver {
    /// Build a crowd solver from group states, bone matrices and capsules.
    pub fn new(
        device: &wgpu::Device,
        groups: &[GroupState],
        bones: &[BoneAffine],
        capsules: &[CrowdCapsule],
        _config: &CrowdSolverConfig,
    ) -> Result<Self, AnatomyError> {
        if groups.is_empty() {
            return Err(AnatomyError::Invalid("crowd solver needs at least one group".into()));
        }
        if capsules.iter().any(|c| c.bones[2] as usize >= groups.len()) {
            return Err(AnatomyError::Invalid("crowd capsule references an out-of-range group".into()));
        }
        if capsules.iter().any(|c| c.bones[0] as usize >= bones.len() || c.bones[1] as usize >= bones.len()) {
            return Err(AnatomyError::Invalid("crowd capsule references an out-of-range bone".into()));
        }
        let groups_buf = storage_buffer_init(device, "anatomy.crowd.groups", groups);
        let bones_buf = storage_buffer_init(device, "anatomy.crowd.bones", bones);
        let crowd_in = storage_buffer_init(device, "anatomy.crowd.in", capsules);
        let crowd_out = zeros_buffer::<CrowdCapsuleOut>(device, "anatomy.crowd.out", capsules.len());
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anatomy.crowd.params"),
            size: std::mem::size_of::<SolverParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("anatomy.crowd.bgl"),
            entries: &[
                uniform_entry(0, false, std::mem::size_of::<SolverParams>() as u32),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("anatomy.crowd.bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: groups_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: crowd_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: crowd_out.as_entire_binding() },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("anatomy.crowd"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(ANATOMY_WGSL_CROWD)),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("anatomy.crowd.layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline_activate = compute_pipeline(device, &module, &layout, "anatomy.crowd.activate", "activate");
        let pipeline_capsules = compute_pipeline(device, &module, &layout, "anatomy.crowd.capsules", "crowd_capsules");
        Ok(Self {
            groups: groups_buf,
            bones: bones_buf,
            crowd_in,
            crowd_out,
            params,
            bind_group,
            pipeline_activate,
            pipeline_capsules,
            counts: AnatomyCounts {
                vertex_count: 0,
                tet_count: 0,
                group_count: groups.len() as u32,
                color_count: 0,
                pin_count: 0,
            },
            capsule_count: capsules.len() as u32,
        })
    }

    /// Number of capsules.
    pub fn capsule_count(&self) -> u32 {
        self.capsule_count
    }
    /// Output buffer (`N` x [`CrowdCapsuleOut`], 48 B each).
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.crowd_out
    }

    /// Capsule input buffer (`N` x [`CrowdCapsule`], 64 B).
    pub fn input_buffer(&self) -> &wgpu::Buffer {
        &self.crowd_in
    }

    /// Record one crowd frame: `activate` (per group) + `crowd_capsules`
    /// (per capsule), repeated `substeps` times with `h = dt / substeps`.
    pub fn encode_frame(&self, encoder: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, frame: &AnatomyFrame) {
        let schedule = frame.schedule.sanitized();
        let dt = frame.dt.max(1e-5);
        let substeps = schedule.substeps.max(1);
        let h = dt / substeps as f32;
        let mut p = SolverParams::default();
        p.gravity_and_dt = [0.0, 0.0, 0.0, dt];
        p.timing = [h, 1.0 / h, 0.0, 0.0];
        p.counts = [0, 0, self.counts.group_count, 0];
        p.counts2 = [0, 1, substeps, frame.flags];
        p.misc = [1e-12, 1.0, 1e-4, 0.0];
        p.runtime = [self.capsule_count, schedule.capsule_iterations, 0, 0];
        queue.write_buffer(&self.params, 0, bytes_of(&p));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("anatomy.crowd.frame"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        for _ in 0..substeps {
            pass.set_pipeline(&self.pipeline_activate);
            pass.dispatch_workgroups(groups_from_counts(self.counts.group_count), 1, 1);
            pass.set_pipeline(&self.pipeline_capsules);
            pass.dispatch_workgroups(groups_from_counts(self.capsule_count), 1, 1);
        }
        drop(pass);
    }

    /// Rewrite bone matrices.
    pub fn write_bones(&self, queue: &wgpu::Queue, bones: &[BoneAffine]) -> Result<(), AnatomyError> {
        let len = self.bones.size() as usize / std::mem::size_of::<BoneAffine>();
        if bones.len() > len {
            return Err(AnatomyError::Invalid(format!("crowd write_bones: {} > capacity {len}", bones.len())));
        }
        if !bones.is_empty() {
            queue.write_buffer(&self.bones, 0, cast_slice(bones));
        }
        Ok(())
    }

    /// Set activation targets (strided 4-byte writes).
    pub fn write_activation_targets(&self, queue: &wgpu::Queue, targets: &[f32]) -> Result<(), AnatomyError> {
        if targets.len() != self.counts.group_count as usize {
            return Err(AnatomyError::Invalid("crowd write_activation_targets length mismatch".into()));
        }
        let base = std::mem::offset_of!(GroupState, activation_target) as u64;
        let stride = std::mem::size_of::<GroupState>() as u64;
        for (i, &t) in targets.iter().enumerate() {
            queue.write_buffer(&self.groups, base + i as u64 * stride, &t.to_bits().to_le_bytes());
        }
        Ok(())
    }

    /// Read back capsule outputs (blocking; tests/diagnostics only).
    pub fn read_outputs(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<CrowdCapsuleOut>, AnatomyError> {
        read_pod_buffer(device, queue, &self.crowd_out, self.capsule_count as usize)
    }

    /// Read back group states (blocking; tests/diagnostics only).
    pub fn read_groups(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<GroupState>, AnatomyError> {
        read_pod_buffer(device, queue, &self.groups, self.counts.group_count as usize)
    }
}
