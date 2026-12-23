// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Canonical, shared binary contract for `foreplay-anatomy`.
//!
//! # Byte layout (little-endian host floats; ABI version 1)
//!
//! ```text
//! offset 0      AnatomyHeader                 128 bytes   (repr(C), Pod)
//! offset 128    [ArrayDesc; 30]               960 bytes   (30 * 32)
//! offset 1088   array 0 data (16-byte aligned)
//!               ... zero padding to 16 bytes between arrays ...
//!               array 29 data (16-byte aligned)
//! total         header.total_bytes (multiple of 16)
//! ```
//!
//! The header is followed by a directory with exactly [`ANATOMY_ARRAY_COUNT`]
//! descriptors in [`ArrayRole`] order. Every array starts at a 16-byte aligned
//! offset, arrays never overlap, and the directory order is canonical and
//! contiguous (modulo up-to-15-byte zero padding). `element_bytes` is the
//! `size_of::<T>()` of the element type listed for that role in
//! [`ANATOMY_ELEMENT_BYTES`]. All unused header/descriptor bytes and padding
//! are zero.
//!
//! ## Conventions
//!
//! * World: right-handed, +Y up, +Z anterior, +X is the character's **left**.
//!   T-pose: arms along ±X, palms facing down, feet at y = 0 looking +Z.
//! * Matrices are row-major `[f32; 16]` and column-vector convention
//!   (`world = M * [local, 1]`): translation lives at indices 3, 7, 11 and
//!   index 15 is 1. Consumers uploading to WGSL `mat4x4<f32>` must transpose
//!   (WGSL arrays are column-major) or index via `m[col*4+row]`.
//! * Positions are `[x, y, z, w]` with `w = 1`; normals are `[x, y, z, 0]`.
//! * Index values are `u32` and are globally addressed inside their role array
//!   (`first_*` fields are absolute, not group-relative offsets).
//! * `Tetrahedra` rows `[v0, v1, v2, v3]` index [`TetPositions`] and are
//!   oriented so the signed volume `dot(v1-v0, cross(v2-v0, v3-v0)) / 6` is
//!   strictly positive.
//! * `TetInvRest` rows are the row-major 3×4 affine map `[A | b]` sending a
//!   rest-space point `x` to barycentric coordinates `(λ1, λ2, λ3)`:
//!   `λ_i = dot(A[i], x) + b[i]`, `λ0 = 1 - λ1 - λ2 - λ3`, where
//!   `A = [(v1-v0) (v2-v0) (v3-v0)]^-1` (columns) and the barycentric weights
//!   correspond to the tet vertex order `[v0, v1, v2, v3]`.
//! * `SkinBindings[tet].bary` are barycentric weights for the rest position of
//!   skin vertex `i` in tet `SkinBindings[i].tet`; they sum to one and may be
//!   slightly outside `[0, 1]` where the coarse tissue cage lies just inside
//!   the skin (affine extrapolation). Consumers that need non-negative weights
//!   should clamp and renormalise or use the bone skinning weights.
//!
//! The blob is a plain SoA container: one array per role, each element a
//! fixed-size `Pod` record. `AnatomyAsset::as_wgpu_bytes()` returns a 16-byte
//! aligned `&[u8]` of length `header.total_bytes`. `wgpu::Queue::write_buffer`
//! can copy that slice directly into a `STORAGE | COPY_DST` buffer; dynamic
//! offsets must still respect `min_storage_buffer_offset_alignment` (use 16 or
//! the adapter limit as the stride when slicing by hand).

use core::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::AnatomyError;
use crate::dna::AnatomyDna;

/// ASCII magic at byte 0 of every anatomy blob.
pub const ANATOMY_MAGIC: [u8; 8] = *b"FPANATOM";
/// ABI version. Bumped whenever the layout or element semantics change.
pub const ANATOMY_VERSION: u16 = 1;
/// Size of the fixed header in bytes.
pub const ANATOMY_HEADER_BYTES: usize = 128;
/// Required alignment of every array offset (and of the blob base for upload).
pub const ANATOMY_ALIGN_BYTES: usize = 16;
/// Byte offset of the array directory.
pub const ANATOMY_DIRECTORY_OFFSET: usize = ANATOMY_HEADER_BYTES;
/// Byte offset where the first array starts (128 + 30*32 = 1088).
pub const ANATOMY_DATA_OFFSET: usize =
    align_up(ANATOMY_DIRECTORY_OFFSET + ANATOMY_ARRAY_COUNT * size_of::<ArrayDesc>(), ANATOMY_ALIGN_BYTES);

/// `u32::MAX` parent value for the unique skeleton root bone.
pub const NO_PARENT: u32 = u32::MAX;
/// Axis side encoding shared by landmarks, muscles and attachments.
pub const SIDE_LEFT: u32 = 0;
pub const SIDE_RIGHT: u32 = 1;
pub const SIDE_CENTER: u32 = 2;
/// Attachment / pin endpoint kind.
pub const KIND_ORIGIN: u32 = 0;
pub const KIND_INSERTION: u32 = 1;

// Bone flags.
pub const BONE_FLAG_LEFT: u32 = 1 << 0;
pub const BONE_FLAG_RIGHT: u32 = 1 << 1;
pub const BONE_FLAG_AXIAL: u32 = 1 << 2;
pub const BONE_FLAG_APPENDICULAR: u32 = 1 << 3;
/// Small sesamoid-like bone (patella) that is a leaf proxy.
pub const BONE_FLAG_SESAMOID: u32 = 1 << 4;

// Muscle group flags.
pub const MUSCLE_FLAG_SUPERFICIAL: u32 = 1 << 0;
pub const MUSCLE_FLAG_DEEP: u32 = 1 << 1;
/// Fibres are modelled as a fusiform/bipennate loft proxy (documentation hint).
pub const MUSCLE_FLAG_BIPENNATE_PROXY: u32 = 1 << 2;
/// Both ends are tendon; every generated group has this bit.
pub const MUSCLE_FLAG_TENDONS_BOTH_ENDS: u32 = 1 << 3;

// Muscle vertex flags.
pub const MUSCLE_VERTEX_PINNED: u32 = 1 << 0;
pub const MUSCLE_VERTEX_TENDON: u32 = 1 << 1;
pub const MUSCLE_VERTEX_INSERTION_SIDE: u32 = 1 << 2;
pub const MUSCLE_VERTEX_ORIGIN_SIDE: u32 = 1 << 3;
/// End-cap centre vertex (origin or insertion); always also in `Pins`.
pub const MUSCLE_VERTEX_CAP: u32 = 1 << 4;

// Fiber flags.
pub const FIBER_CENTERLINE: u32 = 1 << 0;

// Fascia.
pub const FASCIA_CELL_CLOSED: u32 = 1 << 0;
pub const FASCIA_CELL_CONVEX: u32 = 1 << 1;
pub const FASCIA_MATERIAL_SUPERFICIAL: u32 = 0;
pub const FASCIA_MATERIAL_DEEP_INVESTING: u32 = 1;
pub const FASCIA_MATERIAL_INTERMUSCULAR: u32 = 2;
pub const FASCIA_MATERIAL_CRANIAL: u32 = 3;

// Crowd capsule flags.
pub const CAPSULE_FLAG_CROWD_PRIMARY: u32 = 1 << 0;

/// Header feature bits. A set bit means the corresponding arrays are populated.
pub const ANATOMY_FLAG_HAS_TETS: u32 = 1 << 0;
pub const ANATOMY_FLAG_HAS_FIBERS: u32 = 1 << 1;
pub const ANATOMY_FLAG_HAS_FASCIA: u32 = 1 << 2;
pub const ANATOMY_FLAG_HAS_CAPSULES: u32 = 1 << 3;
pub const ANATOMY_FLAG_ALL: u32 =
    ANATOMY_FLAG_HAS_TETS | ANATOMY_FLAG_HAS_FIBERS | ANATOMY_FLAG_HAS_FASCIA | ANATOMY_FLAG_HAS_CAPSULES;

/// Round `value` up to the next multiple of `align` (power of two).
pub const fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

/// Pack an ASCII label into a zero-padded 32-byte fixed name. Names longer
/// than 31 bytes are truncated (the generator only ever uses short names).
pub fn pack_fixed_name(name: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = name.as_bytes();
    let n = bytes.len().min(31);
    out[..n].copy_from_slice(&bytes[..n]);
    out
}

/// Decode a zero-padded fixed name; returns `None` if not valid UTF-8.
pub fn fixed_name_str(bytes: &[u8; 32]) -> Option<&str> {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(32);
    core::str::from_utf8(&bytes[..end]).ok()
}

// ---------------------------------------------------------------------------
// Fixed-size Pod records (all sizes are asserted below).
// ---------------------------------------------------------------------------

/// Per-skin-vertex binding: 4 bone influences plus an affine barycentric
/// embedding into the tetrahedral tissue mesh. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SkinBinding {
    /// Indices into [`AnatomyAsset::bones`]; unused lanes are 0 with weight 0.
    pub bones: [u32; 4],
    /// Normalised linear-blend-skinning weights (sum to 1).
    pub weights: [f32; 4],
    /// Index into [`AnatomyAsset::tetrahedra`] used for the affine embedding.
    pub tet: u32,
    pub _reserved: [u32; 3],
    /// Barycentric weights (λ0..λ3) for this skin vertex's rest position in
    /// tet `tet`, in that tet's vertex order. Sum to 1; may extrapolate.
    pub bary: [f32; 4],
}

/// Skeleton bone, 64 bytes. `parent == NO_PARENT` for the single root.
/// `rest_matrix` / `inverse_bind` live in their own arrays, indexed by bone id.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Bone {
    pub parent: u32,
    /// Index into `bone_names` (== this bone's index).
    pub name_id: u32,
    /// `BONE_FLAG_*` bits.
    pub flags: u32,
    pub _reserved: u32,
    /// Joint head at rest, w = 1.
    pub head: [f32; 4],
    /// Joint tail at rest, w = 1.
    pub tail: [f32; 4],
    /// Proxy capsule radius (metres) for debug rendering / mass proxies.
    pub radius_m: f32,
    /// `|tail - head|` in metres.
    pub length_m: f32,
    pub _reserved2: [u32; 2],
}

/// One side of one bilateral muscle pair. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MuscleGroup {
    /// Index into `muscle_pair_names` (0..muscle_pair_count).
    pub pair: u32,
    /// [`SIDE_LEFT`] (+X) or [`SIDE_RIGHT`] (-X).
    pub side: u32,
    /// `MUSCLE_FLAG_*` bits.
    pub flags: u32,
    pub _reserved: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_triangle: u32,
    pub triangle_count: u32,
    pub first_fiber: u32,
    pub fiber_count: u32,
    /// Attachment index for the origin.
    pub origin_attachment: u32,
    /// Attachment index for the insertion.
    pub insertion_attachment: u32,
    /// Suggested active stress ceiling in kPa (solver parameter, not a
    /// validation of real tissue).
    pub max_stress_kpa: f32,
    /// Fraction of the centreline treated as tendon at both ends combined.
    pub tendon_fraction: f32,
    /// Signed volume enclosed by the closed muscle loft (m^3), positive.
    pub rest_volume_m3: f32,
    /// Bulk activation / strength multiplier suggested by the DNA (0.5..1.6).
    pub activation_scale: f32,
}

/// A lofted muscle proxy vertex. 56 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MuscleVertex {
    /// Rest position, w = 1.
    pub position: [f32; 4],
    /// Outward unit normal, w = 0.
    pub normal: [f32; 4],
    /// Index into [`AnatomyAsset::muscle_groups`].
    pub group: u32,
    /// `MUSCLE_VERTEX_*` bits.
    pub flags: u32,
    /// 0 in the belly … 1 at tendon ends.
    pub tendon_weight: f32,
    /// 0..1 coupling to overlying skin (0 at pure tendon, strongest at belly).
    pub skin_weight: f32,
    /// Loft coordinate around the ring, 0..1.
    pub u: f32,
    /// Loft coordinate along the fibre direction, 0..1.
    pub v: f32,
}

/// Internal muscle fibre polyline header. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Fiber {
    /// Index into [`AnatomyAsset::muscle_groups`].
    pub group: u32,
    /// First point in `fiber_points` / `fiber_directions`.
    pub first_point: u32,
    /// Number of points (>= 2).
    pub point_count: u32,
    /// [`FIBER_CENTERLINE`] for the central polyline, 0 for internal offsets.
    pub flags: u32,
}

/// A named anatomical landmark sample on the generated skeleton. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LandmarkPoint {
    /// Index into the crate's static [`crate::landmarks::LANDMARK_DEFS`] table.
    pub landmark_id: u32,
    /// Bone this landmark is anchored to (rest pose).
    pub bone: u32,
    /// [`SIDE_LEFT`], [`SIDE_RIGHT`] or [`SIDE_CENTER`].
    pub side: u32,
    /// Bit 0: midline landmark. Other bits reserved (zero).
    pub flags: u32,
    /// Rest position, w = 1.
    pub position: [f32; 4],
}

/// Muscle origin / insertion anchor. 56 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Attachment {
    /// Muscle group row.
    pub muscle_group: u32,
    /// [`KIND_ORIGIN`] or [`KIND_INSERTION`].
    pub kind: u32,
    /// Index into `landmarks`.
    pub landmark: u32,
    /// Anchor bone (equal to the landmark's bone).
    pub bone: u32,
    /// Anchor position (equal to the landmark position), w = 1.
    pub position: [f32; 4],
    /// Unit direction from the anchor into the muscle belly (line of action).
    pub pull_dir: [f32; 4],
    /// Cross-section area of the tendon end proxy (m²).
    pub area_m2: f32,
    pub flags: u32,
}

/// A pin constraint tying a tendon-end muscle vertex to an attachment. 48 B.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Pin {
    /// Index into `muscle_vertices` (the end-cap centre vertex).
    pub vertex: u32,
    /// Muscle group row.
    pub muscle_group: u32,
    /// Index into `attachments`.
    pub attachment: u32,
    /// [`KIND_ORIGIN`] or [`KIND_INSERTION`].
    pub kind: u32,
    /// Pinned position (== attachment position == vertex position), w = 1.
    pub position: [f32; 4],
    /// Pull direction (== attachment pull_dir).
    pub direction: [f32; 4],
}

/// One closed tissue-cell boundary (fascia cage). 32 bytes. `FASCIA_CELL_CONVEX`
/// is set only when the generator's convexity test passed (not guaranteed).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FasciaCell {
    /// Tissue group id (same namespace as `tet_groups`).
    pub group: u32,
    /// First vertex in `fascia_vertices`.
    pub first_vertex: u32,
    pub vertex_count: u32,
    /// First triangle in `fascia_triangles`.
    pub first_triangle: u32,
    pub triangle_count: u32,
    /// `FASCIA_CELL_CLOSED` | `FASCIA_CELL_CONVEX` after generator checks.
    pub flags: u32,
    pub _reserved: [u32; 2],
}

/// Material / thickness region grouping fascia cells. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FasciaRegion {
    /// Tissue group id.
    pub group: u32,
    /// `FASCIA_MATERIAL_*`.
    pub material: u32,
    pub first_cell: u32,
    pub cell_count: u32,
    pub first_triangle: u32,
    pub triangle_count: u32,
    /// Suggested proxy sheet thickness (metres), documentation material hint.
    pub thickness_m: f32,
    pub flags: u32,
}

/// Coarse crowd collision capsule primitive. 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Capsule {
    /// Capsule segment start, w = 1.
    pub a: [f32; 4],
    /// Capsule segment end, w = 1.
    pub b: [f32; 4],
    /// Capsule radius (metres).
    pub radius: f32,
    pub flags: u32,
    /// Tissue group id this primitive belongs to.
    pub group: u32,
    /// Index into `bone_names` of the closest bone, or 0 if not applicable.
    pub name_id: u32,
}

const _: () = assert!(size_of::<SkinBinding>() == 64);
const _: () = assert!(size_of::<Bone>() == 64);
const _: () = assert!(size_of::<MuscleGroup>() == 64);
const _: () = assert!(size_of::<MuscleVertex>() == 56);
const _: () = assert!(size_of::<Fiber>() == 16);
const _: () = assert!(size_of::<LandmarkPoint>() == 32);
const _: () = assert!(size_of::<Attachment>() == 56);
const _: () = assert!(size_of::<Pin>() == 48);
const _: () = assert!(size_of::<FasciaCell>() == 32);
const _: () = assert!(size_of::<FasciaRegion>() == 32);
const _: () = assert!(size_of::<Capsule>() == 48);

/// Blob header, exactly 128 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct AnatomyHeader {
    /// [`ANATOMY_MAGIC`].
    pub magic: [u8; 8],
    /// [`ANATOMY_VERSION`].
    pub version: u16,
    /// `size_of::<AnatomyHeader>()` (128).
    pub header_bytes: u16,
    /// [`ANATOMY_FLAG_*`] bits.
    pub flags: u32,
    /// Total blob length in bytes.
    pub total_bytes: u32,
    /// Byte offset of the directory (128).
    pub directory_offset: u32,
    /// Number of array descriptors (30).
    pub directory_count: u32,
    /// Byte offset of the first array (1088).
    pub data_offset: u32,
    /// [`AnatomyDna::fingerprint`] of the `dna` array record.
    pub dna_hash: u32,
    pub _reserved0: u32,
    pub skin_vertex_count: u32,
    pub skin_triangle_count: u32,
    pub bone_count: u32,
    pub muscle_pair_count: u32,
    pub muscle_group_count: u32,
    pub muscle_vertex_count: u32,
    pub muscle_triangle_count: u32,
    pub fiber_count: u32,
    pub fiber_point_count: u32,
    pub tet_vertex_count: u32,
    pub tet_count: u32,
    pub tissue_group_count: u32,
    pub landmark_count: u32,
    pub attachment_count: u32,
    pub pin_count: u32,
    pub fascia_vertex_count: u32,
    pub fascia_triangle_count: u32,
    pub fascia_cell_count: u32,
    pub fascia_region_count: u32,
    pub capsule_count: u32,
    pub _reserved1: [u32; 2],
}

const _: () = assert!(size_of::<AnatomyHeader>() == ANATOMY_HEADER_BYTES);

/// One directory entry, 32 bytes. `offset` is relative to the blob start and
/// always 16-byte aligned; `element_bytes` equals the expected size of the
/// role's element type; `flags` and `reserved` are zero in ABI v1.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ArrayDesc {
    pub role: u32,
    pub element_bytes: u32,
    pub count: u32,
    pub offset: u32,
    pub flags: u32,
    pub _reserved: [u32; 3],
}

const _: () = assert!(size_of::<ArrayDesc>() == 32);

// ---------------------------------------------------------------------------
// Role table, arrays and typed accessors.
// ---------------------------------------------------------------------------

macro_rules! anatomy_arrays {
    ( $( $variant:ident => $field:ident : $ty:ty ),+ $(,)? ) => {
        /// Array role, in canonical directory order.
        #[repr(u32)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ArrayRole { $($variant),+ }

        /// Number of arrays in every anatomy blob.
        pub const ANATOMY_ARRAY_COUNT: usize = [$(ArrayRole::$variant),+].len();

        /// Lower-case role labels (for diagnostics).
        pub const ANATOMY_ARRAY_NAMES: [&str; ANATOMY_ARRAY_COUNT] =
            [$(stringify!($field)),+];

        /// `size_of::<T>()` for the element type of each role.
        pub const ANATOMY_ELEMENT_BYTES: [u32; ANATOMY_ARRAY_COUNT] =
            [$(core::mem::size_of::<$ty>() as u32),+];

        /// Owned arrays that serialize into one validated [`AnatomyAsset`].
        #[derive(Clone, Debug, Default)]
        pub struct AnatomyArrays {
            $(pub $field: Vec<$ty>),+
        }

        impl AnatomyArrays {
            /// Byte view of each array in canonical role order.
            pub(crate) fn byte_slices(&self) -> [&[u8]; ANATOMY_ARRAY_COUNT] {
                [$(bytemuck::cast_slice(self.$field.as_slice())),+]
            }

            /// Element count of each array in canonical role order.
            pub(crate) fn counts(&self) -> [usize; ANATOMY_ARRAY_COUNT] {
                [$(self.$field.len()),+]
            }
        }

        impl AnatomyAsset {
            $(pub fn $field(&self) -> &[$ty] { self.array_slice::<$ty>(ArrayRole::$variant) })+
        }
    };
}

anatomy_arrays! {
    RestPositions => rest_positions: [f32; 4],
    RestNormals => rest_normals: [f32; 4],
    RestUv => rest_uv: [f32; 2],
    SkinTriangles => skin_triangles: [u32; 3],
    SkinBindings => skin_bindings: SkinBinding,
    Bones => bones: Bone,
    BoneRestMatrices => bone_rest_matrices: [f32; 16],
    BoneInverseBind => bone_inverse_bind: [f32; 16],
    BoneNames => bone_names: [u8; 32],
    MusclePairNames => muscle_pair_names: [u8; 32],
    MuscleGroups => muscle_groups: MuscleGroup,
    MuscleVertices => muscle_vertices: MuscleVertex,
    MuscleTriangles => muscle_triangles: [u32; 3],
    MuscleFibers => muscle_fibers: Fiber,
    FiberPoints => fiber_points: [f32; 4],
    FiberDirections => fiber_directions: [f32; 4],
    TetPositions => tet_positions: [f32; 4],
    Tetrahedra => tetrahedra: [u32; 4],
    TetInvRest => tet_inv_rest: [f32; 12],
    TetGroups => tet_groups: u32,
    TissueGroupNames => tissue_group_names: [u8; 32],
    Landmarks => landmarks: LandmarkPoint,
    Attachments => attachments: Attachment,
    Pins => pins: Pin,
    FasciaVertices => fascia_vertices: [f32; 4],
    FasciaTriangles => fascia_triangles: [u32; 3],
    FasciaCells => fascia_cells: FasciaCell,
    FasciaRegions => fascia_regions: FasciaRegion,
    Capsules => capsules: Capsule,
    Dna => dna: AnatomyDna,
}

const _: () = assert!(ANATOMY_ARRAY_COUNT == 30);
const _: () = assert!(ANATOMY_DATA_OFFSET == 1088);
const _: () = assert!(ANATOMY_DATA_OFFSET % ANATOMY_ALIGN_BYTES == 0);

// ---------------------------------------------------------------------------
// AnatomyAsset: owns one 16-byte aligned blob.
// ---------------------------------------------------------------------------

/// A validated anatomy blob. The owned byte storage is 16-byte aligned
/// (`Vec<u128>`), so every typed array view returned by the accessors is a
/// zero-copy cast of the same allocation and can be uploaded to wgpu as-is.
pub struct AnatomyAsset {
    words: Vec<u128>,
    len: usize,
    header: AnatomyHeader,
}

impl Clone for AnatomyAsset {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            len: self.len,
            header: self.header,
        }
    }
}

impl core::fmt::Debug for AnatomyAsset {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AnatomyAsset")
            .field("total_bytes", &self.len)
            .field("skin_vertices", &self.header.skin_vertex_count)
            .field("bones", &self.header.bone_count)
            .field("muscle_groups", &self.header.muscle_group_count)
            .field("muscle_vertices", &self.header.muscle_vertex_count)
            .field("tets", &self.header.tet_count)
            .finish()
    }
}

impl AnatomyAsset {
    /// Fixed header (a copy; cheap: 128 bytes).
    pub fn header(&self) -> &AnatomyHeader {
        &self.header
    }

    /// Whole blob as bytes (length == `header.total_bytes`, multiple of 16).
    pub fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice::<u128, u8>(self.words.as_slice())[..self.len]
    }

    /// The same bytes as [`Self::as_bytes`], named for zero-copy wgpu uploads:
    /// the slice starts at a 16-byte aligned address and has length
    /// `header.total_bytes`. Copy it into a `STORAGE | COPY_DST` buffer with
    /// `queue.write_buffer(&buffer, 0, asset.as_wgpu_bytes())`.
    pub fn as_wgpu_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice::<u128, u8>(self.words.as_slice())[..self.len]
    }

    /// The directory (30 descriptors in canonical order).
    pub fn directory(&self) -> &[ArrayDesc] {
        let start = self.header.directory_offset as usize;
        let count = self.header.directory_count as usize;
        let end = start + count * size_of::<ArrayDesc>();
        bytemuck::try_cast_slice(&self.as_bytes()[start..end])
            .expect("validated anatomy directory is aligned")
    }

    /// Copy of the complete binary blob; bit-identical on every call.
    pub fn serialize(&self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }

    /// Parses, copies into 16-byte aligned storage and fully validates a blob.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnatomyError> {
        if bytes.len() < ANATOMY_HEADER_BYTES {
            return Err(AnatomyError::BlobTooShort {
                len: bytes.len(),
                need: ANATOMY_HEADER_BYTES,
            });
        }
        let header = bytemuck::pod_read_unaligned::<AnatomyHeader>(&bytes[..ANATOMY_HEADER_BYTES]);
        if header.magic != ANATOMY_MAGIC {
            return Err(AnatomyError::BadMagic);
        }
        if header.version != ANATOMY_VERSION {
            return Err(AnatomyError::UnsupportedVersion {
                found: header.version,
                supported: ANATOMY_VERSION,
            });
        }
        if bytes.len() != header.total_bytes as usize {
            return Err(AnatomyError::InvalidBlob(format!(
                "blob length {} does not match header.total_bytes {}",
                bytes.len(),
                header.total_bytes
            )));
        }
        if bytes.len() % ANATOMY_ALIGN_BYTES != 0 {
            return Err(AnatomyError::InvalidBlob(format!(
                "blob length {} is not a multiple of {ANATOMY_ALIGN_BYTES}",
                bytes.len()
            )));
        }
        // `Vec<u128>` guarantees 16-byte alignment.
        let mut words = vec![0u128; bytes.len() / 16];
        bytemuck::cast_slice_mut::<u128, u8>(words.as_mut_slice()).copy_from_slice(bytes);
        let asset = Self {
            words,
            len: bytes.len(),
            header,
        };
        asset.validate()?;
        Ok(asset)
    }

    /// Serializes owned arrays into the canonical blob, validates it and
    /// returns the owning asset. Use this from generators/tests.
    pub fn from_arrays(arrays: AnatomyArrays) -> Result<Self, AnatomyError> {
        let counts = arrays.counts();
        if counts.iter().any(|&c| c > u32::MAX as usize) {
            return Err(AnatomyError::InvalidBlob(
                "array element count exceeds u32::MAX".into(),
            ));
        }
        let byte_slices = arrays.byte_slices();
        let mut offsets = [0usize; ANATOMY_ARRAY_COUNT];
        let mut cursor = ANATOMY_DATA_OFFSET;
        for i in 0..ANATOMY_ARRAY_COUNT {
            cursor = align_up(cursor, ANATOMY_ALIGN_BYTES);
            offsets[i] = cursor;
            cursor = cursor.checked_add(byte_slices[i].len()).ok_or_else(|| {
                AnatomyError::InvalidBlob("serialized anatomy blob overflows usize".into())
            })?;
        }
        let total_bytes = align_up(cursor, ANATOMY_ALIGN_BYTES);
        if total_bytes > u32::MAX as usize {
            return Err(AnatomyError::InvalidBlob(
                "serialized anatomy blob exceeds 4 GiB u32 offsets".into(),
            ));
        }

        let mut out = vec![0u8; total_bytes];
        let mut descriptions = vec![ArrayDesc::zeroed(); ANATOMY_ARRAY_COUNT];
        for i in 0..ANATOMY_ARRAY_COUNT {
            descriptions[i] = ArrayDesc {
                role: i as u32,
                element_bytes: ANATOMY_ELEMENT_BYTES[i],
                count: counts[i] as u32,
                offset: offsets[i] as u32,
                flags: 0,
                _reserved: [0; 3],
            };
        }

        let dna_hash = if counts[ArrayRole::Dna as usize] == 1 {
            arrays.dna[0].fingerprint()
        } else {
            0
        };
        let header = AnatomyHeader {
            magic: ANATOMY_MAGIC,
            version: ANATOMY_VERSION,
            header_bytes: ANATOMY_HEADER_BYTES as u16,
            flags: ANATOMY_FLAG_ALL,
            total_bytes: total_bytes as u32,
            directory_offset: ANATOMY_DIRECTORY_OFFSET as u32,
            directory_count: ANATOMY_ARRAY_COUNT as u32,
            data_offset: ANATOMY_DATA_OFFSET as u32,
            dna_hash,
            _reserved0: 0,
            skin_vertex_count: counts[ArrayRole::RestPositions as usize] as u32,
            skin_triangle_count: counts[ArrayRole::SkinTriangles as usize] as u32,
            bone_count: counts[ArrayRole::Bones as usize] as u32,
            muscle_pair_count: counts[ArrayRole::MusclePairNames as usize] as u32,
            muscle_group_count: counts[ArrayRole::MuscleGroups as usize] as u32,
            muscle_vertex_count: counts[ArrayRole::MuscleVertices as usize] as u32,
            muscle_triangle_count: counts[ArrayRole::MuscleTriangles as usize] as u32,
            fiber_count: counts[ArrayRole::MuscleFibers as usize] as u32,
            fiber_point_count: counts[ArrayRole::FiberPoints as usize] as u32,
            tet_vertex_count: counts[ArrayRole::TetPositions as usize] as u32,
            tet_count: counts[ArrayRole::Tetrahedra as usize] as u32,
            tissue_group_count: counts[ArrayRole::TissueGroupNames as usize] as u32,
            landmark_count: counts[ArrayRole::Landmarks as usize] as u32,
            attachment_count: counts[ArrayRole::Attachments as usize] as u32,
            pin_count: counts[ArrayRole::Pins as usize] as u32,
            fascia_vertex_count: counts[ArrayRole::FasciaVertices as usize] as u32,
            fascia_triangle_count: counts[ArrayRole::FasciaTriangles as usize] as u32,
            fascia_cell_count: counts[ArrayRole::FasciaCells as usize] as u32,
            fascia_region_count: counts[ArrayRole::FasciaRegions as usize] as u32,
            capsule_count: counts[ArrayRole::Capsules as usize] as u32,
            _reserved1: [0; 2],
        };

        out[..ANATOMY_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&header));
        let dir_bytes = bytemuck::cast_slice::<ArrayDesc, u8>(descriptions.as_slice());
        out[ANATOMY_DIRECTORY_OFFSET..ANATOMY_DIRECTORY_OFFSET + dir_bytes.len()]
            .copy_from_slice(dir_bytes);
        for i in 0..ANATOMY_ARRAY_COUNT {
            let start = offsets[i];
            out[start..start + byte_slices[i].len()].copy_from_slice(byte_slices[i]);
        }

        Self::from_bytes(&out)
    }

    /// Checks layout invariants, then semantic invariants (see `validate`).
    pub fn validate(&self) -> Result<(), AnatomyError> {
        self.validate_layout()?;
        crate::validate::validate_semantics(self)
    }

    /// Typed zero-copy view for `role`. Panics only if the asset was corrupted
    /// after validation (fields are private, so that cannot happen safely).
    fn array_slice<T: Pod>(&self, role: ArrayRole) -> &[T] {
        let desc = &self.directory()[role as usize];
        debug_assert_eq!(desc.role, role as u32);
        debug_assert_eq!(desc.element_bytes as usize, size_of::<T>());
        let start = desc.offset as usize;
        let end = start + desc.count as usize * size_of::<T>();
        bytemuck::try_cast_slice(&self.as_bytes()[start..end])
            .expect("validated anatomy array alignment")
    }

    fn validate_layout(&self) -> Result<(), AnatomyError> {
        let h = &self.header;
        if h.magic != ANATOMY_MAGIC {
            return Err(AnatomyError::BadMagic);
        }
        if h.version != ANATOMY_VERSION {
            return Err(AnatomyError::UnsupportedVersion {
                found: h.version,
                supported: ANATOMY_VERSION,
            });
        }
        if h.header_bytes as usize != ANATOMY_HEADER_BYTES {
            return Err(AnatomyError::InvalidBlob(format!(
                "header_bytes {} != {ANATOMY_HEADER_BYTES}",
                h.header_bytes
            )));
        }
        if h.flags & !ANATOMY_FLAG_ALL != 0 {
            return Err(AnatomyError::InvalidBlob(format!(
                "unknown header flag bits 0x{:08x}",
                h.flags & !ANATOMY_FLAG_ALL
            )));
        }
        if h._reserved0 != 0 || h._reserved1 != [0; 2] {
            return Err(AnatomyError::InvalidBlob(
                "reserved header fields must be zero".into(),
            ));
        }
        if h.total_bytes as usize != self.len {
            return Err(AnatomyError::InvalidBlob(
                "header.total_bytes does not equal blob length".into(),
            ));
        }
        if self.len % ANATOMY_ALIGN_BYTES != 0 {
            return Err(AnatomyError::InvalidBlob(
                "total blob length is not 16-byte aligned".into(),
            ));
        }
        if h.directory_offset as usize != ANATOMY_DIRECTORY_OFFSET
            || h.directory_count as usize != ANATOMY_ARRAY_COUNT
        {
            return Err(AnatomyError::InvalidBlob(
                "unexpected directory offset/count".into(),
            ));
        }
        if h.data_offset as usize != ANATOMY_DATA_OFFSET {
            return Err(AnatomyError::InvalidBlob(
                "unexpected data_offset".into(),
            ));
        }

        let dir = self.directory();
        let mut cursor = ANATOMY_DATA_OFFSET;
        for (i, d) in dir.iter().enumerate() {
            if d.role as usize != i {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}].role {} is out of canonical order",
                    d.role
                )));
            }
            if d.element_bytes != ANATOMY_ELEMENT_BYTES[i] {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}] ({}) element_bytes {} != {}",
                    ANATOMY_ARRAY_NAMES[i], d.element_bytes, ANATOMY_ELEMENT_BYTES[i]
                )));
            }
            if d.flags != 0 || d._reserved != [0; 3] {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}] reserved fields must be zero"
                )));
            }
            if d.offset as usize != cursor {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}] ({}) offset {} is not the canonical aligned cursor {cursor}",
                    ANATOMY_ARRAY_NAMES[i], d.offset
                )));
            }
            let byte_len = (d.count as usize).checked_mul(d.element_bytes as usize).ok_or_else(|| {
                AnatomyError::InvalidBlob(format!("directory[{i}] byte length overflow"))
            })?;
            let end = (d.offset as usize).checked_add(byte_len).ok_or_else(|| {
                AnatomyError::InvalidBlob(format!("directory[{i}] end overflow"))
            })?;
            if end > self.len {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}] ({}) extends to {end} beyond blob length {}",
                    ANATOMY_ARRAY_NAMES[i], self.len
                )));
            }
            let next = align_up(end, ANATOMY_ALIGN_BYTES);
            if self.as_bytes()[end..next].iter().any(|b| *b != 0) {
                return Err(AnatomyError::InvalidBlob(format!(
                    "directory[{i}] ({}) has non-zero alignment padding",
                    ANATOMY_ARRAY_NAMES[i]
                )));
            }
            cursor = next;
        }
        if cursor != self.len {
            return Err(AnatomyError::InvalidBlob(format!(
                "trailing bytes: aligned end {cursor} != blob length {}",
                self.len
            )));
        }

        // Cross-check every header count against its array length(s).
        let c = |r: ArrayRole| dir[r as usize].count;
        let checks: [(&str, u32, u32); 30] = [
            ("skin_vertex_count", h.skin_vertex_count, c(ArrayRole::RestPositions)),
            ("skin_triangle_count", h.skin_triangle_count, c(ArrayRole::SkinTriangles)),
            ("bone_count", h.bone_count, c(ArrayRole::Bones)),
            ("muscle_pair_count", h.muscle_pair_count, c(ArrayRole::MusclePairNames)),
            ("muscle_group_count", h.muscle_group_count, c(ArrayRole::MuscleGroups)),
            ("muscle_vertex_count", h.muscle_vertex_count, c(ArrayRole::MuscleVertices)),
            ("muscle_triangle_count", h.muscle_triangle_count, c(ArrayRole::MuscleTriangles)),
            ("fiber_count", h.fiber_count, c(ArrayRole::MuscleFibers)),
            ("fiber_point_count", h.fiber_point_count, c(ArrayRole::FiberPoints)),
            ("tet_vertex_count", h.tet_vertex_count, c(ArrayRole::TetPositions)),
            ("tet_count", h.tet_count, c(ArrayRole::Tetrahedra)),
            ("tissue_group_count", h.tissue_group_count, c(ArrayRole::TissueGroupNames)),
            ("landmark_count", h.landmark_count, c(ArrayRole::Landmarks)),
            ("attachment_count", h.attachment_count, c(ArrayRole::Attachments)),
            ("pin_count", h.pin_count, c(ArrayRole::Pins)),
            ("fascia_vertex_count", h.fascia_vertex_count, c(ArrayRole::FasciaVertices)),
            ("fascia_triangle_count", h.fascia_triangle_count, c(ArrayRole::FasciaTriangles)),
            ("fascia_cell_count", h.fascia_cell_count, c(ArrayRole::FasciaCells)),
            ("fascia_region_count", h.fascia_region_count, c(ArrayRole::FasciaRegions)),
            ("capsule_count", h.capsule_count, c(ArrayRole::Capsules)),
            // Companion arrays that must have matching lengths.
            ("skin_vertex_count/normals", h.skin_vertex_count, c(ArrayRole::RestNormals)),
            ("skin_vertex_count/uv", h.skin_vertex_count, c(ArrayRole::RestUv)),
            ("skin_vertex_count/bindings", h.skin_vertex_count, c(ArrayRole::SkinBindings)),
            ("bone_count/rest_matrices", h.bone_count, c(ArrayRole::BoneRestMatrices)),
            ("bone_count/inverse_bind", h.bone_count, c(ArrayRole::BoneInverseBind)),
            ("bone_count/names", h.bone_count, c(ArrayRole::BoneNames)),
            ("muscle_vertex_count/muscles", h.muscle_vertex_count, c(ArrayRole::MuscleVertices)),
            ("fiber_point_count/directions", h.fiber_point_count, c(ArrayRole::FiberDirections)),
            ("tet_count/inv_rest", h.tet_count, c(ArrayRole::TetInvRest)),
            ("tet_count/groups", h.tet_count, c(ArrayRole::TetGroups)),
        ];
        for (name, a, b) in checks {
            if a != b {
                return Err(AnatomyError::InvalidBlob(format!(
                    "header {name}: header value {a} != array count {b}"
                )));
            }
        }
        if c(ArrayRole::Dna) != 1 {
            return Err(AnatomyError::InvalidBlob(format!(
                "dna array must contain exactly one record, found {}",
                c(ArrayRole::Dna)
            )));
        }
        let dna = self.dna()[0];
        if h.dna_hash != dna.fingerprint() {
            return Err(AnatomyError::InvalidBlob(
                "header.dna_hash does not match the stored DNA record".into(),
            ));
        }
        Ok(())
    }

    /// Name text for bone `index` (zero-padded fixed 32-byte name).
    pub fn bone_name(&self, index: usize) -> Option<&str> {
        self.bone_names().get(index).and_then(fixed_name_str)
    }

    /// Name text for a bilateral muscle pair (e.g. `"deltoid_lateral"`).
    pub fn muscle_pair_name(&self, index: usize) -> Option<&str> {
        self.muscle_pair_names().get(index).and_then(fixed_name_str)
    }

    /// Name text for a tissue (tet/fascia) group.
    pub fn tissue_group_name(&self, index: usize) -> Option<&str> {
        self.tissue_group_names().get(index).and_then(fixed_name_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_constants_are_consistent() {
        assert_eq!(ANATOMY_HEADER_BYTES, 128);
        assert_eq!(ANATOMY_ARRAY_COUNT, 30);
        assert_eq!(ANATOMY_DIRECTORY_OFFSET, 128);
        assert_eq!(ANATOMY_DATA_OFFSET, 1088);
        assert_eq!(ANATOMY_DATA_OFFSET % ANATOMY_ALIGN_BYTES, 0);
        assert_eq!(size_of::<ArrayDesc>() * ANATOMY_ARRAY_COUNT, 960);
        assert_eq!(ANATOMY_ELEMENT_BYTES[ArrayRole::Bones as usize], 64);
        assert_eq!(ANATOMY_ELEMENT_BYTES[ArrayRole::TetInvRest as usize], 48);
        assert_eq!(ANATOMY_ELEMENT_BYTES[ArrayRole::RestUv as usize], 8);
        assert_eq!(ANATOMY_ELEMENT_BYTES[ArrayRole::Dna as usize], 64);
    }

    #[test]
    fn names_pack_and_decode() {
        let packed = pack_fixed_name("deltoid_lateral");
        assert_eq!(fixed_name_str(&packed), Some("deltoid_lateral"));
        let long = pack_fixed_name(&"x".repeat(100));
        assert_eq!(fixed_name_str(&long), Some(&"x".repeat(31)[..]));
    }

    #[test]
    fn empty_arrays_roundtrip_but_fail_semantics() {
        // The layout layer alone accepts an all-empty blob; semantic validation
        // (in validate.rs) is what rejects it. This keeps the two error layers
        // independently testable.
        let arrays = AnatomyArrays::default();
        let asset = AnatomyAsset::from_arrays(arrays);
        assert!(asset.is_err(), "an empty anatomy is not a valid anatomy");
    }
}
