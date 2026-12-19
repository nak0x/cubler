//! # cubler-voxel
//!
//! Everything about the voxel grid itself, with no knowledge of GPUs or physics engines:
//!
//! - [`block`]: block ids and the [`BlockRegistry`] (name -> properties).
//! - [`chunk`]: fixed-size 32³ chunks stored as flat arrays (cache friendly, SIMD friendly).
//! - [`world`]: a sparse map of chunks with world-space get/set and dirty tracking.
//! - [`raycast`]: exact voxel traversal (Amanatides & Woo DDA) for picking and line of sight.
//! - [`mesh`]: chunk -> triangle mesh with hidden-face culling. The same mesh feeds both the
//!   rasterizer and, later, ray-tracing acceleration structures (BLAS per chunk).
//! - [`terrain`]: deterministic per-chunk terrain generators (parallel with rayon).
//! - [`stream`]: load/unload chunk columns around a point, keeping edited chunks.
//! - [`persist`]: compact run-length-encoded world save format.

pub mod block;
pub mod chunk;
pub mod collision;
pub mod mesh;
pub mod persist;
pub mod raycast;
pub mod stream;
pub mod terrain;
pub mod world;

pub use block::{BlockDef, BlockId, BlockRegistry};
pub use chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk, ChunkPos};
pub use mesh::{ChunkMesh, mesh_chunk, mesh_chunk_culled};
pub use raycast::{RayHit, raycast};
pub use stream::Streamer;
pub use terrain::Generator;
pub use world::World;
