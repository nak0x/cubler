//! # cubler-core
//!
//! The leaf crate of the workspace. It holds the small, dependency-light types that
//! every other crate shares: math re-exports, axis-aligned boxes, transforms, the
//! fixed-timestep clock and the common error type.
//!
//! Rule of thumb: if a type is needed by two or more sibling crates (voxel, physics,
//! render) it lives here. Nothing in this crate knows about voxels, GPUs or physics.

pub mod aabb;
pub mod base64;
pub mod error;
pub mod time;
pub mod transform;

pub use aabb::Aabb;
pub use error::{Error, Result};
pub use time::FixedTimestep;
pub use transform::Transform;

/// Math types used across the engine. Always import math from here so the whole
/// workspace agrees on one `glam` version.
pub mod math {
    pub use glam::{IVec2, IVec3, Mat3, Mat4, Quat, UVec2, UVec3, Vec2, Vec3, Vec3A, Vec4};
}
