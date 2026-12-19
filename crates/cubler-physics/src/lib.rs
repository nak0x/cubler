//! # cubler-physics
//!
//! The engine talks to physics only through the [`PhysicsBackend`] trait, so the solver
//! can be swapped without touching gameplay code:
//!
//! - [`builtin::BuiltinPhysics`]: dependency-free AABB-vs-voxel solver. Deterministic,
//!   fast for characters, items and falling blocks. Default.
//! - [`physx`] (feature `physx`): NVIDIA PhysX 5 (CPU or GPU rigid bodies, articulations,
//!   particles). Integration point, not implemented yet.
//!
//! Design rules for backends:
//! - Bodies are addressed by opaque [`BodyHandle`]s; never expose backend pointers.
//! - Voxel collision geometry is updated incrementally from the world's dirty chunks
//!   via [`PhysicsBackend::sync_voxels`]; never rebuild the whole world.
//! - `step` uses a fixed `dt` supplied by the engine, for determinism.

pub mod builtin;
#[cfg(feature = "physx")]
pub mod physx;

use cubler_core::{Result, math::Vec3};
use cubler_voxel::{ChunkPos, World};
use serde::{Deserialize, Serialize};

/// Opaque body identifier: slot index plus generation, so stale handles are detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BodyHandle {
    pub index: u32,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    /// Moved by forces, gravity and collisions.
    #[default]
    Dynamic,
    /// Moved only by explicit velocity; ignores gravity, still collides with voxels.
    Kinematic,
    /// Never moves.
    Static,
}

/// Parameters for creating a body. All bodies are boxes for now; capsules and
/// convex hulls are natural additions once a full solver (PhysX) is plugged in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyDesc {
    pub position: Vec3,
    pub half_extents: Vec3,
    #[serde(default)]
    pub kind: BodyKind,
    #[serde(default = "default_mass")]
    pub mass: f32,
    #[serde(default)]
    pub velocity: Vec3,
    /// Highest ledge the body climbs automatically while grounded (characters: ~1.05 to
    /// climb a full voxel). 0 disables step-up.
    #[serde(default)]
    pub step_height: f32,
}

fn default_mass() -> f32 {
    1.0
}

impl BodyDesc {
    pub fn dynamic_box(position: Vec3, half_extents: Vec3) -> Self {
        Self {
            position,
            half_extents,
            kind: BodyKind::Dynamic,
            mass: 1.0,
            velocity: Vec3::ZERO,
            step_height: 0.0,
        }
    }
}

/// Snapshot of a body's state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub half_extents: Vec3,
    pub kind: BodyKind,
    /// True if the body rested on a solid voxel or another body during the last step.
    pub on_ground: bool,
}

/// Which backend to create. Unavailable backends return [`cubler_core::Error::BackendUnavailable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsBackendKind {
    #[default]
    Builtin,
    Physx,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsSettings {
    pub gravity: Vec3,
    /// Coulomb-style friction coefficient between grounded bodies and the surface below.
    /// Horizontal speed drops by `friction * |gravity| * dt` per tick while grounded.
    pub friction: f32,
    /// Body-vs-body collisions (broadphase grid + overlap resolution).
    pub body_collisions: bool,
}

impl Default for PhysicsSettings {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            friction: 0.6,
            body_collisions: true,
        }
    }
}

pub trait PhysicsBackend: Send {
    fn name(&self) -> &'static str;
    fn add_body(&mut self, desc: BodyDesc) -> BodyHandle;
    fn remove_body(&mut self, handle: BodyHandle) -> bool;
    fn body(&self, handle: BodyHandle) -> Option<BodyState>;
    fn set_velocity(&mut self, handle: BodyHandle, velocity: Vec3) -> Result<()>;
    /// Teleports a body (no sweep, velocity kept).
    fn set_position(&mut self, handle: BodyHandle, position: Vec3) -> Result<()>;
    fn apply_impulse(&mut self, handle: BodyHandle, impulse: Vec3) -> Result<()>;
    /// All live bodies, sorted by handle index (deterministic order).
    fn bodies(&self) -> Vec<(BodyHandle, BodyState)>;
    /// Called with the chunks that changed since the last step so the backend can
    /// update its collision geometry incrementally. Grid-based backends may ignore it.
    fn sync_voxels(&mut self, _world: &World, _changed: &[ChunkPos]) {}
    /// Advances the simulation by exactly `dt` seconds.
    fn step(&mut self, world: &World, dt: f32);
}

/// Creates a backend by kind.
pub fn create_backend(
    kind: PhysicsBackendKind,
    settings: PhysicsSettings,
) -> Result<Box<dyn PhysicsBackend>> {
    match kind {
        PhysicsBackendKind::Builtin => Ok(Box::new(builtin::BuiltinPhysics::new(settings))),
        #[cfg(feature = "physx")]
        PhysicsBackendKind::Physx => physx::create(settings),
        #[cfg(not(feature = "physx"))]
        PhysicsBackendKind::Physx => Err(cubler_core::Error::BackendUnavailable(
            "PhysX backend not compiled in; rebuild with `--features physx`".into(),
        )),
    }
}
