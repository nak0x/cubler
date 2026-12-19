//! # cubler
//!
//! Facade crate: a game depends on `cubler` only and imports from [`prelude`].
//!
//! ```
//! use cubler::prelude::*;
//!
//! let mut engine = Engine::headless();
//! engine.execute(Command::Generate { terrain: TerrainKind::Flat, seed: 0, radius: 8 }).unwrap();
//! let stats = engine.render_frame().unwrap();
//! assert!(stats.triangles > 0);
//! ```

pub use cubler_core as core;
pub use cubler_engine as engine;
pub use cubler_engine::{physics, render, voxel};

pub mod prelude {
    pub use cubler_core::math::*;
    pub use cubler_core::{Aabb, Error, Result, Transform};
    pub use cubler_engine::physics::{BodyDesc, BodyHandle, BodyKind, PhysicsBackend};
    pub use cubler_engine::render::{
        Camera, RenderBackend, RenderPath, RenderSettings, UpscaleQuality, UpscalerKind,
    };
    pub use cubler_engine::voxel::{BlockId, BlockRegistry, ChunkPos, World};
    pub use cubler_engine::{Command, Engine, EngineConfig, TerrainKind};
}
