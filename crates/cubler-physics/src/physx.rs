//! NVIDIA PhysX 5 backend: integration point.
//!
//! Plan (keep this list current as work lands):
//! 1. Bind PhysX 5 through the `physx-sys` crate (or a thin in-house `bindgen` wrapper
//!    if the needed version is not covered). Build PhysX from NVIDIA's open-source repo.
//! 2. Map [`BodyDesc`](crate::BodyDesc) to `PxRigidDynamic` / `PxRigidStatic` with box
//!    shapes; keep a `Vec<Option<*mut PxRigidActor>>` behind [`BodyHandle`](crate::BodyHandle)s.
//! 3. Voxel collision: in [`sync_voxels`](crate::PhysicsBackend::sync_voxels), rebuild one
//!    `PxTriangleMesh` per dirty chunk from `cubler_voxel::mesh_chunk` (or greedy boxes),
//!    attached to a static actor per chunk. Only near-player chunks need colliders.
//! 4. GPU dynamics: enable `PxSceneFlag::eENABLE_GPU_DYNAMICS` and GPU broadphase when a
//!    CUDA context is available; fall back to CPU dispatcher threads otherwise.
//! 5. Keep `step(dt)` fixed-rate: `simulate(dt)` + `fetchResults(true)`.
//!
//! Until then, [`create`] reports the backend as unavailable so callers fall back cleanly.

use crate::{PhysicsBackend, PhysicsSettings};
use cubler_core::{Error, Result};

pub fn create(_settings: PhysicsSettings) -> Result<Box<dyn PhysicsBackend>> {
    Err(Error::BackendUnavailable(
        "PhysX backend is scaffolded but not implemented yet (see cubler-physics/src/physx.rs)"
            .into(),
    ))
}
