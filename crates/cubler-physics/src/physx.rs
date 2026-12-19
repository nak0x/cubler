//! NVIDIA PhysX 5 backend (feature `physx`), via the `physx-sys` bindings (PhysX 5.1,
//! built from source by its build script; needs a C++ compiler).
//!
//! Mapping:
//! - [`BodyDesc`] -> `PxRigidDynamic` (dynamic or kinematic) / `PxRigidStatic` with one box
//!   shape. Rotation is locked: the engine API has no body orientation yet, so bodies stay
//!   axis-aligned like the built-in solver. Mass is set explicitly.
//! - Voxels -> one static actor per chunk carrying box shapes from
//!   [`cubler_voxel::collision::solid_boxes`] (greedy-merged solid voxels, no cooking).
//!   [`PhysicsBackend::sync_voxels`] rebuilds only the chunks that changed.
//! - `step(dt)` = `simulate(dt)` + `fetchResults(true)` on a CPU dispatcher.
//!
//! Not mapped yet: `step_height` (needs a `PxController` character controller), GPU
//! dynamics (needs the CUDA-enabled PhysX build), joints, triggers.

use crate::{BodyDesc, BodyHandle, BodyKind, BodyState, PhysicsBackend, PhysicsSettings};
use cubler_core::math::{IVec3, Vec3};
use cubler_core::{Aabb, Error, Result};
use cubler_voxel::collision::solid_boxes;
use cubler_voxel::{ChunkPos, World};
use physx_sys::*;
use rustc_hash::FxHashMap;
use std::ptr::{null, null_mut};

pub fn create(settings: PhysicsSettings) -> Result<Box<dyn PhysicsBackend>> {
    Ok(Box::new(PhysxBackend::new(settings)?))
}

struct PxBody {
    actor: *mut PxRigidActor,
    kind: BodyKind,
    half_extents: Vec3,
    /// Kinematic bodies are moved by the engine: we integrate their velocity ourselves.
    kinematic_velocity: Vec3,
    on_ground: bool,
}

struct Slot {
    generation: u32,
    body: Option<PxBody>,
}

/// PhysX allows one foundation per process, so the foundation and `PxPhysics` are shared
/// by every backend instance and live for the rest of the process.
struct Sdk {
    physics: *mut PxPhysics,
}

// SAFETY: PxPhysics is thread-safe for object creation (PhysX docs), and the pointer is
// never freed.
unsafe impl Send for Sdk {}
unsafe impl Sync for Sdk {}

static SDK: std::sync::OnceLock<std::result::Result<Sdk, String>> = std::sync::OnceLock::new();

fn sdk() -> Result<*mut PxPhysics> {
    let sdk = SDK.get_or_init(|| {
        // SAFETY: called once per process; pointers are checked.
        unsafe {
            let foundation = physx_create_foundation();
            if foundation.is_null() {
                return Err("PxCreateFoundation failed".into());
            }
            let physics = physx_create_physics(foundation);
            if physics.is_null() {
                return Err("PxCreatePhysics failed".into());
            }
            Ok(Sdk { physics })
        }
    });
    sdk.as_ref()
        .map(|s| s.physics)
        .map_err(|e| Error::BackendUnavailable(e.clone()))
}

pub struct PhysxBackend {
    physics: *mut PxPhysics,
    dispatcher: *mut PxDefaultCpuDispatcher,
    scene: *mut PxScene,
    material: *mut PxMaterial,
    slots: Vec<Slot>,
    free: Vec<u32>,
    chunk_actors: FxHashMap<ChunkPos, *mut PxRigidStatic>,
}

// SAFETY: every PhysX object here is owned exclusively by this struct and only touched
// through `&mut self` (or `&self` for read-only queries between steps), so moving the
// whole backend to another thread is sound. It is deliberately not `Sync`.
unsafe impl Send for PhysxBackend {}

impl std::fmt::Debug for PhysxBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysxBackend")
            .field(
                "bodies",
                &self.slots.iter().filter(|s| s.body.is_some()).count(),
            )
            .field("voxel_chunks", &self.chunk_actors.len())
            .finish()
    }
}

fn px(v: Vec3) -> PxVec3 {
    PxVec3 {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

fn v3(p: PxVec3) -> Vec3 {
    Vec3::new(p.x, p.y, p.z)
}

impl PhysxBackend {
    pub fn new(settings: PhysicsSettings) -> Result<Self> {
        // SAFETY: per-backend scene bring-up on the shared SDK; pointers are checked and
        // released in `Drop`.
        let physics = sdk()?;
        unsafe {
            let mut desc = PxSceneDesc_new(PxPhysics_getTolerancesScale(physics));
            desc.gravity = px(settings.gravity);
            let threads =
                std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 8)) as u32;
            let dispatcher = phys_PxDefaultCpuDispatcherCreate(
                threads,
                null_mut(),
                PxDefaultCpuDispatcherWaitForWorkMode::WaitForWork,
                0,
            );
            desc.cpuDispatcher = dispatcher.cast();
            desc.filterShader = get_default_simulation_filter_shader();
            let scene = PxPhysics_createScene_mut(physics, &desc);
            if scene.is_null() {
                PxDefaultCpuDispatcher_release_mut(dispatcher);
                return Err(Error::BackendUnavailable(
                    "PxPhysics::createScene failed".into(),
                ));
            }
            let material =
                PxPhysics_createMaterial_mut(physics, settings.friction, settings.friction, 0.0);
            Ok(Self {
                physics,
                dispatcher,
                scene,
                material,
                slots: Vec::new(),
                free: Vec::new(),
                chunk_actors: Default::default(),
            })
        }
    }

    fn get(&self, h: BodyHandle) -> Result<&PxBody> {
        self.slots
            .get(h.index as usize)
            .filter(|s| s.generation == h.generation)
            .and_then(|s| s.body.as_ref())
            .ok_or_else(|| Error::NotFound(format!("body {}:{}", h.index, h.generation)))
    }

    fn get_mut(&mut self, h: BodyHandle) -> Result<&mut PxBody> {
        self.slots
            .get_mut(h.index as usize)
            .filter(|s| s.generation == h.generation)
            .and_then(|s| s.body.as_mut())
            .ok_or_else(|| Error::NotFound(format!("body {}:{}", h.index, h.generation)))
    }

    fn state(&self, b: &PxBody) -> BodyState {
        // SAFETY: `b.actor` is a live actor owned by this scene.
        let (position, velocity) = unsafe {
            let pose = PxRigidActor_getGlobalPose(b.actor);
            let vel = match b.kind {
                BodyKind::Dynamic => v3(PxRigidBody_getLinearVelocity(b.actor.cast())),
                BodyKind::Kinematic => b.kinematic_velocity,
                BodyKind::Static => Vec3::ZERO,
            };
            (v3(pose.p), vel)
        };
        BodyState {
            position,
            velocity,
            half_extents: b.half_extents,
            kind: b.kind,
            on_ground: b.on_ground,
        }
    }

    fn release_chunk(&mut self, pos: ChunkPos) {
        if let Some(actor) = self.chunk_actors.remove(&pos) {
            // SAFETY: the actor was added to our scene and is not referenced elsewhere.
            unsafe {
                PxScene_removeActor_mut(self.scene, actor.cast(), true);
                PxRigidActor_release_mut(actor.cast());
            }
        }
    }
}

impl Drop for PhysxBackend {
    fn drop(&mut self) {
        // SAFETY: release children before parents; nothing is used afterwards.
        unsafe {
            for slot in &mut self.slots {
                if let Some(b) = slot.body.take() {
                    PxRigidActor_release_mut(b.actor);
                }
            }
            for (_, a) in self.chunk_actors.drain() {
                PxRigidActor_release_mut(a.cast());
            }
            PxScene_release_mut(self.scene);
            PxDefaultCpuDispatcher_release_mut(self.dispatcher);
            PxRefCounted_release_mut(self.material.cast());
            // The shared foundation/PxPhysics stay alive for the process (see `Sdk`).
        }
    }
}

impl PhysicsBackend for PhysxBackend {
    fn name(&self) -> &'static str {
        "physx"
    }

    fn add_body(&mut self, desc: BodyDesc) -> BodyHandle {
        let half = desc.half_extents.abs().max(Vec3::splat(0.01));
        // SAFETY: geometry and transforms live on the stack for the duration of the calls;
        // the created actor is owned by the scene and tracked in `slots`.
        let actor: *mut PxRigidActor = unsafe {
            let pose = PxTransform_new_1(&px(desc.position));
            let geom = PxBoxGeometry_new(half.x, half.y, half.z);
            match desc.kind {
                BodyKind::Static => {
                    let a = PxPhysics_createRigidStatic_mut(self.physics, &pose);
                    PxRigidActorExt_createExclusiveShape_1(
                        a.cast(),
                        (&geom as *const PxBoxGeometry).cast(),
                        self.material,
                        PxShapeFlags::SimulationShape | PxShapeFlags::SceneQueryShape,
                    );
                    a.cast()
                }
                BodyKind::Dynamic | BodyKind::Kinematic => {
                    let identity = PxTransform_new_2(PxIDENTITY::PxIdentity);
                    let a = phys_PxCreateDynamic(
                        self.physics,
                        &pose,
                        (&geom as *const PxBoxGeometry).cast(),
                        self.material,
                        1.0,
                        &identity,
                    );
                    PxRigidBodyExt_setMassAndUpdateInertia_1(
                        a.cast(),
                        desc.mass.max(1e-3),
                        null(),
                        false,
                    );
                    PxRigidDynamic_setRigidDynamicLockFlags_mut(
                        a,
                        PxRigidDynamicLockFlags::LockAngularX
                            | PxRigidDynamicLockFlags::LockAngularY
                            | PxRigidDynamicLockFlags::LockAngularZ,
                    );
                    if desc.kind == BodyKind::Kinematic {
                        PxRigidBody_setRigidBodyFlag_mut(
                            a.cast(),
                            PxRigidBodyFlag::Kinematic,
                            true,
                        );
                    } else {
                        PxRigidDynamic_setLinearVelocity_mut(a, &px(desc.velocity), true);
                    }
                    a.cast()
                }
            }
        };
        // SAFETY: add the freshly created actor to our scene.
        unsafe {
            PxScene_addActor_mut(self.scene, actor.cast(), null());
        }
        let body = PxBody {
            actor,
            kind: desc.kind,
            half_extents: half,
            kinematic_velocity: if desc.kind == BodyKind::Kinematic {
                desc.velocity
            } else {
                Vec3::ZERO
            },
            on_ground: false,
        };
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.body = Some(body);
            BodyHandle {
                index,
                generation: slot.generation,
            }
        } else {
            self.slots.push(Slot {
                generation: 0,
                body: Some(body),
            });
            BodyHandle {
                index: self.slots.len() as u32 - 1,
                generation: 0,
            }
        }
    }

    fn remove_body(&mut self, h: BodyHandle) -> bool {
        let Some(slot) = self.slots.get_mut(h.index as usize) else {
            return false;
        };
        if slot.generation != h.generation {
            return false;
        }
        let Some(b) = slot.body.take() else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1);
        self.free.push(h.index);
        // SAFETY: the actor belongs to our scene and is dropped from `slots` above.
        unsafe {
            PxScene_removeActor_mut(self.scene, b.actor.cast(), true);
            PxRigidActor_release_mut(b.actor);
        }
        true
    }

    fn body(&self, h: BodyHandle) -> Option<BodyState> {
        self.get(h).ok().map(|b| self.state(b))
    }

    fn set_velocity(&mut self, h: BodyHandle, velocity: Vec3) -> Result<()> {
        let b = self.get_mut(h)?;
        match b.kind {
            // SAFETY: live dynamic actor.
            BodyKind::Dynamic => unsafe {
                PxRigidDynamic_setLinearVelocity_mut(b.actor.cast(), &px(velocity), true)
            },
            BodyKind::Kinematic => b.kinematic_velocity = velocity,
            BodyKind::Static => {}
        }
        Ok(())
    }

    fn set_position(&mut self, h: BodyHandle, position: Vec3) -> Result<()> {
        let b = self.get(h)?;
        // SAFETY: live actor; identity rotation (rotation is locked).
        unsafe {
            let pose = PxTransform_new_1(&px(position));
            PxRigidActor_setGlobalPose_mut(b.actor, &pose, true);
        }
        Ok(())
    }

    fn apply_impulse(&mut self, h: BodyHandle, impulse: Vec3) -> Result<()> {
        let b = self.get(h)?;
        if b.kind == BodyKind::Dynamic {
            // SAFETY: live dynamic actor.
            unsafe {
                PxRigidBody_addForce_mut(b.actor.cast(), &px(impulse), PxForceMode::Impulse, true)
            };
        }
        Ok(())
    }

    fn bodies(&self) -> Vec<(BodyHandle, BodyState)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                s.body.as_ref().map(|b| {
                    (
                        BodyHandle {
                            index: i as u32,
                            generation: s.generation,
                        },
                        self.state(b),
                    )
                })
            })
            .collect()
    }

    fn sync_voxels(&mut self, world: &World, changed: &[ChunkPos]) {
        for &pos in changed {
            self.release_chunk(pos);
            let Some(chunk) = world.chunk(pos) else {
                continue;
            };
            let boxes = solid_boxes(chunk, &world.registry);
            if boxes.is_empty() {
                continue;
            }
            let origin = pos.origin().as_vec3();
            // SAFETY: one static actor per chunk; shapes are exclusive to it.
            unsafe {
                let pose = PxTransform_new_1(&px(origin));
                let actor = PxPhysics_createRigidStatic_mut(self.physics, &pose);
                for b in boxes {
                    let half = (b.max - b.min + IVec3::ONE).as_vec3() * 0.5;
                    let geom = PxBoxGeometry_new(half.x, half.y, half.z);
                    let shape = PxRigidActorExt_createExclusiveShape_1(
                        actor.cast(),
                        (&geom as *const PxBoxGeometry).cast(),
                        self.material,
                        PxShapeFlags::SimulationShape | PxShapeFlags::SceneQueryShape,
                    );
                    let local = PxTransform_new_1(&px(b.min.as_vec3() + half));
                    PxShape_setLocalPose_mut(shape, &local);
                }
                PxScene_addActor_mut(self.scene, actor.cast(), null());
                self.chunk_actors.insert(pos, actor);
            }
        }
    }

    fn step(&mut self, world: &World, dt: f32) {
        // Kinematic bodies follow their velocity through kinematic targets.
        for b in self.slots.iter().filter_map(|s| s.body.as_ref()) {
            if b.kind == BodyKind::Kinematic {
                // SAFETY: live kinematic actor.
                unsafe {
                    let p = v3(PxRigidActor_getGlobalPose(b.actor).p) + b.kinematic_velocity * dt;
                    PxRigidDynamic_setKinematicTarget_mut(
                        b.actor.cast(),
                        &PxTransform_new_1(&px(p)),
                    );
                }
            }
        }
        // SAFETY: simulate/fetch pair on our scene, blocking.
        unsafe {
            PxScene_simulate_mut(self.scene, dt, null_mut(), null_mut(), 0, true);
            let mut error = 0u32;
            PxScene_fetchResults_mut(self.scene, true, &mut error);
        }
        // Ground detection: a thin box just under each body overlapping a solid voxel or
        // standing on another body.
        let states: Vec<(usize, Aabb)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.body.as_ref().map(|b| (i, self.state(b))))
            .map(|(i, st)| {
                (
                    i,
                    Aabb::from_center_half_extents(st.position, st.half_extents),
                )
            })
            .collect();
        for &(i, aabb) in &states {
            let probe = Aabb::new(
                Vec3::new(aabb.min.x + 0.02, aabb.min.y - 0.05, aabb.min.z + 0.02),
                Vec3::new(aabb.max.x - 0.02, aabb.min.y, aabb.max.z - 0.02),
            );
            let lo = probe.min.floor().as_ivec3();
            let hi = probe.max.floor().as_ivec3();
            let mut grounded = false;
            'v: for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    for x in lo.x..=hi.x {
                        if world
                            .registry
                            .get(world.get_block(IVec3::new(x, y, z)))
                            .solid
                        {
                            grounded = true;
                            break 'v;
                        }
                    }
                }
            }
            if !grounded {
                grounded = states
                    .iter()
                    .any(|&(j, other)| j != i && probe.intersects(&other));
            }
            if let Some(b) = self.slots[i].body.as_mut() {
                b.on_ground = grounded;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor_world() -> World {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.fill(IVec3::new(-8, -1, -8), IVec3::new(8, -1, 8), stone);
        w
    }

    fn backend(world: &World) -> PhysxBackend {
        let mut p = PhysxBackend::new(PhysicsSettings::default()).unwrap();
        let all: Vec<ChunkPos> = world.chunks().map(|(c, _)| c).collect();
        p.sync_voxels(world, &all);
        p
    }

    #[test]
    fn box_falls_and_rests_on_voxel_floor() {
        let world = floor_world();
        let mut p = backend(&world);
        let h = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 5.0, 0.5),
            Vec3::splat(0.4),
        ));
        for _ in 0..240 {
            p.step(&world, 1.0 / 60.0);
        }
        let s = p.body(h).unwrap();
        assert!((s.position.y - 0.4).abs() < 0.05, "{s:?}");
        assert!(s.on_ground, "{s:?}");
    }

    #[test]
    fn boxes_stack() {
        let world = floor_world();
        let mut p = backend(&world);
        let low = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::splat(0.5),
        ));
        let high = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 3.0, 0.5),
            Vec3::splat(0.5),
        ));
        for _ in 0..300 {
            p.step(&world, 1.0 / 60.0);
        }
        assert!((p.body(low).unwrap().position.y - 0.5).abs() < 0.05);
        let h = p.body(high).unwrap();
        assert!((h.position.y - 1.5).abs() < 0.08, "{h:?}");
        assert!(h.on_ground);
    }

    #[test]
    fn removed_voxels_stop_supporting() {
        let mut world = floor_world();
        let mut p = backend(&world);
        let h = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 0.45, 0.5),
            Vec3::splat(0.4),
        ));
        for _ in 0..30 {
            p.step(&world, 1.0 / 60.0);
        }
        world.fill(
            IVec3::new(-8, -1, -8),
            IVec3::new(8, -1, 8),
            cubler_voxel::BlockId::AIR,
        );
        let dirty = world.take_dirty();
        p.sync_voxels(&world, &dirty);
        for _ in 0..60 {
            p.step(&world, 1.0 / 60.0);
        }
        assert!(p.body(h).unwrap().position.y < -1.0);
    }
}
