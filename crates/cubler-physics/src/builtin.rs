//! Built-in physics: axis-separated swept AABBs against the voxel grid.
//!
//! What it does: gravity, voxel collision with sliding, ground detection.
//! What it does not do (yet): body-vs-body collision, rotation, friction models.
//! Those are exactly what a PhysX backend brings; this solver is the fast, deterministic
//! baseline for characters and simple props.

use crate::{BodyDesc, BodyHandle, BodyKind, BodyState, PhysicsBackend, PhysicsSettings};
use cubler_core::{
    Aabb, Error, Result,
    math::{IVec3, Vec3},
};
use cubler_voxel::World;

#[derive(Debug, Clone)]
struct Slot {
    generation: u32,
    body: Option<Body>,
}

#[derive(Debug, Clone)]
struct Body {
    state: BodyState,
    inv_mass: f32,
}

#[derive(Debug, Default)]
pub struct BuiltinPhysics {
    settings: PhysicsSettings,
    slots: Vec<Slot>,
    free: Vec<u32>,
}

/// Small gap kept between bodies and voxels to avoid re-penetration from float error.
const SKIN: f32 = 1e-3;

impl BuiltinPhysics {
    pub fn new(settings: PhysicsSettings) -> Self {
        Self {
            settings,
            ..Default::default()
        }
    }

    fn get_mut(&mut self, h: BodyHandle) -> Result<&mut Body> {
        self.slots
            .get_mut(h.index as usize)
            .filter(|s| s.generation == h.generation)
            .and_then(|s| s.body.as_mut())
            .ok_or_else(|| Error::NotFound(format!("body {}:{}", h.index, h.generation)))
    }
}

impl PhysicsBackend for BuiltinPhysics {
    fn name(&self) -> &'static str {
        "builtin"
    }

    fn add_body(&mut self, desc: BodyDesc) -> BodyHandle {
        let body = Body {
            state: BodyState {
                position: desc.position,
                velocity: desc.velocity,
                half_extents: desc.half_extents.abs(),
                kind: desc.kind,
                on_ground: false,
            },
            inv_mass: if desc.kind == BodyKind::Dynamic && desc.mass > 0.0 {
                1.0 / desc.mass
            } else {
                0.0
            },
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
        match self.slots.get_mut(h.index as usize) {
            Some(slot) if slot.generation == h.generation && slot.body.is_some() => {
                slot.body = None;
                slot.generation = slot.generation.wrapping_add(1);
                self.free.push(h.index);
                true
            }
            _ => false,
        }
    }

    fn body(&self, h: BodyHandle) -> Option<BodyState> {
        let slot = self.slots.get(h.index as usize)?;
        (slot.generation == h.generation).then_some(())?;
        slot.body.as_ref().map(|b| b.state)
    }

    fn set_velocity(&mut self, h: BodyHandle, velocity: Vec3) -> Result<()> {
        self.get_mut(h)?.state.velocity = velocity;
        Ok(())
    }

    fn apply_impulse(&mut self, h: BodyHandle, impulse: Vec3) -> Result<()> {
        let b = self.get_mut(h)?;
        b.state.velocity += impulse * b.inv_mass;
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
                        b.state,
                    )
                })
            })
            .collect()
    }

    fn step(&mut self, world: &World, dt: f32) {
        let gravity = self.settings.gravity;
        for body in self.slots.iter_mut().filter_map(|s| s.body.as_mut()) {
            let st = &mut body.state;
            if st.kind == BodyKind::Static {
                continue;
            }
            if st.kind == BodyKind::Dynamic {
                st.velocity += gravity * dt;
            }
            let delta = st.velocity * dt;
            // Sub-step so no single axis move exceeds half a voxel (prevents tunnelling).
            let steps = (delta.abs().max_element() / 0.5).ceil().max(1.0) as u32;
            let sub = delta / steps as f32;
            st.on_ground = false;
            for _ in 0..steps {
                for axis in [1, 0, 2] {
                    let moved = move_axis(world, st.position, st.half_extents, axis, sub[axis]);
                    if moved != sub[axis] {
                        if axis == 1 && sub[axis] < 0.0 {
                            st.on_ground = true;
                        }
                        st.velocity[axis] = 0.0;
                    }
                    st.position[axis] += moved;
                }
            }
        }
    }
}

/// Moves a box along one axis, stopping at the first solid voxel. Returns the distance moved.
fn move_axis(world: &World, pos: Vec3, half: Vec3, axis: usize, amount: f32) -> f32 {
    if amount == 0.0 {
        return 0.0;
    }
    let mut offset = Vec3::ZERO;
    offset[axis] = amount;
    let target = Aabb::from_center_half_extents(pos + offset, half);
    let lo = target.min.floor().as_ivec3();
    let hi = (target.max - Vec3::splat(1e-6)).floor().as_ivec3();
    let mut allowed = amount;
    for y in lo.y..=hi.y {
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                let v = IVec3::new(x, y, z);
                if !world.registry.get(world.get_block(v)).solid {
                    continue;
                }
                let face = if amount > 0.0 {
                    v[axis] as f32 - (pos[axis] + half[axis]) - SKIN
                } else {
                    v[axis] as f32 + 1.0 - (pos[axis] - half[axis]) + SKIN
                };
                // Only voxels ahead of the box constrain it.
                if amount > 0.0 && face >= -SKIN {
                    allowed = allowed.min(face.max(0.0));
                } else if amount < 0.0 && face <= SKIN {
                    allowed = allowed.max(face.min(0.0));
                }
            }
        }
    }
    allowed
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

    #[test]
    fn box_falls_and_rests_on_floor() {
        let world = floor_world();
        let mut p = BuiltinPhysics::new(PhysicsSettings::default());
        let h = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 5.0, 0.5),
            Vec3::splat(0.4),
        ));
        for _ in 0..240 {
            p.step(&world, 1.0 / 60.0);
        }
        let s = p.body(h).unwrap();
        assert!(s.on_ground, "body should be grounded: {s:?}");
        assert!(
            (s.position.y - 0.4).abs() < 0.01,
            "rests on top of y=-1 layer: {s:?}"
        );
    }

    #[test]
    fn fast_body_does_not_tunnel() {
        let world = floor_world();
        let mut p = BuiltinPhysics::new(PhysicsSettings::default());
        let mut d = BodyDesc::dynamic_box(Vec3::new(0.5, 5.0, 0.5), Vec3::splat(0.25));
        d.velocity = Vec3::new(0.0, -500.0, 0.0);
        let h = p.add_body(d);
        p.step(&world, 1.0 / 60.0);
        assert!(p.body(h).unwrap().position.y > -0.01);
    }

    #[test]
    fn stale_handles_are_rejected() {
        let mut p = BuiltinPhysics::new(PhysicsSettings::default());
        let h = p.add_body(BodyDesc::dynamic_box(Vec3::ZERO, Vec3::ONE));
        assert!(p.remove_body(h));
        let h2 = p.add_body(BodyDesc::dynamic_box(Vec3::ZERO, Vec3::ONE));
        assert_eq!(h.index, h2.index);
        assert!(p.body(h).is_none());
        assert!(p.body(h2).is_some());
    }
}
