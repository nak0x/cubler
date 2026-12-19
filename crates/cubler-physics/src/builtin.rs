//! Built-in physics: axis-separated swept AABBs against the voxel grid.
//!
//! What it does: gravity, voxel collision with sliding, ground detection, ground friction,
//! automatic step-up for characters, and body-vs-body box collisions (uniform-grid
//! broadphase, mass-weighted positional correction, inelastic contact impulses).
//! What it does not do: rotation, joints, restitution. Those are what a PhysX backend
//! brings; this solver is the fast, deterministic baseline for characters and props.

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
    step_height: f32,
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
            step_height: desc.step_height.max(0.0),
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

    fn set_position(&mut self, h: BodyHandle, position: Vec3) -> Result<()> {
        self.get_mut(h)?.state.position = position;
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
        let friction_decel = self.settings.friction * gravity.length() * dt;
        for body in self.slots.iter_mut().filter_map(|s| s.body.as_mut()) {
            integrate(world, body, gravity, friction_decel, dt);
        }
        if self.settings.body_collisions {
            self.resolve_body_contacts(world);
        }
    }
}

fn integrate(world: &World, body: &mut Body, gravity: Vec3, friction_decel: f32, dt: f32) {
    let step_height = body.step_height;
    let st = &mut body.state;
    if st.kind == BodyKind::Static {
        return;
    }
    if st.kind == BodyKind::Dynamic {
        if st.on_ground && friction_decel > 0.0 {
            let horizontal = Vec3::new(st.velocity.x, 0.0, st.velocity.z);
            let speed = horizontal.length();
            if speed > 0.0 {
                let reduced = (speed - friction_decel).max(0.0);
                let h = horizontal * (reduced / speed);
                st.velocity.x = h.x;
                st.velocity.z = h.z;
            }
        }
        st.velocity += gravity * dt;
    }
    let was_grounded = st.on_ground;
    let delta = st.velocity * dt;
    // Sub-step so no single axis move exceeds half a voxel (prevents tunnelling).
    let steps = (delta.abs().max_element() / 0.5).ceil().max(1.0) as u32;
    let sub = delta / steps as f32;
    st.on_ground = false;
    for _ in 0..steps {
        for axis in [1, 0, 2] {
            let mut moved = move_axis(world, st.position, st.half_extents, axis, sub[axis]);
            if moved != sub[axis]
                && axis != 1
                && step_height > 0.0
                && (was_grounded || st.on_ground)
                && let Some(p) = try_step_up(
                    world,
                    st.position,
                    st.half_extents,
                    axis,
                    sub[axis],
                    step_height,
                )
            {
                st.position = p;
                moved = sub[axis];
            } else if moved != sub[axis] {
                if axis == 1 && sub[axis] < 0.0 {
                    st.on_ground = true;
                }
                st.velocity[axis] = 0.0;
            }
            st.position[axis] += moved;
        }
    }
}

/// Lift the box by up to `step_height`, move horizontally, then settle back down.
/// Returns the new position (excluding the horizontal move, which the caller applies)
/// if the raised path is clear.
fn try_step_up(
    world: &World,
    pos: Vec3,
    half: Vec3,
    axis: usize,
    amount: f32,
    step_height: f32,
) -> Option<Vec3> {
    let up = move_axis(world, pos, half, 1, step_height);
    if up < step_height * 0.99 {
        return None;
    }
    let raised = pos + Vec3::Y * up;
    if move_axis(world, raised, half, axis, amount) != amount {
        return None;
    }
    let mut after = raised;
    after[axis] += amount;
    let down = move_axis(world, after, half, 1, -up);
    let mut settled = raised;
    settled.y += down;
    Some(settled)
}

impl BuiltinPhysics {
    /// Separates overlapping bodies. Uniform grid broadphase with 2 m cells; pairs are
    /// processed in sorted order so the result is deterministic.
    fn resolve_body_contacts(&mut self, world: &World) {
        const CELL: f32 = 2.0;
        let live: Vec<usize> = (0..self.slots.len())
            .filter(|&i| self.slots[i].body.is_some())
            .collect();
        if live.len() < 2 {
            return;
        }
        let mut grid: rustc_hash::FxHashMap<IVec3, Vec<usize>> = Default::default();
        for &i in &live {
            let s = &self.slots[i].body.as_ref().expect("live").state;
            let aabb = Aabb::from_center_half_extents(s.position, s.half_extents);
            let (lo, hi) = (
                (aabb.min / CELL).floor().as_ivec3(),
                (aabb.max / CELL).floor().as_ivec3(),
            );
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    for x in lo.x..=hi.x {
                        grid.entry(IVec3::new(x, y, z)).or_default().push(i);
                    }
                }
            }
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for cell in grid.values() {
            for (k, &a) in cell.iter().enumerate() {
                for &b in &cell[k + 1..] {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        for (a, b) in pairs {
            let (left, right) = self.slots.split_at_mut(b);
            let (Some(ba), Some(bb)) = (left[a].body.as_mut(), right[0].body.as_mut()) else {
                continue;
            };
            resolve_pair(world, ba, bb);
        }
    }
}

fn resolve_pair(world: &World, a: &mut Body, b: &mut Body) {
    let total_inv = a.inv_mass + b.inv_mass;
    if total_inv == 0.0 {
        return;
    }
    let d = b.state.position - a.state.position;
    let overlap = a.state.half_extents + b.state.half_extents - d.abs();
    if overlap.min_element() <= 0.0 {
        return;
    }
    // Minimum translation axis.
    let axis = if overlap.x < overlap.y && overlap.x < overlap.z {
        0
    } else if overlap.y < overlap.z {
        1
    } else {
        2
    };
    let dir = if d[axis] >= 0.0 { 1.0 } else { -1.0 };
    let push = overlap[axis] + SKIN;
    // Positional correction, routed through the voxel sweep so bodies never enter walls.
    let move_a = -dir * push * a.inv_mass / total_inv;
    let move_b = dir * push * b.inv_mass / total_inv;
    a.state.position[axis] +=
        move_axis(world, a.state.position, a.state.half_extents, axis, move_a);
    b.state.position[axis] +=
        move_axis(world, b.state.position, b.state.half_extents, axis, move_b);
    // Inelastic impulse: cancel the approaching relative velocity along the axis.
    let rel = b.state.velocity[axis] - a.state.velocity[axis];
    if rel * dir < 0.0 {
        let j = rel / total_inv;
        a.state.velocity[axis] += j * a.inv_mass;
        b.state.velocity[axis] -= j * b.inv_mass;
    }
    if axis == 1 {
        // The upper body is supported by the lower one.
        if dir > 0.0 {
            b.state.on_ground = true
        } else {
            a.state.on_ground = true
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
    fn stacked_boxes_rest_on_each_other() {
        let world = floor_world();
        let mut p = BuiltinPhysics::new(PhysicsSettings::default());
        let low = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::splat(0.5),
        ));
        let high = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.6, 4.0, 0.4),
            Vec3::splat(0.5),
        ));
        for _ in 0..300 {
            p.step(&world, 1.0 / 60.0);
        }
        let (l, h) = (p.body(low).unwrap(), p.body(high).unwrap());
        assert!((l.position.y - 0.5).abs() < 0.02, "{l:?}");
        assert!((h.position.y - 1.5).abs() < 0.05, "{h:?}");
        assert!(h.on_ground);
    }

    #[test]
    fn friction_stops_sliding_box() {
        let world = floor_world();
        let mut p = BuiltinPhysics::new(PhysicsSettings::default());
        let mut d = BodyDesc::dynamic_box(Vec3::new(-6.0, 0.4, 0.5), Vec3::splat(0.4));
        d.velocity = Vec3::new(3.0, 0.0, 0.0);
        let h = p.add_body(d);
        for _ in 0..120 {
            p.step(&world, 1.0 / 60.0);
        }
        let s = p.body(h).unwrap();
        assert!(s.velocity.x.abs() < 1e-4, "{s:?}");
        // v^2 / (2 * mu * g) = 9 / (2 * 0.6 * 9.81) ~= 0.76 m
        assert!((s.position.x + 6.0 - 0.76).abs() < 0.15, "{s:?}");
    }

    #[test]
    fn character_steps_up_one_voxel_ledge() {
        let mut world = floor_world();
        let stone = world.registry.id("stone").unwrap();
        world.fill(IVec3::new(2, 0, -8), IVec3::new(8, 0, 8), stone);
        let mut p = BuiltinPhysics::new(PhysicsSettings {
            friction: 0.0,
            ..Default::default()
        });
        let mut d = BodyDesc::dynamic_box(Vec3::new(0.0, 0.9, 0.5), Vec3::new(0.3, 0.9, 0.3));
        d.step_height = 1.05;
        let h = p.add_body(d);
        for _ in 0..120 {
            p.set_velocity(h, Vec3::new(3.0, p.body(h).unwrap().velocity.y, 0.0))
                .unwrap();
            p.step(&world, 1.0 / 60.0);
        }
        let s = p.body(h).unwrap();
        assert!(
            s.position.x > 3.0,
            "should have climbed onto the ledge: {s:?}"
        );
        assert!((s.position.y - 1.9).abs() < 0.05, "{s:?}");
    }

    #[test]
    fn without_step_height_ledge_blocks() {
        let mut world = floor_world();
        let stone = world.registry.id("stone").unwrap();
        world.fill(IVec3::new(2, 0, -8), IVec3::new(8, 0, 8), stone);
        let mut p = BuiltinPhysics::new(PhysicsSettings {
            friction: 0.0,
            ..Default::default()
        });
        let h = p.add_body(BodyDesc::dynamic_box(
            Vec3::new(0.0, 0.9, 0.5),
            Vec3::new(0.3, 0.9, 0.3),
        ));
        for _ in 0..120 {
            p.set_velocity(h, Vec3::new(3.0, p.body(h).unwrap().velocity.y, 0.0))
                .unwrap();
            p.step(&world, 1.0 / 60.0);
        }
        assert!(p.body(h).unwrap().position.x < 1.71);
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
