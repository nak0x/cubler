use crate::block::BlockId;
use crate::world::World;
use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Result of a voxel raycast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit {
    /// The voxel that was hit.
    pub voxel: IVec3,
    /// Face normal of the hit (points back toward the ray origin). Zero if the ray
    /// started inside a solid voxel. `voxel + normal` is where a placed block goes.
    pub normal: IVec3,
    pub distance: f32,
    pub block: BlockId,
}

/// Walks voxels along a ray (Amanatides & Woo) and returns the first one for which
/// `is_hit` is true. Exact, allocation-free, O(distance).
pub fn raycast_with(
    origin: Vec3,
    dir: Vec3,
    max_distance: f32,
    mut is_hit: impl FnMut(IVec3) -> Option<BlockId>,
) -> Option<RayHit> {
    let dir = dir.try_normalize()?;
    let mut voxel = origin.floor().as_ivec3();
    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));
    let inv = dir.recip().abs();
    let next_boundary = |o: f32, v: i32, s: i32| {
        if s > 0 {
            v as f32 + 1.0 - o
        } else {
            o - v as f32
        }
    };
    let mut t_max = Vec3::new(
        if step.x == 0 {
            f32::INFINITY
        } else {
            next_boundary(origin.x, voxel.x, step.x) * inv.x
        },
        if step.y == 0 {
            f32::INFINITY
        } else {
            next_boundary(origin.y, voxel.y, step.y) * inv.y
        },
        if step.z == 0 {
            f32::INFINITY
        } else {
            next_boundary(origin.z, voxel.z, step.z) * inv.z
        },
    );
    let mut normal = IVec3::ZERO;
    let mut distance = 0.0;
    loop {
        if let Some(block) = is_hit(voxel) {
            return Some(RayHit {
                voxel,
                normal,
                distance,
                block,
            });
        }
        let axis = if t_max.x < t_max.y {
            if t_max.x < t_max.z { 0 } else { 2 }
        } else if t_max.y < t_max.z {
            1
        } else {
            2
        };
        distance = t_max[axis];
        if distance > max_distance {
            return None;
        }
        voxel[axis] += step[axis];
        t_max[axis] += inv[axis];
        normal = IVec3::ZERO;
        normal[axis] = -step[axis];
    }
}

/// Raycast against solid blocks of a [`World`].
pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<RayHit> {
    raycast_with(origin, dir, max_distance, |p| {
        let b = world.get_block(p);
        world.registry.get(b).solid.then_some(b)
    })
}

fn sign(v: f32) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_floor_from_above() {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.fill(IVec3::new(-4, 0, -4), IVec3::new(4, 0, 4), stone);
        let hit = raycast(&w, Vec3::new(0.5, 10.5, 0.5), Vec3::NEG_Y, 100.0).unwrap();
        assert_eq!(hit.voxel, IVec3::new(0, 0, 0));
        assert_eq!(hit.normal, IVec3::Y);
        assert!((hit.distance - 9.5).abs() < 1e-4);
    }

    #[test]
    fn misses_beyond_max_distance() {
        let w = World::default();
        assert!(raycast(&w, Vec3::ZERO, Vec3::X, 50.0).is_none());
    }
}
