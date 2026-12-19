//! Deterministic terrain generators. Same seed -> same world, which keeps agent-driven
//! tests reproducible. No external noise crate: value noise is enough for a scaffold.

use crate::world::World;
use glam::IVec3;

/// A flat world: `depth` layers of stone, dirt, then a grass top at y = 0.
pub fn flat(world: &mut World, radius: i32, depth: i32) {
    let (stone, dirt, grass) = ids(world);
    for z in -radius..radius {
        for x in -radius..radius {
            for y in -depth..=0 {
                let b = if y == 0 {
                    grass
                } else if y > -3 {
                    dirt
                } else {
                    stone
                };
                world.set_block(IVec3::new(x, y, z), b);
            }
        }
    }
}

/// Rolling hills from two octaves of value noise. Heights range roughly over [0, 24).
pub fn hills(world: &mut World, seed: u32, radius: i32) {
    let (stone, dirt, grass) = ids(world);
    for z in -radius..radius {
        for x in -radius..radius {
            let h = (value_noise(seed, x as f32 / 32.0, z as f32 / 32.0) * 16.0
                + value_noise(seed ^ 0x9E37_79B9, x as f32 / 8.0, z as f32 / 8.0) * 6.0)
                as i32;
            for y in -4..=h {
                let b = if y == h {
                    grass
                } else if y > h - 3 {
                    dirt
                } else {
                    stone
                };
                world.set_block(IVec3::new(x, y, z), b);
            }
        }
    }
}

fn ids(world: &World) -> (crate::BlockId, crate::BlockId, crate::BlockId) {
    let r = &world.registry;
    let get = |n| {
        r.id(n)
            .unwrap_or_else(|| panic!("terrain needs block '{n}' in the registry"))
    };
    (get("stone"), get("dirt"), get("grass"))
}

fn hash(seed: u32, x: i32, z: i32) -> f32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x27D4_EB2D) ^ (z as u32).wrapping_mul(0x1656_67B1);
    h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    (h ^ (h >> 16)) as f32 / u32::MAX as f32
}

fn value_noise(seed: u32, x: f32, z: f32) -> f32 {
    let (x0, z0) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - x0 as f32, z - z0 as f32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sz) = (s(fx), s(fz));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let top = lerp(hash(seed, x0, z0), hash(seed, x0 + 1, z0), sx);
    let bottom = lerp(hash(seed, x0, z0 + 1), hash(seed, x0 + 1, z0 + 1), sx);
    lerp(top, bottom, sz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hills_are_deterministic() {
        let (mut a, mut b) = (World::default(), World::default());
        hills(&mut a, 7, 16);
        hills(&mut b, 7, 16);
        for x in -16..16 {
            for y in -4..24 {
                let p = IVec3::new(x, y, 3);
                assert_eq!(a.get_block(p), b.get_block(p));
            }
        }
    }
}
