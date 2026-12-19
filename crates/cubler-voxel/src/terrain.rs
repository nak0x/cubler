//! Deterministic terrain generation. Same seed -> same world, which keeps agent-driven
//! tests reproducible. No external noise crate: value noise is enough for now.
//!
//! Generation is per chunk ([`Generator::chunk`]) and pure, so many chunks are generated
//! in parallel with rayon ([`generate_chunks`]) and the streamer can produce any chunk on
//! demand.

use crate::block::BlockId;
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos};
use crate::world::World;
use glam::{IVec2, IVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Generator {
    /// `depth` layers below a grass surface at y = 0.
    Flat { depth: i32 },
    /// Rolling hills from two octaves of value noise; heights roughly in [0, 24).
    Hills { seed: u32 },
}

/// Ids of the blocks terrain uses, resolved once from the registry.
#[derive(Debug, Clone, Copy)]
pub struct TerrainBlocks {
    pub stone: BlockId,
    pub dirt: BlockId,
    pub grass: BlockId,
}

impl TerrainBlocks {
    pub fn from_world(world: &World) -> Self {
        let r = &world.registry;
        let get = |n| {
            r.id(n)
                .unwrap_or_else(|| panic!("terrain needs block '{n}' in the registry"))
        };
        Self {
            stone: get("stone"),
            dirt: get("dirt"),
            grass: get("grass"),
        }
    }
}

impl Generator {
    /// Surface height and bottom of the terrain column at (x, z).
    fn column(&self, x: i32, z: i32) -> (i32, i32) {
        match *self {
            Generator::Flat { depth } => (0, -depth),
            Generator::Hills { seed } => {
                let h = value_noise(seed, x as f32 / 32.0, z as f32 / 32.0) * 16.0
                    + value_noise(seed ^ 0x9E37_79B9, x as f32 / 8.0, z as f32 / 8.0) * 6.0;
                (h as i32, -4)
            }
        }
    }

    /// Chunk y-range (inclusive) this generator can put blocks in.
    pub fn chunk_y_range(&self) -> (i32, i32) {
        match *self {
            Generator::Flat { depth } => ((-depth).div_euclid(CHUNK_SIZE), 0),
            Generator::Hills { .. } => (-1, 0),
        }
    }

    /// Generates one chunk, keeping only columns inside `clip` (inclusive voxel x/z bounds).
    /// Returns `None` for an all-air chunk.
    pub fn chunk(
        &self,
        pos: ChunkPos,
        ids: TerrainBlocks,
        clip: Option<(IVec2, IVec2)>,
    ) -> Option<Chunk> {
        let origin = pos.origin();
        let mut chunk = Chunk::default();
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let (x, z) = (origin.x + lx, origin.z + lz);
                if let Some((lo, hi)) = clip
                    && (x < lo.x || z < lo.y || x > hi.x || z > hi.y)
                {
                    continue;
                }
                let (top, bottom) = self.column(x, z);
                let y0 = (bottom - origin.y).max(0);
                let y1 = (top - origin.y).min(CHUNK_SIZE - 1);
                for ly in y0..=y1 {
                    let y = origin.y + ly;
                    let b = if y == top {
                        ids.grass
                    } else if y > top - 3 {
                        ids.dirt
                    } else {
                        ids.stone
                    };
                    chunk.set(IVec3::new(lx, ly, lz), b);
                }
            }
        }
        (!chunk.is_empty()).then_some(chunk)
    }
}

/// Generates the given chunks in parallel and merges them into the world
/// (existing non-air blocks are kept).
pub fn generate_chunks(
    world: &mut World,
    generator: Generator,
    positions: &[ChunkPos],
    clip: Option<(IVec2, IVec2)>,
) {
    let ids = TerrainBlocks::from_world(world);
    let chunks: Vec<(ChunkPos, Chunk)> = positions
        .par_iter()
        .filter_map(|&p| generator.chunk(p, ids, clip).map(|c| (p, c)))
        .collect();
    for (p, c) in chunks {
        world.merge_chunk(p, c);
    }
}

/// Generates the square area `[-radius, radius)` on x and z around the origin.
pub fn generate_area(world: &mut World, generator: Generator, radius: i32) {
    let clip = Some((IVec2::splat(-radius), IVec2::splat(radius - 1)));
    let (c0, c1) = (
        (-radius).div_euclid(CHUNK_SIZE),
        (radius - 1).div_euclid(CHUNK_SIZE),
    );
    let (y0, y1) = generator.chunk_y_range();
    let mut positions = Vec::new();
    for cy in y0..=y1 {
        for cz in c0..=c1 {
            for cx in c0..=c1 {
                positions.push(ChunkPos(IVec3::new(cx, cy, cz)));
            }
        }
    }
    generate_chunks(world, generator, &positions, clip);
}

/// A flat world: `depth` layers of stone, dirt, then a grass top at y = 0.
pub fn flat(world: &mut World, radius: i32, depth: i32) {
    generate_area(world, Generator::Flat { depth }, radius);
}

/// Rolling hills from two octaves of value noise.
pub fn hills(world: &mut World, seed: u32, radius: i32) {
    generate_area(world, Generator::Hills { seed }, radius);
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

    #[test]
    fn flat_respects_radius_and_depth() {
        let mut w = World::default();
        flat(&mut w, 4, 8);
        let grass = w.registry.id("grass").unwrap();
        let stone = w.registry.id("stone").unwrap();
        assert_eq!(w.get_block(IVec3::new(-4, 0, 3)), grass);
        assert_eq!(w.get_block(IVec3::new(4, 0, 0)), BlockId::AIR);
        assert_eq!(w.get_block(IVec3::new(0, -8, 0)), stone);
        assert_eq!(w.get_block(IVec3::new(0, -9, 0)), BlockId::AIR);
    }
}
