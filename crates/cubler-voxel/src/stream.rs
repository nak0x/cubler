//! Chunk streaming: keep a circle of chunk columns loaded around a point (the camera or
//! player), generating new ones in parallel with a per-update budget and unloading far ones.
//!
//! Edited chunks are never thrown away: on unload they are parked in memory and restored
//! instead of regenerated when the area streams back in (and saves include them).

use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos};
use crate::terrain::{Generator, TerrainBlocks};
use crate::world::World;
use glam::{IVec2, IVec3, Vec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamReport {
    pub loaded_columns: usize,
    pub unloaded_columns: usize,
    /// Columns inside the radius still waiting for budget.
    pub pending_columns: usize,
}

#[derive(Debug)]
pub struct Streamer {
    pub generator: Generator,
    /// Load radius in chunks (columns farther than `radius + 1` are unloaded).
    pub radius: i32,
    /// Max columns generated per update, to bound frame-time spikes.
    pub columns_per_update: usize,
    loaded: FxHashSet<IVec2>,
    parked: FxHashMap<ChunkPos, Chunk>,
}

impl Streamer {
    pub fn new(generator: Generator, radius: i32) -> Self {
        Self {
            generator,
            radius: radius.max(0),
            columns_per_update: 16,
            loaded: Default::default(),
            parked: Default::default(),
        }
    }

    pub fn loaded_columns(&self) -> usize {
        self.loaded.len()
    }

    /// Edited chunks currently unloaded (kept in memory).
    pub fn parked(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)> {
        self.parked.iter().map(|(p, c)| (*p, c))
    }

    /// Forgets loaded/parked state (after the world was replaced, e.g. by a load).
    pub fn reset(&mut self) {
        self.loaded.clear();
        self.parked.clear();
    }

    pub fn update(&mut self, world: &mut World, center: Vec3) -> StreamReport {
        let c = IVec2::new(
            (center.x.floor() as i32).div_euclid(CHUNK_SIZE),
            (center.z.floor() as i32).div_euclid(CHUNK_SIZE),
        );
        let r = self.radius;
        let dist2 = |col: IVec2| (col - c).length_squared();

        // Unload far columns.
        let far: FxHashSet<IVec2> = self
            .loaded
            .iter()
            .copied()
            .filter(|&col| dist2(col) > (r + 1) * (r + 1))
            .collect();
        if !far.is_empty() {
            let doomed: Vec<ChunkPos> = world
                .chunks()
                .map(|(p, _)| p)
                .filter(|p| far.contains(&IVec2::new(p.0.x, p.0.z)))
                .collect();
            for p in doomed {
                let modified = world.is_modified(p);
                if let Some(chunk) = world.remove_chunk(p)
                    && modified
                {
                    self.parked.insert(p, chunk);
                }
            }
            self.loaded.retain(|col| !far.contains(col));
        }

        // Load missing columns, nearest first.
        let mut wanted: Vec<IVec2> = Vec::new();
        for z in -r..=r {
            for x in -r..=r {
                let col = c + IVec2::new(x, z);
                if dist2(col) <= r * r && !self.loaded.contains(&col) {
                    wanted.push(col);
                }
            }
        }
        wanted.sort_by_key(|&col| (dist2(col), col.x, col.y));
        let take = wanted.len().min(self.columns_per_update);
        let batch = &wanted[..take];

        let (y0, y1) = self.generator.chunk_y_range();
        let ids = TerrainBlocks::from_world(world);
        let generator = self.generator;
        let positions: Vec<ChunkPos> = batch
            .iter()
            .flat_map(|col| (y0..=y1).map(move |y| ChunkPos(IVec3::new(col.x, y, col.y))))
            // Never regenerate over chunks that already exist (e.g. loaded from a save).
            .filter(|p| world.chunk(*p).is_none())
            .collect();
        let generated: Vec<(ChunkPos, Chunk)> = positions
            .par_iter()
            .filter(|p| !self.parked.contains_key(p))
            .filter_map(|&p| generator.chunk(p, ids, None).map(|ch| (p, ch)))
            .collect();
        for (p, ch) in generated {
            world.merge_chunk(p, ch);
        }
        // Restore parked (edited) chunks of these columns, whatever their height.
        let cols: FxHashSet<IVec2> = batch.iter().copied().collect();
        let restore: Vec<ChunkPos> = self
            .parked
            .keys()
            .copied()
            .filter(|p| cols.contains(&IVec2::new(p.0.x, p.0.z)))
            .collect();
        for p in restore {
            let ch = self.parked.remove(&p).expect("listed");
            world.insert_chunk(p, ch);
            world.mark_modified(p);
        }
        self.loaded.extend(batch.iter().copied());

        StreamReport {
            loaded_columns: take,
            unloaded_columns: far.len(),
            pending_columns: wanted.len() - take,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_in_and_out_and_keeps_edits() {
        let mut w = World::default();
        let mut s = Streamer::new(Generator::Flat { depth: 4 }, 2);
        s.columns_per_update = 100;
        let rep = s.update(&mut w, Vec3::ZERO);
        assert_eq!(rep.pending_columns, 0);
        assert_eq!(s.loaded_columns(), 13); // lattice points within radius 2
        let glass = w.registry.id("glass").unwrap();
        w.set_block(IVec3::new(5, 40, 5), glass); // edit above the generated range

        // Move far away: everything unloads, the edit is parked.
        s.update(&mut w, Vec3::new(10_000.0, 0.0, 0.0));
        assert_eq!(w.get_block(IVec3::new(5, 40, 5)), crate::BlockId::AIR);
        assert_eq!(s.parked().count(), 1);

        // Come back: the edit is restored.
        s.update(&mut w, Vec3::ZERO);
        assert_eq!(w.get_block(IVec3::new(5, 40, 5)), glass);
        assert_eq!(s.parked().count(), 0);
    }

    #[test]
    fn respects_budget() {
        let mut w = World::default();
        let mut s = Streamer::new(Generator::Hills { seed: 1 }, 4);
        s.columns_per_update = 5;
        let rep = s.update(&mut w, Vec3::ZERO);
        assert_eq!(rep.loaded_columns, 5);
        assert!(rep.pending_columns > 0);
    }
}
