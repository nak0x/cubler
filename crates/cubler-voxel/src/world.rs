use crate::block::{BlockId, BlockRegistry};
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos, local_of};
use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};

/// A sparse, unbounded voxel world made of [`Chunk`]s.
///
/// Every edit marks the touched chunk (and neighbours, when the edit is on a border)
/// as dirty. Consumers (mesher, renderer, physics) call [`World::take_dirty`] once per
/// frame to learn what changed instead of rescanning the world.
#[derive(Debug, Default)]
pub struct World {
    pub registry: BlockRegistry,
    chunks: FxHashMap<ChunkPos, Chunk>,
    dirty: FxHashSet<ChunkPos>,
}

impl World {
    pub fn new(registry: BlockRegistry) -> Self {
        Self {
            registry,
            ..Default::default()
        }
    }

    pub fn get_block(&self, pos: IVec3) -> BlockId {
        self.chunks
            .get(&ChunkPos::of_voxel(pos))
            .map_or(BlockId::AIR, |c| c.get(local_of(pos)))
    }

    /// Sets a block and returns the previous one.
    pub fn set_block(&mut self, pos: IVec3, block: BlockId) -> BlockId {
        let cpos = ChunkPos::of_voxel(pos);
        let local = local_of(pos);
        let old = match self.chunks.get_mut(&cpos) {
            Some(chunk) => chunk.set(local, block),
            None if block.is_air() => return BlockId::AIR,
            None => self.chunks.entry(cpos).or_default().set(local, block),
        };
        if old != block {
            self.mark_dirty(cpos, local);
        }
        old
    }

    /// Fills the inclusive box `[min, max]`. Returns the number of voxels written.
    pub fn fill(&mut self, min: IVec3, max: IVec3, block: BlockId) -> u64 {
        let (lo, hi) = (min.min(max), min.max(max));
        let mut n = 0;
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    self.set_block(IVec3::new(x, y, z), block);
                    n += 1;
                }
            }
        }
        n
    }

    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        self.chunks.get(&pos)
    }

    pub fn chunks(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)> {
        self.chunks.iter().map(|(p, c)| (*p, c))
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Returns and clears the set of chunks changed since the last call (sorted, deterministic).
    pub fn take_dirty(&mut self) -> Vec<ChunkPos> {
        let mut v: Vec<_> = self.dirty.drain().collect();
        v.sort_unstable();
        v
    }

    /// Drops chunks that became entirely air.
    pub fn prune_empty(&mut self) {
        self.chunks.retain(|_, c| !c.is_empty());
    }

    fn mark_dirty(&mut self, cpos: ChunkPos, local: IVec3) {
        self.dirty.insert(cpos);
        // Border edits change the visible faces of the neighbouring chunk too.
        for axis in 0..3 {
            let mut offset = IVec3::ZERO;
            if local[axis] == 0 {
                offset[axis] = -1;
            } else if local[axis] == CHUNK_SIZE - 1 {
                offset[axis] = 1;
            } else {
                continue;
            }
            let n = ChunkPos(cpos.0 + offset);
            if self.chunks.contains_key(&n) {
                self.dirty.insert(n);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_roundtrip_and_dirty() {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.set_block(IVec3::new(-5, 3, 40), stone);
        assert_eq!(w.get_block(IVec3::new(-5, 3, 40)), stone);
        assert_eq!(w.get_block(IVec3::new(0, 0, 0)), BlockId::AIR);
        assert_eq!(w.take_dirty().len(), 1);
        assert!(w.take_dirty().is_empty());
    }

    #[test]
    fn setting_air_in_missing_chunk_allocates_nothing() {
        let mut w = World::default();
        w.set_block(IVec3::splat(1000), BlockId::AIR);
        assert_eq!(w.chunk_count(), 0);
    }
}
