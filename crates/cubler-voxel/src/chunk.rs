use crate::block::BlockId;
use glam::IVec3;
use serde::{Deserialize, Serialize};

/// Edge length of a chunk in voxels. A power of two so world -> local conversion is a mask.
pub const CHUNK_SIZE: i32 = 32;
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;
const SHIFT: i32 = CHUNK_SIZE.trailing_zeros() as i32;
const MASK: i32 = CHUNK_SIZE - 1;

/// Chunk coordinate (world position divided by [`CHUNK_SIZE`], rounded toward -inf).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkPos(pub IVec3);

impl Ord for ChunkPos {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.to_array().cmp(&other.0.to_array())
    }
}

impl PartialOrd for ChunkPos {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl ChunkPos {
    /// Chunk that contains the given world voxel.
    pub fn of_voxel(world: IVec3) -> Self {
        ChunkPos(IVec3::new(
            world.x >> SHIFT,
            world.y >> SHIFT,
            world.z >> SHIFT,
        ))
    }

    /// World coordinate of this chunk's (0,0,0) voxel.
    pub fn origin(self) -> IVec3 {
        self.0 * CHUNK_SIZE
    }
}

/// Local coordinate of a world voxel inside its chunk.
#[inline]
pub fn local_of(world: IVec3) -> IVec3 {
    IVec3::new(world.x & MASK, world.y & MASK, world.z & MASK)
}

/// A dense 32³ block of voxels.
///
/// Layout is `x + z * S + y * S * S` (Y-major) so horizontal slices are contiguous,
/// which suits terrain generation and greedy meshing.
#[derive(Debug, Clone)]
pub struct Chunk {
    blocks: Box<[BlockId]>,
    non_air: u32,
}

impl Default for Chunk {
    fn default() -> Self {
        Self {
            blocks: vec![BlockId::AIR; CHUNK_VOLUME].into_boxed_slice(),
            non_air: 0,
        }
    }
}

impl Chunk {
    #[inline]
    pub fn index(local: IVec3) -> usize {
        debug_assert!(
            local.cmpge(IVec3::ZERO).all() && local.cmplt(IVec3::splat(CHUNK_SIZE)).all()
        );
        (local.x + local.z * CHUNK_SIZE + local.y * CHUNK_SIZE * CHUNK_SIZE) as usize
    }

    /// Inverse of [`Chunk::index`].
    #[inline]
    pub fn local_of_index(i: usize) -> IVec3 {
        let i = i as i32;
        IVec3::new(i & MASK, i >> (2 * SHIFT), (i >> SHIFT) & MASK)
    }

    #[inline]
    pub fn get(&self, local: IVec3) -> BlockId {
        self.blocks[Self::index(local)]
    }

    /// Sets a block and returns the previous one.
    #[inline]
    pub fn set(&mut self, local: IVec3, block: BlockId) -> BlockId {
        let slot = &mut self.blocks[Self::index(local)];
        let old = std::mem::replace(slot, block);
        self.non_air = self.non_air + u32::from(!block.is_air()) - u32::from(!old.is_air());
        old
    }

    pub fn is_empty(&self) -> bool {
        self.non_air == 0
    }

    pub fn non_air_count(&self) -> u32 {
        self.non_air
    }

    /// Raw block slice in [`Chunk::index`] order (for GPU upload or serialization).
    pub fn as_slice(&self) -> &[BlockId] {
        &self.blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_coordinates_map_to_correct_chunk() {
        let w = IVec3::new(-1, 0, 33);
        assert_eq!(ChunkPos::of_voxel(w).0, IVec3::new(-1, 0, 1));
        assert_eq!(local_of(w), IVec3::new(31, 0, 1));
    }

    #[test]
    fn index_roundtrip() {
        for p in [
            IVec3::ZERO,
            IVec3::new(31, 0, 5),
            IVec3::new(3, 31, 17),
            IVec3::splat(31),
        ] {
            assert_eq!(Chunk::local_of_index(Chunk::index(p)), p);
        }
    }

    #[test]
    fn tracks_non_air_count() {
        let mut c = Chunk::default();
        c.set(IVec3::ONE, BlockId(1));
        c.set(IVec3::ONE, BlockId(2));
        assert_eq!(c.non_air_count(), 1);
        c.set(IVec3::ONE, BlockId::AIR);
        assert!(c.is_empty());
    }
}
