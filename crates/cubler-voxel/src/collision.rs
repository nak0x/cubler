//! Collision geometry for physics engines: solid voxels merged into a few boxes.
//!
//! A greedy 3D merge (grow along x, then z, then y) turns a terrain chunk's thousands of
//! solid voxels into tens to hundreds of boxes, which full solvers such as PhysX simulate
//! far more cheaply than triangle meshes and without a cooking step.

use crate::block::BlockRegistry;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk};
use glam::IVec3;

/// Inclusive local-coordinate box `[min, max]` inside a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelBox {
    pub min: IVec3,
    pub max: IVec3,
}

/// Covers every solid voxel of `chunk` exactly once with axis-aligned boxes.
pub fn solid_boxes(chunk: &Chunk, registry: &BlockRegistry) -> Vec<VoxelBox> {
    let solid_ids: Vec<bool> = registry.iter().map(|(_, d)| d.solid).collect();
    let mut todo: Vec<bool> = chunk
        .as_slice()
        .iter()
        .map(|b| solid_ids.get(b.0 as usize).copied().unwrap_or(false))
        .collect();
    debug_assert_eq!(todo.len(), CHUNK_VOLUME);
    let idx = |p: IVec3| Chunk::index(p);
    let s = CHUNK_SIZE;
    let mut boxes = Vec::new();
    for y in 0..s {
        for z in 0..s {
            for x in 0..s {
                let start = IVec3::new(x, y, z);
                if !todo[idx(start)] {
                    continue;
                }
                let mut max = start;
                while max.x + 1 < s && todo[idx(IVec3::new(max.x + 1, y, z))] {
                    max.x += 1;
                }
                let row_free = |zz: i32, yy: i32, todo: &[bool]| {
                    (x..=max.x).all(|xx| todo[idx(IVec3::new(xx, yy, zz))])
                };
                while max.z + 1 < s && row_free(max.z + 1, y, &todo) {
                    max.z += 1;
                }
                while max.y + 1 < s && (z..=max.z).all(|zz| row_free(zz, max.y + 1, &todo)) {
                    max.y += 1;
                }
                for yy in y..=max.y {
                    for zz in z..=max.z {
                        for xx in x..=max.x {
                            todo[idx(IVec3::new(xx, yy, zz))] = false;
                        }
                    }
                }
                boxes.push(VoxelBox { min: start, max });
            }
        }
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkPos, World};

    #[test]
    fn boxes_cover_solids_exactly_once() {
        let mut w = World::default();
        crate::terrain::hills(&mut w, 5, 32);
        let water = w.registry.id("water").unwrap();
        w.fill(IVec3::new(-5, 10, -5), IVec3::new(5, 12, 5), water); // not solid
        for (pos, chunk) in w.chunks().collect::<Vec<_>>() {
            let boxes = solid_boxes(chunk, &w.registry);
            let mut count = vec![0u8; CHUNK_VOLUME];
            for b in &boxes {
                for y in b.min.y..=b.max.y {
                    for z in b.min.z..=b.max.z {
                        for x in b.min.x..=b.max.x {
                            count[Chunk::index(IVec3::new(x, y, z))] += 1;
                        }
                    }
                }
            }
            for (i, &c) in count.iter().enumerate() {
                let solid = w.registry.get(chunk.as_slice()[i]).solid;
                assert_eq!(c, u8::from(solid), "chunk {pos:?} voxel {i}");
            }
            if pos == ChunkPos(IVec3::new(0, -1, 0)) {
                assert!(
                    boxes.len() < 64,
                    "solid underground chunk merges well: {}",
                    boxes.len()
                );
            }
        }
    }
}
