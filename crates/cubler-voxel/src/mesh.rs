//! Chunk meshing.
//!
//! Current algorithm: per-face culling (a face is emitted only when its neighbour is not
//! opaque). Simple and correct. A greedy mesher (merging coplanar faces of the same block)
//! is the planned next step and can replace [`mesh_chunk`] without changing [`ChunkMesh`].
//!
//! The output is deliberately backend-neutral: plain arrays that a rasterizer uploads as
//! vertex/index buffers and that an RTX backend feeds into a bottom-level acceleration
//! structure (one BLAS per chunk, instanced in a TLAS).

use crate::chunk::{CHUNK_SIZE, ChunkPos};
use crate::world::World;
use glam::IVec3;
use serde::{Deserialize, Serialize};

/// Triangle mesh for one chunk, in world space.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[i8; 4]>,
    pub colors: Vec<[u8; 4]>,
    /// Per-vertex emission, so RT/GI can treat emissive blocks as area lights.
    pub emission: Vec<f32>,
    pub indices: Vec<u32>,
}

impl ChunkMesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// (normal, four corners in CCW order seen from outside).
const FACES: [(IVec3, [[i32; 3]; 4]); 6] = [
    (IVec3::X, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
    (IVec3::NEG_X, [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]]),
    (IVec3::Y, [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]]),
    (IVec3::NEG_Y, [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
    (IVec3::Z, [[1, 0, 1], [1, 1, 1], [0, 1, 1], [0, 0, 1]]),
    (IVec3::NEG_Z, [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
];

/// Builds the mesh of one chunk. Neighbour chunks are consulted at the borders so no
/// faces are emitted between two touching opaque blocks in different chunks.
pub fn mesh_chunk(world: &World, pos: ChunkPos) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    let Some(chunk) = world.chunk(pos) else {
        return mesh;
    };
    if chunk.is_empty() {
        return mesh;
    }
    let origin = pos.origin();
    let reg = &world.registry;
    for y in 0..CHUNK_SIZE {
        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let local = IVec3::new(x, y, z);
                let block = chunk.get(local);
                if block.is_air() {
                    continue;
                }
                let def = reg.get(block);
                let wpos = origin + local;
                for (normal, corners) in FACES {
                    let n = local + normal;
                    let inside =
                        n.cmpge(IVec3::ZERO).all() && n.cmplt(IVec3::splat(CHUNK_SIZE)).all();
                    let neighbour = if inside {
                        chunk.get(n)
                    } else {
                        world.get_block(wpos + normal)
                    };
                    let ndef = reg.get(neighbour);
                    // Hide the face if the neighbour is opaque, or is the same translucent block (e.g. water).
                    if ndef.opaque || (neighbour == block && !def.opaque) {
                        continue;
                    }
                    let base = mesh.positions.len() as u32;
                    for c in corners {
                        let p = wpos + IVec3::from_array(c);
                        mesh.positions.push(p.as_vec3().to_array());
                        mesh.normals
                            .push([normal.x as i8, normal.y as i8, normal.z as i8, 0]);
                        mesh.colors.push(def.color);
                        mesh.emission.push(def.emission);
                    }
                    mesh.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                }
            }
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_block_has_six_faces() {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.set_block(IVec3::ZERO, stone);
        let m = mesh_chunk(&w, ChunkPos(IVec3::ZERO));
        assert_eq!(m.triangle_count(), 12);
    }

    #[test]
    fn touching_blocks_across_chunks_hide_shared_face() {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.set_block(IVec3::new(31, 0, 0), stone);
        w.set_block(IVec3::new(32, 0, 0), stone);
        let a = mesh_chunk(&w, ChunkPos(IVec3::ZERO));
        assert_eq!(a.triangle_count(), 10);
    }
}
