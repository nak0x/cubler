//! Chunk meshing.
//!
//! [`mesh_chunk`] is a greedy mesher: for each of the six face directions it sweeps the
//! chunk slice by slice, builds a 32x32 mask of visible faces, and merges runs of identical
//! faces into the largest rectangles it can. Flat terrain collapses from thousands of quads
//! to a handful, which cuts vertex memory, draw cost and BLAS build time for ray tracing.
//!
//! [`mesh_chunk_culled`] is the simple one-quad-per-visible-face reference mesher, kept
//! for tests (both must cover exactly the same surface area).
//!
//! The output is deliberately backend-neutral: plain arrays that a rasterizer uploads as
//! vertex/index buffers and that an RTX backend feeds into a bottom-level acceleration
//! structure (one BLAS per chunk, instanced in a TLAS). Triangles are wound
//! counter-clockwise when seen from outside the solid.

use crate::block::BlockId;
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

/// Whether the face of `block` toward `neighbour` is visible.
#[inline]
fn face_visible(reg: &crate::BlockRegistry, block: BlockId, neighbour: BlockId) -> bool {
    if block.is_air() {
        return false;
    }
    let ndef = reg.get(neighbour);
    // Hidden behind opaque blocks, and between two identical translucent blocks (water).
    !(ndef.opaque || (neighbour == block && !reg.get(block).opaque))
}

/// Greedy mesher. See the module docs.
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
    let size = CHUNK_SIZE;
    let at = |p: IVec3| -> BlockId {
        if p.cmpge(IVec3::ZERO).all() && p.cmplt(IVec3::splat(size)).all() {
            chunk.get(p)
        } else {
            world.get_block(origin + p)
        }
    };
    let mut mask = vec![BlockId::AIR; (size * size) as usize];
    for d in 0..3usize {
        let (u, v) = ((d + 1) % 3, (d + 2) % 3);
        for sign in [1i32, -1] {
            let mut normal = IVec3::ZERO;
            normal[d] = sign;
            for slice in 0..size {
                // 1. Build the visibility mask for this slice.
                for j in 0..size {
                    for i in 0..size {
                        let mut p = IVec3::ZERO;
                        p[d] = slice;
                        p[u] = i;
                        p[v] = j;
                        let b = chunk.get(p);
                        mask[(i + j * size) as usize] = if face_visible(reg, b, at(p + normal)) {
                            b
                        } else {
                            BlockId::AIR
                        };
                    }
                }
                // 2. Greedily merge equal faces into rectangles.
                for j in 0..size {
                    let mut i = 0;
                    while i < size {
                        let b = mask[(i + j * size) as usize];
                        if b.is_air() {
                            i += 1;
                            continue;
                        }
                        let mut w = 1;
                        while i + w < size && mask[(i + w + j * size) as usize] == b {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow: while j + h < size {
                            for k in 0..w {
                                if mask[(i + k + (j + h) * size) as usize] != b {
                                    break 'grow;
                                }
                            }
                            h += 1;
                        }
                        for jj in 0..h {
                            for ii in 0..w {
                                mask[(i + ii + (j + jj) * size) as usize] = BlockId::AIR;
                            }
                        }
                        let mut base = IVec3::ZERO;
                        base[d] = slice + i32::from(sign > 0);
                        base[u] = i;
                        base[v] = j;
                        let (mut du, mut dv) = (IVec3::ZERO, IVec3::ZERO);
                        du[u] = w;
                        dv[v] = h;
                        let quad = if sign > 0 {
                            [base, base + du, base + du + dv, base + dv]
                        } else {
                            [base, base + dv, base + du + dv, base + du]
                        };
                        push_quad(&mut mesh, origin, quad, normal, reg.get(b));
                        i += w;
                    }
                }
            }
        }
    }
    mesh
}

fn push_quad(
    mesh: &mut ChunkMesh,
    origin: IVec3,
    quad: [IVec3; 4],
    normal: IVec3,
    def: &crate::BlockDef,
) {
    let first = mesh.positions.len() as u32;
    for c in quad {
        mesh.positions.push((origin + c).as_vec3().to_array());
        mesh.normals
            .push([normal.x as i8, normal.y as i8, normal.z as i8, 0]);
        mesh.colors.push(def.color);
        mesh.emission.push(def.emission);
    }
    mesh.indices
        .extend_from_slice(&[first, first + 1, first + 2, first, first + 2, first + 3]);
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

/// Reference mesher: one quad per visible face. Slow but obviously correct.
pub fn mesh_chunk_culled(world: &World, pos: ChunkPos) -> ChunkMesh {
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
        let a = mesh_chunk_culled(&w, ChunkPos(IVec3::ZERO));
        assert_eq!(a.triangle_count(), 10);
        let g = mesh_chunk(&w, ChunkPos(IVec3::ZERO));
        assert_eq!(g.triangle_count(), 10);
    }

    #[test]
    fn greedy_merges_flat_slab_into_six_quads() {
        let mut w = World::default();
        let stone = w.registry.id("stone").unwrap();
        w.fill(IVec3::ZERO, IVec3::new(31, 0, 31), stone);
        assert_eq!(mesh_chunk(&w, ChunkPos(IVec3::ZERO)).triangle_count(), 12);
    }

    /// Sum of triangle areas grouped by normal: greedy and culled must cover the same surface.
    fn area_by_normal(m: &ChunkMesh) -> std::collections::BTreeMap<[i8; 4], f32> {
        let mut out = std::collections::BTreeMap::new();
        for t in m.indices.chunks(3) {
            let p = |i: u32| glam::Vec3::from_array(m.positions[i as usize]);
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            let cross = (b - a).cross(c - a);
            let n = m.normals[t[0] as usize];
            // Winding must agree with the stored normal (CCW from outside).
            let nv = glam::Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32);
            assert!(cross.dot(nv) > 0.0, "triangle wound the wrong way");
            *out.entry(n).or_insert(0.0) += cross.length() * 0.5;
        }
        out
    }

    #[test]
    fn greedy_covers_same_surface_as_culled_on_terrain() {
        let mut w = World::default();
        crate::terrain::hills(&mut w, 3, 40);
        let water = w.registry.id("water").unwrap();
        w.fill(IVec3::new(-10, 5, -10), IVec3::new(10, 7, 10), water);
        for pos in [ChunkPos(IVec3::ZERO), ChunkPos(IVec3::new(-1, 0, -1))] {
            let g = mesh_chunk(&w, pos);
            let c = mesh_chunk_culled(&w, pos);
            assert!(g.triangle_count() < c.triangle_count());
            assert_eq!(area_by_normal(&g), area_by_normal(&c));
        }
    }
}
