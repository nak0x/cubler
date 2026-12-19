use criterion::{Criterion, criterion_group, criterion_main};
use cubler_voxel::{ChunkPos, World, mesh_chunk, mesh_chunk_culled, raycast, terrain};
use glam::{IVec3, Vec3};
use std::hint::black_box;

fn hills_world() -> World {
    let mut w = World::default();
    terrain::hills(&mut w, 1, 64);
    w
}

fn meshing(c: &mut Criterion) {
    let w = hills_world();
    let pos = ChunkPos(IVec3::ZERO);
    c.bench_function("mesh_chunk/greedy/hills", |b| {
        b.iter(|| black_box(mesh_chunk(&w, pos)))
    });
    c.bench_function("mesh_chunk/culled/hills", |b| {
        b.iter(|| black_box(mesh_chunk_culled(&w, pos)))
    });
}

fn generation(c: &mut Criterion) {
    c.bench_function("terrain/hills/r64 (32 chunks, parallel)", |b| {
        b.iter(|| {
            let mut w = World::default();
            terrain::hills(&mut w, 1, 64);
            black_box(w.chunk_count())
        })
    });
}

fn raycasting(c: &mut Criterion) {
    let w = hills_world();
    c.bench_function("raycast/1000 rays", |b| {
        b.iter(|| {
            let mut hits = 0;
            for i in 0..1000 {
                let a = i as f32 * 0.00628;
                let dir = Vec3::new(a.cos(), -0.3, a.sin());
                hits += raycast(&w, Vec3::new(0.5, 30.0, 0.5), dir, 128.0).is_some() as u32;
            }
            black_box(hits)
        })
    });
}

criterion_group!(benches, meshing, generation, raycasting);
criterion_main!(benches);
