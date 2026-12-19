use criterion::{Criterion, criterion_group, criterion_main};
use cubler_physics::{BodyDesc, PhysicsBackend, PhysicsSettings, builtin::BuiltinPhysics};
use cubler_voxel::{World, terrain};
use glam::Vec3;
use std::hint::black_box;

fn step_bodies(c: &mut Criterion) {
    let mut world = World::default();
    terrain::flat(&mut world, 64, 4);
    for n in [100, 1000] {
        c.bench_function(&format!("builtin/step/{n} bodies"), |b| {
            let mut p = BuiltinPhysics::new(PhysicsSettings::default());
            for i in 0..n {
                let (x, z) = ((i % 32) as f32 * 1.5 - 24.0, (i / 32) as f32 * 1.5 - 24.0);
                p.add_body(BodyDesc::dynamic_box(
                    Vec3::new(x, 2.0 + (i % 7) as f32, z),
                    Vec3::splat(0.4),
                ));
            }
            b.iter(|| {
                p.step(&world, 1.0 / 60.0);
                black_box(p.bodies().len())
            })
        });
    }
}

criterion_group!(benches, step_bodies);
criterion_main!(benches);
