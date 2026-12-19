//! Headless sandbox: builds a small world, drops a few boxes and runs the real-time loop.
//!
//! `cargo run --release --example sandbox`

use cubler::prelude::*;
use std::time::Instant;

fn main() -> Result<()> {
    let mut engine = Engine::headless();
    engine.execute(Command::Generate {
        terrain: TerrainKind::Hills,
        seed: 42,
        radius: 64,
    })?;

    for i in 0..10 {
        let x = i as f32 * 2.0 - 10.0;
        engine.physics.add_body(BodyDesc::dynamic_box(
            Vec3::new(x, 40.0, 0.5),
            Vec3::splat(0.45),
        ));
    }

    let start = Instant::now();
    let mut last = Instant::now();
    let mut stats = None;
    while start.elapsed().as_secs_f32() < 3.0 {
        let now = Instant::now();
        stats = Some(engine.update((now - last).as_secs_f32())?);
        last = now;
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let grounded = engine
        .physics
        .bodies()
        .iter()
        .filter(|(_, s)| s.on_ground)
        .count();
    println!("ticks: {}  grounded bodies: {grounded}/10", engine.tick());
    println!("last frame: {:?}", stats.expect("at least one frame"));
    Ok(())
}
