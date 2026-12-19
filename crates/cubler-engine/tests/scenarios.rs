//! Runs every `scenarios/*.json` file at the repo root on a fresh headless engine.

use cubler_engine::Engine;
use cubler_engine::scenario::{Scenario, run};
use std::path::Path;

#[test]
fn all_scenarios_pass() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("scenarios directory")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no scenarios found in {}", dir.display());
    let mut failures = Vec::new();
    for path in &paths {
        let text = std::fs::read_to_string(path).unwrap();
        let scenario: Scenario =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let report = run(&mut Engine::headless(), &scenario);
        if !report.passed {
            failures.push(format!(
                "{}: {}",
                path.display(),
                report.failure.unwrap_or_default()
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "failing scenarios:\n{}",
        failures.join("\n")
    );
}

/// The same physics scenario must hold on PhysX (scenarios using built-in-only features
/// such as `step_height` are not run here).
#[cfg(feature = "physx")]
#[test]
fn box_scenario_passes_on_physx() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/box_lands_on_floor.json");
    let scenario: Scenario = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let config = cubler_engine::EngineConfig {
        physics_backend: cubler_engine::physics::PhysicsBackendKind::Physx,
        ..Default::default()
    };
    let mut engine = Engine::new(config).unwrap();
    let report = run(&mut engine, &scenario);
    assert!(report.passed, "{:?}", report.failure);
}
