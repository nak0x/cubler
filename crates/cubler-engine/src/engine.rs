use crate::command::{Command, TerrainKind};
use cubler_core::{
    Error, FixedTimestep, Result,
    math::{IVec3, Mat4, UVec2},
};
use cubler_physics::{BodyDesc, PhysicsBackend, PhysicsBackendKind, PhysicsSettings};
use cubler_render::{
    Camera, FrameInputs, RenderBackend, RenderBackendKind, RenderSettings, upscale,
};
use cubler_voxel::{BlockId, BlockRegistry, World, mesh_chunk, raycast, terrain};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Engine construction parameters. Serializable so agents/tests can describe setups as data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub tick_hz: f32,
    pub physics_backend: PhysicsBackendKind,
    pub physics: PhysicsSettings,
    pub render_backend: RenderBackendKind,
    pub render: RenderSettings,
    /// Upper bound on voxels touched by a single command (protects against runaway agents).
    pub max_voxels_per_command: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            tick_hz: 60.0,
            physics_backend: PhysicsBackendKind::Builtin,
            physics: PhysicsSettings::default(),
            render_backend: RenderBackendKind::Null,
            render: RenderSettings::default(),
            max_voxels_per_command: 2_000_000,
        }
    }
}

pub struct Engine {
    pub world: World,
    pub physics: Box<dyn PhysicsBackend>,
    pub renderer: Box<dyn RenderBackend>,
    pub camera: Camera,
    pub entities: crate::entities::Entities,
    config: EngineConfig,
    clock: FixedTimestep,
    tick: u64,
    frame: u64,
    prev_view_proj: Mat4,
    reset_history: bool,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("physics", &self.physics.name())
            .field("renderer", &self.renderer.caps().backend)
            .field("tick", &self.tick)
            .field("chunks", &self.world.chunk_count())
            .finish_non_exhaustive()
    }
}

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let physics = cubler_physics::create_backend(config.physics_backend, config.physics)?;
        let mut renderer = cubler_render::create_backend(config.render_backend)?;
        renderer.configure(config.render)?;
        Ok(Self {
            world: World::new(BlockRegistry::default()),
            physics,
            renderer,
            camera: Camera::default(),
            entities: Default::default(),
            clock: FixedTimestep::new(config.tick_hz),
            config,
            tick: 0,
            frame: 0,
            prev_view_proj: Mat4::IDENTITY,
            reset_history: true,
        })
    }

    /// Headless engine with default settings. What tests and the MCP server use.
    pub fn headless() -> Self {
        Self::new(EngineConfig::default()).expect("default headless config is always valid")
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Real-time driver: feed wall-clock seconds since the last call. Runs as many fixed
    /// ticks as are due, then renders one frame.
    pub fn update(&mut self, elapsed_seconds: f32) -> Result<cubler_render::FrameStats> {
        let ticks = self.clock.advance(elapsed_seconds);
        self.step(ticks);
        self.render_frame()
    }

    /// Advances the simulation by exactly `ticks` fixed steps (deterministic).
    pub fn step(&mut self, ticks: u32) {
        let dt = self.clock.dt();
        for _ in 0..ticks {
            self.flush_world_changes();
            self.physics.step(&self.world, dt);
            self.entities.sync_from_physics(self.physics.as_ref());
            self.tick += 1;
        }
    }

    pub fn render_frame(&mut self) -> Result<cubler_render::FrameStats> {
        self.flush_world_changes();
        let s = self.renderer.settings();
        let render_res = upscale::render_resolution(s.output_resolution, s.upscaler, s.quality);
        let aspect = s.output_resolution.x as f32 / s.output_resolution.y.max(1) as f32;
        let jitter = if s.upscaler == cubler_render::UpscalerKind::None {
            Default::default()
        } else {
            upscale::jitter(self.frame, render_res, s.output_resolution)
        };
        let frame = FrameInputs {
            frame_index: self.frame,
            camera: self.camera,
            prev_view_proj: self.prev_view_proj,
            jitter,
            render_resolution: render_res,
            alpha: self.clock.alpha(),
            reset_history: std::mem::take(&mut self.reset_history),
        };
        let stats = self.renderer.render(&frame)?;
        self.prev_view_proj = self.camera.view_proj(aspect);
        self.frame += 1;
        Ok(stats)
    }

    /// Pushes world edits to the renderer (re-mesh) and physics (collision update).
    fn flush_world_changes(&mut self) {
        let dirty = self.world.take_dirty();
        if dirty.is_empty() {
            return;
        }
        for &pos in &dirty {
            let mesh = mesh_chunk(&self.world, pos);
            self.renderer.upload_chunk(pos, &mesh);
        }
        self.physics.sync_voxels(&self.world, &dirty);
    }

    fn block_id(&self, name: &str) -> Result<BlockId> {
        self.world.registry.id(name).ok_or_else(|| {
            let known: Vec<_> = self
                .world
                .registry
                .iter()
                .map(|(_, d)| d.name.as_str())
                .collect();
            Error::NotFound(format!("block '{name}' (known: {})", known.join(", ")))
        })
    }

    fn check_volume(&self, min: IVec3, max: IVec3, limit: u64) -> Result<u64> {
        let size = (max - min).abs() + IVec3::ONE;
        let volume = size.x as u64 * size.y as u64 * size.z as u64;
        if volume > limit {
            return Err(Error::LimitExceeded(format!(
                "{volume} voxels requested, limit is {limit}"
            )));
        }
        Ok(volume)
    }

    /// Executes one command and returns a JSON result. This is the engine's whole public
    /// control surface; keep results small, stable and self-describing.
    pub fn execute(&mut self, cmd: Command) -> Result<Value> {
        Ok(match cmd {
            Command::Info => json!({
                "engine": "cubler",
                "version": env!("CARGO_PKG_VERSION"),
                "tick": self.tick,
                "tick_hz": self.config.tick_hz,
                "frame": self.frame,
                "physics_backend": self.physics.name(),
                "render_backend": self.renderer.caps().backend,
                "chunks": self.world.chunk_count(),
                "bodies": self.physics.bodies().len(),
                "entities": self.entities.len(),
                "chunk_size": cubler_voxel::CHUNK_SIZE,
            }),
            Command::ListBlocks => json!(
                self.world
                    .registry
                    .iter()
                    .map(|(id, d)| json!({
                        "id": id.0, "name": d.name, "solid": d.solid, "opaque": d.opaque,
                        "color": d.color, "emission": d.emission, "roughness": d.roughness,
                    }))
                    .collect::<Vec<_>>()
            ),
            Command::GetBlock { pos } => {
                let b = self.world.get_block(pos);
                json!({ "pos": pos, "block": self.world.registry.get(b).name })
            }
            Command::SetBlock { pos, block } => {
                let id = self.block_id(&block)?;
                let old = self.world.set_block(pos, id);
                json!({ "pos": pos, "previous": self.world.registry.get(old).name })
            }
            Command::Fill { min, max, block } => {
                let id = self.block_id(&block)?;
                self.check_volume(min, max, self.config.max_voxels_per_command)?;
                json!({ "voxels": self.world.fill(min, max, id) })
            }
            Command::Generate {
                terrain: kind,
                seed,
                radius,
            } => {
                if !(1..=256).contains(&radius) {
                    return Err(Error::InvalidArgument("radius must be in 1..=256".into()));
                }
                match kind {
                    TerrainKind::Flat => terrain::flat(&mut self.world, radius, 8),
                    TerrainKind::Hills => terrain::hills(&mut self.world, seed, radius),
                }
                json!({ "chunks": self.world.chunk_count() })
            }
            Command::Region { min, max } => {
                let (lo, hi) = (min.min(max), min.max(max));
                self.check_volume(lo, hi, 32_768)?;
                let mut palette: Vec<String> = Vec::new();
                let mut lookup = std::collections::HashMap::new();
                let mut data = Vec::new();
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        for x in lo.x..=hi.x {
                            let b = self.world.get_block(IVec3::new(x, y, z));
                            let idx = *lookup.entry(b).or_insert_with(|| {
                                palette.push(self.world.registry.get(b).name.clone());
                                palette.len() - 1
                            });
                            data.push(idx);
                        }
                    }
                }
                json!({
                    "min": lo, "max": hi, "order": "x fastest, then z, then y",
                    "palette": palette, "data": data,
                })
            }
            Command::Raycast {
                origin,
                direction,
                max_distance,
            } => match raycast(&self.world, origin, direction, max_distance) {
                Some(hit) => json!({
                    "hit": true, "voxel": hit.voxel, "normal": hit.normal,
                    "distance": hit.distance, "block": self.world.registry.get(hit.block).name,
                }),
                None => json!({ "hit": false }),
            },
            Command::SpawnBody {
                position,
                half_extents,
                kind,
                mass,
                velocity,
                step_height,
            } => {
                if half_extents.min_element() <= 0.0 {
                    return Err(Error::InvalidArgument(
                        "half_extents must be positive".into(),
                    ));
                }
                let h = self.physics.add_body(BodyDesc {
                    position,
                    half_extents,
                    kind,
                    mass,
                    velocity,
                    step_height,
                });
                json!({ "body": h })
            }
            Command::RemoveBody { body } => json!({ "removed": self.physics.remove_body(body) }),
            Command::GetBody { body } => {
                let s = self
                    .physics
                    .body(body)
                    .ok_or_else(|| Error::NotFound(format!("body {body:?}")))?;
                json!({ "body": body, "state": s })
            }
            Command::SetVelocity { body, velocity } => {
                self.physics.set_velocity(body, velocity)?;
                json!({ "ok": true })
            }
            Command::ApplyImpulse { body, impulse } => {
                self.physics.apply_impulse(body, impulse)?;
                json!({ "ok": true })
            }
            Command::ListBodies => json!(
                self.physics
                    .bodies()
                    .into_iter()
                    .map(|(h, s)| json!({ "body": h, "state": s }))
                    .collect::<Vec<_>>()
            ),
            Command::Step { ticks } => {
                if ticks > 60 * 60 * 10 {
                    return Err(Error::LimitExceeded(
                        "at most 36000 ticks per step command".into(),
                    ));
                }
                self.step(ticks);
                json!({ "tick": self.tick, "simulated_seconds": ticks as f32 * self.clock.dt() })
            }
            Command::SetCamera {
                position,
                yaw_degrees,
                pitch_degrees,
                fov_y_degrees,
            } => {
                let prev = self.camera;
                if let Some(p) = position {
                    self.camera.position = p;
                }
                if let Some(y) = yaw_degrees {
                    self.camera.yaw = y.to_radians();
                }
                if let Some(p) = pitch_degrees {
                    self.camera.pitch = p.clamp(-89.9, 89.9).to_radians();
                }
                if let Some(f) = fov_y_degrees {
                    self.camera.fov_y = f.clamp(10.0, 150.0).to_radians();
                }
                // Big jumps invalidate temporal history (DLSS/TAA would ghost otherwise).
                if prev.position.distance(self.camera.position) > 8.0 {
                    self.reset_history = true;
                }
                json!({ "camera": self.camera, "forward": self.camera.forward() })
            }
            Command::RenderCaps => json!(self.renderer.caps()),
            Command::ConfigureRender {
                width,
                height,
                path,
                upscaler,
                quality,
            } => {
                let mut s = self.renderer.settings();
                let res = s.output_resolution;
                s.output_resolution = UVec2::new(width.unwrap_or(res.x), height.unwrap_or(res.y));
                s.path = path.unwrap_or(s.path);
                s.upscaler = upscaler.unwrap_or(s.upscaler);
                s.quality = quality.unwrap_or(s.quality);
                self.renderer.configure(s)?;
                self.reset_history = true;
                let render_res =
                    upscale::render_resolution(s.output_resolution, s.upscaler, s.quality);
                json!({ "settings": s, "render_resolution": render_res })
            }
            Command::RenderFrame => json!(self.render_frame()?),
            Command::SpawnEntity(spec) => {
                let id = self.entities.spawn(spec, self.physics.as_mut());
                self.entities.describe(id, self.physics.as_ref())?
            }
            Command::DespawnEntity { id } => {
                self.entities.despawn(id, self.physics.as_mut())?;
                json!({ "despawned": id })
            }
            Command::GetEntity { id } => self.entities.describe(id, self.physics.as_ref())?,
            Command::UpdateEntity {
                id,
                position,
                data,
                tags,
            } => self
                .entities
                .update(id, position, data, tags, self.physics.as_mut())?,
            Command::ListEntities { tag } => {
                json!(self.entities.list(tag.as_deref(), self.physics.as_ref()))
            }
        })
    }

    /// Convenience for tests: parse JSON into a [`Command`] and execute it.
    pub fn execute_json(&mut self, cmd: Value) -> Result<Value> {
        let cmd: Command =
            serde_json::from_value(cmd).map_err(|e| Error::InvalidArgument(e.to_string()))?;
        self.execute(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_world_and_render() {
        let mut e = Engine::headless();
        e.execute_json(
            json!({"cmd": "fill", "min": [0, 0, 0], "max": [3, 0, 3], "block": "stone"}),
        )
        .unwrap();
        let stats = e.execute(Command::RenderFrame).unwrap();
        assert_eq!(stats["chunks_drawn"], 1);
        // 4x4 slab: the greedy mesher merges it into 6 quads = 12 triangles.
        assert_eq!(stats["triangles"], 12);
    }

    #[test]
    fn body_falls_onto_generated_terrain() {
        let mut e = Engine::headless();
        e.execute_json(json!({"cmd": "generate", "terrain": "flat", "radius": 8}))
            .unwrap();
        let r = e
            .execute_json(json!({"cmd": "spawn_body", "position": [0.5, 10.0, 0.5]}))
            .unwrap();
        let body = r["body"].clone();
        e.execute_json(json!({"cmd": "step", "ticks": 240}))
            .unwrap();
        let s = e
            .execute_json(json!({"cmd": "get_body", "body": body}))
            .unwrap();
        assert_eq!(s["state"]["on_ground"], true);
    }

    #[test]
    fn entity_with_body_follows_physics_and_keeps_data() {
        let mut e = Engine::headless();
        e.execute_json(json!({"cmd": "generate", "terrain": "flat", "radius": 8}))
            .unwrap();
        let ent = e
            .execute_json(
                json!({"cmd": "spawn_entity", "name": "crate", "position": [0.5, 6.0, 0.5],
                "body": {"position": [0, 0, 0], "half_extents": [0.5, 0.5, 0.5]},
                "tags": ["loot"], "data": {"hp": 10}}),
            )
            .unwrap();
        let id = ent["id"].as_u64().unwrap();
        e.execute_json(json!({"cmd": "step", "ticks": 180}))
            .unwrap();
        let got = e
            .execute_json(json!({"cmd": "get_entity", "id": id}))
            .unwrap();
        assert!(
            (got["position"][1].as_f64().unwrap() - 1.5).abs() < 0.05,
            "{got}"
        );
        e.execute_json(json!({"cmd": "update_entity", "id": id, "data": {"hp": 7, "open": true}}))
            .unwrap();
        let listed = e
            .execute_json(json!({"cmd": "list_entities", "tag": "loot"}))
            .unwrap();
        assert_eq!(listed[0]["data"], json!({"hp": 7, "open": true}));
        e.execute_json(json!({"cmd": "despawn_entity", "id": id}))
            .unwrap();
        assert_eq!(e.execute(Command::ListBodies).unwrap(), json!([]));
    }

    #[test]
    fn unknown_block_error_lists_alternatives() {
        let mut e = Engine::headless();
        let err = e
            .execute_json(json!({"cmd": "set_block", "pos": [0, 0, 0], "block": "lava"}))
            .unwrap_err();
        assert!(err.to_string().contains("stone"));
    }

    #[test]
    fn dlss_on_null_backend_fails_clearly() {
        let mut e = Engine::headless();
        let err = e
            .execute_json(json!({"cmd": "configure_render", "upscaler": "dlss"}))
            .unwrap_err();
        assert!(err.to_string().contains("not supported"));
    }
}
