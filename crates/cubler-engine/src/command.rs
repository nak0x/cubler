use cubler_core::math::{IVec3, Vec3};
use cubler_physics::{BodyHandle, BodyKind};
use cubler_render::{RenderPath, UpscaleQuality, UpscalerKind};
use serde::{Deserialize, Serialize};

/// Every operation an external driver (MCP agent, test, script) can perform.
///
/// JSON shape: `{"cmd": "set_block", "pos": [0, 4, 0], "block": "stone"}`.
/// Vectors are JSON arrays `[x, y, z]`. Blocks are referenced by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    /// Engine version, backends, tick, world size.
    Info,
    /// All registered block types and their properties.
    ListBlocks,
    GetBlock {
        pos: IVec3,
    },
    SetBlock {
        pos: IVec3,
        block: String,
    },
    /// Fill the inclusive box `[min, max]` with one block ("air" clears).
    Fill {
        min: IVec3,
        max: IVec3,
        block: String,
    },
    /// Generate terrain centred on the origin.
    Generate {
        terrain: TerrainKind,
        #[serde(default)]
        seed: u32,
        #[serde(default = "default_radius")]
        radius: i32,
    },
    /// Dump block names in the inclusive box (at most 32768 voxels) as a palette + indices.
    Region {
        min: IVec3,
        max: IVec3,
    },
    Raycast {
        origin: Vec3,
        direction: Vec3,
        #[serde(default = "default_ray")]
        max_distance: f32,
    },
    SpawnBody {
        position: Vec3,
        #[serde(default = "default_half")]
        half_extents: Vec3,
        #[serde(default)]
        kind: BodyKind,
        #[serde(default = "default_mass")]
        mass: f32,
        #[serde(default)]
        velocity: Vec3,
        /// Auto-climb ledges up to this height (1.05 climbs one voxel). 0 = off.
        #[serde(default)]
        step_height: f32,
    },
    RemoveBody {
        body: BodyHandle,
    },
    GetBody {
        body: BodyHandle,
    },
    SetVelocity {
        body: BodyHandle,
        velocity: Vec3,
    },
    ApplyImpulse {
        body: BodyHandle,
        impulse: Vec3,
    },
    ListBodies,
    /// Advance the simulation by `ticks` fixed steps.
    Step {
        #[serde(default = "default_ticks")]
        ticks: u32,
    },
    SetCamera {
        #[serde(default)]
        position: Option<Vec3>,
        #[serde(default)]
        yaw_degrees: Option<f32>,
        #[serde(default)]
        pitch_degrees: Option<f32>,
        #[serde(default)]
        fov_y_degrees: Option<f32>,
    },
    /// Renderer capabilities (RT support, available upscalers, ...).
    RenderCaps,
    /// Change render settings. Omitted fields keep their current value.
    ConfigureRender {
        #[serde(default)]
        width: Option<u32>,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default)]
        path: Option<RenderPath>,
        #[serde(default)]
        upscaler: Option<UpscalerKind>,
        #[serde(default)]
        quality: Option<UpscaleQuality>,
    },
    /// Render one frame and return its stats.
    RenderFrame,
    /// Render the world from the camera and return a PNG (CPU ray caster or the GPU backend).
    Screenshot {
        #[serde(default = "default_shot_w")]
        width: u32,
        #[serde(default = "default_shot_h")]
        height: u32,
        #[serde(default = "default_true")]
        shadows: bool,
        /// `auto` uses the GPU renderer when one is active, else the CPU ray caster.
        #[serde(default)]
        renderer: ScreenshotRenderer,
    },
    /// Keep chunks generated around the camera (`radius` in chunks, default 8).
    SetStreaming {
        enabled: bool,
        #[serde(default)]
        generator: Option<cubler_voxel::Generator>,
        #[serde(default)]
        radius: Option<i32>,
    },
    /// Save the world to `<save_dir>/<name>.cubw`.
    SaveWorld {
        name: String,
    },
    /// Replace the world with `<save_dir>/<name>.cubw`.
    LoadWorld {
        name: String,
    },
    /// Create a gameplay entity (optionally with a physics body, tags and JSON data).
    SpawnEntity(crate::entities::EntitySpec),
    DespawnEntity {
        id: u64,
    },
    GetEntity {
        id: u64,
    },
    /// Change an entity: teleport, merge data keys (null deletes), replace tags.
    UpdateEntity {
        id: u64,
        #[serde(default)]
        position: Option<Vec3>,
        #[serde(default)]
        data: Option<serde_json::Map<String, serde_json::Value>>,
        #[serde(default)]
        tags: Option<Vec<String>>,
    },
    ListEntities {
        #[serde(default)]
        tag: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenshotRenderer {
    #[default]
    Auto,
    Software,
    Gpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainKind {
    Flat,
    Hills,
}

fn default_radius() -> i32 {
    32
}
fn default_ray() -> f32 {
    128.0
}
fn default_half() -> Vec3 {
    Vec3::splat(0.5)
}
fn default_mass() -> f32 {
    1.0
}
fn default_ticks() -> u32 {
    1
}
fn default_shot_w() -> u32 {
    640
}
fn default_shot_h() -> u32 {
    360
}
fn default_true() -> bool {
    true
}
