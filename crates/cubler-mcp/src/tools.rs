//! The MCP tool table. One row per tool; the name must equal a `Command` `cmd` tag
//! (except `run_commands`, which batches commands). `example` is used by tests to make
//! sure every tool stays executable, and doubles as documentation for agents.

use serde_json::{Value, json};

#[derive(Debug)]
pub struct Tool {
    pub name: &'static str,
    pub description: &'static str,
    pub schema: fn() -> Value,
    pub example: fn() -> Value,
    pub read_only: bool,
}

fn ivec3(desc: &str) -> Value {
    json!({ "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3, "description": desc })
}
fn vec3(desc: &str) -> Value {
    json!({ "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": desc })
}
fn body() -> Value {
    json!({ "type": "object", "description": "Body handle as returned by spawn_body",
            "properties": { "index": { "type": "integer" }, "generation": { "type": "integer" } },
            "required": ["index", "generation"] })
}
fn obj(props: Value, required: &[&str]) -> Value {
    json!({ "type": "object", "properties": props, "required": required, "additionalProperties": false })
}
fn empty() -> Value {
    obj(json!({}), &[])
}

pub const TOOLS: &[Tool] = &[
    Tool {
        name: "info",
        description: "Engine status: version, backends, tick, chunk and body counts.",
        schema: empty,
        example: || json!({}),
        read_only: true,
    },
    Tool {
        name: "list_blocks",
        description: "List block types with their physical and material properties.",
        schema: empty,
        example: || json!({}),
        read_only: true,
    },
    Tool {
        name: "generate",
        description: "Generate deterministic terrain around the origin (y=0 is ground level for 'flat').",
        schema: || {
            obj(
                json!({
                    "terrain": { "type": "string", "enum": ["flat", "hills"] },
                    "seed": { "type": "integer", "minimum": 0 },
                    "radius": { "type": "integer", "minimum": 1, "maximum": 256, "description": "Half width in voxels (default 32)" },
                }),
                &["terrain"],
            )
        },
        example: || json!({ "terrain": "hills", "seed": 1, "radius": 16 }),
        read_only: false,
    },
    Tool {
        name: "get_block",
        description: "Get the block name at a voxel position.",
        schema: || obj(json!({ "pos": ivec3("Voxel [x, y, z]") }), &["pos"]),
        example: || json!({ "pos": [0, 0, 0] }),
        read_only: true,
    },
    Tool {
        name: "set_block",
        description: "Set one voxel. Returns the previous block.",
        schema: || {
            obj(
                json!({ "pos": ivec3("Voxel [x, y, z]"), "block": { "type": "string", "description": "Block name, e.g. 'stone' or 'air'" } }),
                &["pos", "block"],
            )
        },
        example: || json!({ "pos": [0, 30, 0], "block": "glowstone" }),
        read_only: false,
    },
    Tool {
        name: "fill",
        description: "Fill an inclusive box with one block ('air' clears it).",
        schema: || {
            obj(
                json!({ "min": ivec3("Corner"), "max": ivec3("Opposite corner (inclusive)"), "block": { "type": "string" } }),
                &["min", "max", "block"],
            )
        },
        example: || json!({ "min": [-2, 20, -2], "max": [2, 20, 2], "block": "glass" }),
        read_only: false,
    },
    Tool {
        name: "region",
        description: "Read blocks in an inclusive box (max 32768 voxels). Returns a name palette and a flat index array (x fastest, then z, then y).",
        schema: || {
            obj(
                json!({ "min": ivec3("Corner"), "max": ivec3("Opposite corner (inclusive)") }),
                &["min", "max"],
            )
        },
        example: || json!({ "min": [-2, 0, -2], "max": [2, 2, 2] }),
        read_only: true,
    },
    Tool {
        name: "raycast",
        description: "Cast a ray against solid blocks. Returns hit voxel, face normal (voxel+normal is where to place a block) and distance.",
        schema: || {
            obj(
                json!({ "origin": vec3("Ray start"), "direction": vec3("Direction (any length)"), "max_distance": { "type": "number" } }),
                &["origin", "direction"],
            )
        },
        example: || json!({ "origin": [0.5, 64.0, 0.5], "direction": [0, -1, 0] }),
        read_only: true,
    },
    Tool {
        name: "spawn_body",
        description: "Spawn a physics box. kind: dynamic (gravity, friction, collides with voxels and other bodies), kinematic (velocity only) or static.",
        schema: || {
            obj(
                json!({
                    "position": vec3("Centre"),
                    "half_extents": vec3("Half size (default [0.5,0.5,0.5])"),
                    "kind": { "type": "string", "enum": ["dynamic", "kinematic", "static"] },
                    "mass": { "type": "number", "exclusiveMinimum": 0 },
                    "velocity": vec3("Initial velocity"),
                    "step_height": { "type": "number", "minimum": 0, "description": "Auto-climb ledges up to this height; 1.05 climbs one voxel (characters)" },
                }),
                &["position"],
            )
        },
        example: || json!({ "position": [0.5, 40.0, 0.5] }),
        read_only: false,
    },
    Tool {
        name: "get_body",
        description: "Get a body's position, velocity and on_ground flag.",
        schema: || obj(json!({ "body": body() }), &["body"]),
        example: || json!({ "body": { "index": 0, "generation": 0 } }),
        read_only: true,
    },
    Tool {
        name: "set_velocity",
        description: "Set a body's linear velocity.",
        schema: || {
            obj(
                json!({ "body": body(), "velocity": vec3("m/s") }),
                &["body", "velocity"],
            )
        },
        example: || json!({ "body": { "index": 0, "generation": 0 }, "velocity": [1, 0, 0] }),
        read_only: false,
    },
    Tool {
        name: "apply_impulse",
        description: "Apply a linear impulse (N*s) to a dynamic body.",
        schema: || {
            obj(
                json!({ "body": body(), "impulse": vec3("N*s") }),
                &["body", "impulse"],
            )
        },
        example: || json!({ "body": { "index": 0, "generation": 0 }, "impulse": [0, 5, 0] }),
        read_only: false,
    },
    Tool {
        name: "list_bodies",
        description: "List all physics bodies and their state.",
        schema: empty,
        example: || json!({}),
        read_only: true,
    },
    Tool {
        name: "remove_body",
        description: "Remove a physics body.",
        schema: || obj(json!({ "body": body() }), &["body"]),
        example: || json!({ "body": { "index": 0, "generation": 0 } }),
        read_only: false,
    },
    Tool {
        name: "step",
        description: "Advance the simulation by N fixed ticks (60 Hz by default). Deterministic.",
        schema: || {
            obj(
                json!({ "ticks": { "type": "integer", "minimum": 0, "maximum": 36000 } }),
                &[],
            )
        },
        example: || json!({ "ticks": 30 }),
        read_only: false,
    },
    Tool {
        name: "set_camera",
        description: "Move/rotate the camera. Omitted fields are unchanged.",
        schema: || {
            obj(
                json!({
                    "position": vec3("World position"),
                    "yaw_degrees": { "type": "number" },
                    "pitch_degrees": { "type": "number", "minimum": -90, "maximum": 90 },
                    "fov_y_degrees": { "type": "number", "minimum": 10, "maximum": 150 },
                }),
                &[],
            )
        },
        example: || json!({ "position": [0, 30, 20], "pitch_degrees": -30 }),
        read_only: false,
    },
    Tool {
        name: "render_caps",
        description: "Renderer capabilities: backend, GPU, hardware ray tracing, available upscalers (dlss, fsr), frame generation.",
        schema: empty,
        example: || json!({}),
        read_only: true,
    },
    Tool {
        name: "configure_render",
        description: "Change render settings (resolution, path raster|hybrid|path_traced, upscaler none|dlss|fsr, quality). Fails clearly if unsupported.",
        schema: || {
            obj(
                json!({
                    "width": { "type": "integer", "minimum": 1 },
                    "height": { "type": "integer", "minimum": 1 },
                    "path": { "type": "string", "enum": ["raster", "hybrid", "path_traced"] },
                    "upscaler": { "type": "string", "enum": ["none", "taau", "dlss", "fsr"] },
                    "quality": { "type": "string", "enum": ["native_aa", "quality", "balanced", "performance", "ultra_performance"] },
                }),
                &[],
            )
        },
        example: || json!({ "width": 1280, "height": 720 }),
        read_only: false,
    },
    Tool {
        name: "render_frame",
        description: "Render one frame; returns chunks drawn, triangle count and resolutions.",
        schema: empty,
        example: || json!({}),
        read_only: false,
    },
    Tool {
        name: "screenshot",
        description: "Render the world from the current camera and return a PNG image you can look at (GPU renderer when active, otherwise a CPU ray caster that needs no GPU). Position the camera first with set_camera.",
        schema: || {
            obj(
                json!({
                        "width": { "type": "integer", "minimum": 16, "maximum": 2048, "description": "default 640" },
                        "height": { "type": "integer", "minimum": 16, "maximum": 2048, "description": "default 360" },
                        "shadows": { "type": "boolean", "description": "default true (software renderer)" },
                "renderer": { "type": "string", "enum": ["auto", "software", "gpu"], "description": "auto: GPU renderer if active, else CPU ray caster" },
                    }),
                &[],
            )
        },
        example: || json!({ "width": 64, "height": 36 }),
        read_only: true,
    },
    Tool {
        name: "set_streaming",
        description: "Enable/disable chunk streaming around the camera. Chunks within `radius` chunks are generated in parallel (budgeted per tick); far ones unload, edited ones are kept.",
        schema: || {
            obj(
                json!({
                    "enabled": { "type": "boolean" },
                    "generator": { "type": "object", "description": "{\"kind\": \"hills\", \"seed\": 1} or {\"kind\": \"flat\", \"depth\": 8}",
                                   "properties": { "kind": { "type": "string", "enum": ["flat", "hills"] }, "seed": { "type": "integer" }, "depth": { "type": "integer" } },
                                   "required": ["kind"] },
                    "radius": { "type": "integer", "minimum": 1, "maximum": 64 },
                }),
                &["enabled"],
            )
        },
        example: || json!({ "enabled": true, "generator": { "kind": "hills", "seed": 2 }, "radius": 3 }),
        read_only: false,
    },
    Tool {
        name: "save_world",
        description: "Save the world (all chunks, including unloaded edits) to saves/<name>.cubw.",
        schema: || {
            obj(
                json!({ "name": { "type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$" } }),
                &["name"],
            )
        },
        example: || json!({ "name": "mcp_example" }),
        read_only: false,
    },
    Tool {
        name: "load_world",
        description: "Replace the current world with saves/<name>.cubw.",
        schema: || {
            obj(
                json!({ "name": { "type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$" } }),
                &["name"],
            )
        },
        example: || json!({ "name": "mcp_example" }),
        read_only: false,
    },
    Tool {
        name: "spawn_entity",
        description: "Create a gameplay entity. Optional: name, physics body (box), tags, and free-form JSON data (e.g. {\"hp\": 10}). Returns the entity with its id.",
        schema: || {
            obj(
                json!({
                    "name": { "type": "string" },
                    "position": vec3("World position"),
                    "body": { "type": "object", "description": "Physics body; same fields as spawn_body (position is taken from the entity)",
                              "properties": { "position": vec3("ignored"), "half_extents": vec3("Half size"), "kind": { "type": "string", "enum": ["dynamic", "kinematic", "static"] }, "mass": { "type": "number" }, "step_height": { "type": "number" } },
                              "required": ["position", "half_extents"] },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "data": { "type": "object" },
                }),
                &["position"],
            )
        },
        example: || {
            json!({ "name": "player", "position": [0.5, 40.0, 0.5], "tags": ["player"], "data": { "hp": 20 },
                            "body": { "position": [0, 0, 0], "half_extents": [0.3, 0.9, 0.3], "step_height": 1.05 } })
        },
        read_only: false,
    },
    Tool {
        name: "get_entity",
        description: "Get an entity: name, position, tags, data and physics body state.",
        schema: || obj(json!({ "id": { "type": "integer" } }), &["id"]),
        example: || json!({ "id": 1u64 << 32 }),
        read_only: true,
    },
    Tool {
        name: "update_entity",
        description: "Change an entity: teleport (position), merge data keys (a null value deletes the key), replace tags.",
        schema: || {
            obj(
                json!({ "id": { "type": "integer" }, "position": vec3("New position"), "data": { "type": "object" },
                               "tags": { "type": "array", "items": { "type": "string" } } }),
                &["id"],
            )
        },
        example: || json!({ "id": 1u64 << 32, "data": { "hp": 15 } }),
        read_only: false,
    },
    Tool {
        name: "list_entities",
        description: "List entities, optionally only those with a tag.",
        schema: || obj(json!({ "tag": { "type": "string" } }), &[]),
        example: || json!({ "tag": "player" }),
        read_only: true,
    },
    Tool {
        name: "despawn_entity",
        description: "Delete an entity and its physics body.",
        schema: || obj(json!({ "id": { "type": "integer" } }), &["id"]),
        example: || json!({ "id": 1u64 << 32 }),
        read_only: false,
    },
    Tool {
        name: "run_scenario",
        description: "Run a test scenario on a fresh engine (the live world is untouched): a list of command steps, each optionally with `expect` (subset match; matchers {\"$approx\": x, \"tol\": t}, {\"$gt\": x}, {\"$lt\": x}, {\"$any\": true}), `expect_error`, and `save_as` (later strings like \"$name.field\" refer to saved results). Save passing scenarios to scenarios/*.json so `cargo test` runs them.",
        schema: || {
            obj(
                json!({
                    "name": { "type": "string" },
                    "description": { "type": "string" },
                    "steps": { "type": "array", "items": { "type": "object", "required": ["cmd"] } },
                }),
                &["name", "steps"],
            )
        },
        example: || {
            json!({ "name": "example", "steps": [
            { "cmd": "set_block", "pos": [0, 0, 0], "block": "stone" },
            { "cmd": "get_block", "pos": [0, 0, 0], "expect": { "block": "stone" } },
        ] })
        },
        read_only: true,
    },
    Tool {
        name: "run_commands",
        description: "Run several commands in order in one call. Each item is a command object with a 'cmd' field naming any other tool, plus that tool's arguments. Stops at the first error.",
        schema: || {
            obj(
                json!({ "commands": { "type": "array", "items": { "type": "object", "required": ["cmd"] } } }),
                &["commands"],
            )
        },
        example: || json!({ "commands": [{ "cmd": "info" }, { "cmd": "step", "ticks": 1 }] }),
        read_only: false,
    },
];

/// Tool descriptors in MCP `tools/list` format.
pub fn list() -> Vec<Value> {
    TOOLS
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "inputSchema": (t.schema)(),
                "annotations": { "readOnlyHint": t.read_only },
            })
        })
        .collect()
}
