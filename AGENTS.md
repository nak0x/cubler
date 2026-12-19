# Working on cubler (for coding agents)

Read this first. It is short on purpose.

## Commands

- Build + test everything: `cargo test --workspace` (headless, no GPU, ~seconds)
- With GPU/RT/PhysX: `cargo test --workspace --all-features`. GPU tests skip when no
  adapter exists; on Linux `apt install mesa-vulkan-drivers` gives a software Vulkan
  (lavapipe) that even supports ray queries. PhysX builds C++ (~1 min the first time).
- Lint: `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- Format: `cargo fmt --all`
- Benchmarks: `cargo bench --workspace` (criterion; `crates/*/benches/`). Run the relevant
  one before and after any change to meshing, raycasting, generation or physics.
- Try it: `cargo run --release --example sandbox`
- Drive it live: the `cubler` MCP server (`.mcp.json`) exposes the engine as tools.

CI runs exactly fmt, clippy (with `-D warnings`) and tests. Run them before finishing.

## Where things go

| You want to...                         | Edit                                                    |
|----------------------------------------|---------------------------------------------------------|
| add a block type                       | `crates/cubler-voxel/src/block.rs` (`BlockRegistry::default`) |
| change chunk storage / meshing         | `crates/cubler-voxel/src/{chunk,mesh}.rs`               |
| change collision / add a solver        | `crates/cubler-physics/src/` (implement `PhysicsBackend`) |
| change GPU rendering / shaders         | `crates/cubler-render/src/gpu/` (`shaders/*.wgsl`; `//RT:` lines are ray-traced only) |
| add a renderer                         | `crates/cubler-render/src/` (implement `RenderBackend`) |
| PhysX mapping                          | `crates/cubler-physics/src/physx.rs`                    |
| expose a new engine operation          | see "Adding a command" below                            |
| shared math / geometry type            | `crates/cubler-core`                                    |

Never make a lower crate depend on a higher one (`core <- voxel <- physics/render <- engine <- mcp`).

## Adding a command (the main extension path)

1. Add a variant to `Command` in `crates/cubler-engine/src/command.rs`. Use `IVec3`/`Vec3`
   (serialized as `[x, y, z]`) and block names as `String`. Give optional fields `#[serde(default)]`.
2. Handle it in `Engine::execute` in `crates/cubler-engine/src/engine.rs`. Return a small
   `json!` object. Validate inputs and return `Error::InvalidArgument` / `LimitExceeded`
   with a message that tells the caller how to fix the call.
3. Add a row to `TOOLS` in `crates/cubler-mcp/src/tools.rs` with the same `name` as the
   command's snake_case tag, a JSON schema, and an `example`. The test
   `every_command_tool_is_executable_with_example_args` will run your example.
4. Add a unit test next to the logic, and/or a scenario (below).

## Scenarios (tests without Rust)

`scenarios/*.json` are command scripts with expected results; `cargo test` runs them all
(`crates/cubler-engine/tests/scenarios.rs`). Format and matchers are documented in
`crates/cubler-engine/src/scenario.rs`. Through MCP, try one with the `run_scenario` tool
first, then save it as a file. Prefer a scenario when reproducing a gameplay bug.

## Conventions

- Determinism: simulation advances only in fixed ticks (`Engine::step`). Iterate maps in
  sorted order when output depends on it. Same inputs -> same world.
- Performance: chunk data is flat arrays; avoid per-voxel allocation and `HashMap` lookups
  in inner loops (use `Chunk::get` with local coords). Dependencies build at opt-level 3 even
  in dev, so debug runs are usable.
- Errors: `cubler_core::Error`; messages are shown verbatim to agents, so make them actionable.
- Backends never fail silently: unsupported settings return `BackendUnavailable`.
- Keep dependencies few. Add new ones to `[workspace.dependencies]` only.
- `unsafe` is allowed only inside GPU/PhysX FFI modules, each block with a `// SAFETY:` comment.
- Coordinates: Y up, right-handed, 1 unit = 1 voxel = 1 metre. Reverse-Z infinite projection.
- To check a visual change, `set_camera` + `screenshot` through MCP and look at the image.
