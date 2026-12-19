use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Compact block identifier. `0` is always air.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct BlockId(pub u16);

impl BlockId {
    pub const AIR: BlockId = BlockId(0);

    pub fn is_air(self) -> bool {
        self == Self::AIR
    }
}

/// Static properties of a block type. Material data that renderers need
/// (albedo, emission, roughness) lives here so a path tracer can read it directly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockDef {
    pub name: String,
    /// Collides with physics bodies.
    pub solid: bool,
    /// Fully hides the faces of neighbouring blocks (used for face culling).
    pub opaque: bool,
    /// Linear RGBA albedo, 0-255.
    pub color: [u8; 4],
    /// Emitted radiance multiplier; > 0 makes the block a light source for RT/GI.
    pub emission: f32,
    pub roughness: f32,
}

impl BlockDef {
    pub fn new(name: &str, color: [u8; 4]) -> Self {
        Self {
            name: name.to_owned(),
            solid: true,
            opaque: color[3] == 255,
            color,
            emission: 0.0,
            roughness: 0.9,
        }
    }
}

/// Maps block names to ids and ids to definitions.
#[derive(Debug, Clone)]
pub struct BlockRegistry {
    defs: Vec<BlockDef>,
    by_name: FxHashMap<String, BlockId>,
}

impl Default for BlockRegistry {
    /// A registry with a handful of common blocks, enough for demos and tests.
    fn default() -> Self {
        let mut reg = Self::empty();
        let mut water = BlockDef::new("water", [40, 90, 200, 160]);
        water.solid = false;
        water.roughness = 0.05;
        let mut glass = BlockDef::new("glass", [220, 240, 255, 60]);
        glass.roughness = 0.0;
        let mut glow = BlockDef::new("glowstone", [255, 220, 140, 255]);
        glow.emission = 8.0;
        for def in [
            BlockDef::new("stone", [120, 120, 125, 255]),
            BlockDef::new("dirt", [110, 75, 45, 255]),
            BlockDef::new("grass", [80, 150, 60, 255]),
            BlockDef::new("sand", [215, 200, 140, 255]),
            water,
            glass,
            glow,
        ] {
            reg.register(def);
        }
        reg
    }
}

impl BlockRegistry {
    /// A registry containing only air.
    pub fn empty() -> Self {
        let air = BlockDef {
            name: "air".into(),
            solid: false,
            opaque: false,
            color: [0; 4],
            emission: 0.0,
            roughness: 1.0,
        };
        let mut by_name = FxHashMap::default();
        by_name.insert("air".to_owned(), BlockId::AIR);
        Self {
            defs: vec![air],
            by_name,
        }
    }

    /// Registers a block, or returns the existing id if the name is taken.
    pub fn register(&mut self, def: BlockDef) -> BlockId {
        if let Some(&id) = self.by_name.get(&def.name) {
            return id;
        }
        let id = BlockId(u16::try_from(self.defs.len()).expect("too many block types"));
        self.by_name.insert(def.name.clone(), id);
        self.defs.push(def);
        id
    }

    pub fn id(&self, name: &str) -> Option<BlockId> {
        self.by_name.get(name).copied()
    }

    pub fn get(&self, id: BlockId) -> &BlockDef {
        self.defs.get(id.0 as usize).unwrap_or(&self.defs[0])
    }

    pub fn iter(&self) -> impl Iterator<Item = (BlockId, &BlockDef)> {
        self.defs
            .iter()
            .enumerate()
            .map(|(i, d)| (BlockId(i as u16), d))
    }

    pub fn len(&self) -> usize {
        self.defs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }
}
