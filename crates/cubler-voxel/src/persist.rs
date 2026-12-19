//! World save format (`.cubw`).
//!
//! ```text
//! magic   b"CUBW" + u32 version (=1), little endian throughout
//! palette u32 count, then per entry: u16 byte length + UTF-8 block name
//! chunks  u32 count, then per chunk: i32 x, y, z (chunk coords),
//!         u32 run count, runs of (u16 length, u16 palette index), in Chunk::index order
//! ```
//!
//! Blocks are stored by name so saves survive registry reordering. Run-length encoding
//! keeps typical terrain chunks to a few hundred bytes without a compression dependency.

use crate::block::{BlockId, BlockRegistry};
use crate::chunk::{CHUNK_VOLUME, Chunk, ChunkPos};
use cubler_core::{Error, Result};
use glam::IVec3;
use rustc_hash::FxHashMap;
use std::io::{Read, Write};

const MAGIC: &[u8; 4] = b"CUBW";
const VERSION: u32 = 1;

fn io(e: std::io::Error) -> Error {
    Error::Internal(format!("world file I/O: {e}"))
}

/// Writes the given chunks. Returns the number of chunks written.
pub fn save<'a>(
    mut w: impl Write,
    registry: &BlockRegistry,
    chunks: impl IntoIterator<Item = (ChunkPos, &'a Chunk)>,
) -> Result<usize> {
    let mut chunks: Vec<_> = chunks.into_iter().filter(|(_, c)| !c.is_empty()).collect();
    chunks.sort_by_key(|(p, _)| *p);
    w.write_all(MAGIC).map_err(io)?;
    w.write_all(&VERSION.to_le_bytes()).map_err(io)?;
    let names: Vec<&str> = registry.iter().map(|(_, d)| d.name.as_str()).collect();
    w.write_all(&(names.len() as u32).to_le_bytes())
        .map_err(io)?;
    for n in &names {
        w.write_all(&(n.len() as u16).to_le_bytes()).map_err(io)?;
        w.write_all(n.as_bytes()).map_err(io)?;
    }
    w.write_all(&(chunks.len() as u32).to_le_bytes())
        .map_err(io)?;
    let mut runs: Vec<(u16, u16)> = Vec::new();
    for (pos, chunk) in &chunks {
        for v in pos.0.to_array() {
            w.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        runs.clear();
        for &b in chunk.as_slice() {
            match runs.last_mut() {
                Some((len, id)) if *id == b.0 && *len < u16::MAX => *len += 1,
                _ => runs.push((1, b.0)),
            }
        }
        w.write_all(&(runs.len() as u32).to_le_bytes())
            .map_err(io)?;
        for (len, id) in &runs {
            w.write_all(&len.to_le_bytes()).map_err(io)?;
            w.write_all(&id.to_le_bytes()).map_err(io)?;
        }
    }
    w.flush().map_err(io)?;
    Ok(chunks.len())
}

/// Reads a save, mapping block names onto `registry`'s ids.
pub fn load(mut r: impl Read, registry: &BlockRegistry) -> Result<Vec<(ChunkPos, Chunk)>> {
    let mut b4 = [0u8; 4];
    let mut b2 = [0u8; 2];
    let read_u32 = |r: &mut dyn Read| -> Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(io)?;
        Ok(u32::from_le_bytes(b))
    };
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io)?;
    if &magic != MAGIC {
        return Err(Error::InvalidArgument(
            "not a cubler world file (bad magic)".into(),
        ));
    }
    let version = read_u32(&mut r)?;
    if version != VERSION {
        return Err(Error::InvalidArgument(format!(
            "unsupported world file version {version}"
        )));
    }
    let palette_len = read_u32(&mut r)? as usize;
    let mut remap: Vec<BlockId> = Vec::with_capacity(palette_len);
    let mut missing = Vec::new();
    for _ in 0..palette_len {
        r.read_exact(&mut b2).map_err(io)?;
        let mut name = vec![0u8; u16::from_le_bytes(b2) as usize];
        r.read_exact(&mut name).map_err(io)?;
        let name =
            String::from_utf8(name).map_err(|_| Error::InvalidArgument("bad block name".into()))?;
        remap.push(registry.id(&name).unwrap_or_else(|| {
            missing.push(name);
            BlockId::AIR
        }));
    }
    let count = read_u32(&mut r)? as usize;
    let mut out = Vec::with_capacity(count);
    let mut used_missing: FxHashMap<u16, ()> = FxHashMap::default();
    for _ in 0..count {
        let mut xyz = [0i32; 3];
        for v in &mut xyz {
            *v = read_u32(&mut r)? as i32;
        }
        let runs = read_u32(&mut r)?;
        let mut chunk = Chunk::default();
        let mut i = 0usize;
        for _ in 0..runs {
            r.read_exact(&mut b4).map_err(io)?;
            let len = u16::from_le_bytes([b4[0], b4[1]]) as usize;
            let idx = u16::from_le_bytes([b4[2], b4[3]]);
            let id = *remap.get(idx as usize).ok_or_else(|| {
                Error::InvalidArgument(format!("palette index {idx} out of range"))
            })?;
            if id.is_air() && idx != 0 {
                used_missing.insert(idx, ());
            }
            if i + len > CHUNK_VOLUME {
                return Err(Error::InvalidArgument("chunk data overflows 32^3".into()));
            }
            if !id.is_air() {
                for j in i..i + len {
                    chunk.set(Chunk::local_of_index(j), id);
                }
            }
            i += len;
        }
        if i != CHUNK_VOLUME {
            return Err(Error::InvalidArgument("truncated chunk data".into()));
        }
        out.push((ChunkPos(IVec3::from_array(xyz)), chunk));
    }
    if !used_missing.is_empty() {
        return Err(Error::NotFound(format!(
            "save uses blocks missing from the registry: {}",
            missing.join(", ")
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::World;

    #[test]
    fn roundtrip_terrain() {
        let mut w = World::default();
        crate::terrain::hills(&mut w, 9, 40);
        let mut buf = Vec::new();
        let n = save(&mut buf, &w.registry, w.chunks()).unwrap();
        assert_eq!(n, w.chunk_count());
        let loaded = load(buf.as_slice(), &w.registry).unwrap();
        let mut w2 = World::default();
        for (p, c) in loaded {
            w2.insert_chunk(p, c);
        }
        for (p, c) in w.chunks() {
            assert_eq!(w2.chunk(p).unwrap().as_slice(), c.as_slice());
        }
        // RLE keeps terrain compact.
        assert!(buf.len() < n * 4096, "{} bytes for {n} chunks", buf.len());
    }

    #[test]
    fn rejects_garbage() {
        assert!(load(&b"nope"[..], &BlockRegistry::default()).is_err());
    }
}
