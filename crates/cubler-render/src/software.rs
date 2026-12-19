//! CPU software ray caster: renders a [`World`] straight from the voxel grid, no GPU and
//! no meshes needed. It powers the `screenshot` command, so agents can *see* what they
//! built on any machine (CI included). Parallel over rows with rayon.
//!
//! Shading: sRGB albedo, sun light with hard ray-traced shadows, sky ambient, emissive
//! blocks, alpha-blended translucent blocks (water, glass) and distance fog.

use crate::Camera;
use cubler_core::math::{IVec3, Vec3};
use cubler_core::{Error, Result};
use cubler_voxel::{BlockId, World, raycast::raycast_with};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct SoftwareSettings {
    pub max_distance: f32,
    pub sun_direction: Vec3,
    pub shadows: bool,
}

impl Default for SoftwareSettings {
    fn default() -> Self {
        Self {
            max_distance: 256.0,
            sun_direction: Vec3::new(0.35, 0.85, 0.4).normalize(),
            shadows: true,
        }
    }
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

fn sky(dir: Vec3) -> Vec3 {
    let t = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
    Vec3::new(0.85, 0.9, 1.0).lerp(Vec3::new(0.25, 0.45, 0.85), t)
}

/// Linear RGB radiance seen along one ray.
fn trace(world: &World, origin: Vec3, dir: Vec3, s: &SoftwareSettings) -> Vec3 {
    let mut color = Vec3::ZERO;
    let mut transmittance = 1.0f32;
    let mut skip: Option<BlockId> = None;
    let mut start = origin;
    let mut travelled = 0.0f32;
    for _layer in 0..6 {
        let hit = raycast_with(start, dir, s.max_distance - travelled, |p: IVec3| {
            let b = world.get_block(p);
            (!b.is_air() && Some(b) != skip).then_some(b)
        });
        let Some(hit) = hit else {
            return color + transmittance * sky(dir);
        };
        let def = world.registry.get(hit.block);
        let albedo = Vec3::new(
            srgb_to_linear(def.color[0]),
            srgb_to_linear(def.color[1]),
            srgb_to_linear(def.color[2]),
        );
        let normal = hit.normal.as_vec3();
        let point = start + dir * hit.distance;
        let n_dot_l = normal.dot(s.sun_direction).max(0.0);
        let lit = if n_dot_l > 0.0 && s.shadows {
            let o = point + normal * 1e-3;
            let blocked = raycast_with(o, s.sun_direction, 96.0, |p| {
                let d = world.registry.get(world.get_block(p));
                d.opaque.then_some(BlockId::AIR)
            });
            if blocked.is_some() { 0.0 } else { n_dot_l }
        } else {
            n_dot_l
        };
        // Cheap per-face ambient occlusion feel: down faces darker.
        let ambient = 0.30 + 0.12 * normal.y;
        let mut c =
            albedo * (Vec3::splat(lit) * Vec3::new(1.0, 0.96, 0.88) * 1.1 + sky(normal) * ambient);
        c += albedo * def.emission * 0.25;
        let total = travelled + hit.distance;
        let fog = (total / s.max_distance).powi(2).clamp(0.0, 1.0);
        c = c.lerp(sky(dir), fog);
        let alpha = def.color[3] as f32 / 255.0;
        color += transmittance * alpha * c;
        transmittance *= 1.0 - alpha;
        if transmittance < 0.02 {
            return color;
        }
        // Continue behind the translucent block, skipping more of the same block.
        skip = Some(hit.block);
        travelled = total;
        start = point + dir * 1e-3;
    }
    color + transmittance * sky(dir)
}

/// Renders an RGBA8 image (sRGB, row-major, top row first).
pub fn render_rgba(
    world: &World,
    camera: &Camera,
    width: u32,
    height: u32,
    s: &SoftwareSettings,
) -> Vec<u8> {
    let forward = camera.forward();
    let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(forward);
    let tan = (camera.fov_y * 0.5).tan();
    let aspect = width as f32 / height as f32;
    let mut out = vec![0u8; (width * height * 4) as usize];
    out.par_chunks_mut((width * 4) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..width {
                let ndc_x = ((x as f32 + 0.5) / width as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / height as f32) * 2.0;
                let dir = (forward + right * ndc_x * tan * aspect + up * ndc_y * tan).normalize();
                let c = trace(world, camera.position, dir, s);
                let i = (x * 4) as usize;
                row[i] = linear_to_srgb(c.x);
                row[i + 1] = linear_to_srgb(c.y);
                row[i + 2] = linear_to_srgb(c.z);
                row[i + 3] = 255;
            }
        });
    out
}

/// Encodes RGBA8 pixels as PNG.
pub fn encode_png(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc
            .write_header()
            .map_err(|e| Error::Internal(format!("png: {e}")))?;
        w.write_image_data(rgba)
            .map_err(|e| Error::Internal(format!("png: {e}")))?;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_ground_below_and_sky_above() {
        let mut w = World::default();
        cubler_voxel::terrain::flat(&mut w, 32, 4);
        let cam = Camera {
            position: Vec3::new(0.5, 10.0, 0.5),
            pitch: 0.0,
            ..Default::default()
        };
        let img = render_rgba(&w, &cam, 64, 32, &SoftwareSettings::default());
        let px = |x: u32, y: u32| &img[((y * 64 + x) * 4) as usize..][..3];
        let (top, bottom) = (px(32, 1), px(32, 30));
        assert!(top[2] > top[1] && top[2] > 150, "sky is blue-ish: {top:?}");
        assert!(bottom[1] > bottom[2], "grass is green-ish: {bottom:?}");
        let png = encode_png(&img, 64, 32).unwrap();
        assert_eq!(&png[1..4], b"PNG");
    }
}
