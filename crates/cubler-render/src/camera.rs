use cubler_core::math::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// First-person style camera (yaw/pitch in radians, Y up, right-handed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
    pub near: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 20.0, 0.0),
            yaw: 0.0,
            pitch: -0.3,
            fov_y: 70f32.to_radians(),
            near: 0.05,
        }
    }
}

impl Camera {
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * sy, sp, -cp * cy)
    }

    pub fn view(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), Vec3::Y)
    }

    /// Infinite reverse-Z projection: best depth precision for large voxel worlds,
    /// and the convention DLSS/FSR integrations expect to be told about explicitly.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov_y, aspect, self.near)
    }

    /// Projection with a sub-pixel jitter applied (temporal upscalers / TAA).
    pub fn jittered_projection(&self, aspect: f32, jitter_px: Vec2, resolution: Vec2) -> Mat4 {
        let mut p = self.projection(aspect);
        let ndc = 2.0 * jitter_px / resolution;
        p.z_axis.x += ndc.x;
        p.z_axis.y += ndc.y;
        p
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.projection(aspect) * self.view()
    }
}
