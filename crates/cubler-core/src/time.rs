/// Fixed-timestep accumulator.
///
/// Simulation (physics, game logic) always advances in `dt`-sized ticks so results are
/// deterministic and reproducible, which matters for agents replaying scenarios.
/// Rendering runs at whatever rate the display allows and uses [`FixedTimestep::alpha`]
/// to interpolate between the last two simulation states.
#[derive(Debug, Clone)]
pub struct FixedTimestep {
    dt: f32,
    accumulator: f32,
    max_ticks_per_update: u32,
}

impl FixedTimestep {
    /// `hz` simulation ticks per second (60 is a good default).
    pub fn new(hz: f32) -> Self {
        assert!(hz > 0.0, "tick rate must be positive");
        Self {
            dt: 1.0 / hz,
            accumulator: 0.0,
            max_ticks_per_update: 8,
        }
    }

    pub fn dt(&self) -> f32 {
        self.dt
    }

    /// Feeds real elapsed time and returns how many ticks to simulate now.
    /// Clamped to avoid the "spiral of death" after a long stall.
    pub fn advance(&mut self, elapsed_seconds: f32) -> u32 {
        self.accumulator += elapsed_seconds.max(0.0);
        let ticks = ((self.accumulator / self.dt) as u32).min(self.max_ticks_per_update);
        self.accumulator -= ticks as f32 * self.dt;
        self.accumulator = self
            .accumulator
            .min(self.dt * self.max_ticks_per_update as f32);
        ticks
    }

    /// Interpolation factor in `[0, 1)` between the previous and current tick.
    pub fn alpha(&self) -> f32 {
        self.accumulator / self.dt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_partial_ticks() {
        let mut t = FixedTimestep::new(60.0);
        assert_eq!(t.advance(1.0 / 120.0), 0);
        assert_eq!(t.advance(1.0 / 120.0 + 1e-6), 1);
    }

    #[test]
    fn clamps_long_stalls() {
        let mut t = FixedTimestep::new(60.0);
        assert_eq!(t.advance(10.0), 8);
    }
}
