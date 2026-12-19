//! Windowed viewer with a live MCP server on stdio.
//!
//! `cargo run --release --example viewer --features window`        (raster + TAAU)
//! `cargo run --release --example viewer --features window,rtx`    (+ ray-traced shadows)
//!
//! Controls: WASD move, Space/Shift up/down, hold right mouse button to look around,
//! Ctrl = fast, R toggles the hybrid ray-traced path, U cycles the upscaler, P screenshot
//! (saved to screenshot.png), Esc quits.
//!
//! GPU trouble: `CUBLER_BACKEND=dx12|vulkan` picks the backend, `CUBLER_NO_RT=1` skips
//! hardware ray tracing, `CUBLER_LOG=warn` shows more of wgpu's log.
//!
//! The process also speaks MCP on stdin/stdout, so a coding agent can register it as its
//! MCP server and edit the world you are looking at:
//! `claude mcp add cubler-live -- cargo run -q --release --example viewer --features window`

use cubler::engine::render::gpu::{GpuRenderer, GpuTarget};
use cubler::engine::render::{RenderPath, RenderSettings, UpscaleQuality, UpscalerKind};
use cubler::prelude::*;
use cubler_mcp::McpServer;
use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::sync::{Arc, mpsc};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct App {
    window: Option<Arc<Window>>,
    server: Option<McpServer>,
    mcp_rx: mpsc::Receiver<String>,
    keys: HashSet<KeyCode>,
    looking: bool,
    last: Instant,
    fps_timer: Instant,
    frames: u32,
}

impl App {
    fn engine(&mut self) -> &mut Engine {
        &mut self.server.as_mut().expect("created in resumed").engine
    }

    fn handle_mcp(&mut self) {
        while let Ok(line) = self.mcp_rx.try_recv() {
            let Some(server) = self.server.as_mut() else {
                return;
            };
            let response = match serde_json::from_str::<serde_json::Value>(&line) {
                Ok(msg) => server.handle(&msg),
                Err(e) => Some(serde_json::json!({
                    "jsonrpc": "2.0", "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") },
                })),
            };
            if let Some(resp) = response {
                let mut out = std::io::stdout().lock();
                let _ = serde_json::to_writer(&mut out, &resp);
                let _ = out.write_all(b"\n");
                let _ = out.flush();
            }
        }
    }

    fn move_camera(&mut self, dt: f32) {
        let speed = if self.keys.contains(&KeyCode::ControlLeft) {
            40.0
        } else {
            12.0
        };
        let keys = self.keys.clone();
        let cam = &mut self.engine().camera;
        let f = cam.forward();
        let forward = Vec3::new(f.x, 0.0, f.z).normalize_or_zero();
        let right = forward.cross(Vec3::Y);
        let mut v = Vec3::ZERO;
        for (k, d) in [
            (KeyCode::KeyW, forward),
            (KeyCode::KeyS, -forward),
            (KeyCode::KeyD, right),
            (KeyCode::KeyA, -right),
            (KeyCode::Space, Vec3::Y),
            (KeyCode::ShiftLeft, -Vec3::Y),
        ] {
            if keys.contains(&k) {
                v += d;
            }
        }
        cam.position += v.normalize_or_zero() * speed * dt;
    }

    fn toggle(&mut self, key: KeyCode) {
        let engine = self.engine();
        let mut s = engine.renderer.settings();
        match key {
            KeyCode::KeyR => {
                s.path = if s.path == RenderPath::Raster {
                    RenderPath::Hybrid
                } else {
                    RenderPath::Raster
                };
            }
            KeyCode::KeyU => {
                (s.upscaler, s.quality) = match (s.upscaler, s.quality) {
                    (UpscalerKind::None, _) => (UpscalerKind::Taau, UpscaleQuality::Quality),
                    (UpscalerKind::Taau, UpscaleQuality::Quality) => {
                        (UpscalerKind::Taau, UpscaleQuality::Performance)
                    }
                    _ => (UpscalerKind::None, UpscaleQuality::Quality),
                };
            }
            KeyCode::KeyP => {
                let shot = engine.screenshot_png(
                    1280,
                    720,
                    true,
                    cubler::engine::ScreenshotRenderer::Auto,
                );
                match shot.map(|(png, used)| (std::fs::write("screenshot.png", png), used)) {
                    Ok((Ok(()), used)) => eprintln!("saved screenshot.png ({used})"),
                    Ok((Err(e), _)) => eprintln!("screenshot write failed: {e}"),
                    Err(e) => eprintln!("screenshot failed: {e}"),
                }
                return;
            }
            _ => return,
        }
        match engine.renderer.configure(s) {
            Ok(()) => eprintln!(
                "render settings: path={:?} upscaler={:?} quality={:?}",
                s.path, s.upscaler, s.quality
            ),
            Err(e) => eprintln!("cannot apply settings: {e}"),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("cubler")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
                )
                .expect("create window"),
        );
        let size = window.inner_size();
        let settings = RenderSettings {
            output_resolution: UVec2::new(size.width.max(1), size.height.max(1)),
            upscaler: UpscalerKind::Taau,
            ..Default::default()
        };
        let renderer = GpuRenderer::new(GpuTarget::Window(window.clone().into()), settings)
            .expect("GPU renderer");
        eprintln!("cubler viewer: {:?}", renderer);
        let config = EngineConfig {
            render: settings,
            ..Default::default()
        };
        let mut engine = Engine::with_renderer(config, Box::new(renderer)).expect("engine");
        engine
            .execute(Command::SetStreaming {
                enabled: true,
                generator: Some(cubler::voxel::Generator::Hills { seed: 1 }),
                radius: Some(8),
            })
            .expect("streaming");
        engine.camera.position = Vec3::new(0.5, 40.0, 0.5);
        self.server = Some(McpServer::new(engine));
        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                let engine = self.engine();
                let mut s = engine.renderer.settings();
                s.output_resolution = UVec2::new(size.width.max(1), size.height.max(1));
                let _ = engine.renderer.configure(s);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if code == KeyCode::Escape {
                            event_loop.exit();
                        }
                        if !event.repeat {
                            self.toggle(code);
                        }
                        self.keys.insert(code);
                    } else {
                        self.keys.remove(&code);
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                self.looking = state == ElementState::Pressed;
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last).as_secs_f32().min(0.1);
                self.last = now;
                self.handle_mcp();
                self.move_camera(dt);
                match self.engine().update(dt) {
                    Ok(stats) => {
                        self.frames += 1;
                        if self.fps_timer.elapsed().as_secs_f32() >= 1.0 {
                            let fps = self.frames as f32 / self.fps_timer.elapsed().as_secs_f32();
                            if let Some(w) = &self.window {
                                w.set_title(&format!(
                                    "cubler | {fps:.0} fps | {} chunks | {} tris | render {}x{} -> {}x{}",
                                    stats.chunks_drawn,
                                    stats.triangles,
                                    stats.render_resolution.x,
                                    stats.render_resolution.y,
                                    stats.output_resolution.x,
                                    stats.output_resolution.y
                                ));
                            }
                            self.frames = 0;
                            self.fps_timer = Instant::now();
                        }
                    }
                    Err(e) => {
                        eprintln!("render error: {e}");
                        if e.to_string().contains("device lost") {
                            // Nothing will draw again; quit with the reason on screen.
                            event_loop.exit();
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta }, true) = (event, self.looking) {
            let cam = &mut self.engine().camera;
            cam.yaw += delta.0 as f32 * 0.003;
            cam.pitch = (cam.pitch - delta.1 as f32 * 0.003).clamp(-1.55, 1.55);
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

/// Prints wgpu's own log lines. On Vulkan, wgpu explains a lost device or a failed GPU
/// allocation only through `log`, so without this the viewer would just show a black
/// window. `CUBLER_LOG=warn|info|debug` shows more.
struct StderrLog(log::LevelFilter);

impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= self.0
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("[{} {}] {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

fn init_log() {
    let level = match std::env::var("CUBLER_LOG").as_deref() {
        Ok("warn") => log::LevelFilter::Warn,
        Ok("info") => log::LevelFilter::Info,
        Ok("debug") => log::LevelFilter::Debug,
        Ok("trace") => log::LevelFilter::Trace,
        _ => log::LevelFilter::Error,
    };
    let logger: &'static StderrLog = Box::leak(Box::new(StderrLog(level)));
    if log::set_logger(logger).is_ok() {
        log::set_max_level(level);
    }
}

fn main() {
    init_log();
    // MCP requests arrive on stdin and are applied between frames.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if !line.trim().is_empty() && tx.send(line).is_err() {
                break;
            }
        }
    });
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        window: None,
        server: None,
        mcp_rx: rx,
        keys: HashSet::new(),
        looking: false,
        last: Instant::now(),
        fps_timer: Instant::now(),
        frames: 0,
    };
    event_loop.run_app(&mut app).expect("run");
}
