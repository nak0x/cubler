//! GPU backend on [wgpu](https://wgpu.rs) (Vulkan, DX12, Metal).
//!
//! Frame graph:
//!
//! ```text
//! [sky + chunks] --color (HDR, render res), motion vectors, depth (reverse-Z)-->
//!   [temporal upscaler: built-in TAAU | DLSS (feature `dlss`)]  -- output res -->
//!   [tonemap] --> output texture (readback / screenshots) and the window surface
//! ```
//!
//! - Chunk meshes are uploaded once per change (interleaved 24-byte vertices).
//! - With feature `rtx` and an adapter that supports ray queries, every chunk also gets a
//!   BLAS and the scene a TLAS, and the `hybrid` render path traces sun shadows in the
//!   fragment shader. See [`crate::rtx`].
//! - Works headless ([`GpuRenderer::new_headless`]) for tests, CI (with a software Vulkan
//!   driver such as lavapipe) and the MCP `screenshot` tool, or with a window surface.

use crate::upscale::{self, UpscalerKind};
use crate::{FrameInputs, FrameStats, RenderBackend, RenderCaps, RenderPath, RenderSettings};
use bytemuck::{Pod, Zeroable};
use cubler_core::math::{UVec2, Vec3, Vec4};
use cubler_core::{Error, Result};
use cubler_voxel::{ChunkMesh, ChunkPos};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

pub use wgpu;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const MOTION: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OUTPUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Interleaved vertex as uploaded to the GPU. Position first, so the same buffer is a
/// valid BLAS input (Float32x3 at offset 0).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [i8; 4],
    color: [u8; 4],
    emission: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    view_proj_unjittered: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    params: [f32; 4],
    taa: [f32; 4],
}

struct GpuChunk {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    triangles: u64,
    blas: Option<wgpu::Blas>,
}

/// Textures that depend on resolution.
struct Targets {
    render_res: UVec2,
    output_res: UVec2,
    color: wgpu::TextureView,
    motion: wgpu::TextureView,
    depth: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    output: wgpu::Texture,
    output_view: wgpu::TextureView,
}

struct Surface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    present_pipeline: wgpu::RenderPipeline,
}

/// Where the renderer draws.
pub enum GpuTarget {
    /// Offscreen only. Read results with [`RenderBackend::read_output`].
    Headless,
    /// A window. Pass anything wgpu accepts as a surface target (e.g. an
    /// `Arc<winit::window::Window>`).
    Window(wgpu::SurfaceTarget<'static>),
}

impl std::fmt::Debug for GpuTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Headless => "Headless",
            Self::Window(_) => "Window",
        })
    }
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lost: LostFlag,
    adapter_info: wgpu::AdapterInfo,
    ray_query: bool,
    settings: RenderSettings,
    chunks: FxHashMap<ChunkPos, GpuChunk>,
    globals: wgpu::Buffer,
    sampler: wgpu::Sampler,
    globals_layout: wgpu::BindGroupLayout,
    tex2_layout: wgpu::BindGroupLayout,
    tex3_layout: wgpu::BindGroupLayout,
    scene_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    scene_rt_pipeline: Option<(
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
        wgpu::BindGroupLayout,
    )>,
    taau_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    targets: Targets,
    surface: Option<Surface>,
    tlas: Option<wgpu::Tlas>,
    tlas_capacity: u32,
    pending_blas: Vec<ChunkPos>,
    tlas_dirty: bool,
    history_index: usize,
    history_valid: bool,
}

impl std::fmt::Debug for GpuRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuRenderer")
            .field("adapter", &self.adapter_info.name)
            .field("backend", &self.adapter_info.backend)
            .field("ray_query", &self.ray_query)
            .field("chunks", &self.chunks.len())
            .finish_non_exhaustive()
    }
}

fn shader_source(name: &str, body: &str, rt: bool) -> String {
    let mut s = String::new();
    if rt {
        s.push_str("enable wgpu_ray_query;\n");
    }
    s.push_str(include_str!("shaders/common.wgsl"));
    for line in body.lines() {
        match line.trim_start().strip_prefix("//RT:") {
            Some(rest) if rt => s.push_str(rest),
            Some(_) => {}
            None => s.push_str(line),
        }
        s.push('\n');
    }
    let _ = name;
    s
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: UVec2,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

impl Targets {
    fn new(device: &wgpu::Device, render_res: UVec2, output_res: UVec2) -> Self {
        use wgpu::TextureUsages as U;
        let rt = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let output = texture(
            device,
            "output",
            output_res,
            OUTPUT,
            U::RENDER_ATTACHMENT | U::COPY_SRC | U::TEXTURE_BINDING,
        );
        Self {
            render_res,
            output_res,
            color: view(&texture(device, "color", render_res, HDR, rt)),
            motion: view(&texture(device, "motion", render_res, MOTION, rt)),
            depth: view(&texture(
                device,
                "depth",
                render_res,
                DEPTH,
                U::RENDER_ATTACHMENT,
            )),
            history: [
                view(&texture(device, "history0", output_res, HDR, rt)),
                view(&texture(device, "history1", output_res, HDR, rt)),
            ],
            output_view: view(&output),
            output,
        }
    }
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Builds the sky and chunk pipelines for one shader variant.
fn scene_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    rt: bool,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(if rt { "scene_rt" } else { "scene" }),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source(
            "scene",
            include_str!("shaders/scene.wgsl"),
            rt,
        ))),
    });
    let targets = [
        Some(wgpu::ColorTargetState::from(HDR)),
        Some(wgpu::ColorTargetState::from(MOTION)),
    ];
    let attributes =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Unorm8x4, 3 => Float32];
    let scene = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("chunks"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_scene"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_scene"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater), // reverse-Z
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let sky = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_sky"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_sky"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    (scene, sky)
}

fn layout_entry(
    binding: u32,
    ty: wgpu::BindingType,
    vis: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty,
        count: None,
    }
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    layout_entry(
        binding,
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        wgpu::ShaderStages::FRAGMENT,
    )
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    layout_entry(
        binding,
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        wgpu::ShaderStages::FRAGMENT,
    )
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    layout_entry(
        0,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        wgpu::ShaderStages::VERTEX_FRAGMENT,
    )
}

/// Chooses an adapter. Order of preference: matches `CUBLER_BACKEND` (vulkan, dx12, metal,
/// gl) if set; can present to the surface; discrete GPU; Vulkan (the backend RT and the
/// planned DLSS integration are developed and tested on); supports ray queries.
/// Returns every usable adapter, best first.
async fn rank_adapters(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<Vec<wgpu::Adapter>> {
    let wanted = std::env::var("CUBLER_BACKEND")
        .ok()
        .map(|b| b.to_lowercase());
    let mut adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    adapters.retain(|a| surface.is_none_or(|s| a.is_surface_supported(s)));
    if let Some(w) = &wanted {
        adapters.retain(|a| format!("{:?}", a.get_info().backend).to_lowercase() == *w);
    }
    let score = |a: &wgpu::Adapter| {
        let info = a.get_info();
        let mut s = 0;
        s += match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 100,
            wgpu::DeviceType::IntegratedGpu => 50,
            wgpu::DeviceType::VirtualGpu => 20,
            wgpu::DeviceType::Cpu => 10,
            wgpu::DeviceType::Other => 0,
        };
        if info.backend == wgpu::Backend::Vulkan {
            s += 10;
        }
        if a.features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            s += 5;
        }
        s
    };
    adapters.sort_by_key(|a| std::cmp::Reverse(score(a)));
    if adapters.is_empty() {
        return Err(Error::BackendUnavailable(match wanted {
            Some(w) => format!("no GPU adapter for CUBLER_BACKEND={w}"),
            None => "no GPU adapter found".into(),
        }));
    }
    Ok(adapters)
}

/// Set by the device-lost callback. wgpu reports a lost device only through that callback
/// (errors on a lost device are dropped silently), and on Vulkan it treats any unexpected
/// driver or allocator failure as a lost device.
type LostFlag = Arc<Mutex<Option<String>>>;

async fn request_device(
    adapter: &wgpu::Adapter,
    rt: bool,
) -> std::result::Result<(wgpu::Device, wgpu::Queue, LostFlag), String> {
    let (features, limits) = if rt {
        (
            wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            wgpu::Limits::default().using_minimum_supported_acceleration_structure_values(),
        )
    } else {
        (wgpu::Features::empty(), wgpu::Limits::default())
    };
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("cubler"),
            required_features: features,
            required_limits: limits.using_resolution(adapter.limits()),
            // SAFETY-ish: only used when the `rtx` feature asks for ray queries; wgpu
            // marks the whole acceleration-structure API as experimental.
            experimental_features: if rt {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor { label: None },
        })
        .await
        .map_err(|e| format!("request device: {e}"))?;
    let lost: LostFlag = Arc::default();
    let flag = lost.clone();
    device.set_device_lost_callback(move |reason, msg| {
        eprintln!("cubler gpu device lost ({reason:?}): {msg}");
        *flag.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{reason:?}: {msg}"));
    });
    // Report validation errors instead of wgpu's default panic; critical paths also
    // use error scopes and recover (see `upload_chunk`).
    device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
        eprintln!("cubler gpu error: {e}")
    }));
    Ok((device, queue, lost))
}

/// Runs a tiny version of the real workload (buffers, a texture, a submit and, with ray
/// queries, a BLAS + TLAS build) and reports the first failure. Some driver and wgpu
/// combinations accept a device and then lose it on the first allocation.
fn self_test(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lost: &LostFlag,
    rt: bool,
) -> Option<String> {
    let scopes = [
        device.push_error_scope(wgpu::ErrorFilter::Validation),
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory),
        device.push_error_scope(wgpu::ErrorFilter::Internal),
    ];
    let extra = if rt {
        wgpu::BufferUsages::BLAS_INPUT
    } else {
        wgpu::BufferUsages::empty()
    };
    let tri = [Vertex::zeroed(); 3];
    let mut tri_pos = tri;
    tri_pos[1].pos = [1.0, 0.0, 0.0];
    tri_pos[2].pos = [0.0, 1.0, 0.0];
    let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("self-test vertices"),
        size: std::mem::size_of_val(&tri_pos) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(&tri_pos));
    let indices = [0u32, 1, 2, 0];
    let ibuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("self-test indices"),
        size: std::mem::size_of_val(&indices) as u64,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(&indices));
    let _tex = texture(
        device,
        "self-test",
        UVec2::splat(16),
        HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut keep = None;
    if rt {
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: 3,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(3),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("self-test"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("self-test"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            max_instances: 1,
        });
        tlas[0] = Some(wgpu::TlasInstance::from_blas_untransformed(&blas));
        let entry = wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &size,
                vertex_buffer: &vbuf,
                first_vertex: 0,
                vertex_stride: std::mem::size_of::<Vertex>() as u64,
                index_buffer: Some(&ibuf),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        };
        encoder.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&tlas));
        keep = Some((blas, tlas));
    }
    queue.submit([encoder.finish()]);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    drop(keep);
    let mut first = None;
    for scope in scopes.into_iter().rev() {
        if let Some(e) = pollster::block_on(scope.pop()) {
            first.get_or_insert_with(|| e.to_string());
        }
    }
    let lost = lost.lock().unwrap_or_else(|e| e.into_inner()).clone();
    lost.map(|l| format!("device lost: {l}")).or(first)
}

impl GpuRenderer {
    /// Offscreen renderer on the best available adapter.
    pub fn new_headless(settings: RenderSettings) -> Result<Self> {
        Self::new(GpuTarget::Headless, settings)
    }

    pub fn new(target: GpuTarget, settings: RenderSettings) -> Result<Self> {
        pollster::block_on(Self::new_async(target, settings))
    }

    async fn new_async(target: GpuTarget, settings: RenderSettings) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = match target {
            GpuTarget::Headless => None,
            GpuTarget::Window(t) => Some(
                instance
                    .create_surface(t)
                    .map_err(|e| Error::BackendUnavailable(format!("create surface: {e}")))?,
            ),
        };
        let force_no_rt = std::env::var_os("CUBLER_NO_RT").is_some();
        let mut failures = Vec::new();
        let mut chosen = None;
        'search: for adapter in rank_adapters(&instance, surface.as_ref()).await? {
            let info = adapter.get_info();
            let can_rt = cfg!(feature = "rtx")
                && !force_no_rt
                && adapter
                    .features()
                    .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
            for rt in [true, false] {
                if rt && !can_rt {
                    continue;
                }
                let attempt = format!("{} ({:?}, ray queries {rt})", info.name, info.backend);
                match request_device(&adapter, rt).await {
                    Err(e) => failures.push(format!("{attempt}: {e}")),
                    Ok((device, queue, lost)) => match self_test(&device, &queue, &lost, rt) {
                        Some(e) => {
                            eprintln!("cubler: GPU self-test failed on {attempt}: {e}");
                            failures.push(format!("{attempt}: {e}"));
                        }
                        None => {
                            chosen = Some((adapter, device, queue, lost, rt));
                            break 'search;
                        }
                    },
                }
            }
        }
        let Some((adapter, device, queue, lost, want_rt)) = chosen else {
            return Err(Error::BackendUnavailable(format!(
                "no working GPU device: {}",
                failures.join("; ")
            )));
        };
        if !failures.is_empty() {
            eprintln!(
                "cubler: using {} ({:?}, ray queries {want_rt}) after {} failed attempt(s)",
                adapter.get_info().name,
                adapter.get_info().backend,
                failures.len()
            );
        }
        let adapter_info = adapter.get_info();

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[uniform_entry()],
        });
        let tex2_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex+sampler"),
            entries: &[tex_entry(0), sampler_entry(1)],
        });
        let tex3_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taau inputs"),
            entries: &[tex_entry(0), tex_entry(1), tex_entry(2), sampler_entry(3)],
        });
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let (scene_pipeline, sky_pipeline) = scene_pipelines(&device, &scene_layout, false);
        let scene_rt_pipeline = want_rt.then(|| {
            let rt_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals+tlas"),
                entries: &[
                    uniform_entry(),
                    layout_entry(
                        1,
                        wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        wgpu::ShaderStages::FRAGMENT,
                    ),
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene_rt"),
                bind_group_layouts: &[Some(&rt_layout)],
                immediate_size: 0,
            });
            let (scene, sky) = scene_pipelines(&device, &layout, true);
            (scene, sky, rt_layout)
        });

        let post_module = |name: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source(name, src, false))),
            })
        };
        let taau_module = post_module("taau", include_str!("shaders/taau.wgsl"));
        let tonemap_module = post_module("tonemap", include_str!("shaders/tonemap.wgsl"));
        let taau_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taau"),
            bind_group_layouts: &[Some(&globals_layout), Some(&tex3_layout)],
            immediate_size: 0,
        });
        let tonemap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap"),
            bind_group_layouts: &[Some(&globals_layout), Some(&tex2_layout)],
            immediate_size: 0,
        });
        let taau_pipeline = fullscreen_pipeline(&device, "taau", &taau_module, &taau_layout, HDR);
        let tonemap_pipeline =
            fullscreen_pipeline(&device, "tonemap", &tonemap_module, &tonemap_layout, OUTPUT);

        let surface = surface.map(|surface| {
            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| f.remove_srgb_suffix() != *f)
                .unwrap_or(caps.formats[0]);
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: settings.output_resolution.x.max(1),
                height: settings.output_resolution.y.max(1),
                present_mode: if settings.vsync {
                    wgpu::PresentMode::AutoVsync
                } else {
                    wgpu::PresentMode::AutoNoVsync
                },
                desired_maximum_frame_latency: 2,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                color_space: Default::default(),
            };
            surface.configure(&device, &config);
            let present_pipeline =
                fullscreen_pipeline(&device, "present", &tonemap_module, &tonemap_layout, format);
            Surface {
                surface,
                config,
                present_pipeline,
            }
        });

        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let render_res = upscale::render_resolution(
            settings.output_resolution,
            settings.upscaler,
            settings.quality,
        );
        let targets = Targets::new(&device, render_res, settings.output_resolution);

        let mut r = Self {
            device,
            queue,
            lost,
            adapter_info,
            ray_query: want_rt,
            settings,
            chunks: Default::default(),
            globals,
            sampler,
            globals_layout,
            tex2_layout,
            tex3_layout,
            scene_pipeline,
            sky_pipeline,
            scene_rt_pipeline,
            taau_pipeline,
            tonemap_pipeline,
            targets,
            surface,
            tlas: None,
            tlas_capacity: 0,
            pending_blas: Vec::new(),
            tlas_dirty: false,
            history_index: 0,
            history_valid: false,
        };
        r.configure(settings)?;
        Ok(r)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn resize_targets(&mut self) {
        let s = self.settings;
        let render_res = upscale::render_resolution(s.output_resolution, s.upscaler, s.quality);
        if render_res != self.targets.render_res || s.output_resolution != self.targets.output_res {
            self.targets = Targets::new(&self.device, render_res, s.output_resolution);
            self.history_valid = false;
        }
        if let Some(surf) = &mut self.surface {
            let (w, h) = (s.output_resolution.x.max(1), s.output_resolution.y.max(1));
            if surf.config.width != w || surf.config.height != h {
                surf.config.width = w;
                surf.config.height = h;
                surf.surface.configure(&self.device, &surf.config);
            }
        }
    }

    /// Builds pending BLASes and (re)builds the TLAS from all chunk BLASes.
    fn update_acceleration_structures(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.ray_query || (!self.tlas_dirty && self.pending_blas.is_empty()) {
            return;
        }
        let count = self.chunks.values().filter(|c| c.blas.is_some()).count() as u32;
        if self.tlas.is_none() || count > self.tlas_capacity {
            self.tlas_capacity = count.max(64).next_power_of_two();
            self.tlas = Some(self.device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("chunks"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                max_instances: self.tlas_capacity,
            }));
        }
        let tlas = self.tlas.as_mut().expect("created above");
        let max = self.tlas_capacity as usize;
        let mut positions: Vec<&ChunkPos> = self.chunks.keys().collect();
        positions.sort_unstable();
        let mut i = 0;
        for p in &positions {
            if let Some(blas) = &self.chunks[*p].blas {
                tlas[i] = Some(wgpu::TlasInstance::from_blas_untransformed(blas));
                i += 1;
            }
        }
        for slot in i..max {
            tlas[slot] = None;
        }
        let sizes: Vec<(ChunkPos, wgpu::BlasTriangleGeometrySizeDescriptor)> = self
            .pending_blas
            .iter()
            .filter_map(|p| {
                self.chunks
                    .get(p)
                    .filter(|c| c.blas.is_some())
                    .map(|c| (*p, blas_size(c)))
            })
            .collect();
        let entries: Vec<wgpu::BlasBuildEntry<'_>> = sizes
            .iter()
            .map(|(p, size)| {
                let c = &self.chunks[p];
                wgpu::BlasBuildEntry {
                    blas: c.blas.as_ref().expect("filtered"),
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                        wgpu::BlasTriangleGeometry {
                            size,
                            vertex_buffer: &c.vertices,
                            first_vertex: 0,
                            vertex_stride: std::mem::size_of::<Vertex>() as u64,
                            index_buffer: Some(&c.indices),
                            first_index: Some(0),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                }
            })
            .collect();
        encoder.build_acceleration_structures(entries.iter(), std::iter::once(&*tlas));
        self.pending_blas.clear();
        self.tlas_dirty = false;
    }

    fn write_globals(&self, frame: &FrameInputs) {
        let s = &self.settings;
        let out = s.output_resolution.as_vec2();
        let rr = self.targets.render_res.as_vec2();
        let aspect = out.x / out.y.max(1.0);
        let cam = &frame.camera;
        let view = cam.view();
        let unjittered = cam.projection(aspect) * view;
        let jittered = cam.jittered_projection(aspect, frame.jitter, rr) * view;
        let rt_shadows = self.ray_query && self.tlas.is_some() && s.path != RenderPath::Raster;
        let g = Globals {
            view_proj: jittered.to_cols_array_2d(),
            view_proj_unjittered: unjittered.to_cols_array_2d(),
            prev_view_proj: if frame.reset_history {
                unjittered
            } else {
                frame.prev_view_proj
            }
            .to_cols_array_2d(),
            inv_view_proj: unjittered.inverse().to_cols_array_2d(),
            camera_pos: cam.position.extend(1.0).to_array(),
            sun_dir: Vec3::new(0.35, 0.85, 0.4)
                .normalize()
                .extend(if rt_shadows { 1.0 } else { 0.0 })
                .to_array(),
            sky_zenith: Vec4::new(0.25, 0.45, 0.85, 1.0).to_array(),
            sky_horizon: Vec4::new(0.85, 0.9, 1.0, 1.0).to_array(),
            params: [256.0, rr.x, rr.y, frame.frame_index as f32],
            taa: [
                frame.jitter.x,
                frame.jitter.y,
                0.1,
                if frame.reset_history || !self.history_valid {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));
    }

    fn bind(
        &self,
        layout: &wgpu::BindGroupLayout,
        views: &[&wgpu::TextureView],
    ) -> wgpu::BindGroup {
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = views
            .iter()
            .enumerate()
            .map(|(i, v)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::TextureView(v),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: views.len() as u32,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }
}

fn blas_size(c: &GpuChunk) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: (c.vertices.size() / std::mem::size_of::<Vertex>() as u64) as u32,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(c.index_count),
        // Translucent blocks still cast shadows in this simple model.
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    }
}

fn color_attachment(
    view: &wgpu::TextureView,
    clear: bool,
) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: if clear {
                wgpu::LoadOp::Clear(wgpu::Color::BLACK)
            } else {
                wgpu::LoadOp::Load
            },
            store: wgpu::StoreOp::Store,
        },
    })
}

impl RenderBackend for GpuRenderer {
    fn caps(&self) -> RenderCaps {
        #[cfg_attr(not(feature = "dlss"), allow(unused_mut))]
        let mut upscalers = vec![UpscalerKind::Taau];
        #[cfg(feature = "dlss")]
        if crate::dlss::available(&self.adapter_info.name, self.adapter_info.vendor) {
            upscalers.push(UpscalerKind::Dlss);
        }
        RenderCaps {
            backend: format!("wgpu/{:?}", self.adapter_info.backend).to_lowercase(),
            adapter: self.adapter_info.name.clone(),
            hardware_ray_tracing: self.ray_query,
            upscalers,
            frame_generation: false,
            ray_reconstruction: false,
        }
    }

    fn configure(&mut self, settings: RenderSettings) -> Result<()> {
        crate::validate_settings(&settings, &self.caps())?;
        if settings.path == RenderPath::PathTraced {
            return Err(Error::BackendUnavailable(
                "path_traced is not implemented yet; use `hybrid` (ray-traced shadows)".into(),
            ));
        }
        if settings.upscaler == UpscalerKind::Dlss {
            return Err(Error::BackendUnavailable(
                "DLSS evaluation needs the NVIDIA Streamline SDK, which is not linked in this build (see cubler-render/src/dlss.rs)"
                    .into(),
            ));
        }
        self.settings = settings;
        self.resize_targets();
        Ok(())
    }

    fn settings(&self) -> RenderSettings {
        self.settings
    }

    fn upload_chunk(&mut self, pos: ChunkPos, mesh: &ChunkMesh) {
        if mesh.is_empty() {
            self.remove_chunk(pos);
            return;
        }
        let vertices: Vec<Vertex> = (0..mesh.positions.len())
            .map(|i| Vertex {
                pos: mesh.positions[i],
                normal: mesh.normals[i],
                color: mesh.colors[i],
                emission: mesh.emission[i],
            })
            .collect();
        let rt = self.ray_query;
        let (vbuf, ibuf) = match self.create_chunk_buffers(&vertices, &mesh.indices, rt) {
            Ok(b) => b,
            Err(e) if rt => {
                // Ray-tracing inputs were rejected: keep rendering, just without RT.
                eprintln!(
                    "cubler: disabling hardware ray tracing, BLAS input buffer rejected: {e}"
                );
                self.disable_ray_tracing();
                match self.create_chunk_buffers(&vertices, &mesh.indices, false) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("cubler: chunk {pos:?} upload failed: {e}");
                        return;
                    }
                }
            }
            Err(e) => {
                eprintln!("cubler: chunk {pos:?} upload failed: {e}");
                return;
            }
        };
        let rt = self.ray_query;
        let mut chunk = GpuChunk {
            vertices: vbuf,
            indices: ibuf,
            index_count: mesh.indices.len() as u32,
            triangles: mesh.triangle_count() as u64,
            blas: None,
        };
        if rt {
            let size = blas_size(&chunk);
            chunk.blas = Some(self.device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("chunk"),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size],
                },
            ));
            self.pending_blas.push(pos);
            self.tlas_dirty = true;
        }
        self.chunks.insert(pos, chunk);
    }

    fn remove_chunk(&mut self, pos: ChunkPos) {
        if self.chunks.remove(&pos).is_some_and(|c| c.blas.is_some()) {
            self.tlas_dirty = true;
        }
    }

    fn render(&mut self, frame: &FrameInputs) -> Result<FrameStats> {
        if let Some(reason) = self.lost_reason() {
            return Err(Error::BackendUnavailable(format!(
                "GPU device lost: {reason}"
            )));
        }
        let started = std::time::Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.update_acceleration_structures(&mut encoder);
        self.write_globals(frame);

        let use_rt = self.settings.path != RenderPath::Raster && self.tlas.is_some();
        let globals_bg = match (&self.scene_rt_pipeline, &self.tlas, use_rt) {
            (Some((_, _, layout)), Some(tlas), true) => {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("globals+tlas"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.globals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: tlas.as_binding(),
                        },
                    ],
                })
            }
            _ => self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("globals"),
                layout: &self.globals_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.globals.as_entire_binding(),
                }],
            }),
        };
        let plain_globals = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &self.globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.globals.as_entire_binding(),
            }],
        });
        let (scene, sky) = match (&self.scene_rt_pipeline, use_rt) {
            (Some((s, k, _)), true) => (s, k),
            _ => (&self.scene_pipeline, &self.sky_pipeline),
        };

        // 1. Scene: sky, then chunks (front-to-back would help; not needed yet).
        let mut triangles = 0;
        {
            let t = &self.targets;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[
                    color_attachment(&t.color, true),
                    color_attachment(&t.motion, true),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(&globals_bg), &[]);
            pass.set_pipeline(sky);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(scene);
            for c in self.chunks.values() {
                pass.set_vertex_buffer(0, c.vertices.slice(..));
                pass.set_index_buffer(c.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..c.index_count, 0, 0..1);
                triangles += c.triangles;
            }
        }

        // 2. Temporal upscale (or pass the render-res colour straight to tonemapping).
        let temporal = self.settings.upscaler == UpscalerKind::Taau;
        let resolved: &wgpu::TextureView = if temporal {
            let (prev, next) = (self.history_index, 1 - self.history_index);
            let inputs = self.bind(
                &self.tex3_layout,
                &[
                    &self.targets.color,
                    &self.targets.motion,
                    &self.targets.history[prev],
                ],
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taau"),
                color_attachments: &[color_attachment(&self.targets.history[next], false)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.taau_pipeline);
            pass.set_bind_group(0, Some(&plain_globals), &[]);
            pass.set_bind_group(1, Some(&inputs), &[]);
            pass.draw(0..3, 0..1);
            &self.targets.history[next]
        } else {
            &self.targets.color
        };

        // 3. Tonemap to the output texture and, if there is a window, to the swapchain.
        let tonemap_inputs = self.bind(&self.tex2_layout, &[resolved]);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap"),
                color_attachments: &[color_attachment(&self.targets.output_view, false)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, Some(&plain_globals), &[]);
            pass.set_bind_group(1, Some(&tonemap_inputs), &[]);
            pass.draw(0..3, 0..1);
        }
        let mut frame_tex = None;
        if let Some(surf) = &self.surface {
            match surf.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(tex)
                | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
                    let v = view(&tex.texture);
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("present"),
                            color_attachments: &[color_attachment(&v, false)],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        pass.set_pipeline(&surf.present_pipeline);
                        pass.set_bind_group(0, Some(&plain_globals), &[]);
                        pass.set_bind_group(1, Some(&tonemap_inputs), &[]);
                        pass.draw(0..3, 0..1);
                    }
                    frame_tex = Some(tex);
                }
                other => {
                    // Lost/outdated surfaces are reconfigured next frame.
                    let _ = other;
                    surf.surface.configure(&self.device, &surf.config);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
        if let Some(tex) = frame_tex {
            self.queue.present(tex);
        }
        if temporal {
            self.history_index = 1 - self.history_index;
            self.history_valid = true;
        }
        Ok(FrameStats {
            frame_index: frame.frame_index,
            chunks_drawn: self.chunks.len() as u32,
            triangles,
            render_resolution: self.targets.render_res,
            output_resolution: self.targets.output_res,
            gpu_time_ms: started.elapsed().as_secs_f32() * 1000.0,
        })
    }

    fn read_output(&mut self) -> Option<Result<(UVec2, Vec<u8>)>> {
        Some(self.read_output_rgba())
    }
}

impl GpuRenderer {
    /// Copies the last rendered output (sRGB RGBA8) back to the CPU.
    pub fn read_output_rgba(&mut self) -> Result<(UVec2, Vec<u8>)> {
        let size = self.targets.output_res;
        let unpadded = size.x * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * size.y) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.targets.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(size.y),
                },
            },
            wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Internal(format!("GPU poll: {e}")))?;
        rx.recv()
            .map_err(|e| Error::Internal(format!("readback: {e}")))?
            .map_err(|e| Error::Internal(format!("readback map: {e}")))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| Error::Internal(format!("readback view: {e}")))?;
        let mut out = Vec::with_capacity((unpadded * size.y) as usize);
        for row in data.chunks(padded as usize) {
            out.extend_from_slice(&row[..unpadded as usize]);
        }
        drop(data);
        buffer.unmap();
        Ok((size, out))
    }

    /// Creates and fills a chunk's vertex and index buffers inside an error scope, so a
    /// rejected buffer becomes an `Err` instead of a panic.
    fn create_chunk_buffers(
        &self,
        vertices: &[Vertex],
        indices: &[u32],
        rt: bool,
    ) -> std::result::Result<(wgpu::Buffer, wgpu::Buffer), String> {
        let extra = if rt {
            wgpu::BufferUsages::BLAS_INPUT
        } else {
            wgpu::BufferUsages::empty()
        };
        let scopes = [
            self.device.push_error_scope(wgpu::ErrorFilter::Validation),
            self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory),
            self.device.push_error_scope(wgpu::ErrorFilter::Internal),
        ];
        let make = |label, bytes: &[u8], usage| {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: usage | extra | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buf, 0, bytes);
            buf
        };
        let v = make(
            "chunk vertices",
            bytemuck::cast_slice(vertices),
            wgpu::BufferUsages::VERTEX,
        );
        let i = make(
            "chunk indices",
            bytemuck::cast_slice(indices),
            wgpu::BufferUsages::INDEX,
        );
        let mut first = None;
        for scope in scopes.into_iter().rev() {
            if let Some(e) = pollster::block_on(scope.pop()) {
                first.get_or_insert(e);
            }
        }
        match first {
            Some(e) => Err(e.to_string()),
            None => match self.lost_reason() {
                Some(l) => Err(format!("GPU device lost: {l}")),
                None => Ok((v, i)),
            },
        }
    }

    /// Why the device was lost, if it was.
    pub fn lost_reason(&self) -> Option<String> {
        self.lost.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Falls back to raster-only rendering (after a ray-tracing resource was rejected).
    fn disable_ray_tracing(&mut self) {
        self.ray_query = false;
        self.scene_rt_pipeline = None;
        self.tlas = None;
        self.pending_blas.clear();
        for c in self.chunks.values_mut() {
            c.blas = None;
        }
        if self.settings.path != RenderPath::Raster {
            self.settings.path = RenderPath::Raster;
        }
    }

    /// Whether ray queries (hardware RT) are active on this device.
    pub fn ray_tracing(&self) -> bool {
        self.ray_query
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Camera;
    use cubler_core::math::{IVec3, Mat4, Vec2};
    use cubler_voxel::{World, mesh_chunk};

    /// GPU tests skip (pass) on machines without any adapter; CI installs lavapipe.
    fn renderer(settings: RenderSettings) -> Option<GpuRenderer> {
        match GpuRenderer::new_headless(settings) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    fn scene() -> World {
        let mut w = World::default();
        cubler_voxel::terrain::flat(&mut w, 48, 2);
        // Floating roof that casts a shadow on the ground around (0, 0, 0).
        let stone = w.registry.id("stone").unwrap();
        w.fill(IVec3::new(-6, 8, -6), IVec3::new(6, 8, 6), stone);
        w
    }

    fn draw(r: &mut GpuRenderer, w: &World, frames: u64) -> (UVec2, Vec<u8>) {
        for (p, _) in w.chunks() {
            r.upload_chunk(p, &mesh_chunk(w, p));
        }
        // Looking +z from the -z side, where the roof's shadow falls (the sun is at +x,+y,+z).
        let camera = Camera {
            position: Vec3::new(0.5, 30.0, -30.0),
            yaw: std::f32::consts::PI,
            pitch: -0.8,
            ..Default::default()
        };
        let mut prev = Mat4::IDENTITY;
        for f in 0..frames {
            let s = r.settings();
            let rr = upscale::render_resolution(s.output_resolution, s.upscaler, s.quality);
            let jitter = if s.upscaler == UpscalerKind::None {
                Vec2::ZERO
            } else {
                upscale::jitter(f, rr, s.output_resolution)
            };
            r.render(&FrameInputs {
                frame_index: f,
                camera,
                prev_view_proj: prev,
                jitter,
                render_resolution: rr,
                alpha: 0.0,
                reset_history: f == 0,
            })
            .unwrap();
            prev = camera.view_proj(s.output_resolution.x as f32 / s.output_resolution.y as f32);
        }
        r.read_output_rgba().unwrap()
    }

    fn px(img: &(UVec2, Vec<u8>), x: u32, y: u32) -> [u8; 3] {
        let i = ((y * img.0.x + x) * 4) as usize;
        [img.1[i], img.1[i + 1], img.1[i + 2]]
    }

    fn settings(w: u32, h: u32) -> RenderSettings {
        RenderSettings {
            output_resolution: UVec2::new(w, h),
            ..Default::default()
        }
    }

    #[test]
    fn raster_renders_sky_and_ground() {
        let Some(mut r) = renderer(settings(160, 90)) else {
            return;
        };
        let img = draw(&mut r, &scene(), 1);
        let (top, bottom) = (px(&img, 80, 2), px(&img, 10, 85));
        assert!(top[2] > 150 && top[2] > top[0], "sky: {top:?}");
        assert!(
            bottom[1] > bottom[2] && bottom[1] > bottom[0],
            "grass: {bottom:?}"
        );
    }

    #[test]
    fn falls_back_to_raster_when_ray_tracing_is_disabled() {
        let Some(mut r) = renderer(settings(64, 36)) else {
            return;
        };
        let w = scene();
        draw(&mut r, &w, 1);
        r.disable_ray_tracing();
        assert!(!r.caps().hardware_ray_tracing);
        let img = draw(&mut r, &w, 1);
        let bottom = px(&img, 5, 34);
        assert!(bottom[1] > bottom[2], "still renders: {bottom:?}");
    }

    #[test]
    fn taau_upscales_to_output_resolution() {
        let mut s = settings(160, 90);
        s.upscaler = UpscalerKind::Taau;
        s.quality = crate::UpscaleQuality::Performance;
        let Some(mut r) = renderer(s) else { return };
        let img = draw(&mut r, &scene(), 8);
        assert_eq!(img.0, UVec2::new(160, 90));
        assert_eq!(r.targets.render_res, UVec2::new(80, 45));
        let bottom = px(&img, 10, 85);
        assert!(bottom[1] > bottom[2], "grass after TAAU: {bottom:?}");
    }

    #[cfg(feature = "rtx")]
    #[test]
    fn ray_traced_shadows_darken_ground_under_roof() {
        let Some(mut r) = renderer(settings(160, 90)) else {
            return;
        };
        if !r.ray_tracing() {
            eprintln!("skipping: adapter has no ray query support");
            return;
        }
        let w = scene();
        let raster = draw(&mut r, &w, 1);
        let mut s = r.settings();
        s.path = RenderPath::Hybrid;
        r.configure(s).unwrap();
        let hybrid = draw(&mut r, &w, 1);
        if let Ok(dir) = std::env::var("CUBLER_TEST_IMAGES") {
            for (name, img) in [("raster", &raster), ("hybrid", &hybrid)] {
                let png = crate::software::encode_png(&img.1, img.0.x, img.0.y).unwrap();
                std::fs::write(format!("{dir}/{name}.png"), png).unwrap();
            }
        }
        let luma = |p: [u8; 3]| p.iter().map(|&c| c as u32).sum::<u32>();
        // Count pixels noticeably darker with RT shadows on.
        let darker = (0..90)
            .flat_map(|y| (0..160).map(move |x| (x, y)))
            .filter(|&(x, y)| luma(px(&hybrid, x, y)) + 60 < luma(px(&raster, x, y)))
            .count();
        assert!(
            darker > 300,
            "expected a visible shadow, {darker} pixels darker"
        );
    }
}
