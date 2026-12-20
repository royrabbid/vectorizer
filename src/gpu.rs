//! GPU compute for the colour-region steps in regions.rs (smoothing and
//! palette assignment), through wgpu (Vulkan, or OpenGL as a fallback): the
//! same library the window already draws with.

use std::sync::mpsc;

use eframe::wgpu;
use wgpu::util::DeviceExt;
use vtracer::{Color, ColorImage};

use crate::regions::{self, Smooth};

const SHADER: &str = r#"
struct Params {
    w: u32,
    h: u32,
    radius: i32,
    npal: u32,
    inv_space: f32,
    inv_range: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn bilateral(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) { return; }
    let i = id.y * P.w + id.x;
    let c = src[i];
    if (c.w == 0.0) { dst[i] = c; return; }
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -P.radius; dy <= P.radius; dy++) {
        let yy = i32(id.y) + dy;
        if (yy < 0 || yy >= i32(P.h)) { continue; }
        for (var dx = -P.radius; dx <= P.radius; dx++) {
            let xx = i32(id.x) + dx;
            if (xx < 0 || xx >= i32(P.w)) { continue; }
            let q = src[u32(yy) * P.w + u32(xx)];
            if (q.w == 0.0) { continue; }
            let d = q.xyz - c.xyz;
            let wt = exp(-f32(dx * dx + dy * dy) * P.inv_space - dot(d, d) * P.inv_range);
            acc += q.xyz * wt;
            wsum += wt;
        }
    }
    dst[i] = vec4<f32>(acc / wsum, 1.0);
}

@group(0) @binding(3) var<storage, read> pal: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;

@compute @workgroup_size(16, 16)
fn assign(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) { return; }
    let i = id.y * P.w + id.x;
    let p = src[i];
    if (p.w == 0.0) { labels[i] = 65535u; return; }
    var best = 3.4e38;
    var bi = 0u;
    for (var k = 0u; k < P.npal; k++) {
        let d = pal[k].xyz - p.xyz;
        let e = dot(d, d);
        if (e < best) { best = e; bi = k; }
    }
    labels[i] = bi;
}
"#;

/// A GPU the app can use.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    /// "Vulkan", "OpenGL"...
    pub backend: String,
    /// "Dedicated", "Integrated"...
    pub kind: String,
}

impl GpuInfo {
    pub fn label(&self) -> String {
        format!("{} ({}, {})", self.name, self.kind, self.backend)
    }
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// Vulkan/Metal/DirectX 12 adapters; OpenGL only when there are none (the
/// same card often shows up under both, with different names).
fn adapters(inst: &wgpu::Instance) -> Vec<wgpu::Adapter> {
    let primary = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::PRIMARY));
    let real = |v: Vec<wgpu::Adapter>| -> Vec<wgpu::Adapter> {
        v.into_iter().filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu).collect()
    };
    let primary = real(primary);
    if !primary.is_empty() {
        return primary;
    }
    real(pollster::block_on(inst.enumerate_adapters(wgpu::Backends::GL)))
}

fn info(a: &wgpu::Adapter) -> GpuInfo {
    let i = a.get_info();
    let kind = match i.device_type {
        wgpu::DeviceType::DiscreteGpu => "Dedicated",
        wgpu::DeviceType::IntegratedGpu => "Integrated",
        wgpu::DeviceType::VirtualGpu => "Virtual",
        wgpu::DeviceType::Cpu => "Software",
        wgpu::DeviceType::Other => "Other",
    };
    let backend = match i.backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DirectX 12",
        wgpu::Backend::Gl => "OpenGL",
        _ => "Other",
    };
    GpuInfo { name: i.name, backend: backend.into(), kind: kind.into() }
}

/// Real GPUs (software renderers left out), dedicated first, one entry per
/// GPU (Vulkan preferred over OpenGL for the same card).
pub fn available() -> Vec<GpuInfo> {
    let inst = instance();
    let adapters = adapters(&inst);
    let mut out: Vec<GpuInfo> = Vec::new();
    let mut all: Vec<GpuInfo> = adapters.iter().map(info).filter(|g| g.kind != "Software").collect();
    let rank = |g: &GpuInfo| (g.kind != "Dedicated", g.backend != "Vulkan");
    all.sort_by_key(rank);
    for g in all {
        if !out.iter().any(|o| o.name == g.name) {
            out.push(g);
        }
    }
    out
}

pub struct Gpu {
    pub info: GpuInfo,
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bilateral: wgpu::ComputePipeline,
    assign: wgpu::ComputePipeline,
    max_buffer: u64,
}

impl Gpu {
    /// Open the GPU named `name` (or the first available one).
    pub fn open(name: Option<&str>) -> Result<Gpu, String> {
        // The instance must outlive the adapter and device made from it.
        let inst = instance();
        let adapters = adapters(&inst);
        let mut candidates: Vec<&wgpu::Adapter> =
            adapters.iter().filter(|a| info(a).kind != "Software").collect();
        candidates.sort_by_key(|a| {
            let g = info(a);
            (name.is_some_and(|n| g.name != n), g.kind != "Dedicated", g.backend != "Vulkan")
        });
        let adapter = *candidates.first().ok_or("no GPU found")?;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vectorizer"),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("regions"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let bilateral = pipe("bilateral");
        let assign = pipe("assign");
        let max_buffer = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size as _) as u64;
        Ok(Gpu { info: info(adapter), _instance: inst.clone(), device, queue, bilateral, assign, max_buffer })
    }

    /// Smooth and assign palette labels on the GPU (see regions::labels_cpu).
    pub fn labels(&self, img: &ColorImage, palette: &[Color], s: Smooth) -> Result<Vec<u16>, String> {
        let (w, h) = (img.width as u32, img.height as u32);
        let n = (w * h) as u64;
        if n * 16 > self.max_buffer {
            return Err(format!("image too large for this GPU's buffers ({w}x{h})"));
        }
        let t0 = std::time::Instant::now();
        let lab = regions::to_lab(img);
        let t_lab = t0.elapsed();
        let pal = regions::palette_lab(palette);
        let r = s.radius as i32;
        let params: [u32; 8] = [
            w,
            h,
            r as u32,
            pal.len() as u32,
            (1.0 / (2.0 * (r as f32 / 1.5).max(0.5).powi(2))).to_bits(),
            (1.0 / (2.0 * s.range * s.range)).to_bits(),
            0,
            0,
        ];
        let d = &self.device;
        let bytes = |v: &[[f32; 4]]| -> Vec<u8> { v.iter().flatten().flat_map(|f| f.to_le_bytes()).collect() };
        let uniform = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &params.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let a = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pixels a"),
            contents: &bytes(&lab),
            usage: storage,
        });
        let b = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixels b"),
            size: n * 16,
            usage: storage,
            mapped_at_creation: false,
        });
        let palbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: &bytes(&pal),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let labels = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("labels"),
            size: n * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: n * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let groups = (w.div_ceil(16), h.div_ceil(16));
        let mut enc = d.create_command_encoder(&Default::default());
        let passes = if s.radius == 0 { 0 } else { s.passes };
        let (mut from, mut to) = (&a, &b);
        for _ in 0..passes {
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.bilateral.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: from.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: to.as_entire_binding() },
                ],
            });
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.bilateral);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            drop(pass);
            std::mem::swap(&mut from, &mut to);
        }
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.assign.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: from.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: palbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: labels.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.assign);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        drop(pass);
        enc.copy_buffer_to_buffer(&labels, 0, &readback, 0, n * 4);
        self.queue.submit([enc.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let out = data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u16)
            .collect();
        drop(data);
        readback.unmap();
        if std::env::var("VECTORIZER_PROFILE").is_ok() {
            eprintln!("  gpu: to_lab {:?} total {:?}", t_lab, t0.elapsed());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn list_and_open() {
        if std::env::var("VECTORIZER_GPU_TEST").is_err() {
            return;
        }
        for g in super::available() {
            println!("found {}", g.label());
            match super::Gpu::open(Some(&g.name)) {
                Ok(gpu) => println!("  opened {}", gpu.info.label()),
                Err(e) => println!("  open failed: {e}"),
            }
        }
    }
}
