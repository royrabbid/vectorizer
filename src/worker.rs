//! Background threads: one traces (owning the VTracer session so the expensive
//! segmentation is cached between slider changes), one rasterises previews.
//! Both always work on the newest request and drop stale ones.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Instant;

use vtracer::{CancelToken, ColorImage, Config, Phase, Segmentation, Session, VectorDoc};

use crate::gpu::Gpu;
use crate::regions::{Device, PaletteFrontend};
use crate::settings::FastRegions;

pub enum TraceRequest {
    Load { id: u64, path: PathBuf },
    Render {
        job: u64,
        cfg: Config,
        /// Limit the result to this many colours, chosen from the image.
        palette_size: Option<usize>,
        /// Drop anti-aliasing shades from the chosen palette (palette::drop_blends).
        merge_blends: bool,
        /// Refine edges after tracing.
        refine: Option<crate::refine::Params>,
        /// Find colour regions with the fast finder instead of the engine.
        fast: Option<FastRegions>,
        cancel: CancelToken,
    },
}

pub enum TraceResponse {
    Loaded {
        id: u64,
        path: PathBuf,
        width: usize,
        height: usize,
        rgba: Vec<u8>,
    },
    LoadFailed { path: PathBuf, msg: String },
    Progress { job: u64, phase: Phase, fraction: f32 },
    /// `device` says where the colour regions were found.
    Done { job: u64, doc: VectorDoc, secs: f32, device: String },
    Failed { job: u64, msg: String },
}

pub struct RasterRequest {
    pub key: u64,
    pub svg: String,
    pub width: u32,
    pub height: u32,
}

pub struct RasterResponse {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    /// Premultiplied RGBA.
    pub rgba: Vec<u8>,
}

/// Take the newest message, discarding older queued ones of the same kind.
/// Load requests are never skipped.
fn newest_trace(first: TraceRequest, rx: &Receiver<TraceRequest>) -> Vec<TraceRequest> {
    let mut out = vec![first];
    while let Ok(next) = rx.try_recv() {
        if matches!(next, TraceRequest::Render { .. })
            && matches!(out.last(), Some(TraceRequest::Render { .. }))
        {
            out.pop();
        }
        out.push(next);
    }
    out
}

pub fn spawn_tracer(repaint: eframe::egui::Context) -> (Sender<TraceRequest>, Receiver<TraceResponse>) {
    let (req_tx, req_rx) = channel::<TraceRequest>();
    let (resp_tx, resp_rx) = channel::<TraceResponse>();
    thread::Builder::new()
        .name("tracer".into())
        .spawn(move || {
            let mut session: Option<Session> = None;
            // Palettes already chosen for the current image, by size.
            let mut palettes: HashMap<(usize, bool), Vec<vtracer::Color>> = HashMap::new();
            // The GPU opened last (by requested name), or why it could not be.
            let mut gpu: Option<(Option<String>, Result<Arc<Gpu>, String>)> = None;
            // Fast-finder regions for the current image, reused while only
            // curve settings change: (palette, min area, smoothing).
            type Key = (Vec<(u8, u8, u8)>, u32, crate::regions::Smooth);
            let mut regions: Option<(Key, Segmentation)> = None;
            while let Ok(first) = req_rx.recv() {
                for req in newest_trace(first, &req_rx) {
                    let resp = match req {
                        TraceRequest::Load { id, path } => match image::open(&path) {
                            Ok(img) => {
                                let rgba = img.to_rgba8();
                                let (w, h) = (rgba.width() as usize, rgba.height() as usize);
                                let pixels = rgba.into_raw();
                                palettes.clear();
                                regions = None;
                                session = Some(Session::new(ColorImage {
                                    pixels: pixels.clone(),
                                    width: w,
                                    height: h,
                                }));
                                TraceResponse::Loaded { id, path, width: w, height: h, rgba: pixels }
                            }
                            Err(e) => TraceResponse::LoadFailed { path, msg: e.to_string() },
                        },
                        TraceRequest::Render { job, mut cfg, palette_size, merge_blends, refine, fast, cancel } => {
                            let Some(s) = session.as_mut() else { continue };
                            let palette_size = fast.as_ref().map(|f| f.palette_size).or(palette_size);
                            if let Some(k) = palette_size {
                                cfg.palette = palettes
                                    .entry((k, merge_blends))
                                    .or_insert_with(|| {
                                        let p = crate::palette::choose(s.image(), k);
                                        if merge_blends { crate::palette::drop_blends(s.image(), &p) } else { p }
                                    })
                                    .clone();
                            }
                            if cancel.is_cancelled() {
                                continue;
                            }
                            let start = Instant::now();
                            let tx = resp_tx.clone();
                            let ctx = repaint.clone();
                            let mut on_progress = move |p: vtracer::Progress| {
                                let _ = tx.send(TraceResponse::Progress {
                                    job,
                                    phase: p.phase,
                                    fraction: p.fraction as f32,
                                });
                                ctx.request_repaint();
                            };
                            let mut device = "CPU (classic clustering)".to_string();
                            let result = match &fast {
                                None => s.render_with_progress(&cfg, &cancel, &mut on_progress),
                                Some(f) => {
                                    let dev = match &f.gpu {
                                        None => {
                                            device = "CPU (all cores)".into();
                                            Device::Cpu
                                        }
                                        Some(name) => {
                                            if gpu.as_ref().is_none_or(|(n, _)| n != name) {
                                                gpu = Some((name.clone(), Gpu::open(name.as_deref()).map(Arc::new)));
                                            }
                                            match &gpu.as_ref().unwrap().1 {
                                                Ok(g) => {
                                                    device = format!("GPU ({})", g.info.name);
                                                    Device::Gpu(g.clone())
                                                }
                                                Err(e) => {
                                                    device = format!("CPU (GPU unavailable: {e})");
                                                    Device::Cpu
                                                }
                                            }
                                        }
                                    };
                                    let key: Key = (
                                        cfg.palette.iter().map(|c| (c.r, c.g, c.b)).collect(),
                                        f.min_area,
                                        f.smooth,
                                    );
                                    match cfg.build() {
                                        Err(e) => Err(e),
                                        Ok(mut p) => {
                                            if regions.as_ref().is_none_or(|(k, _)| *k != key) {
                                                p.frontend = Box::new(PaletteFrontend {
                                                    palette: cfg.palette.clone(),
                                                    min_area: f.min_area,
                                                    smooth: f.smooth,
                                                    device: dev,
                                                });
                                                on_progress(vtracer::Progress { phase: Phase::Segment, fraction: 0.0 });
                                                match p.segment_with_progress(s.image(), &cancel, &mut on_progress) {
                                                    Ok(seg) => regions = Some((key, seg)),
                                                    Err(e) => {
                                                        regions = None;
                                                        if matches!(e, vtracer::Error::Cancelled) {
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                            match &regions {
                                                Some((_, seg)) => p.finish_with_progress(seg, &cancel, &mut on_progress),
                                                None => Err(vtracer::Error::Cancelled),
                                            }
                                        }
                                    }
                                }
                            };
                            match result {
                                Ok(doc) if cancel.is_cancelled() => {
                                    let _ = doc;
                                    continue;
                                }
                                Ok(doc) => TraceResponse::Done {
                                    job,
                                    doc: match &refine {
                                        Some(prm) => crate::refine::refine(&doc, s.image(), prm),
                                        None => doc,
                                    },
                                    secs: start.elapsed().as_secs_f32(),
                                    device,
                                },
                                Err(vtracer::Error::Cancelled) => continue,
                                Err(e) => TraceResponse::Failed { job, msg: e.to_string() },
                            }
                        }
                    };
                    if resp_tx.send(resp).is_err() {
                        return;
                    }
                    repaint.request_repaint();
                }
            }
        })
        .expect("spawn tracer thread");
    (req_tx, resp_rx)
}

pub fn spawn_rasterizer(
    repaint: eframe::egui::Context,
) -> (Sender<RasterRequest>, Receiver<RasterResponse>) {
    let (req_tx, req_rx) = channel::<RasterRequest>();
    let (resp_tx, resp_rx) = channel::<RasterResponse>();
    thread::Builder::new()
        .name("rasterizer".into())
        .spawn(move || {
            let opts = resvg::usvg::Options::default();
            while let Ok(mut req) = req_rx.recv() {
                while let Ok(newer) = req_rx.try_recv() {
                    req = newer;
                }
                let Ok(tree) = resvg::usvg::Tree::from_str(&req.svg, &opts) else { continue };
                let Some(mut pixmap) = resvg::tiny_skia::Pixmap::new(req.width.max(1), req.height.max(1))
                else {
                    continue;
                };
                let size = tree.size();
                let sx = req.width as f32 / size.width();
                let sy = req.height as f32 / size.height();
                resvg::render(
                    &tree,
                    resvg::tiny_skia::Transform::from_scale(sx, sy),
                    &mut pixmap.as_mut(),
                );
                let resp = RasterResponse {
                    key: req.key,
                    width: pixmap.width(),
                    height: pixmap.height(),
                    rgba: pixmap.take(),
                };
                if resp_tx.send(resp).is_err() {
                    return;
                }
                repaint.request_repaint();
            }
        })
        .expect("spawn rasterizer thread");
    (req_tx, resp_rx)
}
