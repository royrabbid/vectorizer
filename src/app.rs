use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Sense, TextureHandle, TextureOptions, Vec2,
};
use vtracer::{CancelToken, FitMode, Phase, VectorDoc};

use crate::doc::{self, Edit, Rgb, Swatch};
use crate::gpu::GpuInfo;
use crate::history::History;
use crate::prefs::Prefs;
use crate::settings::{self, EdgeFit, Kind, Preset, Settings};
use crate::worker::{self, RasterRequest, RasterResponse, TraceRequest, TraceResponse};

const DEBOUNCE: Duration = Duration::from_millis(250);
const MAX_RASTER: f32 = 4096.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    SideBySide,
    Result,
    Original,
    Overlay,
}

/// What undo restores: the trace settings and the palette edits.
#[derive(Clone, PartialEq)]
struct Snapshot {
    settings: Settings,
    edits: HashMap<Rgb, Edit>,
}

/// Key and label of the step from `a` to `b`, for the history list.
fn describe(a: &Snapshot, b: &Snapshot) -> (String, String) {
    let mut steps: Vec<(String, String)> = settings::changes(&a.settings, &b.settings)
        .into_iter()
        .map(|(k, l)| (k.to_string(), l))
        .collect();
    let mut colours: Vec<Rgb> = a.edits.keys().chain(b.edits.keys()).copied().collect();
    colours.sort();
    colours.dedup();
    for c in colours {
        let (before, after) = (a.edits.get(&c), b.edits.get(&c));
        if before == after {
            continue;
        }
        let hex = doc::hex(c);
        steps.push(match (before, after) {
            (_, Some(Edit::Remove)) => (format!("remove {hex}"), format!("Delete colour {hex}")),
            (Some(Edit::Remove), None) => (format!("restore {hex}"), format!("Restore colour {hex}")),
            (_, Some(Edit::Recolor(n))) => (format!("recolour {hex}"), format!("Recolour {hex} → {}", doc::hex(*n))),
            _ => (format!("reset {hex}"), format!("Reset colour {hex}")),
        });
    }
    match steps.len() {
        0 => (String::new(), "Change".into()),
        1 => steps.pop().unwrap(),
        n if b.edits.is_empty() && a.settings == b.settings => ("clear".into(), format!("Clear palette edits ({n})")),
        n => (
            steps.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>().join("+"),
            format!("{} (+{} more)", steps[0].1, n - 1),
        ),
    }
}

struct Source {
    path: PathBuf,
    size: Vec2,
    texture: TextureHandle,
    /// Straight (unpremultiplied) RGBA, for the eyedropper.
    rgba: Vec<u8>,
}

/// The last preview raster, for the eyedropper.
struct Raster {
    width: u32,
    height: u32,
    /// Premultiplied RGBA.
    rgba: Vec<u8>,
}

impl Raster {
    fn at(&self, u: f32, v: f32) -> Option<Rgb> {
        let x = (u * self.width as f32) as i64;
        let y = (v * self.height as f32) as i64;
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        let a = self.rgba[i + 3] as u32;
        if a == 0 {
            return None; // removed colour: nothing to sample
        }
        let d = |c: u8| ((c as u32 * 255 + a / 2) / a).min(255) as u8;
        Some([d(self.rgba[i]), d(self.rgba[i + 1]), d(self.rgba[i + 2])])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RasterKey {
    version: u64,
    scale: f32,
    outline: bool,
}

pub struct VectorizerApp {
    trace_tx: Sender<TraceRequest>,
    trace_rx: Receiver<TraceResponse>,
    raster_tx: Sender<RasterRequest>,
    raster_rx: Receiver<RasterResponse>,

    settings: Settings,
    applied: Option<Settings>,
    preset: Option<Preset>,
    dirty_since: Option<Instant>,

    source: Option<Source>,
    next_image_id: u64,
    loading: Option<PathBuf>,

    job: u64,
    cancel: Option<CancelToken>,
    tracing: bool,
    progress: Option<(Phase, f32)>,
    last_secs: f32,

    doc: Option<VectorDoc>,
    palette: Vec<Swatch>,
    edits: HashMap<Rgb, Edit>,
    edited: Option<VectorDoc>,
    version: u64,

    history: History<Snapshot>,
    /// Label for the next history step, when a button names it better than a
    /// diff would (e.g. "Preset: Logo").
    pending_label: Option<String>,
    show_history: bool,

    /// Palette colour waiting for a sample clicked in the view.
    sampling: Option<Rgb>,

    prefs: Prefs,
    /// Preferences the current result was made with.
    applied_prefs: Option<Prefs>,
    show_prefs: bool,
    /// GPUs found (looked up in the background at start-up).
    gpus: Option<Vec<GpuInfo>>,
    gpus_rx: Option<Receiver<Vec<GpuInfo>>>,
    /// Where the last trace found its colour regions.
    last_device: String,
    /// Palette colour waiting for a colour picked on screen.
    screen_pick: Option<(Rgb, Receiver<Result<Rgb, String>>)>,
    result_px: Option<Raster>,

    result_tex: Option<TextureHandle>,
    raster_requested: Option<RasterKey>,
    raster_keys: Vec<(u64, RasterKey)>,
    raster_seq: u64,

    view: View,
    outline: bool,
    overlay_opacity: f32,
    zoom: f32,
    pan: Vec2,
    fit_pending: bool,

    status: String,
    error: Option<String>,
}

impl VectorizerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial: Option<PathBuf>) -> Self {
        let (trace_tx, trace_rx) = worker::spawn_tracer(cc.egui_ctx.clone());
        let (raster_tx, raster_rx) = worker::spawn_rasterizer(cc.egui_ctx.clone());
        let settings = Settings::default();
        let history = History::new(Snapshot { settings: settings.clone(), edits: HashMap::new() }, "Start");
        let mut app = Self {
            trace_tx,
            trace_rx,
            raster_tx,
            raster_rx,
            settings,
            applied: None,
            preset: Some(Preset::Logo),
            dirty_since: None,
            source: None,
            next_image_id: 0,
            loading: None,
            job: 0,
            cancel: None,
            tracing: false,
            progress: None,
            last_secs: 0.0,
            doc: None,
            palette: Vec::new(),
            edits: HashMap::new(),
            edited: None,
            version: 0,
            history,
            pending_label: None,
            show_history: false,
            sampling: None,
            prefs: Prefs::load(),
            applied_prefs: None,
            show_prefs: false,
            gpus: None,
            gpus_rx: Some({
                let (tx, rx) = mpsc::channel();
                let ctx = cc.egui_ctx.clone();
                std::thread::spawn(move || {
                    let _ = tx.send(crate::gpu::available());
                    ctx.request_repaint();
                });
                rx
            }),
            last_device: String::new(),
            screen_pick: None,
            result_px: None,
            result_tex: None,
            raster_requested: None,
            raster_keys: Vec::new(),
            raster_seq: 0,
            view: View::SideBySide,
            outline: false,
            overlay_opacity: 0.6,
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_pending: true,
            status: "Open an image (Ctrl+O) or drop one onto the window.".into(),
            error: None,
        };
        if let Some(p) = initial {
            app.open(p);
        }
        app
    }

    // ── Actions ──────────────────────────────────────────────────────────

    fn open(&mut self, path: PathBuf) {
        self.next_image_id += 1;
        self.status = format!("Loading {}…", file_name(&path));
        self.loading = Some(path.clone());
        self.error = None;
        let _ = self.trace_tx.send(TraceRequest::Load {
            id: self.next_image_id,
            path,
        });
    }

    fn pick_and_open(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .set_title("Open image")
            .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "gif", "webp", "tif", "tiff", "tga", "ico"])
            .add_filter("All files", &["*"])
            .pick_file()
        {
            self.open(p);
        }
    }

    fn start_trace(&mut self) {
        if let Some(c) = self.cancel.take() {
            c.cancel();
        }
        self.job += 1;
        let cancel = CancelToken::new();
        self.cancel = Some(cancel.clone());
        self.tracing = true;
        self.progress = None;
        self.applied = Some(self.settings.clone());
        self.applied_prefs = Some(self.prefs.clone());
        self.dirty_since = None;
        let _ = self.trace_tx.send(TraceRequest::Render {
            job: self.job,
            cfg: self.settings.to_config(),
            palette_size: self.settings.palette_size(),
            merge_blends: self.settings.merge_blends,
            refine: self.settings.refine_params(),
            fast: self.settings.fast_regions(&self.prefs),
            cancel,
        });
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot { settings: self.settings.clone(), edits: self.edits.clone() }
    }

    /// Add a history step once the state has settled on something new (not
    /// while a slider or colour picker is still being dragged).
    fn record_history(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        let snap = self.snapshot();
        let pending = self.pending_label.take();
        self.history.record(snap, |a, b| match &pending {
            Some(l) => (l.clone(), l.clone()),
            None => describe(a, b),
        });
    }

    fn restore(&mut self, snap: Option<Snapshot>) {
        let Some(snap) = snap else { return };
        let edits_changed = snap.edits != self.edits;
        self.settings = snap.settings;
        self.edits = snap.edits;
        self.pending_label = None;
        self.preset = Preset::ALL.into_iter().find(|p| Settings::from_preset(*p) == self.settings);
        self.dirty_since = Some(Instant::now());
        if edits_changed {
            self.refresh_edited();
        }
    }

    /// Paint every shape of palette colour `target` with `c`.
    fn set_colour(&mut self, target: Rgb, c: Rgb) {
        if c == target {
            self.edits.remove(&target);
        } else {
            self.edits.insert(target, Edit::Recolor(c));
        }
        self.refresh_edited();
    }

    fn start_screen_pick(&mut self, target: Rgb, ctx: &egui::Context) {
        self.sampling = None;
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(crate::screen_pick::pick());
            ctx.request_repaint();
        });
        self.screen_pick = Some((target, rx));
    }

    fn poll_screen_pick(&mut self) {
        let Some((target, rx)) = &self.screen_pick else { return };
        let target = *target;
        match rx.try_recv() {
            Ok(Ok(c)) => {
                self.screen_pick = None;
                self.set_colour(target, c);
                self.status = format!("Picked {} from the screen for {}", doc::hex(c), doc::hex(target));
            }
            Ok(Err(e)) => {
                self.screen_pick = None;
                if e == "cancelled" {
                    self.status = "Screen colour pick cancelled".into();
                } else {
                    self.error = Some(e);
                }
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => self.screen_pick = None,
        }
    }

    fn undo(&mut self) {
        let s = self.history.undo();
        self.restore(s);
    }

    fn redo(&mut self) {
        let s = self.history.redo();
        self.restore(s);
    }

    fn refresh_edited(&mut self) {
        self.edited = self.doc.as_ref().map(|d| doc::apply_edits(d, &self.edits));
        self.version += 1;
    }

    fn export(&mut self, format: &str) {
        let (Some(doc), Some(src)) = (&self.edited, &self.source) else { return };
        let stem = src.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "traced".into());
        let dir = src.path.parent().map(Path::to_path_buf);
        let mut dialog = rfd::FileDialog::new()
            .set_title(format!("Export {}", format.to_uppercase()))
            .add_filter(format.to_uppercase(), &[format])
            .set_file_name(format!("{stem}.{format}"));
        if let Some(d) = dir {
            dialog = dialog.set_directory(d);
        }
        let Some(mut out) = dialog.save_file() else { return };
        if out.extension().is_none() {
            out.set_extension(format);
        }
        let bytes = match format {
            "svg" => match self.settings.to_config().build() {
                Ok(p) => p.writer.write(doc).into_bytes(),
                Err(e) => {
                    self.error = Some(format!("Export failed: {e}"));
                    return;
                }
            },
            "pdf" => doc::to_pdf(doc),
            _ => doc::to_eps(doc),
        };
        match std::fs::write(&out, &bytes) {
            Ok(()) => {
                self.status = format!("Saved {} ({})", out.display(), human_size(bytes.len()));
                self.error = None;
            }
            Err(e) => self.error = Some(format!("Could not save {}: {e}", out.display())),
        }
    }

    // ── Background results ───────────────────────────────────────────────

    fn poll_workers(&mut self, ctx: &egui::Context) {
        while let Ok(resp) = self.trace_rx.try_recv() {
            match resp {
                TraceResponse::Loaded { id, path, width, height, rgba } => {
                    if id != self.next_image_id {
                        continue;
                    }
                    let img = ColorImage::from_rgba_unmultiplied([width, height], &rgba);
                    let texture = ctx.load_texture("source", img, TextureOptions::NEAREST);
                    self.sampling = None;
                    self.result_px = None;
                    self.status = format!("{} — {}×{}", file_name(&path), width, height);
                    self.source = Some(Source {
                        path,
                        size: Vec2::new(width as f32, height as f32),
                        texture,
                        rgba,
                    });
                    self.loading = None;
                    self.doc = None;
                    self.edited = None;
                    self.edits.clear();
                    self.history = History::new(self.snapshot(), format!("Open {}", file_name(&self.source.as_ref().unwrap().path)));
                    self.pending_label = None;
                    self.palette.clear();
                    self.result_tex = None;
                    self.raster_requested = None;
                    self.fit_pending = true;
                    self.start_trace();
                }
                TraceResponse::LoadFailed { path, msg } => {
                    self.loading = None;
                    self.error = Some(format!("Could not open {}: {msg}", file_name(&path)));
                }
                TraceResponse::Progress { job, phase, fraction } => {
                    if job == self.job {
                        self.progress = Some((phase, fraction));
                    }
                }
                TraceResponse::Done { job, doc, secs, device } => {
                    if job != self.job {
                        continue;
                    }
                    self.last_device = device;
                    self.tracing = false;
                    self.progress = None;
                    self.last_secs = secs;
                    self.palette = doc::palette(&doc);
                    let present: Vec<Rgb> = self.palette.iter().map(|s| s.colour).collect();
                    self.edits.retain(|k, _| present.contains(k));
                    // Edits for colours the new trace no longer has are gone;
                    // that is not a user step, so fix the current snapshot.
                    self.history.current_mut().edits.retain(|k, _| present.contains(k));
                    self.doc = Some(doc);
                    self.error = None;
                    self.refresh_edited();
                }
                TraceResponse::Failed { job, msg } => {
                    if job == self.job {
                        self.tracing = false;
                        self.progress = None;
                        self.error = Some(format!("Tracing failed: {msg}"));
                    }
                }
            }
        }
        while let Ok(r) = self.raster_rx.try_recv() {
            let Some(pos) = self.raster_keys.iter().position(|(seq, _)| *seq == r.key) else { continue };
            self.raster_keys.drain(..=pos);
            let img = ColorImage::from_rgba_premultiplied([r.width as usize, r.height as usize], &r.rgba);
            match &mut self.result_tex {
                Some(t) => t.set(img, TextureOptions::LINEAR),
                None => self.result_tex = Some(ctx.load_texture("result", img, TextureOptions::LINEAR)),
            }
            self.result_px = Some(Raster { width: r.width, height: r.height, rgba: r.rgba });
        }
    }

    /// Ask for a new preview raster when the document, zoom or mode changed.
    fn request_raster(&mut self, pixels_per_point: f32) {
        let (Some(doc), Some(src)) = (&self.edited, &self.source) else { return };
        let want = (self.zoom * pixels_per_point).max(0.05);
        let mut scale = 2f32.powf(want.log2().ceil()).clamp(0.125, 16.0);
        let max_dim = src.size.x.max(src.size.y);
        while scale > 0.125 && max_dim * scale > MAX_RASTER {
            scale /= 2.0;
        }
        let key = RasterKey {
            version: self.version,
            scale,
            outline: self.outline,
        };
        if self.raster_requested == Some(key) {
            return;
        }
        self.raster_requested = Some(key);
        self.raster_seq += 1;
        self.raster_keys.push((self.raster_seq, key));
        let svg = doc::preview_svg(doc, self.outline, (1.0 / scale as f64).max(0.05));
        let _ = self.raster_tx.send(RasterRequest {
            key: self.raster_seq,
            svg,
            width: (src.size.x * scale).round() as u32,
            height: (src.size.y * scale).round() as u32,
        });
    }

    // ── UI ───────────────────────────────────────────────────────────────

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Open…").on_hover_text("Ctrl+O").clicked() {
                self.pick_and_open();
            }
            ui.separator();
            let undo_tip = match self.history.undo_label() {
                Some(l) => format!("Undo: {l} (Ctrl+Z)"),
                None => "Nothing to undo".into(),
            };
            if ui.add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                .on_hover_text(undo_tip.clone())
                .on_disabled_hover_text(undo_tip)
                .clicked()
            {
                self.undo();
            }
            let redo_tip = match self.history.redo_label() {
                Some(l) => format!("Redo: {l} (Ctrl+Shift+Z)"),
                None => "Nothing to redo".into(),
            };
            if ui.add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                .on_hover_text(redo_tip.clone())
                .on_disabled_hover_text(redo_tip)
                .clicked()
            {
                self.redo();
            }
            ui.toggle_value(&mut self.show_history, "History")
                .on_hover_text("List every change; click one to go back to it");
            ui.separator();
            let can_export = self.edited.is_some();
            ui.add_enabled_ui(can_export, |ui| {
                ui.menu_button("Export", |ui| {
                    for (fmt, label) in [("svg", "SVG (web, Inkscape, Illustrator)"), ("pdf", "PDF"), ("eps", "EPS (print, older apps)")] {
                        if ui.button(label).clicked() {
                            ui.close();
                            self.export(fmt);
                        }
                    }
                })
                .response
                .on_hover_text("Ctrl+E exports SVG");
            });
            ui.separator();
            for (v, label) in [
                (View::SideBySide, "Side by side"),
                (View::Result, "Result"),
                (View::Original, "Original"),
                (View::Overlay, "Overlay"),
            ] {
                ui.selectable_value(&mut self.view, v, label);
            }
            if self.view == View::Overlay {
                ui.add(egui::Slider::new(&mut self.overlay_opacity, 0.0..=1.0).show_value(false))
                    .on_hover_text("Result opacity");
            }
            ui.separator();
            ui.checkbox(&mut self.outline, "Outlines")
                .on_hover_text("Show the traced paths as outlines");
            ui.separator();
            if ui.button("Fit").clicked() {
                self.fit_pending = true;
            }
            if ui.button("100%").clicked() {
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
            ui.label(format!("{:.0}%", self.zoom * 100.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if gear_button(ui, self.show_prefs).on_hover_text("Settings: GPU and colour region finder").clicked() {
                    self.show_prefs = !self.show_prefs;
                }
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Presets");
            ui.horizontal_wrapped(|ui| {
                for p in Preset::ALL {
                    if ui
                        .selectable_label(self.preset == Some(p), p.label())
                        .on_hover_text(p.hint())
                        .clicked()
                    {
                        self.settings = Settings::from_preset(p);
                        self.preset = Some(p);
                        self.pending_label = Some(format!("Preset: {}", p.label()));
                        self.dirty_since = Some(Instant::now());
                    }
                }
            });
            ui.add_space(6.0);

            let before = self.settings.clone();
            let fast = self.prefs.fast_regions;
            let s = &mut self.settings;
            let fast_here = fast && s.kind == Kind::Colour;
            const CLASSIC_ONLY: &str = "Only used by the classic region finder (⚙ Settings)";

            ui.heading("Colours");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.kind, Kind::Colour, "Colour");
                ui.selectable_value(&mut s.kind, Kind::BlackWhite, "Black & white");
                ui.selectable_value(&mut s.kind, Kind::Regions, "Regions");
            });
            match s.kind {
                Kind::BlackWhite => {
                    ui.add_enabled(
                        !s.binary_adaptive,
                        egui::Slider::new(&mut s.binary_threshold, 1..=254).text("Threshold"),
                    )
                    .on_hover_text("Darker than this becomes black");
                    ui.checkbox(&mut s.binary_adaptive, "Adaptive threshold")
                        .on_hover_text("Better for scans and photos with uneven lighting");
                }
                Kind::Colour | Kind::Regions => {
                    let r = ui.horizontal(|ui| {
                        ui.checkbox(&mut s.limit_colours, "Limit to");
                        ui.add_enabled(s.limit_colours, egui::DragValue::new(&mut s.max_colours).range(2..=256));
                        ui.label("colours");
                    });
                    if fast_here && !s.limit_colours {
                        r.response.on_hover_text(format!(
                            "When off, the fast region finder uses {} colours",
                            crate::settings::FAST_AUTO_COLOURS
                        ));
                    }
                    ui.add_enabled(
                        s.limit_colours || fast_here,
                        egui::Checkbox::new(&mut s.merge_blends, "Merge edge blends"),
                    )
                    .on_hover_text(
                        "Don't spend colours on the in-between shades along soft or JPEG edges: \
                         they become thin slivers. Those pixels join the nearer of the two colours",
                    )
                    .on_disabled_hover_text("Only used with a colour limit or the fast region finder");
                    if fast_here {
                        ui.add(egui::Slider::new(&mut s.smoothing, 0..=4).text("Smoothing"))
                            .on_hover_text("Evens out noise and grain before finding regions, keeping edges sharp");
                    }
                    if s.kind == Kind::Colour {
                        ui.add_enabled(!fast_here, egui::Slider::new(&mut s.color_precision, 1..=8).text("Colour precision"))
                            .on_hover_text("Bits per channel used to tell colours apart")
                            .on_disabled_hover_text(CLASSIC_ONLY);
                        ui.add_enabled(!fast_here, egui::Slider::new(&mut s.layer_difference, 0..=128).text("Gradient step"))
                            .on_hover_text("Higher merges more shades together")
                            .on_disabled_hover_text(CLASSIC_ONLY);
                    } else {
                        ui.add(egui::Slider::new(&mut s.watershed_detail, 0..=255).text("Detail"))
                            .on_hover_text("Higher keeps more regions");
                    }
                }
            }
            ui.add(egui::Slider::new(&mut s.filter_speckle, 0..=64).text("Remove specks"))
                .on_hover_text("Discard blobs smaller than this (pixels across)");
            ui.checkbox(&mut s.gapless, "Gapless shapes")
                .on_hover_text("Neighbouring shapes share exact edges, so no hairline gaps show");
            ui.add_space(6.0);

            ui.heading("Shapes");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.mode, FitMode::Spline, "Curves");
                ui.selectable_value(&mut s.mode, FitMode::Polygon, "Polygons");
                ui.selectable_value(&mut s.mode, FitMode::Pixel, "Pixels");
            });
            if s.mode == FitMode::Spline {
                ui.add(egui::Slider::new(&mut s.corner_threshold, 0..=180).text("Corner angle"))
                    .on_hover_text("Turns sharper than this stay corners; higher = smoother");
                ui.add(egui::Slider::new(&mut s.length_threshold, 3.5..=10.0).text("Segment length"))
                    .on_hover_text("Minimum length of a curve segment");
                ui.add(egui::Slider::new(&mut s.splice_threshold, 0..=180).text("Splice angle"));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut s.simplify_on, "Simplify");
                    ui.add_enabled(s.simplify_on, egui::Slider::new(&mut s.simplify, 0.1..=5.0).suffix(" px"));
                })
                .response
                .on_hover_text("Refit curves with fewer nodes, within this distance");
                ui.horizontal(|ui| {
                    ui.label("Edge fitting");
                    egui::ComboBox::from_id_salt("edge_fit")
                        .selected_text(s.edge_fit.label())
                        .show_ui(ui, |ui| {
                            for e in EdgeFit::ALL {
                                let ok = e != EdgeFit::Optimized || s.optimize_available();
                                ui.add_enabled_ui(ok, |ui| {
                                    ui.selectable_value(&mut s.edge_fit, e, e.label())
                                        .on_hover_text(e.hint())
                                        .on_disabled_hover_text(Settings::OPTIMIZE_NEEDS_STACKED);
                                });
                            }
                        });
                })
                .response
                .on_hover_text(s.edge_fit.hint());
                ui.add_enabled(
                    s.edge_fit != EdgeFit::Traced,
                    egui::Slider::new(&mut s.refine_tolerance, 0.2..=2.0).suffix(" px").text("Fit tolerance"),
                )
                .on_hover_text("How far fitted lines and curves may stray from the detected edge");
                if s.edge_fit == EdgeFit::Optimized && !s.optimize_available() {
                    ui.label(
                        RichText::new("Optimized needs Gapless shapes off; using Refined.")
                            .small()
                            .color(ui.visuals().warn_fg_color),
                    )
                    .on_hover_text(Settings::OPTIMIZE_NEEDS_STACKED);
                }
            }
            ui.add(egui::Slider::new(&mut s.path_precision, 0..=4).text("Decimals"))
                .on_hover_text("Coordinate precision in the saved file");

            if *s != before {
                self.preset = Preset::ALL.into_iter().find(|p| Settings::from_preset(*p) == self.settings);
                self.dirty_since = Some(Instant::now());
            }

            ui.add_space(10.0);
            if ui.button("Reset to preset").clicked() {
                let p = self.preset.unwrap_or(Preset::Logo);
                self.settings = Settings::from_preset(p);
                self.pending_label = Some(format!("Reset to {}", p.label()));
                self.dirty_since = Some(Instant::now());
            }
        });
    }

    fn palette_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Palette");
        if self.palette.is_empty() {
            ui.label("Trace an image to see its colours.");
            return;
        }
        ui.label(
            RichText::new("Recolour, merge or remove colours. Removed colours become transparent.")
                .small()
                .weak(),
        );
        let mut changed = false;
        let palette = self.palette.clone();
        egui::ScrollArea::vertical()
            .max_height(ui.available_height() - 120.0)
            .show(ui, |ui| {
                for sw in &palette {
                    let edit = self.edits.get(&sw.colour).copied();
                    let removed = edit == Some(Edit::Remove);
                    let mut shown = match edit {
                        Some(Edit::Recolor(c)) => c,
                        _ => sw.colour,
                    };
                    ui.horizontal(|ui| {
                        let target = self.sampling == Some(sw.colour)
                            || self.screen_pick.as_ref().is_some_and(|(t, _)| *t == sw.colour);
                        // Where the eyedropper should take its colour from.
                        let mut pick: Option<bool> = None; // Some(true) = screen
                        ui.add_enabled_ui(!removed, |ui| {
                            // Colour button with a popup: picker plus eyedroppers.
                            let (rect, resp) = ui.allocate_exact_size(
                                ui.spacing().interact_size * Vec2::new(1.0, 1.0),
                                Sense::click(),
                            );
                            let v = ui.style().interact(&resp);
                            egui::color_picker::show_color_at(ui.painter(), rgb32(shown), rect);
                            ui.painter().rect_stroke(rect, 2.0, v.fg_stroke, egui::StrokeKind::Inside);
                            let resp = resp.on_hover_text("Edit this colour");
                            egui::Popup::menu(&resp)
                                .id(ui.make_persistent_id(("colour-edit", sw.colour)))
                                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                                .show(|ui| {
                                    ui.spacing_mut().slider_width = 275.0;
                                    let mut c = rgb32(shown);
                                    if egui::color_picker::color_picker_color32(ui, &mut c, egui::color_picker::Alpha::Opaque) {
                                        shown = [c.r(), c.g(), c.b()];
                                        self.edits.insert(sw.colour, Edit::Recolor(shown));
                                        changed = true;
                                    }
                                    ui.separator();
                                    ui.horizontal(|ui| {
                                        if eyedropper_button(ui, "From the image", shown)
                                            .on_hover_text("Then click a pixel of the original or the result")
                                            .clicked()
                                        {
                                            pick = Some(false);
                                            ui.close();
                                        }
                                        if eyedropper_button(ui, "From the screen", shown)
                                            .on_hover_text("Then click any pixel on any monitor (Esc cancels)")
                                            .clicked()
                                        {
                                            pick = Some(true);
                                            ui.close();
                                        }
                                    });
                                });

                            // Eyedropper icon with the same two choices.
                            let r = eyedropper_button(ui, if target { "…" } else { "" }, shown)
                                .on_hover_text("Eyedropper: take the new colour from the image or the screen");
                            egui::Popup::menu(&r).show(|ui| {
                                if eyedropper_button(ui, "From the image", shown)
                                    .on_hover_text("Then click a pixel of the original or the result")
                                    .clicked()
                                {
                                    pick = Some(false);
                                    ui.close();
                                }
                                if eyedropper_button(ui, "From anywhere on screen", shown)
                                    .on_hover_text("Then click any pixel on any monitor (Esc cancels)")
                                    .clicked()
                                {
                                    pick = Some(true);
                                    ui.close();
                                }
                            });
                        });
                        match pick {
                            Some(true) => {
                                let ctx = ui.ctx().clone();
                                self.start_screen_pick(sw.colour, &ctx);
                            }
                            Some(false) => {
                                self.screen_pick = None;
                                self.sampling = Some(sw.colour);
                            }
                            None => {}
                        }
                        let text = format!("{} {:>5.1}%", doc::hex(sw.colour), sw.coverage * 100.0);
                        let text = if removed {
                            RichText::new(text).monospace().strikethrough().weak()
                        } else {
                            RichText::new(text).monospace()
                        };
                        ui.label(text).on_hover_text(format!("{} shapes", sw.shapes));

                        ui.menu_button("Merge", |ui| {
                            for other in &palette {
                                if other.colour == sw.colour {
                                    continue;
                                }
                                let target = match self.edits.get(&other.colour) {
                                    Some(Edit::Recolor(c)) => *c,
                                    _ => other.colour,
                                };
                                let r = ui.horizontal(|ui| {
                                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                                    ui.painter().rect_filled(rect, 2.0, rgb32(target));
                                    ui.button(doc::hex(target))
                                });
                                if r.inner.clicked() {
                                    self.edits.insert(sw.colour, Edit::Recolor(target));
                                    changed = true;
                                    ui.close();
                                }
                            }
                        })
                        .response
                        .on_hover_text("Paint this colour's shapes with another palette colour");

                        let label = if removed { "Restore" } else { "Remove" };
                        if ui.small_button(label).clicked() {
                            if removed {
                                self.edits.remove(&sw.colour);
                            } else {
                                self.edits.insert(sw.colour, Edit::Remove);
                            }
                            changed = true;
                        }
                        if matches!(edit, Some(Edit::Recolor(_)))
                            && ui.small_button("Reset").on_hover_text("Back to the traced colour").clicked()
                        {
                            self.edits.remove(&sw.colour);
                            changed = true;
                        }
                    });
                }
            });
        if !self.edits.is_empty() && ui.button("Clear all palette edits").clicked() {
            self.edits.clear();
            changed = true;
        }
        if changed {
            self.refresh_edited();
        }

        ui.separator();
        ui.heading("Result");
        if let Some(d) = &self.edited {
            let st = doc::stats(d);
            let colours = self.palette.len()
                - self.edits.values().filter(|e| matches!(e, Edit::Remove)).count();
            egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                ui.label("Colours");
                ui.label(colours.to_string());
                ui.end_row();
                ui.label("Shapes");
                ui.label(st.shapes.to_string());
                ui.end_row();
                ui.label("Nodes");
                ui.label(st.nodes.to_string());
                ui.end_row();
                ui.label("Trace time");
                ui.label(format!("{:.2} s", self.last_secs));
                ui.end_row();
                if !self.last_device.is_empty() {
                    ui.label("Regions on");
                    ui.label(&self.last_device);
                    ui.end_row();
                }
            });
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let prompt = match (&self.sampling, &self.screen_pick) {
                (Some(t), _) => Some(format!("Click the image to pick a colour for {}. Esc cancels.", doc::hex(*t))),
                (_, Some((t, _))) => Some(format!("Click anywhere on screen to pick a colour for {}. Esc cancels.", doc::hex(*t))),
                _ => None,
            };
            if let Some(p) = prompt {
                ui.label(RichText::new("Eyedropper").strong());
                ui.label(p);
                if ui.small_button("Cancel").clicked() {
                    self.sampling = None;
                }
            } else if let Some(err) = &self.error {
                ui.colored_label(Color32::from_rgb(220, 80, 70), err);
            } else if self.loading.is_some() || self.tracing {
                ui.spinner();
                let (phase, frac) = self.progress.unwrap_or((Phase::Segment, 0.0));
                let what = if self.loading.is_some() {
                    "Loading".to_string()
                } else {
                    match phase {
                        Phase::Segment => "Finding colour regions",
                        Phase::Compose => "Fitting curves",
                        Phase::Optimize => "Optimising",
                    }
                    .to_string()
                };
                ui.label(what);
                if self.tracing {
                    ui.add(egui::ProgressBar::new(frac).desired_width(160.0));
                    if ui.small_button("Cancel").clicked() {
                        if let Some(c) = self.cancel.take() {
                            c.cancel();
                        }
                        self.tracing = false;
                        self.progress = None;
                    }
                }
            } else {
                ui.label(&self.status);
            }
        });
    }

    fn viewer(&mut self, ui: &mut egui::Ui) {
        let area = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(area, Sense::click_and_drag());
        let painter = ui.painter_at(area);
        painter.rect_filled(area, 0.0, ui.visuals().extreme_bg_color);

        let Some(src) = &self.source else {
            painter.text(
                area.center(),
                egui::Align2::CENTER_CENTER,
                "Drop an image here or press Ctrl+O",
                egui::FontId::proportional(18.0),
                ui.visuals().weak_text_color(),
            );
            return;
        };
        let size = src.size;
        let src_tex = src.texture.id();

        let panes: Vec<Rect> = if self.view == View::SideBySide {
            let mid = area.center().x;
            vec![
                Rect::from_min_max(area.min, Pos2::new(mid - 1.0, area.max.y)),
                Rect::from_min_max(Pos2::new(mid + 1.0, area.min.y), area.max),
            ]
        } else {
            vec![area]
        };

        if self.fit_pending && panes[0].width() > 10.0 {
            let p = panes[0];
            self.zoom = (p.width() / size.x).min(p.height() / size.y) * 0.95;
            self.pan = Vec2::ZERO;
            self.fit_pending = false;
        }

        // Pan by dragging, zoom around the cursor with the scroll wheel.
        if response.dragged() {
            self.pan += response.drag_delta();
        }
        if let Some(cursor) = response.hover_pos() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let pane = panes.iter().find(|p| p.contains(cursor)).copied().unwrap_or(area);
                let anchor = (cursor - pane.center() - self.pan) / self.zoom;
                self.zoom = (self.zoom * (scroll * 0.0015).exp()).clamp(0.02, 64.0);
                self.pan = cursor - pane.center() - anchor * self.zoom;
            }
        }
        if response.double_clicked() {
            self.fit_pending = true;
        }

        let image_rect = |pane: Rect| Rect::from_center_size(pane.center() + self.pan, size * self.zoom);
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let result_tex = self.result_tex.as_ref().map(|t| t.id());
        let backdrop = Color32::from_gray(if ui.visuals().dark_mode { 70 } else { 225 });

        let draw_result = |pane: Rect, tint: Color32| {
            let p = ui.painter_at(pane);
            let r = image_rect(pane);
            match result_tex {
                Some(t) => {
                    p.image(t, r, uv, tint);
                }
                None => {
                    p.text(
                        pane.center(),
                        egui::Align2::CENTER_CENTER,
                        "Tracing…",
                        egui::FontId::proportional(16.0),
                        Color32::GRAY,
                    );
                }
            }
        };
        let draw_source = |pane: Rect| {
            let p = ui.painter_at(pane);
            p.image(src_tex, image_rect(pane), uv, Color32::WHITE);
        };
        let draw_backdrop = |pane: Rect| {
            ui.painter_at(pane).rect_filled(image_rect(pane), 0.0, backdrop);
        };

        match self.view {
            View::SideBySide => {
                draw_backdrop(panes[0]);
                draw_source(panes[0]);
                draw_backdrop(panes[1]);
                draw_result(panes[1], Color32::WHITE);
                painter.vline(area.center().x, area.y_range(), ui.visuals().widgets.noninteractive.bg_stroke);
            }
            View::Original => {
                draw_backdrop(area);
                draw_source(area);
            }
            View::Result => {
                draw_backdrop(area);
                draw_result(area, Color32::WHITE);
            }
            View::Overlay => {
                draw_backdrop(area);
                draw_source(area);
                draw_result(area, Color32::WHITE.gamma_multiply(self.overlay_opacity));
            }
        }

        // Eyedropper: show the colour under the cursor, take it on click.
        let Some(target) = self.sampling else { return };
        let Some(cursor) = ui.ctx().pointer_hover_pos().filter(|p| area.contains(*p)) else { return };
        // There is no system eyedropper cursor, so hide the pointer and draw one.
        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        let pane = panes.iter().copied().find(|p| p.contains(cursor)).unwrap_or(area);
        let r = image_rect(pane);
        let (u, v) = ((cursor.x - r.min.x) / r.width(), (cursor.y - r.min.y) / r.height());
        let shows_result = matches!(self.view, View::Result) || (self.view == View::SideBySide && pane != panes[0]);
        let sample = if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            None
        } else if shows_result {
            self.result_px.as_ref().and_then(|px| px.at(u, v))
        } else {
            let (w, h) = (size.x as usize, size.y as usize);
            let (x, y) = ((u * size.x) as usize, (v * size.y) as usize);
            let i = (y.min(h - 1) * w + x.min(w - 1)) * 4;
            Some([src.rgba[i], src.rgba[i + 1], src.rgba[i + 2]])
        };
        if let Some(c) = sample {
            // Loupe: the sampled colour next to the one it will replace.
            let at = cursor + Vec2::new(18.0, 18.0);
            let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("loupe")));
            let frame = Rect::from_min_size(at, Vec2::new(150.0, 44.0));
            p.rect_filled(frame, 4.0, ui.visuals().window_fill);
            p.rect_stroke(frame, 4.0, ui.visuals().window_stroke, egui::StrokeKind::Inside);
            p.rect_filled(Rect::from_min_size(at + Vec2::splat(6.0), Vec2::splat(32.0)), 3.0, rgb32(c));
            p.rect_filled(Rect::from_min_size(at + Vec2::new(40.0, 6.0), Vec2::new(8.0, 32.0)), 1.0, rgb32(target));
            p.text(
                at + Vec2::new(56.0, 22.0),
                egui::Align2::LEFT_CENTER,
                doc::hex(c),
                egui::FontId::monospace(14.0),
                ui.visuals().text_color(),
            );
        }
        let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("eyedropper")));
        draw_eyedropper(&p, cursor, sample, 1.0);
        if response.clicked() {
            if let Some(c) = sample {
                self.sampling = None;
                self.set_colour(target, c);
                self.status = format!("Sampled {} for {}", doc::hex(c), doc::hex(target));
            }
        }
    }
}

impl VectorizerApp {
    fn prefs_window(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.gpus_rx {
            if let Ok(list) = rx.try_recv() {
                self.gpus = Some(list);
                self.gpus_rx = None;
            }
        }
        let before = self.prefs.clone();
        let p = &mut self.prefs;
        let gpus = &self.gpus;
        let last_device = &self.last_device;
        egui::Window::new("Settings")
            .open(&mut self.show_prefs)
            .resizable(false)
            .collapsible(false)
            .default_width(380.0)
            .show(ctx, |ui| {
                ui.heading("Colour regions");
                ui.radio_value(&mut p.fast_regions, true, "Fast (recommended)").on_hover_text(
                    "Smooths the image and splits it by palette colour. \
                     20-40x faster, and can use the GPU",
                );
                ui.radio_value(&mut p.fast_regions, false, "Classic (slower)").on_hover_text(
                    "The engine's hierarchical clustering. Uses Colour precision and Gradient step; \
                     CPU only and much slower on large images",
                );
                ui.add_space(8.0);
                ui.heading("GPU");
                ui.add_enabled_ui(p.fast_regions, |ui| {
                    ui.checkbox(&mut p.use_gpu, "Use GPU")
                        .on_hover_text("Run the per-pixel work of the fast region finder on a graphics card")
                        .on_disabled_hover_text("The GPU is only used by the fast region finder");
                    if p.use_gpu {
                        match gpus {
                            None => {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label("Looking for GPUs…");
                                });
                            }
                            Some(list) if list.is_empty() => {
                                ui.label("No usable GPU found; the CPU is used instead.");
                            }
                            Some(list) => {
                                ui.label("Available GPUs:");
                                let best = list[0].name.clone();
                                let chosen = p.gpu.clone().filter(|n| list.iter().any(|g| &g.name == n));
                                let mut pick = chosen.clone().unwrap_or(best.clone());
                                for g in list {
                                    let text = if g.name == best { format!("{}  (default)", g.label()) } else { g.label() };
                                    ui.radio_value(&mut pick, g.name.clone(), text);
                                }
                                if Some(&pick) != chosen.as_ref() && !(chosen.is_none() && pick == best) {
                                    p.gpu = Some(pick);
                                }
                            }
                        }
                    }
                });
                if !last_device.is_empty() {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.label(RichText::new(format!("Last trace: regions found on {last_device}")).small().weak());
                }
            });
        if self.prefs != before {
            self.prefs.save();
            self.dirty_since = Some(Instant::now());
        }
    }

    fn history_window(&mut self, ctx: &egui::Context) {
        let mut jump = None;
        let history = &self.history;
        egui::Window::new("History")
            .open(&mut self.show_history)
            .default_width(280.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.label(RichText::new("Click a step to go back to it. Greyed steps can be redone.").small().weak());
                ui.separator();
                egui::ScrollArea::vertical()
                    .max_height(420.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        let cur = history.cursor();
                        for (i, e) in history.entries().iter().enumerate() {
                            let text = format!("{:>3}  {}", i, e.label);
                            let text = if i > cur {
                                RichText::new(text).weak().italics()
                            } else {
                                RichText::new(text)
                            };
                            if ui.selectable_label(i == cur, text).clicked() {
                                jump = Some(i);
                            }
                        }
                    });
            });
        if let Some(i) = jump {
            let s = self.history.jump(i);
            self.restore(s);
        }
    }
}

impl eframe::App for VectorizerApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);

        // Keyboard shortcuts and dropped files.
        // Leave Ctrl+Z to a text field that is being typed in.
        let typing = ctx.egui_wants_keyboard_input();
        let (open, export, undo, redo, dropped) = ctx.input(|i| {
            let m = i.modifiers;
            (
                m.command && i.key_pressed(egui::Key::O),
                m.command && i.key_pressed(egui::Key::E),
                !typing && m.command && !m.shift && i.key_pressed(egui::Key::Z),
                !typing
                    && m.command
                    && ((m.shift && i.key_pressed(egui::Key::Z)) || i.key_pressed(egui::Key::Y)),
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .find(|p| !p.as_os_str().is_empty()),
            )
        });
        if open {
            self.pick_and_open();
        }
        if export {
            self.export("svg");
        }
        self.poll_screen_pick();
        if self.sampling.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.sampling = None;
        }
        if undo {
            self.undo();
        }
        if redo {
            self.redo();
        }
        if let Some(p) = dropped {
            self.open(p);
        }

        // Re-trace shortly after the settings stop changing.
        if let Some(t) = self.dirty_since {
            if self.source.is_none()
                || (self.applied.as_ref() == Some(&self.settings) && self.applied_prefs.as_ref() == Some(&self.prefs))
            {
                self.dirty_since = None;
            } else if t.elapsed() >= DEBOUNCE {
                self.start_trace();
            } else {
                ctx.request_repaint_after(DEBOUNCE - t.elapsed());
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("toolbar").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("settings")
            .resizable(true)
            .default_size(290.0)
            .show(ui, |ui| self.settings_panel(ui));
        egui::Panel::right("palette")
            .resizable(true)
            .default_size(400.0)
            .show(ui, |ui| self.palette_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.viewer(ui));

        let ctx = ui.ctx().clone();
        self.history_window(&ctx);
        self.prefs_window(&ctx);
        self.record_history(&ctx);

        let ppp = ctx.pixels_per_point();
        self.request_raster(ppp);
    }
}

/// Toolbar button with a drawn gear (no font dependency).
fn gear_button(ui: &mut egui::Ui, selected: bool) -> egui::Response {
    let size = Vec2::splat(ui.spacing().interact_size.y);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let v = ui.style().interact_selectable(&resp, selected);
        if selected || resp.hovered() {
            ui.painter().rect(rect.expand(v.expansion), v.corner_radius, v.weak_bg_fill, v.bg_stroke, egui::StrokeKind::Inside);
        }
        let c = rect.center();
        let col = v.fg_stroke.color;
        let (outer, inner, teeth) = (size.x * 0.36, size.x * 0.27, 8);
        let mut pts = Vec::new();
        for i in 0..teeth * 4 {
            let a = i as f32 / (teeth * 4) as f32 * std::f32::consts::TAU;
            let r = if (i / 2) % 2 == 0 { outer } else { inner };
            pts.push(c + Vec2::angled(a) * r);
        }
        ui.painter().add(egui::Shape::closed_line(pts, egui::Stroke::new(1.6, col)));
        ui.painter().circle_stroke(c, size.x * 0.11, egui::Stroke::new(1.6, col));
    }
    resp
}

/// An eyedropper cursor whose tip is at `tip`, pointing down-left. The tube
/// shows the colour under the tip (hatched grey where there is none).
fn draw_eyedropper(p: &egui::Painter, tip: Pos2, colour: Option<Rgb>, scale: f32) {
    use egui::{Shape, Stroke};
    let k = scale;
    let d = Vec2::new(1.0, -1.0).normalized(); // along the pipette, up-right
    let n = Vec2::new(1.0, 1.0).normalized(); // across it
    let quad = |from: f32, to: f32, half: f32| {
        vec![
            tip + d * from * k + n * half * k,
            tip + d * to * k + n * half * k,
            tip + d * to * k - n * half * k,
            tip + d * from * k - n * half * k,
        ]
    };
    let dark = Color32::from_gray(30);
    let white = Color32::from_white_alpha(235);
    let edge = Stroke::new(k.max(0.6), dark);
    let fill = colour.map(rgb32).unwrap_or(Color32::from_gray(150));
    // (from, to, half width, fill) along the pipette.
    let parts = [
        (0.0, 6.0, 1.0, dark),   // nib
        (5.0, 21.0, 3.6, fill),  // glass tube, showing the colour
        (20.0, 24.0, 6.0, dark), // collar
    ];
    let bulb = tip + d * 30.0 * k;
    const HALO: f32 = 2.0;
    // White halo underneath, a bit larger, so the cursor reads on any image.
    for (a, b, h, _) in parts {
        p.add(Shape::convex_polygon(quad(a - HALO, b + HALO, h + HALO), white, Stroke::NONE));
    }
    p.circle_filled(bulb, (6.5 + HALO) * k, white);
    for (a, b, h, f) in parts {
        p.add(Shape::convex_polygon(quad(a, b, h), f, edge));
    }
    p.circle_filled(bulb, 6.5 * k, dark);
    if colour.is_none() {
        // Nothing to sample here (outside the image or a removed colour).
        let c = tip + d * 13.0 * k;
        p.line_segment([c - (n * 3.0 + d * 4.0) * k, c + (n * 3.0 + d * 4.0) * k], Stroke::new(1.5 * k, dark));
    }
}

/// A button showing the eyedropper (the same drawing as the cursor), with
/// optional text after it. `colour` fills the pipette's tube.
fn eyedropper_button(ui: &mut egui::Ui, text: &str, colour: Rgb) -> egui::Response {
    const ICON: f32 = 18.0;
    let pad = ui.spacing().button_padding;
    let gap = ui.spacing().item_spacing.x;
    let galley = (!text.is_empty()).then(|| {
        ui.painter().layout_no_wrap(
            text.to_owned(),
            egui::TextStyle::Button.resolve(ui.style()),
            ui.visuals().text_color(),
        )
    });
    let width = pad.x * 2.0 + ICON + galley.as_ref().map_or(0.0, |g| gap + g.size().x);
    let height = ui.spacing().interact_size.y.max(ICON + 2.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    if ui.is_rect_visible(rect) {
        let v = ui.style().interact(&resp);
        ui.painter().rect(
            rect.expand(v.expansion),
            v.corner_radius,
            v.weak_bg_fill,
            v.bg_stroke,
            egui::StrokeKind::Inside,
        );
        // The full cursor spans about 28 px square from its tip.
        let icon = Rect::from_center_size(Pos2::new(rect.min.x + pad.x + ICON / 2.0, rect.center().y), Vec2::splat(ICON));
        let k = ICON / 30.0;
        draw_eyedropper(ui.painter(), icon.left_bottom() + Vec2::new(2.0 * k, -2.0 * k), Some(colour), k);
        if let Some(g) = galley {
            let pos = Pos2::new(icon.max.x + gap, rect.center().y - g.size().y / 2.0);
            ui.painter().galley(pos, g, v.text_color());
        }
    }
    resp
}

fn rgb32(c: Rgb) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn human_size(n: usize) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{:.1} MB", n as f64 / (1024.0 * 1024.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_colour_and_setting_steps() {
        let a = Snapshot { settings: Settings::from_preset(Preset::Logo), edits: HashMap::new() };
        let mut b = a.clone();
        b.edits.insert([255, 0, 0], Edit::Remove);
        assert_eq!(describe(&a, &b).1, "Delete colour #ff0000");
        assert_eq!(describe(&b, &a).1, "Restore colour #ff0000");
        let mut c = b.clone();
        c.edits.insert([0, 0, 255], Edit::Recolor([0, 255, 0]));
        c.edits.insert([0, 255, 255], Edit::Remove);
        assert_eq!(describe(&c, &a).1, "Clear palette edits (3)");
        let mut d = a.clone();
        d.settings.max_colours = 12;
        assert_eq!(describe(&a, &d).1, "Colour limit 8 → 12");

        // Delete a colour, change a setting, undo both.
        let mut h = History::new(a.clone(), "Start");
        h.record(b.clone(), describe);
        let mut e = b.clone();
        e.settings.max_colours = 12;
        h.record(e, describe);
        assert_eq!(h.undo_label(), Some("Colour limit 8 → 12"));
        assert!(h.undo() == Some(b));
        assert_eq!(h.undo_label(), Some("Delete colour #ff0000"));
        assert!(h.undo() == Some(a));
    }
}
