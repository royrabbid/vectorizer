//! Working with a traced `VectorDoc`: palette edits and file output.

use std::collections::HashMap;
use std::fmt::Write as _;

use vtracer::ir::{Paint, PathCmd, Shape, VectorDoc};
use vtracer::{Color, PointF64};

pub type Rgb = [u8; 3];

pub fn rgb(c: Color) -> Rgb {
    [c.r, c.g, c.b]
}

pub fn hex(c: Rgb) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// What to do with every shape of one colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Edit {
    Recolor(Rgb),
    Remove,
}

#[derive(Debug, Clone)]
pub struct Swatch {
    pub colour: Rgb,
    pub shapes: usize,
    /// Approximate covered area as a fraction of the canvas.
    pub coverage: f64,
}

/// Signed area of a subpath's outline, using its on-curve and control points.
fn subpath_area(cmds: &[PathCmd]) -> f64 {
    let mut pts: Vec<PointF64> = Vec::new();
    for c in cmds {
        match *c {
            PathCmd::MoveTo(p) | PathCmd::LineTo(p) => pts.push(p),
            PathCmd::CubicTo(a, b, p) => pts.extend([a, b, p]),
            PathCmd::Close => {}
        }
    }
    if pts.len() < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..pts.len() {
        let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
        a += p.x * q.y - q.x * p.y;
    }
    a / 2.0
}

fn shape_area(s: &Shape) -> f64 {
    s.path
        .subpaths
        .iter()
        .map(|sp| subpath_area(&sp.commands))
        .sum::<f64>()
        .abs()
}

/// The document's colours, largest coverage first.
pub fn palette(doc: &VectorDoc) -> Vec<Swatch> {
    let canvas = (doc.width as f64 * doc.height as f64).max(1.0);
    let mut map: HashMap<Rgb, (usize, f64)> = HashMap::new();
    for s in &doc.shapes {
        let e = map.entry(rgb(s.paint.color())).or_default();
        e.0 += 1;
        e.1 += shape_area(s);
    }
    let mut v: Vec<Swatch> = map
        .into_iter()
        .map(|(colour, (shapes, area))| Swatch {
            colour,
            shapes,
            coverage: (area / canvas).min(1.0),
        })
        .collect();
    v.sort_by(|a, b| b.coverage.total_cmp(&a.coverage).then(a.colour.cmp(&b.colour)));
    v
}

/// A copy of `doc` with the palette edits applied.
pub fn apply_edits(doc: &VectorDoc, edits: &HashMap<Rgb, Edit>) -> VectorDoc {
    if edits.is_empty() {
        return doc.clone();
    }
    let shapes = doc
        .shapes
        .iter()
        .filter_map(|s| match edits.get(&rgb(s.paint.color())) {
            None => Some(s.clone()),
            Some(Edit::Remove) => None,
            Some(Edit::Recolor(c)) => Some(Shape {
                paint: Paint::Solid(Color::new(c[0], c[1], c[2])),
                path: s.path.clone(),
            }),
        })
        .collect();
    VectorDoc {
        width: doc.width,
        height: doc.height,
        shapes,
    }
}

pub struct Stats {
    pub shapes: usize,
    pub nodes: usize,
}

pub fn stats(doc: &VectorDoc) -> Stats {
    let nodes = doc
        .shapes
        .iter()
        .flat_map(|s| &s.path.subpaths)
        .map(|sp| sp.commands.iter().filter(|c| !matches!(c, PathCmd::Close)).count())
        .sum();
    Stats {
        shapes: doc.shapes.len(),
        nodes,
    }
}

fn path_data(s: &Shape) -> String {
    let mut d = String::new();
    for sp in &s.path.subpaths {
        for c in &sp.commands {
            let _ = match *c {
                PathCmd::MoveTo(p) => write!(d, "M{} {}", p.x, p.y),
                PathCmd::LineTo(p) => write!(d, "L{} {}", p.x, p.y),
                PathCmd::CubicTo(a, b, p) => {
                    write!(d, "C{} {} {} {} {} {}", a.x, a.y, b.x, b.y, p.x, p.y)
                }
                PathCmd::Close => write!(d, "Z"),
            };
        }
    }
    d
}

/// Plain SVG for the on-screen preview. `outline` draws thin strokes instead
/// of fills so the path structure is visible; `stroke_px` is in document units.
pub fn preview_svg(doc: &VectorDoc, outline: bool, stroke_px: f64) -> String {
    let mut out = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        doc.width, doc.height, doc.width, doc.height
    );
    for s in &doc.shapes {
        let d = path_data(s);
        if outline {
            let _ = write!(
                out,
                "<path d=\"{d}\" fill=\"none\" stroke=\"#2060ff\" stroke-width=\"{stroke_px}\"/>"
            );
        } else {
            let _ = write!(out, "<path d=\"{d}\" fill=\"{}\"/>", hex(rgb(s.paint.color())));
        }
    }
    out.push_str("</svg>");
    out
}

fn ps_number(v: f64) -> String {
    let s = format!("{:.3}", v);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

/// Path operators shared by PDF and PostScript (they differ only in names).
struct Ops {
    moveto: &'static str,
    lineto: &'static str,
    curveto: &'static str,
    close: &'static str,
}

fn write_ops(out: &mut String, s: &Shape, ops: &Ops) {
    let n = ps_number;
    for sp in &s.path.subpaths {
        for c in &sp.commands {
            let _ = match *c {
                PathCmd::MoveTo(p) => writeln!(out, "{} {} {}", n(p.x), n(p.y), ops.moveto),
                PathCmd::LineTo(p) => writeln!(out, "{} {} {}", n(p.x), n(p.y), ops.lineto),
                PathCmd::CubicTo(a, b, p) => writeln!(
                    out,
                    "{} {} {} {} {} {} {}",
                    n(a.x), n(a.y), n(b.x), n(b.y), n(p.x), n(p.y), ops.curveto
                ),
                PathCmd::Close => writeln!(out, "{}", ops.close),
            };
        }
    }
}

fn unit(c: Color) -> (String, String, String) {
    let f = |v: u8| ps_number(v as f64 / 255.0);
    (f(c.r), f(c.g), f(c.b))
}

/// A single-page PDF, one point per pixel. Non-zero fill, matching SVG.
pub fn to_pdf(doc: &VectorDoc) -> Vec<u8> {
    let (w, h) = (doc.width, doc.height);
    let ops = Ops { moveto: "m", lineto: "l", curveto: "c", close: "h" };
    let mut content = format!("1 0 0 -1 0 {h} cm\n");
    for s in &doc.shapes {
        let (r, g, b) = unit(s.paint.color());
        let _ = writeln!(content, "{r} {g} {b} rg");
        write_ops(&mut content, s, &ops);
        content.push_str("f\n");
    }

    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents 4 0 R /Resources << >> >>"),
        format!("<< /Length {} >>\nstream\n{}endstream", content.len(), content),
    ];
    let mut pdf = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        let _ = write!(pdf, "{} 0 obj\n{}\nendobj\n", i + 1, body);
    }
    let xref = pdf.len();
    let _ = write!(pdf, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for o in offsets {
        let _ = write!(pdf, "{o:010} 00000 n \n");
    }
    let _ = write!(
        pdf,
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    );
    pdf.into_bytes()
}

/// Encapsulated PostScript, one point per pixel.
pub fn to_eps(doc: &VectorDoc) -> Vec<u8> {
    let (w, h) = (doc.width, doc.height);
    let ops = Ops { moveto: "m", lineto: "l", curveto: "c", close: "closepath" };
    let mut out = format!(
        "%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 {w} {h}\n%%Creator: Vectorizer\n%%EndComments\n\
         /m {{moveto}} bind def /l {{lineto}} bind def /c {{curveto}} bind def\n\
         gsave 0 {h} translate 1 -1 scale\n"
    );
    for s in &doc.shapes {
        let (r, g, b) = unit(s.paint.color());
        let _ = writeln!(out, "{r} {g} {b} setrgbcolor newpath");
        write_ops(&mut out, s, &ops);
        out.push_str("fill\n");
    }
    out.push_str("grestore\nshowpage\n%%EOF\n");
    out.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{Preset, Settings};
    use vtracer::{ColorImage, Session};

    /// 120×80 image: white background, red disc, blue square.
    fn sample() -> ColorImage {
        let (w, h) = (120usize, 80usize);
        let mut px = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f64 - 40.0, y as f64 - 40.0);
                let c = if fx * fx + fy * fy < 25.0 * 25.0 {
                    [220, 30, 30]
                } else if (75..105).contains(&x) && (25..55).contains(&y) {
                    [30, 60, 200]
                } else {
                    [255, 255, 255]
                };
                px.extend([c[0], c[1], c[2], 255]);
            }
        }
        ColorImage { pixels: px, width: w, height: h }
    }

    fn traced(p: Preset) -> VectorDoc {
        Session::new(sample()).render(&Settings::from_preset(p).to_config()).unwrap()
    }

    #[test]
    fn every_preset_traces() {
        for p in Preset::ALL {
            let d = traced(p);
            assert!(!d.shapes.is_empty(), "{:?} produced nothing", p.label());
        }
    }

    #[test]
    fn palette_finds_the_three_colours() {
        let pal = palette(&traced(Preset::Logo));
        let near = |t: Rgb| pal.iter().any(|s| s.colour.iter().zip(t).all(|(a, b)| (*a as i32 - b as i32).abs() < 24));
        assert!(near([255, 255, 255]) && near([220, 30, 30]) && near([30, 60, 200]), "{pal:?}");
        assert!(pal[0].coverage > 0.4, "background should dominate: {pal:?}");
    }

    #[test]
    fn edits_remove_and_recolour() {
        let d = traced(Preset::Logo);
        let pal = palette(&d);
        let bg = pal[0].colour;
        let mut edits = HashMap::new();
        edits.insert(bg, Edit::Remove);
        let e = apply_edits(&d, &edits);
        assert!(e.shapes.iter().all(|s| rgb(s.paint.color()) != bg));
        edits.insert(bg, Edit::Recolor([1, 2, 3]));
        let e = apply_edits(&d, &edits);
        assert!(e.shapes.iter().any(|s| rgb(s.paint.color()) == [1, 2, 3]));
    }

    #[test]
    fn writes_files() {
        let d = traced(Preset::Logo);
        let dir = std::env::var("VECTORIZER_TEST_OUT").ok();
        let pdf = to_pdf(&d);
        assert!(pdf.starts_with(b"%PDF-1.4") && pdf.ends_with(b"%%EOF\n"));
        let eps = to_eps(&d);
        assert!(eps.starts_with(b"%!PS-Adobe-3.0 EPSF-3.0"));
        let svg = Settings::from_preset(Preset::Logo).to_config().build().unwrap().writer.write(&d);
        assert!(resvg::usvg::Tree::from_str(&svg, &Default::default()).is_ok());
        assert!(resvg::usvg::Tree::from_str(&preview_svg(&d, true, 0.5), &Default::default()).is_ok());
        if let Some(dir) = dir {
            std::fs::write(format!("{dir}/t.pdf"), pdf).unwrap();
            std::fs::write(format!("{dir}/t.eps"), eps).unwrap();
            std::fs::write(format!("{dir}/t.svg"), svg).unwrap();
        }
    }

    /// Renders the preview SVGs the app shows (outline mode, background
    /// removed) to PNGs when VECTORIZER_TEST_OUT is set.
    #[test]
    fn preview_renders() {
        let Ok(dir) = std::env::var("VECTORIZER_TEST_OUT") else { return };
        let d = traced(Preset::Logo);
        let mut edits = HashMap::new();
        edits.insert(palette(&d)[0].colour, Edit::Remove);
        for (name, svg) in [
            ("outline", preview_svg(&d, true, 0.25)),
            ("no_bg", preview_svg(&apply_edits(&d, &edits), false, 0.0)),
        ] {
            let tree = resvg::usvg::Tree::from_str(&svg, &Default::default()).unwrap();
            let mut pm = resvg::tiny_skia::Pixmap::new(480, 320).unwrap();
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(4.0, 4.0), &mut pm.as_mut());
            pm.save_png(format!("{dir}/{name}.png")).unwrap();
        }
    }

    /// Traces VECTORIZER_SAMPLE with every preset and writes a PNG of each
    /// result to VECTORIZER_TEST_OUT, printing timings and sizes.
    #[test]
    fn sample_image_presets() {
        let (Ok(path), Ok(dir)) = (std::env::var("VECTORIZER_SAMPLE"), std::env::var("VECTORIZER_TEST_OUT")) else {
            return;
        };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let img = ColorImage { pixels: rgba.into_raw(), width: w as usize, height: h as usize };
        // Optional reference result (e.g. another tracer's SVG) rendered at the same size.
        if let Ok(reference) = std::env::var("VECTORIZER_REFERENCE") {
            let sc: f32 = std::env::var("VECTORIZER_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
            let tree = resvg::usvg::Tree::from_str(&std::fs::read_to_string(reference).unwrap(), &Default::default()).unwrap();
            let (rw, rh) = ((w as f32 * sc) as u32, (h as f32 * sc) as u32);
            let mut pm = resvg::tiny_skia::Pixmap::new(rw, rh).unwrap();
            let t = resvg::tiny_skia::Transform::from_scale(rw as f32 / tree.size().width(), rh as f32 / tree.size().height());
            resvg::render(&tree, t, &mut pm.as_mut());
            pm.save_png(format!("{dir}/reference.png")).unwrap();
        }
        for p in Preset::ALL {
            let t = std::time::Instant::now();
            let d = Session::new(img.clone()).render(&Settings::from_preset(p).to_config()).unwrap();
            let secs = t.elapsed().as_secs_f32();
            let st = stats(&d);
            let svg = Settings::from_preset(p).to_config().build().unwrap().writer.write(&d);
            println!("{:<9} {:>6.2}s shapes {:>6} nodes {:>7} colours {:>5} svg {:>6} KB",
                p.label(), secs, st.shapes, st.nodes, palette(&d).len(), svg.len() / 1024);
            let tree = resvg::usvg::Tree::from_str(&preview_svg(&d, false, 0.0), &Default::default()).unwrap();
            // Preview scale: VECTORIZER_SCALE (default 0.5).
            let sc: f32 = std::env::var("VECTORIZER_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
            let mut pm = resvg::tiny_skia::Pixmap::new((w as f32 * sc) as u32, (h as f32 * sc) as u32).unwrap();
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(sc, sc), &mut pm.as_mut());
            pm.save_png(format!("{dir}/preset_{}.png", p.label().replace(' ', "_"))).unwrap();
        }
    }

    /// Renders the app icon to PNG when VECTORIZER_TEST_OUT is set.
    #[test]
    fn icon_renders() {
        let tree = resvg::usvg::Tree::from_str(include_str!("../assets/vectorizer.svg"), &Default::default()).unwrap();
        let Ok(dir) = std::env::var("VECTORIZER_TEST_OUT") else { return };
        for size in [256u32, 48] {
            let mut pm = resvg::tiny_skia::Pixmap::new(size, size).unwrap();
            let s = size as f32 / 256.0;
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(s, s), &mut pm.as_mut());
            pm.save_png(format!("{dir}/icon{size}.png")).unwrap();
        }
    }

    /// Colour accuracy of the limited palette: the engine's own vote versus
    /// palette::choose (VECTORIZER_SAMPLE only). Lower error is better.
    #[test]
    fn palette_accuracy() {
        let (Ok(path), Ok(dir)) = (std::env::var("VECTORIZER_SAMPLE"), std::env::var("VECTORIZER_TEST_OUT")) else {
            return;
        };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let original = rgba.into_raw();
        let img = ColorImage { pixels: original.clone(), width: w as usize, height: h as usize };
        let mut session = Session::new(img.clone());
        let base = Settings::from_preset(Preset::Logo);
        for k in [4usize, 8] {
            for method in ["engine", "w2"] {
                let mut cfg = base.to_config();
                match method {
                    "engine" => cfg.max_colors = Some(k),
                    "w1" => cfg.palette = crate::palette::choose_weighted(&img, k, 1.0),
                    "w2" => cfg.palette = crate::palette::choose_weighted(&img, k, 2.0),
                    _ => cfg.palette = crate::palette::choose_weighted(&img, k, 3.0),
                }
                let d = session.render(&cfg).unwrap();
                let tree = resvg::usvg::Tree::from_str(&preview_svg(&d, false, 0.0), &Default::default()).unwrap();
                let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
                resvg::render(&tree, resvg::tiny_skia::Transform::identity(), &mut pm.as_mut());
                let px: Vec<u8> = pm.pixels().iter().flat_map(|p| { let c = p.demultiply(); [c.red(), c.green(), c.blue(), c.alpha()] }).collect();
                println!("{k:>2} colours {method:<6} error {:>5.2}  palette {}", crate::palette::mean_error(&original, &px),
                    palette(&d).iter().map(|s| hex(s.colour)).collect::<Vec<_>>().join(" "));
                pm.save_png(format!("{dir}/acc_{k}_{method}.png")).unwrap();
            }
        }
    }

    /// Edge refinement on/off, stacked/gapless (VECTORIZER_SAMPLE only).
    /// Prints colour error against the original and node counts; writes 3x
    /// previews ref_<variant>.png.
    #[test]
    fn refine_compare() {
        let (Ok(path), Ok(dir)) = (std::env::var("VECTORIZER_SAMPLE"), std::env::var("VECTORIZER_TEST_OUT")) else {
            return;
        };
        let preset = match std::env::var("VECTORIZER_PRESET").as_deref() {
            Ok("photo") => Preset::Photo,
            Ok("poster") => Preset::Poster,
            Ok("lineart") => Preset::LineArt,
            _ => Preset::Logo,
        };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let original = rgba.into_raw();
        let img = ColorImage { pixels: original.clone(), width: w as usize, height: h as usize };
        let settings = Settings::from_preset(preset);
        use crate::settings::EdgeFit;
        for (name, gapless, fit) in [
            ("gapless", true, EdgeFit::Traced),
            ("gapless_refined", true, EdgeFit::Refined),
            ("gapless_optimized", true, EdgeFit::Optimized),
            ("stacked", false, EdgeFit::Traced),
            ("stacked_refined", false, EdgeFit::Refined),
            ("stacked_optimized", false, EdgeFit::Optimized),
        ] {
            let mut st = settings.clone();
            st.gapless = gapless;
            st.edge_fit = fit;
            let mut cfg = st.to_config();
            if let Some(k) = st.palette_size() {
                cfg.palette = crate::palette::choose(&img, k);
                let hexes = |p: &[vtracer::Color]| p.iter().map(|c| hex([c.r, c.g, c.b])).collect::<Vec<_>>().join(" ");
                let chosen = hexes(&cfg.palette);
                if st.merge_blends && std::env::var("VECTORIZER_KEEP_BLENDS").is_err() {
                    cfg.palette = crate::palette::drop_blends(&img, &cfg.palette);
                }
                if name == "gapless" {
                    println!("palette {chosen}  ->  {}", hexes(&cfg.palette));
                }
            }
            let t = std::time::Instant::now();
            // VECTORIZER_FAST=<smoothing radius>: use the fast region finder (CPU).
            let mut d = match std::env::var("VECTORIZER_FAST").ok().and_then(|v| v.parse::<u32>().ok()) {
                None => Session::new(img.clone()).render(&cfg).unwrap(),
                Some(radius) => {
                    let mut p = cfg.build().unwrap();
                    p.frontend = Box::new(crate::regions::PaletteFrontend {
                        palette: cfg.palette.clone(),
                        min_area: (st.filter_speckle * st.filter_speckle).max(1) as u32,
                        smooth: crate::regions::Smooth { radius, ..Default::default() },
                        device: crate::regions::Device::Cpu,
                    });
                    let seg = p.segment(&img).unwrap();
                    p.finish(&seg).unwrap()
                }
            };
            let trace = t.elapsed().as_secs_f32();
            let t = std::time::Instant::now();
            if let Some(prm) = st.refine_params() {
                d = crate::refine::refine(&d, &img, &prm);
            }
            let rt = t.elapsed().as_secs_f32();
            let svg = preview_svg(&d, false, 0.0);
            let tree = resvg::usvg::Tree::from_str(&svg, &Default::default()).unwrap();
            let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
            resvg::render(&tree, resvg::tiny_skia::Transform::identity(), &mut pm.as_mut());
            // Composite over white for the error measure (transparent = white).
            let px: Vec<u8> = pm.pixels().iter().flat_map(|q| {
                let c = q.demultiply();
                let a = c.alpha() as f32 / 255.0;
                let f = |v: u8| (v as f32 * a + 255.0 * (1.0 - a)).round() as u8;
                [f(c.red()), f(c.green()), f(c.blue()), 255]
            }).collect();
            let orig_white: Vec<u8> = original.chunks_exact(4).flat_map(|q| {
                let a = q[3] as f32 / 255.0;
                let f = |v: u8| (v as f32 * a + 255.0 * (1.0 - a)).round() as u8;
                [f(q[0]), f(q[1]), f(q[2]), 255]
            }).collect();
            println!("{name:<18} error {:>5.2}  shapes {:>5}  nodes {:>6}  trace {trace:.2}s refine {rt:.2}s",
                crate::palette::mean_error(&orig_white, &px), d.shapes.len(), stats(&d).nodes);
            let sc = 3.0f32;
            let mut big = resvg::tiny_skia::Pixmap::new((w as f32 * sc) as u32, (h as f32 * sc) as u32).unwrap();
            big.fill(resvg::tiny_skia::Color::WHITE);
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(sc, sc), &mut big.as_mut());
            big.save_png(format!("{dir}/ref_{name}.png")).unwrap();
        }
    }

    /// Per-phase timings of the full pipeline (VECTORIZER_SAMPLE only).
    #[test]
    fn stage_timings() {
        let Ok(path) = std::env::var("VECTORIZER_SAMPLE") else { return };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let img = ColorImage { pixels: rgba.into_raw(), width: w as usize, height: h as usize };
        for preset in Preset::ALL {
            let st = Settings::from_preset(preset);
            let mut cfg = st.to_config();
            let t = std::time::Instant::now();
            if let Some(k) = st.palette_size() {
                cfg.palette = crate::palette::choose(&img, k);
            }
            let pal = t.elapsed().as_secs_f32();
            let mut s = Session::new(img.clone());
            let t0 = std::time::Instant::now();
            let mut marks: Vec<(vtracer::Phase, f32)> = Vec::new();
            let cancel = vtracer::CancelToken::new();
            let d = s
                .render_with_progress(&cfg, &cancel, &mut |p: vtracer::Progress| {
                    if marks.last().map(|m| m.0) != Some(p.phase) {
                        marks.push((p.phase, t0.elapsed().as_secs_f32()));
                    }
                })
                .unwrap();
            let total = t0.elapsed().as_secs_f32();
            let t = std::time::Instant::now();
            if let Some(prm) = st.refine_params() {
                let _ = crate::refine::refine(&d, s.image(), &prm);
            }
            let refine = t.elapsed().as_secs_f32();
            // Second render reuses the cached segmentation when only fitting changes.
            let t = std::time::Instant::now();
            let mut cfg2 = cfg.clone();
            cfg2.corner_threshold += 1;
            let _ = s.render(&cfg2).unwrap();
            let rerender = t.elapsed().as_secs_f32();
            let mut phases = String::new();
            for (i, (ph, at)) in marks.iter().enumerate() {
                let end = marks.get(i + 1).map_or(total, |m| m.1);
                phases += &format!(" {ph:?} {:.2}s", end - at);
            }
            println!("{w}x{h} {:<8} palette {pal:.2}s |{phases} | total {total:.2}s refine {refine:.2}s | re-fit {rerender:.2}s", preset.label());
        }
    }

    #[test]
    fn precision_timings() {
        let Ok(path) = std::env::var("VECTORIZER_SAMPLE") else { return };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let original = rgba.into_raw();
        let img = ColorImage { pixels: original.clone(), width: w as usize, height: h as usize };
        for preset in [Preset::Logo, Preset::Photo] {
            for prec in [5, 6, 7, 8] {
                let mut st = Settings::from_preset(preset);
                st.color_precision = prec;
                let mut cfg = st.to_config();
                if let Some(k) = st.palette_size() {
                    cfg.palette = crate::palette::choose(&img, k);
                }
                let t = std::time::Instant::now();
                let d = Session::new(img.clone()).render(&cfg).unwrap();
                let secs = t.elapsed().as_secs_f32();
                let svg = preview_svg(&d, false, 1.0);
                let tree = resvg::usvg::Tree::from_str(&svg, &Default::default()).unwrap();
                let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
                pm.fill(resvg::tiny_skia::Color::WHITE);
                resvg::render(&tree, Default::default(), &mut pm.as_mut());
                println!("{:<6} precision {prec}  {secs:6.2}s  shapes {:5}  error {:.2}", preset.label(), d.shapes.len(),
                    crate::palette::mean_error(&original, pm.data()));
            }
        }
    }

    #[test]
    fn fast_regions_compare() {
        use crate::regions::{Device, PaletteFrontend, Smooth};
        let Ok(path) = std::env::var("VECTORIZER_SAMPLE") else { return };
        let rgba = image::open(&path).unwrap().to_rgba8();
        let (w, h) = rgba.dimensions();
        let original = rgba.into_raw();
        let img = ColorImage { pixels: original.clone(), width: w as usize, height: h as usize };
        let error = |d: &VectorDoc| {
            let svg = preview_svg(d, false, 1.0);
            let tree = resvg::usvg::Tree::from_str(&svg, &Default::default()).unwrap();
            let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
            pm.fill(resvg::tiny_skia::Color::WHITE);
            resvg::render(&tree, Default::default(), &mut pm.as_mut());
            crate::palette::mean_error(&original, pm.data())
        };
        let mut devices = vec![("cpu".to_string(), Device::Cpu)];
        for g in crate::gpu::available() {
            let gpu = std::sync::Arc::new(crate::gpu::Gpu::open(Some(&g.name)).unwrap());
            devices.push((g.name.clone(), Device::Gpu(gpu)));
        }
        for (preset, ks) in [(Preset::Logo, vec![8]), (Preset::Photo, vec![16, 32, 64])] {
            let st = Settings::from_preset(preset);
            let mut cfg = st.to_config();
            if let Some(k) = st.palette_size() {
                cfg.palette = crate::palette::choose(&img, k);
            }
            let t = std::time::Instant::now();
            // VECTORIZER_SKIP_ENGINE skips the (slow) classic run on big images.
            if std::env::var("VECTORIZER_SKIP_ENGINE").is_err() {
            let d = Session::new(img.clone()).render(&cfg).unwrap();
            println!("{w}x{h} {:<6} engine            {:6.2}s shapes {:5} error {:.2}", preset.label(), t.elapsed().as_secs_f32(), d.shapes.len(), error(&d));
            }
            for k in ks {
                let mut cfg = st.to_config();
                let t = std::time::Instant::now();
                cfg.palette = crate::palette::choose(&img, k);
                let pal_t = t.elapsed().as_secs_f32();
                for (name, dev) in &devices {
                    let mut p = cfg.build().unwrap();
                    p.frontend = Box::new(PaletteFrontend {
                        palette: cfg.palette.clone(),
                        min_area: (st.filter_speckle * st.filter_speckle).max(1) as u32,
                        smooth: Smooth::default(),
                        device: dev.clone(),
                    });
                    let t = std::time::Instant::now();
                    let seg = p.segment(&img).unwrap();
                    let seg_t = t.elapsed().as_secs_f32();
                    let d = p.finish(&seg).unwrap();
                    let total = t.elapsed().as_secs_f32();
                    println!("{w}x{h} {:<6} k={k:<3} {:<28} palette {pal_t:.2}s regions {seg_t:6.2}s total {total:6.2}s shapes {:5} error {:.2}",
                        preset.label(), name, d.shapes.len(), error(&d));
                }
            }
        }
    }
}

