//! Fast colour regions: a replacement for the engine's hierarchical colour
//! clustering, built from per-pixel steps that run on the GPU (see gpu.rs) or
//! on all CPU cores.
//!
//! 1. Smooth: an edge-preserving (bilateral) filter in OKLab removes noise and
//!    JPEG grain without blurring edges between colour areas.
//! 2. Assign: every pixel takes its nearest palette colour.
//! 3. Clean up (CPU): connected areas smaller than the speckle size are
//!    absorbed into the neighbour they share most border with.
//! 4. Each remaining connected area becomes one layer for the engine, which
//!    traces and fits curves to it as usual.
//!
//! Steps 1 and 2 are the per-pixel work, which is what a GPU is good at; the
//! engine's own clustering is a sequential merge process that a GPU cannot
//! speed up.

use std::sync::Arc;

use visioncortex::BinaryImage;
use vtracer::frontend::Frontend;
use vtracer::ir::{Layer, Paint, RegionMask};
use vtracer::{Color, ColorImage, Error, PointI32, Segmentation};

use crate::palette::{self, CHROMA_WEIGHT};

/// Label of transparent pixels (not part of any region).
pub const NONE: u16 = u16::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smooth {
    /// Filter radius in pixels (0 = no smoothing).
    pub radius: u32,
    /// Colour difference (OKLab, chroma weighted) treated as an edge.
    pub range: f32,
    pub passes: u32,
}

impl Default for Smooth {
    fn default() -> Self {
        Self { radius: 2, range: 0.06, passes: 2 }
    }
}

/// Pixels as chroma-weighted OKLab, alpha < 128 as `None`-marked (NaN L).
pub fn to_lab(img: &ColorImage) -> Vec<[f32; 4]> {
    let px = &img.pixels;
    par_map(img.width * img.height, |i| {
        let p = &px[i * 4..i * 4 + 4];
        let v = palette::lab([p[0], p[1], p[2]]);
        [v.l, v.a * CHROMA_WEIGHT, v.b * CHROMA_WEIGHT, if p[3] < 128 { 0.0 } else { 1.0 }]
    })
}

/// Palette colours in the same space as `to_lab`.
pub fn palette_lab(palette: &[Color]) -> Vec<[f32; 4]> {
    palette
        .iter()
        .map(|c| {
            let v = palette::lab([c.r, c.g, c.b]);
            [v.l, v.a * CHROMA_WEIGHT, v.b * CHROMA_WEIGHT, 1.0]
        })
        .collect()
}

/// CPU version of the smoothing and assignment steps (all cores).
pub fn labels_cpu(img: &ColorImage, palette: &[Color], smooth: Smooth) -> Vec<u16> {
    let (w, h) = (img.width, img.height);
    let mut lab = to_lab(img);
    if smooth.radius > 0 {
        for _ in 0..smooth.passes {
            lab = bilateral(&lab, w, h, smooth);
        }
    }
    let pal = palette_lab(palette);
    par_map(w * h, |i| nearest(&lab[i], &pal))
}

fn bilateral(src: &[[f32; 4]], w: usize, h: usize, s: Smooth) -> Vec<[f32; 4]> {
    let r = s.radius as i64;
    let inv_space = 1.0 / (2.0 * (r as f32 / 1.5).max(0.5).powi(2));
    let inv_range = 1.0 / (2.0 * s.range * s.range);
    par_map(w * h, |i| {
        let c = src[i];
        if c[3] == 0.0 {
            return c;
        }
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        let mut acc = [0f32; 3];
        let mut wsum = 0f32;
        for dy in -r..=r {
            let yy = y + dy;
            if yy < 0 || yy >= h as i64 {
                continue;
            }
            for dx in -r..=r {
                let xx = x + dx;
                if xx < 0 || xx >= w as i64 {
                    continue;
                }
                let q = src[yy as usize * w + xx as usize];
                if q[3] == 0.0 {
                    continue;
                }
                let d2 = (q[0] - c[0]).powi(2) + (q[1] - c[1]).powi(2) + (q[2] - c[2]).powi(2);
                let wt = (-((dx * dx + dy * dy) as f32) * inv_space - d2 * inv_range).exp();
                acc[0] += q[0] * wt;
                acc[1] += q[1] * wt;
                acc[2] += q[2] * wt;
                wsum += wt;
            }
        }
        [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, 1.0]
    })
}

fn nearest(p: &[f32; 4], pal: &[[f32; 4]]) -> u16 {
    if p[3] == 0.0 {
        return NONE;
    }
    let mut best = (f32::MAX, 0u16);
    for (i, q) in pal.iter().enumerate() {
        let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
        if d < best.0 {
            best = (d, i as u16);
        }
    }
    best.1
}

/// 4-connected components of equal labels: (component per pixel, areas).
fn components(labels: &[u16], w: usize, h: usize) -> (Vec<u32>, Vec<u32>) {
    const UNSET: u32 = u32::MAX;
    let mut comp = vec![UNSET; w * h];
    let mut areas = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if comp[start] != UNSET {
            continue;
        }
        let id = areas.len() as u32;
        let l = labels[start];
        let mut area = 0u32;
        comp[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            area += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if comp[j] == UNSET && labels[j] == l {
                    comp[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        areas.push(area);
    }
    (comp, areas)
}

/// Absorb connected areas smaller than `min_area` into the neighbouring colour
/// they share the longest border with.
pub fn remove_specks(labels: &mut [u16], w: usize, h: usize, min_area: u32) {
    if min_area <= 1 {
        return;
    }
    for _round in 0..4 {
        let (comp, areas) = components(labels, w, h);
        // Dense slot per small component; border counts as a short list of
        // (label, count) per slot (specks touch few colours).
        let mut slot = vec![u32::MAX; areas.len()];
        let mut lists: Vec<Vec<(u16, u32)>> = Vec::new();
        for (c, &a) in areas.iter().enumerate() {
            if a < min_area {
                slot[c] = lists.len() as u32;
                lists.push(Vec::new());
            }
        }
        if lists.is_empty() {
            return;
        }
        for i in 0..w * h {
            let c = comp[i];
            let s = slot[c as usize];
            if s == u32::MAX || labels[i] == NONE {
                continue;
            }
            let (x, y) = (i % w, i / w);
            let list = &mut lists[s as usize];
            let mut see = |j: usize| {
                let l = labels[j];
                if comp[j] != c && l != NONE {
                    match list.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += 1,
                        None => list.push((l, 1)),
                    }
                }
            };
            if x > 0 {
                see(i - 1);
            }
            if x + 1 < w {
                see(i + 1);
            }
            if y > 0 {
                see(i - w);
            }
            if y + 1 < h {
                see(i + w);
            }
        }
        let target: Vec<u16> = lists
            .iter()
            .map(|l| l.iter().max_by_key(|e| (e.1, std::cmp::Reverse(e.0))).map_or(NONE, |e| e.0))
            .collect();
        let mut changed = false;
        for i in 0..w * h {
            let s = slot[comp[i] as usize];
            if s != u32::MAX {
                let t = target[s as usize];
                if t != NONE && labels[i] != t {
                    labels[i] = t;
                    changed = true;
                }
            }
        }
        if !changed {
            return;
        }
    }
}

/// One layer per connected area, painted with its palette colour.
pub fn to_segmentation(labels: &[u16], w: usize, h: usize, palette: &[Color]) -> Segmentation {
    let (comp, areas) = components(labels, w, h);
    let n = areas.len();
    let mut bbox = vec![(usize::MAX, usize::MAX, 0usize, 0usize); n];
    let mut colour = vec![NONE; n];
    for i in 0..w * h {
        let c = comp[i] as usize;
        let (x, y) = (i % w, i / w);
        let b = &mut bbox[c];
        b.0 = b.0.min(x);
        b.1 = b.1.min(y);
        b.2 = b.2.max(x);
        b.3 = b.3.max(y);
        colour[c] = labels[i];
    }
    let mut masks: Vec<Option<BinaryImage>> = (0..n)
        .map(|c| {
            (colour[c] != NONE).then(|| {
                let b = bbox[c];
                BinaryImage::new_w_h(b.2 - b.0 + 1, b.3 - b.1 + 1)
            })
        })
        .collect();
    for i in 0..w * h {
        let c = comp[i] as usize;
        if let Some(m) = &mut masks[c] {
            let b = bbox[c];
            m.set_pixel(i % w - b.0, i / w - b.1, true);
        }
    }
    let mut seg = Segmentation::new(w as u32, h as u32);
    // Larger areas first (painted underneath) so stacked mode overdraws well.
    let mut order: Vec<usize> = (0..n).filter(|&c| masks[c].is_some()).collect();
    order.sort_by_key(|&c| std::cmp::Reverse(areas[c]));
    for c in order {
        let b = bbox[c];
        seg.layers.push(Layer {
            paint: Paint::Solid(palette[colour[c] as usize]),
            mask: RegionMask::new(masks[c].take().unwrap(), PointI32 { x: b.0 as i32, y: b.1 as i32 }),
        });
    }
    seg
}

/// Where the per-pixel steps run.
#[derive(Clone)]
pub enum Device {
    Cpu,
    Gpu(Arc<crate::gpu::Gpu>),
}

/// Engine frontend that segments with a fixed palette.
pub struct PaletteFrontend {
    pub palette: Vec<Color>,
    pub min_area: u32,
    pub smooth: Smooth,
    pub device: Device,
}

impl PaletteFrontend {
    pub fn labels(&self, img: &ColorImage) -> Vec<u16> {
        match &self.device {
            Device::Cpu => labels_cpu(img, &self.palette, self.smooth),
            Device::Gpu(g) => g
                .labels(img, &self.palette, self.smooth)
                .unwrap_or_else(|e| {
                    eprintln!("vectorizer: GPU failed ({e}), using the CPU");
                    labels_cpu(img, &self.palette, self.smooth)
                }),
        }
    }
}

impl Frontend for PaletteFrontend {
    fn segment(&self, img: &ColorImage) -> Result<Segmentation, Error> {
        if img.width == 0 || img.height == 0 {
            return Err(Error::EmptyImage);
        }
        let (w, h) = (img.width, img.height);
        let prof = std::env::var("VECTORIZER_PROFILE").is_ok();
        let t = std::time::Instant::now();
        let mut labels = self.labels(img);
        let t1 = t.elapsed();
        remove_specks(&mut labels, w, h, self.min_area);
        let t2 = t.elapsed();
        let seg = to_segmentation(&labels, w, h, &self.palette);
        if prof {
            eprintln!("  labels {:?} specks {:?} layers {:?}", t1, t2 - t1, t.elapsed() - t2);
        }
        Ok(seg)
    }
}

/// `f(i)` for i in 0..n on all cores.
pub fn par_map<T: Send + Default + Clone>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, v) in part.iter_mut().enumerate() {
                    *v = f(k * chunk + j);
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specks_are_absorbed() {
        // 6x4: left half 0, right half 1, one stray pixel of 1 on the left.
        let (w, h) = (6, 4);
        let mut l: Vec<u16> = (0..w * h).map(|i| if i % w < 3 { 0 } else { 1 }).collect();
        l[w + 1] = 1;
        remove_specks(&mut l, w, h, 2);
        assert_eq!(l[w + 1], 0);
        let seg = to_segmentation(&l, w, h, &[Color::new(0, 0, 0), Color::new(255, 255, 255)]);
        assert_eq!(seg.layers.len(), 2);
    }
}
