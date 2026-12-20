//! Choosing a limited palette from the image's own pixels.
//!
//! k-means in OKLab (a perceptual colour space), so the colours that cover
//! most of the picture get a slot. Each cluster is then snapped to an exact
//! colour of the image when one clearly dominates it, so flat artwork keeps
//! its real colours instead of averages blended with anti-aliased edges.

use std::collections::HashMap;

use vtracer::{Color, ColorImage};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Lab {
    pub fn dist2(&self, o: &Lab) -> f32 {
        let (dl, da, db) = (self.l - o.l, self.a - o.a, self.b - o.b);
        dl * dl + da * da + db * db
    }
}

fn to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let v = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

pub fn lab([r, g, b]: [u8; 3]) -> Lab {
    let (r, g, b) = (to_linear(r), to_linear(g), to_linear(b));
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    Lab {
        l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    }
}

pub fn rgb(c: Lab) -> [u8; 3] {
    let l = c.l + 0.396_337_78 * c.a + 0.215_803_76 * c.b;
    let m = c.l - 0.105_561_346 * c.a - 0.063_854_17 * c.b;
    let s = c.l - 0.089_484_18 * c.a - 1.291_485_5 * c.b;
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        to_srgb(4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s),
        to_srgb(-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s),
        to_srgb(-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s),
    ]
}

/// How much more hue and saturation count than lightness when clustering.
/// Plain k-means is dominated by lightness and, with few colours, settles on
/// muted greys; weighting chroma keeps the distinct hues people notice.
pub const CHROMA_WEIGHT: f32 = 2.0;

/// Up to `k` colours that best represent the visible pixels of `img`.
pub fn choose(img: &ColorImage, k: usize) -> Vec<Color> {
    choose_weighted(img, k, CHROMA_WEIGHT)
}

pub fn choose_weighted(img: &ColorImage, k: usize, chroma: f32) -> Vec<Color> {
    let lab = |c: [u8; 3]| {
        let v = lab(c);
        Lab { l: v.l, a: v.a * chroma, b: v.b * chroma }
    };
    let rgb = |v: Lab| rgb(Lab { l: v.l, a: v.a / chroma, b: v.b / chroma });
    let k = k.max(1);
    // Weighted unique colours (exact RGB), from at most ~200k sampled pixels.
    let total = img.width * img.height;
    let step = (total / 200_000).max(1);
    let mut counts: HashMap<[u8; 3], u32> = HashMap::new();
    for i in (0..total).step_by(step) {
        let p = &img.pixels[i * 4..i * 4 + 4];
        if p[3] < 128 {
            continue; // transparent: not part of the picture
        }
        *counts.entry([p[0], p[1], p[2]]).or_default() += 1;
    }
    if counts.is_empty() {
        return Vec::new();
    }
    let colours: Vec<([u8; 3], Lab, f32)> =
        counts.iter().map(|(c, n)| (*c, lab(*c), *n as f32)).collect();
    let weight: f32 = colours.iter().map(|c| c.2).sum();

    if colours.len() <= k {
        return colours.iter().map(|(c, _, _)| Color::new(c[0], c[1], c[2])).collect();
    }

    // k-means++ seeding, deterministic: always take the farthest weighted point.
    let first = colours.iter().max_by(|a, b| a.2.total_cmp(&b.2)).unwrap().1;
    let mut centres = vec![first];
    let mut near: Vec<f32> = colours.iter().map(|c| c.1.dist2(&first)).collect();
    while centres.len() < k {
        let (i, _) = near
            .iter()
            .zip(&colours)
            .map(|(d, c)| d * c.2.sqrt())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if near[i] <= 1e-6 {
            break; // fewer distinct colours than k
        }
        let c = colours[i].1;
        centres.push(c);
        for (n, col) in near.iter_mut().zip(&colours) {
            *n = n.min(col.1.dist2(&c));
        }
    }

    // Lloyd iterations.
    let mut assign = vec![0usize; colours.len()];
    for _ in 0..24 {
        for (a, c) in assign.iter_mut().zip(&colours) {
            *a = nearest(&centres, &c.1);
        }
        let mut sum = vec![(0f32, 0f32, 0f32, 0f32); centres.len()];
        for (a, c) in assign.iter().zip(&colours) {
            let s = &mut sum[*a];
            s.0 += c.1.l * c.2;
            s.1 += c.1.a * c.2;
            s.2 += c.1.b * c.2;
            s.3 += c.2;
        }
        let mut moved = 0f32;
        for (centre, s) in centres.iter_mut().zip(&sum) {
            if s.3 > 0.0 {
                let n = Lab { l: s.0 / s.3, a: s.1 / s.3, b: s.2 / s.3 };
                moved = moved.max(n.dist2(centre));
                *centre = n;
            }
        }
        if moved < 1e-8 {
            break;
        }
    }

    // Snap each cluster to its dominant exact colour when there is one.
    let mut best: Vec<Option<([u8; 3], f32)>> = vec![None; centres.len()];
    let mut size = vec![0f32; centres.len()];
    for (a, c) in assign.iter().zip(&colours) {
        size[*a] += c.2;
        if best[*a].is_none_or(|(_, n)| c.2 > n) {
            best[*a] = Some((c.0, c.2));
        }
    }
    let mut out: Vec<(f32, [u8; 3])> = Vec::new();
    for i in 0..centres.len() {
        if size[i] < weight * 0.0005 {
            continue; // negligible cluster
        }
        let colour = match best[i] {
            Some((c, n)) if n >= size[i] * 0.3 => c,
            _ => rgb(centres[i]),
        };
        if !out.iter().any(|(_, c)| *c == colour) {
            out.push((size[i], colour));
        }
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.into_iter().map(|(_, c)| Color::new(c[0], c[1], c[2])).collect()
}

fn nearest(centres: &[Lab], c: &Lab) -> usize {
    let mut best = (0, f32::MAX);
    for (i, k) in centres.iter().enumerate() {
        let d = k.dist2(c);
        if d < best.1 {
            best = (i, d);
        }
    }
    best.0
}

/// Mean perceptual colour difference (OKLab distance × 100) between two RGBA
/// images of the same size, over pixels opaque in `original`.
#[cfg(test)]
pub fn mean_error(original: &[u8], result: &[u8]) -> f32 {
    let mut sum = 0f64;
    let mut n = 0u64;
    for (o, r) in original.chunks_exact(4).zip(result.chunks_exact(4)) {
        if o[3] < 128 {
            continue;
        }
        let a = lab([o[0], o[1], o[2]]);
        let b = lab([r[0], r[1], r[2]]);
        sum += (a.dist2(&b) as f64).sqrt();
        n += 1;
    }
    (sum / n.max(1) as f64 * 100.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab_round_trips() {
        for c in [[0, 0, 0], [255, 255, 255], [200, 140, 90], [12, 200, 33], [90, 129, 113]] {
            let back = rgb(lab(c));
            for i in 0..3 {
                assert!((back[i] as i32 - c[i] as i32).abs() <= 1, "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn flat_art_keeps_exact_colours() {
        // Three flat colours plus a few blended edge pixels.
        let mut px = Vec::new();
        for i in 0..3000 {
            let c = match i % 30 {
                0..=13 => [220, 30, 30],
                14..=25 => [30, 60, 200],
                26..=28 => [255, 255, 255],
                _ => [125, 45, 115], // anti-aliased blend
            };
            px.extend([c[0], c[1], c[2], 255]);
        }
        let img = ColorImage { pixels: px, width: 3000, height: 1 };
        let pal: Vec<[u8; 3]> = choose(&img, 3).iter().map(|c| [c.r, c.g, c.b]).collect();
        assert!(pal.contains(&[220, 30, 30]) && pal.contains(&[30, 60, 200]), "{pal:?}");
    }
}
