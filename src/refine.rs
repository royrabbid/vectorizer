//! Edge refinement: a post-pass over a traced document that
//!
//! 1. moves every outline onto the true edge in the original image, to a
//!    fraction of a pixel, using the colour blend of anti-aliased edge pixels;
//! 2. finds corners on the refined outline;
//! 3. refits each stretch between corners with the simplest shape that stays
//!    within tolerance: a straight line, then a circular arc, then smooth
//!    cubic curves (Schneider's least-squares fit).
//!
//! The tracer follows whole-pixel boundaries, so on small or anti-aliased
//! images straight edges wobble and circles come out lumpy; this pass is what
//! makes them straight and round again.

use vtracer::ir::{MultiPath, PathCmd, Shape, SubPath, VectorDoc};
use vtracer::{ColorImage, PointF64};

#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// Largest distance, in pixels, a fitted shape may stray from the refined
    /// outline.
    pub tolerance: f64,
    /// Turns sharper than this (degrees, measured over a few pixels) are kept
    /// as corners.
    pub corner_angle: f64,
    /// Afterwards, fine-tune the control points against the image
    /// (optimize.rs).
    pub optimize: Option<crate::optimize::Params>,
}

impl Default for Params {
    fn default() -> Self {
        Self { tolerance: 0.5, corner_angle: 50.0, optimize: None }
    }
}

pub type P = PointF64;

pub fn p(x: f64, y: f64) -> P {
    P { x, y }
}
pub fn add(a: P, b: P) -> P {
    p(a.x + b.x, a.y + b.y)
}
pub fn sub(a: P, b: P) -> P {
    p(a.x - b.x, a.y - b.y)
}
pub fn mul(a: P, s: f64) -> P {
    p(a.x * s, a.y * s)
}
pub fn dot(a: P, b: P) -> f64 {
    a.x * b.x + a.y * b.y
}
pub fn len(a: P) -> f64 {
    dot(a, a).sqrt()
}
pub fn norm(a: P) -> P {
    let l = len(a);
    if l < 1e-12 { p(0.0, 0.0) } else { mul(a, 1.0 / l) }
}
pub fn dist(a: P, b: P) -> f64 {
    len(sub(a, b))
}

// ── Image sampling ─────────────────────────────────────────────────────────

pub struct Sampler<'a> {
    pub img: &'a ColorImage,
}

impl Sampler<'_> {
    fn px(&self, x: i64, y: i64) -> [f64; 3] {
        let x = x.clamp(0, self.img.width as i64 - 1) as usize;
        let y = y.clamp(0, self.img.height as i64 - 1) as usize;
        let i = (y * self.img.width + x) * 4;
        let q = &self.img.pixels[i..i + 3];
        [q[0] as f64, q[1] as f64, q[2] as f64]
    }

    /// Bilinear colour at a point in document space (pixel centres at +0.5).
    pub fn at(&self, q: P) -> [f64; 3] {
        let (fx, fy) = (q.x - 0.5, q.y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let c00 = self.px(x0, y0);
        let c10 = self.px(x0 + 1, y0);
        let c01 = self.px(x0, y0 + 1);
        let c11 = self.px(x0 + 1, y0 + 1);
        let mut out = [0.0; 3];
        for i in 0..3 {
            let top = c00[i] * (1.0 - tx) + c10[i] * tx;
            let bot = c01[i] * (1.0 - tx) + c11[i] * tx;
            out[i] = top * (1.0 - ty) + bot * ty;
        }
        out
    }
}

pub fn cdist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

// ── Flattening ─────────────────────────────────────────────────────────────

fn cubic_at(a: P, b: P, c: P, d: P, t: f64) -> P {
    let u = 1.0 - t;
    add(
        add(mul(a, u * u * u), mul(b, 3.0 * u * u * t)),
        add(mul(c, 3.0 * u * t * t), mul(d, t * t * t)),
    )
}

/// The closed outline as points about `step` pixels apart (last != first).
fn flatten(sp: &SubPath, step: f64) -> Vec<P> {
    let mut pts: Vec<P> = Vec::new();
    let mut cur = p(0.0, 0.0);
    let mut start = cur;
    let push_line = |pts: &mut Vec<P>, a: P, b: P| {
        let n = (dist(a, b) / step).ceil().max(1.0) as usize;
        for i in 1..=n {
            pts.push(add(a, mul(sub(b, a), i as f64 / n as f64)));
        }
    };
    for c in &sp.commands {
        match *c {
            PathCmd::MoveTo(q) => {
                cur = q;
                start = q;
                pts.push(q);
            }
            PathCmd::LineTo(q) => {
                push_line(&mut pts, cur, q);
                cur = q;
            }
            PathCmd::CubicTo(b, c2, d) => {
                let approx = dist(cur, b) + dist(b, c2) + dist(c2, d);
                let n = (approx / step).ceil().max(1.0) as usize;
                for i in 1..=n {
                    pts.push(cubic_at(cur, b, c2, d, i as f64 / n as f64));
                }
                cur = d;
            }
            PathCmd::Close => {
                if dist(cur, start) > 1e-9 {
                    push_line(&mut pts, cur, start);
                }
                cur = start;
            }
        }
    }
    if pts.len() > 1 && dist(pts[0], *pts.last().unwrap()) < 1e-9 {
        pts.pop();
    }
    pts
}

// ── Sub-pixel snapping ─────────────────────────────────────────────────────

/// Move each point along its normal onto the 50% blend between the colour
/// just inside the shape and the colour just outside. Points where the image
/// shows no clear edge of this shape take the shift of their neighbours, so
/// the outline never steps; long stretches without an edge (outlines hidden
/// under other shapes, soft gradients) stay where they are. Points marked in
/// `frozen` (next to corners, where the edge direction is ambiguous) are only
/// ever filled from their neighbours.
fn snap(pts: &[P], paint: [f64; 3], s: &Sampler, frozen: &[bool]) -> Vec<P> {
    let n = pts.len();
    if n < 8 {
        return pts.to_vec();
    }
    // Edge direction over +-NWIN points (+-3 px): wide enough that a pixel
    // staircase averages out to its true slope.
    const NWIN: usize = 2;
    let normal = |i: usize| {
        let t = norm(sub(pts[(i + NWIN) % n], pts[(i + n - NWIN) % n]));
        p(-t.y, t.x)
    };
    let mut shift: Vec<Option<f64>> = vec![None; n];
    for i in 0..n {
        if frozen[i] {
            continue;
        }
        let raw = normal(i);
        if len(raw) == 0.0 {
            continue;
        }
        // Orient the normal from inside (shape colour) to outside.
        let ca = s.at(add(pts[i], mul(raw, -1.5)));
        let cb = s.at(add(pts[i], mul(raw, 1.5)));
        let (nrm, inside, outside) =
            if cdist(ca, paint) <= cdist(cb, paint) { (raw, ca, cb) } else { (mul(raw, -1.0), cb, ca) };
        // Only a real edge of this shape: inside matches its paint and the
        // outside is clearly different.
        if cdist(inside, paint) > 60.0 || cdist(inside, outside) < 40.0 {
            continue;
        }
        let d = [outside[0] - inside[0], outside[1] - inside[1], outside[2] - inside[2]];
        let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let blend = |off: f64| {
            let c = s.at(add(pts[i], mul(nrm, off)));
            ((c[0] - inside[0]) * d[0] + (c[1] - inside[1]) * d[1] + (c[2] - inside[2]) * d[2]) / dd
        };
        // Walk across the edge in quarter-pixel steps; take the half-blend
        // crossing nearest the current outline.
        let mut prev_off = -1.5;
        let mut prev = blend(prev_off);
        let mut found: Option<f64> = None;
        let mut off = -1.25;
        while off <= 1.5 + 1e-9 {
            let cur = blend(off);
            if prev < 0.5 && cur >= 0.5 {
                let x = prev_off + (0.5 - prev) / (cur - prev).max(1e-9) * (off - prev_off);
                if found.is_none_or(|y| x.abs() < y.abs()) {
                    found = Some(x);
                }
            }
            prev = cur;
            prev_off = off;
            off += 0.25;
        }
        if let Some(x) = found.filter(|x| x.abs() <= 1.0) {
            // Express the shift along the unflipped normal.
            shift[i] = Some(if dot(raw, nrm) < 0.0 { -x } else { x });
        }
    }
    // Light smoothing (median of 3): the shift legitimately varies along each
    // pixel step, which is exactly what turns a staircase into a slope.
    let found: Vec<Option<f64>> = (0..n)
        .map(|i| {
            shift[i]?;
            let mut w: Vec<f64> = (0..7).filter_map(|k| shift[(i + n + k - 3) % n]).collect();
            w.sort_by(f64::total_cmp);
            Some(w[w.len() / 2])
        })
        .collect();
    // Fill gaps of up to 4 px by interpolating between the found shifts on
    // either side; longer gaps taper to zero over 2 px.
    const FILL: usize = 8;
    const TAPER: usize = 4;
    let mut out_shift = vec![0.0f64; n];
    if found.iter().all(Option::is_none) {
        return pts.to_vec();
    }
    for i in 0..n {
        if let Some(v) = found[i] {
            out_shift[i] = v;
            continue;
        }
        let back = (1..n).find_map(|k| found[(i + n - k) % n].map(|v| (k, v)));
        let fwd = (1..n).find_map(|k| found[(i + k) % n].map(|v| (k, v)));
        out_shift[i] = match (back, fwd) {
            (Some((kb, vb)), Some((kf, vf))) if kb + kf <= FILL => {
                vb + (vf - vb) * kb as f64 / (kb + kf) as f64
            }
            (Some((kb, vb)), Some((kf, vf))) => {
                let a = if kb <= TAPER { vb * (1.0 - kb as f64 / (TAPER + 1) as f64) } else { 0.0 };
                let b = if kf <= TAPER { vf * (1.0 - kf as f64 / (TAPER + 1) as f64) } else { 0.0 };
                a + b
            }
            _ => 0.0,
        };
    }
    (0..n).map(|i| add(pts[i], mul(normal(i), out_shift[i]))).collect()
}

// ── Corners ────────────────────────────────────────────────────────────────

/// Indices of corners: points where the outline turns sharply over a short
/// window, keeping only the sharpest point of each turn.
fn corners(pts: &[P], angle_deg: f64, step: f64, window_px: f64) -> Vec<usize> {
    let n = pts.len();
    let w = ((window_px / step).round() as usize).max(2);
    if n < 2 * w + 3 {
        return Vec::new();
    }
    let turn: Vec<f64> = (0..n)
        .map(|i| {
            let a = norm(sub(pts[i], pts[(i + n - w) % n]));
            let b = norm(sub(pts[(i + w) % n], pts[i]));
            dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
        })
        .collect();
    let mut out = Vec::new();
    for i in 0..n {
        if turn[i] < angle_deg {
            continue;
        }
        let is_max = (1..=w).all(|k| turn[i] >= turn[(i + k) % n] && turn[i] > turn[(i + n - k) % n]);
        if is_max {
            out.push(i);
        }
    }
    out
}

// ── Fitting ────────────────────────────────────────────────────────────────

enum Piece {
    Line(P),
    Cubic(P, P, P),
}

fn seg_dist(q: P, a: P, b: P) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 < 1e-12 {
        return dist(q, a);
    }
    let t = (dot(sub(q, a), ab) / l2).clamp(0.0, 1.0);
    dist(q, add(a, mul(ab, t)))
}

fn fits_line(pts: &[P], tol: f64) -> bool {
    let (a, b) = (pts[0], *pts.last().unwrap());
    pts.iter().all(|&q| seg_dist(q, a, b) <= tol)
}

/// Least-squares circle (Kåsa fit): centre and radius.
fn circle_fit(pts: &[P]) -> Option<(P, f64)> {
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|q| q.x).sum::<f64>() / n, pts.iter().map(|q| q.y).sum::<f64>() / n);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for q in pts {
        let (u, v) = (q.x - mx, q.y - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let r1 = 0.5 * (suuu + suvv);
    let r2 = 0.5 * (svvv + svuu);
    let uc = (r1 * svv - r2 * suv) / det;
    let vc = (r2 * suu - r1 * suv) / det;
    let r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    Some((p(uc + mx, vc + my), r))
}

/// An arc through `pts` as cubic pieces, if a circle fits within `tol`.
fn fit_arc(pts: &[P], tol: f64, closed: bool) -> Option<Vec<Piece>> {
    if pts.len() < 8 {
        return None;
    }
    let (c, r) = circle_fit(pts)?;
    let span = pts.windows(2).map(|w| dist(w[0], w[1])).sum::<f64>();
    // Very flat arcs are better left to lines and curves.
    if r < 1.5 || r > span * 2.0 || !r.is_finite() {
        return None;
    }
    if pts.iter().any(|&q| (dist(q, c) - r).abs() > tol) {
        return None;
    }
    // Sweep: unwrap the angle along the points.
    let ang = |q: P| (q.y - c.y).atan2(q.x - c.x);
    let mut total = 0.0;
    let mut prev = ang(pts[0]);
    for q in &pts[1..] {
        let a = ang(*q);
        let mut d = a - prev;
        while d > std::f64::consts::PI {
            d -= 2.0 * std::f64::consts::PI;
        }
        while d < -std::f64::consts::PI {
            d += 2.0 * std::f64::consts::PI;
        }
        total += d;
        prev = a;
    }
    let start = ang(pts[0]);
    if closed {
        total = 2.0 * std::f64::consts::PI * total.signum();
    }
    let segs = (total.abs() / std::f64::consts::FRAC_PI_2).ceil().max(1.0) as usize;
    let da = total / segs as f64;
    let k = 4.0 / 3.0 * (da / 4.0).tan();
    let mut out = Vec::new();
    for i in 0..segs {
        let a0 = start + da * i as f64;
        let a1 = a0 + da;
        let p0 = add(c, mul(p(a0.cos(), a0.sin()), r));
        let p3 = if closed && i + 1 == segs {
            pts[0]
        } else if !closed && i + 1 == segs {
            *pts.last().unwrap()
        } else {
            add(c, mul(p(a1.cos(), a1.sin()), r))
        };
        let p1 = add(p0, mul(p(-a0.sin(), a0.cos()), k * r));
        let p2 = sub(p3, mul(p(-a1.sin(), a1.cos()), k * r));
        out.push(Piece::Cubic(p1, p2, p3));
    }
    Some(out)
}

/// Schneider's algorithm (Graphics Gems): fit cubic Béziers to `pts` with the
/// given end tangents, splitting where the error is largest.
fn fit_cubics(pts: &[P], t1: P, t2: P, tol: f64, out: &mut Vec<Piece>, depth: usize) {
    let (a, d) = (pts[0], *pts.last().unwrap());
    if pts.len() <= 2 || depth > 24 {
        let l = dist(a, d) / 3.0;
        out.push(Piece::Cubic(add(a, mul(t1, l)), add(d, mul(t2, l)), d));
        return;
    }
    if fits_line(pts, tol * 0.5) {
        out.push(Piece::Line(d));
        return;
    }
    let mut u = chord_params(pts);
    let mut bez = generate(pts, &u, t1, t2);
    let (mut err, mut split) = max_error(pts, &bez, &u);
    if err <= tol {
        out.push(Piece::Cubic(bez[1], bez[2], bez[3]));
        return;
    }
    if err <= tol * 4.0 {
        for _ in 0..6 {
            u = reparam(pts, &u, &bez);
            bez = generate(pts, &u, t1, t2);
            (err, split) = max_error(pts, &bez, &u);
            if err <= tol {
                out.push(Piece::Cubic(bez[1], bez[2], bez[3]));
                return;
            }
        }
    }
    let split = split.clamp(1, pts.len() - 2);
    let tc = norm(sub(pts[split - 1], pts[split + 1]));
    fit_cubics(&pts[..=split], t1, tc, tol, out, depth + 1);
    fit_cubics(&pts[split..], mul(tc, -1.0), t2, tol, out, depth + 1);
}

fn chord_params(pts: &[P]) -> Vec<f64> {
    let mut u = vec![0.0; pts.len()];
    for i in 1..pts.len() {
        u[i] = u[i - 1] + dist(pts[i], pts[i - 1]);
    }
    let total = u[pts.len() - 1].max(1e-12);
    u.iter_mut().for_each(|v| *v /= total);
    u
}

fn generate(pts: &[P], u: &[f64], t1: P, t2: P) -> [P; 4] {
    let (first, last) = (pts[0], *pts.last().unwrap());
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (q, &t) in pts.iter().zip(u) {
        let s = 1.0 - t;
        let b0 = s * s * s;
        let b1 = 3.0 * t * s * s;
        let b2 = 3.0 * t * t * s;
        let b3 = t * t * t;
        let a1 = mul(t1, b1);
        let a2 = mul(t2, b2);
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);
        let tmp = sub(*q, add(mul(first, b0 + b1), mul(last, b2 + b3)));
        x0 += dot(a1, tmp);
        x1 += dot(a2, tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let seg = dist(first, last);
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - c01 * x1) / det, (c00 * x1 - x0 * c01) / det)
    } else {
        (seg / 3.0, seg / 3.0)
    };
    if al < seg * 1e-6 || ar < seg * 1e-6 {
        al = seg / 3.0;
        ar = seg / 3.0;
    }
    [first, add(first, mul(t1, al)), add(last, mul(t2, ar)), last]
}

fn bez_at(b: &[P; 4], t: f64) -> P {
    cubic_at(b[0], b[1], b[2], b[3], t)
}

fn max_error(pts: &[P], b: &[P; 4], u: &[f64]) -> (f64, usize) {
    let mut best = (0.0, pts.len() / 2);
    for i in 1..pts.len() - 1 {
        let d = dist(bez_at(b, u[i]), pts[i]);
        if d > best.0 {
            best = (d, i);
        }
    }
    best
}

fn reparam(pts: &[P], u: &[f64], b: &[P; 4]) -> Vec<f64> {
    let d1 = [mul(sub(b[1], b[0]), 3.0), mul(sub(b[2], b[1]), 3.0), mul(sub(b[3], b[2]), 3.0)];
    let d2 = [mul(sub(d1[1], d1[0]), 2.0), mul(sub(d1[2], d1[1]), 2.0)];
    pts.iter()
        .zip(u)
        .map(|(q, &t)| {
            let s = 1.0 - t;
            let qp = bez_at(b, t);
            let q1 = add(add(mul(d1[0], s * s), mul(d1[1], 2.0 * s * t)), mul(d1[2], t * t));
            let q2 = add(mul(d2[0], s), mul(d2[1], t));
            let num = dot(sub(qp, *q), q1);
            let den = dot(q1, q1) + dot(sub(qp, *q), q2);
            if den.abs() < 1e-12 { t } else { (t - num / den).clamp(0.0, 1.0) }
        })
        .collect()
}

/// Fit one open run (corner to corner): line, then arc, then cubics.
fn fit_run(run: &[P], tol: f64, out: &mut Vec<Piece>) {
    let end = *run.last().unwrap();
    if run.len() < 3 || fits_line(run, tol) {
        out.push(Piece::Line(end));
        return;
    }
    if let Some(arc) = fit_arc(run, tol, false) {
        out.extend(arc);
        return;
    }
    let k = 2.min(run.len() - 1);
    let t1 = norm(sub(run[k], run[0]));
    let t2 = norm(sub(run[run.len() - 1 - k], end));
    fit_cubics(run, t1, t2, tol, out, 0);
}

/// Total-least-squares line through `pts`: a point on it and its direction.
fn line_fit(pts: &[P]) -> (P, P) {
    let n = pts.len() as f64;
    let c = p(pts.iter().map(|q| q.x).sum::<f64>() / n, pts.iter().map(|q| q.y).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for q in pts {
        let (x, y) = (q.x - c.x, q.y - c.y);
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    (c, p(theta.cos(), theta.sin()))
}

fn intersect(a: (P, P), b: (P, P)) -> Option<P> {
    let det = a.1.x * b.1.y - a.1.y * b.1.x;
    if det.abs() < 0.17 {
        return None; // nearly parallel (under ~10 degrees)
    }
    let d = sub(b.0, a.0);
    let t = (d.x * b.1.y - d.y * b.1.x) / det;
    Some(add(a.0, mul(a.1, t)))
}

enum Run {
    /// Straight, with its least-squares line.
    Line((P, P)),
    Curved,
}

fn refine_subpath(sp: &SubPath, paint: [f64; 3], s: &Sampler, prm: &Params) -> Option<SubPath> {
    const STEP: f64 = 0.5;
    let raw = flatten(sp, STEP);
    let n = raw.len();
    if n < 12 {
        return None;
    }
    let tol = prm.tolerance;
    // Corners on the traced outline; the 1.5 px around each is frozen while
    // snapping, because the edge direction there is ambiguous.
    let cs = corners(&raw, prm.corner_angle, STEP, 2.0);
    let mut frozen = vec![false; n];
    for &c in &cs {
        for k in 0..=3 {
            frozen[(c + k) % n] = true;
            frozen[(c + n - k) % n] = true;
        }
    }
    let pts = snap(&raw, paint, s, &frozen);

    let mut pieces = Vec::new();
    let start;
    if cs.is_empty() {
        // A smooth closed outline: a full circle if one fits.
        if let Some(arc) = fit_arc(&pts, tol, true) {
            start = pts[0];
            pieces.extend(arc);
        } else {
            let t = norm(sub(pts[2], pts[n - 2]));
            let mut ring = pts.clone();
            ring.push(pts[0]);
            start = pts[0];
            fit_cubics(&ring, t, mul(t, -1.0), tol, &mut pieces, 0);
        }
    } else {
        // Split into runs between corners and classify each.
        let m = cs.len();
        let mut runs: Vec<(Vec<P>, Run)> = Vec::with_capacity(m);
        for k in 0..m {
            let (a, b) = (cs[k], cs[(k + 1) % m]);
            let count = if b > a { b - a } else { b + n - a };
            let run: Vec<P> = (0..=count).map(|j| pts[(a + j) % n]).collect();
            // Judge straightness on the interior, away from the corners.
            let inner: Vec<P> = if run.len() > 10 { run[3..run.len() - 3].to_vec() } else { run.clone() };
            let line = line_fit(&inner);
            let straight = run.len() >= 4
                && inner.iter().all(|&q| {
                    let d = sub(q, line.0);
                    (d.x * line.1.y - d.y * line.1.x).abs() <= tol
                });
            runs.push((run, if straight { Run::Line(line) } else { Run::Curved }));
        }
        // Corner positions: where two straight runs meet, the exact
        // intersection of their lines (if it is close to the traced corner).
        let corner_pt: Vec<P> = (0..m)
            .map(|k| {
                let traced = pts[cs[k]];
                match (&runs[(k + m - 1) % m].1, &runs[k].1) {
                    (Run::Line(a), Run::Line(b)) => intersect(*a, *b)
                        .filter(|q| dist(*q, traced) <= 2.0)
                        .unwrap_or(traced),
                    _ => traced,
                }
            })
            .collect();
        start = corner_pt[0];
        for k in 0..m {
            let end = corner_pt[(k + 1) % m];
            match &runs[k].1 {
                Run::Line(_) => pieces.push(Piece::Line(end)),
                Run::Curved => {
                    let mut run = runs[k].0.clone();
                    run[0] = corner_pt[k];
                    *run.last_mut().unwrap() = end;
                    fit_run(&run, tol, &mut pieces);
                }
            }
        }
    }
    let mut cmds = vec![PathCmd::MoveTo(start)];
    for pc in pieces {
        cmds.push(match pc {
            Piece::Line(q) => PathCmd::LineTo(q),
            Piece::Cubic(a, b, c) => PathCmd::CubicTo(a, b, c),
        });
    }
    cmds.push(PathCmd::Close);
    Some(SubPath { commands: cmds })
}

/// Refine every outline of `doc` against the source image, using all cores.
pub fn refine(doc: &VectorDoc, img: &ColorImage, prm: &Params) -> VectorDoc {
    let s = Sampler { img };
    let shapes = crate::regions::par_map(doc.shapes.len(), |i| {
        let shape = &doc.shapes[i];
        let c = shape.paint.color();
        let paint = [c.r as f64, c.g as f64, c.b as f64];
        let mut path = MultiPath::new();
        for sp in &shape.path.subpaths {
            let mut out = refine_subpath(sp, paint, &s, prm).unwrap_or_else(|| sp.clone());
            if let Some(op) = &prm.optimize {
                if let Some(o) = crate::optimize::subpath(&out, paint, &s, op) {
                    out = o;
                }
            }
            path.push(out);
        }
        Some(Shape { paint: shape.paint, path })
    });
    VectorDoc { width: doc.width, height: doc.height, shapes: shapes.into_iter().flatten().collect() }
}
