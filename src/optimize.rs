//! Curve optimisation: nudges every control point of an outline so the
//! rendered shape lines up with the edges in the source image.
//!
//! Ideas taken from "Towards Layer-wise Image Vectorization" (LIVE, Ma et
//! al., CVPR 2022), without its differentiable renderer:
//!
//! * the error is measured only close to the outline (LIVE's unsigned-distance
//!   focal weighting), here by sampling the image along each curve's normal
//!   and finding where the anti-aliased colour blend crosses 50%;
//! * cubic pieces are kept from looping over themselves with LIVE's
//!   self-crossing ("Xing") test on the control polygon.
//!
//! Each round measures how far every sample sits from the true edge, then
//! moves each control point by the weighted average of the shifts it
//! influences (weights = Bézier basis × edge confidence), a damped
//! Gauss-Newton step. Lines stay straight, smooth joins stay smooth, and an
//! outline that does not end up closer to the image is left as it was.

use vtracer::ir::{PathCmd, SubPath};

use crate::refine::{Sampler, add, cdist, dist, dot, len, mul, norm, p, sub, P};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    pub iterations: usize,
    /// Furthest an on-curve point may move from where it started (pixels).
    pub max_move: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { iterations: 30, max_move: 1.5 }
    }
}

#[derive(Clone, Copy)]
enum Seg {
    /// Indices of start and end anchors.
    Line(usize, usize),
    /// Start anchor, two handles, end anchor.
    Cubic(usize, usize, usize, usize),
}

/// An outline as shared points and the segments between them.
struct Outline {
    pts: Vec<P>,
    segs: Vec<Seg>,
    /// For each handle, the anchor it belongs to.
    owner: Vec<Option<usize>>,
    /// Smooth joins: (incoming handle, anchor, outgoing handle).
    smooth: Vec<(usize, usize, usize)>,
}

fn parse(sp: &SubPath) -> Option<Outline> {
    let mut cmds = sp.commands.iter();
    let PathCmd::MoveTo(start) = *cmds.next()? else { return None };
    let mut pts = vec![start];
    let mut owner = vec![None];
    let mut segs = Vec::new();
    let mut cur = 0usize;
    let mut closed = false;
    // Anchor index for an end point: the start if the path returns to it.
    let rest: Vec<&PathCmd> = cmds.collect();
    for (k, c) in rest.iter().enumerate() {
        let last_draw = rest[k + 1..].iter().all(|c| matches!(c, PathCmd::Close));
        let end_at = |q: P, pts: &mut Vec<P>, owner: &mut Vec<Option<usize>>| {
            if last_draw && dist(q, start) < 1e-6 {
                0
            } else {
                pts.push(q);
                owner.push(None);
                pts.len() - 1
            }
        };
        match **c {
            PathCmd::MoveTo(_) => return None, // several loops in one subpath: leave alone
            PathCmd::LineTo(q) => {
                let e = end_at(q, &mut pts, &mut owner);
                segs.push(Seg::Line(cur, e));
                cur = e;
            }
            PathCmd::CubicTo(a, b, q) => {
                pts.push(a);
                owner.push(Some(cur));
                let ia = pts.len() - 1;
                pts.push(b);
                owner.push(None);
                let ib = pts.len() - 1;
                let e = end_at(q, &mut pts, &mut owner);
                owner[ib] = Some(e);
                segs.push(Seg::Cubic(cur, ia, ib, e));
                cur = e;
            }
            PathCmd::Close => {
                if cur != 0 {
                    segs.push(Seg::Line(cur, 0));
                    cur = 0;
                }
                closed = true;
            }
        }
    }
    if !closed || segs.len() < 2 {
        return None;
    }
    // Smooth joins between consecutive cubics.
    let mut smooth = Vec::new();
    for i in 0..segs.len() {
        if let (Seg::Cubic(_, _, hin, a), Seg::Cubic(a2, hout, _, _)) = (segs[i], segs[(i + 1) % segs.len()]) {
            if a != a2 {
                continue;
            }
            let (u, v) = (norm(sub(pts[a], pts[hin])), norm(sub(pts[hout], pts[a])));
            if len(u) > 0.0 && len(v) > 0.0 && dot(u, v) > 15f64.to_radians().cos() {
                smooth.push((hin, a, hout));
            }
        }
    }
    Some(Outline { pts, segs, owner, smooth })
}

fn write(o: &Outline) -> SubPath {
    let mut cmds = vec![PathCmd::MoveTo(o.pts[0])];
    for s in &o.segs {
        cmds.push(match *s {
            Seg::Line(_, e) => PathCmd::LineTo(o.pts[e]),
            Seg::Cubic(_, a, b, e) => PathCmd::CubicTo(o.pts[a], o.pts[b], o.pts[e]),
        });
    }
    cmds.push(PathCmd::Close);
    SubPath { commands: cmds }
}

const PROBE: f64 = 1.75;

/// Where the image edge is relative to `q`, along `n`: (signed shift along
/// `n`, confidence). None where the image shows no edge of this shape.
fn measure(s: &Sampler, q: P, n: P, paint: [f64; 3]) -> Option<(f64, f64)> {
    // Probes close to the outline, so thin strokes (3 px) are not crossed.
    let ca = s.at(add(q, mul(n, -PROBE)));
    let cb = s.at(add(q, mul(n, PROBE)));
    let (nrm, inside, outside) = if cdist(ca, paint) <= cdist(cb, paint) { (n, ca, cb) } else { (mul(n, -1.0), cb, ca) };
    let contrast = cdist(inside, outside);
    if cdist(inside, paint) > 60.0 || contrast < 40.0 {
        return None;
    }
    let d = [outside[0] - inside[0], outside[1] - inside[1], outside[2] - inside[2]];
    let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let blend = |off: f64| {
        let c = s.at(add(q, mul(nrm, off)));
        ((c[0] - inside[0]) * d[0] + (c[1] - inside[1]) * d[1] + (c[2] - inside[2]) * d[2]) / dd
    };
    let mut prev_off = -PROBE;
    let mut prev = blend(prev_off);
    let mut found: Option<f64> = None;
    let mut off = -PROBE + 0.25;
    while off <= PROBE + 1e-9 {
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
    let x = found.filter(|x| x.abs() <= PROBE - 0.5)?;
    // Focal weighting: trust edges close to the outline most.
    let w = (1.0 - x.abs() / (PROBE + 0.5)) * (contrast / 120.0).min(1.0);
    Some((if dot(n, nrm) < 0.0 { -x } else { x }, w))
}

/// Samples along a segment: (point, unit normal, control indices, basis weights).
fn samples(o: &Outline, seg: Seg, out: &mut Vec<(P, P, [usize; 4], [f64; 4])>) {
    const STEP: f64 = 0.5;
    match seg {
        Seg::Line(a, b) => {
            let (pa, pb) = (o.pts[a], o.pts[b]);
            let l = dist(pa, pb);
            if l < 1e-6 {
                return;
            }
            let t = norm(sub(pb, pa));
            let n = p(-t.y, t.x);
            let k = (l / STEP).ceil() as usize;
            for j in 0..k {
                let u = (j as f64 + 0.5) / k as f64;
                out.push((add(pa, mul(sub(pb, pa), u)), n, [a, b, a, b], [1.0 - u, u, 0.0, 0.0]));
            }
        }
        Seg::Cubic(i0, i1, i2, i3) => {
            let [p0, p1, p2, p3] = [o.pts[i0], o.pts[i1], o.pts[i2], o.pts[i3]];
            let l = dist(p0, p1) + dist(p1, p2) + dist(p2, p3);
            let k = (l / STEP).ceil().max(2.0) as usize;
            for j in 0..k {
                let t = (j as f64 + 0.5) / k as f64;
                let s = 1.0 - t;
                let b = [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t];
                let q = add(add(mul(p0, b[0]), mul(p1, b[1])), add(mul(p2, b[2]), mul(p3, b[3])));
                let d = add(
                    add(mul(sub(p1, p0), s * s), mul(sub(p2, p1), 2.0 * s * t)),
                    mul(sub(p3, p2), t * t),
                );
                let d = norm(d);
                if len(d) == 0.0 {
                    continue;
                }
                out.push((q, p(-d.y, d.x), [i0, i1, i2, i3], b));
            }
        }
    }
}

fn cross(a: P, b: P) -> f64 {
    a.x * b.y - a.y * b.x
}

/// LIVE's self-crossing loss for one cubic: > 0 when the control polygon
/// folds back on itself, the shape that makes a curve loop.
pub fn xing(a: P, b: P, c: P, d: P) -> f64 {
    let (ab, bc, cd) = (sub(b, a), sub(c, b), sub(d, c));
    let den = len(ab) * len(cd);
    if den < 1e-12 {
        return 0.0;
    }
    let d2 = cross(ab, cd) / den;
    if cross(ab, bc) > 0.0 { (-d2).max(0.0) } else { d2.max(0.0) }
}

/// Mean distance of the outline from the image edge, and how many samples
/// found an edge.
fn edge_error(o: &Outline, s: &Sampler, paint: [f64; 3]) -> (f64, usize) {
    let mut smp = Vec::new();
    for &seg in &o.segs {
        samples(o, seg, &mut smp);
    }
    let (mut sum, mut n) = (0.0, 0usize);
    for (q, nrm, _, _) in smp {
        if let Some((x, _)) = measure(s, q, nrm, paint) {
            sum += x.abs();
            n += 1;
        }
    }
    (if n == 0 { 0.0 } else { sum / n as f64 }, n)
}

/// Data energy near the outline (after Yang et al.): along each sample's
/// normal, the colour an anti-aliased render would give (paint blended with
/// what lies outside) against the image. Lower is better.
fn band_energy(o: &Outline, s: &Sampler, paint: [f64; 3]) -> f64 {
    let mut smp = Vec::new();
    for &seg in &o.segs {
        samples(o, seg, &mut smp);
    }
    let mut e = 0.0;
    for (q, n, _, _) in smp {
        let ca = s.at(add(q, mul(n, -2.5)));
        let cb = s.at(add(q, mul(n, 2.5)));
        // Outward = the side that looks less like the paint.
        let (nrm, outside) = if cdist(ca, paint) <= cdist(cb, paint) { (n, cb) } else { (mul(n, -1.0), ca) };
        if cdist(outside, paint) < 40.0 {
            continue; // no edge here to judge by
        }
        for k in -3..=3 {
            let off = k as f64 * 0.5;
            let cov = (0.5 - off).clamp(0.0, 1.0);
            let c = s.at(add(q, mul(nrm, off)));
            let mut d2 = 0.0;
            for i in 0..3 {
                let pred = cov * paint[i] + (1.0 - cov) * outside[i];
                d2 += (pred - c[i]).powi(2);
            }
            e += d2.min(150.0 * 150.0);
        }
    }
    e
}

fn loops(o: &Outline) -> usize {
    o.segs
        .iter()
        .filter(|s| match **s {
            Seg::Cubic(a, b, c, d) => xing(o.pts[a], o.pts[b], o.pts[c], o.pts[d]) > 1e-3,
            Seg::Line(..) => false,
        })
        .count()
}

/// Optimise one closed outline of a shape painted `paint`. Returns None when
/// nothing improved (keep the input).
pub fn subpath(sp: &SubPath, paint: [f64; 3], s: &Sampler, prm: &Params) -> Option<SubPath> {
    let mut o = parse(sp)?;
    let orig = o.pts.clone();
    let (_, found0) = edge_error(&o, s, paint);
    if found0 < 4 {
        return None;
    }
    let energy0 = band_energy(&o, s, paint);
    // Handle offsets from their anchors at the start, and each segment's
    // chord, for the short-handle rule.
    let offset0: Vec<P> = (0..o.pts.len())
        .map(|i| o.owner[i].map_or(p(0.0, 0.0), |a| sub(o.pts[i], o.pts[a])))
        .collect();
    let loops0 = loops(&o);
    const DAMP: f64 = 0.7;
    const HOLD: f64 = 0.5; // pull towards the start (anchors) or the anchor (handles)
    let n = o.pts.len();
    let mut smp = Vec::new();
    for _ in 0..prm.iterations {
        smp.clear();
        for &seg in &o.segs {
            samples(&o, seg, &mut smp);
        }
        let mut num = vec![p(0.0, 0.0); n];
        let mut den = vec![0.0f64; n];
        for &(q, nrm, idx, b) in &smp {
            let Some((x, w)) = measure(s, q, nrm, paint) else { continue };
            for k in 0..4 {
                if b[k] > 0.0 {
                    num[idx[k]] = add(num[idx[k]], mul(nrm, w * b[k] * x));
                    den[idx[k]] += w * b[k];
                }
            }
        }
        // Anchors first, then handles, which follow their anchor where the
        // image says nothing about them.
        let mut step = vec![p(0.0, 0.0); n];
        for i in 0..n {
            if o.owner[i].is_none() {
                let hold = mul(sub(orig[i], o.pts[i]), HOLD);
                step[i] = mul(add(num[i], hold), DAMP / (den[i] + HOLD));
            }
        }
        for i in 0..n {
            if let Some(a) = o.owner[i] {
                let follow = mul(step[a], HOLD);
                step[i] = mul(add(num[i], follow), DAMP / (den[i] + HOLD));
                if den[i] == 0.0 {
                    step[i] = step[a];
                }
            }
        }
        let mut biggest = 0.0f64;
        for i in 0..n {
            o.pts[i] = add(o.pts[i], step[i]);
            biggest = biggest.max(len(step[i]));
        }
        // Keep anchors within reach of where they started, and handles
        // within reach of their starting offset from their anchor.
        for i in 0..n {
            if o.owner[i].is_none() {
                let d = sub(o.pts[i], orig[i]);
                if len(d) > prm.max_move {
                    o.pts[i] = add(orig[i], mul(norm(d), prm.max_move));
                }
            }
        }
        for i in 0..n {
            if let Some(a) = o.owner[i] {
                let reach = prm.max_move + 0.25 * len(offset0[i]);
                let d = sub(sub(o.pts[i], o.pts[a]), offset0[i]);
                if len(d) > reach {
                    o.pts[i] = add(add(o.pts[a], offset0[i]), mul(norm(d), reach));
                }
                // No collapsing handles (Yang's short-handle prior): keep at
                // least half the starting length.
                let l0 = len(offset0[i]);
                let off = sub(o.pts[i], o.pts[a]);
                if l0 > 0.2 && len(off) < 0.5 * l0 {
                    let dir = if len(off) > 1e-9 { norm(off) } else { norm(offset0[i]) };
                    o.pts[i] = add(o.pts[a], mul(dir, 0.5 * l0));
                }
            }
        }
        // Smooth joins stay smooth: line both handles up with their average
        // direction, keeping their lengths.
        for &(hi, a, ho) in &o.smooth {
            let (u, v) = (sub(o.pts[a], o.pts[hi]), sub(o.pts[ho], o.pts[a]));
            let dir = norm(add(norm(u), norm(v)));
            if len(dir) > 0.0 {
                o.pts[hi] = sub(o.pts[a], mul(dir, len(u)));
                o.pts[ho] = add(o.pts[a], mul(dir, len(v)));
            }
        }
        // Untangle cubics that started to loop (Xing loss), by moving their
        // handles down its gradient.
        for &seg in &o.segs {
            let Seg::Cubic(a, b, c, d) = seg else { continue };
            let f = |pb: P, pc: P| xing(o.pts[a], pb, pc, o.pts[d]);
            let l0 = f(o.pts[b], o.pts[c]);
            if l0 <= 0.0 {
                continue;
            }
            let scale = dist(o.pts[a], o.pts[d]).max(1.0);
            let e = 1e-3 * scale;
            let g = |pb: P, pc: P| (f(pb, pc) - l0) / e;
            let gb = p(g(add(o.pts[b], p(e, 0.0)), o.pts[c]), g(add(o.pts[b], p(0.0, e)), o.pts[c]));
            let gc = p(g(o.pts[b], add(o.pts[c], p(e, 0.0))), g(o.pts[b], add(o.pts[c], p(0.0, e))));
            // Small capped steps: the gradient is steep when handles are short.
            let cap = |g: P| {
                let v = mul(g, 0.1 * scale * scale);
                if len(v) > 0.25 { mul(norm(v), 0.25) } else { v }
            };
            o.pts[b] = sub(o.pts[b], cap(gb));
            o.pts[c] = sub(o.pts[c], cap(gc));
        }
        if biggest < 0.01 {
            break;
        }
    }
    let (_, found1) = edge_error(&o, s, paint);
    let energy1 = band_energy(&o, s, paint);
    if std::env::var("VECTORIZER_OPT_DEBUG").is_ok() {
        eprintln!("energy {energy0:.0} -> {energy1:.0}, edges {found0} -> {found1}, loops {loops0} -> {}", loops(&o));
    }
    let better = energy1 < energy0 * 0.99 && found1 * 10 >= found0 * 9 && loops(&o) <= loops0;
    better.then(|| write(&o))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vtracer::ColorImage;

    #[test]
    fn xing_flags_loops_only() {
        let q = |x, y| p(x, y);
        // Plain arc and S-curve: fine.
        assert_eq!(xing(q(0., 0.), q(0., 1.), q(2., 1.), q(2., 0.)), 0.0);
        assert_eq!(xing(q(0., 0.), q(1., 1.), q(2., -1.), q(3., 0.)), 0.0);
        // Handles crossed over: a loop.
        assert!(xing(q(0., 0.), q(3., 2.), q(0., 2.), q(3., 0.)) > 0.5);
    }

    /// An anti-aliased square edge at x = 20.3; a traced outline at x = 21
    /// should move onto it.
    #[test]
    fn moves_onto_the_edge() {
        let (w, h) = (40usize, 40usize);
        let mut px = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                // Coverage of pixel [x, x+1) by the region left of 20.3.
                let cov = (20.3 - x as f64).clamp(0.0, 1.0);
                let v = (255.0 * (1.0 - cov)) as u8; // black inside, white outside
                px.extend([v, v, v, 255]);
            }
        }
        let img = ColorImage { pixels: px, width: w, height: h };
        let s = Sampler { img: &img };
        let sq = SubPath {
            commands: vec![
                PathCmd::MoveTo(p(5.0, 5.0)),
                PathCmd::LineTo(p(21.0, 5.0)),
                PathCmd::LineTo(p(21.0, 35.0)),
                PathCmd::LineTo(p(5.0, 35.0)),
                PathCmd::Close,
            ],
        };
        let out = subpath(&sq, [0.0, 0.0, 0.0], &s, &Params::default()).expect("should improve");
        let xs: Vec<f64> = out
            .commands
            .iter()
            .filter_map(|c| match c {
                PathCmd::LineTo(q) if q.y > 4.0 && q.y < 36.0 && q.x > 15.0 => Some(q.x),
                _ => None,
            })
            .collect();
        assert!(!xs.is_empty() && xs.iter().all(|x| (x - 20.3).abs() < 0.15), "{xs:?}");
    }
}
