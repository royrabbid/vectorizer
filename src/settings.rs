//! User-facing trace settings and their mapping onto a VTracer `Config`.

use vtracer::{Clustering, Config, FitMode, Hierarchical};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Full colour, hierarchical colour clustering.
    Colour,
    /// Black and white line art.
    BlackWhite,
    /// Region-based (watershed) segmentation: good for photos and soft edges.
    Regions,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Colour => "Colour",
            Kind::BlackWhite => "Black & white",
            Kind::Regions => "Regions",
        }
    }
}

/// Which algorithm places the final edges (Curves mode only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeFit {
    /// The tracer's own curves, along pixel boundaries.
    Traced,
    /// Sub-pixel edges, then straight lines, true arcs and corners (refine.rs).
    Refined,
    /// Refined, then every control point fine-tuned against the image
    /// (optimize.rs, after the LIVE paper).
    Optimized,
}

impl EdgeFit {
    pub const ALL: [EdgeFit; 3] = [EdgeFit::Traced, EdgeFit::Refined, EdgeFit::Optimized];

    pub fn label(self) -> &'static str {
        match self {
            EdgeFit::Traced => "Traced",
            EdgeFit::Refined => "Refined",
            EdgeFit::Optimized => "Optimized",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            EdgeFit::Traced => "The tracer's own curves, which follow pixel boundaries. Fastest",
            EdgeFit::Refined => {
                "Places edges between pixels and fits straight lines, true arcs and sharp corners. \
                 Best for logos and flat artwork"
            }
            EdgeFit::Optimized => {
                "Refined, then fine-tunes every curve point until the shapes line up with the \
                 image's edges, without letting curves loop. Slowest, most accurate"
            }
        }
    }
}

fn mode_label(m: FitMode) -> &'static str {
    match m {
        FitMode::Spline => "Curves",
        FitMode::Polygon => "Polygons",
        FitMode::Pixel => "Pixels",
    }
}

fn num(v: f64) -> String {
    let s = format!("{v:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Every setting that differs between `a` and `b`, as (field, readable
/// description of the change), in panel order. Used for history labels.
pub fn changes(a: &Settings, b: &Settings) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    macro_rules! value {
        ($f:ident, $label:expr) => {
            if a.$f != b.$f {
                out.push((stringify!($f), format!("{} {} → {}", $label, num(a.$f as f64), num(b.$f as f64))));
            }
        };
    }
    macro_rules! flag {
        ($f:ident, $label:expr) => {
            if a.$f != b.$f {
                out.push((stringify!($f), format!("{} {}", $label, if b.$f { "on" } else { "off" })));
            }
        };
    }
    if a.kind != b.kind {
        out.push(("kind", format!("Mode: {}", b.kind.label())));
    }
    value!(binary_threshold, "Threshold");
    flag!(binary_adaptive, "Adaptive threshold");
    flag!(limit_colours, "Colour limit");
    value!(max_colours, "Colour limit");
    flag!(merge_blends, "Merge edge blends");
    value!(color_precision, "Colour precision");
    value!(layer_difference, "Gradient step");
    value!(watershed_detail, "Detail");
    value!(filter_speckle, "Remove specks");
    value!(smoothing, "Smoothing");
    flag!(gapless, "Gapless shapes");
    if a.mode != b.mode {
        out.push(("mode", format!("Shapes: {}", mode_label(b.mode))));
    }
    value!(corner_threshold, "Corner angle");
    value!(length_threshold, "Segment length");
    value!(splice_threshold, "Splice angle");
    flag!(simplify_on, "Simplify");
    value!(simplify, "Simplify");
    if a.edge_fit != b.edge_fit {
        out.push(("edge_fit", format!("Edge fitting: {}", b.edge_fit.label())));
    }
    value!(refine_tolerance, "Fit tolerance");
    value!(path_precision, "Decimals");
    out
}

/// Colours the fast region finder uses when the colour count is not limited.
pub const FAST_AUTO_COLOURS: usize = 64;

/// What the tracer needs to run the fast region finder.
#[derive(Debug, Clone, PartialEq)]
pub struct FastRegions {
    pub palette_size: usize,
    pub smooth: crate::regions::Smooth,
    pub min_area: u32,
    /// `None` = CPU; `Some(None)` = best GPU; `Some(Some(name))` = that GPU.
    pub gpu: Option<Option<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    LineArt,
    Logo,
    Poster,
    Photo,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::LineArt, Preset::Logo, Preset::Poster, Preset::Photo];

    pub fn label(self) -> &'static str {
        match self {
            Preset::LineArt => "Line art",
            Preset::Logo => "Logo",
            Preset::Poster => "Poster",
            Preset::Photo => "Photo",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Preset::LineArt => "Black and white drawings, scans, signatures",
            Preset::Logo => "Few flat colours, crisp shapes, no gaps",
            Preset::Poster => "Flat artwork with many colours",
            Preset::Photo => "Photographs and soft gradients",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub kind: Kind,
    /// Seam-free mosaic instead of stacked layers.
    pub gapless: bool,
    /// Limit the palette to this many colours (colour mode only).
    pub limit_colours: bool,
    pub max_colours: usize,
    /// Leave anti-aliasing shades out of the palette (palette::drop_blends).
    pub merge_blends: bool,
    pub color_precision: i32,
    pub layer_difference: i32,
    pub filter_speckle: usize,
    pub mode: FitMode,
    pub corner_threshold: i32,
    pub length_threshold: f64,
    pub splice_threshold: i32,
    pub simplify_on: bool,
    pub simplify: f64,
    pub path_precision: u32,
    /// Edge-placement algorithm. Curves mode only.
    pub edge_fit: EdgeFit,
    pub refine_tolerance: f64,
    /// Fast region finder: edge-preserving smoothing radius (0 = off).
    pub smoothing: u32,
    pub binary_threshold: u8,
    pub binary_adaptive: bool,
    pub watershed_detail: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self::from_preset(Preset::Logo)
    }
}

impl Settings {
    fn base() -> Self {
        let c = Config::default();
        Self {
            kind: Kind::Colour,
            gapless: false,
            limit_colours: false,
            max_colours: 16,
            merge_blends: true,
            color_precision: c.color_precision,
            layer_difference: c.layer_difference,
            filter_speckle: c.filter_speckle,
            mode: c.mode,
            corner_threshold: c.corner_threshold,
            length_threshold: c.length_threshold,
            splice_threshold: c.splice_threshold,
            simplify_on: false,
            simplify: 1.0,
            path_precision: c.path_precision.unwrap_or(2),
            edge_fit: EdgeFit::Traced,
            refine_tolerance: 0.5,
            smoothing: 2,
            binary_threshold: c.binary_threshold,
            binary_adaptive: c.binary_adaptive,
            // The engine default (128) is very coarse on photos; 200 keeps
            // faces and folds readable while staying fast.
            watershed_detail: 200,
        }
    }

    pub fn from_preset(p: Preset) -> Self {
        let b = Self::base();
        match p {
            Preset::LineArt => Self {
                kind: Kind::BlackWhite,
                filter_speckle: 4,
                ..b
            },
            Preset::Logo => Self {
                kind: Kind::Colour,
                gapless: true,
                limit_colours: true,
                max_colours: 8,
                color_precision: 8,
                simplify_on: true,
                simplify: 0.8,
                edge_fit: EdgeFit::Refined,
                ..b
            },
            Preset::Poster => Self {
                kind: Kind::Colour,
                gapless: true,
                color_precision: 8,
                ..b
            },
            Preset::Photo => Self {
                kind: Kind::Colour,
                gapless: true,
                filter_speckle: 10,
                color_precision: 8,
                layer_difference: 24,
                corner_threshold: 180,
                ..b
            },
        }
    }

    /// How many colours to limit the result to, if any.
    pub fn palette_size(&self) -> Option<usize> {
        (self.kind != Kind::BlackWhite && self.limit_colours).then_some(self.max_colours.max(2))
    }

    /// Fast region finder parameters, when `prefs` choose it and it applies
    /// (colour mode). Without a colour limit it uses `FAST_AUTO_COLOURS`.
    pub fn fast_regions(&self, prefs: &crate::prefs::Prefs) -> Option<FastRegions> {
        (prefs.fast_regions && self.kind == Kind::Colour).then(|| FastRegions {
            palette_size: self.palette_size().unwrap_or(FAST_AUTO_COLOURS),
            smooth: crate::regions::Smooth { radius: self.smoothing, ..Default::default() },
            min_area: (self.filter_speckle * self.filter_speckle).max(1) as u32,
            gpu: prefs.use_gpu.then(|| prefs.gpu.clone()),
        })
    }

    /// Edge refinement parameters, if refinement applies.
    pub fn refine_params(&self) -> Option<crate::refine::Params> {
        (self.edge_fit != EdgeFit::Traced && self.mode == FitMode::Spline).then(|| crate::refine::Params {
            tolerance: self.refine_tolerance,
            // Gapless neighbours share their borders, so their curves cannot
            // be moved one shape at a time: optimising them opens gaps.
            optimize: (self.optimize_available() && self.edge_fit == EdgeFit::Optimized).then(Default::default),
            ..Default::default()
        })
    }

    /// Optimized edge fitting needs stacked shapes (see refine_params).
    pub fn optimize_available(&self) -> bool {
        !self.gapless
    }

    pub const OPTIMIZE_NEEDS_STACKED: &str =
        "Needs Gapless shapes off: gapless neighbours share their borders, so curves can't be \
         tuned one shape at a time without opening gaps";

    pub fn to_config(&self) -> Config {
        let mut c = Config::default();
        c.clustering = match self.kind {
            Kind::Colour => Clustering::ColorCluster,
            Kind::BlackWhite => Clustering::Binary,
            Kind::Regions => Clustering::Watershed,
        };
        c.hierarchical = if self.gapless {
            Hierarchical::Cutout
        } else {
            Hierarchical::Stacked
        };
        // The colour limit is applied with a palette chosen from the image's
        // own pixels (see palette.rs), not the engine's logo-oriented vote.
        c.max_colors = None;
        c.color_precision = self.color_precision.clamp(1, 8);
        c.layer_difference = self.layer_difference;
        c.filter_speckle = self.filter_speckle;
        c.mode = self.mode;
        c.corner_threshold = self.corner_threshold;
        c.length_threshold = self.length_threshold;
        c.splice_threshold = self.splice_threshold;
        c.simplify = self.simplify_on.then_some(self.simplify);
        c.path_precision = Some(self.path_precision);
        c.optimize = 2;
        c.binary_threshold = self.binary_threshold;
        c.binary_adaptive = self.binary_adaptive;
        c.watershed_detail = self.watershed_detail;
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_changes() {
        let a = Settings::from_preset(Preset::Logo);
        assert!(changes(&a, &a).is_empty());
        let mut b = a.clone();
        b.corner_threshold = 90;
        b.edge_fit = EdgeFit::Optimized;
        b.simplify = 1.25;
        let c = changes(&a, &b);
        let labels: Vec<_> = c.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(labels, [
            format!("Corner angle {} → 90", a.corner_threshold).as_str(),
            "Simplify 0.8 → 1.25",
            "Edge fitting: Optimized",
        ]);
        // Every field must be covered, so no change goes unlabelled.
        let all = Settings::from_preset(Preset::LineArt);
        assert!(changes(&a, &all).len() >= 5);
    }
}
