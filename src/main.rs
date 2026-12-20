//! Vectorizer: turn bitmap images into clean vector artwork (SVG, PDF, EPS).

mod app;
mod desktop;
mod doc;
mod gpu;
mod history;
mod optimize;
mod palette;
mod prefs;
mod refine;
mod regions;
mod screen_pick;
mod settings;
mod worker;

use std::path::PathBuf;

/// The app icon (also installed system-wide by install.sh), rasterised for
/// the window and taskbar.
fn window_icon() -> Option<eframe::egui::IconData> {
    let tree = resvg::usvg::Tree::from_str(include_str!("../assets/vectorizer.svg"), &Default::default()).ok()?;
    let size = 128u32;
    let mut pm = resvg::tiny_skia::Pixmap::new(size, size)?;
    let s = size as f32 / tree.size().width();
    resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(s, s), &mut pm.as_mut());
    // tiny-skia stores premultiplied alpha; the window icon wants straight alpha.
    let rgba = pm
        .pixels()
        .iter()
        .flat_map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    Some(eframe::egui::IconData { rgba, width: size, height: size })
}

fn main() -> eframe::Result {
    let initial = std::env::args_os().nth(1).map(PathBuf::from);
    // Thumbnails in the Open dialog for images on external (FUSE) drives.
    desktop::ensure_remote_previews_in_background();
    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("Vectorizer")
        .with_app_id("vectorizer")
        .with_inner_size([1400.0, 860.0])
        .with_min_inner_size([900.0, 560.0])
        .with_drag_and_drop(true);
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Vectorizer",
        options,
        Box::new(move |cc| Ok(Box::new(app::VectorizerApp::new(cc, initial)))),
    )
}
