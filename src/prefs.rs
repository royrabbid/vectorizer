//! App preferences (the ⚙ Settings window), kept between runs in
//! ~/.config/vectorizer/settings.conf. Unlike trace settings they are not
//! part of the undo history.

use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct Prefs {
    /// Use the fast colour-region finder (regions.rs) instead of the engine's
    /// hierarchical clustering.
    pub fast_regions: bool,
    /// Run the fast finder's per-pixel steps on a GPU.
    pub use_gpu: bool,
    /// Which GPU, by name; `None` = the best one found (dedicated first).
    pub gpu: Option<String>,
}

impl Default for Prefs {
    fn default() -> Self {
        Self { fast_regions: true, use_gpu: true, gpu: None }
    }
}

fn path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("vectorizer").join("settings.conf"))
}

impl Prefs {
    pub fn load() -> Self {
        let mut p = Prefs::default();
        let Some(text) = path().and_then(|f| std::fs::read_to_string(f).ok()) else { return p };
        p.parse(&text);
        p
    }

    fn parse(&mut self, text: &str) {
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            match k {
                "fast_regions" => self.fast_regions = v == "true",
                "use_gpu" => self.use_gpu = v == "true",
                "gpu" => self.gpu = (!v.is_empty()).then(|| v.to_string()),
                _ => {}
            }
        }
    }

    fn to_text(&self) -> String {
        format!(
            "# Vectorizer settings\nfast_regions={}\nuse_gpu={}\ngpu={}\n",
            self.fast_regions,
            self.use_gpu,
            self.gpu.as_deref().unwrap_or("")
        )
    }

    pub fn save(&self) {
        let Some(f) = path() else { return };
        if let Some(dir) = f.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(e) = std::fs::write(&f, self.to_text()) {
            eprintln!("vectorizer: could not save {}: {e}", f.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let p = Prefs { fast_regions: false, use_gpu: true, gpu: Some("NVIDIA GeForce RTX 2070".into()) };
        let mut q = Prefs::default();
        q.parse(&p.to_text());
        assert_eq!(p, q);
        let mut d = Prefs::default();
        d.parse(&Prefs::default().to_text());
        assert_eq!(d, Prefs::default());
    }
}
