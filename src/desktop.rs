//! Desktop tweaks applied at start-up.
//!
//! KDE Plasma treats drives mounted through FUSE (NTFS and exFAT external
//! drives: `fuseblk`) as remote, and by default makes no previews for remote
//! files. The Open dialog then shows generic icons instead of thumbnails for
//! images on those drives. On KDE, raise the remote preview limit to
//! `REMOTE_PREVIEW_BYTES` (Dolphin: Configure > General > Previews > Remote
//! files) and reload the file dialog's portal so it takes effect.
//! A limit already at or above that is left alone.
//!
//! Undo: kwriteconfig5 --file kdeglobals --group PreviewSettings --key MaximumRemoteSize 0

use std::process::Command;

pub const REMOTE_PREVIEW_BYTES: u64 = 20 * 1024 * 1024;

/// Run the check on a background thread so start-up is not delayed.
pub fn ensure_remote_previews_in_background() {
    std::thread::spawn(|| match ensure_remote_previews() {
        Ok(true) => eprintln!("vectorizer: enabled thumbnails for files on external drives (up to 20 MB)"),
        Ok(false) => {}
        Err(e) => eprintln!("vectorizer: could not enable thumbnails on external drives: {e}"),
    });
}

/// Returns whether the setting was changed.
pub fn ensure_remote_previews() -> Result<bool, String> {
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
    if !desktop.split(':').any(|d| d.eq_ignore_ascii_case("KDE")) {
        return Ok(false);
    }
    let (read, write) = match (find("kreadconfig6"), find("kwriteconfig6")) {
        (Some(r), Some(w)) => (r, w),
        _ => match (find("kreadconfig5"), find("kwriteconfig5")) {
            (Some(r), Some(w)) => (r, w),
            _ => return Err("kreadconfig/kwriteconfig not found".into()),
        },
    };
    let out = Command::new(&read)
        .args(["--file", "kdeglobals", "--group", "PreviewSettings", "--key", "MaximumRemoteSize", "--default", "0"])
        .output()
        .map_err(|e| e.to_string())?;
    let current = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok();
    if !needs_raise(current) {
        return Ok(false);
    }
    let status = Command::new(&write)
        .args([
            "--file",
            "kdeglobals",
            "--group",
            "PreviewSettings",
            "--key",
            "MaximumRemoteSize",
            &REMOTE_PREVIEW_BYTES.to_string(),
        ])
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("{write} failed"));
    }
    // The portal keeps the old setting until it restarts; try-restart only
    // touches it if it is running.
    let _ = Command::new("systemctl")
        .args(["--user", "try-restart", "plasma-xdg-desktop-portal-kde.service"])
        .status();
    Ok(true)
}

/// Raise the limit when it is unset, unreadable or below ours.
fn needs_raise(current: Option<u64>) -> bool {
    current.is_none_or(|v| v < REMOTE_PREVIEW_BYTES)
}

fn find(tool: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(tool))
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raises_only_when_below() {
        assert!(needs_raise(None));
        assert!(needs_raise(Some(0)));
        assert!(needs_raise(Some(1024)));
        assert!(!needs_raise(Some(REMOTE_PREVIEW_BYTES)));
        assert!(!needs_raise(Some(100 * 1024 * 1024)), "a bigger limit is kept");
    }
}
