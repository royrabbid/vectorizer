//! Pick a colour from anywhere on screen, outside the app's own window.
//!
//! Uses KWin's colour picker (KDE Plasma, X11 and Wayland) through D-Bus: the
//! cursor becomes a crosshair, the user clicks any pixel on any monitor and
//! KWin returns its colour. Escape cancels. The call blocks until then, so run
//! it on a background thread.

use std::process::Command;

use crate::doc::Rgb;

pub fn pick() -> Result<Rgb, String> {
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.kde.KWin",
            "--object-path",
            "/ColorPicker",
            "--method",
            "org.kde.kwin.ColorPicker.pick",
            "--timeout",
            "600",
        ])
        .output()
        .map_err(|e| format!("Screen picking needs the gdbus tool ({e})"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("Cancel") || err.contains("cancel") {
            return Err("cancelled".into());
        }
        if err.contains("ServiceUnknown") || err.contains("UnknownObject") || err.contains("UnknownMethod") {
            return Err("Screen picking needs KDE Plasma (KWin's colour picker is not available)".into());
        }
        return Err(format!("Screen picking failed: {}", err.trim()));
    }
    parse(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| "Screen picking returned no colour".into())
}

/// Parse gdbus's reply, e.g. `((uint32 4294934528,),)`, an ARGB value.
fn parse(reply: &str) -> Option<Rgb> {
    let digits: String = reply
        .split("uint32")
        .nth(1)?
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let v: u32 = digits.parse().ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_kwin_reply() {
        assert_eq!(super::parse("((uint32 4294934528,),)\n"), Some([255, 128, 0]));
        assert_eq!(super::parse("((uint32 4278190335,),)"), Some([0, 0, 255]));
        assert_eq!(super::parse("()"), None);
    }
}
