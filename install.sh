#!/bin/bash
# Build Vectorizer and install it for the current user, with an app-menu entry
# and icon.
#
#   ./install.sh               build and install
#   ./install.sh --if-changed  only when the sources changed since the last
#                              install (used by the Claude Code Stop hook)
#   ./install.sh --uninstall   remove everything this script installed
#
# Installs:
#   ~/.local/bin/vectorizer
#   ~/.local/share/icons/hicolor/scalable/apps/vectorizer.svg
#   ~/.local/share/applications/vectorizer.desktop
# Log and state: ~/.local/state/vectorizer/
set -euo pipefail

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin="$HOME/.local/bin/vectorizer"
icon="$HOME/.local/share/icons/hicolor/scalable/apps/vectorizer.svg"
desktop="$HOME/.local/share/applications/vectorizer.desktop"
state="$HOME/.local/state/vectorizer"
stamp="$state/installed.hash"
log="$state/install.log"
mkdir -p "$state"

notify() { # title, message
  if command -v notify-send >/dev/null 2>&1; then
    notify-send -a Vectorizer -i vectorizer "$1" "$2" || true
  elif command -v kdialog >/dev/null 2>&1 && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    kdialog --title "$1" --passivepopup "$2" 5 >/dev/null 2>&1 &
  fi
}

refresh_menu() {
  update-desktop-database "$HOME/.local/share/applications" >/dev/null 2>&1 || true
  gtk-update-icon-cache -q -t "$HOME/.local/share/icons/hicolor" >/dev/null 2>&1 || true
  for k in kbuildsycoca6 kbuildsycoca5; do
    if command -v "$k" >/dev/null 2>&1; then "$k" >/dev/null 2>&1 || true; break; fi
  done
}

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "$bin" "$icon" "$desktop" "$stamp"
  refresh_menu
  echo "Vectorizer uninstalled."
  exit 0
fi

# Everything that affects the installed result.
sources_hash() {
  (cd "$src_dir" && find src assets Cargo.toml Cargo.lock install.sh -type f -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
}

# One install at a time; a second caller waits for the first.
exec 9>"$state/install.lock"
flock 9

current="$(sources_hash)"
if [ "${1:-}" = "--if-changed" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$current" ] && [ -x "$bin" ]; then
  exit 0
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "Rust is not installed. Install it from https://rustup.rs, then run this script again:" >&2
  echo "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
  notify "Vectorizer build failed" "Rust (cargo) is not installed."
  exit 1
fi

echo "=== $(date '+%F %T') installing from $src_dir" >>"$log"
# Run by hand: show the build as it goes (and log it). From the hook: log only.
if [ "${1:-}" = "--if-changed" ]; then
  build() { (cd "$src_dir" && cargo build --release) >>"$log" 2>&1; }
else
  echo "Building Vectorizer (the first build takes a few minutes)…"
  build() { (cd "$src_dir" && cargo build --release) 2>&1 | tee -a "$log"; }
fi
if ! build; then
  echo "Build failed; see $log" >&2
  notify "Vectorizer build failed" "The installed version was kept. Log: $log"
  exit 1
fi

install -D -m 0755 "$src_dir/target/release/vectorizer" "$bin"
install -D -m 0644 "$src_dir/assets/vectorizer.svg" "$icon"
mkdir -p "$(dirname "$desktop")"
cat >"$desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Vectorizer
GenericName=Bitmap to Vector Converter
Comment=Turn bitmap images into clean vector artwork (SVG, PDF, EPS)
Exec=$bin %f
Icon=vectorizer
Terminal=false
Categories=Graphics;2DGraphics;VectorGraphics;
MimeType=image/png;image/jpeg;image/bmp;image/gif;image/webp;image/tiff;
Keywords=trace;vector;svg;bitmap;
StartupWMClass=vectorizer
DESKTOP
refresh_menu

echo "$current" >"$stamp"
echo "installed $(date '+%F %T')" >>"$log"
echo "Vectorizer installed: $bin"
if [ "${1:-}" = "--if-changed" ]; then
  notify "Vectorizer updated" "The latest build is installed."
fi
