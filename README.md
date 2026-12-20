# Vectorizer

Turns bitmap images (PNG, JPEG, WebP, TIFF…) into clean vector artwork and
exports it as SVG, PDF or EPS. Pick a preset (Line art, Logo, Poster or Photo),
fine-tune the settings with a live side-by-side preview, then edit the colour
palette before exporting.

Built in Rust with [egui](https://github.com/emilk/egui) for the interface and
[VTracer](https://github.com/visioncortex/vtracer) for tracing.

## Requirements

- Linux. It is developed on KDE Plasma and runs on other desktops too.
- Rust 1.85 or newer, installed with [rustup](https://rustup.rs):

  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```

- A C linker. On Debian or Ubuntu, install it with
  `sudo apt install build-essential`.
- Optional: a GPU with Vulkan drivers, for faster colour-region finding.
  Without one, the app uses all CPU cores.

## Build and install

From this folder:

```bash
./install.sh
```

This builds an optimised release and installs it for your user. No `sudo` is
needed. It installs:

| What | Where |
|---|---|
| The program | `~/.local/bin/vectorizer` |
| Icon | `~/.local/share/icons/hicolor/scalable/apps/vectorizer.svg` |
| App-menu entry | `~/.local/share/applications/vectorizer.desktop` |

Vectorizer then appears in the application menu under **Graphics**, with its
icon. Run `./install.sh` again after changing the code to install the new
version. The first build takes a few minutes; later builds take under a minute.

Other options:

```bash
./install.sh --if-changed   # rebuild only if the sources changed since the last install
./install.sh --uninstall    # remove everything install.sh installed
```

The build log is kept in `~/.local/state/vectorizer/install.log`.

## Build only (without installing)

```bash
cargo build --release
./target/release/vectorizer [image]
```

## Tests

```bash
cargo test --release
```

Some tests compare the tracing methods on a real image and only run when you
point them at one:

```bash
VECTORIZER_SAMPLE=/path/to/image.jpg cargo test --release fast_regions_compare -- --nocapture
```

## Using it

- **Open:** use Ctrl+O, drag an image onto the window, or pass a file:
  `vectorizer photo.jpg`.
- **Export:** use the Export menu (SVG, PDF, EPS). Ctrl+E exports SVG.
- **Palette:**
  - Recolour, merge or remove colours.
  - The eyedropper picks a colour from the image or from anywhere on screen.
    Screen picking needs KDE Plasma.
- **Undo:** use Ctrl+Z and Ctrl+Shift+Z, or open **History** to jump back to
  any step.
- **⚙ Settings:**
  - Choose the fast colour-region finder, or the classic one, which is slower.
  - Choose whether to use a GPU, and which one.
  - Settings are saved in `~/.config/vectorizer/settings.conf`.

On KDE, Vectorizer turns on thumbnails for images on external NTFS and exFAT
drives in the Open dialog. It sets `MaximumRemoteSize` in `kdeglobals`; see
`src/desktop.rs`.
