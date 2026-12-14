//! Write the IP-185 fixture containers (Q60) into a directory.
//!
//!     cargo run --example write_fixtures -- <dir>
//!
//! monad-knowledge keeps the output in `tests/lake/fixtures/ip185/` with a
//! manifest of sha256 values; its tests read them with no Rust build. Rerun this
//! and refresh the manifest when `csi_reduce::fixtures` changes.

use std::path::PathBuf;

use csi_reduce::fixtures::{write_container, write_tone_container};

fn main() -> std::io::Result<()> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: write_fixtures <dir>"),
    );
    std::fs::create_dir_all(&dir)?;
    // Spans a UTC midnight: two `dt` parts, every special record shape.
    write_container(&dir.join("unit-midnight.csiq.zst"), 600, true)?;
    // Record 0 only: `t_ns = 0`, so the fallback day decides `dt`.
    write_container(&dir.join("unit-notime.csiq"), 1, false)?;
    // A container cut 100 bytes before its end.
    let full = dir.join("unit-full.tmp");
    write_container(&full, 300, false)?;
    let bytes = std::fs::read(&full)?;
    std::fs::write(dir.join("unit-cut.csiq"), &bytes[..bytes.len() - 100])?;
    std::fs::remove_file(full)?;
    // A 30 Hz walker-like tone on the two-chain ratio, 64 s at 250 frames/s:
    // two whole 30 s windows and the 2 s windows inside them (IP-185 Q47).
    write_tone_container(&dir.join("unit-tone.csiq.zst"), 16_000, true)?;
    println!("wrote 4 fixtures to {}", dir.display());
    Ok(())
}
