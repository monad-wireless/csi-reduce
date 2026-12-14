//! Time one unit pass with and without the 2b link statistics on a synthetic
//! 30-minute unit at 250 frames/s (450,000 records, one link).
//!
//!     cargo run --release --example time_unit_pass -- <scratch dir>

use std::path::PathBuf;
use std::time::Instant;

use csi_reduce::fixtures::write_tone_container;
use csi_reduce::frames::{unit_pass_links, UnitKey};
use csi_reduce::links::LinkUnit;
use csi_reduce::reduce::Params;
use csi_reduce::source::Kind;

fn main() -> Result<(), String> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: time_unit_pass <dir>"),
    );
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let src = dir.join("unit-30min.csiq.zst");
    if !src.exists() {
        write_tone_container(&src, 450_000, true).map_err(|e| e.to_string())?;
    }
    let key = UnitKey {
        session_id: "timing".into(),
        segment_index: Some(2),
        segment_key: 2,
        fallback_dt_days: 20_801,
    };
    let params = || Params {
        block_seconds: 60.0,
        n_groups: 4,
        warmup_seconds: 0.0,
        min_packets: 10,
        batch_size: 16_384,
        motion_seconds: 2.0,
        utc_origin: false,
        window_index: false,
        segment_index: Some(2),
    };
    let link = LinkUnit {
        host: "monad07".into(),
        session_id: "timing".into(),
        segment_index: Some(2),
        segment_key: 2,
        session_start_ns: 0,
        reducer: "native-3".into(),
    };
    for with_links in [false, true] {
        let start = Instant::now();
        let (frames, red, files) = unit_pass_links(
            &src,
            Kind::Csiq,
            &key,
            &dir.join(if with_links { "with" } else { "without" }),
            params(),
            with_links.then_some(&link),
            |_| Ok(()),
        )?;
        println!(
            "links={with_links}: {:.1} s, {} records, {} motion rows, link files {:?}",
            start.elapsed().as_secs_f64(),
            frames.records,
            red.motion.len(),
            files
                .iter()
                .map(|f| (f.0.as_str(), f.2))
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}
