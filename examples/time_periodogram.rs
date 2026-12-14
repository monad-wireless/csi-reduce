//! Time one periodogram of the two signals at the sizes the link tables meet.
//!
//!     cargo run --release --example time_periodogram

use std::time::Instant;

use csi_reduce::links::{detrend, periodogram};

fn main() {
    // (frames, window s): 2 s and 30 s at 250 and 500 frames/s.
    for &(n, w) in &[
        (500usize, 2.0f64),
        (1_000, 2.0),
        (7_500, 30.0),
        (15_000, 30.0),
    ] {
        let rate = n as f64 / w;
        let t: Vec<f64> = (0..n)
            .map(|i| (i as f64 + 0.3 * (i as f64 * 0.7).sin()) / rate)
            .collect();
        let a = detrend(&t, &t.iter().map(|s| (188.5 * s).sin()).collect::<Vec<_>>()).unwrap();
        let b = detrend(&t, &t.iter().map(|s| (31.4 * s).cos()).collect::<Vec<_>>()).unwrap();
        let start = Instant::now();
        let reps = if n > 5_000 { 3 } else { 50 };
        for _ in 0..reps {
            let out = periodogram(&t, [&a, &b], 1.0 / w, n / 2);
            std::hint::black_box(out);
        }
        let per = start.elapsed().as_secs_f64() / reps as f64;
        println!(
            "n={n:6} window {w:4} s bins {:5}: {:8.2} ms per window (two signals)",
            n / 2,
            per * 1e3
        );
    }
}
