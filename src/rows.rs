//! IP-185 stage `features`: `packets`, `blocks` and `motion` from the rows of a unit.
//!
//! The rows are the records `frames::read_rows` holds in memory for the same
//! call (Q13: one parse per unit). Two things differ from the container path of
//! [crate::reduce::reduce_segment]:
//!
//! - the frame features (the per-frame scalars and the half-band tone-swap
//!   guard) are computed per UTC window of [FEATURE_WINDOW_NS] (Q38), not per
//!   4,096 records. `frame::frame_features` groups by geometry inside the slice
//!   it is given, so a call per window is "per window, per geometry";
//! - the per-record loop is [RowReducer]: the Q29/Q66 `rssi` rule and no
//!   warm-up drop (Q25).
//!
//! Records with `t_ns = 0` share one feature group and give no `packets` row,
//! as today.

use std::collections::BTreeMap;

use crate::frame::{self, Frame};
use crate::frames::Row;
use crate::reduce::{PacketBatch, Params, Reduction, RowReducer};

/// Length of a frame-feature window (IP-185 Q38): 10 s on the UTC clock.
pub const FEATURE_WINDOW_NS: i64 = 10_000_000_000;

/// The feature window of a timestamp; one shared key for `t_ns = 0`.
pub fn feature_window(t_ns: i64) -> i64 {
    if t_ns == 0 {
        i64::MIN
    } else {
        t_ns.div_euclid(FEATURE_WINDOW_NS)
    }
}

/// Frame features of every row, computed window by window, indexed like `rows`.
pub fn features(rows: &[Row], n_groups: usize) -> Vec<Frame> {
    let mut by_window: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_window.entry(feature_window(r.t_ns)).or_default().push(i);
    }
    let mut out: Vec<Option<Frame>> = vec![None; rows.len()];
    for idx in by_window.into_values() {
        let recs: Vec<csiq::CsiRecord> = idx.iter().map(|&i| rows[i].rec.clone()).collect();
        for (&i, f) in idx.iter().zip(frame::frame_features(&recs, n_groups)) {
            out[i] = Some(f);
        }
    }
    out.into_iter()
        .map(|f| f.expect("every row is in one window"))
        .collect()
}

/// Reduce the rows of one unit. `rows` must be in container order.
pub fn reduce_rows(
    rows: &[Row],
    params: Params,
    truncation: Option<String>,
    sink: impl FnMut(PacketBatch) -> Result<(), String>,
) -> Result<Reduction, String> {
    let frames = features(rows, params.n_groups);
    reduce_with(rows, frames, params, truncation, sink)
}

/// As [reduce_rows], with the frame features already computed (one feature
/// pass feeds both this and the link statistics).
pub fn reduce_with(
    rows: &[Row],
    frames: Vec<Frame>,
    params: Params,
    truncation: Option<String>,
    sink: impl FnMut(PacketBatch) -> Result<(), String>,
) -> Result<Reduction, String> {
    let mut r = RowReducer::new(params, sink)?;
    for (row, fr) in rows.iter().zip(frames) {
        r.push(&row.rec, fr, row.ordinal)?;
    }
    r.finish(truncation)
}
