//! IP-185 `unit_pass`: the frames and the reduction of one unit from one parse.

use std::path::PathBuf;

use csi_reduce::fixtures;
use csi_reduce::frames::{unit_pass, UnitKey};
use csi_reduce::reduce::{reduce_segment, PacketBatch, Params};
use csi_reduce::rows::{feature_window, FEATURE_WINDOW_NS};
use csi_reduce::source::Kind;

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("csi-reduce-rows-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn key() -> UnitKey {
    UnitKey {
        session_id: "monad07_rows".into(),
        segment_index: Some(2),
        segment_key: 2,
        fallback_dt_days: 20_800,
    }
}

fn params() -> Params {
    Params {
        block_seconds: 60.0,
        n_groups: 4,
        warmup_seconds: 0.0,
        min_packets: 10,
        batch_size: 5_000,
        motion_seconds: 2.0,
        utc_origin: false,
        window_index: true,
        segment_index: Some(2),
    }
}

/// Ordinal, time, rssi and ratio amplitude of every packet row, NULL as None.
type Flat = (Vec<i64>, Vec<i64>, Vec<Option<i16>>, Vec<Option<f64>>);

fn flat(batches: &[PacketBatch]) -> Flat {
    let mut ord = Vec::new();
    let mut t = Vec::new();
    let mut rssi = Vec::new();
    let mut amp = Vec::new();
    for b in batches {
        ord.extend_from_slice(&b.ordinal);
        t.extend_from_slice(&b.t_ns);
        rssi.extend(
            b.rssi
                .iter()
                .zip(&b.rssi_valid)
                .map(|(v, ok)| (*ok == 1).then_some(*v)),
        );
        amp.extend(
            b.ratio_amp_db
                .iter()
                .zip(&b.ratio_amp_valid)
                .map(|(v, ok)| (*ok == 1).then_some(*v)),
        );
    }
    (ord, t, rssi, amp)
}

#[test]
fn one_pass_writes_the_frames_and_reduces_the_same_rows() {
    let d = dir("a");
    let src = d.join("capture.csiq.zst");
    fixtures::write_container(&src, 600, true).unwrap();
    let mut batches = Vec::new();
    let (frames, red) = unit_pass(&src, Kind::Csiq, &key(), &d.join("out"), params(), |b| {
        batches.push(b);
        Ok(())
    })
    .unwrap();
    assert_eq!(frames.records, 600);
    assert_eq!(red.records, 600);
    let (ord, t, rssi, _) = flat(&batches);
    // Record 0 has t_ns = 0 and gives no packets row.
    assert_eq!(red.packet_rows, 599);
    assert_eq!(ord.len(), 599);
    assert_eq!(ord[0], 1);
    assert!(t.iter().all(|&x| x != 0));
    // Record 11 has chain B at 0: Q29/Q66 takes chain A, not 0.
    let at11 = ord.iter().position(|&o| o == 11).unwrap();
    assert_eq!(rssi[at11], Some(-48));
    assert!(!red.motion.is_empty());
    assert_eq!(red.census.len(), 1);
}

#[test]
fn the_old_path_gave_rssi_zero_where_a_chain_read_zero() {
    let d = dir("b");
    let src = d.join("capture.csiq");
    fixtures::write_container(&src, 600, false).unwrap();
    let mut batches = Vec::new();
    reduce_segment(&src, Kind::Csiq, params(), |b| {
        batches.push(b);
        Ok(())
    })
    .unwrap();
    let (_, t, rssi, _) = flat(&batches);
    let at11 = t
        .iter()
        .position(|&x| x == (fixtures::START_NS + 11 * fixtures::STEP_NS) as i64)
        .unwrap();
    assert_eq!(rssi[at11], Some(0), "the defect Q29 corrects");
}

#[test]
fn on_a_clean_stream_the_ratio_values_equal_the_old_path() {
    // 15,000 records (60 s): the old path batches 4,096 records, the new one
    // 10 s windows. The fixture has no tone swaps, so the per-frame values must
    // agree exactly; only the guard's reference spectrum differs between them.
    let d = dir("c");
    let src = d.join("capture.csiq");
    fixtures::write_container(&src, 15_000, false).unwrap();
    let mut old = Vec::new();
    reduce_segment(&src, Kind::Csiq, params(), |b| {
        old.push(b);
        Ok(())
    })
    .unwrap();
    let mut new = Vec::new();
    unit_pass(&src, Kind::Csiq, &key(), &d.join("out"), params(), |b| {
        new.push(b);
        Ok(())
    })
    .unwrap();
    let (_, t_old, _, amp_old) = flat(&old);
    let (_, t_new, _, amp_new) = flat(&new);
    assert_eq!(t_old, t_new);
    assert_eq!(amp_old, amp_new);
}

#[test]
fn feature_windows_are_ten_seconds_on_the_utc_clock() {
    assert_eq!(FEATURE_WINDOW_NS, 10_000_000_000);
    let t = fixtures::START_NS as i64; // 23:59:59
    assert_eq!(feature_window(t), feature_window(t + 999_999_999));
    assert_ne!(feature_window(t), feature_window(t + 1_000_000_000)); // midnight is a 10 s edge
    assert_eq!(feature_window(0), i64::MIN);
}
