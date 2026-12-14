//! IP-185 `frames`: a synthetic unit written to Parquet and read back.

use std::fs::File;
use std::path::PathBuf;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int16Type, Int64Type, UInt16Type, UInt64Type, UInt8Type};
use arrow_array::{Array, RecordBatch};
use csi_reduce::fixtures::{self, START_NS, STEP_NS};
use csi_reduce::frames::{frames_unit, UnitKey, FRAMES_VERSION, ROW_GROUP_ROWS};
use csi_reduce::source::Kind;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::reader::{FileReader, SerializedFileReader};

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("csi-reduce-frames-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn key() -> UnitKey {
    UnitKey {
        session_id: "monad07_test_20261213".into(),
        segment_index: Some(3),
        segment_key: 3,
        fallback_dt_days: 20_800,
    }
}

fn read(path: &PathBuf) -> RecordBatch {
    let file = File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .with_batch_size(1_000_000)
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
    arrow_select_concat(&batches)
}

fn arrow_select_concat(batches: &[RecordBatch]) -> RecordBatch {
    assert_eq!(batches.len(), 1, "one batch for a small fixture");
    batches[0].clone()
}

#[test]
fn a_unit_becomes_one_part_per_day_with_every_record_verbatim() {
    let d = dir("a");
    let src = d.join("capture.csiq.zst");
    fixtures::write_container(&src, 600, true).unwrap();
    let out = frames_unit(&src, Kind::Csiq, &key(), &d.join("out")).unwrap();

    assert_eq!(out.frames_version, FRAMES_VERSION);
    assert_eq!(out.records, 600);
    assert!(out.truncation.is_none());
    // Record 1 is at 23:59:59.004, record 250 at 00:00:00.000 the next day.
    let dts: Vec<&str> = out.parts.iter().map(|p| p.dt.as_str()).collect();
    assert_eq!(dts, ["2026-12-13", "2026-12-14"]);
    // Record 0 (t_ns = 0) goes to the first non-zero record's day.
    assert_eq!(out.parts[0].rows, 250, "records 0..=249");
    assert_eq!(out.parts[0].zero_t_rows, 1);
    assert_eq!(out.parts[1].rows, 350);
    assert_eq!(out.parts[0].t_ns_min, (START_NS + STEP_NS) as i64);
    assert_eq!(out.parts[1].t_ns_max, (START_NS + 599 * STEP_NS) as i64);

    // Two links: the injector in 2 chains, and the one 4-chain record.
    assert_eq!(out.links.len(), 2);
    let four = out.links.iter().find(|l| l.nrx == 4).unwrap();
    assert_eq!(four.frames, 1);
    assert_eq!(out.links.iter().map(|l| l.frames).sum::<u64>(), 600);

    let day1 = read(&out.parts[0].path);
    assert_eq!(day1.num_rows(), 250);
    let ordinal = day1
        .column_by_name("ordinal")
        .unwrap()
        .as_primitive::<Int64Type>();
    let t_ns = day1
        .column_by_name("t_ns")
        .unwrap()
        .as_primitive::<Int64Type>();
    // The zero-time row sorts first, then time order.
    assert_eq!(t_ns.value(0), 0);
    assert_eq!(ordinal.value(0), 0);
    for i in 1..day1.num_rows() {
        assert!(t_ns.value(i) > t_ns.value(i - 1));
    }

    // Record 7 carries the sensing label; every other record has none.
    let kind = day1
        .column_by_name("sensing_kind")
        .unwrap()
        .as_primitive::<UInt8Type>();
    let at = |ord: i64| {
        (0..day1.num_rows())
            .find(|&i| ordinal.value(i) == ord)
            .unwrap()
    };
    assert_eq!(kind.value(at(7)), 3);
    assert_eq!(kind.null_count(), 249);
    let peer = day1
        .column_by_name("sensing_peer_tx_unix_ns")
        .unwrap()
        .as_primitive::<UInt64Type>();
    assert_eq!(peer.value(at(7)), START_NS + 7 * STEP_NS - 120_000);

    // The node-state tick on records 0, 50, 100, ...
    let spool = day1.column_by_name("node_spool_free").unwrap();
    assert!(!spool.is_null(at(50)) && spool.is_null(at(51)));

    // The 4-chain record keeps 4 RSSI values and 2·4·52 I/Q values.
    let nrx = day1
        .column_by_name("nrx")
        .unwrap()
        .as_primitive::<UInt8Type>();
    assert_eq!(nrx.value(at(9)), 4);
    let iq = day1.column_by_name("iq").unwrap().as_list::<i32>();
    assert_eq!(iq.value(at(9)).len(), 2 * 4 * 52);
    let rssi = day1.column_by_name("rssi_chains").unwrap().as_list::<i32>();
    assert_eq!(rssi.value(at(9)).len(), 4);
    // RSSI 0 is stored as 0, not as NULL and not dropped.
    let r11 = rssi.value(at(11));
    assert_eq!(r11.as_primitive::<Int16Type>().value(1), 0);

    // The I/Q is the container's, value for value.
    let r5 = fixtures::record(5);
    let got: Vec<i16> = iq
        .value(at(5))
        .as_primitive::<Int16Type>()
        .values()
        .to_vec();
    assert_eq!(got, r5.iq);
    let zero = day1.column_by_name("zero_iq").unwrap().as_boolean();
    assert!(zero.value(at(13)) && !zero.value(at(5)));

    // The driver header, verbatim.
    let hdr = day1
        .column_by_name("vendor_hdr")
        .unwrap()
        .as_binary::<i32>();
    assert_eq!(hdr.value(at(5)), r5.vendor_hdr.as_deref().unwrap());
    let ntone = day1
        .column_by_name("ntone")
        .unwrap()
        .as_primitive::<UInt16Type>();
    assert_eq!(ntone.value(at(5)), 52);
}

#[test]
fn row_groups_hold_at_most_the_fixed_row_count_and_smac_has_a_bloom_filter() {
    let d = dir("b");
    let src = d.join("capture.csiq");
    // 20,000 records: all after midnight except the first 250.
    fixtures::write_container(&src, 20_000, false).unwrap();
    let out = frames_unit(&src, Kind::Csiq, &key(), &d.join("out")).unwrap();
    let big = &out.parts[1];
    assert_eq!(big.rows, 19_750);
    let reader = SerializedFileReader::new(File::open(&big.path).unwrap()).unwrap();
    let meta = reader.metadata();
    let sizes: Vec<i64> = meta.row_groups().iter().map(|g| g.num_rows()).collect();
    assert_eq!(
        sizes,
        vec![ROW_GROUP_ROWS as i64, 19_750 - ROW_GROUP_ROWS as i64]
    );
    let smac = meta
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.name() == "smac")
        .unwrap();
    assert!(meta
        .row_group(0)
        .column(smac)
        .bloom_filter_offset()
        .is_some());
}

#[test]
fn a_unit_without_any_timestamp_uses_the_fallback_day() {
    let d = dir("c");
    let src = d.join("capture.csiq");
    fixtures::write_container(&src, 1, false).unwrap(); // record 0 only: t_ns = 0
    let mut k = key();
    k.fallback_dt_days = 20_790;
    let out = frames_unit(&src, Kind::Csiq, &k, &d.join("out")).unwrap();
    assert_eq!(out.parts.len(), 1);
    assert_eq!(out.parts[0].dt, "2026-12-03");
    assert_eq!((out.parts[0].t_ns_min, out.parts[0].zero_t_rows), (0, 1));
}

#[test]
fn the_parts_give_back_every_record_exactly() {
    use csi_reduce::frames::{read_parts, read_rows};

    let d = dir("e");
    let src = d.join("capture.csiq.zst");
    fixtures::write_container(&src, 600, true).unwrap();
    let out = frames_unit(&src, Kind::Csiq, &key(), &d.join("out")).unwrap();
    let paths: Vec<PathBuf> = out.parts.iter().map(|p| p.path.clone()).collect();
    let back = read_parts(&paths).unwrap();
    let (orig, _) = read_rows(&src, Kind::Csiq).unwrap();
    assert_eq!(back.len(), orig.len());
    for (b, o) in back.iter().zip(&orig) {
        assert_eq!((b.ordinal, b.t_ns, b.ftm), (o.ordinal, o.t_ns, o.ftm));
        assert_eq!(b.rec, o.rec, "ordinal {}", o.ordinal);
    }
}

#[test]
fn a_cut_container_keeps_its_prefix_and_says_why() {
    let d = dir("d");
    let full = d.join("full.csiq");
    fixtures::write_container(&full, 300, false).unwrap();
    let bytes = std::fs::read(&full).unwrap();
    let cut = d.join("cut.csiq");
    std::fs::write(&cut, &bytes[..bytes.len() - 100]).unwrap();
    let out = frames_unit(&cut, Kind::Csiq, &key(), &d.join("out")).unwrap();
    assert_eq!(out.records, 299);
    assert!(out.truncation.unwrap().starts_with("TruncatedCapture"));
}
