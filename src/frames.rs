//! IP-185 stage `frames`: every record of one capture unit, verbatim, as Parquet.
//!
//! One call per capture unit. The container (or `capture.raw`) is parsed once and
//! every record becomes one row of `csi_frames` in the next-generation lake
//! (`lake2_frames`, IP-185 Q55): the integer I/Q, the 272-byte driver header and
//! every field the reader decodes. Nothing is derived here: the per-frame scalars
//! (`rssi`, the ratio amplitude and phase, ...) belong to `packets`, which the
//! `features` stage writes (IP-185 slice 2).
//!
//! ## What a call writes
//!
//! One Parquet file per UTC day (`dt`) of the unit, in `out_dir`, named
//! `part-<dt>.parquet`. Rows are sorted by `(t_ns, ordinal)` and written in row
//! groups of [ROW_GROUP_ROWS], compressed with zstd at [ZSTD_LEVEL], with a Bloom
//! filter on `smac` (Q31). `dt` and `host` are not columns of the file: the lake
//! stores them in the hive path.
//!
//! A record whose `t_ns` is 0 belongs to the `dt` of the unit's first non-zero
//! timestamp (in container order), or to `UnitKey::fallback_dt_days` when the unit
//! has none. Such rows sort first in their file, by `ordinal`.
//!
//! The returned [FramesOut] is the manifest Python commits from (Q56): the parts
//! with their row counts and time ranges, and one entry per link (transmitter ×
//! geometry) for the link index (Q31).
//!
//! Memory: the whole unit is held as records until it is sorted, about the size
//! of the decompressed container (150 to 600 MB for a 30-minute unit, measured
//! sizes in IP-185 Phase 0).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, Int16Builder, ListBuilder};
use arrow_array::{
    ArrayRef, BooleanArray, Int16Array, Int32Array, Int64Array, RecordBatch, StringArray,
    UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use csiq::{CsiRecord, FtmUnwrapper};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

use crate::frame::{mac_string, modulation_label};
use crate::source::{Kind, Records};

/// Version of the `csi_frames` row this module writes. Part of the frames
/// specification digest: a change of a column, its meaning, the sort, the row
/// group size or the compression is a new version.
pub const FRAMES_VERSION: &str = "1";

/// Rows per Parquet row group (IP-185 Q28, kept in Q34).
pub const ROW_GROUP_ROWS: usize = 16_384;

/// zstd level of every frames file (IP-185 Q28).
pub const ZSTD_LEVEL: i32 = 9;

const NS_PER_DAY: i64 = 86_400_000_000_000;

/// Which capture unit a call decodes. Written into every row.
#[derive(Debug, Clone)]
pub struct UnitKey {
    pub session_id: String,
    /// `None` for an unsegmented session root.
    pub segment_index: Option<i32>,
    /// 0 for a session root, else the segment number.
    pub segment_key: i32,
    /// Days since 1970-01-01 (UTC) for a unit whose records all carry `t_ns = 0`:
    /// the session's start day.
    pub fallback_dt_days: i32,
}

/// One Parquet file of the unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub path: PathBuf,
    /// `YYYY-MM-DD`, UTC.
    pub dt: String,
    pub rows: u64,
    /// Smallest and largest non-zero `t_ns` in the file; 0 when it holds none.
    pub t_ns_min: i64,
    pub t_ns_max: i64,
    /// Rows with `t_ns = 0`.
    pub zero_t_rows: u64,
}

/// One link of the unit: a transmitter in one geometry (IP-185 Q31).
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub smac: String,
    pub ntone: u16,
    pub nrx: u8,
    pub ntx: u8,
    pub frames: u64,
    /// Over the link's non-zero timestamps; 0 when it has none.
    pub t_ns_min: i64,
    pub t_ns_max: i64,
}

/// The manifest of one call.
#[derive(Debug, Clone)]
pub struct FramesOut {
    pub frames_version: &'static str,
    pub records: u64,
    /// The reader's message when the container stopped part-way.
    pub truncation: Option<String>,
    pub parts: Vec<Part>,
    pub links: Vec<Link>,
}

/// One record of a unit with its position and clocks, as read.
pub struct Row {
    pub ordinal: i64,
    pub t_ns: i64,
    /// FTM unwrapped in container order.
    pub ftm: i64,
    pub rec: CsiRecord,
}

/// The Arrow schema of a `csi_frames` file, in column order.
pub fn schema() -> SchemaRef {
    let list_i16 = || DataType::List(Arc::new(Field::new("item", DataType::Int16, true)));
    Arc::new(Schema::new(vec![
        Field::new("session_id", DataType::Utf8, false),
        Field::new("segment_index", DataType::Int32, true),
        Field::new("segment_key", DataType::Int32, false),
        Field::new("ordinal", DataType::Int64, false),
        Field::new("t_ns", DataType::Int64, false),
        Field::new("ftm_raw", DataType::UInt32, false),
        Field::new("ftm", DataType::Int64, false),
        Field::new("us", DataType::UInt32, false),
        Field::new("mono_us", DataType::UInt64, true),
        Field::new("seq", DataType::UInt8, false),
        Field::new("rnf", DataType::UInt32, false),
        Field::new("modulation", DataType::Utf8, true),
        Field::new("mcs", DataType::UInt8, true),
        Field::new("nss", DataType::UInt8, true),
        Field::new("bandwidth_code", DataType::Int16, true),
        Field::new("antenna_sel", DataType::Int16, true),
        Field::new("channel", DataType::UInt32, false),
        Field::new("width", DataType::UInt16, false),
        Field::new("smac", DataType::Utf8, false),
        Field::new("ntone", DataType::UInt16, false),
        Field::new("nrx", DataType::UInt8, false),
        Field::new("ntx", DataType::UInt8, false),
        Field::new("rssi_chains", list_i16(), false),
        Field::new("node_temp_mc", DataType::Int32, true),
        Field::new("node_throttle", DataType::UInt32, true),
        Field::new("node_spool_free", DataType::UInt64, true),
        Field::new("node_load_m", DataType::UInt32, true),
        Field::new("node_nic_temp_c", DataType::Int32, true),
        Field::new("sensing_kind", DataType::UInt8, true),
        Field::new("sensing_setup_id", DataType::UInt16, true),
        Field::new("sensing_instance_id", DataType::UInt64, true),
        Field::new("sensing_offset_us", DataType::Int32, true),
        Field::new("sensing_peer_tx_unix_ns", DataType::UInt64, true),
        Field::new("iq", list_i16(), false),
        Field::new("vendor_hdr", DataType::Binary, true),
        Field::new("zero_iq", DataType::Boolean, false),
    ]))
}

fn props() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(
            ZstdLevel::try_new(ZSTD_LEVEL).expect("zstd level 9 is valid"),
        ))
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        .set_column_bloom_filter_enabled(ColumnPath::from("smac"), true)
        .set_column_bloom_filter_fpp(ColumnPath::from("smac"), 0.01)
        .set_column_bloom_filter_max_ndv(ColumnPath::from("smac"), 256)
        .build()
}

/// `YYYY-MM-DD` of a day number (days since 1970-01-01, proleptic Gregorian).
pub fn day_string(days: i32) -> String {
    // Howard Hinnant's civil_from_days.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn batch(key: &UnitKey, rows: &[&Row]) -> Result<RecordBatch, String> {
    let n = rows.len();
    let mut rssi = ListBuilder::new(Int16Builder::new());
    let mut iq = ListBuilder::new(Int16Builder::with_capacity(n * 208));
    let mut hdr = BinaryBuilder::new();
    for r in rows {
        rssi.values().append_slice(&r.rec.rssi);
        rssi.append(true);
        iq.values().append_slice(&r.rec.iq);
        iq.append(true);
        match &r.rec.vendor_hdr {
            Some(h) => hdr.append_value(h),
            None => hdr.append_null(),
        }
    }
    let phy = |f: fn(&csiq::PhyLabel) -> u8| -> UInt8Array {
        rows.iter().map(|r| r.rec.phy.as_ref().map(f)).collect()
    };
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec![key.session_id.as_str(); n])),
        Arc::new(Int32Array::from(vec![key.segment_index; n])),
        Arc::new(Int32Array::from(vec![key.segment_key; n])),
        Arc::new(rows.iter().map(|r| r.ordinal).collect::<Int64Array>()),
        Arc::new(rows.iter().map(|r| r.t_ns).collect::<Int64Array>()),
        Arc::new(rows.iter().map(|r| r.rec.ftm).collect::<UInt32Array>()),
        Arc::new(rows.iter().map(|r| r.ftm).collect::<Int64Array>()),
        Arc::new(rows.iter().map(|r| r.rec.us).collect::<UInt32Array>()),
        Arc::new(rows.iter().map(|r| r.rec.mono_us).collect::<UInt64Array>()),
        Arc::new(rows.iter().map(|r| r.rec.seq).collect::<UInt8Array>()),
        Arc::new(rows.iter().map(|r| r.rec.rnf).collect::<UInt32Array>()),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.phy.map(|p| modulation_label(p.modulation)))
                .collect::<StringArray>(),
        ),
        Arc::new(phy(|p| p.mcs)),
        Arc::new(phy(|p| p.nss)),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.bw_antsel.map(|b| b.bandwidth.to_code() as i16))
                .collect::<Int16Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.bw_antsel.map(|b| b.antenna_sel as i16))
                .collect::<Int16Array>(),
        ),
        Arc::new(rows.iter().map(|r| r.rec.channel).collect::<UInt32Array>()),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.width.to_code())
                .collect::<UInt16Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| Some(mac_string(&r.rec.src_mac)))
                .collect::<StringArray>(),
        ),
        Arc::new(rows.iter().map(|r| r.rec.ntone).collect::<UInt16Array>()),
        Arc::new(rows.iter().map(|r| r.rec.nrx).collect::<UInt8Array>()),
        Arc::new(rows.iter().map(|r| r.rec.ntx).collect::<UInt8Array>()),
        Arc::new(rssi.finish()),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.node.temp_mc)
                .collect::<Int32Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.node.throttle_flags)
                .collect::<UInt32Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.node.spool_free_bytes)
                .collect::<UInt64Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.node.load_m)
                .collect::<UInt32Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.node.nic_temp_c)
                .collect::<Int32Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.sensing.map(|s| s.kind))
                .collect::<UInt8Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.sensing.map(|s| s.setup_id))
                .collect::<UInt16Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.sensing.map(|s| s.instance_id))
                .collect::<UInt64Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.sensing.map(|s| s.offset_us))
                .collect::<Int32Array>(),
        ),
        Arc::new(
            rows.iter()
                .map(|r| r.rec.sensing.map(|s| s.peer_tx_unix_ns))
                .collect::<UInt64Array>(),
        ),
        Arc::new(iq.finish()),
        Arc::new(hdr.finish()),
        Arc::new(
            rows.iter()
                .map(|r| Some(r.rec.iq.iter().all(|v| *v == 0)))
                .collect::<BooleanArray>(),
        ),
    ];
    RecordBatch::try_new(schema(), cols).map_err(|e| format!("frames batch: {e}"))
}

fn write_part(key: &UnitKey, dt: &str, rows: &[&Row], out_dir: &Path) -> Result<Part, String> {
    let path = out_dir.join(format!("part-{dt}.parquet"));
    let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = ArrowWriter::try_new(file, schema(), Some(props()))
        .map_err(|e| format!("frames writer: {e}"))?;
    for chunk in rows.chunks(ROW_GROUP_ROWS) {
        w.write(&batch(key, chunk)?)
            .map_err(|e| format!("frames write: {e}"))?;
        // One row group per chunk, so a group never spans two chunks.
        w.flush().map_err(|e| format!("frames flush: {e}"))?;
    }
    w.close().map_err(|e| format!("frames close: {e}"))?;
    let nonzero = rows.iter().map(|r| r.t_ns).filter(|t| *t != 0);
    let (lo, hi) = nonzero.fold((i64::MAX, i64::MIN), |(a, b), t| (a.min(t), b.max(t)));
    let has = lo != i64::MAX;
    Ok(Part {
        path,
        dt: dt.to_string(),
        rows: rows.len() as u64,
        t_ns_min: if has { lo } else { 0 },
        t_ns_max: if has { hi } else { 0 },
        zero_t_rows: rows.iter().filter(|r| r.t_ns == 0).count() as u64,
    })
}

fn links(rows: &[Row]) -> Vec<Link> {
    let mut by: BTreeMap<(String, u16, u8, u8), Link> = BTreeMap::new();
    for r in rows {
        let smac = mac_string(&r.rec.src_mac);
        let k = (smac.clone(), r.rec.ntone, r.rec.nrx, r.rec.ntx);
        let l = by.entry(k).or_insert(Link {
            smac,
            ntone: r.rec.ntone,
            nrx: r.rec.nrx,
            ntx: r.rec.ntx,
            frames: 0,
            t_ns_min: 0,
            t_ns_max: 0,
        });
        l.frames += 1;
        if r.t_ns != 0 {
            l.t_ns_min = if l.t_ns_min == 0 {
                r.t_ns
            } else {
                l.t_ns_min.min(r.t_ns)
            };
            l.t_ns_max = l.t_ns_max.max(r.t_ns);
        }
    }
    by.into_values().collect()
}

/// Decode one capture unit into `csi_frames` parts. See the module doc.
pub fn frames_unit(
    path: &Path,
    kind: Kind,
    key: &UnitKey,
    out_dir: &Path,
) -> Result<FramesOut, String> {
    let (rows, truncation) = read_rows(path, kind)?;
    write_frames(key, &rows, truncation, out_dir)
}

/// IP-185 one pass (Q13): write the frames parts, then reduce the same rows.
///
/// Packet batches go to `sink`; the reduction holds `blocks`, `motion`, the
/// census and the window index.
pub fn unit_pass(
    path: &Path,
    kind: Kind,
    key: &UnitKey,
    out_dir: &Path,
    params: crate::reduce::Params,
    sink: impl FnMut(crate::reduce::PacketBatch) -> Result<(), String>,
) -> Result<(FramesOut, crate::reduce::Reduction), String> {
    let (out, reduction, _) = unit_pass_links(path, kind, key, out_dir, params, None, sink)?;
    Ok((out, reduction))
}

/// One file the link statistics wrote: `(table, path, rows)`.
pub type LinkFile = (String, PathBuf, usize);

/// [unit_pass] plus the 2b link statistics when `links` is given: the files
/// `csi_link_{2,30}s.parquet` and `csi_link_spectrum_{2,30}s.parquet` under
/// `out_dir/links`.
pub fn unit_pass_links(
    path: &Path,
    kind: Kind,
    key: &UnitKey,
    out_dir: &Path,
    params: crate::reduce::Params,
    links: Option<&crate::links::LinkUnit>,
    sink: impl FnMut(crate::reduce::PacketBatch) -> Result<(), String>,
) -> Result<(FramesOut, crate::reduce::Reduction, Vec<LinkFile>), String> {
    let (rows, truncation) = read_rows(path, kind)?;
    let frames = write_frames(key, &rows, truncation.clone(), out_dir)?;
    let features = crate::rows::features(&rows, params.n_groups);
    let files = match links {
        Some(u) => {
            // The share is not computed here (IP-185 Q73): the share pass fills it.
            let stats = crate::links::link_stats(&rows, &features, false);
            crate::links::write_link_files(&stats, u, &out_dir.join("links"))?
        }
        None => Vec::new(),
    };
    let reduction = crate::rows::reduce_with(&rows, features, params, truncation, sink)?;
    Ok((frames, reduction, files))
}

/// IP-185 Q73, the share pass: rebuild a unit's rows from its `csi_frames`
/// parts, compute the 5 s and 30 s link tables WITH the share, write them to
/// `out_dir`. The same rows and the same code as the unit pass give the same
/// non-share columns, so the caller replaces the unit's rows of both tables.
pub fn share_pass(
    parts: &[PathBuf],
    n_groups: usize,
    u: &crate::links::LinkUnit,
    out_dir: &Path,
) -> Result<Vec<LinkFile>, String> {
    let rows = read_parts(parts)?;
    let features = crate::rows::features(&rows, n_groups);
    let stats = crate::links::link_stats(&rows, &features, true);
    crate::links::write_share_files(&stats, u, out_dir)
}

fn modulation_of(label: &str) -> csiq::Modulation {
    use csiq::Modulation as M;
    match label {
        "cck" => M::Cck,
        "legacy_ofdm" => M::LegacyOfdm,
        "ht" => M::Ht,
        "vht" => M::Vht,
        "he" => M::He,
        "eht" => M::Eht,
        other => M::Unknown(
            other
                .trim_start_matches("unknown(")
                .trim_end_matches(')')
                .parse()
                .unwrap_or(0),
        ),
    }
}

fn mac_of(s: &str) -> Result<[u8; 6], String> {
    let mut out = [0u8; 6];
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 6 {
        return Err(format!("bad smac {s:?}"));
    }
    for (o, p) in out.iter_mut().zip(parts) {
        *o = u8::from_str_radix(p, 16).map_err(|e| format!("bad smac {s:?}: {e}"))?;
    }
    Ok(out)
}

/// Every row of a unit from its parts, in container order (by `ordinal`).
pub fn read_parts(parts: &[PathBuf]) -> Result<Vec<Row>, String> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{
        Int16Type, Int32Type, Int64Type, UInt16Type, UInt32Type, UInt64Type, UInt8Type,
    };
    use arrow_array::Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let mut rows = Vec::new();
    for path in parts {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        for batch in reader {
            let b = batch.map_err(|e| format!("{}: {e}", path.display()))?;
            let col = |n: &str| {
                b.column_by_name(n)
                    .cloned()
                    .ok_or_else(|| format!("{}: no column {n}", path.display()))
            };
            let (ordinal, t_ns, ftm, ftm_raw) =
                (col("ordinal")?, col("t_ns")?, col("ftm")?, col("ftm_raw")?);
            let (us, mono, seq, rnf) = (col("us")?, col("mono_us")?, col("seq")?, col("rnf")?);
            let (modulation, mcs, nss) = (col("modulation")?, col("mcs")?, col("nss")?);
            let (bw, ant) = (col("bandwidth_code")?, col("antenna_sel")?);
            let (channel, width, smac) = (col("channel")?, col("width")?, col("smac")?);
            let (ntone, nrx, ntx) = (col("ntone")?, col("nrx")?, col("ntx")?);
            let (rssi, iq, hdr) = (col("rssi_chains")?, col("iq")?, col("vendor_hdr")?);
            let (sk, ss, si, so, sp) = (
                col("sensing_kind")?,
                col("sensing_setup_id")?,
                col("sensing_instance_id")?,
                col("sensing_offset_us")?,
                col("sensing_peer_tx_unix_ns")?,
            );
            let (nt, nth, nsp, nl, nn) = (
                col("node_temp_mc")?,
                col("node_throttle")?,
                col("node_spool_free")?,
                col("node_load_m")?,
                col("node_nic_temp_c")?,
            );
            let opt_u8 = |a: &ArrayRef, i: usize| {
                (!a.is_null(i)).then(|| a.as_primitive::<UInt8Type>().value(i))
            };
            let opt_u32 = |a: &ArrayRef, i: usize| {
                (!a.is_null(i)).then(|| a.as_primitive::<UInt32Type>().value(i))
            };
            let opt_u64 = |a: &ArrayRef, i: usize| {
                (!a.is_null(i)).then(|| a.as_primitive::<UInt64Type>().value(i))
            };
            let opt_i32 = |a: &ArrayRef, i: usize| {
                (!a.is_null(i)).then(|| a.as_primitive::<Int32Type>().value(i))
            };
            let opt_i16 = |a: &ArrayRef, i: usize| {
                (!a.is_null(i)).then(|| a.as_primitive::<Int16Type>().value(i))
            };
            for i in 0..b.num_rows() {
                let phy = (!modulation.is_null(i)).then(|| csiq::PhyLabel {
                    modulation: modulation_of(modulation.as_string::<i32>().value(i)),
                    mcs: opt_u8(&mcs, i).unwrap_or(0),
                    nss: opt_u8(&nss, i).unwrap_or(0),
                });
                let bw_antsel = opt_i16(&bw, i).map(|c| csiq::record::BwAntsel {
                    bandwidth: csiq::record::Bandwidth::from_code(c as u8),
                    antenna_sel: opt_i16(&ant, i).unwrap_or(0) as u8,
                });
                let sensing = opt_u8(&sk, i).map(|kind| csiq::SensingLabel {
                    kind,
                    setup_id: if ss.is_null(i) {
                        0
                    } else {
                        ss.as_primitive::<UInt16Type>().value(i)
                    },
                    instance_id: opt_u64(&si, i).unwrap_or(0),
                    offset_us: opt_i32(&so, i).unwrap_or(0),
                    peer_tx_unix_ns: opt_u64(&sp, i).unwrap_or(0),
                });
                let rec = CsiRecord {
                    ftm: ftm_raw.as_primitive::<UInt32Type>().value(i),
                    us: us.as_primitive::<UInt32Type>().value(i),
                    unix_ts_ns: t_ns.as_primitive::<Int64Type>().value(i) as u64,
                    rnf: rnf.as_primitive::<UInt32Type>().value(i),
                    phy,
                    bw_antsel,
                    mono_us: opt_u64(&mono, i),
                    vendor_hdr: (!hdr.is_null(i)).then(|| hdr.as_binary::<i32>().value(i).to_vec()),
                    node: csiq::record::NodeState {
                        temp_mc: opt_i32(&nt, i),
                        throttle_flags: opt_u32(&nth, i),
                        spool_free_bytes: opt_u64(&nsp, i),
                        load_m: opt_u32(&nl, i),
                        nic_temp_c: opt_i32(&nn, i),
                    },
                    sensing,
                    seq: seq.as_primitive::<UInt8Type>().value(i),
                    nrx: nrx.as_primitive::<UInt8Type>().value(i),
                    ntx: ntx.as_primitive::<UInt8Type>().value(i),
                    ntone: ntone.as_primitive::<UInt16Type>().value(i),
                    rssi: rssi
                        .as_list::<i32>()
                        .value(i)
                        .as_primitive::<Int16Type>()
                        .values()
                        .to_vec(),
                    src_mac: mac_of(smac.as_string::<i32>().value(i))?,
                    channel: channel.as_primitive::<UInt32Type>().value(i),
                    width: csiq::Width::from_code(width.as_primitive::<UInt16Type>().value(i)),
                    iq: iq
                        .as_list::<i32>()
                        .value(i)
                        .as_primitive::<Int16Type>()
                        .values()
                        .to_vec(),
                };
                rows.push(Row {
                    ordinal: ordinal.as_primitive::<Int64Type>().value(i),
                    t_ns: rec.unix_ts_ns as i64,
                    ftm: ftm.as_primitive::<Int64Type>().value(i),
                    rec,
                });
            }
        }
    }
    rows.sort_by_key(|r| r.ordinal);
    Ok(rows)
}

/// Every record of a capture in container order, and the reader's truncation note.
pub fn read_rows(path: &Path, kind: Kind) -> Result<(Vec<Row>, Option<String>), String> {
    let mut src = Records::open_keeping_header(path, kind)?;
    let mut unwrap = FtmUnwrapper::new();
    let mut rows: Vec<Row> = Vec::new();
    while let Some(rec) = src.next_record()? {
        let t_ns = i64::try_from(rec.unix_ts_ns).map_err(|_| {
            format!(
                "record {}: t_ns {} out of range",
                rows.len(),
                rec.unix_ts_ns
            )
        })?;
        let ftm = unwrap.push(rec.ftm) as i64;
        rows.push(Row {
            ordinal: rows.len() as i64,
            t_ns,
            ftm,
            rec,
        });
    }
    let truncation = src.truncation.take();
    Ok((rows, truncation))
}

/// Write `rows` as one Parquet part per UTC day into `out_dir`.
pub fn write_frames(
    key: &UnitKey,
    rows: &[Row],
    truncation: Option<String>,
    out_dir: &Path,
) -> Result<FramesOut, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let records = rows.len() as u64;
    let first_day = rows
        .iter()
        .find(|r| r.t_ns != 0)
        .map(|r| r.t_ns.div_euclid(NS_PER_DAY) as i32)
        .unwrap_or(key.fallback_dt_days);
    let mut by_day: BTreeMap<i32, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        let day = if r.t_ns == 0 {
            first_day
        } else {
            r.t_ns.div_euclid(NS_PER_DAY) as i32
        };
        by_day.entry(day).or_default().push(r);
    }
    let mut parts = Vec::with_capacity(by_day.len());
    for (day, mut day_rows) in by_day {
        day_rows.sort_by_key(|r| (r.t_ns, r.ordinal));
        parts.push(write_part(key, &day_string(day), &day_rows, out_dir)?);
    }
    Ok(FramesOut {
        frames_version: FRAMES_VERSION,
        records,
        truncation,
        parts,
        links: links(rows),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_string_matches_known_dates() {
        assert_eq!(day_string(0), "1970-01-01");
        assert_eq!(day_string(20_800), "2026-12-13");
        assert_eq!(day_string(-1), "1969-12-31");
        assert_eq!(day_string(11_016), "2000-02-29");
    }
}
