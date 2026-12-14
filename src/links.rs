//! IP-185 slice 2b: the per-link statistics.
//!
//! This first part holds the periodogram (Q36, Q42). Its definition, written
//! into IP-185 before the port:
//!
//! - input per signal: the ratio phase, unwrapped and linearly detrended; the
//!   ratio amplitude in dB, linearly detrended (no unwrap);
//! - times in seconds from the window start;
//! - bin `k` (from 1) at `k / W` Hz for `k = 1..=floor(n / 2)`;
//! - value: the unnormalised Press-Rybicki periodogram divided by `n`, the
//!   normalisation of `reduce::band_power`.
//!
//! [periodogram] computes that on the uniform grid by recurrence: `e^{ikΔωt}`
//! is stepped by one complex multiplication per bin and sample instead of four
//! trigonometric calls, and re-seeded with exact trigonometry every
//! [RESEED] bins. The direct `reduce::lombscargle` is the reference.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::frame::{self, Frame};
use crate::frames::Row;
use crate::npcompat as np;
use crate::reduce::{band_power, rssi_measured, Orientation};

/// A periodogram term whose projection energy (`cc` or `ss`) is below this
/// times `n` is 0 (IP-185 definition, 2026-12-14). Without it the Nyquist bin
/// of evenly spaced times is a ratio of two rounding errors.
pub const DEGENERATE: f64 = 1e-9;

/// Bins between exact re-seeds of the phasors.
pub const RESEED: usize = 128;

/// Linear detrend `y − (mean + slope·(t − mean t))`; `None` when `t` has no spread.
pub fn detrend(t: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let n = t.len() as f64;
    if t.len() < 2 {
        return None;
    }
    let tm = t.iter().sum::<f64>() / n;
    let ym = y.iter().sum::<f64>() / n;
    let var: f64 = t.iter().map(|v| (v - tm) * (v - tm)).sum();
    if var <= 0.0 {
        return None;
    }
    let cov: f64 = t.iter().zip(y).map(|(a, b)| (a - tm) * (b - ym)).sum();
    let slope = cov / var;
    Some(
        t.iter()
            .zip(y)
            .map(|(a, b)| b - (ym + slope * (a - tm)))
            .collect(),
    )
}

/// Periodograms of `ys` (sharing the times `t`, seconds) at bins `k·df`,
/// `k = 1..=n_bins`, each divided by `n`.
pub fn periodogram<const S: usize>(
    t: &[f64],
    ys: [&[f64]; S],
    df: f64,
    n_bins: usize,
) -> [Vec<f64>; S] {
    let n = t.len();
    let mut out: [Vec<f64>; S] = std::array::from_fn(|_| Vec::with_capacity(n_bins));
    if n == 0 || n_bins == 0 {
        return out;
    }
    let dw = 2.0 * PI * df;
    // Per sample: the step phasors and the running phasors at the current bin.
    let step1: Vec<(f64, f64)> = t
        .iter()
        .map(|&s| ((dw * s).cos(), (dw * s).sin()))
        .collect();
    let step2: Vec<(f64, f64)> = step1
        .iter()
        .map(|&(c, s)| (c * c - s * s, 2.0 * c * s))
        .collect();
    let mut p1 = vec![(1.0f64, 0.0f64); n];
    let mut p2 = vec![(1.0f64, 0.0f64); n];
    let nf = n as f64;
    for k in 1..=n_bins {
        if k % RESEED == 1 {
            let w = dw * k as f64;
            for (i, &s) in t.iter().enumerate() {
                p1[i] = ((w * s).cos(), (w * s).sin());
                p2[i] = ((2.0 * w * s).cos(), (2.0 * w * s).sin());
            }
        } else {
            for i in 0..n {
                let (a, b) = p1[i];
                let (c, d) = step1[i];
                p1[i] = (a * c - b * d, a * d + b * c);
                let (a, b) = p2[i];
                let (c, d) = step2[i];
                p2[i] = (a * c - b * d, a * d + b * c);
            }
        }
        let (mut c2, mut s2) = (0.0, 0.0);
        for &(c, s) in &p2 {
            c2 += c;
            s2 += s;
        }
        let two_tau = s2.atan2(c2);
        let (ct, st) = ((0.5 * two_tau).cos(), (0.5 * two_tau).sin());
        let cc = 0.5 * nf + 0.5 * (c2 * two_tau.cos() + s2 * two_tau.sin());
        let ss = nf - cc;
        for (j, y) in ys.iter().enumerate() {
            let (mut yc_r, mut ys_r) = (0.0, 0.0);
            for (v, &(c, s)) in y.iter().zip(&p1) {
                yc_r += v * c;
                ys_r += v * s;
            }
            let yc = ct * yc_r + st * ys_r;
            let ysn = ct * ys_r - st * yc_r;
            // A projection with (almost) no energy is 0/0, not a value: at the
            // Nyquist bin of evenly spaced times every sin(ω(t − τ)) is ~0.
            let floor = DEGENERATE * nf;
            let first = if cc > floor { yc * yc / cc } else { 0.0 };
            let second = if ss > floor { ysn * ysn / ss } else { 0.0 };
            out[j].push(0.5 * (first + second) / nf);
        }
    }
    out
}

// ── The link statistics ─────────────────────────────────────────────────────

/// The grains of 2b (Q21b). 5 s holds the share and arrives with 2c.
pub const GRAINS_2B: [i64; 2] = [2, 30];
/// `csi.motion.profile`'s floor: a window of fewer ratio frames has no profile row.
pub const PROFILE_MIN_FRAMES: usize = 32;
/// The old band columns: `reduce::MOTION_MIN_PACKETS` and 0.25 s sub-windows.
pub const BAND_MIN_FRAMES: usize = 100;
pub const SUB_NS: i64 = 250_000_000;
/// `csi.motion.doppler_fraction`'s DC notch.
pub const NOTCH_HZ: f64 = 0.5;
/// A periodogram needs at least this many frames (IP-185 definition).
pub const SPECTRUM_MIN_FRAMES: usize = 3;
/// `csi.motion.profile`'s rate when the series has no positive median gap.
pub const DEFAULT_FS_HZ: f64 = 100.0;

/// Everything a link row is keyed and labelled by, from the caller.
#[derive(Debug, Clone)]
pub struct LinkUnit {
    pub host: String,
    pub session_id: String,
    pub segment_index: Option<i32>,
    pub segment_key: i32,
    pub session_start_ns: i64,
    pub reducer: String,
}

/// One frame of a link, prepared once.
struct LinkFrame {
    t_ns: i64,
    sounding: bool,
    /// Q66 per frame and per chain.
    rssi: Option<f64>,
    dab: Option<f64>,
    /// The quotient scalars as read (`packets.ratio_amp_db`) and corrected (schema 7).
    amp: Option<f64>,
    corrected: Option<(f64, f64)>,
    swapped: bool,
    offset: bool,
    /// The step to the previous corrected frame of the link: (|Δφ|, |Δa|).
    step: Option<(f64, f64)>,
    /// `mean over tones of h[chain 0] * conj(h[chain 1])`, chains 0 and 1 of the
    /// stored matrix (csiq layout), the observable of `csi.motion.profile`.
    product: Option<(f64, f64)>,
}

/// `[tone]` of chain `c` as `(re, im)`, csiq layout: chain-major, imaginary first.
fn chain(rec: &csiq::CsiRecord, c: usize) -> Option<Vec<(f64, f64)>> {
    let ntone = rec.ntone as usize;
    let chains = rec.nrx as usize * rec.ntx as usize;
    if c >= chains || rec.iq.len() != 2 * ntone * chains {
        return None;
    }
    Some(
        (0..ntone)
            .map(|t| {
                let i = 2 * (c * ntone + t);
                (rec.iq[i + 1] as f64, rec.iq[i] as f64)
            })
            .collect(),
    )
}

fn product(rec: &csiq::CsiRecord) -> Option<(f64, f64)> {
    let a = chain(rec, 0)?;
    let b = chain(rec, 1)?;
    let n = a.len() as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for ((ar, ai), (br, bi)) in a.iter().zip(&b) {
        // a * conj(b)
        re += ar * br + ai * bi;
        im += ai * br - ar * bi;
    }
    Some((re / n, im / n))
}

fn measured(v: i16) -> Option<f64> {
    (v != 0 && v != -127).then_some(v as f64)
}

/// The resampling rate of `profile`: one over the median gap of the link's
/// sorted times over the whole unit (Q68), as `profile` takes
/// `np.median(np.diff(t))` of the series it is given.
fn link_fs(times: &[i64]) -> f64 {
    let mut t: Vec<i64> = times.to_vec();
    t.sort_unstable();
    let mut gaps: Vec<f64> = t.windows(2).map(|w| (w[1] - w[0]) as f64 / 1e9).collect();
    if gaps.is_empty() {
        return DEFAULT_FS_HZ;
    }
    let m = np::median(&mut gaps);
    if m > 0.0 {
        1.0 / m
    } else {
        DEFAULT_FS_HZ
    }
}

/// `np.hanning(m)`.
fn hanning(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (m - 1) as f64).cos())
        .collect()
}

/// `csi.motion.doppler_fraction` on a complex series. Parseval gives the total;
/// only the DFT bins inside the notch are computed.
fn doppler_fraction(x: &[(f64, f64)], fs: f64) -> Option<f64> {
    let n = x.len();
    if n < 8 || x.iter().any(|(a, b)| !a.is_finite() || !b.is_finite()) {
        return None;
    }
    let w = hanning(n);
    let xw: Vec<(f64, f64)> = x.iter().zip(&w).map(|((a, b), v)| (a * v, b * v)).collect();
    let total = n as f64 * xw.iter().map(|(a, b)| a * a + b * b).sum::<f64>();
    if total <= 0.0 {
        return None;
    }
    // `np.fft.fftfreq(n, 1/fs)`: k·val for k < ceil(n/2), (k − n)·val above.
    let val = 1.0 / (n as f64 * (1.0 / fs));
    let mut inside = 0.0;
    for k in 0..n {
        let signed = if k < n.div_ceil(2) {
            k as f64
        } else {
            k as f64 - n as f64
        };
        if (signed * val).abs() > NOTCH_HZ {
            continue;
        }
        let (mut re, mut im) = (0.0, 0.0);
        for (j, (a, b)) in xw.iter().enumerate() {
            let ang = -2.0 * PI * (k * j % n) as f64 / n as f64;
            let (c, s) = (ang.cos(), ang.sin());
            re += a * c - b * s;
            im += a * s + b * c;
        }
        inside += re * re + im * im;
    }
    Some((total - inside) / total)
}

/// `csi.motion.profile` for the frames of one window: `(ratio_mad_db, doppler_fraction)`.
fn profile(times_ns: &[i64], series: &[(f64, f64)], fs: f64) -> (Option<f64>, Option<f64>) {
    if times_ns.len() < PROFILE_MIN_FRAMES {
        return (None, None);
    }
    let t0 = times_ns[0];
    let t: Vec<f64> = times_ns.iter().map(|&v| (v - t0) as f64 / 1e9).collect();
    // `resample_uniform`: grid = arange(t[0], t[-1], 1/fs); idx = searchsorted(t, grid).
    let step = 1.0 / fs;
    let last = *t.last().unwrap();
    let count = ((last - t[0]) / step).ceil().max(0.0) as usize;
    let mut idx = Vec::with_capacity(count);
    for i in 0..count {
        let g = t[0] + i as f64 * step;
        let k = t.partition_point(|&v| v < g).min(t.len() - 1);
        idx.push(k);
    }
    if idx.is_empty() {
        return (None, None);
    }
    let u: Vec<(f64, f64)> = idx.iter().map(|&k| series[k]).collect();
    let mut amp_db: Vec<f64> = u
        .iter()
        .map(|(a, b)| 20.0 * (a * a + b * b).sqrt().max(1e-9).log10())
        .collect();
    let med = np::median(&mut amp_db.clone());
    let mut dev: Vec<f64> = amp_db.iter_mut().map(|v| (*v - med).abs()).collect();
    let mad = np::median(&mut dev);
    (Some(mad), doppler_fraction(&u, fs))
}

fn std1(v: &[f64]) -> Option<f64> {
    (v.len() > 1).then(|| np::std(v, 1))
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| np::mean(v))
}

/// One statistics row.
#[derive(Debug, Clone, Default)]
pub struct LinkRow {
    pub smac: String,
    pub ntone: u16,
    pub modulation: Option<String>,
    pub scope: &'static str,
    pub window_start_ns: i64,
    pub window_seconds: i64,
    pub n_frames: usize,
    pub n_ratio: usize,
    pub fs_hz: f64,
    pub rssi_mean: Option<f64>,
    pub rssi_sd: Option<f64>,
    pub dab_mean: Option<f64>,
    pub dab_sd: Option<f64>,
    pub ratio_amp_sd_db: Option<f64>,
    pub ratio_amp_mad_db: Option<f64>,
    pub doppler_fraction: Option<f64>,
    // 2 s only.
    pub n_subwindows: Option<usize>,
    pub bands_mean: [Option<f64>; 2],
    pub bands_max: [Option<f64>; 2],
    pub n_steps: Option<usize>,
    pub n_swaps: Option<usize>,
    pub n_offsets: Option<usize>,
    pub dphi_mean: Option<f64>,
    pub damp_mean: Option<f64>,
    pub c2_mean: Option<f64>,
}

/// One periodogram row.
#[derive(Debug, Clone)]
pub struct SpectrumRow {
    pub smac: String,
    pub ntone: u16,
    pub modulation: Option<String>,
    pub scope: &'static str,
    pub window_start_ns: i64,
    pub window_seconds: i64,
    pub n_frames: usize,
    pub df_hz: f64,
    pub phase_power: Vec<f64>,
    pub amp_power: Vec<f64>,
}

/// Everything 2b computes for one unit.
#[derive(Debug, Default)]
pub struct LinkStats {
    pub rows: BTreeMap<i64, Vec<LinkRow>>,
    pub spectra: BTreeMap<i64, Vec<SpectrumRow>>,
}

type LinkKey = (String, u16, Option<String>);

/// Prepare every frame of every link, in container order (the delivery order
/// the orientation state needs, Q69: one state per link).
fn prepare(rows: &[Row], features: &[Frame]) -> BTreeMap<LinkKey, Vec<LinkFrame>> {
    let mut out: BTreeMap<LinkKey, Vec<LinkFrame>> = BTreeMap::new();
    let mut orient: BTreeMap<LinkKey, Orientation> = BTreeMap::new();
    let mut prev: BTreeMap<LinkKey, (f64, f64)> = BTreeMap::new();
    for (row, fr) in rows.iter().zip(features) {
        if row.t_ns == 0 {
            continue;
        }
        let rec = &row.rec;
        let key: LinkKey = (
            frame::mac_string(&rec.src_mac),
            rec.ntone,
            rec.phy.map(|p| frame::modulation_label(p.modulation)),
        );
        let nrx = rec.nrx as usize;
        let rssi = &rec.rssi[..rec.rssi.len().min(nrx)];
        let a = rssi.first().copied().and_then(measured);
        let b = rssi.get(1).copied().and_then(measured);
        let (mut corrected, mut swapped, mut offset, mut step) = (None, false, false, None);
        if let (Some(ph), Some(am)) = (fr.phase_scalar, fr.amp_scalar) {
            let st = orient.entry(key.clone()).or_default();
            (swapped, offset) = st.step(ph, am);
            let (pc, ac) = st.corrected(ph, am);
            corrected = Some((pc, ac));
            if let Some((p0, a0)) = prev.insert(key.clone(), (pc, ac)) {
                step = Some((np::wrap(pc - p0).abs(), (ac - a0).abs()));
            }
        }
        out.entry(key).or_default().push(LinkFrame {
            t_ns: row.t_ns,
            sounding: matches!(rec.sensing.map(|s| s.kind), Some(3) | Some(4)),
            rssi: rssi_measured(rssi).map(f64::from),
            dab: a.zip(b).map(|(a, b)| a - b),
            amp: fr.amp_scalar,
            corrected,
            swapped,
            offset,
            step,
            product: product(rec),
        });
    }
    out
}

fn window_row(
    key: &LinkKey,
    scope: &'static str,
    w: i64,
    start_ns: i64,
    frames: &[&LinkFrame],
    fs: f64,
) -> LinkRow {
    let rssi: Vec<f64> = frames.iter().filter_map(|f| f.rssi).collect();
    let dab: Vec<f64> = frames.iter().filter_map(|f| f.dab).collect();
    let amp: Vec<f64> = frames.iter().filter_map(|f| f.amp).collect();
    let with_product: Vec<&&LinkFrame> = frames.iter().filter(|f| f.product.is_some()).collect();
    let (mad, dop) = profile(
        &with_product.iter().map(|f| f.t_ns).collect::<Vec<_>>(),
        &with_product
            .iter()
            .map(|f| f.product.unwrap())
            .collect::<Vec<_>>(),
        fs,
    );
    let mut row = LinkRow {
        smac: key.0.clone(),
        ntone: key.1,
        modulation: key.2.clone(),
        scope,
        window_start_ns: start_ns,
        window_seconds: w,
        n_frames: frames.len(),
        n_ratio: with_product.len(),
        fs_hz: fs,
        rssi_mean: mean(&rssi),
        rssi_sd: std1(&rssi),
        dab_mean: mean(&dab),
        dab_sd: std1(&dab),
        ratio_amp_sd_db: (amp.len() >= PROFILE_MIN_FRAMES)
            .then(|| std1(&amp))
            .flatten(),
        ratio_amp_mad_db: mad,
        doppler_fraction: dop,
        ..LinkRow::default()
    };
    if w == 2 {
        // The old band columns: 0.25 s UTC sub-windows of the corrected phase.
        let mut subs: BTreeMap<i64, (Vec<i64>, Vec<f64>)> = BTreeMap::new();
        for f in frames {
            if let Some((pc, _)) = f.corrected {
                let e = subs.entry(f.t_ns.div_euclid(SUB_NS)).or_default();
                e.0.push(f.t_ns);
                e.1.push(pc);
            }
        }
        let mut powers: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for (t, p) in subs.values() {
            if let Some(bp) = band_power(t, p) {
                powers[0].push(bp[0]);
                powers[1].push(bp[1]);
            }
        }
        let enough = frames.len() >= BAND_MIN_FRAMES && !powers[0].is_empty();
        row.n_subwindows = Some(powers[0].len());
        for (b, p) in powers.iter().enumerate() {
            row.bands_mean[b] = enough.then(|| np::mean(p));
            row.bands_max[b] = enough.then(|| np::max(p));
        }
        let steps: Vec<(f64, f64)> = frames.iter().filter_map(|f| f.step).collect();
        let phases: Vec<f64> = frames
            .iter()
            .filter_map(|f| f.corrected.map(|c| c.0))
            .collect();
        row.n_steps = Some(steps.len());
        row.n_swaps = Some(
            frames
                .iter()
                .filter(|f| f.step.is_some() && f.swapped)
                .count(),
        );
        row.n_offsets = Some(
            frames
                .iter()
                .filter(|f| f.step.is_some() && f.offset)
                .count(),
        );
        row.dphi_mean = mean(&steps.iter().map(|s| s.0).collect::<Vec<_>>());
        row.damp_mean = mean(&steps.iter().map(|s| s.1).collect::<Vec<_>>());
        row.c2_mean = mean(&phases.iter().map(|p| (2.0 * p).cos()).collect::<Vec<_>>());
    }
    row
}

fn window_spectrum(
    key: &LinkKey,
    scope: &'static str,
    w: i64,
    start_ns: i64,
    frames: &[&LinkFrame],
) -> Option<SpectrumRow> {
    let pts: Vec<(i64, f64, f64)> = frames
        .iter()
        .filter_map(|f| f.corrected.map(|(p, a)| (f.t_ns, p, a)))
        .collect();
    if pts.len() < SPECTRUM_MIN_FRAMES {
        return None;
    }
    let t: Vec<f64> = pts.iter().map(|p| (p.0 - start_ns) as f64 / 1e9).collect();
    let phase = detrend(
        &t,
        &np::unwrap(&pts.iter().map(|p| p.1).collect::<Vec<_>>()),
    )?;
    let amp = detrend(&t, &pts.iter().map(|p| p.2).collect::<Vec<_>>())?;
    let df = 1.0 / w as f64;
    let [phase_power, amp_power] = periodogram(&t, [&phase, &amp], df, pts.len() / 2);
    Some(SpectrumRow {
        smac: key.0.clone(),
        ntone: key.1,
        modulation: key.2.clone(),
        scope,
        window_start_ns: start_ns,
        window_seconds: w,
        n_frames: pts.len(),
        df_hz: df,
        phase_power,
        amp_power,
    })
}

/// The 2b statistics of one unit: every link, both scopes, the 2 s and 30 s grains.
pub fn link_stats(rows: &[Row], features: &[Frame]) -> LinkStats {
    let mut out = LinkStats::default();
    for (key, frames) in prepare(rows, features) {
        let fs = link_fs(&frames.iter().map(|f| f.t_ns).collect::<Vec<_>>());
        for &w in &GRAINS_2B {
            let w_ns = w * 1_000_000_000;
            let mut windows: BTreeMap<i64, Vec<&LinkFrame>> = BTreeMap::new();
            for f in &frames {
                windows.entry(f.t_ns.div_euclid(w_ns)).or_default().push(f);
            }
            for (k, mut all) in windows {
                // Time order inside the window; the state already ran in delivery order.
                all.sort_by_key(|f| f.t_ns);
                let start = k * w_ns;
                let sounding: Vec<&LinkFrame> =
                    all.iter().copied().filter(|f| f.sounding).collect();
                for (scope, sel) in [("all", &all), ("sounding", &sounding)] {
                    if sel.len() < 2 {
                        continue;
                    }
                    out.rows
                        .entry(w)
                        .or_default()
                        .push(window_row(&key, scope, w, start, sel, fs));
                    if let Some(s) = window_spectrum(&key, scope, w, start, sel) {
                        out.spectra.entry(w).or_default().push(s);
                    }
                }
            }
        }
    }
    out
}

// ── Parquet ─────────────────────────────────────────────────────────────────

const NS_PER_DAY: i64 = 86_400_000_000_000;

fn key_fields() -> Vec<Field> {
    vec![
        Field::new("dt", DataType::Date32, false),
        Field::new("host", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, false),
        Field::new("segment_index", DataType::Int32, true),
        Field::new("segment_key", DataType::Int32, false),
        Field::new("smac", DataType::Utf8, false),
        Field::new("ntone", DataType::Int32, false),
        Field::new("modulation", DataType::Utf8, true),
        Field::new("scope", DataType::Utf8, false),
        Field::new(
            "window_start",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("window_seconds", DataType::Float64, false),
    ]
}

/// Columns of `csi_link_<w>s` after the key, in order: (name, 2 s only).
pub const STAT_COLUMNS: [(&str, bool); 24] = [
    ("n_frames", false),
    ("rate_hz", false),
    ("n_ratio", false),
    ("fs_hz", false),
    ("rssi_mean", false),
    ("rssi_sd", false),
    ("dab_mean", false),
    ("dab_sd", false),
    ("ratio_amp_sd_db", false),
    ("ratio_amp_mad_db", false),
    ("doppler_fraction", false),
    ("n_subwindows", true),
    ("doppler_pw_20_60_mean", true),
    ("doppler_pw_20_60_max", true),
    ("doppler_pw_5_20_mean", true),
    ("doppler_pw_5_20_max", true),
    ("n_steps", true),
    ("n_swaps", true),
    ("n_offsets", true),
    ("dphi_mean", true),
    ("damp_mean", true),
    ("c2_mean", true),
    ("session_age_s", false),
    ("reducer", false),
];

fn stat_type(name: &str) -> DataType {
    match name {
        "n_frames" | "n_ratio" | "n_subwindows" | "n_steps" | "n_swaps" | "n_offsets" => {
            DataType::Int64
        }
        "reducer" => DataType::Utf8,
        _ => DataType::Float64,
    }
}

/// The Arrow schema of `csi_link_<w>s`.
pub fn stats_schema(w: i64) -> SchemaRef {
    let mut f = key_fields();
    for (name, two_only) in STAT_COLUMNS {
        if two_only && w != 2 {
            continue;
        }
        f.push(Field::new(name, stat_type(name), true));
    }
    Arc::new(Schema::new(f))
}

/// The Arrow schema of `csi_link_spectrum_<w>s`.
pub fn spectrum_schema() -> SchemaRef {
    let mut f = key_fields();
    let list = || DataType::List(Arc::new(Field::new("item", DataType::Float32, true)));
    f.push(Field::new("n_frames", DataType::Int64, false));
    f.push(Field::new("df_hz", DataType::Float64, false));
    f.push(Field::new("n_bins", DataType::Int64, false));
    f.push(Field::new("phase_power", list(), false));
    f.push(Field::new("amp_power", list(), false));
    f.push(Field::new("session_age_s", DataType::Float64, false));
    f.push(Field::new("reducer", DataType::Utf8, false));
    Arc::new(Schema::new(f))
}

struct Keys {
    dt: Vec<i32>,
    smac: Vec<String>,
    ntone: Vec<i32>,
    modulation: Vec<Option<String>>,
    scope: Vec<&'static str>,
    start: Vec<i64>,
    w: Vec<f64>,
}

impl Keys {
    fn arrays(self, u: &LinkUnit) -> (Vec<ArrayRef>, Vec<f64>) {
        let n = self.dt.len();
        let age = self
            .start
            .iter()
            .map(|s| (s - u.session_start_ns) as f64 / 1e9)
            .collect();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Date32Array::from(self.dt)),
            Arc::new(StringArray::from(vec![u.host.as_str(); n])),
            Arc::new(StringArray::from(vec![u.session_id.as_str(); n])),
            Arc::new(Int32Array::from(vec![u.segment_index; n])),
            Arc::new(Int32Array::from(vec![u.segment_key; n])),
            Arc::new(StringArray::from(self.smac)),
            Arc::new(Int32Array::from(self.ntone)),
            Arc::new(StringArray::from(self.modulation)),
            Arc::new(StringArray::from(self.scope)),
            Arc::new(
                TimestampMicrosecondArray::from(
                    self.start.iter().map(|s| s / 1_000).collect::<Vec<_>>(),
                )
                .with_timezone("UTC"),
            ),
            Arc::new(Float64Array::from(self.w)),
        ];
        (cols, age)
    }
}

fn keys<'a>(
    it: impl Iterator<Item = (&'a String, u16, &'a Option<String>, &'static str, i64, i64)>,
) -> Keys {
    let mut k = Keys {
        dt: vec![],
        smac: vec![],
        ntone: vec![],
        modulation: vec![],
        scope: vec![],
        start: vec![],
        w: vec![],
    };
    for (smac, ntone, modulation, scope, start, w) in it {
        k.dt.push(start.div_euclid(NS_PER_DAY) as i32);
        k.smac.push(smac.clone());
        k.ntone.push(ntone as i32);
        k.modulation.push(modulation.clone());
        k.scope.push(scope);
        k.start.push(start);
        k.w.push(w as f64);
    }
    k
}

fn props() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(
            ZstdLevel::try_new(9).expect("valid level"),
        ))
        .build()
}

fn write(path: &Path, schema: SchemaRef, cols: Vec<ArrayRef>) -> Result<(), String> {
    let batch = RecordBatch::try_new(schema.clone(), cols)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = ArrowWriter::try_new(file, schema, Some(props())).map_err(|e| e.to_string())?;
    w.write(&batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write `csi_link_<w>s.parquet` and `csi_link_spectrum_<w>s.parquet` per 2b grain.
/// Returns `(table, path, rows)` for every file written.
pub fn write_link_files(
    stats: &LinkStats,
    u: &LinkUnit,
    out_dir: &Path,
) -> Result<Vec<(String, PathBuf, usize)>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let mut written = Vec::new();
    for &w in &GRAINS_2B {
        let rows: &[LinkRow] = stats.rows.get(&w).map(Vec::as_slice).unwrap_or(&[]);
        let k = keys(rows.iter().map(|r| {
            (
                &r.smac,
                r.ntone,
                &r.modulation,
                r.scope,
                r.window_start_ns,
                r.window_seconds,
            )
        }));
        let (mut cols, age) = k.arrays(u);
        let f = |g: fn(&LinkRow) -> Option<f64>| -> ArrayRef {
            Arc::new(rows.iter().map(g).collect::<Float64Array>())
        };
        let i = |g: fn(&LinkRow) -> Option<i64>| -> ArrayRef {
            Arc::new(rows.iter().map(g).collect::<Int64Array>())
        };
        cols.push(i(|r| Some(r.n_frames as i64)));
        cols.push(f(|r| Some(r.n_frames as f64 / r.window_seconds as f64)));
        cols.push(i(|r| Some(r.n_ratio as i64)));
        cols.push(f(|r| Some(r.fs_hz)));
        cols.push(f(|r| r.rssi_mean));
        cols.push(f(|r| r.rssi_sd));
        cols.push(f(|r| r.dab_mean));
        cols.push(f(|r| r.dab_sd));
        cols.push(f(|r| r.ratio_amp_sd_db));
        cols.push(f(|r| r.ratio_amp_mad_db));
        cols.push(f(|r| r.doppler_fraction));
        if w == 2 {
            cols.push(i(|r| r.n_subwindows.map(|v| v as i64)));
            cols.push(f(|r| r.bands_mean[0]));
            cols.push(f(|r| r.bands_max[0]));
            cols.push(f(|r| r.bands_mean[1]));
            cols.push(f(|r| r.bands_max[1]));
            cols.push(i(|r| r.n_steps.map(|v| v as i64)));
            cols.push(i(|r| r.n_swaps.map(|v| v as i64)));
            cols.push(i(|r| r.n_offsets.map(|v| v as i64)));
            cols.push(f(|r| r.dphi_mean));
            cols.push(f(|r| r.damp_mean));
            cols.push(f(|r| r.c2_mean));
        }
        cols.push(Arc::new(Float64Array::from(age)));
        cols.push(Arc::new(StringArray::from(vec![
            u.reducer.as_str();
            rows.len()
        ])));
        let path = out_dir.join(format!("csi_link_{w}s.parquet"));
        write(&path, stats_schema(w), cols)?;
        written.push((format!("csi_link_{w}s"), path, rows.len()));

        let spectra: &[SpectrumRow] = stats.spectra.get(&w).map(Vec::as_slice).unwrap_or(&[]);
        let k = keys(spectra.iter().map(|r| {
            (
                &r.smac,
                r.ntone,
                &r.modulation,
                r.scope,
                r.window_start_ns,
                r.window_seconds,
            )
        }));
        let (mut cols, age) = k.arrays(u);
        let mut phase = ListBuilder::new(Float32Builder::new());
        let mut amp = ListBuilder::new(Float32Builder::new());
        for s in spectra {
            phase
                .values()
                .append_slice(&s.phase_power.iter().map(|v| *v as f32).collect::<Vec<_>>());
            phase.append(true);
            amp.values()
                .append_slice(&s.amp_power.iter().map(|v| *v as f32).collect::<Vec<_>>());
            amp.append(true);
        }
        cols.push(Arc::new(
            spectra
                .iter()
                .map(|s| Some(s.n_frames as i64))
                .collect::<Int64Array>(),
        ));
        cols.push(Arc::new(
            spectra
                .iter()
                .map(|s| Some(s.df_hz))
                .collect::<Float64Array>(),
        ));
        cols.push(Arc::new(
            spectra
                .iter()
                .map(|s| Some(s.phase_power.len() as i64))
                .collect::<Int64Array>(),
        ));
        cols.push(Arc::new(phase.finish()));
        cols.push(Arc::new(amp.finish()));
        cols.push(Arc::new(Float64Array::from(age)));
        cols.push(Arc::new(StringArray::from(vec![
            u.reducer.as_str();
            spectra.len()
        ])));
        let path = out_dir.join(format!("csi_link_spectrum_{w}s.parquet"));
        write(&path, spectrum_schema(), cols)?;
        written.push((format!("csi_link_spectrum_{w}s"), path, spectra.len()));
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::lombscargle;

    #[test]
    fn doppler_fraction_matches_numpy_on_a_constant_and_is_near_one_on_a_fast_tone() {
        // `csi.motion.doppler_fraction(np.ones(200, complex), 100.0)`: the
        // symmetric `np.hanning` leaks 4.6e-6 of a constant past the notch.
        // Total minus the notch bins cancels, so agreement is relative 1e-8.
        let c = vec![(1.0, 0.0); 200];
        let got = doppler_fraction(&c, 100.0).unwrap();
        let want = 4.637851490971891e-06;
        assert!((got - want).abs() < 1e-8 * want, "{got}");
        let tone: Vec<(f64, f64)> = (0..200)
            .map(|i| {
                let a = 2.0 * PI * 20.0 * i as f64 / 100.0;
                (a.cos(), a.sin())
            })
            .collect();
        assert!(doppler_fraction(&tone, 100.0).unwrap() > 0.99);
    }

    fn uneven(n: usize, rate: f64) -> Vec<f64> {
        // Deterministic jitter of up to ±30 % of the step.
        (0..n)
            .map(|i| (i as f64 + 0.3 * ((i as f64 * 0.7).sin())) / rate)
            .collect()
    }

    fn signal(t: &[f64], hz: f64) -> Vec<f64> {
        t.iter()
            .map(|&s| (2.0 * PI * hz * s).sin() + 0.2 * (2.0 * PI * 3.0 * s).cos())
            .collect()
    }

    #[test]
    fn the_recurrence_equals_the_direct_periodogram() {
        for &(n, rate, w) in &[
            (30usize, 250.0, 2.0),
            (500, 250.0, 2.0),
            (7_500, 250.0, 30.0),
        ] {
            let t = uneven(n, rate);
            let y = detrend(&t, &signal(&t, 30.0)).unwrap();
            let df = 1.0 / w;
            let bins = n / 2;
            let [fast] = periodogram(&t, [&y], df, bins);
            let omega: Vec<f64> = (1..=bins).map(|k| 2.0 * PI * df * k as f64).collect();
            let direct: Vec<f64> = lombscargle(&t, &y, &omega)
                .iter()
                .map(|p| p / n as f64)
                .collect();
            let scale = direct.iter().cloned().fold(0.0, f64::max);
            for (k, (a, b)) in fast.iter().zip(&direct).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-9 * scale,
                    "n={n} bin {k}: {a} vs {b} (scale {scale})"
                );
            }
        }
    }

    #[test]
    fn a_thirty_hertz_tone_peaks_at_bin_thirty_times_the_window() {
        for &w in &[2.0f64, 30.0] {
            let t = uneven((250.0 * w) as usize, 250.0);
            let y = detrend(&t, &signal(&t, 30.0)).unwrap();
            let [p] = periodogram(&t, [&y], 1.0 / w, t.len() / 2);
            let peak = p
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(peak + 1, (30.0 * w) as usize, "window {w} s");
        }
    }
}
