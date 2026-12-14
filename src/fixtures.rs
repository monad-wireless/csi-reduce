//! Small synthetic capture units for tests (IP-185 Q60).
//!
//! One builder serves the Rust tests of this crate and the generator
//! `examples/write_fixtures.rs`, which writes the containers monad-knowledge
//! checks into `tests/lake/fixtures/`. Each unit holds the record shapes the
//! frames table must keep exactly:
//!
//! | ordinal | shape |
//! |---|---|
//! | 0 | `t_ns = 0` (a record the kernel did not stamp) |
//! | 1..  | a 52-tone, 2-chain injector stream at 250 frames/s |
//! | every 50th | a node-state tick (all five TLVs) |
//! | 7 | a `SENSING` label (TLV 0x30) |
//! | 9 | a 4-chain record (nrx 4) |
//! | 11 | an RSSI of 0 on chain B |
//! | 13 | an all-zero I/Q payload |
//! | every record | a 272-byte driver header |
//!
//! The stream starts 1 s before a UTC midnight, so a unit of more than 250
//! records spans two `dt` partitions.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use csiq::record::{Modulation, NodeState, PhyLabel, SensingLabel, Width};
use csiq::{CsiRecord, Writer};

/// 2026-12-13T23:59:59Z in nanoseconds.
pub const START_NS: u64 = 1_797_206_399_000_000_000;

/// Frame spacing of the synthetic injector: 4 ms (250 frames/s).
pub const STEP_NS: u64 = 4_000_000;

/// The transmitter of every fixture record: a fleet injector.
pub const INJECTOR: [u8; 6] = [0x02, 0x6d, 0x6f, 0x6e, 0x01, 0x01];

/// Record `i` of the fixture stream.
pub fn record(i: u64) -> CsiRecord {
    let ntone = 52usize;
    let nrx: u8 = if i == 9 { 4 } else { 2 };
    let mut iq = Vec::with_capacity(2 * nrx as usize * ntone);
    for chain in 0..nrx as usize {
        for tone in 0..ntone {
            let phase = 0.01 * tone as f64 + 0.3 * chain as f64 + 0.001 * i as f64;
            let amp = 300.0 + 20.0 * chain as f64 + tone as f64;
            iq.push((amp * phase.sin()) as i16); // imaginary first
            iq.push((amp * phase.cos()) as i16); // then real
        }
    }
    if i == 13 {
        iq.iter_mut().for_each(|v| *v = 0);
    }
    let mut rssi = vec![-48i16; nrx as usize];
    if nrx > 1 {
        rssi[1] = if i == 11 { 0 } else { -51 };
    }
    let node = if i % 50 == 0 {
        NodeState {
            temp_mc: Some(51_250),
            throttle_flags: Some(0),
            spool_free_bytes: Some(20_000_000_000),
            load_m: Some(830),
            nic_temp_c: Some(47),
        }
    } else {
        NodeState::default()
    };
    let sensing = (i == 7).then_some(SensingLabel {
        kind: 3,
        setup_id: 1,
        instance_id: 42,
        offset_us: -120,
        peer_tx_unix_ns: START_NS + 7 * STEP_NS - 120_000,
    });
    CsiRecord {
        ftm: (i as u32).wrapping_mul(1_280_000),
        us: i as u32 * 4000,
        unix_ts_ns: if i == 0 { 0 } else { START_NS + i * STEP_NS },
        rnf: 0x4100,
        phy: Some(PhyLabel {
            modulation: Modulation::LegacyOfdm,
            mcs: 0,
            nss: 1,
        }),
        bw_antsel: csiq::raw::decode_bw_antsel(0x4100),
        mono_us: Some(i * 4000),
        vendor_hdr: Some((0..272u32).map(|b| ((b + i as u32) % 251) as u8).collect()),
        node,
        sensing,
        seq: (i % 256) as u8,
        nrx,
        ntx: 1,
        ntone: ntone as u16,
        rssi,
        src_mac: INJECTOR,
        channel: 48,
        width: Width::Ht20,
        iq,
    }
}

/// Frequency of the walker-like tone in [tone_record] (Hz).
pub const TONE_HZ: f64 = 30.0;

/// Record `i` of the tone stream (IP-185 Q47): a 2-chain, 52-tone injector at
/// 250 frames/s from [START_NS] + 1 s (a UTC midnight), every record timed,
/// chain 0's phase carrying `0.8 sin(2π·30 Hz·t)`, chain 1 steady, both chains
/// at -50 dBm. The two-chain ratio phase is that sine, so its periodogram
/// peaks at 30 Hz.
pub fn tone_record(i: u64) -> CsiRecord {
    let ntone = 52usize;
    let t = i as f64 * STEP_NS as f64 / 1e9;
    let mut iq = Vec::with_capacity(2 * 2 * ntone);
    for chain in 0..2 {
        for tone in 0..ntone {
            let phase = if chain == 0 {
                0.8 * (2.0 * std::f64::consts::PI * TONE_HZ * t).sin() + 0.01 * tone as f64
            } else {
                0.01 * tone as f64
            };
            let amp = 600.0 + 40.0 * chain as f64 + tone as f64;
            iq.push((amp * phase.sin()) as i16); // imaginary first
            iq.push((amp * phase.cos()) as i16); // then real
        }
    }
    CsiRecord {
        ftm: (i as u32).wrapping_mul(1_280_000),
        us: i as u32 * 4000,
        unix_ts_ns: START_NS + 1_000_000_000 + i * STEP_NS,
        rnf: 0x4100,
        phy: Some(PhyLabel {
            modulation: Modulation::LegacyOfdm,
            mcs: 0,
            nss: 1,
        }),
        bw_antsel: csiq::raw::decode_bw_antsel(0x4100),
        mono_us: Some(i * 4000),
        vendor_hdr: None,
        node: NodeState::default(),
        sensing: None,
        seq: (i % 256) as u8,
        nrx: 2,
        ntx: 1,
        ntone: ntone as u16,
        rssi: vec![-50, -50],
        src_mac: INJECTOR,
        channel: 48,
        width: Width::Ht20,
        iq,
    }
}

/// Record `i` of a wide tone stream for timing: `ntone` tones, 2 chains, HE,
/// one record every `step_ns`, the 30 Hz tone on chain 0 and a small
/// per-frame scatter so the share has something to measure.
pub fn wide_tone_record(i: u64, ntone: u16, step_ns: u64) -> CsiRecord {
    let n = ntone as usize;
    let t = i as f64 * step_ns as f64 / 1e9;
    let mut iq = Vec::with_capacity(4 * n);
    for chain in 0..2 {
        for tone in 0..n {
            let jitter = 0.05 * ((i as f64 * 1.3 + tone as f64 * 0.7).sin());
            let phase = 0.003 * tone as f64
                + if chain == 0 {
                    0.8 * (2.0 * std::f64::consts::PI * TONE_HZ * t).sin()
                } else {
                    0.0
                }
                + jitter;
            let amp = 600.0 + 40.0 * chain as f64 + 50.0 * (tone as f64 * 0.05).sin();
            iq.push((amp * phase.sin()) as i16);
            iq.push((amp * phase.cos()) as i16);
        }
    }
    let mut r = tone_record(i);
    r.unix_ts_ns = START_NS + 1_000_000_000 + i * step_ns;
    r.ntone = ntone;
    r.phy = Some(PhyLabel {
        modulation: Modulation::He,
        mcs: 0,
        nss: 1,
    });
    r.iq = iq;
    r
}

/// Write [wide_tone_record] `0..n` as a zstd CSIQ container at `path`.
pub fn write_wide_container(path: &Path, n: u64, ntone: u16, step_ns: u64) -> std::io::Result<()> {
    write_records(
        path,
        (0..n).map(|i| wide_tone_record(i, ntone, step_ns)),
        true,
    )
}

/// Write records `0..n` as a CSIQ container at `path` (zstd when `zst`).
pub fn write_container(path: &Path, n: u64, zst: bool) -> std::io::Result<()> {
    write_records(path, (0..n).map(record), zst)
}

/// Write [tone_record] `0..n` as a CSIQ container at `path` (zstd when `zst`).
pub fn write_tone_container(path: &Path, n: u64, zst: bool) -> std::io::Result<()> {
    write_records(path, (0..n).map(tone_record), zst)
}

fn write_records(
    path: &Path,
    records: impl Iterator<Item = CsiRecord>,
    zst: bool,
) -> std::io::Result<()> {
    let mut buf = Vec::new();
    {
        let mut w = Writer::new(&mut buf, None).map_err(std::io::Error::other)?;
        for r in records {
            w.write_record(&r).map_err(std::io::Error::other)?;
        }
        w.finish().map_err(std::io::Error::other)?;
    }
    let bytes = if zst {
        zstd::encode_all(&buf[..], 3)?
    } else {
        buf
    };
    File::create(path)?.write_all(&bytes)
}
