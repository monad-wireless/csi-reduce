# Changelog

## reducer version 3, IP-185 slice 2c (2026-12-14)

- `share.rs`: the incoherent share of `csi/scattered.py` (`similarity`,
  `dominant`, `align`, `incoherent_share`, `scattered_power`), float32 where
  numpy is float32 before the state cut; 52-tone edge drop kept.
- `links.rs`: a 5 s grain; the share columns at 5 s and 30 s; one chain count
  per link (the most common over the unit); `STAT_COLUMNS` as one table of
  name, grains and getter for the schema and the data.
- The share runs in its own pass: `frames::read_parts` rebuilds a unit's
  records from its `csi_frames` parts, `frames::share_pass` and Python
  `share_unit` write the 5 s and 30 s tables with the share. `decode_unit`
  leaves the share NULL.
- `fixtures::wide_tone_record`; `examples/time_unit_pass.rs` times a 52-tone
  and a 996-tone unit.

## reducer version 3, IP-185 slice 2b (2026-12-14)

- `links.rs`: the per-link statistics of `csi_link_2s` and `csi_link_30s`
  (every transmitter, scopes `all` and `sounding`, UTC windows) and the two
  periodograms (ratio phase and amplitude) by a Lomb-Scargle recurrence on the
  uniform `k / W` grid. `decode_unit` writes them when the unit argument names
  `host` and `session_start_ns`.
- `fixtures::tone_record` and a 64 s tone unit in `write_fixtures`; the
  earlier fixtures are byte-identical.
- `examples/time_periodogram.rs`, `examples/time_unit_pass.rs`.
- `reduce.rs`: `Orientation`, `lombscargle` and `band_power` are
  `pub(crate)`; no value changes.

## reducer version 3, IP-185 slice 2a (2026-12-13)

- `RowReducer` (`reduce.rs`): the per-record loop of `reduce_segment` as a
  push API, with the IP-185 rules: `rssi` is the largest chain that measured
  (0 and -127 left out), and no warm-up drop. `reduce_segment` is unchanged.
- `rows.rs`: frame features per 10 s UTC window instead of per 4,096 records;
  `reduce_rows` feeds the rows in container order.
- `frames::unit_pass` and Python `decode_unit`: one parse writes the frames
  parts and reduces the same rows. Packet batches carry an `ordinal` buffer.
- `lib.rs` names the existing parity test, `tests/lake/test_native_reducer.py`.

## frames version 1 (2026-12-13, monad-knowledge IP-185 slice 1)

- New `frames_unit(path, kind, unit, out_dir)`: every record of one capture
  unit, verbatim, as Parquet parts (one per UTC day, sorted by `t_ns` then
  ordinal, row groups of 16,384, zstd 9, a Bloom filter on `smac`). Returns a
  manifest of the parts and of the unit's links. `frames_version()` names the
  row format. Rust: `csi_reduce::frames`.
- `source::Records::open_keeping_header`: a `capture.raw` record keeps its
  driver header. Used by `frames_unit` only; `reduce_segment` opens as before.
- `csi_reduce::fixtures` and `examples/write_fixtures.rs` write small synthetic
  units with every special record shape (zero timestamp, sensing label,
  node-state tick, four chains, RSSI 0, all-zero I/Q, driver header).
- `csiq` pinned to csid `f252ba0c` (0.10.0), which reads the sensing label.
  The reader diff (635ec86..f252ba0c) adds the label and changes comments; no
  field `reduce_segment` reads changes, and the four synthetic reducer tests
  pass at the new pin.
- `REDUCER_VERSION` 2 -> 3 (IP-185 Q13a). A reader change is a deliberate bump,
  and the bump makes the running decoder (`reducer = "native-2"`) refuse this
  build at its preflight if it is ever installed at `/opt/csi-reduce/current`.
  Install it beside the current build until the IP-185 switch.
- New dependencies: `arrow-array`, `arrow-schema`, `parquet` 60 (zstd only).
  `parquet` brings `zstd` 0.14 beside this crate's 0.13.

## reducer version 2 (2026-10-31)

- `motion` gains four injector-scoped columns: the inter-antenna coherence
  across tones of chains 0 and 1, as the 2-s mean and SD
  (`inj_coh_amp_mean/_sd`: Pearson of the two chains' dB amplitudes;
  `inj_coh_cplx_mean/_sd`: |Σ a·conj(b)| / √(Σ|a|²·Σ|b|²)). Ports
  `ingest._coherence`. Symmetric in the chains and magnitude-only, so the
  orientation events do not move them.
- `motion` also gains each chain's RSSI spread and distinct whole-dB levels
  (`inj_rssi_a_sd`, `inj_rssi_b_sd`, `inj_lv_a`, `inj_lv_b`), frames whose
  chain reports -127 left out. `inj_rssi_sd` stays the stronger chain.
- No existing value changes; the bump re-reduces the archive because the
  reducer id is in the feature spec.
- Parity on a real injector segment (monad05, 30 Oct, 901 rows): the eight new
  columns agree with the Python reference to ≤ 3e-14 relative (the RSSI ones
  exactly). One 2-s window differs in pre-existing columns, at the documented
  orientation-tie limit (161 vs 159 swaps in that window).

## 0.1.0 — reducer version 1

- First port of `monad_knowledge.lake.ingest.decode_segment` at reduction
  schema 7: packets (column batches), blocks, motion, census, window index,
  the half-band tone-swap guard and the orientation correction.
- `.csiq`, `.csiq.zst` and `capture.raw` input; a cut container keeps its
  prefix and reports `TruncatedCapture: ...`.
- PyO3 module `csi_reduce` (abi3, Python ≥ 3.10); CI wheels for linux
  x86_64/aarch64 (manylinux_2_28) and macOS arm64.
