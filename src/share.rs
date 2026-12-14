//! IP-185 slice 2c: the incoherent share of a link's window (`csi/scattered.py`).
//!
//! A port of `incoherent_share(h, h2, k, w, (w,))` as the window study called
//! it: `h` the window's frames of one link in time order except the last, `h2`
//! each one's next frame, the window one sub-block. Order of operations and the
//! float32 steps follow numpy where they decide WHICH frames are kept (the
//! state cut): `similarity` is float32 per chain (`np.ones(..., float32)` and
//! `out *= ...` in place), and the frames are normalised in complex64 before
//! the alignment. Everything after the cut is float64, as numpy promotes it.
//!
//! Frames are `[chain][tone]` complex values of ONE chain count.

/// `similarity`'s slope grid: `np.linspace(-0.3, 0.3, 301)`.
const SIM_SLOPES: usize = 301;
const SIM_HALF: f64 = 0.3;
/// `_SLOPES = np.linspace(-0.25, 0.25, 201)` of `align`.
const ALIGN_SLOPES: usize = 201;
const ALIGN_HALF: f64 = 0.25;
/// Medoid candidates of `dominant`.
const CANDIDATES: usize = 15;
/// A window needs this many frames before the share is tried (the study: `n >= 61`).
pub const SHARE_MIN_FRAMES: usize = 61;
/// And this many kept frames for a share (`good.sum() < 60` returns no share).
pub const SHARE_MIN_KEPT: usize = 60;

/// One frame: `[chain][tone]` as `(re, im)` in complex64 precision.
pub type FrameCsi = Vec<Vec<(f32, f32)>>;

/// The statistics of one window; `None` fields were not reached.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Share {
    /// Frames of the state that were kept (`n`).
    pub n_kept: usize,
    pub state_share: Option<f64>,
    pub noise_share: Option<f64>,
    pub swap_share: Option<f64>,
    pub share: Option<f64>,
}

/// `np.linspace(lo, hi, n)`.
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    crate::npcompat::linspace(lo, hi, n)
}

/// `exp(-1j * outer(k, slopes))` as flat `[tone · slope]` (re, im) planes,
/// with reusable accumulators.
struct Steer {
    re: Vec<f64>,
    im: Vec<f64>,
    slopes: Vec<f64>,
    ar: std::cell::RefCell<Vec<f64>>,
    ai: std::cell::RefCell<Vec<f64>>,
}

impl Steer {
    fn new(k: &[f64], half: f64, n: usize) -> Self {
        let slopes = linspace(-half, half, n);
        let mut re = Vec::with_capacity(k.len() * n);
        let mut im = Vec::with_capacity(k.len() * n);
        for &kt in k {
            re.extend(slopes.iter().map(|s| (-kt * s).cos()));
            im.extend(slopes.iter().map(|s| (-kt * s).sin()));
        }
        Steer {
            re,
            im,
            ar: std::cell::RefCell::new(vec![0.0; n]),
            ai: std::cell::RefCell::new(vec![0.0; n]),
            slopes,
        }
    }

    /// `|Σ_t z_t · steer[t][s]|` for every slope `s`, into `out`. The sum over
    /// tones runs in tone order for every slope; the slope loop has no bounds
    /// checks, so it vectorises.
    fn magnitudes(&self, z: &[(f64, f64)], out: &mut [f64]) {
        let n = self.slopes.len();
        let mut ar = self.ar.borrow_mut();
        let mut ai = self.ai.borrow_mut();
        ar.fill(0.0);
        ai.fill(0.0);
        for ((&(zr, zi), sr), si) in z
            .iter()
            .zip(self.re.chunks_exact(n))
            .zip(self.im.chunks_exact(n))
        {
            for (((a_r, a_i), &r), &i) in ar.iter_mut().zip(ai.iter_mut()).zip(sr).zip(si) {
                *a_r += zr * r - zi * i;
                *a_i += zr * i + zi * r;
            }
        }
        for ((o, &a), &b) in out.iter_mut().zip(ar.iter()).zip(ai.iter()) {
            *o = (a * a + b * b).sqrt();
        }
    }
}

/// `np.linalg.norm` of a complex64 vector: float32 sum of float32 squares.
fn norm32(x: &[(f32, f32)]) -> f32 {
    let sq: Vec<f32> = x.iter().map(|(a, b)| a * a + b * b).collect();
    crate::npcompat::sum(&sq).sqrt()
}

/// `similarity(h, ref, k)`: per frame, the product over chains of the
/// slope-maximised correlation with `reference`. float32, as numpy.
fn similarity(h: &[&FrameCsi], reference: &FrameCsi, steer: &Steer) -> Vec<f32> {
    let chains = reference.len();
    let ref_norm: Vec<f32> = reference.iter().map(|c| norm32(c)).collect();
    let mut mags = vec![0.0; steer.slopes.len()];
    h.iter()
        .map(|f| {
            let mut out: f32 = 1.0;
            for c in 0..chains {
                // complex64 product, then promoted for the complex128 matmul.
                let z: Vec<(f64, f64)> = f[c]
                    .iter()
                    .zip(&reference[c])
                    .map(|(&(a, b), &(r, i))| ((a * r + b * i) as f64, (b * r - a * i) as f64))
                    .collect();
                steer.magnitudes(&z, &mut mags);
                let s = mags.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let den: f32 = norm32(&f[c]) * ref_norm[c] + 1e-9f32;
                out = (out as f64 * (s / den as f64)) as f32;
            }
            out
        })
        .collect()
}

/// `np.median` of a float32 array: float32 result.
fn median32(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        // numpy's mean of the two middle values, in float32.
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// `dominant(h, k)`: `(similarity of every frame to the medoid, the medoid index)`.
fn dominant(h: &[&FrameCsi], steer: &Steer) -> (Vec<f32>, usize) {
    let n = h.len();
    let cand: Vec<usize> = linspace(0.0, (n - 1) as f64, CANDIDATES)
        .iter()
        .map(|v| *v as usize)
        .collect();
    let stride = (n / 60).max(1);
    let sub: Vec<&FrameCsi> = h.iter().step_by(stride).copied().collect();
    let mut best = (f32::NEG_INFINITY, cand[0]);
    for &i in &cand {
        let m = median32(&similarity(&sub, h[i], steer));
        // `np.argmax`: the first maximum.
        if m > best.0 {
            best = (m, i);
        }
    }
    (similarity(h, h[best.1], steer), best.1)
}

type C64 = (f64, f64);

fn cmul(a: C64, b: C64) -> C64 {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn conj(a: C64) -> C64 {
    (a.0, -a.1)
}

fn angle(a: C64) -> f64 {
    a.1.atan2(a.0)
}

fn expi(x: f64) -> C64 {
    (x.cos(), x.sin())
}

/// `align(h, k)`: unit-power frames aligned to the block mean; `(y, swap)`.
///
/// Index loops on purpose: they name numpy's axes (frame, chain, tone) one to one.
#[allow(clippy::needless_range_loop)]
fn align(h: &[FrameCsi], k: &[f64], steer: &Steer) -> (Vec<Vec<Vec<C64>>>, Vec<bool>) {
    let nf = h.len();
    let chains = h[0].len();
    let ntone = k.len();
    // Unit power per frame and chain, in complex64 (numpy keeps h complex64 here).
    let hn: Vec<Vec<Vec<C64>>> = h
        .iter()
        .map(|f| {
            f.iter()
                .map(|c| {
                    let sq: Vec<f32> = c.iter().map(|(a, b)| a * a + b * b).collect();
                    let mean = crate::npcompat::sum(&sq) / ntone as f32;
                    let d = (mean + 1e-12f32).sqrt();
                    c.iter()
                        .map(|&(a, b)| ((a / d) as f64, (b / d) as f64))
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut reference: Vec<Vec<C64>> = hn[nf / 2].clone();
    let mut swap = vec![false; nf];
    let mut y = hn.clone();
    let mut mags = vec![0.0; ALIGN_SLOPES];
    for _ in 0..2 {
        // Best slope per frame for each chain order; the swap wins by 2 %.
        let mut best_v = vec![0.0; nf];
        let mut best_j = vec![0usize; nf];
        let mut best_w = vec![false; nf];
        for order in 0..2 {
            for f in 0..nf {
                let mut total = vec![0.0; ALIGN_SLOPES];
                for c in 0..chains {
                    let src = if order == 0 { c } else { chains - 1 - c };
                    let z: Vec<C64> = (0..ntone)
                        .map(|t| cmul(hn[f][src][t], conj(reference[c][t])))
                        .collect();
                    steer.magnitudes(&z, &mut mags);
                    for (acc, m) in total.iter_mut().zip(&mags) {
                        *acc += m;
                    }
                }
                let mut j = 0;
                for s in 1..ALIGN_SLOPES {
                    if total[s] > total[j] {
                        j = s;
                    }
                }
                let v = total[j];
                if order == 0 {
                    best_v[f] = v;
                    best_j[f] = j;
                } else if v > best_v[f] * 1.02 {
                    best_v[f] = v;
                    best_j[f] = j;
                    best_w[f] = true;
                }
            }
        }
        swap = best_w;
        for f in 0..nf {
            let slope = steer.slopes[best_j[f]];
            for c in 0..chains {
                let src = if swap[f] { chains - 1 - c } else { c };
                for t in 0..ntone {
                    y[f][c][t] = cmul(hn[f][src][t], expi(-slope * k[t]));
                }
            }
            phase_to(&mut y[f], &reference);
            for _ in 0..2 {
                // Fine slope: weighted fit of the residual phase over tones.
                let (mut num, mut den) = (0.0, 0.0);
                for c in 0..chains {
                    let cc: Vec<C64> = (0..ntone)
                        .map(|t| cmul(y[f][c][t], conj(reference[c][t])))
                        .collect();
                    let w: Vec<f64> = cc.iter().map(|z| (z.0 * z.0 + z.1 * z.1).sqrt()).collect();
                    let wsum: f64 = w.iter().sum();
                    let wk: f64 = w.iter().zip(k).map(|(a, b)| a * b).sum();
                    let kbar = wk / (wsum + 1e-9);
                    for t in 0..ntone {
                        let kc = k[t] - kbar;
                        num += w[t] * kc * angle(cc[t]);
                        den += w[t] * kc * kc;
                    }
                }
                let sl = num / (den + 1e-9);
                for c in 0..chains {
                    for t in 0..ntone {
                        y[f][c][t] = cmul(y[f][c][t], expi(-sl * k[t]));
                    }
                }
                phase_to(&mut y[f], &reference);
            }
        }
        // ref = y.mean(0)
        for c in 0..chains {
            for t in 0..ntone {
                let (mut a, mut b) = (0.0, 0.0);
                for yf in &y {
                    a += yf[c][t].0;
                    b += yf[c][t].1;
                }
                reference[c][t] = (a / nf as f64, b / nf as f64);
            }
        }
    }
    (y, swap)
}

/// `y *= exp(-1j * angle((y * conj(ref)).sum(tones)))` per chain.
fn phase_to(y: &mut [Vec<C64>], reference: &[Vec<C64>]) {
    for (yc, rc) in y.iter_mut().zip(reference) {
        let (mut a, mut b) = (0.0, 0.0);
        for (z, r) in yc.iter().zip(rc) {
            let p = cmul(*z, conj(*r));
            a += p.0;
            b += p.1;
        }
        let rot = expi(-b.atan2(a));
        for z in yc.iter_mut() {
            *z = cmul(*z, rot);
        }
    }
}

/// The tone axis `k` of the alignment (the window study's `k_of`), with the
/// 52-tone edge drop of `scattered.EDGE_DROP` (IP-185 Q72). Returns the kept
/// tone indices and their `k`.
pub fn tone_axis(ntone: usize) -> (Vec<usize>, Vec<f64>) {
    if ntone == 52 {
        let k: Vec<f64> = (-26..0).chain(1..27).map(|v| v as f64).collect();
        let keep: Vec<usize> = (4..52).collect();
        let kk = keep.iter().map(|&i| k[i]).collect();
        return (keep, kk);
    }
    let keep: Vec<usize> = (0..ntone).collect();
    let half = (ntone as f64 - 1.0) / 2.0;
    // `astype(np.float32)` in the study: exact for every half-integer here.
    let k = keep
        .iter()
        .map(|&i| (i as f64 - half) as f32 as f64)
        .collect();
    (keep, k)
}

/// The share of one window. `frames` in time order, already restricted to the
/// kept tones; each frame `i < n-1` is paired with frame `i+1`.
pub fn incoherent_share(frames: &[FrameCsi], k: &[f64]) -> Share {
    let n_all = frames.len();
    if n_all < SHARE_MIN_FRAMES {
        return Share::default();
    }
    let sim = Steer::new(k, SIM_HALF, SIM_SLOPES);
    let h: Vec<&FrameCsi> = frames[..n_all - 1].iter().collect();
    let h2: Vec<&FrameCsi> = frames[1..].iter().collect();
    let (s1, q) = dominant(&h, &sim);
    let s2 = similarity(&h2, h[q], &sim);
    let cut = (median32(&s1) as f64 - 0.25).max(0.5);
    let good: Vec<bool> = s1
        .iter()
        .zip(&s2)
        .map(|(&a, &b)| (a as f64) > cut && (b as f64) > cut)
        .collect();
    let n = good.iter().filter(|g| **g).count();
    let state = s1.iter().filter(|&&a| (a as f64) > cut).count() as f64 / s1.len() as f64;
    let mut out = Share {
        n_kept: n,
        state_share: Some(state),
        ..Share::default()
    };
    if n < SHARE_MIN_KEPT {
        return out;
    }
    let both: Vec<FrameCsi> = h
        .iter()
        .zip(&good)
        .filter(|(_, g)| **g)
        .map(|(f, _)| (*f).clone())
        .chain(
            h2.iter()
                .zip(&good)
                .filter(|(_, g)| **g)
                .map(|(f, _)| (*f).clone()),
        )
        .collect();
    let al = Steer::new(k, ALIGN_HALF, ALIGN_SLOPES);
    let (y, swap) = align(&both, k, &al);
    let (a, b) = y.split_at(n);
    let cells = (a[0].len() * k.len()) as f64;
    let mut pw = 0.0;
    let mut nz = 0.0;
    for (fa, fb) in a.iter().zip(b) {
        for (ca, cb) in fa.iter().zip(fb) {
            for (za, zb) in ca.iter().zip(cb) {
                pw += za.0 * za.0 + za.1 * za.1;
                let d = (za.0 - zb.0, za.1 - zb.1);
                nz += d.0 * d.0 + d.1 * d.1;
            }
        }
    }
    pw /= n as f64 * cells;
    nz = 0.5 * nz / (n as f64 * cells);
    // One sub-block: the whole window (`sub_seconds = (w,)`).
    let mut var = 0.0;
    for c in 0..a[0].len() {
        for t in 0..k.len() {
            let (mut mr, mut mi) = (0.0, 0.0);
            for f in a {
                mr += f[c][t].0;
                mi += f[c][t].1;
            }
            mr /= n as f64;
            mi /= n as f64;
            let mut s = 0.0;
            for f in a {
                let (dr, di) = (f[c][t].0 - mr, f[c][t].1 - mi);
                s += dr * dr + di * di;
            }
            var += s / (n as f64 - 1.0);
        }
    }
    var /= cells;
    out.noise_share = Some(nz / pw);
    out.swap_share = Some(swap[..n].iter().filter(|s| **s).count() as f64 / n as f64);
    out.share = Some((var - nz).max(1e-6) / (pw - nz));
    out
}

/// `scattered_power(share, rssi_a, rssi_b)`: natural log of the scattered power.
pub fn scattered_power(share: f64, rssi_a_dbm: f64, rssi_b_dbm: f64) -> f64 {
    share.max(1e-5).ln() + (10f64).ln() / 10.0 * (rssi_a_dbm + rssi_b_dbm) / 2.0
}
