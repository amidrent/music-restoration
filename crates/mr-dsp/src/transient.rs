//! Four detector bands, one smooth gain for the whole stereo bus.
mod anchor;

use crate::{invalid, pcm};
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use std::f64::consts::{PI, SQRT_2};

// Order-2 Butterworth, odd reflection and steady-state initial conditions on
// both passes, as in sosfiltfilt(..., padlen=min(15, len(x)-1)).
fn lowpass(x: &[f64], sr: f64, hz: f64) -> Vec<f64> {
    let k = (PI * hz / sr).tan();
    let norm = 1. / (1. + SQRT_2 * k + k * k);
    let b = k * k * norm;
    let a1 = 2. * (k * k - 1.) * norm;
    let a2 = (1. - SQRT_2 * k + k * k) * norm;
    let last = x.len() - 1;
    let pad = last.min(15);
    let mut y = Vec::with_capacity(x.len() + 2 * pad);
    y.extend((1..=pad).rev().map(|i| 2. * x[0] - x[i]));
    y.extend_from_slice(x);
    y.extend((1..=pad).map(|i| 2. * x[last] - x[last - i]));
    for _ in 0..2 {
        let mut z1 = (1. - b) * y[0];
        let mut z2 = (b - a2) * y[0];
        for s in &mut y {
            let v = b * *s + z1;
            z1 = (2. * b * *s - a1 * v) + z2;
            z2 = b * *s - a2 * v;
            *s = v;
        }
        y.reverse();
    }
    y.copy_within(pad..pad + x.len(), 0);
    y.truncate(x.len());
    y
}

fn energies(x: &[f64], channels: usize, sr: f64, hop: usize) -> Vec<[f64; 4]> {
    let n = x.len() / channels;
    let mut frames = vec![[0.; 4]; n.div_ceil(hop)];
    let halo = (0.08 * sr).round_ties_even() as usize;
    for start in (0..n).step_by(1024 * hop) {
        let end = n.min(start + 1024 * hop);
        let lo = start.saturating_sub(halo);
        let hi = n.min(end + halo);
        for c in 0..channels {
            let input: Vec<_> = x[lo * channels + c..hi * channels]
                .iter()
                .step_by(channels)
                .copied()
                .collect();
            let mut previous = vec![0.; end - start];
            // Differences of nested lowpasses; the last band is the residual.
            for (band, hz) in [140., 800., 4500., sr].into_iter().enumerate() {
                let filtered;
                let low = if hz < sr / 2. {
                    filtered = lowpass(&input, sr, hz);
                    &filtered
                } else {
                    &input
                };
                for (i, prev) in previous.iter_mut().enumerate() {
                    let sample = low[start - lo + i];
                    frames[(start + i) / hop][band] += (sample - *prev).powi(2);
                    *prev = sample;
                }
            }
        }
    }
    for (i, frame) in frames.iter_mut().enumerate() {
        let count = channels * hop.min(n - i * hop);
        for e in frame {
            *e /= count as f64;
        }
    }
    frames
}

fn gains(frames: &[[f64; 4]], decay: f64, strength: f64, boost: f64, cap: f64) -> Vec<f64> {
    let floor: [f64; 4] =
        std::array::from_fn(|b| (frames.iter().map(|e| e[b]).fold(0., f64::max) * 1e-5).max(1e-20));
    let mut slow = frames[0];
    frames
        .iter()
        .map(|e| {
            let total = e.iter().sum::<f64>().max(1e-20);
            let mut onset: [f64; 4] = std::array::from_fn(|b| {
                slow[b] = (1. - decay) * e[b] + decay * slow[b];
                let ratio = (e[b] + floor[b]) / (slow[b] + floor[b]);
                (10. * ratio.log10() - 1.5).clamp(0., 12.)
                    * ((e[b] / total - 0.001) / 0.009).clamp(0., 1.)
            });
            // At least one outer band AND a second attack, not a lone syllable.
            let outer = onset[0].max(onset[3]);
            onset.sort_unstable_by(f64::total_cmp);
            let coincidence = outer.min(onset[2]);
            (strength * boost * (1.85 * coincidence / boost).tanh()).min(cap)
        })
        .collect()
}

fn apply(x: &mut [f64], channels: usize, hop: usize, db: &[f64]) {
    let centre = (hop - 1) as f64 / 2.;
    let last = db.len() - 1;
    for (i, sample) in x.chunks_exact_mut(channels).enumerate() {
        let pos = ((i as f64 - centre) / hop as f64).clamp(0., last as f64);
        let lo = pos as usize;
        let u = pos - lo as f64;
        let step = u * u * (3. - 2. * u);
        let gain = db[lo] + step * (db[last.min(lo + 1)] - db[lo]);
        let amp = 10_f64.powf(gain / 20.);
        for s in sample {
            *s *= amp;
        }
    }
}

/// Recover attack contrast in repaired PCM, anchored to the original source.
#[pyfunction(signature = (source, repaired, sr, *, strength=1.0, max_boost_db=9.5, hard_cap_db=11.5, target=None))]
#[allow(clippy::too_many_arguments)]
pub fn transient_expand<'py>(
    py: Python<'py>,
    source: PyReadonlyArray2<'py, f64>,
    repaired: PyReadonlyArray2<'py, f64>,
    sr: i64,
    strength: f64,
    max_boost_db: f64,
    hard_cap_db: f64,
    target: Option<[f64; 30]>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (original, channels) = pcm(&source, sr)?;
    let (input, _) = pcm(&repaired, sr)?;
    let n = source.shape()[0];
    if source.shape() != repaired.shape() || !(4000..=1_536_000).contains(&sr) {
        return Err(invalid("invalid sample rate or mismatched PCM shapes"));
    }
    if !(0.0..=1.5).contains(&strength)
        || !(0. < max_boost_db && max_boost_db <= 9.5)
        || !(0. < hard_cap_db && hard_cap_db <= 11.5)
    {
        return Err(invalid("invalid transient strength or boost limits"));
    }
    if strength == 0. {
        return original.to_vec().into_pyarray(py).reshape([n, channels]);
    }
    if target.is_some_and(|bands| !bands.iter().all(|b| b.is_finite())) {
        return Err(invalid("expected a finite 30-band spectral target"));
    }
    let original = original.to_vec();
    let mut y = input.to_vec();
    let y = py.detach(move || {
        let rate = sr as f64;
        let hop = (0.004 * rate).round_ties_even() as usize;
        let frames = energies(&y, channels, rate, hop);
        let decay = (-(hop as f64) / (0.085 * rate)).exp();
        let db = gains(&frames, decay, strength, max_boost_db, hard_cap_db);
        apply(&mut y, channels, hop, &db);
        anchor::correct(&original, y, channels, sr as usize, target)
    })?;
    y.into_pyarray(py).reshape([n, channels])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attacks_need_two_bands_including_an_outer_band() {
        let quiet = [1e-7; 4];
        for isolated in [[0., 1., 1., 0.], [1., 0., 0., 0.]] {
            assert_eq!(gains(&[quiet, isolated], 0.96, 1., 9.5, 11.5)[1], 0.);
        }
        let hit = [1., 0., 1., 0.];
        let lift = gains(&[quiet, hit], 0.96, 1., 9.5, 11.5)[1];
        assert!((lift - 9.5 * (1.85_f64 * 12. / 9.5).tanh()).abs() < 1e-12);
        assert_eq!(gains(&[quiet, hit], 0.96, 1., 9.5, 4.)[1], 4.);
    }

    #[test]
    fn one_cubic_for_both_channels_with_flat_tails() {
        let mut x = [1., -1.].repeat(14);
        apply(&mut x, 2, 9, &[0., 6.]);
        assert_eq!(&x[..10], &[1., -1.].repeat(5));
        let u = 1. / 3.;
        let expected = 10_f64.powf(6. * u * u * (3. - 2. * u) / 20.);
        assert!((x[14] - expected).abs() < 1e-14);
        assert!(x.as_chunks::<2>().0.iter().all(|lr| lr[0] == -lr[1]));
    }
}
