//! Native counterpart of album_profiler.spectrum_db and the v3 tonal guard.
//! Keep the guard independent of the Python backend, including the dry backoff.
use crate::invalid;
use pyo3::PyResult;
use rlx_pocketfft::{Norm::Backward, irfft, rfft};
use std::f64::consts::TAU;

const ANCHOR_DB: f64 = 0.8;
const EDGES: [f64; 31] = [
    20., 25., 31.5, 40., 50., 63., 80., 100., 125., 160., 200., 250., 315., 400., 500., 630., 800.,
    1000., 1250., 1600., 2000., 2500., 3150., 4000., 5000., 6300., 8000., 10000., 12500., 16000.,
    20000.,
];
type Bands = [f64; 30];

struct Meter {
    channels: usize,
    window: Vec<f64>,
    bands: Vec<usize>,
}

impl Meter {
    fn new(sr: usize, channels: usize) -> Self {
        let frame = sr.div_ceil(5).next_power_of_two().max(16384);
        let df = 1. / (frame as f64 * (1. / sr as f64));
        Self {
            channels,
            window: (0..frame)
                .map(|i| 0.5 - 0.5 * (TAU * i as f64 / frame as f64).cos())
                .collect(),
            bands: (0..=frame / 2)
                .map(|i| EDGES.partition_point(|&edge| edge <= i as f64 * df))
                .collect(),
        }
    }

    fn measure(&self, x: &[f64]) -> Bands {
        let n = x.len() / self.channels;
        let hop = self.window.len() / 2;
        let mut data = vec![0.; self.window.len()];
        let mut power = [0.; 32];
        // Include the partial windows at both ends. Sum L/R powers, not waves.
        for centre in (0..n + hop).step_by(hop) {
            let first = centre.saturating_sub(hop);
            let end = n.min(centre + hop);
            let pad = hop.saturating_sub(centre);
            data.fill(0.);
            for c in 0..self.channels {
                for i in first..end {
                    let j = pad + i - first;
                    data[j] = x[i * self.channels + c] * self.window[j];
                }
                for (k, [re, im]) in rfft(&data, None, Backward).into_iter().enumerate() {
                    let weight = if k == 0 || k == hop { 1. } else { 2. };
                    power[self.bands[k]] += weight * (re * re + im * im);
                }
            }
        }
        let total = power[1..31].iter().sum::<f64>().max(1e-300);
        std::array::from_fn(|b| 10. * (power[b + 1] / total).max(1e-10).log10())
    }
}

// firwin2 with an odd number of taps, flat shelves and the default symmetric
// Hamming window. Shift the real, zero-phase impulse by indexing around zero.
fn correction_fir(sr: usize, error: Bands) -> Vec<f64> {
    let nyquist = sr as f64 / 2.;
    let span = sr.div_ceil(6).next_power_of_two();
    let centres: Vec<_> = EDGES
        .windows(2)
        .zip(error)
        .take_while(|(edge, _)| edge[0] < nyquist)
        .map(|(edge, db)| {
            let hz = (edge[0] * edge[1].min(nyquist)).sqrt();
            (hz, 10_f64.powf(db.clamp(-9., 9.) / 20.))
        })
        .collect();
    let bins = 2 * span;
    let mut response = Vec::with_capacity(bins + 1);
    for i in 0..=bins {
        let f = nyquist * i as f64 / bins as f64;
        let p = centres.partition_point(|&(hz, _)| hz < f);
        let (lo, left) = centres[p.saturating_sub(1)];
        let (hi, right) = centres[p.min(centres.len() - 1)];
        let gain = if hi == lo {
            left
        } else {
            left + (right - left) * (f - lo) / (hi - lo)
        };
        response.push([gain, 0.]);
    }
    let impulse = irfft(&response, None, Backward);
    (0..=span)
        .map(|i| {
            let window = 0.54 - 0.46 * (TAU * i as f64 / span as f64).cos();
            impulse[i.abs_diff(span / 2)] * window
        })
        .collect()
}

// Centred overlap-save: discard the circular part and compensate FIR delay.
fn convolve(x: &[f64], channels: usize, taps: &[f64]) -> Vec<f64> {
    let n = x.len() / channels;
    let span = taps.len() - 1;
    let size = 4 * span;
    let block = size - span;
    let filter = rfft(taps, Some(size), Backward);
    let mut y = vec![0.; x.len()];
    let mut data = vec![0.; size];
    for start in (0..n).step_by(block) {
        let first = start.saturating_sub(span / 2);
        let pad = (span / 2).saturating_sub(start);
        let end = n.min(first + size - pad);
        data.fill(0.);
        for c in 0..channels {
            for i in first..end {
                data[pad + i - first] = x[i * channels + c];
            }
            let mut spectrum = rfft(&data, None, Backward);
            for (s, &[a, b]) in spectrum.iter_mut().zip(&filter) {
                *s = [s[0] * a - s[1] * b, s[0] * b + s[1] * a];
            }
            let filtered = irfft(&spectrum, None, Backward);
            for i in 0..block.min(n - start) {
                y[(start + i) * channels + c] = filtered[span + i];
            }
        }
    }
    y
}

fn match_rms(y: &mut [f64], source: &[f64]) {
    let power = |x: &[f64]| x.iter().map(|s| s * s).sum::<f64>();
    let energy = power(y);
    if energy > 0. {
        let factor = (power(source) / energy).sqrt();
        for s in y {
            *s *= factor;
        }
    }
}

pub(super) fn correct(
    source: &[f64],
    mut y: Vec<f64>,
    channels: usize,
    sr: usize,
    target: Option<Bands>,
) -> PyResult<Vec<f64>> {
    let meter = Meter::new(sr, channels);
    let target = target.unwrap_or_else(|| meter.measure(source));
    let within = |error: Bands| error.iter().all(|e| e.abs() <= ANCHOR_DB - 0.03);
    let residual = |pcm: &[f64]| {
        let measured = meter.measure(pcm);
        std::array::from_fn(|i| target[i] - measured[i])
    };
    for _ in 0..8 {
        let error = residual(&y);
        if within(error) {
            match_rms(&mut y, source);
            return Ok(y);
        }
        y = convolve(&y, channels, &correction_fir(sr, error));
    }
    // A narrow tone can acquire uncorrectable sidebands. Back off instead of
    // returning an out-of-budget correction, even for a user-supplied target.
    match_rms(&mut y, source);
    for wet in [0.75, 0.5, 0.25, 0.125, 0.0625, 0.] {
        let mut mix: Vec<_> = y
            .iter()
            .zip(source)
            .map(|(a, b)| wet * a + (1. - wet) * b)
            .collect();
        if within(residual(&mix)) {
            match_rms(&mut mix, source);
            return Ok(mix);
        }
    }
    Err(invalid("spectral anchor exceeds the tonal budget"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_correction_has_no_delay_or_block_seams() {
        let x: Vec<_> = (0..38007).map(|i| (i as f64 * 0.73).sin()).collect();
        let y = convolve(&x, 1, &correction_fir(44100, [0.; 30]));
        assert!(x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}
