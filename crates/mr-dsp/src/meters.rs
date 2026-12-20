//! Native-rate veto and meters; never materialize an oversampled track.
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::{prelude::*, types::PyDict};
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::{checked_mask, invalid, pcm};

#[pyfunction(signature = (x, sr, bits, mask))]
pub fn supported_peaks<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    sr: i64,
    bits: Option<i64>,
    mask: PyReadonlyArray2<'py, bool>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let (data, channels) = pcm(&x, sr)?;
    let len = x.shape()[0];
    let raw = checked_mask(&mask, x.shape())?;
    let width = ((sr as f64 / 2.).round_ties_even() as usize).max(1024);
    let bits = bits.filter(|&b| b != 0).unwrap_or(24).clamp(8, 24);
    let lsb = 2_f64.powi(1 - bits as i32);
    let mut result = raw.to_vec();
    for channel in 0..channels {
        let index = |i: usize| i * channels + channel;
        for start in (0..len).step_by(width) {
            let end = len.min(start + width);
            if !(start..end).any(|i| raw[index(i)]) {
                continue;
            }
            // A short tail still sees half a second of preceding context.
            let begin = start.min(len.saturating_sub(width));
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in (begin..end).map(index).filter(|&i| !raw[i]) {
                lo = lo.min(data[i]);
                hi = hi.max(data[i]);
            }
            if hi - lo <= 3. * lsb || sinusoid(py, data, index(begin), end - begin, channels, lsb)?
            {
                for i in start..end {
                    result[index(i)] = false;
                }
            }
        }
    }
    result.into_pyarray(py).reshape([len, channels])
}

fn differences(
    data: &[f64],
    offset: usize,
    len: usize,
    stride: usize,
) -> impl Iterator<Item = (f64, f64)> + Clone {
    let diff = move |i: usize| data[offset + i * stride] - data[offset + (i - 1) * stride];
    (2..len - 1).map(move |i| (diff(i), diff(i - 1) + diff(i + 1)))
}

fn sinusoid(
    py: Python<'_>,
    data: &[f64],
    offset: usize,
    len: usize,
    stride: usize,
    lsb: f64,
) -> PyResult<bool> {
    if len < 67 {
        return Ok(false);
    }
    let pairs = differences(data, offset, len, stride);
    // A hard corner often rules out *every* coefficient in [-2, 2].
    if pairs
        .clone()
        .any(|(m, s)| s.abs() - 2. * m.abs() > 12. * lsb)
    {
        return Ok(false);
    }
    // Reduction order matters at the inclusive 2 and 12-LSB boundaries. Use
    // the same native NumPy dot kernel as v4, including its SIMD dispatch.
    let (middle, sides): (Vec<_>, Vec<_>) = pairs.clone().unzip();
    let middle = middle.into_pyarray(py);
    let dot = py.import("numpy")?.getattr("einsum")?;
    let power = dot.call1(("i,i->", &middle, &middle))?.extract::<f64>()?;
    if power == 0. {
        return Ok(false);
    }
    let cross = dot
        .call1(("i,i->", sides.into_pyarray(py), &middle))?
        .extract::<f64>()?;
    let c = cross / power;
    Ok(c.abs() <= 2.
        && pairs
            .into_iter()
            .all(|(m, s)| (s - c * m).abs() <= 12. * lsb))
}

type Stats<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Energy, L/R correlation and side fraction, retaining the partial last hop.
#[pyfunction(signature = (x, sr, hop_seconds=0.1))]
pub fn block_stats<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    sr: i64,
    hop_seconds: f64,
) -> PyResult<Stats<'py>> {
    let (data, channels) = pcm(&x, sr)?;
    let hop = (sr as f64 * hop_seconds).round_ties_even();
    if !hop.is_finite() || hop < 1. {
        return Err(invalid("invalid hop duration"));
    }
    let mut energy = Vec::new();
    let mut corr = Vec::new();
    let mut side = Vec::new();
    for block in data.chunks((hop as usize).min(x.shape()[0]) * channels) {
        if channels == 1 {
            energy.push(block.iter().map(|v| v * v).sum::<f64>() / block.len() as f64);
            corr.push(0.);
            side.push(0.);
        } else {
            let (mut l, mut r, mut cross) = (0., 0., 0.);
            for pair in block.as_chunks::<2>().0 {
                l += pair[0] * pair[0];
                r += pair[1] * pair[1];
                cross += pair[0] * pair[1];
            }
            energy.push((l + r) / block.len() as f64);
            corr.push(cross / (l * r).sqrt().max(1e-24));
            side.push(0.5 - cross / (l + r).max(1e-24));
        }
    }
    Ok((
        energy.into_pyarray(py),
        corr.into_pyarray(py),
        side.into_pyarray(py),
    ))
}

// Modified Bessel I0 by its power series, only needed for 0 <= x <= 10.
fn i0(x: f64) -> f64 {
    let (mut term, mut sum) = (1., 1.);
    for k in 1..=32 {
        term *= (x / (2. * k as f64)).powi(2);
        sum += term;
        if term < f64::EPSILON * sum {
            break;
        }
    }
    sum
}

// firwin(2 * radius * factor + 1, 1 / factor, window=("kaiser", beta)),
// arranged in phases. Both omitted end coefficients are sinc(integer) = 0.
fn kernel<const FACTOR: usize>(radius: usize, beta: f64) -> (Vec<[f64; FACTOR]>, f64) {
    let taps: Vec<_> = (0..2 * radius)
        .map(|i| {
            std::array::from_fn(|phase| {
                let d = radius as f64 - 1. - i as f64 + phase as f64 / FACTOR as f64;
                let sinc = if d == 0. {
                    1.
                } else {
                    (PI * d).sin() / (PI * d)
                };
                sinc * i0(beta * (1. - (d / radius as f64).powi(2)).sqrt()) / i0(beta)
            })
        })
        .collect();
    let norm = FACTOR as f64 / taps.iter().flatten().sum::<f64>();
    (taps, norm)
}

fn peak<const FACTOR: usize>(signal: &[f64], taps: &[[f64; FACTOR]]) -> (f64, f64) {
    let radius = taps.len() / 2;
    let mut peak = 0_f64;
    let mut even = 0_f64;
    for i in 0..signal.len() {
        let start = (i + 1).saturating_sub(radius);
        let skip = radius.saturating_sub(i + 1);
        let mut values = [0.; FACTOR];
        for (&sample, row) in signal[start..].iter().zip(&taps[skip..]) {
            for j in 0..FACTOR {
                values[j] += sample * row[j];
            }
        }
        for (j, value) in values.into_iter().enumerate() {
            peak = peak.max(value.abs());
            if j % 2 == 0 {
                even = even.max(value.abs());
            }
        }
    }
    (peak, even)
}

/// 4x polyphase and long Kaiser 8x/16x dBFS. The 8x grid is exactly the
/// even phases of the 16x grid before DC normalization.
#[pyfunction]
pub fn true_peak_oversampled<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    sr: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (data, channels) = pcm(&x, sr)?;
    let signals: Vec<Vec<_>> = (0..channels)
        .map(|c| data[c..].iter().step_by(channels).copied().collect())
        .collect();
    let (four, eight, sixteen) = py.detach(move || {
        let (short, norm4) = kernel::<4>(10, 5.);
        let (long, norm16) = kernel::<16>(48, 10.);
        let norm8 = 8. / long.iter().flatten().step_by(2).sum::<f64>();
        signals
            .into_par_iter()
            .map(|signal| {
                let (p16, p8) = peak(&signal, &long);
                let (p4, _) = peak(&signal, &short);
                (p4 * norm4, p8 * norm8, p16 * norm16)
            })
            .reduce(
                || (0., 0., 0.),
                |a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2)),
            )
    });
    let db = |v: f64| 20. * v.max(1e-12).log10();
    let meters = PyDict::new(py);
    meters.set_item("poly4_dbfs", db(four))?;
    meters.set_item("kaiser8_dbfs", db(eight))?;
    meters.set_item("seam16_dbfs", db(sixteen))?;
    Ok(meters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kaiser_grids_capture_the_last_sample() {
        let mut x = [0.; 111];
        x[110] = -0.83;
        let (h, scale) = kernel::<16>(48, 10.);
        let (full, even) = peak(&x, &h);
        assert_eq!(full, even);
        assert!((full * scale - 0.83).abs() < 1e-5);
    }

    #[test]
    fn recurrence_distinguishes_a_corner_from_a_sine() {
        let wave: Vec<_> = (0..1024).map(|i| (i as f64 * 0.19).cos()).collect();
        let clipped: Vec<_> = wave.iter().map(|v| v.clamp(-0.7, 0.7)).collect();
        let c = 2. * 0.19_f64.cos();
        let fits = |x: &[f64]| {
            differences(x, 0, x.len(), 1).all(|(m, s)| (s - c * m).abs() <= 12. / 32768.)
        };
        assert!(fits(&wave));
        assert!(!fits(&clipped));
    }
}
