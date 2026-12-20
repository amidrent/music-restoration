//! Native kernels for interleaved, finite mono/stereo PCM.
mod meters;
mod solver;
mod transient;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods, ToPyArray,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rayon::prelude::*;
use solver::Budget;

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

fn pcm<'a>(x: &'a PyReadonlyArray2<'_, f64>, sr: i64) -> PyResult<(&'a [f64], usize)> {
    let channels = x.shape()[1];
    if sr <= 0 || x.shape()[0] == 0 || !(1..=2).contains(&channels) || !x.is_c_contiguous() {
        return Err(invalid(
            "expected nonempty C-contiguous mono/stereo PCM and positive sample rate",
        ));
    }
    let data = x.as_slice()?;
    if data.iter().any(|s| !s.is_finite()) {
        return Err(invalid("nonfinite PCM"));
    }
    Ok((data, channels))
}

fn checked_mask<'a>(mask: &'a PyReadonlyArray2<'_, bool>, shape: &[usize]) -> PyResult<&'a [bool]> {
    if mask.shape() != shape || !mask.is_c_contiguous() {
        return Err(invalid("expected C-contiguous mask matching PCM"));
    }
    Ok(mask.as_slice()?)
}

// Duck-type the checkpoint protocol without importing album state or holding
// a NumPy borrow while the GIL is released. A cache hit never calls solve().
#[pyclass(frozen)]
struct ReconstructionBlock {
    #[pyo3(get)]
    channel: usize,
    #[pyo3(get)]
    start: usize,
    source: Vec<f64>,
    mask: Vec<bool>,
    budget: Budget,
}

#[pymethods]
impl ReconstructionBlock {
    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.source.to_pyarray(py)
    }
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.mask.to_pyarray(py)
    }
    #[getter]
    fn frames(&self) -> (usize, usize, usize) {
        let [a, b, c] = self.budget.frames;
        (a, b, c)
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.budget.iterations
    }
    fn solve<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py.detach(|| self.render())?.into_pyarray(py))
    }
}

impl ReconstructionBlock {
    fn render(&self) -> PyResult<Vec<f64>> {
        solver::solve(&self.source, &self.mask, &self.budget)
    }
}

type Restoration<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>);

/// Repair hard clipping with three alternating STFT resolutions. Weights are
/// positive noise-floor multipliers in base, double, half frame order.
#[pyfunction(signature = (x, sr, mask, *, iterations=400, block_seconds=9.0, execute=None, weights=None, schedule="v4_default"))]
#[allow(clippy::too_many_arguments)]
fn multiscale_declip<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    sr: i64,
    mask: PyReadonlyArray2<'py, bool>,
    iterations: i64,
    block_seconds: f64,
    execute: Option<&Bound<'py, PyAny>>,
    weights: Option<[f32; 3]>,
    schedule: &str,
) -> PyResult<Restoration<'py>> {
    let (data, channels) = pcm(&x, sr)?;
    let len = x.shape()[0];
    let marked = checked_mask(&mask, x.shape())?;
    if data.iter().zip(marked).any(|(&v, &m)| m && v == 0.) {
        return Err(invalid("mask must exclude zero samples"));
    }
    if iterations < 1 || !block_seconds.is_finite() || block_seconds <= 0. {
        return Err(invalid("invalid solver budget"));
    }
    let tuned = match schedule {
        "v4_default" => false,
        "v5_tuned" => true,
        _ => return Err(invalid("unknown declipping schedule")),
    };
    let gains = weights.unwrap_or([1.; 3]);
    if gains.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(invalid("invalid weights"));
    }
    let frame = 1
        << (8192.0 * sr as f64 / 44100.0)
            .log2()
            .round_ties_even()
            .clamp(10., 14.) as usize;
    let frames = [frame, frame * 2, frame / 2];
    let block = ((sr as f64 * block_seconds).round_ties_even() as usize).clamp(8 * frame, 524288);
    let overlap = 3 * frame;
    // np.linspace rounds the step before multiplying by the sample index.
    let blend_step = std::f64::consts::FRAC_PI_2 / (overlap - 1) as f64;
    let ducc = py.import("scipy.fft")?.hasattr("_duccfft")?;
    let mut jobs = Vec::new();
    for channel in 0..channels {
        for start in (0..len.saturating_sub(overlap).max(1)).step_by(block - overlap) {
            let indices = (start..len.min(start + block)).map(|i| i * channels + channel);
            if !indices.clone().any(|i| marked[i]) {
                continue;
            }
            jobs.push(ReconstructionBlock {
                channel,
                start,
                source: indices.clone().map(|i| data[i]).collect(),
                mask: indices.map(|i| marked[i]).collect(),
                budget: Budget {
                    frames,
                    iterations: iterations as usize,
                    weights: gains,
                    ducc,
                    tuned,
                    rate: sr as f64,
                },
            });
        }
    }
    let mut y = data.to_vec();
    let count = jobs.len();
    let mut blend = |channel: usize, start: usize, part: &[f64]| -> PyResult<()> {
        if part.len() != block.min(len - start) || !part.iter().all(|v| v.is_finite()) {
            return Err(invalid("invalid reconstructed block"));
        }
        for (j, &sample) in part.iter().enumerate() {
            let i = (start + j) * channels + channel;
            if !marked[i] {
                continue;
            }
            y[i] = if start > 0 && j < overlap {
                let w = (blend_step * j as f64).sin().powi(2);
                y[i] * (1. - w) + sample * w
            } else {
                sample
            };
        }
        Ok(())
    };
    if let Some(callback) = execute {
        for job in jobs {
            let (channel, start) = (job.channel, job.start);
            let part = callback.call1((job,))?;
            let part = part.extract::<PyReadonlyArray1<f64>>()?;
            blend(channel, start, part.as_slice()?)?;
        }
    } else {
        // Parallel solve, serial overlap-add in channel/start order.
        let parts: Vec<_> = py.detach(move || {
            jobs.into_par_iter()
                .map(|j| (j.channel, j.start, j.render()))
                .collect()
        });
        for (channel, start, part) in parts {
            blend(channel, start, &part?)?;
        }
    }
    for (i, v) in y.iter_mut().enumerate() {
        if marked[i] {
            *v = if data[i] > 0. {
                v.max(data[i])
            } else {
                v.min(data[i])
            };
        }
    }
    let meta = PyDict::new(py);
    meta.set_item(
        "method",
        if tuned {
            "multiscale_v5"
        } else {
            "multiscale_v4"
        },
    )?;
    meta.set_item("frames", frames.to_vec())?;
    meta.set_item("iterations", iterations)?;
    meta.set_item("solved_blocks", count)?;
    meta.set_item("masked_samples", marked.iter().filter(|&&m| m).count())?;
    meta.set_item("reliable_samples_preserved", true)?;
    if schedule != "v4_default" {
        meta.set_item("schedule", schedule)?;
    }
    if let Some(w) = weights {
        meta.set_item("weights", w.to_vec())?;
    }
    Ok((y.into_pyarray(py).reshape([len, channels])?, meta))
}

#[pymodule]
fn mr_dsp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FFT_LICENSE", include_str!("../LICENSE-FFT.txt"))?;
    m.add_function(wrap_pyfunction!(multiscale_declip, m)?)?;
    m.add_function(wrap_pyfunction!(meters::supported_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(meters::true_peak_oversampled, m)?)?;
    m.add_function(wrap_pyfunction!(meters::block_stats, m)?)?;
    m.add_function(wrap_pyfunction!(transient::transient_expand, m)?)?;
    Ok(())
}
