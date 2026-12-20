//! Tight Hann frames and projected Wiener iterations. As in v4, the PCM and
//! final scaling are float64; normalized iterates and the FFT are float32.
use numpy::{Complex32, IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
mod fft;
use rlx_pocketfft::engine::Real;
use std::array::from_fn;
use std::ops::{Add, Div, Mul, Neg, Sub};

// One or two quads of consecutive windows per SIMD register. In particular,
// do not fuse a multiply and add: v4 rounds twice and feeds it back 400 times.
const LANES: usize = if cfg!(target_feature = "avx2") { 8 } else { 4 };
const QUADS: usize = LANES / 4;
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(target_feature = "avx2", repr(align(32)))]
#[cfg_attr(not(target_feature = "avx2"), repr(align(16)))]
struct Frames([f32; LANES]);

macro_rules! arithmetic {
    ($op:ident, $method:ident) => {
        impl $op for Frames {
            type Output = Self;
            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                Self(from_fn(|i| self.0[i].$method(rhs.0[i])))
            }
        }
    };
}
arithmetic!(Add, add);
arithmetic!(Sub, sub);
arithmetic!(Mul, mul);
arithmetic!(Div, div);
impl Neg for Frames {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(|x| -x))
    }
}
impl Real for Frames {
    const FUSED: bool = false;
    const ZERO: Self = Self([0.; LANES]);
    const ONE: Self = Self([1.; LANES]);
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        self * b + c
    }
    #[inline(always)]
    fn of(x: f64) -> Self {
        Self([x as f32; LANES])
    }
}

struct Transform {
    fft: fft::Plan,
    window: Vec<f32>,
    scale: Vec<Frames>,
    fixed: Vec<Option<Vec<Frames>>>,
    coupled: Vec<bool>,
    count: usize,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl Transform {
    fn new(n: usize, len: usize, ducc: bool) -> Self {
        let window = (0..n)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                ((0.5 - 0.5 * angle.cos()) / 1.5_f64.sqrt()) as f32
            })
            .collect();
        let count = len.div_ceil(n / 4) + 5;
        Self {
            fft: fft::Plan::new(n, ducc),
            window,
            scale: vec![Frames::ZERO; count.div_ceil(LANES)],
            fixed: Vec::new(),
            coupled: Vec::new(),
            count,
            left: vec![0.; n],
            right: vec![0.; len.next_multiple_of(n / 4) + n - len],
        }
    }

    fn analyze(&mut self, input: &[f32], group: &mut [Frames]) {
        let n = self.window.len();
        let h = n / 4;
        let signal = &input[..n + (LANES - 1) * h];
        for (i, (v, &w)) in group.iter_mut().zip(&self.window).enumerate() {
            *v = Frames(from_fn(|j| signal[i + j * h] * w));
        }
        self.fft.forward(group);
    }

    fn prepare(&mut self, input: &[f32], mask: &[bool], z: &mut [Frames]) -> PyResult<()> {
        let n = self.window.len();
        // A tail can affect one window length plus the two-hop smoothing
        // radius. Beyond that, every intervening PCM sample is projected back
        // to the observation, so there is no path to any repaired sample.
        let guard = (n + n / 2).min(mask.len());
        if !mask[..guard].contains(&true) {
            self.left.clear();
        }
        if !mask[mask.len() - guard..].contains(&true) {
            self.right.clear();
        }
        for (k, group) in z.chunks_exact_mut(n).enumerate() {
            let offset = k * QUADS * n;
            self.analyze(&input[offset..], group);
            let start = offset.saturating_sub(n).min(mask.len());
            let end = offset + (LANES - 1) * n / 4;
            let tail =
                (k == 0 && !self.left.is_empty()) || (end > mask.len() && !self.right.is_empty());
            let fixed = !tail && !mask[start..end.min(mask.len())].contains(&true);
            self.fixed.push(fixed.then(|| {
                let mut energy = vec![Frames::ZERO; n / 2 + 1];
                power(group, &mut energy);
                energy
            }));
        }
        // A fixed packet next to a moving one still supplies energy to the
        // stencil. Interior runs of fixed packets never enter an iteration.
        self.coupled = (0..self.fixed.len())
            .map(|k| {
                self.fixed[k.saturating_sub(1)..(k + 2).min(self.fixed.len())]
                    .iter()
                    .any(Option::is_none)
            })
            .collect();
        self.set_scale(z)
    }

    fn set_scale(&mut self, z: &[Frames]) -> PyResult<()> {
        let n = self.window.len();
        let bins = n / 2 + 1;
        let mut spectrum = Vec::with_capacity(self.count * bins);
        for i in 0..self.count {
            let group = &z[i / LANES * n..][..n];
            let lane = i % LANES;
            spectrum.push(Complex32::new(group[0].0[lane], 0.));
            for pair in group[1..n - 1].as_chunks::<2>().0 {
                spectrum.push(Complex32::new(pair[0].0[lane], pair[1].0[lane]));
            }
            spectrum.push(Complex32::new(group[n - 1].0[lane], 0.));
        }
        // Once per resolution, use NumPy's actual complex abs, pairwise sum
        // and power rounding. An ulp here feeds every accelerated iteration.
        Python::attach(|py| {
            let np = py.import("numpy")?;
            let z = spectrum.into_pyarray(py).reshape([self.count, bins])?;
            let abs = np.call_method1("absolute", (z,))?;
            let power = np
                .call_method1("square", (abs,))?
                .call_method1("sum", (1,))?;
            let amplitude = np.call_method1("sqrt", (power,))?.mul(0.5)?;
            let peak = amplitude.call_method0("max")?.extract::<f64>()?;
            let local = np.call_method1("maximum", (amplitude, 0.03 * peak))?;
            let scale = np
                .call_method1("power", (local, 0.9))?
                .mul(peak.powf(0.1) as f32)?;
            let scale = scale.extract::<PyReadonlyArray1<f32>>()?;
            self.scale.fill(Frames::ONE);
            for (i, &a) in scale.as_slice()?.iter().enumerate() {
                self.scale[i / LANES].0[i % LANES] = a;
            }
            Ok(())
        })
    }

    fn step(
        &mut self,
        input: &mut [f32],
        len: usize,
        threshold: f32,
        z: &mut [Frames],
        energy: &mut [Frames],
        tmp: &mut [Frames],
    ) {
        let n = self.window.len();
        let bins = n / 2 + 1;
        let groups = self.scale.len();
        let z = &mut z[..groups * n];
        // v4 reuses each resolution's synthesis buffer. Only its central
        // region is replaced by the next guess; the two tails feed back.
        if !self.left.is_empty() {
            input[..n].copy_from_slice(&self.left);
        }
        input[n + len..n + len + self.right.len()].copy_from_slice(&self.right);
        input[n + len + self.right.len()..].fill(0.);
        // Pipeline power, two smoothing passes and synthesis two packets
        // apart. Only three rows of each intermediate need to stay hot.
        let (energy, pooled) = energy.split_at_mut(3 * bins);
        let pooled = &mut pooled[..bins];
        for k in 0..groups + 2 {
            if k < groups && self.coupled[k] {
                let row = &mut energy[k % 3 * bins..][..bins];
                if let Some(cached) = &self.fixed[k] {
                    row.copy_from_slice(cached);
                } else {
                    let group = &mut z[k * n..][..n];
                    self.analyze(&input[k * QUADS * n..], group);
                    power(group, row);
                }
            }
            if k > 0 && k <= groups && self.coupled[k - 1] {
                smooth(
                    energy,
                    &mut tmp[(k - 1) % 3 * bins..][..bins],
                    k - 1,
                    self.count,
                );
            }
            if k < 2 || self.fixed[k - 2].is_some() {
                continue;
            }
            let g = k - 2;
            smooth(tmp, pooled, g, self.count);
            let group = &mut z[g * n..][..n];
            let noise = Frames([threshold; LANES]) * self.scale[g];
            filter(group, pooled, noise * noise);
            self.fft.inverse(group);
            for (v, &w) in group.iter_mut().zip(&self.window) {
                *v = *v * Frames([w; LANES]);
            }
        }
        let edge = |k: usize| {
            let mut value = 0.;
            for lane in 0..4 {
                let shift = lane * (n / 4);
                if k >= shift && (k - shift) / n * 4 + lane < self.count {
                    value += sample(z, n, k - shift, lane);
                }
            }
            value
        };
        for (i, v) in self.left.iter_mut().enumerate() {
            *v = edge(i);
        }
        for (i, v) in self.right.iter_mut().enumerate() {
            *v = edge(i + n + len);
        }
    }
}

// The FFT length is a power of two. Each quad starts exactly n samples
// after the previous one, and its lanes are displaced by one hop each.
#[inline(always)]
fn sample(z: &[Frames], n: usize, index: usize, lane: usize) -> f32 {
    if QUADS == 1 {
        return z[index].0[lane];
    }
    let packet = (index & !(2 * n - 1)) / 2;
    let quad = usize::from(index & n != 0);
    z[packet + (index & (n - 1))].0[4 * quad + lane]
}

fn power(group: &[Frames], e: &mut [Frames]) {
    let n = group.len();
    e[0] = group[0] * group[0];
    for (a, bin) in e[1..].iter_mut().zip(group[1..n - 1].as_chunks::<2>().0) {
        *a = bin[0] * bin[0] + bin[1] * bin[1];
    }
    e[n / 2] = group[n - 1] * group[n - 1];
}

fn smooth(input: &[Frames], out: &mut [Frames], k: usize, count: usize) {
    let bins = out.len();
    let row = |i: usize| &input[i % 3 * bins..][..bins];
    let (prev, curr, next) = (row(k + 2), row(k), row(k + 1));
    for i in 0..bins {
        let left = Frames(from_fn(|j| {
            if j == 0 {
                prev[i].0[LANES - 1]
            } else {
                curr[i].0[j - 1]
            }
        }));
        let right = Frames(from_fn(|j| {
            if j + 1 == LANES {
                next[i].0[0]
            } else {
                curr[i].0[j + 1]
            }
        }));
        out[i] = Frames([0.33; LANES]) * (left + right) + Frames([0.34; LANES]) * curr[i];
    }
    // First and last frames are fixed points of the reference stencil.
    for frame in [0, count - 1] {
        if k == frame / LANES {
            for i in 0..bins {
                out[i].0[frame % LANES] = curr[i].0[frame % LANES];
            }
        }
    }
}

fn filter(group: &mut [Frames], e: &[Frames], noise: Frames) {
    let n = group.len();
    let gain = |v| noise / (v + noise);
    group[0] = group[0] * gain(e[0]);
    for (bin, &v) in group[1..n - 1]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&e[1..])
    {
        let g = gain(v);
        bin[0] = bin[0] * g;
        bin[1] = bin[1] * g;
    }
    group[n - 1] = group[n - 1] * gain(e[n / 2]);
}

pub struct Budget {
    pub frames: [usize; 3],
    pub iterations: usize,
    pub weights: [f32; 3],
    pub ducc: bool,
    pub tuned: bool,
    pub rate: f64,
}

// Light clipping leaves enough constraints to carry momentum longer and
// spend more iterations at a low Wiener floor. On long, frequent plateaus
// that same acceleration overshoots: fade back to v4 as support disappears.
fn schedule(tuned: bool, masked: usize, mask: &[bool], rate: f64) -> (f32, f64) {
    if !tuned {
        return (0.93, 1.);
    }
    // A single missing transient can span several milliseconds even with
    // low average density. Taper acceleration over gaps from 1 to 6 ms.
    let longest = mask.split(|&v| !v).map(<[bool]>::len).max().unwrap_or(0);
    let gap_ms = 1000. * longest as f64 / rate;
    let density = masked as f64 / mask.len() as f64;
    let saturation = ((density - 0.125) / 0.25)
        .max((gap_ms - 1.) / 5.)
        .clamp(0., 1.);
    ((0.976 - 0.046 * saturation) as f32, 0.6 + 0.4 * saturation)
}

pub fn solve(source: &[f64], mask: &[bool], budget: &Budget) -> PyResult<Vec<f64>> {
    let mut result = source.to_vec();
    let scale = source.iter().fold(0_f64, |a, x| a.max(x.abs()));
    let pad = budget.frames[1];
    let mut guess = vec![0_f32; source.len() + (2 + LANES / 2) * pad];
    let mut points = Vec::new();
    for (i, (&sample, &repair)) in source.iter().zip(mask).enumerate() {
        let v = (sample / scale) as f32;
        guess[pad + i] = v;
        if repair {
            points.push((i, v, v));
        }
    }
    let mut transforms = budget
        .frames
        .map(|n| Transform::new(n, source.len(), budget.ducc));
    let size = transforms
        .iter()
        .map(|t| t.scale.len() * t.window.len())
        .max()
        .unwrap();
    let mut z = vec![Frames::ZERO; size];
    let bins = pad / 2 + 1;
    let mut energy = vec![Frames::ZERO; 4 * bins];
    let mut tmp = vec![Frames::ZERO; 3 * bins];
    for t in &mut transforms {
        let n = t.window.len();
        let buf = &mut z[..n * t.scale.len()];
        t.prepare(&guess[pad - n..], mask, buf)?;
    }
    let (momentum, curve) = schedule(budget.tuned, points.len(), mask, budget.rate);
    let decay = (0.00003_f64 / 0.05).ln();
    for i in 0..budget.iterations {
        let t = &mut transforms[i % 3];
        let n = t.window.len();
        let h = n / 4;
        let progress = i as f64 / (budget.iterations - 1).max(1) as f64;
        let threshold =
            (0.05 * (decay * progress.powf(curve)).exp()) as f32 * budget.weights[i % 3];
        t.step(
            &mut guess[pad - n..],
            source.len(),
            threshold,
            &mut z,
            &mut energy,
            &mut tmp,
        );
        // Four overlap-add passes, in the same order as _Transform.synthesize.
        // Only masked samples enter the update, so never expand the full gradient.
        for (j, observed, current) in &mut points {
            let k = *j + n;
            let gradient = sample(&z, n, k, 0)
                + sample(&z, n, k - h, 1)
                + sample(&z, n, k - 2 * h, 2)
                + sample(&z, n, k - 3 * h, 3);
            let v = &mut guess[pad + *j];
            let proposal = *v - 1.23 * gradient;
            let update = if *observed > 0. {
                proposal.max(*observed)
            } else {
                proposal.min(*observed)
            };
            *v = update + momentum * (update - *current);
            *current = update;
        }
    }
    for (j, _, current) in points {
        result[j] = current as f64 * scale;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::schedule;

    #[test]
    fn acceleration_tapers_for_long_gaps_and_heavy_clipping() {
        let mut mask = [false; 1000];
        mask[..5].fill(true);
        assert_eq!(schedule(false, 5, &mask, 10000.), (0.93, 1.));
        assert_eq!(schedule(true, 5, &mask, 10000.), (0.976, 0.6));
        mask[..35].fill(true);
        let (momentum, curve) = schedule(true, 35, &mask, 10000.);
        assert!(momentum > 0.93 && momentum < 0.976 && curve > 0.6 && curve < 1.);
        mask[..60].fill(true);
        assert_eq!(schedule(true, 60, &mask, 10000.), (0.93, 1.));
        for (i, flag) in mask.iter_mut().enumerate() {
            *flag = i % 2 == 0;
        }
        assert_eq!(schedule(true, 500, &mask, 10000.), (0.93, 1.));
    }
}
