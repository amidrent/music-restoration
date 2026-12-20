//! Match the real transform chosen by SciPy. DUCC uses a half-size complex
//! transform above 10,000 points, unlike the older pocketfft backend. Both
//! are mathematically equivalent but the float32 roundoff is not interchangeable.
use super::{Frames, LANES};
use rlx_pocketfft::engine::{Cfftp, Cx, Real, Rfftp, Twiddles};
use std::f64::consts::TAU;

type Complex = Cx<Frames>;

pub(super) enum Plan {
    Real(Rfftp<Frames>),
    Packed {
        fft: Cfftp<Frames>,
        roots: Vec<Complex>,
        work: Vec<Complex>,
        split: Vec<Complex>,
    },
}

fn phase(k: usize, n: usize) -> Complex {
    let (s, c) = match (4 * k) % (4 * n) {
        v if v == n => (1., 0.),
        v if v == 2 * n => (0., -1.),
        v if v == 3 * n => (-1., 0.),
        _ => (TAU * k as f64 / n as f64).sin_cos(),
    };
    Complex::new(Frames::of(c), Frames::of(s))
}

impl Plan {
    pub(super) fn new(n: usize, ducc: bool) -> Self {
        if !ducc || n <= 10000 {
            return Self::Real(Rfftp::new(n, Twiddles::Platform));
        }
        let m = n / 2;
        let fft = Cfftp::new(if m > 10000 { 128 } else { m }, Twiddles::Platform);
        let roots = (0..=m / 2).map(|k| phase(k, n)).collect();
        let split = if m > 10000 {
            (0..m).map(|i| phase(i, m)).collect()
        } else {
            Vec::new()
        };
        Self::Packed {
            fft,
            roots,
            work: vec![Complex::default(); m],
            split,
        }
    }

    pub(super) fn forward(&mut self, z: &mut [Frames]) {
        match self {
            Self::Real(plan) => plan.exec(z, Frames::ONE, true),
            Self::Packed {
                fft,
                roots,
                work,
                split,
            } => {
                let m = work.len();
                for (v, pair) in work.iter_mut().zip(z.as_chunks::<2>().0) {
                    *v = Complex::new(pair[0], pair[1]);
                }
                complex(fft, work, split, true);
                z[0] = work[0].r + work[0].i;
                z[z.len() - 1] = work[0].r - work[0].i;
                let half = Frames([0.5; LANES]);
                for k in 1..=m / 2 {
                    let j = m - k;
                    let (a, b, w) = (work[k], work[j], roots[k]);
                    let (er, ei) = (a.r + b.r, a.i - b.i);
                    let (r, i) = (a.i + b.i, b.r - a.r);
                    let (or, oi) = (r * w.r + i * w.i, i * w.r - r * w.i);
                    z[2 * k - 1] = (er + or) * half;
                    z[2 * k] = (ei + oi) * half;
                    z[2 * j - 1] = (er - or) * half;
                    z[2 * j] = (oi - ei) * half;
                }
            }
        }
    }

    pub(super) fn inverse(&mut self, z: &mut [Frames]) {
        let factor = Frames([1. / z.len() as f32; LANES]);
        match self {
            Self::Real(plan) => plan.exec(z, factor, false),
            Self::Packed {
                fft,
                roots,
                work,
                split,
            } => {
                let m = work.len();
                let last = z[z.len() - 1];
                work[0] = Complex::new(z[0] + last, z[0] - last);
                for k in 1..=m / 2 {
                    let j = m - k;
                    let w = roots[k];
                    let (ar, ai) = (z[2 * k - 1], z[2 * k]);
                    let (br, bi) = (z[2 * j - 1], z[2 * j]);
                    let (er, ei) = (ar + br, ai - bi);
                    let (r, i) = (ar - br, ai + bi);
                    let (or, oi) = (r * w.r - i * w.i, i * w.r + r * w.i);
                    work[k] = Complex::new(er - oi, ei + or);
                    work[j] = Complex::new(er + oi, or - ei);
                }
                complex(fft, work, split, false);
                for (pair, v) in z.as_chunks_mut::<2>().0.iter_mut().zip(work) {
                    pair[0] = v.r * factor;
                    pair[1] = v.i * factor;
                }
            }
        }
    }
}

fn complex(fft: &Cfftp<Frames>, work: &mut [Complex], split: &[Complex], forward: bool) {
    if fft.len() == work.len() {
        fft.exec(work, Frames::ONE, forward);
        return;
    }
    // Only the 32768-point frame (at high native rates) needs a two-step
    // 128 x 128 Cooley-Tukey decomposition in the half-size transform.
    let n = fft.len();
    let mut col = [Complex::default(); 128];
    for j in 0..n {
        for k in 0..n {
            col[k] = work[k * n + j];
        }
        fft.exec(&mut col, Frames::ONE, forward);
        for (k, &v) in col.iter().enumerate() {
            let w = split[k * j];
            let s = if forward { -w.i } else { w.i };
            work[k * n + j] = Complex::new(v.r * w.r - v.i * s, v.i * w.r + v.r * s);
        }
    }
    for row in work.chunks_exact_mut(n) {
        fft.exec(row, Frames::ONE, forward);
    }
    for i in 0..n {
        for j in 0..i {
            work.swap(i * n + j, j * n + i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_frame_sizes_and_backends() {
        for power in 9..=15 {
            let n = 1 << power;
            let signal: Vec<_> = (0..n)
                .map(|i| {
                    Frames(std::array::from_fn(|lane| {
                        (i as f32 * (lane + 1) as f32 * 0.21).sin()
                    }))
                })
                .collect();
            for ducc in [false, true] {
                let mut plan = Plan::new(n, ducc);
                let mut result = signal.clone();
                plan.forward(&mut result);
                plan.inverse(&mut result);
                for (a, b) in signal.iter().zip(&result) {
                    assert!(
                        (*a - *b).0.iter().all(|v| v.abs() < 1e-6),
                        "frame={n} ducc={ducc}"
                    );
                }
            }
        }
    }
}
