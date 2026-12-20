"""Warm-process wall times. Run from the checkout: PYTHONPATH=. python crates/mr-dsp/bench.py [python|rust]."""
from __future__ import annotations

import argparse
import hashlib
from statistics import median
from time import perf_counter

import numpy as np

RATE = 44100


def fixture(seconds, signal='chords'):
    """Stereo music with clipped attacks, or a continuously overloaded stress signal."""
    if signal == 'music':
        from research.corpus_synth import _clean_music_signal
        x = _clean_music_signal(503, RATE, seconds, percussive=True)
        clipped = x.clip(-.60, .60)
        return clipped, x != clipped
    t = np.arange(seconds * RATE) * (2 * np.pi / RATE)
    x = np.empty((len(t), 2))
    for channel, note in enumerate((220., 277.18)):
        phase = note * t + .2 * np.sin(4.7 * t)
        x[:, channel] = ((.48 + .13 * np.sin(1.3 * t)) * np.sin(phase)
                         + .26 * np.cos(1.502 * phase) + .12 * np.sin(5.01 * phase))
    clipped = x.clip(-.60, .60)
    return clipped, x != clipped


def measure(solve, x, mask):
    timings = []
    for _ in range(3):
        start = perf_counter()
        y, meta = solve(x, RATE, mask, iterations=400)
        elapsed = perf_counter() - start
        timings.append(elapsed)
        assert np.array_equal(y[~mask], x[~mask]) and np.any(y[mask] != x[mask])
        assert np.all(np.sign(x[mask]) * y[mask] >= np.abs(x[mask]))
        print(f"{elapsed:.6f}s {meta['solved_blocks']} blocks {hashlib.sha256(y).hexdigest()}", flush=True)
    return median(timings), y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', nargs='?', choices=['python', 'rust'])
    parser.add_argument('--signal', choices=['music', 'chords'], default='music')
    args = parser.parse_args()
    solvers = {}
    if args.backend != 'rust':
        from rnext.dsp import mastering
        solvers['python'] = mastering.multiscale_declip
    if args.backend != 'python':
        import mr_dsp
        solvers['rust'] = mr_dsp.multiscale_declip
    full, clipped = fixture(180, args.signal)
    warm, warm_mask = fixture(1)
    for solve in solvers.values():
        solve(warm, RATE, warm_mask, iterations=400)
    below_target = []
    for seconds in (30, 180):
        x, mask = full[:seconds * RATE], clipped[:seconds * RATE]
        print(f'{seconds}s, {mask.sum()} clipped, input {hashlib.sha256(x).hexdigest()}', flush=True)
        results = {name: measure(solve, x, mask) for name, solve in solvers.items()}
        times = {key: value[0] for key, value in results.items()}
        print('median seconds:', times, flush=True)
        if len(results) == 2:
            error = np.max(np.abs(results['python'][1] - results['rust'][1]))
            ratio = times['python'] / times['rust']
            print('speedup:', ratio, 'max absolute error:', error, flush=True)
            assert error <= 1e-6
            if ratio < 5:
                below_target.append(seconds)
    if below_target:
        raise AssertionError(f'below 5x speedup at durations {below_target}')
