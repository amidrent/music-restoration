"""Screen native PCM for lossy cutoffs and coherent resampling images."""
from __future__ import annotations

import numpy as np
from scipy import fft, signal


def _resampling_image(x, sr, *, edge_bins=16):
    """Look for a faint, phase-locked mirror about an earlier Nyquist frequency.

    An image left by interpolation from rate R has energy at R - f that
    follows the conjugate of the audio at f. A quiet treble roll-off alone
    has no such relationship. Two deliberately shifted controls reject
    broadband correlations from isolated attacks and periodic signals.
    """
    if sr < 88200 or sr % 25 or len(x) < sr:
        return None
    # 80 ms windows give 12.5 Hz bins. The 40 ms hop spans an integer
    # number of samples on both suspected input clocks.
    hop = sr // 25
    samples = x[:min(sr*6, 1_250_000)]
    if len(samples) < 25*hop:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, 2*hop, axis=0)[::hop]
    # Keep low-level mirrors above the FFT's rounding floor.
    window = signal.windows.blackmanharris(2*hop, sym=False)
    spectrum = fft.rfft(frames * window)
    for rate in (44100, 48000):
        clock = 2*(rate // 25)
        # A 200 Hz guard at DC and the high-rate Nyquist frequency fits
        # both 100 Hz offsets and the window's 50 Hz main-lobe half-width.
        # Retain low harmonics, leaving 1.2 kHz for the transition band.
        bins = np.arange(max(edge_bins, clock - hop + edge_bins), clock//2 - 96)
        direct = spectrum[:, :, bins]
        per_frame = np.sum(abs(direct)**2, axis=1)
        energy = per_frame.sum(axis=0)
        # Effective number of active windows. A single broadband transient
        # can give a large coherence score even at unrelated frequencies.
        active = energy**2 / np.maximum(np.sum(per_frame**2, axis=0), 1e-40)

        def coherence(shift):
            mirror = spectrum[:, :, clock - bins + shift]
            power = np.sum(abs(mirror)**2, axis=(0, 1))
            # No complex conjugation here because the image is reversed.
            cross = abs(np.sum(direct * mirror, axis=(0, 1)))**2
            return cross / np.maximum(energy * power, 1e-40), power / np.maximum(energy, 1e-20)

        score, ratio = coherence(0)
        support = (score > .5) & (ratio < 1e-3) & (ratio > 1e-14) & (active >= 4)
        if support.sum() < 32:
            continue
        controls = np.maximum(coherence(-8)[0], coherence(8)[0])  # ±100 Hz
        width = float(np.count_nonzero(support & (controls < .25)) * 12.5)
        if width >= 400:
            return {"reason": "resampling_image", "prior_rate_hz": rate, "coherent_width_hz": width}
    return None


def cutoff_evidence(x, sr):
    """Flag sustained steep low-pass walls, not just a naturally dark recording.

    Pool channel powers and require a broadband shoulder before the edge.
    The result is an ancestry warning, never proof of a particular encoder.
    """
    if sr < 32000 or len(x) < 4096:
        return {"suspect": False, "reason": "insufficient_bandwidth_or_duration"}
    size = 4096 if sr <= 48000 else 8192
    bins, power = signal.welch(x, sr, nperseg=min(size, len(x)), axis=0, detrend=False)
    average = np.mean(power, axis=1)
    levels = 10 * np.log10(np.maximum(average, 1e-24))
    floor = float(np.median(levels[(bins >= 1000) & (bins < 8000)]))
    best = {"suspect": False, "drop_db": 0., "edge_hz": None}
    if floor < -135 or floor < float(levels.max()) - 78:
        return {**best, "reason": "sparse_or_quiet"}
    for edge in range(10500, min(24500, sr // 2 - 1400), 250):
        before = levels[(bins >= edge - 1800) & (bins < edge - 300)]
        after = levels[(bins >= edge + 600) & (bins < min(sr//2 - 100, edge + 4500))]
        if len(after) < 10:
            continue
        shoulder = float(np.percentile(before, 25))
        drop = shoulder - float(np.percentile(after, 90))
        if (shoulder > floor - 38 and drop > best["drop_db"]
                and float(np.percentile(levels[bins > edge + 700], 95)) < shoulder - 30):
            best = {"suspect": drop > 40 and (edge <= 19250 or sr > 48000),
                    "drop_db": round(drop, 2), "edge_hz": edge}
    if not best["suspect"]:
        image = _resampling_image(x, sr)
        if image:
            return {**best, "suspect": True, **image}
    return best
