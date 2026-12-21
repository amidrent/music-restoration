"""Deterministic CPU fidelity checks on the final decoded stem or Apollo delivery."""
from __future__ import annotations

import numpy as np
from scipy import signal

from rnext.dsp.stereo_safety import stereo_lr_correlation


_THRESHOLDS = {
    "stem": {
        "max_lag_ms": 1.0, "min_onset_r": 0.90, "min_chroma_cos": 0.97,
        "max_obs_band_rms_db": 1.0, "max_stereo_corr_delta": 0.02,
    },
    "apollo": {
        "max_lag_ms": 2.0, "min_onset_r": 0.82, "min_chroma_cos": 0.90,
        "max_obs_band_rms_db": 1.5, "max_stereo_corr_delta": 0.06,
    },
}
_FFT_SIZE = 4096


def _check_mode(mode):
    if not isinstance(mode, str) or mode not in _THRESHOLDS:
        raise ValueError(f"invalid anti-hallucination mode: {mode!r}")


def _report(mode, *, metrics=None, error=None, skipped_identity=False):
    limits = _THRESHOLDS[mode]
    reasons = [error] if error else []
    values = {}
    for key, value in (metrics or {}).items():
        if value is None or not np.isfinite(value):
            values[key] = None
            reasons.append(f"undefined_{key}")
            continue
        values[key] = float(value)
        if key.startswith("lag_") and abs(value) > limits["max_lag_ms"]:
            reasons.append(key)
        elif key == "onset_r" and value < limits["min_onset_r"]:
            reasons.append(key)
        elif key == "chroma_cos" and value < limits["min_chroma_cos"]:
            reasons.append(key)
        elif key == "obs_band_rms_db" and value > limits["max_obs_band_rms_db"]:
            reasons.append(key)
        elif key == "corr_delta" and value > limits["max_stereo_corr_delta"]:
            reasons.append(key)
    return {"passed": not reasons, "skipped_identity": skipped_identity, "mode": mode,
            "metrics": values, "thresholds": limits.copy(), "reasons": reasons}


def _frames(z, size, hop):
    return np.lib.stride_tricks.sliding_window_view(z, size)[::hop]


def _rms(frames):
    return np.sqrt(np.einsum("ij,ij->i", frames, frames) / frames.shape[1])


def _active(ref_rms):
    return ref_rms >= np.percentile(ref_rms, 95) * 0.1  # -20 dB in amplitude


def _pearson(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return np.corrcoef(a, b)[0, 1]


def _lag_ms(x, y, radius, ms_per_hop):
    """Signed delivery delay, positive when y lags x."""
    # Normalize each overlap separately: zero padding biases slow envelopes toward zero lag.
    cc = {}
    for lag in range(-radius, radius + 1):
        lo, hi = max(0, -lag), min(len(x), len(x) - lag)
        r = _pearson(x[lo:hi], y[lo+lag:hi+lag])
        if r is not None:
            if not np.isfinite(r):
                return None
            cc[lag] = r
    if not cc:
        return None
    # Periodic envelopes can tie at multiple lags to floating-point precision.
    peak = max(cc.values())
    lag = min((k for k, r in cc.items() if peak - r <= 1e-12), key=abs)
    if peak < 1 - 1e-12 and lag - 1 in cc and lag + 1 in cc:
        left, right = cc[lag - 1], cc[lag + 1]
        curvature = left - 2 * cc[lag] + right
        if curvature < 0 and cc[lag] >= max(left, right):
            lag += 0.5 * (left - right) / curvature
    return lag * ms_per_hop


def _onset_r(x_rms, y_rms, active):
    def attacks(rms):
        # Mask the destination frame, preserving attacks out of silence.
        return np.maximum(0, np.diff(np.log1p(100 * rms)))[active[1:]]

    return _pearson(attacks(x_rms), attacks(y_rms))


def _chroma_cos(x, y, sr):
    hop = round(sr * 0.1)
    xf, yf = _frames(x, _FFT_SIZE, hop), _frames(y, _FFT_SIZE, hop)
    active = np.flatnonzero(_active(_rms(xf)))
    window = signal.windows.hann(_FFT_SIZE, sym=False)
    freq = np.fft.rfftfreq(_FFT_SIZE, 1 / sr)
    band = (freq >= 80) & (freq <= 4000)
    classes = np.rint(69 + 12 * np.log2(freq[band] / 440)).astype(int) % 12

    def chroma(frame):
        power = abs(np.fft.rfft(frame * window)[band]) ** 2
        return np.bincount(classes, weights=power, minlength=12)

    similarities = []
    for i in active:
        a, b = chroma(xf[i]), chroma(yf[i])
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if not np.isfinite(norm) or norm == 0:
            return None
        similarities.append(np.clip((a @ b) / norm, 0, 1))
    return np.median(similarities) if similarities else None


def _band_power(z, sr, upper, gain=1.0):
    # Bound Welch's FFT workspace even on full tracks. Adjacent batches share
    # the half-window overlap; weight each mean by its actual window count.
    hop = _FFT_SIZE // 2
    windows = 1 + (len(z) - _FFT_SIZE) // hop
    total = 0.0
    for start in range(0, windows, 256):
        count = min(256, windows - start)
        block = z[start*hop:(start+count+1)*hop] / gain
        freq, psd = signal.welch(block, fs=sr, window="hann", nperseg=_FFT_SIZE, noverlap=hop)
        total += count * psd[(freq >= 100) & (freq <= upper)].sum()
    return total * (sr / _FFT_SIZE) / windows


def _corr_delta(x, y):
    if x.shape[1] == 1:
        return 0.0
    if any(np.ptp(channel) == 0 for pcm in (x, y) for channel in pcm.T):
        return None
    a, b = stereo_lr_correlation(x), stereo_lr_correlation(y)
    return abs(a - b) if a is not None and b is not None else None


def _measure_mono(xm, ym, sr, upper, hop, radius):
    block = round(sr * 0.01)
    xr, yr = (_rms(_frames(z, block, block)) for z in (xm, ym))
    active = _active(xr)
    ref, delivered = np.median(xr[active]), np.median(yr[active])
    gain = delivered / ref if ref > 0 and delivered > 0 else None
    gap = None
    if gain is not None and np.isfinite(gain) and gain > 0:
        px, py = _band_power(xm, sr, upper), _band_power(ym, sr, upper, gain)
        if px > 0 and py > 0:
            gap = abs(10 * np.log10(py / px))

    xe, ye = (_rms(_frames(z, hop, hop)) for z in (xm, ym))
    ms_per_hop = 1000 * hop / sr
    lags = {"lag_ms": _lag_ms(xe, ye, radius, ms_per_hop)}
    for label, a, b in zip(("start", "middle", "end"), np.array_split(xe, 3), np.array_split(ye, 3)):
        lags[f"lag_{label}_ms"] = _lag_ms(a, b, radius, ms_per_hop)
    return {"g_align": gain, **lags, "onset_r": _onset_r(xr, yr, active),
            "chroma_cos": _chroma_cos(xm, ym, sr), "obs_band_rms_db": gap}


def anti_hallucination(x, y_delivered, sr, *, mode="stem", cutoff_hz=None, identity=False):
    """Compare identically shaped PCM (N,), (N, 1) or (N, 2); return a JSON-ready report.

    ``lag_ms`` is global; each signed third-track lag independently gates delivery.
    Identity is a request to skip analysis, never a claim trusted without proof.
    """
    _check_mode(mode)
    x, y = np.asarray(x), np.asarray(y_delivered)
    if any(z.ndim not in (1, 2) or (z.ndim == 2 and z.shape[1] not in (1, 2)) for z in (x, y)):
        return _report(mode, error="invalid_pcm_shape")
    if x.shape != y.shape:
        return _report(mode, error="shape_mismatch")
    if not x.size:
        return _report(mode, error="empty_pcm")
    if any(z.dtype.kind not in "fiu" or not np.isfinite(z).all() for z in (x, y)):
        return _report(mode, error="invalid_or_nonfinite_pcm")
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        return _report(mode, error="invalid_sample_rate")
    sr = int(sr)
    if cutoff_hz is not None and (
        isinstance(cutoff_hz, (bool, np.bool_))
        or not isinstance(cutoff_hz, (float, int, np.floating, np.integer))
        or not np.isfinite(cutoff_hz)
    ):
        return _report(mode, error="invalid_observed_band")
    upper = min(cutoff_hz or 16000.0, 0.9 * sr / 2)
    if upper <= 100:
        return _report(mode, error="invalid_observed_band")
    if identity and np.array_equal(x, y):
        return _report(mode, skipped_identity=True)
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    hop = max(1, sr // 1000)
    radius = sr // (20 * hop)  # ±50 ms
    # Even at ±50 ms each third needs at least 3 points: a two-point |r| is always 1.
    if len(x) < max(_FFT_SIZE, 3 * (radius + 3) * hop):
        return _report(mode, error="too_short")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            xm, ym = x.mean(axis=1, dtype=np.float64), y.mean(axis=1, dtype=np.float64)
            if not xm.any() or not ym.any():
                return _report(mode, error="silent_mono_sum")
            metrics = _measure_mono(xm, ym, sr, upper, hop, radius)
            metrics["corr_delta"] = _corr_delta(x, y)
    except FloatingPointError as exc:
        return _report(mode, error=f"nonfinite_metric: {exc}")
    return _report(mode, metrics=metrics)


def verify_file_pair(source_path, candidate_path, *, mode="stem", cutoff_hz=None, identity=False):
    """Reopen two native-rate files and return the PCM gate report; decoding errors propagate."""
    from rnext.album.pcm import decode

    _check_mode(mode)
    x, sr = decode(source_path)
    y, delivered_sr = decode(candidate_path)
    if sr != delivered_sr:
        return _report(mode, error="sample_rate_mismatch")
    return anti_hallucination(x, y, sr, mode=mode, cutoff_hz=cutoff_hz, identity=identity)
