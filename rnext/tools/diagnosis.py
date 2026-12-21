"""Read-only v5 evidence and candidate measurements on native [samples, channels] PCM."""
from __future__ import annotations

import numpy as np

from rnext.album import quality, screening
from rnext.dsp import mastering, rust_backend
from rnext.dsp.album_profiler import dynamics_metrics, integrated_lufs, spectrum_db
from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.contour import true_peak_dbfs


def _energy(x: np.ndarray, sr: int) -> np.ndarray:
    native, _ = rust_backend.selected()
    if native is not None:
        return native.block_stats(np.ascontiguousarray(x, dtype=np.float64), sr)[0]
    hop = round(.1 * sr)
    starts = np.arange(0, len(x), hop)
    power = np.add.reduceat(np.square(x, dtype=np.float64), starts, axis=0)
    return power.sum(axis=1) / (x.shape[1] * np.minimum(hop, len(x) - starts))


LIMITED_DR14_MAX = 7.0
LIMITED_CREST_DB_MAX = 10.5
LIMITED_CEILING_DENSITY = 0.005
LIMITED_HOT_CEILING_DENSITY = 0.0015
LIMITED_HOT_TP_DBFS_MIN = -1.0


def _active_windows(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 100 ms energy, frame starts, channel-sample sizes, and active mask."""
    if not len(x):
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_i, empty_i, np.empty(0, dtype=bool)
    hop = round(.1 * sr)
    starts = np.arange(0, len(x), hop)
    sizes = np.minimum(hop, len(x) - starts) * x.shape[1]
    energy = _energy(x, sr)
    rms = np.sqrt(energy)
    active = rms >= np.percentile(rms, 95) * 10**(-9.0/20)
    return energy, starts, sizes, active


def near_ceiling_density(x: np.ndarray, sr: int, *, _windows=None) -> float:
    """Fraction of active loud-window channel samples within 0.5 dB of peak."""
    if not len(x):
        return 0.
    peak = max(abs(float(x.min())), abs(float(x.max())))
    if not peak:
        return 0.
    _, starts, sizes, active = _active_windows(x, sr) if _windows is None else _windows
    denom = int(sizes[active].sum())
    if not denom:
        return 0.
    near = np.abs(x, dtype=np.float64) >= peak * 10**(-.5/20)
    counts = np.add.reduceat(near, starts, axis=0)
    return int(counts[active].sum()) / denom


def active_crest_db(x: np.ndarray, sr: int, *, _windows=None) -> float:
    """Peak-to-RMS ratio (dB) over active loud 100 ms windows, avoiding intro dilution."""
    if not len(x):
        return 0.
    peak = max(abs(float(x.min())), abs(float(x.max())))
    if not peak:
        return 0.
    energy, _, _, active = _active_windows(x, sr) if _windows is None else _windows
    if not active.any():
        return 0.
    rms = float(np.sqrt(energy[active].mean()))
    return float(20 * np.log10(peak / rms)) if rms > 0 else 0.


def limited_evidence(dr14: float | None, crest_db: float, near_ceiling_density: float,
                     tp_dbfs: float | None = None) -> bool:
    """The v5.1 expansion gate calibrated on active loud windows.

    Low DR alone is never a diagnosis. Require finite DR14 < 7.0 and active crest < 10.5 dB,
    plus either heavy ceiling saturation (>= 0.005 at any level) or a hot master
    reaching >= -1.0 dBTP with sustained active ceiling density (>= 0.0015).
    """
    if (dr14 is None or not np.isfinite(dr14) or not np.isfinite(crest_db)
            or not np.isfinite(near_ceiling_density)
            or not (dr14 < LIMITED_DR14_MAX and crest_db < LIMITED_CREST_DB_MAX)):
        return False
    if near_ceiling_density >= LIMITED_CEILING_DENSITY:
        return True
    return bool(tp_dbfs is not None and np.isfinite(tp_dbfs) and tp_dbfs >= LIMITED_HOT_TP_DBFS_MIN
                and near_ceiling_density >= LIMITED_HOT_CEILING_DENSITY)


def pumping_p95_db(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """95th percentile of relative gain jumps across adjacent active 100 ms frames."""
    src, dst = _energy(x, sr), _energy(y, sr)
    active = src > max(1e-12, src.max() * 1e-6)
    gain = 10 * np.log10(np.maximum(dst, 1e-24) / np.maximum(src, 1e-24))
    jumps = abs(np.diff(gain))[active[:-1] & active[1:]]
    return float(np.percentile(jumps, 95)) if jumps.size else 0.


def peak_dbfs(x: np.ndarray, sr: int) -> float:
    native, _ = rust_backend.selected()
    if native is None:
        return true_peak_dbfs(x, sr)
    meters = native.true_peak_oversampled(np.ascontiguousarray(x, dtype=np.float64), sr)
    if (meters.keys() != {'poly4_dbfs', 'kaiser8_dbfs', 'seam16_dbfs'}
            or not all(np.isfinite(v) for v in meters.values())):
        raise ValueError('invalid native peak readings')
    return max(meters.values())


def clip_mask(x: np.ndarray, sr: int, bits: int) -> tuple[np.ndarray, int]:
    """Use the same plateau extension and sinusoid veto as the v4 album path."""
    raw, _ = detect_hard_clip_v2(x, sr, bits=bits)
    raw = quality._extend_plateaus(x, sr, bits, raw)
    return mastering.supported_peaks(x, sr, bits, raw), int(raw.sum())


def _dynamics(x, sr):
    row = dynamics_metrics(x, sr)
    dr = row['dr'] if np.isfinite(row['dr']) and np.any(x) else None
    return dr, row['crest_db']


def _side_ratio(x):
    if x.shape[1] == 1:
        return 0.
    total = np.einsum('ij,ij->', x, x, dtype=np.float64)
    cross = np.einsum('i,i->', x[:, 0], x[:, 1], dtype=np.float64)
    return float(.5 - cross / total) if total > 0 else 0.


def _recommended(x, sr, seconds):
    # Earliest maximum on the same one-second grid as agent_tune.climax_start.
    n = len(x) // sr
    start = 0
    if n > seconds:
        blocks = x[:n*sr].reshape(n, sr, -1)
        energy = np.einsum('ijk,ijk->i', blocks, blocks, dtype=np.float64)
        start = sr * int(np.argmax(np.convolve(energy, np.ones(seconds), mode='valid')))
    return {'start': start, 'end': min(len(x), start + seconds * sr)}


def diagnose(x: np.ndarray, sr: int, bits: int) -> dict:
    """Return the v5 gates plus recommended half-open windows in native sample units."""
    screen = screening.cutoff_evidence(x, sr)
    mask, raw = clip_mask(x, sr, bits)
    supported = int(mask.sum())
    dc = quality.persistent_dc(x, sr)
    has_dc = any(abs(v) > 0.0 for v in dc)
    dr14, crest = _dynamics(x, sr)
    windows = _active_windows(x, sr)
    act_crest = active_crest_db(x, sr, _windows=windows)
    density = near_ceiling_density(x, sr, _windows=windows)
    tp = peak_dbfs(x, sr)
    limited = limited_evidence(dr14, act_crest, density, tp_dbfs=tp)
    return {
        'transcode_screen': {'flagged': screen['suspect'], 'cutoff_hz': screen.get('edge_hz'),
                             'image_detected': screen.get('reason') == 'resampling_image',
                             'reason': screen.get('reason', 'lossy_cutoff' if screen['suspect'] else None)},
        'clip_diagnosis': {'raw_masked': raw, 'supported_masked': supported,
                           'ambiguous_samples': raw - supported, 'hard_clip_evidence': supported > 0,
                           'dc': dc, 'has_persistent_dc': has_dc},
        'dynamics': {'dr14': dr14, 'crest_db': crest, 'active_crest_db': act_crest, 'lufs': integrated_lufs(x, sr),
                     'tp_dbfs': tp, 'near_ceiling_density': density, 'limited_evidence': limited},
        'stereo': {'lr_corr': quality.correlation(x), 'side_ratio': _side_ratio(x)},
        'recommended_excerpts': {'climax_30s': _recommended(x, sr, 30),
                                 'worst_clip_15s': _recommended(mask, sr, 15)},
        'v5_preserve': not (supported or has_dc or limited),
    }


def metrics(x: np.ndarray, y: np.ndarray, sr: int) -> dict:
    """Measure the reopened candidate, not the solver's unquantized proposal."""
    dr, crest = _dynamics(x, sr)
    out_dr, out_crest = _dynamics(y, sr)
    corr, out_corr = quality.correlation(x), quality.correlation(y)
    return {'dr14_delta': out_dr - dr if None not in (dr, out_dr) else None,
            'crest_delta': out_crest - crest, 'tp_dbfs': peak_dbfs(y, sr),
            'spectral_drift_db': float(np.max(abs(spectrum_db(x, sr) - spectrum_db(y, sr)))),
            'corr_delta': out_corr - corr if None not in (corr, out_corr) else None,
            'side_delta': _side_ratio(y) - _side_ratio(x), 'pumping_p95_db': pumping_p95_db(x, y, sr),
            'spikes': int(np.count_nonzero(np.max(abs(np.diff(y, axis=0)), axis=1) > .95)),
            'clips': int(np.count_nonzero(abs(y) >= 1))}
