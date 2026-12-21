"""Native-rate, sample-major stem alignment and residual-preserving delta mixing."""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from numbers import Real

import numpy as np
from scipy import signal


STEM_ORDER = ('bass', 'drums', 'other', 'vocals')


def _audio(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] not in (1, 2):
        raise ValueError('INVALID_ARGUMENT: expected PCM [samples, 1 or 2]')
    return x


def resample_audio(x, src_sr, target_sr):
    """Resample mono/stereo PCM along the time axis, returning float64 PCM."""
    if min(src_sr, target_sr) <= 0:
        raise ValueError('INVALID_ARGUMENT: expected positive sample rates')
    ratio = Fraction(target_sr, src_sr).limit_denominator(1000)
    return signal.resample_poly(_audio(x).astype(np.float64, copy=False),
                                ratio.numerator, ratio.denominator, axis=0, window=('kaiser', 5.0))


def roundtrip_align(y, orig_len):
    """Centre-trim excess frames (odd extra at the end), or pad only the tail."""
    y = _audio(y)
    if orig_len < 0:
        raise ValueError('INVALID_ARGUMENT: negative frame count')
    extra = len(y) - orig_len
    if extra < 0:
        return np.pad(y, ((0, -extra), (0, 0)))
    start = extra // 2
    return y[start:start + orig_len]


def to_stereo(x):
    """Duplicate mono for two-channel models; leave stereo unchanged."""
    x = _audio(x)
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


def from_stereo(x, orig_channels):
    """Return two-channel model output in the original channel layout."""
    x = _audio(x)
    if x.shape[1] != 2 or orig_channels not in (1, 2):
        raise ValueError('INVALID_ARGUMENT: expected stereo and a mono/stereo target')
    return x.mean(axis=1, keepdims=True) if orig_channels == 1 else x


def bounded_number(name, value, low, high):
    """Validate a scalar DSP parameter without coercing strings or booleans."""
    if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
        raise ValueError(f'INVALID_ARGUMENT: {name} must be in [{low}, {high}]')
    return float(value)


def gain_factor(gain_db):
    """Return the linear factor for a bounded per-stem micro-rebalance."""
    db = bounded_number('gain_db', gain_db, -1.5, 1.5)
    return 1.0 if db == 0.0 else 10.0 ** (db / 20.0)


def check_stem_map(values, *, complete=False):
    """Reject unknown stems, and missing entries in a full separation."""
    if (not isinstance(values, Mapping) or set(values).difference(STEM_ORDER)
            or (complete and len(values) != len(STEM_ORDER))):
        raise ValueError('INVALID_ARGUMENT: invalid stem map')


def delta_recombine(x, stems, restored, gains_db=None):
    """Return (raw mix, all_skipped) using all four originals and sparse edits.

    The caller must copy the source bytes at zero output gain when all_skipped.
    A nonzero dB request is not identity even if its linear factor rounds to 1.
    """
    x = _audio(x)
    gains_db = {} if gains_db is None else gains_db
    check_stem_map(stems, complete=True)
    check_stem_map(restored)
    check_stem_map(gains_db)
    delta = None
    for name in STEM_ORDER:
        db = gains_db.get(name, 0.0)
        gain = gain_factor(db)
        stem = np.asarray(stems[name], dtype=np.float64)
        edit = np.asarray(restored.get(name, stem), dtype=np.float64)
        if stem.shape != x.shape or edit.shape != x.shape:
            raise ValueError(f'INVALID_ARGUMENT: misaligned {name} PCM')
        if db == 0.0 and np.array_equal(edit, stem):
            continue
        change = gain * edit - stem
        if delta is None:
            delta = change
        else:
            delta += change
    if delta is None:
        return x.copy(), True
    return x.astype(np.float64) + delta, False


def recombine_from_files(x, stem_paths, restored_map, gains_db=None):
    """Mix restored PCM against the same quantized FLACs used for stem DSP."""
    from rnext.album.pcm import decode

    check_stem_map(stem_paths, complete=True)
    stems = {}
    rate = None
    for name in STEM_ORDER:
        pcm, sr = decode(stem_paths[name])
        if rate is not None and rate != sr:
            raise ValueError('INVALID_ARGUMENT: mismatched stem sample rates')
        rate = sr
        stems[name] = pcm.astype(np.float64)
    return delta_recombine(x, stems, restored_map, gains_db)
