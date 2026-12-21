"""Evidence-gated, deterministic CPU repairs for native mono/stereo stems."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import signal

from rnext.dsp import mastering, multiband_expand, rust_backend
from rnext.dsp.album_profiler import BAND_EDGES, pcm64
from rnext.dsp.stems import STEM_ORDER, bounded_number, check_stem_map, delta_recombine, gain_factor
from rnext.tools import diagnosis


# Low edge, high edge, minimum excess and maximum two-pass cut (dB).
_MUD = {'bass': (160, 350, 3.0, 2.0), 'other': (220, 400, 2.5, 1.5)}
_TOOLS = {
    'declip': (('drums', 'bass', 'other'), ()),
    'transient_expand': (('drums', 'other'), ('strength',)),
    'de_ess': (('vocals',), ('max_reduction_db',)),
    'de_mud': (tuple(_MUD), ('cut_db',)),
}


def _check_recipe(stem, recipe, profile):
    if profile.get('v5_preserve'):
        raise ValueError('UNSUPPORTED_EDIT: v5_preserve track')
    if (stem not in STEM_ORDER or not isinstance(recipe, Mapping)
            or recipe.keys() - _TOOLS.keys() - {'gain_db'}):
        raise ValueError('INVALID_ARGUMENT: unknown stem or recipe')
    for tool, (allowed, fields) in _TOOLS.items():
        if tool not in recipe:
            continue
        if stem not in allowed:
            raise ValueError(f'UNSUPPORTED_EDIT: {tool} on {stem}')
        params = recipe[tool]
        if not isinstance(params, Mapping) or set(params).difference(fields):
            raise ValueError(f'INVALID_ARGUMENT: invalid {tool} parameters')
    for tool, section, evidence in [('declip', 'clip_diagnosis', 'hard_clip_evidence'),
                                    ('transient_expand', 'dynamics', 'limited_evidence')]:
        row = profile.get(section)
        if tool in recipe and (not isinstance(row, Mapping) or row.get(evidence) is not True):
            raise ValueError(f'UNSUPPORTED_EDIT: {tool} requires {evidence}')
    return gain_factor(recipe.get('gain_db', 0.0))


def _zero_phase(sos, x):
    # Cap SciPy's default padding for excerpts shorter than the filter pad.
    return signal.sosfiltfilt(sos, x, axis=0, padlen=min(3 * (2 * len(sos) + 1), len(x) - 1))


def _de_ess(x, sr, reduction):
    high = 9000 if sr > 18000 else .99 * sr / 2
    if high <= 4500:
        return x
    sos = signal.butter(4, (4500, high), btype='bandpass', fs=sr, output='sos')
    band = _zero_phase(sos, x)
    hop = round(.010 * sr)
    starts = np.arange(0, len(x), hop)
    sizes = np.minimum(hop, len(x) - starts)

    def rms(pcm):
        # One linked detector, including anti-phase stereo and the partial tail.
        energy = np.einsum('ij,ij->i', pcm, pcm)
        return np.sqrt(np.add.reduceat(energy, starts) / (sizes * pcm.shape[1]))

    total = rms(x)
    active = total >= np.percentile(total, 90) * 10.0 ** (-15 / 20)
    ratio = rms(band) / np.maximum(total, 1e-12)
    drive = np.where(active, np.clip((ratio - .25) / .35, 0., 1.), 0.)
    if not drive.any():
        return x
    gains = 10.0 ** (-reduction * drive / 20.0)
    attack, release = np.exp(-hop / (sr * np.array([.003, .040])))
    previous = 1.0
    for index, target in enumerate(gains):
        coeff = attack if target < previous else release
        previous = gains[index] = target + coeff * (previous - target)
    centres = starts + (sizes - 1) / 2
    envelope = np.interp(np.arange(len(x)), centres, gains)
    return x - band + envelope[:, None] * band


def _excess_db(x, sr, low, high):
    """Compare RMS at exact band edges to the median of the 30-band grid."""
    # Average channel power, not the waveform. Batch the Welch windows so the
    # temporary spectra do not scale with track duration.
    nfft = max(16384, 2 ** int(np.ceil(np.log2(sr / 5))))
    frame = min(nfft, len(x))
    hop = frame - frame // 2
    power = np.zeros(nfft // 2 + 1)
    starts = list(range(0, len(x) - frame + 1, 32 * hop))
    if (len(x) - frame) % hop:
        starts.append(len(x) - frame)  # Include the tail without a zero-padding edge.
    for start in starts:
        block = x[start:start + 31 * hop + frame]
        # Suppress sidelobes from isolated fundamentals just outside the mud band.
        freqs, spectrum = signal.welch(block, fs=sr, axis=0, window='blackmanharris',
                                       nperseg=frame, nfft=nfft, noverlap=frame // 2, detrend=False)
        power += spectrum.sum(axis=1) * (1 + (len(block) - frame) // hop)
    # Mean power per bin makes differently sized bands comparable. Use the
    # profiler's -100 dB relative floor so FFT roundoff is never evidence.
    power /= max(float(power.sum()), 1e-300)

    def level(lo, hi):
        left, right = np.searchsorted(freqs, (lo, hi))
        return 10 * np.log10(max(float(power[left:right].mean()), 1e-10))

    reference = [level(lo, hi) for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:])
                 if lo >= 100 and hi <= min(4000, sr / 2)]
    return level(low, high) - np.median(reference)


def _de_mud(x, sr, stem, cut):
    low, high, threshold, _ = _MUD[stem]
    if _excess_db(x, sr, low, high) < threshold:
        return x
    # RBJ peaking EQ, Q=1.4. filtfilt doubles dB, so design for half the cut.
    omega = 2 * np.pi * np.sqrt(low * high) / sr
    alpha = np.sin(omega) / (2 * 1.4)
    a = 10.0 ** (-cut / 80.0)
    mid = -2 * np.cos(omega)
    sos = np.array([[1 + alpha * a, mid, 1 - alpha * a, 1 + alpha / a, mid, 1 - alpha / a]])
    return _zero_phase(sos / sos[0, 3], x)


def apply_stem_recipe(stem_name, stem_pcm, sr, bits, recipe, *, parent_profile, backend='rust'):
    """Return one repaired [samples, channels] stem, including its requested gain."""
    gain = _check_recipe(stem_name, recipe, parent_profile)
    # Check every bound before entering a potentially expensive declip solve.
    strength = reduction = cut = 0.
    if 'transient_expand' in recipe:
        strength = bounded_number('strength', recipe['transient_expand'].get('strength'), 0., .5)
    if 'de_ess' in recipe:
        reduction = bounded_number('max_reduction_db', recipe['de_ess'].get('max_reduction_db', 3.), 0., 3.5)
        if not reduction:
            raise ValueError('INVALID_ARGUMENT: max_reduction_db must be positive')
    if 'de_mud' in recipe:
        limit = _MUD[stem_name][3]
        cut = bounded_number('cut_db', recipe['de_mud'].get('cut_db', limit), 0., limit)

    source = y = pcm64(stem_pcm, sr)
    if 'declip' in recipe:
        mask, _ = diagnosis.clip_mask(source, sr, bits)
        if mask.any():
            if backend != 'rust':
                raise ValueError('UNSUPPORTED_EDIT: v5_tuned declip requires Rust')
            with rust_backend.use_backend(backend, schedule='v5_tuned'):
                y, _ = mastering.multiscale_declip(source, sr, mask)
    if strength:
        native = rust_backend.get_backend(backend)
        expand = multiband_expand.expand if native is None else native.transient_expand
        y = np.ascontiguousarray(y)
        y = expand(y, y, sr, strength=strength)
    if reduction:
        y = _de_ess(y, sr, reduction)
    if cut:
        y = _de_mud(y, sr, stem_name, cut)
    if recipe.get('gain_db', 0.0) != 0.0:
        return gain * y
    return stem_pcm.copy() if y is source else y


def apply_album_stem_recipes(x, stems, sr, bits, stem_recipes, *, parent_profile, backend='rust'):
    """Return (raw mix, all_skipped, details); delivery trim belongs to the caller."""
    check_stem_map(stems, complete=True)
    check_stem_map(stem_recipes)
    restored, gains, details = {}, {}, {}
    for name in STEM_ORDER:
        recipe = stem_recipes.get(name, {})
        if not isinstance(recipe, Mapping):
            raise ValueError(f'INVALID_ARGUMENT: invalid {name} recipe')
        # Keep dB requests distinct from PCM changes through the identity check.
        tools = dict(recipe)
        db = gains[name] = tools.pop('gain_db', 0.0)
        gain_factor(db)
        if db != 0.0 and parent_profile.get('v5_preserve'):
            raise ValueError('UNSUPPORTED_EDIT: v5_preserve track')
        if tools:
            restored[name] = apply_stem_recipe(name, stems[name], sr, bits, tools,
                                               parent_profile=parent_profile, backend=backend)
        changed = db != 0.0 or (name in restored and not np.array_equal(restored[name], stems[name]))
        details[name] = {'gain_db': float(db), 'tools': [tool for tool in _TOOLS if tool in tools],
                         'changed': changed}
    y, skipped = delta_recombine(x, stems, restored, gains)
    return y, skipped, details
