"""Offline stereo-linked transient expansion with a four-band attack detector."""
import numpy as np
from scipy import signal

from rnext.dsp.album_profiler import BAND_EDGES, pcm64, spectrum_db


CROSSOVERS = (140., 800., 4500.)
ANCHOR_DB = .8
MAX_BOOST_DB = 9.5
HARD_BOOST_CAP_DB = 11.5


def split_bands(x, sr):
    """Complementary bands, in order of increasing frequency. Sum equals input.

    Differences of nested zero-phase lowpasses avoid independent crossover
    phase rotations. A crossover above Nyquist leaves its upper bands empty.
    """
    previous = 0.
    for freq in CROSSOVERS:
        if freq < sr / 2:
            sos = signal.butter(2, freq, fs=sr, output='sos')
            low = signal.sosfiltfilt(sos, x, axis=0, padlen=min(15, len(x)-1))
        else:
            low = x
        yield low - previous
        previous = low
    yield x - previous


def _band_blocks(x, sr, hop):
    # Bound the detector workspace per album worker. Discard filter edges.
    block = 1024 * hop
    halo = round(.08 * sr)  # >45 time constants at the lowest crossover
    for start in range(0, len(x), block):
        end = min(start + block, len(x))
        lo, hi = max(0, start-halo), min(len(x), end+halo)
        yield start, end, [b[start-lo:end-lo] for b in split_bands(x[lo:hi], sr)]


def _attack_gains(x, sr, hop, strength, max_boost_db=MAX_BOOST_DB, hard_cap_db=HARD_BOOST_CAP_DB):
    frames = np.empty((4, (len(x)+hop-1)//hop))
    for start, end, bands in _band_blocks(x, sr, hop):
        offsets = np.arange(0, end-start, hop)
        for i, band in enumerate(bands):
            energy = np.mean(band**2, axis=1)
            frames[i, start//hop:start//hop + len(offsets)] = (
                np.add.reduceat(energy, offsets) / np.minimum(hop, len(band)-offsets))
    # Channel-linked RMS follows energy, not waveform polarity. A causal
    # background estimate cannot anticipate and cancel the onset of a drum.
    decay = np.exp(-hop / (.085 * sr))
    slow, _ = signal.lfilter([1-decay], [1., -decay], frames, zi=decay*frames[:, :1])
    floor = np.maximum(1e-20, frames.max(axis=1, keepdims=True)*1e-5)
    onsets = np.clip(10*np.log10((frames+floor)/(slow+floor)) - 1.5, 0., 12.)
    # Reject crossover leakage: an isolated voice must not trigger a broadband
    # attack just because its low-level skirts follow the same syllables.
    share = frames / np.maximum(1e-20, frames.sum(axis=0))
    onsets *= np.clip((share - .001) / .009, 0., 1.)
    coincidence = np.minimum(np.maximum(onsets[0], onsets[3]), np.sort(onsets, axis=0)[-2])
    # Undo bus limiting with one broadband lift. Boosting individual bands
    # instead can detach the kick from guitars and change L/R correlation.
    gain_db = strength * max_boost_db * np.tanh(1.85 * coincidence / max_boost_db)
    return np.minimum(hard_cap_db, gain_db)


def _smooth_interp(length, centres, values):
    """C1 smoothstep on a uniform frame grid, constant outside the centres."""
    if len(values) == 1:
        return np.full(length, float(values[0]), dtype=np.float64)
    pos = np.clip((np.arange(length) - centres[0]) / (centres[1] - centres[0]),
                  0., len(values) - 1.)
    lo = np.minimum(np.floor(pos).astype(np.intp), len(values) - 2)
    u = pos - lo
    u = u * u * (3. - 2. * u)
    return values[lo] + u * (values[lo + 1] - values[lo])


def _match_rms(x, reference):
    energy = np.einsum('ij,ij->', x, x)
    if energy > 0:
        x *= np.sqrt(np.einsum('ij,ij->', reference, reference) / energy)
    return x


def spectral_anchor(source, y, sr, target=None):
    """Close the loop on measured level-independent 30-band power, not EQ gains."""
    target = spectrum_db(source, sr) if target is None else np.asarray(target, dtype=np.float64)
    if target.shape != (len(BAND_EDGES) - 1,) or not np.isfinite(target).all():
        raise ValueError('expected a finite 30-band spectral target')
    taps = 2 ** int(np.ceil(np.log2(sr/6))) + 1
    edges = BAND_EDGES[:-1]
    active = edges < sr/2
    centres = np.sqrt(edges[active] * np.minimum(BAND_EDGES[1:][active], sr/2))
    for _ in range(8):
        error = target - spectrum_db(y, sr)
        if np.max(abs(error)) <= ANCHOR_DB - .03:
            break
        db = np.clip(error[:len(centres)], -9., 9.)
        # Flat shelves at the ends; symmetric FIR convolution has no net delay.
        curve = 10 ** (np.r_[db[0], db, db[-1]] / 20)
        fir = signal.firwin2(taps, np.r_[0., centres, sr/2], curve, fs=sr)
        y = signal.oaconvolve(y, fir[:, None], mode='same', axes=0)
    else:
        # Very narrow tones cannot always be corrected without sidebands.
        # Back off processing rather than silently exceeding the tonal budget.
        y = _match_rms(y, source)
        for wet in (.75, .5, .25, .125, .0625, 0.):
            blend = wet*y + (1-wet)*source
            if np.max(abs(target - spectrum_db(blend, sr))) <= ANCHOR_DB - .03:
                y = blend
                break
        else:
            raise ValueError('spectral anchor exceeds the tonal budget')
    return _match_rms(y, source)


def expand(source, repaired, sr, strength=1.0, target=None, *,
           max_boost_db=MAX_BOOST_DB, hard_cap_db=HARD_BOOST_CAP_DB):
    """Apply one smooth gain to both channels of sample-major repaired PCM.

    The source supplies the tonal and RMS references, and is the exact output
    at zero strength. Legacy v3 recipes can drive the soft knee up to 1.5;
    the v5 tool limits strength to 1.0.
    """
    if not 0 <= strength <= 1.5:
        raise ValueError('strength must be in [0, 1.5]')
    if not 0 < max_boost_db <= MAX_BOOST_DB or not 0 < hard_cap_db <= HARD_BOOST_CAP_DB:
        raise ValueError('invalid transient boost limits')
    if source.shape != repaired.shape:
        raise ValueError('source and repaired PCM shapes must match')
    if strength == 0.:
        return source.copy()
    source, repaired = pcm64(source, sr), pcm64(repaired, sr)
    hop = max(1, round(.004 * sr))
    gains_db = _attack_gains(repaired, sr, hop, strength, max_boost_db, hard_cap_db)
    centres = np.arange(len(gains_db))*hop + (hop-1)/2
    envelope = 10 ** (_smooth_interp(len(repaired), centres, gains_db) / 20)
    return spectral_anchor(source, repaired * envelope[:, None], sr, target)
