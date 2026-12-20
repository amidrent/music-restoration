"""Conjunctive Rust / v4 parity and the resumable album ABI."""
from dataclasses import replace
import sys

import mr_dsp
import numpy as np
import pytest
from scipy import signal

from research.bench_declipping import reconstruction_metrics
from rnext.album import peaks
from rnext.album.blocks import checkpoint_solver
from rnext.album.pipeline import Request, process
from rnext.album.store import State, fingerprint
from rnext.dsp import mastering, rust_backend
from rnext.dsp.contour import true_peak_dbfs
from scripts.agent_tune import block_stats


def clipped(rate, size):
    t = np.arange(size) * (2 * np.pi / rate)
    clean = np.column_stack((.71 * np.sin(199*t) + .19 * np.cos(671*t),
                             .64 * np.cos(331*t) - .22 * np.sin(613*t)))
    x = clean.clip(-.54, .54)
    return clean, x, x != clean


@pytest.mark.parametrize('sr,size', [(8000, 5147), (44100, 6901)])
def test_default_declip_all_constraints(sr, size):
    clean, x, mask = clipped(sr, size)
    reference, meta = mastering.multiscale_declip(x, sr, mask, backend='python')
    actual, details = mr_dsp.multiscale_declip(x, sr, mask)
    assert meta == details and details['iterations'] == 400
    assert actual.dtype == np.float64 and actual.flags.c_contiguous
    assert np.array_equal(actual[~mask], x[~mask])
    assert np.all(actual[mask] * np.sign(x[mask]) >= np.abs(x[mask]))
    assert np.max(np.abs(actual - reference)) <= 1e-6
    sdr = [reconstruction_metrics(clean, y)['scale_aligned_sdr_db'] for y in (x, actual, reference)]
    assert sdr[1] > sdr[0] and abs(sdr[1] - sdr[2]) <= .05


def test_sparse_windows_overlap_and_real_checkpoint_replay(tmp_path):
    sr = 8000
    _, x, mask = clipped(sr, 49001)
    mask[1000:12700] = False
    mask[:, 1] = False
    opts = dict(iterations=12, block_seconds=2.)
    y, meta = mr_dsp.multiscale_declip(x, sr, mask, **opts)
    ref, _ = mastering.multiscale_declip(x, sr, mask, **opts)
    assert meta['solved_blocks'] > 2
    assert np.max(abs(y-ref)) <= 1e-6
    assert np.array_equal(y[~mask], x[~mask])
    with State(tmp_path) as state, state.run({'test': 'native blocks'}) as job:
        execute = checkpoint_solver(state, job, '001')
        for _ in range(2):
            replay, details = mr_dsp.multiscale_declip(x, sr, mask, execute=execute, **opts)
            assert details == meta and np.array_equal(y, replay)
        assert len(list(tmp_path.rglob('values.npy'))) == meta['solved_blocks']

    def stop(block):
        assert block.start == block.channel == 0 and block.iterations == opts['iterations']
        raise RuntimeError('checkpoint unavailable')

    with pytest.raises(RuntimeError, match='checkpoint unavailable'):
        mr_dsp.multiscale_declip(x, sr, mask, execute=stop, **opts)


@pytest.mark.parametrize('bits', [8, 16, 24, None])
def test_sine_recurrence_veto_and_short_tail(bits):
    sr = 22051
    n = np.arange(sr + 115)
    scale = 2**((bits or 24)-1)
    rng = np.random.default_rng(93)
    # The clipped corner must exceed even the 8-bit, 12-LSB tolerance.
    sine = np.rint(.68 * scale * np.cos((n+.5)*np.pi/9) + rng.random(len(n)) - rng.random(len(n))) / scale
    x = np.column_stack([sine, sine.clip(-.42, .42)])
    raw = abs(x) > .41
    ref = mastering.supported_peaks(x, sr, bits, raw, backend='python')
    actual = mr_dsp.supported_peaks(x, sr, bits, raw)
    assert actual.dtype == bool and np.array_equal(actual, ref)
    assert not actual[:, 0].any() and actual[:, 1].any()
    assert not mr_dsp.supported_peaks(x, sr, bits, np.ones_like(raw)).any()


def test_ramp_recurrence_rounding_at_the_inclusive_two_boundary():
    for size in (68, 103, 440, 1024, 22050, 44100):
        x = np.linspace([-.1, -.334], [.1, .334], size)
        mask = np.abs(x) > np.array([.055, .1837])
        ref = mastering.supported_peaks(x, 44100, 24, mask)
        assert np.array_equal(mr_dsp.supported_peaks(x, 44100, 24, mask), ref)


@pytest.mark.parametrize('n,channels', [(3, 1), (4897, 2), (7200, 1)])
def test_three_independent_native_grids(n, channels):
    sr = 48000
    x = np.random.default_rng(34).uniform(-.6, .6, (n, channels))
    x[-1, -1] = .89
    expected = {'poly4_dbfs': true_peak_dbfs(x, sr)}
    for factor, key in [(8, 'kaiser8_dbfs'), (16, 'seam16_dbfs')]:
        taps = signal.firwin(2*48*factor+1, 1/factor, window=('kaiser', 10))
        high = signal.resample_poly(x, factor, 1, axis=0, window=taps)
        expected[key] = 20*np.log10(np.max(abs(high)))
    measured = mr_dsp.true_peak_oversampled(x, sr)
    assert measured.keys() == expected.keys()
    for key, db in measured.items():
        assert abs(db - expected[key]) <= .01
    assert set(mr_dsp.true_peak_oversampled(np.zeros_like(x), sr).values()) == {-240.}


def test_album_retains_ffmpeg_cross_check():
    x = (.73*np.sin(np.pi*.5*(np.arange(6001)+.37)))[:, None]
    meters = peaks.measure(x, 44100, true_peak_dbfs(x, 44100), backend='rust')
    assert {'r128_upper_dbtp', 'kaiser8_dbtp', 'polyphase4_dbtp'} <= meters.keys()
    for key, db in mr_dsp.true_peak_oversampled(x, 44100).items():
        assert meters[key] == db <= max(meters.values())


@pytest.mark.parametrize('channels', [1, 2])
def test_block_stats_including_silence_and_partial(channels):
    x = np.random.default_rng(414).normal(0., .2, (22293, channels))
    x[:4410] = 0.
    for hop, rate in ((.1, 44100), (.05, 22050)):
        native = mr_dsp.block_stats(x, 44100, hop_seconds=hop)
        ref = block_stats(x, rate)
        assert len(native) == 3
        for a, b in zip(native, ref, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1e-9)


def test_incomplete_native_meter_fails_closed(monkeypatch):
    monkeypatch.setattr(mr_dsp, 'true_peak_oversampled', lambda *args: {'poly4_dbfs': -60.})
    with pytest.raises(ValueError, match='native peak'):
        peaks.measure(np.zeros((800, 1)), 8000, -240., backend='rust')


def test_unbuilt_extension_fails_before_job_creation(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'mr_dsp', None)
    _, x, mask = clipped(8000, 1024)
    message = 'mr_dsp Rust extension is not built; run maturin develop --release'
    with pytest.raises(RuntimeError) as exc:
        mastering.multiscale_declip(x, 8000, mask, backend='rust')
    assert str(exc.value) == message
    with State(tmp_path / 'state') as state:
        with pytest.raises(RuntimeError, match=message):
            process(state, Request('Absent', str(tmp_path / 'out'), offline=True))
        assert not state.jobs()
    with rust_backend.use_backend('python'):
        _, meta = mastering.multiscale_declip(x, 8000, mask, iterations=1)
        assert meta['solved_blocks'] == 2
    with pytest.raises(ValueError, match='backend'):
        rust_backend.get_backend('auto')


def test_original_v4_ledger_key_and_explicit_overrides():
    original = dict(name='Artist - Album', dest='release', sources=(), library=None,
                    offline=False, tracker=False, drive=True, phone=None, usd_micro=2000000,
                    cu_micro=0, allow_clean_trim=False, require_metadata=False, version=4)
    request = Request(**original)
    assert request.saved_config() == original
    assert fingerprint(request.saved_config()) == fingerprint(original)
    changed = replace(request, backend='python', auto=True, enable_colab=True)
    assert changed.saved_config() == dict(original, backend='python', auto=True, enable_colab=True)
    assert Request(**changed.saved_config()) == changed


def test_reject_invalid_pcm_and_solver_options():
    _, x, mask = clipped(8000, 137)
    for opts in ({'iterations': 0}, {'block_seconds': np.nan}, {'schedule': 'future'},
                 {'weights': [1., 0., 1.]}):
        with pytest.raises(ValueError):
            mr_dsp.multiscale_declip(x, 8000, mask, **opts)
    with pytest.raises(ValueError):
        mr_dsp.multiscale_declip(x, 8000, mask[:-1])
    with pytest.raises(ValueError):
        mr_dsp.multiscale_declip(x[:, ::-1], 8000, mask)
    with pytest.raises(ValueError):
        mr_dsp.multiscale_declip(np.zeros_like(x), 8000, mask)
    with pytest.raises(ValueError):
        mr_dsp.block_stats(x, 8000, 0.)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        mr_dsp.true_peak_oversampled(x, 8000)
