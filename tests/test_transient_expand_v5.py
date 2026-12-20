"""Stereo-linked attack recovery and independent native/reference gates."""
import mr_dsp
import numpy as np
import pytest

from rnext.dsp.album_profiler import spectrum_db
from rnext.dsp.multiband_expand import _attack_gains, _smooth_interp, expand


def test_tanh_lift_is_bounded_and_linked_even_in_opposite_polarity():
    sr, hop = 48000, 192
    x = np.zeros((sr, 2))
    x[sr // 2 + hop // 2] = [.9, -.9]
    gain = _attack_gains(x, sr, hop, 1.)
    assert gain.shape == (250,)
    assert 9. < gain.max() < 9.5
    np.testing.assert_allclose(gain, _attack_gains(abs(x), sr, hop, 1.), atol=1e-12)
    # The detector drive is independent of the soft knee and the hard limit.
    drive = 9.5 * np.arctanh(gain / 9.5)
    soft = _attack_gains(x, sr, hop, .65, max_boost_db=6.)
    np.testing.assert_allclose(soft, .65 * 6. * np.tanh(drive / 6.), atol=1e-12)
    assert _attack_gains(x, sr, hop, 1., hard_cap_db=4.).max() == 4.
    assert _attack_gains(x, sr, hop, 1.5).max() == 11.5  # v3 high-drive recipes


def test_c1_frame_grid_and_constant_tails():
    centres = np.array([100, 1100, 2100])
    y = _smooth_interp(2200, centres, np.array([0., 8., 1.]))
    assert (y[:101] == 0.).all() and (y[2100:] == 1.).all()
    assert y[350] == 8. * .25**2 * (3. - 2. * .25)
    assert y[1100] == 8. and y[1600] == 4.5
    for i in centres:
        assert max(abs(y[i-1] - y[i]), abs(y[i+1] - y[i])) < 3e-5
    assert np.array_equal(_smooth_interp(5, [2], [0.]), np.zeros(5))


def test_modulated_lone_voice_is_not_a_coincident_attack():
    sr = 48000
    t = np.arange(3 * sr) / sr
    voice = .22 * (1 + .8 * np.sin(2*np.pi*4*t)) * np.sin(2*np.pi*960*t)
    x = np.column_stack([voice, -voice])
    assert not _attack_gains(x, sr, 192, 1.).any()
    for render in (expand, mr_dsp.transient_expand):
        np.testing.assert_allclose(render(x, x, sr), x, rtol=0., atol=1e-12)


def _limited(sr, n, channels):
    t = np.arange(n)[:, None] / sr
    noise = np.random.default_rng(124).normal(size=(n, channels))
    drum = 3 * np.exp(-(t % .144) / .017) * (noise + np.sin(440*t))
    source = .45 * np.tanh(.15 * noise + np.sin(2000*t) + drum)
    repaired = source.copy()
    repaired[::13] *= 1.17
    return source, repaired


@pytest.mark.parametrize('sr,n,channels,opts', [
    (8000, 41327, 1, {}),  # absent treble band, multiple detector blocks
    (22050, 34179, 2, {'strength': .75, 'max_boost_db': 7., 'hard_cap_db': 4.}),
    (44100, 221499, 2, {}),  # partial final hop and a detector halo
    (48000, 87133, 1, {'strength': .5}),
    (96000, 48931, 2, {'max_boost_db': 5.}),
])
def test_conjunctive_parity_and_exact_source_bypass(sr, n, channels, opts):
    source, repaired = _limited(sr, n, channels)
    before = source.copy(), repaired.copy()
    target = spectrum_db(source, sr)
    if opts:
        opts = dict(opts, target=target.tolist())
    ref = expand(source, repaired, sr, **opts)
    native = mr_dsp.transient_expand(source, repaired, sr, **opts)
    assert native.shape == source.shape and native.dtype == np.float64 and native.flags.c_contiguous
    assert np.max(abs(native-ref)) <= 1e-6
    assert np.max(abs(native-source)) > .05
    for render, y in ((expand, ref), (mr_dsp.transient_expand, native)):
        assert np.max(abs(spectrum_db(y, sr)-target)) <= .8
        assert np.mean(y**2) == pytest.approx(np.mean(source**2), rel=1e-10)
        dry = render(source, repaired, sr, strength=0., target=target)
        assert np.array_equal(dry, source) and not np.shares_memory(dry, source)
    assert np.array_equal(source, before[0]) and np.array_equal(repaired, before[1])


@pytest.mark.parametrize('render', [expand, mr_dsp.transient_expand])
def test_short_pcm_and_invalid_or_unreachable_budgets(render):
    x = np.zeros((3, 2))
    assert np.array_equal(render(x, x, 44100), x)
    for opts in ({'strength': np.nan}, {'max_boost_db': 0.}, {'max_boost_db': 9.51},
                 {'hard_cap_db': -1.}, {'hard_cap_db': 11.51}, {'target': [np.inf] * 30}):
        with pytest.raises(ValueError):
            render(x, x, 44100, **opts)
    with pytest.raises(ValueError, match='spectral anchor'):
        render(x, x, 44100, target=np.zeros(30))
    with pytest.raises(ValueError):
        render(x, x[:1], 44100)
