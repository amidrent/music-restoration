"""DC removal is gated per channel by the album's persistent-bias diagnosis."""
import numpy as np
import pytest
from scipy import signal

from rnext.album.quality import persistent_dc
from rnext.dsp.de_dc import remove_dc

SR = 24000


@pytest.mark.parametrize('mode', ['constant', 'hpf'])
def test_clean_pcm_noop_is_a_bit_exact_copy(mode):
    x = np.random.default_rng(42).normal(0., .07, (2 * SR, 2)).astype(np.float32)
    x[0] = [-0., 0.]
    y, meta = remove_dc(x, SR, mode=mode)
    assert meta == {'no_op': True, 'dc': [0., 0.], 'mode': mode}
    assert y.dtype == x.dtype and y.tobytes() == x.tobytes() and not np.shares_memory(x, y)


def test_bias_must_persist_across_at_least_four_quarter_second_windows():
    x = np.full((SR, 1), .05)
    assert remove_dc(x[:-1], SR)[1]['no_op']
    assert not remove_dc(x, SR)[1]['no_op']
    x[:SR//4] *= -1
    y, meta = remove_dc(x, SR)
    assert x.mean() > .01 and meta['no_op'] and np.array_equal(y, x)


def test_constant_subtracts_signed_estimate_only_on_diagnosed_channels():
    t = np.arange(2 * SR) / SR
    tone = .1 * np.sin(2*np.pi*440*t)
    x = np.column_stack([tone - .06, tone + .005])
    original = x.copy()
    dc = persistent_dc(x, SR)
    y, meta = remove_dc(x, SR)
    assert meta == {'no_op': False, 'mode': 'constant', 'dc': dc}
    assert dc == pytest.approx([-.06, 0.])
    assert np.array_equal(y[:, 0], x[:, 0] - dc[0])
    assert abs(y[:, 0].mean()) < 1e-13
    assert np.array_equal(y[:, 1], x[:, 1]) and np.array_equal(original, x)


@pytest.mark.parametrize('hz', [2., 5., 10.])
def test_zero_phase_second_order_highpass_preserves_clean_channel(hz):
    t = np.arange(3 * SR) / SR
    x = np.column_stack([.08 * np.cos(2*np.pi*4*t),
                         .08 + .012 * np.sin(2*np.pi*2*t) + .1 * np.cos(2*np.pi*440*t)])
    before = x.copy()
    y, meta = remove_dc(x, SR, mode='hpf', hpf_hz=hz)
    assert not meta['no_op'] and meta['dc'] == pytest.approx([0., .08])
    assert np.array_equal(y[:, 0], x[:, 0]) and np.array_equal(x, before)
    sos = signal.butter(2, hz, btype='highpass', fs=SR, output='sos')
    np.testing.assert_allclose(y[:, 1], signal.sosfiltfilt(sos, x[:, 1]), rtol=0., atol=1e-12)
    assert abs(y[SR:-SR, 1].mean()) < 1e-5


@pytest.mark.parametrize('opts', [{'mode': 'auto'}, {'mode': 'HPF'}, {'hpf_hz': 1.999},
                                  {'hpf_hz': 10.001}, {'hpf_hz': np.nan}, {'hpf_hz': np.inf}])
def test_invalid_settings_rejected_even_on_clean_pcm(opts):
    with pytest.raises(ValueError):
        remove_dc(np.zeros((SR, 1)), SR, **opts)
