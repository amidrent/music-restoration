"""Offline v6 gate proofs using generated PCM, including real PCM24 FLAC reopening."""
import json
import subprocess
import sys

import numpy as np
import pytest

from rnext.album.pcm import decode, write_flac24
from rnext.dsp.anti_hallucination import anti_hallucination, verify_file_pair


SR = 24000


def _note(hz=440, sr=SR):
    levels = np.random.default_rng(637).uniform(0.055, 0.26, 300)
    t = np.arange(3 * sr) / sr
    return np.repeat(levels, sr // 100) * np.sin(2 * np.pi * hz * t)


def _failed(result):
    assert result["passed"] is False and result["skipped_identity"] is False
    assert result["reasons"] and all(isinstance(r, str) for r in result["reasons"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mode, limits", [
    ("stem", (1.0, 0.90, 0.97, 1.0, 0.02)),
    ("apollo", (2.0, 0.82, 0.90, 1.5, 0.06)),
])
def test_trim_is_level_independent_deterministic_and_read_only(mode, limits):
    sr = 44100
    x = np.column_stack((_note(440, sr), _note(660, sr)))
    y = x * 0.46
    before = x.copy(), y.copy()
    result = anti_hallucination(x, y, sr, mode=mode)
    assert result["passed"] is True and result["reasons"] == []
    assert result["mode"] == mode and result["skipped_identity"] is False
    assert result["thresholds"] == dict(zip(("max_lag_ms", "min_onset_r", "min_chroma_cos",
                                             "max_obs_band_rms_db", "max_stereo_corr_delta"), limits))
    m = result["metrics"]
    assert all(type(value) is float for value in m.values())
    assert m["g_align"] == pytest.approx(0.46)
    assert m["obs_band_rms_db"] == pytest.approx(0, abs=1e-10)
    assert m["chroma_cos"] == pytest.approx(1)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert anti_hallucination(x, y, sr, mode=mode, identity=True) == result
    assert np.array_equal(x, before[0]) and np.array_equal(y, before[1])


@pytest.mark.parametrize("cutoff", [None, 0, 11000])
@pytest.mark.parametrize("column", [False, True])
def test_mono_and_low_sample_rate(cutoff, column):
    x = _note()
    if column:
        x = x[:, None]
    result = anti_hallucination(x, 0.75 * x, SR, cutoff_hz=cutoff)
    assert result["passed"] and result["metrics"]["corr_delta"] == 0.0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("identity", [False, True])
def test_mono_shape_mismatch_before_normalization(reverse, identity):
    x = _note()
    y = x[:, None] if identity else 0.75 * x[:, None]
    if reverse:
        x, y = y, x
    result = anti_hallucination(x, y, SR, identity=identity)
    _failed(result)
    assert result["reasons"] == ["shape_mismatch"]


def test_identity_requires_exact_finite_nonempty_equality():
    for x in (_note(), np.zeros((32, 2))):
        result = anti_hallucination(x, x.copy(), SR, mode="apollo", identity=True)
        assert result["passed"] and result["skipped_identity"] and result["mode"] == "apollo"
        assert not result["reasons"]
    x = _note()
    y = x.copy()
    y[7] = np.nextafter(y[7], 1.0)
    assert not anti_hallucination(x, y, SR, identity=True)["skipped_identity"]


@pytest.mark.parametrize("mode", ["stem", "apollo"])
def test_static_shift_cannot_bypass_gate_with_identity_flag(mode):
    x = _note()
    result = anti_hallucination(x, np.roll(x, SR // 200), SR, mode=mode, identity=True)
    _failed(result)
    assert result["metrics"]["lag_ms"] == pytest.approx(5, abs=0.1)
    assert "lag_ms" in result["reasons"]


def test_slow_envelope_is_not_biased_toward_zero_by_overlap_length():
    t = np.arange(3 * SR) / SR
    x = (0.2 + 0.1 * np.cos(2 * np.pi * 2 * t)) * np.sin(2 * np.pi * 1000 * t)
    result = anti_hallucination(x, 0.7 * np.roll(x, SR // 200), SR)
    _failed(result)
    for key in ("lag_ms", "lag_start_ms", "lag_middle_ms", "lag_end_ms"):
        assert result["metrics"][key] == pytest.approx(5, abs=0.1)
        assert key in result["reasons"]


def test_opposite_drifts_fail_even_when_global_lag_is_zero():
    x = np.random.default_rng(71).normal(0, 0.08, 3 * SR)
    x[SR:2*SR] *= 1.4
    y = x.copy()
    y[:SR] = np.roll(x[:SR], SR // 200)
    y[-SR:] = np.roll(x[-SR:], -SR // 200)
    result = anti_hallucination(x, y, SR)
    _failed(result)
    m = result["metrics"]
    assert abs(m["lag_ms"]) < 0.1 and abs(m["lag_middle_ms"]) < 0.1
    assert m["lag_start_ms"] == pytest.approx(5, abs=0.1)
    assert m["lag_end_ms"] == pytest.approx(-5, abs=0.1)
    assert {"lag_start_ms", "lag_end_ms"} <= set(result["reasons"])


def test_subframe_interpolation_distinguishes_profiles():
    # Half a hop past 1 ms, with a smooth amplitude envelope on a 1 kHz carrier.
    t = np.arange(SR * 3) / SR
    x = (0.2 + 0.1 * np.sin(2 * np.pi * 17 * t)) * np.sin(2 * np.pi * 1000 * t)
    y = np.roll(x, 36)
    stem = anti_hallucination(x, y, SR)
    _failed(stem)
    assert stem["metrics"]["lag_ms"] == pytest.approx(1.5, abs=0.1)
    assert "lag_ms" in stem["reasons"]
    apollo = anti_hallucination(x, y, SR, mode="apollo")
    assert apollo["passed"], apollo


def test_pitch_shifted_note():
    result = anti_hallucination(_note(), _note(440 * 2 ** (2 / 12)), SR)
    _failed(result)
    assert result["metrics"]["chroma_cos"] < 0.97
    assert "chroma_cos" in result["reasons"]


def test_candidate_cannot_hide_pitch_changes_by_lowering_its_own_activity():
    x = _note()
    y = x.copy()
    y[:2*SR] = 0.001 * _note(660)[:2*SR]
    result = anti_hallucination(x, y, SR)
    _failed(result)
    assert result["metrics"]["chroma_cos"] < 0.97
    assert "chroma_cos" in result["reasons"]


def _dropped_attack(count):
    beats = np.random.default_rng(62).normal(0, 0.04, (count, SR))
    attack = slice(SR // 2, SR // 2 + SR // 100)
    beats[:, attack] *= 4
    y = beats.copy()
    y[1, attack] /= 4
    return beats.ravel(), y.ravel()


def test_one_dropped_attack_fails_onset_alone():
    x, y = _dropped_attack(3)
    result = anti_hallucination(x, y, SR)
    _failed(result)
    assert result["metrics"]["onset_r"] < 0.90
    assert result["reasons"] == ["onset_r"]


def _apollo_only(x, y, metric):
    stem = anti_hallucination(x, y, SR, mode="stem")
    _failed(stem)
    assert stem["reasons"] == [metric]
    apollo = anti_hallucination(x, y, SR, mode="apollo")
    assert apollo["passed"] and not apollo["skipped_identity"]
    assert apollo["metrics"] == stem["metrics"]
    return stem["metrics"][metric]


def test_apollo_accepts_one_missing_attack_out_of_four():
    x, y = _dropped_attack(4)
    assert 0.82 <= _apollo_only(x, y, "onset_r") < 0.90


def test_apollo_accepts_moderate_chroma_change():
    x = _note(1000)
    y = x + 0.6 * _note(3000)
    assert 0.90 <= _apollo_only(x, y, "chroma_cos") < 0.97


def test_apollo_accepts_moderate_observed_band_loss():
    low, top = _note(500), _note(11000)
    gain = 10 ** (-1.25 / 20)
    # Swap levels across the 10.8 kHz band edge without changing total RMS.
    x, y = low + gain * top, gain * low + top
    assert 1.0 < _apollo_only(x, y, "obs_band_rms_db") <= 1.5


def test_gain_and_unaligned_onsets_use_reference_activity():
    # The removed attack is below the candidate's activity threshold, and the
    # loud delivery between attacks must not redefine the reference gain mask.
    levels = np.tile([0.001, 0.20, 0.15, 0.001, 0.04, 0.03, 0.001, 0.12, 0.08, 0.001], 30)
    delivered = 0.6 * levels
    delivered[levels == 0.20] = 0.001
    delivered[levels == 0.001] = 0.07
    carrier = np.sin(2 * np.pi * 500 * np.arange(3 * SR) / SR)
    x, y = (carrier * np.repeat(a, SR // 100) for a in (levels, delivered))
    result = anti_hallucination(x, y, SR)
    _failed(result)
    active = levels >= 0.02
    expected = np.median(delivered[active]) / np.median(levels[active])
    assert result["metrics"]["g_align"] == pytest.approx(expected)
    attacks = [np.maximum(0, np.diff(np.log1p(100 * a / np.sqrt(2))))[active[1:]]
               for a in (levels, delivered)]
    r = result["metrics"]["onset_r"]
    assert r == pytest.approx(np.corrcoef(*attacks)[0, 1])
    assert r < 0.90 and "onset_r" in result["reasons"]


@pytest.mark.parametrize("sr, high, cutoff", [(24000, 11000, None), (24000, 11000, 11000),
                                             (48000, 12000, 11000), (48000, 18000, 0)])
def test_post_trim_power_moved_above_observed_band(sr, high, cutoff):
    low, top = _note(500, sr), _note(high, sr)
    x = low + 0.5 * top
    y = 0.6 * (0.5 * low + top)
    result = anti_hallucination(x, y, sr, cutoff_hz=cutoff)
    _failed(result)
    assert result["metrics"]["g_align"] == pytest.approx(0.6)
    assert result["metrics"]["obs_band_rms_db"] == pytest.approx(6.02, abs=0.1)
    assert result["reasons"] == ["obs_band_rms_db"]
    if high == 12000:
        assert anti_hallucination(x, y, sr)["passed"]  # Includes the 12 kHz tone.
    if cutoff == 0:
        assert result == anti_hallucination(x, y, sr, cutoff_hz=16000)
        assert result == anti_hallucination(x, y, sr, cutoff_hz=None)


@pytest.mark.parametrize("side_level, apollo_pass", [(0.15, True), (0.25, False)])
def test_stereo_collapse_compared_at_identical_mono_sum(side_level, apollo_pass):
    mid, side = _note(500), side_level * _note(700)
    x = np.column_stack((mid + side, mid - side))
    y = np.column_stack((mid, mid))
    stem = anti_hallucination(x, y, SR)
    _failed(stem)
    assert stem["reasons"] == ["corr_delta"]
    delta = stem["metrics"]["corr_delta"]
    assert delta == pytest.approx(2 * side_level**2 / (1 + side_level**2))
    assert delta > 0.02 and (delta <= 0.06) is apollo_pass
    assert anti_hallucination(x, y, SR, mode="apollo")["passed"] is apollo_pass


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_pcm_is_never_identity(invalid):
    x = _note()
    y = x.copy()
    y[-1] = invalid
    for a, b in ((x, y), (y, x), (y, y)):
        _failed(anti_hallucination(a, b, SR, identity=True))


def test_bad_shapes_silence_duration_and_invalid_parameters_fail_closed():
    x = _note()
    for y in (x[:-1], np.column_stack((x, x)), x[None, :], x[:, None, None], np.zeros_like(x)):
        _failed(anti_hallucination(x, y, SR, identity=True))
    _failed(anti_hallucination(x[:0], x[:0], SR, identity=True))
    _failed(anti_hallucination(x[:4095], x[:4095] * 0.8, SR))
    _failed(anti_hallucination(x[:7200], x[:7200] * 0.8, 48000))  # Only 50 ms per third.
    _failed(anti_hallucination(np.zeros_like(x), np.zeros_like(x), SR))
    _failed(anti_hallucination(x, x, 0))
    for cutoff in (1, 100, -10, np.nan, np.inf, -np.inf, True, False, np.bool_(False), "0", []):
        _failed(anti_hallucination(x, x, SR, cutoff_hz=cutoff))
    with pytest.raises(ValueError, match="mode"):
        anti_hallucination(x, x, SR, mode="other", identity=True)


def test_unmeasurable_third_and_numeric_overflow_fail_closed():
    x = _note()
    x[-SR:] = 0
    result = anti_hallucination(x, 0.7 * x, SR)
    _failed(result)
    assert result["metrics"]["lag_end_ms"] is None
    assert "undefined_lag_end_ms" in result["reasons"]
    _failed(anti_hallucination(x, 1e300 * x, SR))


@pytest.mark.parametrize("constant", [0.0, 0.125])
def test_degenerate_stereo_is_not_perfect_correlation(constant):
    x = _note()
    y = np.column_stack((2 * x - constant, np.full_like(x, constant)))
    result = anti_hallucination(np.column_stack((x, x)), y, SR)
    _failed(result)
    assert result["metrics"]["corr_delta"] is None
    assert "undefined_corr_delta" in result["reasons"]


def test_reopened_flac_and_native_rate_guard(tmp_path):
    source, candidate, wrong_rate = (tmp_path / name for name in ("x.flac", "y.flac", "rate.flac"))
    x = _note()[:, None]
    write_flac24(source, x, SR)
    write_flac24(candidate, 0.73 * x, SR)
    write_flac24(wrong_rate, x, 48000)
    kwargs = dict(mode="apollo", cutoff_hz=11000, identity=True)
    actual = verify_file_pair(source, candidate, **kwargs)
    assert actual["passed"] and not actual["skipped_identity"]
    assert actual == anti_hallucination(decode(source)[0], decode(candidate)[0], SR, **kwargs)
    assert verify_file_pair(source, source, **kwargs)["skipped_identity"]
    _failed(verify_file_pair(source, wrong_rate, **kwargs))


def test_gate_runs_without_gpu_imports():
    subprocess.run([sys.executable, "-c", """
import sys
import numpy as np
from rnext.dsp.anti_hallucination import anti_hallucination
x = np.random.default_rng(42).normal(0, 0.1, 24000)
assert anti_hallucination(x, 0.8 * x, 24000)['passed']
assert not {'torch', 'torchaudio', 'cupy', 'tensorflow', 'jax'} & sys.modules.keys()
"""], check=True)
