"""Offline v6 stem contracts: quantized artifacts, authorization and native PCM."""
from fractions import Fraction
import sys

import mr_dsp
import numpy as np
import pytest
from scipy import signal

from rnext.album import pcm as album_pcm
from rnext.album.pcm import decode, write_flac24
from rnext.dsp import rust_backend
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.stem_dsp import apply_album_stem_recipes, apply_stem_recipe, finalize_delivery
from rnext.dsp.stems import (STEM_ORDER, delta_recombine, from_stereo, recombine_from_files,
                             resample_audio, roundtrip_align, to_stereo)
from rnext.tools import diagnosis


PROFILE = {'v5_preserve': False, 'clip_diagnosis': {'hard_clip_evidence': True},
           'dynamics': {'limited_evidence': True}}


def _render(name, pcm, recipe, sr=48000, **kwargs):
    before = pcm.tobytes()
    y = apply_stem_recipe(name, pcm, sr, 24, recipe, parent_profile=PROFILE, **kwargs)
    assert pcm.tobytes() == before
    return y


def _separation():
    rng = np.random.default_rng(123)
    x = rng.uniform(-.6, .6, (257, 2)).astype(np.float32)
    x[0, 0] = -0.0
    # Neither insertion order nor the separator's imperfect sum is authoritative.
    return x, {s: rng.uniform(-.2, .2, x.shape) for s in reversed(STEM_ORDER)}


@pytest.mark.parametrize('db', [0., -0., 1e-17])
def test_exact_zero_touch_and_rounded_unity_gain_are_distinct(db):
    x, stems = _separation()
    edits = {s: a.copy() for s, a in stems.items()}
    y, skipped = delta_recombine(x, stems, edits, {'other': db})
    assert skipped is (db == 0.) and np.array_equal(y, x)
    assert not np.shares_memory(y, x)
    if skipped:
        assert y.tobytes() == x.tobytes() and y.dtype == x.dtype
    else:
        assert y.dtype == np.float64
    for _ in range(2):
        z, identity, details = apply_album_stem_recipes(
            x, stems, 44100, 24, {'other': {'gain_db': db}}, parent_profile=PROFILE)
        assert z.tobytes() == y.tobytes() and identity is skipped
        assert details['other']['changed'] is not skipped


def test_delivery_preserves_hot_identity_and_never_boosts_quiet_edits():
    x, stems = _separation()
    x[1, 0] = .99
    y, skipped = delta_recombine(x, stems, {})
    assert skipped and true_peak_dbfs(x, 48000) > -1.06
    out, gain = finalize_delivery(x, y, 48000, skipped)
    assert gain == 0.0 and np.array_equal(out, x) and out.tobytes() == x.tobytes()
    quiet = x * .1
    out, gain = finalize_delivery(x, quiet, 48000, False, target_dbtp=-2.)
    assert gain == 0.0 and out.dtype == np.float64 and np.array_equal(out, quiet)


def test_delivery_trims_intersample_peak_exactly_once():
    sr = 48000
    t = np.arange(sr // 4) / sr
    x = (.95 * np.sin(2 * np.pi * 12000 * t + np.pi / 4))[:, None].astype(np.float32)
    stems = {s: x.copy() if s == 'drums' else np.zeros_like(x) for s in STEM_ORDER}
    y, skipped, _ = apply_album_stem_recipes(x, stems, sr, 24, {'drums': {'gain_db': 1.5}},
                                             parent_profile=PROFILE)
    assert not skipped and abs(y).max() < .81 and true_peak_dbfs(y, sr) > 0.
    raw = y.copy()
    out, gain = finalize_delivery(x, y, sr, skipped)
    assert gain == -1.06 - true_peak_dbfs(raw, sr)
    assert out.dtype == np.float64 and np.array_equal(out, raw * 10**(gain / 20))
    assert np.array_equal(y, raw) and true_peak_dbfs(out, sr) <= -1.06
    _, custom = finalize_delivery(x, raw, sr, skipped, target_dbtp=-2.)
    assert custom == -2. - true_peak_dbfs(raw, sr)


@pytest.mark.parametrize('sr,target', [
    (0, -1.06), (-1, -1.06), (True, -1.06), (48000.5, -1.06), (np.nan, -1.06),
    (48000, np.nan), (48000, np.inf), (48000, -np.inf), (48000, 0.), (48000, '0'),
])
def test_delivery_rejects_invalid_meter_parameters(sr, target):
    x, _ = _separation()
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        finalize_delivery(x, x, sr, False, target_dbtp=target)


def test_canonical_float64_delta_is_summed_before_adding_source():
    assert STEM_ORDER == ('bass', 'drums', 'other', 'vocals')
    x = np.array([[.1], [0.]])
    stems = {s: np.zeros_like(x) for s in reversed(STEM_ORDER)}
    edits = {s: np.full_like(x, value) for s, value in zip(stems, (2e-17, -.75, 1e-17, .75))}
    y, skipped = delta_recombine(x, stems, edits)
    # bass + drums rounds down to bass; other cancels it; vocals survives.
    assert not skipped and np.array_equal(y, x + 2e-17)


def test_recombination_uses_exact_pcm24_stems_and_preserves_separator_residual(tmp_path):
    x, originals = _separation()
    paths = {name: tmp_path / f'{name}.flac' for name in STEM_ORDER}
    stems = {}
    for name, path in paths.items():
        write_flac24(path, originals[name], 44100)
        pcm, sr = decode(path)
        assert sr == 44100 and not np.array_equal(pcm, originals[name])
        stems[name] = pcm.astype(np.float64)
    y, skipped = recombine_from_files(x, paths, stems)
    assert skipped and y.tobytes() == x.tobytes()
    edit = stems['drums'].copy()
    edit[10, 1] += .01
    expected = x.astype(np.float64) + (10.**(-1.5 / 20) * edit - stems['drums'])
    y, skipped = recombine_from_files(x, paths, {'drums': edit}, {'drums': -1.5})
    assert not skipped and np.array_equal(y, expected)
    paths['drums'] = tmp_path / 'wrong-rate.flac'
    write_flac24(paths['drums'], originals['drums'], 48000)
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT: mismatched stem sample rates'):
        recombine_from_files(x, paths, {})


@pytest.mark.parametrize('bad_value', [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('where', ['source', 'original', 'restored'])
def test_invalid_pcm_rejected_before_identity_or_gain_only_mix(monkeypatch, bad_value, where):
    x, stems = _separation()
    bad = np.empty((0, 2)) if bad_value is None else x.copy()
    if bad_value is not None:
        bad[13, 1] = bad_value
    restored = {}
    if where == 'source':
        x = bad
    elif where == 'original':
        stems['bass'] = bad
    else:
        restored['bass'] = bad
    # Inject invalid decoder results that cannot be represented in integer FLAC.
    monkeypatch.setattr(album_pcm, 'decode', lambda name: (stems[name], 44100))
    paths = {name: name for name in STEM_ORDER}
    for gains in ({}, {'bass': .5}):
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
            delta_recombine(x, stems, restored, gains)
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
            recombine_from_files(x, paths, restored, gains)
        if not restored:
            recipes = {name: {'gain_db': db} for name, db in gains.items()}
            with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
                apply_album_stem_recipes(x, stems, 44100, 24, recipes, parent_profile=PROFILE)
    for skipped in (True, False):
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
            finalize_delivery(np.zeros_like(bad), bad, 44100, skipped)


@pytest.mark.parametrize('recipe', [{}, {'gain_db': .5}])
@pytest.mark.parametrize('bad_value', [None, np.nan, np.inf, -np.inf])
def test_direct_stem_recipe_rejects_invalid_pcm_even_without_tools(recipe, bad_value):
    pcm = np.empty((0, 2)) if bad_value is None else np.array([[.1, bad_value]])
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        apply_stem_recipe('vocals', pcm, 48000, 24, recipe, parent_profile=PROFILE)


def test_matching_empty_arrays_are_not_an_identity_mix():
    x = np.empty((0, 2))
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        delta_recombine(x, {s: x for s in STEM_ORDER}, {})


def test_sparse_recipes_apply_gain_once_after_repair():
    sr = 48000
    t = np.arange(sr // 2) / sr
    x = (.15 * np.sin(2 * np.pi * 900 * t))[:, None]
    stems = {s: x.copy() for s in STEM_ORDER}
    stems['vocals'] = (.2 * np.sin(2 * np.pi * 6000 * t))[:, None]
    recipes = {'vocals': {'gain_db': 1.5, 'de_ess': {}}, 'bass': {'gain_db': -1.5}}
    before = x.tobytes(), {s: pcm.tobytes() for s, pcm in stems.items()}
    y, skipped, details = apply_album_stem_recipes(x, stems, sr, 24, recipes, parent_profile=PROFILE)
    assert before == (x.tobytes(), {s: pcm.tobytes() for s, pcm in stems.items()})
    vocal = _render('vocals', stems['vocals'], {'de_ess': {}})
    assert not np.array_equal(vocal, stems['vocals'])
    assert np.array_equal(_render('vocals', stems['vocals'], recipes['vocals']), 10**(.075) * vocal)
    delta = (10**(-.075) * x - x) + (10**(.075) * vocal - stems['vocals'])
    assert not skipped and np.array_equal(y, x + delta)
    assert details['vocals']['tools'] == ['de_ess'] and not details['drums']['changed']


def test_subthreshold_album_recipes_are_byte_exact_identity():
    sr = 48000
    t = np.arange(sr) / sr
    x = (.3 * np.sin(2 * np.pi * 1000 * t))[:, None].astype(np.float32)
    x[0, 0] = -0.0
    stems = {s: x.copy() for s in STEM_ORDER}
    recipes = {'vocals': {'de_ess': {}}, 'bass': {'de_mud': {}}, 'other': {'de_mud': {}}}
    before = x.tobytes()
    y, skipped, details = apply_album_stem_recipes(x, stems, sr, 24, recipes, parent_profile=PROFILE)
    assert skipped and y.tobytes() == before and not np.shares_memory(x, y)
    assert all(not d['changed'] for d in details.values())
    assert x.tobytes() == before and all(pcm.tobytes() == before for pcm in stems.values())


@pytest.mark.parametrize('db', [-1.50001, 1.50001, np.inf, np.nan, True, '0'])
def test_invalid_gain_rejected_at_each_entry_point(db):
    x, stems = _separation()
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        delta_recombine(x, stems, {}, {'bass': db})
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        _render('bass', x, {'gain_db': db})
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        apply_album_stem_recipes(x, stems, 48000, 24, {'bass': {'gain_db': db}}, parent_profile=PROFILE)


def test_missing_unknown_and_broadcastable_stems_are_not_silent_edits():
    x, stems = _separation()
    for inputs, edits, gains in [({}, {}, {}), (stems, {'voice': x}, {}),
                                 (stems, {}, {'voice': 1.}), (stems, {'vocals': x[:, :1]}, {})]:
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
            delta_recombine(x, inputs, edits, gains)


@pytest.mark.parametrize('name,recipe', [
    ('drums', {'declip': {}}), ('other', {'transient_expand': {'strength': .2}}),
    ('vocals', {'de_ess': {}}), ('bass', {'de_mud': {'cut_db': 1.}}),
    ('bass', {'gain_db': .1}), ('vocals', {'gain_db': 1e-17}),
])
def test_preserve_has_priority_over_every_nonidentity_tool(name, recipe):
    x, stems = _separation()
    profile = dict(PROFILE, v5_preserve=True)
    with pytest.raises(ValueError, match='^UNSUPPORTED_EDIT: v5_preserve track'):
        apply_stem_recipe(name, x, 48000, 24, recipe, parent_profile=profile)
    with pytest.raises(ValueError, match='^UNSUPPORTED_EDIT: v5_preserve track'):
        apply_album_stem_recipes(x, stems, 48000, 24, {name: recipe}, parent_profile=profile)
    y, skipped, _ = apply_album_stem_recipes(x, stems, 48000, 24, {name: {'gain_db': 0.}},
                                             parent_profile=profile)
    assert skipped and y.tobytes() == x.tobytes()


@pytest.mark.parametrize('profile', [{}, {'v5_preserve': None}, {'v5_preserve': 0},
                                     {'v5_preserve': 'false'}, {'v5_preserve': np.bool_(False)}])
def test_only_explicit_boolean_false_authorizes_edits(profile):
    x, stems = _separation()
    for recipe in ({'gain_db': 1e-17}, {'de_ess': {}}):
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT: .*v5_preserve'):
            apply_stem_recipe('vocals', x, 48000, 24, recipe, parent_profile=profile)
        with pytest.raises(ValueError, match='^INVALID_ARGUMENT: .*v5_preserve'):
            apply_album_stem_recipes(x, stems, 48000, 24, {'vocals': recipe}, parent_profile=profile)


def test_direct_identity_requires_authorization_and_returns_independent_pcm():
    x, _ = _separation()
    for recipe in ({}, {'gain_db': -0.}):
        y = _render('vocals', x, recipe)
        assert y.tobytes() == x.tobytes() and not np.shares_memory(x, y)
        with pytest.raises(ValueError, match='^UNSUPPORTED_EDIT: v5_preserve track'):
            apply_stem_recipe('vocals', x, 48000, 24, recipe, parent_profile={'v5_preserve': True})


@pytest.mark.parametrize('name,recipe', [
    ('vocals', {'declip': {}}), ('vocals', {'transient_expand': {'strength': .3}}),
    ('bass', {'transient_expand': {'strength': 0.}}), ('drums', {'de_ess': {}}),
    ('other', {'de_ess': {}}), ('bass', {'de_ess': {}}), ('vocals', {'de_mud': {}}),
    ('drums', {'de_mud': {}}),
])
def test_unauthorized_instrument(name, recipe):
    with pytest.raises(ValueError, match='^UNSUPPORTED_EDIT:'):
        _render(name, np.zeros((64, 1)), recipe)


@pytest.mark.parametrize('evidence', [False, None, 'true', 1])
def test_parent_evidence_must_be_explicitly_true(evidence):
    for recipe in ({'declip': {}}, {'transient_expand': {'strength': .5}}):
        profile = {'v5_preserve': False}
        if evidence is not None:
            profile.update(clip_diagnosis={'hard_clip_evidence': evidence},
                           dynamics={'limited_evidence': evidence})
        with pytest.raises(ValueError, match='^UNSUPPORTED_EDIT:'):
            apply_stem_recipe('drums', np.zeros((10, 1)), 48000, 24, recipe, parent_profile=profile)


@pytest.mark.parametrize('name,recipe', [
    ('drums', {'transient_expand': {'strength': -.01}}),
    ('other', {'transient_expand': {'strength': .50001}}),
    ('other', {'transient_expand': {'strength': np.nan}}),
    ('bass', {'de_mud': {'cut_db': -.1}}), ('bass', {'de_mud': {'cut_db': 2.01}}),
    ('other', {'de_mud': {'cut_db': 1.51}}), ('vocals', {'de_ess': {'max_reduction_db': 0.}}),
    ('vocals', {'de_ess': {'max_reduction_db': 3.51}}), ('vocals', {'de_ess': {'max_reduction_db': -1.}}),
    ('drums', {'declip': {'schedule': 'v4_default'}}), ('drums', {'unknown': {}}),
])
def test_invalid_parameters_are_not_ignored_even_on_silence(name, recipe):
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT:'):
        _render(name, np.zeros((64, 1)), recipe)


def test_stem_local_declip_real_tuned_solver_and_clean_bypass():
    sr = 8000
    t = np.arange(sr) / sr
    clean = (.32 * np.sin(2 * np.pi * 126 * t) + .13 * np.sin(2 * np.pi * 75 * t))[:, None]
    clipped = clean.clip(-.25, .25)
    mask, _ = diagnosis.clip_mask(clipped, sr, 24)
    assert mask.any() and not diagnosis.clip_mask(clean, sr, 24)[0].any()
    expected, _ = mr_dsp.multiscale_declip(clipped, sr, mask, schedule='v5_tuned')
    before = rust_backend.selected()
    repaired = _render('drums', clipped, {'declip': {}}, sr)
    assert np.array_equal(repaired, expected) and np.max(abs(repaired)) > .25
    assert np.array_equal(repaired[~mask], clipped[~mask])
    assert _render('drums', clean, {'declip': {}}, sr).tobytes() == clean.tobytes()
    assert rust_backend.selected() == before


@pytest.mark.parametrize('backend', ['python', 'auto', None])
def test_no_noncanonical_backend_for_stem_edits(backend):
    x, stems = _separation()
    recipe = {'transient_expand': {'strength': .4}}
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT: .*backend'):
        _render('drums', x, recipe, backend=backend)
    with pytest.raises(ValueError, match='^INVALID_ARGUMENT: .*backend'):
        apply_album_stem_recipes(x, stems, 48000, 24, {'drums': recipe},
                                 parent_profile=PROFILE, backend=backend)


def test_transient_expansion_fails_closed_without_extension(monkeypatch):
    monkeypatch.setitem(sys.modules, 'mr_dsp', None)
    with pytest.raises(RuntimeError, match='mr_dsp Rust extension is not built'):
        _render('drums', np.zeros((512, 2)), {'transient_expand': {'strength': .5}})


@pytest.mark.parametrize('name', ['drums', 'other'])
def test_transient_expansion_routes_to_linked_cpu_backend(name):
    sr = 16000
    t = np.arange(sr // 2) / sr
    noise = np.random.default_rng(87).normal(size=len(t))
    attack = 3 * np.exp(-(t % .144) / .017) * (noise + np.sin(440 * t))
    x = (.45 * np.tanh(.1 * noise + np.sin(2000 * t) + attack))[:, None]
    expected = mr_dsp.transient_expand(x, x, sr, strength=.5)
    assert not np.array_equal(expected, x)
    y = _render(name, x, {'transient_expand': {'strength': .5}}, sr)
    assert np.array_equal(y, expected)
    assert np.array_equal(_render(name, x, {'transient_expand': {'strength': 0.}}, sr), x)


@pytest.mark.parametrize('sr', [44100, 48000, 96000])
def test_de_ess_linked_dynamic_band_only_residual(sr):
    t = np.arange(sr) / sr
    voice = sum(amp * np.sin(2 * np.pi * hz * t) for hz, amp in
                [(6100, .32), (990, .1), (3000, .1), (3499, .05), (11001, .1), (13000, .08)])
    x = np.column_stack((voice, -voice))
    y = _render('vocals', x, {'de_ess': {}}, sr)
    assert np.array_equal(y[:, 0], -y[:, 1])
    # One second, rectangular FFT: measure every bin, including both filter skirts.
    residual = abs(np.fft.rfft((x - y)[:, 0]))
    peak = residual[4500:9001].max()
    assert peak > 0 and 20 * np.log10(max(residual[:3500].max(), residual[11001:].max()) / peak) <= -40
    cut = 20 * np.log10(abs(np.fft.rfft(y[:, 0])[6100] / np.fft.rfft(voice)[6100]))
    assert cut == pytest.approx(-3., abs=.01)


@pytest.mark.parametrize('sr', [44100, 48000, 96000])
@pytest.mark.parametrize('outside', [3499, 11001])
def test_de_ess_rejects_equal_amplitude_stopband_tones(sr, outside):
    t = np.arange(sr) / sr
    x = (.3 * (np.sin(2 * np.pi * 6100 * t) + np.sin(2 * np.pi * outside * t)))[:, None]
    y = _render('vocals', x, {'de_ess': {}}, sr)
    residual = abs(np.fft.rfft((x - y)[:, 0]))
    peak = residual[4500:9001].max()
    assert np.isfinite(y).all() and peak > 0.
    assert max(residual[:3500].max(), residual[11001:].max()) <= peak * 10**(-40 / 20)


def test_de_ess_rejects_loud_stopband_tone_with_distributed_sibilance():
    sr = 96000
    t = np.arange(sr) / sr
    sibilance = sum(.02 * np.sin(2 * np.pi * hz * t) for hz in range(5200, 7601, 100))
    x = (.25 * np.sin(2 * np.pi * 11001 * t) + sibilance)[:, None]
    y = _render('vocals', x, {'de_ess': {}}, sr)
    residual = abs(np.fft.rfft((x - y)[:, 0]))
    peak = residual[4500:9001].max()
    assert peak > 0. and np.linalg.norm(y) < np.linalg.norm(x)
    assert max(residual[:3500].max(), residual[11001:].max()) <= peak * 10**(-40 / 20)


@pytest.mark.parametrize('sr', [44100, 48000, 96000])
def test_de_ess_has_stable_zero_phase_impulse_response(sr):
    # A single detector frame holds the gain constant, exposing filter phase.
    n = round(.01 * sr)
    x = np.zeros((n - (n % 2 == 0), 1))
    x[len(x) // 2, 0] = .8
    response = x - _render('vocals', x, {'de_ess': {}}, sr)
    peak = abs(response).max()
    assert 0 < peak < .8 and abs(response).argmax() == len(x) // 2
    np.testing.assert_allclose(response, response[::-1], rtol=0., atol=peak * 1e-6)


def test_de_ess_ratio_knee_and_exact_bypass():
    sr = 48000
    t = np.arange(sr) / sr
    for ratio in (.20, .425):
        band = .4 * ratio * np.sin(2 * np.pi * 6000 * t)
        voice = .4 * np.sqrt(1 - ratio**2) * np.sin(2 * np.pi * 1000 * t)
        x = (voice + band)[:, None]
        y = _render('vocals', x, {'de_ess': {}})
        if ratio < .25:
            assert x.tobytes() == y.tobytes()
        else:
            middle = slice(sr // 4, 3 * sr // 4)
            measured = y[middle, 0] @ band[middle] / (band[middle] @ band[middle])
            assert 20 * np.log10(measured) == pytest.approx(-1.5, abs=.001)


def test_de_ess_active_gate_attack_release_and_linear_interpolation():
    sr, hop = 48000, 480
    t = np.arange(40 * hop) / sr
    x = (.4 * np.cos(2 * np.pi * 6000 * t))[:, None]
    x[20 * hop:] *= .1  # still pure sibilance, but 20 dB below p90
    y = _render('vocals', x, {'de_ess': {'max_reduction_db': 3.5}})
    sos = signal.butter(8, (4500, 9000), 'bandpass', fs=sr, output='sos')
    band = signal.sosfiltfilt(sos, x, axis=0, padlen=round(.002 * sr))
    floor = 10**(-3.5 / 20)
    attack = floor + (1 - floor) * np.exp(-np.arange(1, 21) * 10 / 3)
    release = 1 + (attack[-1] - 1) * np.exp(-np.arange(1, 21) * 10 / 40)
    envelope = np.interp(np.arange(len(x)), (hop - 1) / 2 + hop * np.arange(40), np.r_[attack, release])
    np.testing.assert_allclose(y, x - band + envelope[:, None] * band, rtol=0., atol=1e-14)


@pytest.mark.parametrize('sr', [8000, 9000, 16000, 18000])
def test_de_ess_nyquist_and_short_excerpt_guard(sr):
    x = np.sin(2 * np.pi * 6000 * np.arange(17) / sr)[:, None]
    y = _render('vocals', x, {'de_ess': {}}, sr)
    assert y.shape == x.shape and np.isfinite(y).all()
    if sr <= 9000:
        assert np.array_equal(x, y)


@pytest.mark.parametrize('name,lo,hi,threshold,cut', [
    ('bass', 160, 350, 3., 2.), ('other', 220, 400, 2.5, 1.5),
])
def test_de_mud_threshold_and_bounded_zero_phase_cut(name, lo, hi, threshold, cut):
    sr, n = 48000, 16384
    f = np.fft.rfftfreq(n, 1 / sr)
    recipe = {'de_mud': {'cut_db': cut}}
    for boost in (threshold - .3, threshold + .3):
        # A displaced impulse has flat spectral density. Raise only the target band.
        spectrum = np.exp(1j * np.pi * np.arange(len(f)) / 2)
        spectrum[(f >= lo) & (f < hi)] *= 10**(boost / 20)
        x = np.fft.irfft(spectrum)[:, None]
        y = _render(name, x, recipe)
        if boost < threshold:
            assert y.tobytes() == x.tobytes()
        else:
            assert not np.array_equal(x, y)
    t = np.arange(sr) / sr
    wave = .4 * np.sin(2 * np.pi * np.sqrt(lo * hi) * t)
    x = np.column_stack((wave, -wave))
    y = _render(name, x, recipe)
    np.testing.assert_allclose(y[4000:-4000], x[4000:-4000] * 10**(-cut / 20), rtol=0., atol=1e-12)
    assert np.array_equal(_render(name, x, {'de_mud': {'cut_db': 0.}}), x)
    for hz in (lo - 20, hi + 20, 1000):
        clean = (.3 * np.sin(2 * np.pi * hz * t))[:, None]
        assert _render(name, clean, recipe).tobytes() == clean.tobytes()


def test_de_mud_does_not_discard_partial_final_window():
    x = np.zeros((24575, 1))
    x[16384:, 0] = .3 * np.sin(2 * np.pi * 240 * np.arange(8191) / 48000)
    y = _render('bass', x, {'de_mud': {'cut_db': 2.}})
    assert np.linalg.norm(y) < .85 * np.linalg.norm(x)


@pytest.mark.parametrize('sr', [44100, 48000, 96000])
@pytest.mark.parametrize('channels', [1, 2])
def test_resampling_exact_frames_and_envelope_alignment(sr, channels):
    t = np.arange(sr // 2 + 13) / sr
    pulses = sum(np.exp(-((t - centre) / .003)**2) for centre in (.041, .173, .325, .411))
    x = np.column_stack((pulses * np.sin(2 * np.pi * 713 * t),
                         pulses * np.cos(2 * np.pi * 960 * t)))[:, :channels].astype(np.float32)
    stereo = to_stereo(x)
    assert stereo.shape == (len(x), 2) and np.array_equal(from_stereo(stereo, channels), x)
    model = resample_audio(stereo, sr, 44100)
    ratio = Fraction(44100, sr).limit_denominator(1000)
    expected = signal.resample_poly(stereo.astype(np.float64), ratio.numerator, ratio.denominator,
                                    axis=0, window=('kaiser', 5.))
    assert model.dtype == np.float64 and np.array_equal(model, expected)
    y = roundtrip_align(resample_audio(from_stereo(model, channels), 44100, sr), len(x))
    assert len(x) % 2 == 1 and y.shape == x.shape

    def envelope(pcm):
        power = np.mean(pcm.astype(np.float64)**2, axis=1)
        return np.sqrt(np.convolve(power, np.ones(round(.001 * sr)), mode='same'))

    lag = np.argmax(signal.correlate(envelope(y), envelope(x), method='fft')) - (len(x) - 1)
    assert abs(lag) / sr <= .0005


@pytest.mark.parametrize('sr', [44100, 48000, 96000])
def test_roundtrip_preserves_exact_sample_zero_and_interior_impulse_positions(sr):
    x = np.zeros((48001, 2))
    x[0, 0], x[23001, 1] = 1., .5
    raw = resample_audio(resample_audio(x, sr, 44100), 44100, sr)
    if sr == 96000:
        assert len(raw) == 48003  # Centre-trimming would advance both channels.
    y = roundtrip_align(raw, len(x))
    assert y.shape == x.shape and np.array_equal(abs(y).argmax(axis=0), [0, 23001])


def test_tail_padding_tail_trim_and_true_stereo_downmix():
    x = np.arange(22, dtype=np.float64).reshape(11, 2)
    assert np.array_equal(roundtrip_align(x, 6), x[:6])
    assert np.array_equal(roundtrip_align(x, 13), np.vstack([x, np.zeros((2, 2))]))
    assert np.array_equal(from_stereo(x, 1), (x[:, :1] + x[:, 1:]) / 2)


def test_finalize_delivery_uses_custom_stricter_peak_fn():
    sr = 44100
    x = np.full((1024, 2), 0.2, dtype=np.float64)
    y = np.full((1024, 2), 0.5, dtype=np.float64)
    # Custom oversampled peak meter reports hotter than sample peak (-6.02 dBFS).
    delivered, gain = finalize_delivery(x, y, sr, False, peak_fn=lambda arr, rate: -0.5)
    assert gain == pytest.approx(-1.06 - (-0.5), abs=1e-12)
    np.testing.assert_allclose(delivered, y * 10.0 ** (gain / 20.0), rtol=0.0, atol=1e-15)
    ident, ident_gain = finalize_delivery(x, y, sr, True, peak_fn=lambda arr, rate: 99.0)
    assert ident is x and ident_gain == 0.0
