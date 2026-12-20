"""HF synthesis must be additive, clearly marked and separate from the master."""
import ast
import hashlib
import json
from pathlib import Path

from mutagen.flac import FLAC
import numpy as np
import pytest

import rnext
from rnext.album.pcm import decode, write_flac24
from rnext.dsp.hf_preview import hf_preview, run_dsp_harmonic_bwe_preview

SR = 48000
CUTOFF = 8000.


def _bandlimited(cutoff=CUTOFF):
    n = 24001  # odd length, partial STFT tail
    noise = np.random.default_rng(328).normal(size=(n, 2))
    spectrum = np.fft.rfft(noise, axis=0)
    spectrum[np.fft.rfftfreq(n, 1/SR) >= cutoff] = 0
    x = np.fft.irfft(spectrum, n=n, axis=0)
    return x * (.35 / np.max(abs(x)))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_product_has_no_research_imports():
    for file in Path(rnext.__file__).parent.rglob('*.py'):
        for node in ast.walk(ast.parse(file.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                imports = [node.module or '']
            elif isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            else:
                continue
            assert not any(name.split('.')[0] == 'research' for name in imports), file


@pytest.mark.parametrize('mono', [True, False])
def test_exact_additive_identity_and_observed_band_preserved(mono):
    x = _bandlimited()
    if mono:
        x = x[:, 0]
    before = x.copy()
    result = run_dsp_harmonic_bwe_preview(x, SR, CUTOFF)
    assert not result.bypassed and result.synthesized_hf_band and result.is_generative_preview
    assert result.not_original_restoration and result.observed_cutoff_hz == CUTOFF
    assert np.array_equal(x, before)
    assert np.array_equal(result.preview, x + result.synthesized_band)
    assert result.preview.shape == result.synthesized_band.shape == x.shape
    assert np.max(abs(result.preview)) <= .99
    band = np.fft.rfft(result.synthesized_band, axis=0)
    observed = np.fft.rfftfreq(len(x), 1/SR) <= CUTOFF
    assert abs(band[observed]).max() < 1e-10
    assert abs(band[~observed]).max() > 1.


@pytest.mark.parametrize('reason', ['fullband_hf_already_present', 'zero_headroom_clamped_synth'])
def test_bypass_is_exact_and_emits_nothing(tmp_path, reason):
    if reason == 'fullband_hf_already_present':
        x = np.random.default_rng(12).normal(0., .07, (SR, 2))
    else:
        x = _bandlimited()
        x *= .995 / np.max(abs(x))
    source, directory = tmp_path / 'source.flac', tmp_path / 'previews'
    write_flac24(source, x, SR)
    digest = _digest(source)
    result = run_dsp_harmonic_bwe_preview(x, SR, CUTOFF)
    assert np.array_equal(result.preview, x) and not result.synthesized_band.any()
    assert result.bypassed and result.reason == reason
    info = hf_preview(source, directory, cutoff_hz=CUTOFF)
    assert info['bypassed'] is True and info['reason'] == reason
    assert info['synthesized_hf_band'] is False and info['is_generative_preview'] is False
    assert info['not_original_restoration'] is True and info['files'] == {}
    assert not list(directory.glob('*')) and _digest(source) == digest


def test_automatic_cutoff_requires_evidence_and_never_lowers_explicit_full_band():
    x = _bandlimited(12000.)
    auto = run_dsp_harmonic_bwe_preview(x, SR)
    assert auto.synthesized_hf_band and auto.observed_cutoff_hz is not None
    assert run_dsp_harmonic_bwe_preview(x, SR, SR / 2).bypassed
    assert run_dsp_harmonic_bwe_preview(np.zeros_like(x), SR).bypassed
    for bad in (-100., 0., np.nan, np.inf):
        with pytest.raises(ValueError, match='cutoff_hz'):
            run_dsp_harmonic_bwe_preview(x, SR, bad)


def test_three_companions_are_tagged_hash_bound_and_not_the_master(tmp_path):
    source, directory = tmp_path / '01. Live.flac', tmp_path / 'previews'
    write_flac24(source, _bandlimited(), SR)
    digest = _digest(source)
    pcm, _ = decode(source)
    info = hf_preview(source, directory, cutoff_hz=CUTOFF, case_id='case-01')
    assert {p.name for p in directory.iterdir()} == {
        '01. Live.hf_preview.flac', '01. Live.synthesized_band_only.flac',
        '01. Live.hf_preview.sidecar.json',
    }
    assert set(info['files'].values()) == {p.name for p in directory.iterdir()}
    paths = {key: directory / name for key, name in info['files'].items()}
    assert json.loads(paths['sidecar_json'].read_text(encoding='utf-8')) == info
    assert not info['bypassed'] and info['synthesized_hf_band'] and info['is_generative_preview']
    assert info['not_original_restoration'] and info['enhance_opt_in_derivative']
    assert info['source_sha256'] == digest == _digest(source) and info['source_untouched_verified']
    assert info['derivative_sha256'] == _digest(paths['derivative_flac'])
    assert info['synthesized_band_sha256'] == _digest(paths['synthesized_band_only_flac'])
    for key, role in (('derivative_flac', 'bwe_preview_derivative'),
                      ('synthesized_band_only_flac', 'synthesized_band_only')):
        tags = {'SYNTHESIZED_HF_BAND': 'true', 'OBSERVED_CUTOFF_HZ': '8000.0',
                'IS_GENERATIVE_PREVIEW': 'true', 'NOT_ORIGINAL_RESTORATION': 'true',
                'ENHANCE_OPT_IN_DERIVATIVE': 'true', 'SOURCE_SHA256': digest,
                'BWE_TRACK_ROLE': role, 'BWE_ARM': 'dsp_harmonic_bwe_preview',
                'CASE_ID': 'case-01', 'MR_SYNTHESIZED_HF': '1'}
        assert info['tags'][key] == tags
        audio = FLAC(paths[key])
        assert audio.info.bits_per_sample == 24 and audio.info.sample_rate == SR
        for name, value in tags.items():
            assert audio[name] == [value]
    preview, _ = decode(paths['derivative_flac'])
    band, _ = decode(paths['synthesized_band_only_flac'])
    assert band.any() and np.array_equal(preview, pcm + band)
    assert np.array_equal(decode(source)[0], pcm)


@pytest.mark.parametrize('symlink', [True, False])
def test_source_alias_refused_before_publishing_any_artifact(tmp_path, symlink):
    source, directory = tmp_path / 'original.flac', tmp_path / 'previews'
    write_flac24(source, _bandlimited(), SR)
    digest = _digest(source)
    directory.mkdir()
    alias = directory / 'track.hf_preview.sidecar.json'
    if symlink:
        alias.symlink_to(source)
    else:
        alias.hardlink_to(source)
    with pytest.raises(ValueError, match='existing preview'):
        hf_preview(source, directory, stem='track', cutoff_hz=CUTOFF)
    with pytest.raises(ValueError, match='stem'):
        hf_preview(source, directory, stem='../outside', cutoff_hz=CUTOFF)
    assert list(directory.iterdir()) == [alias] and _digest(source) == digest
