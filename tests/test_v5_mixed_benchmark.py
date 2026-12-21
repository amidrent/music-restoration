"""Offline T7 checks: real PCM, controls, tags and both conjunctive gates."""
import csv
import json
from pathlib import Path
from statistics import median

from mutagen.flac import FLAC
import mr_dsp
import numpy as np
import pytest

from research import v5_battle_benchmark as battle, v5_mixed_benchmark as mixed
from rnext.album import quality
from rnext.album.pcm import decode
from rnext.dsp import stereo_safety
from rnext.tools import diagnosis


@pytest.mark.parametrize('case', [c for c in mixed.CASES if c.kind in ('brickwall', 'composite')],
                         ids=lambda case: f'{case.kind}-{case.bpm}')
def test_limiter_and_clipper_are_independent(case):
    x = mixed.fixture(case)
    assert x.shape == (6 * mixed.SR, 2) and np.isfinite(x).all()
    assert not np.array_equal(x[:, 0], x[:, 1])
    assert np.array_equal(x, mixed.fixture(case))
    x = np.rint(x / quality.LSB) * quality.LSB
    d = diagnosis.diagnose(x, mixed.SR, 24)
    assert d['dynamics']['limited_evidence'] and not d['v5_preserve']
    assert d['clip_diagnosis']['hard_clip_evidence'] == (case.kind == 'composite')
    if case.kind == 'brickwall':
        y = mr_dsp.transient_expand(x, x, mixed.SR, strength=mixed.STRENGTH)
        metrics = diagnosis.metrics(x, y, mixed.SR)
        assert metrics['dr14_delta'] >= 1.5 and metrics['crest_delta'] >= 1.5
        assert -.02 <= metrics['corr_delta'] <= .02 and metrics['tp_dbfs'] <= -1
        assert metrics['spectral_drift_db'] <= .8 and metrics['pumping_p95_db'] <= 2
        assert not metrics['spikes'] and not metrics['clips']
        stereo = stereo_safety.evaluate_stereo_safety(x, x, y, mixed.SR, is_defect=True)
        gates = stereo_safety.check_stereo_safety_gates(stereo['metrics'], is_defect=True, require_pre_gain=False)
        assert gates['passed'], gates['violations']


def test_active_windows_survive_quiet_intro_outro_padding():
    case = next(c for c in mixed.CASES if c.kind == 'brickwall')
    x = np.rint(mixed.fixture(case) / quality.LSB) * quality.LSB
    # 12 s quiet padding on both sides simulates a rock track's intro/outro.
    pad = np.zeros((12 * mixed.SR, 2), dtype=x.dtype)
    padded = np.vstack([pad, x, pad])
    d_base = diagnosis.diagnose(x, mixed.SR, 24)
    d_pad = diagnosis.diagnose(padded, mixed.SR, 24)
    assert d_base['dynamics']['limited_evidence'] and d_pad['dynamics']['limited_evidence']
    assert d_pad['dynamics']['crest_db'] > d_base['dynamics']['crest_db'] + 4.0
    assert d_pad['dynamics']['active_crest_db'] == pytest.approx(d_base['dynamics']['active_crest_db'], abs=0.05)


def test_phase_double_can_pass_dynamics_but_fail_frozen_itd_gate():
    # A fixed phase displacement on the guitars competes with a centred kick.
    # This development case must not be published on DR and crest alone.
    case = mixed.Case('brickwall', 71021, 120, phase_double=True)
    x = np.rint(mixed.fixture(case) / quality.LSB) * quality.LSB
    y = mr_dsp.transient_expand(x, x, mixed.SR, strength=.28)
    assert diagnosis.metrics(x, y, mixed.SR)['dr14_delta'] > 1.5
    stereo = stereo_safety.evaluate_stereo_safety(x, x, y, mixed.SR, is_defect=True)
    gates = stereo_safety.check_stereo_safety_gates(stereo['metrics'], is_defect=True, require_pre_gain=False)
    assert not gates['passed'] and any('itd_drift_samples' in v for v in gates['violations'])


def test_clean_and_transcode_published_bit_exact_with_isolated_preview(tmp_path):
    cases = [next(c for c in mixed.CASES if c.kind == kind) for kind in ('dense_clean', 'lossy')]
    source = mixed.build_sources(tmp_path, cases, seconds=1)
    album = battle.OfflineAlbum(source, tmp_path)
    clean, lossy = album.tracks
    for fixture, track in zip(cases, album.tracks, strict=True):
        mixed.check_profile(fixture, track)
        assert track['v5_preserve'] and not track['dynamics']['limited_evidence']
    assert not clean['transcode_screen']['flagged'] and lossy['transcode_screen']['flagged']
    dry = mixed._recipe(album, clean)
    assert 'preview_candidate_id' not in dry and not list(album.work.rglob('*.hf_preview.flac'))
    wet = mixed._recipe(album, lossy)
    report = album.commit([dry, wet])
    assert report['album_gain_db'] == report['new_edge_clicks'] == 0
    assert report['boundaries'][0]['stereo']['passed']
    for t, rec, master in zip(album.tracks, report['tracks'], sorted(album.dest.glob('*.flac')), strict=True):
        assert rec['qc']['bit_exact_pcm'] and not rec['accepted']
        np.testing.assert_array_equal(decode(master)[0], decode(source / t['filename'])[0])
        assert 'MR_SYNTHESIZED_HF' not in FLAC(master)
    clean_record, preview_record = report['tracks']
    assert not clean_record['synthesized_hf_band'] and preview_record['synthesized_hf_band']
    paths = preview_record['preview_artifacts']
    assert len(paths) == 3 and all(Path(p).parent == Path('previews') for p in paths.values())
    assert mixed.verify_preview(album.dest, source / lossy['filename'], paths,
                                lossy['transcode_screen']['cutoff_hz']) <= quality.LSB / 2
    assert 'synthesized_hf_band' in (album.dest / 'report.html').read_text()
    derivative = FLAC(album.dest / paths['derivative_flac'])
    del derivative['MR_SYNTHESIZED_HF']
    derivative.save()
    # The tag check must be independent of the companion's container digest.
    sidecar = album.dest / paths['sidecar_json']
    metadata = json.loads(sidecar.read_text())
    metadata['derivative_sha256'] = mixed.sha256_file(album.dest / paths['derivative_flac'])
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='E7 tags'):
        mixed.verify_preview(album.dest, source / lossy['filename'], paths, lossy['transcode_screen']['cutoff_hz'])


@pytest.mark.parametrize(('field', 'bad'), [('dr14_delta', 1.4999), ('crest_delta', 1.4999),
                                           ('corr_delta', -.02001), ('corr_delta', .02001),
                                           ('pumping_p95_db', 2.001), ('spectral_drift_db', .801),
                                           ('tp_dbtp', -.999), ('spikes', 1)])
def test_no_rounding_or_compensation_across_rails(field, bad):
    row = dict(limited_evidence=True, repaired=True, bit_exact_pcm=False, dr14_delta=1.5, crest_delta=1.5,
               tp_dbtp=-1., clips=0, spikes=0, corr_delta=-.02, pumping_p95_db=2., spectral_drift_db=.8)
    mixed.check_rails(row)
    with pytest.raises(ValueError):
        mixed.check_rails({**row, field: bad})


def test_perceptual_audit_does_not_substitute_spectral_scores(monkeypatch):
    monkeypatch.setattr(battle.shutil, 'which', lambda name: None)
    monkeypatch.setattr(battle.metadata, 'distributions', lambda: [])
    monkeypatch.setattr(battle.util, 'find_spec', lambda name: None)
    assert battle.perceptual_audit() == {'available': False, 'fabricated': False,
                                        'reason': 'no verified PEAQ/ViSQOL binary installed'}
    monkeypatch.setattr(battle.shutil, 'which', lambda name: name == 'visqol')
    with pytest.raises(RuntimeError, match='needs verification'):
        battle.perceptual_audit()


@pytest.mark.parametrize(('limited', 'v5', 'v4', 'fallback', 'selected'), [
    (True, '', '', '', 'v4_default'),
    (True, '', 'dynamic_arc', '', 'v5_tuned'),
    (False, 'dynamic_arc', 'dynamic_arc', '', 'identity'),
    (True, 'dynamic_arc', 'dynamic_arc', '', 'v4_default+expand'),
    (True, 'dynamic_arc', 'dynamic_arc', 'pumping', 'identity'),
    (True, 'listen_or_render', 'dynamic_arc', '', 'identity'),
])
def test_proxy_only_selects_safe_recipes(monkeypatch, limited, v5, v4, fallback, selected):
    def trial(album, profile, x, schedule, *, composite=False):
        rejection = fallback if composite else (v5 if schedule == 'v5_tuned' else v4)
        return dict(candidate_id=schedule + ('+expand' if composite else ''), schedule=schedule,
                    cost=2 if schedule == 'v5_tuned' else 1, rejection=rejection)

    monkeypatch.setattr(battle, '_proxy_trial', trial)
    decision, trials = battle._select(None, {'dynamics': {'limited_evidence': limited}}, None)
    assert decision == selected
    assert set(battle.SCHEDULES) <= trials.keys()
    assert ('composite' in trials) == (limited and v5 == v4 == 'dynamic_arc')


def test_published_battle_is_paired_and_reports_unrounded_gates():
    # Verify the small published tables without fetching or reprocessing audio.
    root = battle.DOCS / 'v5'
    summary = json.loads((root / 'battle-summary.json').read_text())
    rows = list(csv.DictReader((root / 'battle-cases.csv').read_text().splitlines()))
    assert len(rows) == 120 and not summary['PEAQ']['fabricated']
    assert not summary['audio_qa']['is_evidence'] and 'NON-LLM' in summary['proxy']
    pins = json.loads((battle.DOCS / 'declipping-corpus.json').read_text())['cases']
    for arm in battle.ARMS:
        observed = [r for r in rows if r['arm'] == arm]
        assert {(r['recording'], r['split']) for r in observed} == {(p['id'], p['split']) for p in pins}
        clean = [r for r in observed if r['split'] == 'clean_control']
        assert len(clean) == 10 and all(r['bit_exact_pcm'] == 'True' and r['repaired'] == 'False'
                                        and float(r['album_gain_db']) == 0 for r in clean)
        result = summary['arms'][arm]
        for name, count in [('damaged', 30), ('holdout', 21)]:
            group = [r for r in observed if r['split'] != 'clean_control' and name in ('damaged', r['split'])]
            assert len(group) == result[name]['n'] == count
            delta = [float(r['sdr_db']) - float(r['input_sdr_db']) for r in group]
            assert median(delta) == result[name]['median_delta_sdr_db']
            for key in ('baseline', 'A-SPADE', 'SS-PEW'):
                assert result[name]['wins'][key] == sum(g > float(r[key]) for g, r in zip(delta, group))
        if arm != 'v4-factory':
            assert result['rounded_floor_passed'] == (result['damaged']['median_delta_sdr_db'] >= 19.364
                                                      and result['holdout']['median_delta_sdr_db'] >= 17.287)
            exact = summary['exact_v4_floors_db']
            assert result['exact_v4_floor_passed'] == (result['damaged']['median_delta_sdr_db'] >= exact['damaged']
                                                       and result['holdout']['median_delta_sdr_db'] >= exact['holdout'])
            assert result['sdr_gate_passed'] == result['exact_v4_floor_passed']
            assert result['ss_pew_target_met'] == (result['damaged']['wins']['SS-PEW'] >= 28)
    assert summary['sdr_gate_passed'] == all(summary['arms'][k]['sdr_gate_passed'] for k in battle.ARMS[1:])


def test_fidelity_uses_single_gain_and_no_time_shift():
    x = np.random.default_rng(71500).normal(0., .05, (16384, 1))
    exact = battle.fidelity(x, x * .5, 48000)
    assert exact['sdr_db'] is None
    assert all(value == 0. for key, value in exact.items() if key != 'sdr_db')
    altered = battle.fidelity(x, np.diff(x, axis=0, prepend=0.), 48000)
    assert all(v > 0 for v in altered.values())
