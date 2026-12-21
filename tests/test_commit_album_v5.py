"""Exercise the sealed API through real lossless rendering, listening and local delivery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from mutagen.flac import FLAC
import numpy as np
from PIL import Image
import pytest

from rnext.album import critic, metadata, peaks, pipeline, quality
from rnext.album.pcm import decode, write_flac24
from rnext.album.store import canonical, inventory
from rnext.dsp import rust_backend
from rnext.tools import handlers, render
from rnext.tools.manifest import ToolError, ToolState
from rnext.tools.mcp import Server

SR = 8000
MR = Path(__file__).resolve().parents[1] / 'mr'


def _noise(*, sr=SR, seconds=2, scale=.045, dc=0.):
    return np.random.default_rng(49).normal(0., scale, (seconds * sr, 2)) + dc


def _entry(recipe='identity', track='001', **opts):
    return dict(track_id=track, recipe_candidate_id=recipe, **opts)


class Album:
    def __init__(self, root, *signals, sr=SR, **options):
        self.source, self.work, self.dest = root / 'source', root / 'work', root / 'release'
        self.source.mkdir()
        for i, x in enumerate(signals, 1):
            write_flac24(self.source / f'{i:02d} - Song {i}.flac', x, sr)
        settings = {'offline': True, 'album_name': 'Artist - Test', 'input_roots': [str(self.source)],
                    'dest_local': str(self.dest), **options}
        self.job = handlers.call_tool('init_job', settings, self.work)['job_id']

    def call(self, name, **fields):
        return handlers.call_tool(name, dict(job_id=self.job, **fields), self.work)

    def render(self, tool='de_dc', track='001', excerpt=None, **params):
        scope = dict(scope='excerpt', excerpt_id=excerpt) if excerpt else dict(scope='full')
        return self.call('render_candidate', track_id=track, steps=[dict(tool=tool, params=params)], **scope)

    def listen(self, row, **options):
        fields = {'track_id': row['track_id'], 'candidates': [row['candidate_id']], 'listen': True}
        if row['scope'] == 'excerpt':
            fields['source_excerpt_id'] = row['excerpt_id']
        else:
            fields['source_full'] = True
        return self.call('compare_candidates', **{**fields, **options})

    def refused(self, code, *entries):
        with pytest.raises(ToolError) as err:
            self.call('commit_album', plan=list(entries))
        assert err.value.code == code, str(err.value)
        assert not self.dest.exists()
        return str(err.value)


def test_preserve_denies_even_reviewed_no_op_and_mixed_chain(tmp_path):
    a = Album(tmp_path, _noise(), _noise(dc=.04))
    assert a.call('analyze_track', track_id='001')['v5_preserve']
    before = inventory(a.source)
    trial = a.render('declip', iterations=100)
    assert trial['no_op'] and a.listen(trial)['accepted']
    a.refused('UNSUPPORTED_EDIT', _entry(trial['candidate_id']), _entry(track='002'))
    expanded = a.render('transient_expand', strength=0.)
    a.refused('UNSUPPORTED_EDIT', _entry(expanded['candidate_id']), _entry(track='002'))
    mixed = a.call('render_candidate', track_id='002', scope='full', steps=[
        {'tool': 'de_dc', 'params': {}}, {'tool': 'declip', 'params': {'iterations': 100}}])
    assert 'declip' in a.refused('UNSUPPORTED_EDIT', _entry(), _entry(mixed['candidate_id'], '002'))
    a.refused('INVALID_ARGUMENT', _entry())
    a.refused('INVALID_ARGUMENT', _entry(), _entry())
    a.refused('INVALID_ARGUMENT', _entry(), _entry(track='002', accepted=True))
    a.refused('UNKNOWN_ARTIFACT', _entry(), _entry(trial['candidate_id'], '002'))
    assert inventory(a.source) == before


def test_excerpt_metrics_or_three_way_never_authorize_full_commit(tmp_path):
    a = Album(tmp_path, _noise(seconds=6, dc=.04))
    clip = a.call('extract_excerpt', track_id='001', start_sample=0, end_sample=SR * 5)
    excerpt = a.render(excerpt=clip['excerpt_id'])
    assert a.listen(excerpt)['accepted']
    a.refused('SCOPE_MISMATCH', _entry(excerpt['candidate_id']))
    full = a.render()
    key = full['candidate_id']
    assert not a.listen(full, listen=False)['accepted']
    a.refused('AUDIO_QA_REQUIRED', _entry(key))
    other = a.render(mode='hpf')
    a.listen(full, candidates=[key, other['candidate_id']])
    a.refused('AUDIO_QA_REQUIRED', _entry(key))
    assert a.listen(full)['accepted']
    with ToolState(a.work) as state, state.db:
        state.db.execute("UPDATE tool_verdicts SET candidate_sha256=? WHERE candidate_id=? AND n_clips=2",
                         (excerpt['sha256'], key))
    a.refused('AUDIO_QA_REQUIRED', _entry(key))
    Path(full['path']).write_bytes(b'changed after listen')
    a.refused('HASH_MISMATCH', _entry(key))


@pytest.mark.parametrize('verdict', ['flag', 'unsure'])
def test_veto_cannot_publish_and_explicit_identity_reports_rejection(tmp_path, monkeypatch, verdict):
    a = Album(tmp_path, _noise(dc=.04))
    row = a.render()
    assert a.listen(row)['accepted']
    monkeypatch.setattr(critic.OfflineCritic, 'listen', lambda *args: {
        'status': 'offline_mock', 'verdict': verdict, 'accepted': False, 'defects': ['clicks']})
    assert not a.listen(row)['accepted']
    a.refused('AUDIO_QA_REQUIRED', _entry(row['candidate_id']))
    if verdict == 'flag':
        result = a.call('commit_album', plan=[_entry()], publish=False)
        assert not result['published'] and not a.dest.exists() and not result['delivery']
        report = json.loads(Path(result['report_json']).read_text())
        track, = report['tracks']
        assert track['qc']['bit_exact_pcm'] and not track['accepted']
        rejected, = track['agent_trace']['rejected_trials']
        assert rejected['reason'] == 'flag' and rejected['defects'] == ['clicks']


@pytest.mark.parametrize('status', ['offline_mock', 'budget_exhausted', 'http_429', 'unknown_after_interruption'])
def test_live_job_rejects_mock_provider_failure_and_unsettled_budget(tmp_path, status, monkeypatch):
    a = Album(tmp_path, _noise(dc=.04), offline=False, drive=False)
    row = a.render()
    if status == 'unknown_after_interruption':
        with ToolState(a.work) as state:
            state.reserve(a.job, 'USD', 'lost', 73_728, 2_000_000)
    else:
        monkeypatch.setattr(critic.NativeCritic, 'listen', lambda *args, **kwargs: {
            'status': status, 'accepted': status == 'offline_mock'})
        a.listen(row)
    a.refused('AUDIO_QA_STOPPED', _entry(row['candidate_id']))


@pytest.mark.parametrize('metric', ['corr_delta', 'pumping_p95_db', 'tp_dbtp', 'ild_drift_db'])
def test_unsafe_listened_pcm_fails_closed_without_step_down(tmp_path, monkeypatch, metric):
    source = _noise(dc=.04)
    tool, params = 'de_dc', {}
    if metric == 'corr_delta':
        def shifted(x, *args):
            y = x - x.mean(axis=0)
            y[:, 1] += .035 * y[:, 0]  # passes the v4 +.06 guard but violates v5
            return y
        monkeypatch.setattr(render, '_chain', shifted)
    elif metric == 'ild_drift_db':
        # Channel imbalance fails the frozen stereo gates even at unchanged correlation.
        monkeypatch.setattr(render, '_chain', lambda x, *args: (x - x.mean(axis=0)) * [1.05, .95])
    elif metric == 'pumping_p95_db':
        source = np.random.default_rng(47).normal(0., .15, (2*SR, 2)).clip(-.115, .115)
        tool, params = 'transient_expand', {'strength': 1.}
        gains = 10**(np.repeat([1.1, -1.1]*10, SR//10)[:, None]/20)
        monkeypatch.setattr(render, '_chain', lambda x, *args: x * gains)
    a = Album(tmp_path, source, allow_clean_trim=True)
    row = a.render(tool, **params)
    if metric == 'corr_delta':
        assert .02 < row['metrics'][metric] < .06
    elif metric == 'pumping_p95_db':
        assert row['metrics'][metric] > 2 and row['metrics']['spectral_drift_db'] <= .8
    elif metric == 'tp_dbtp':
        measure = peaks.measure
        monkeypatch.setattr(peaks, 'measure', lambda *args, **kw: {**measure(*args, **kw), 'r128_upper_dbtp': -.99})
    assert a.listen(row)['accepted']
    # Cached metrics are not evidence, and must not suppress the decoded safety pass.
    with ToolState(a.work) as state, state.db:
        state.db.execute("UPDATE tool_artifacts SET record=? WHERE id=?",
                         (canonical(dict(row, metrics={})), row['candidate_id']))
    monkeypatch.setattr(render, '_chain', lambda *args: pytest.fail('silent re-render'))
    message = a.refused('SAFETY_RAIL_FAILED', _entry(row['candidate_id']))
    assert metric in message and '=' in message
    assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']


def test_full_commit_private_abx_tagged_pcm_and_isolated_hf(tmp_path):
    sr = 48000
    x = _noise(sr=sr, scale=.10, dc=.015)
    clean = _noise(sr=sr)
    spectrum = np.fft.rfft(clean, axis=0)
    spectrum[np.fft.rfftfreq(len(clean), 1/sr) >= 8000] = 0
    clean = np.fft.irfft(spectrum, axis=0)
    a = Album(tmp_path, x, clean, sr=sr)
    before = inventory(a.source)
    assert a.call('analyze_track', track_id='002')['v5_preserve']
    row = a.render()
    preview = a.render('hf_preview', track='002', cutoff_hz=8000)
    assert preview['synthesized_hf_band']
    a.refused('UNSUPPORTED_EDIT', _entry(), _entry(preview['candidate_id'], '002'))
    a.refused('UNSUPPORTED_EDIT', _entry(preview_candidate_id=row['candidate_id']), _entry(track='002'))
    assert a.listen(row)['accepted']
    plan = [_entry(track='002', preview_candidate_id=preview['candidate_id']), _entry(row['candidate_id'])]
    staged = a.call('commit_album', plan=plan, publish=False)
    assert not a.dest.exists() and Path(staged['report']).is_relative_to(a.work / 'jobs' / a.job / 'scratch')
    result = a.call('commit_album', plan=plan)
    assert result['job_id'] == a.job and result['published'] and result['processed'] == 1
    assert result['delivery']['local']['verified_files'] == len(inventory(a.dest))
    assert result['max_tp_dbtp'] <= -1 and result['arc_drift_lu'] <= .5 and result['new_edge_clicks'] == 0
    assert result['album_gain_db'] == 0 and result['exposure_micro'] == {'USD': 0, 'CU': 0}
    assert result['blind_report'] == (a.dest / 'report.html').as_uri() + '#blind'
    doc = json.loads((a.dest / 'report.json').read_text())
    assert str(tmp_path) not in json.dumps(doc) and doc['schema'] == 'mr-album/v5'
    assert not doc['release']['cover'] and not result['synced']
    first, second = doc['tracks']
    assert first['agent_trace']['steps'] == row['steps'] and first['proposal']['candidate_sha256'] == row['sha256']
    assert first['critic']['status'] == 'offline_mock' and not first['critic']['is_evidence']
    assert second['synthesized_hf_band'] and second['qc']['bit_exact_pcm']
    assert set(first['qc']['peak_meters']) >= {'poly4_dbfs', 'kaiser8_dbfs', 'seam16_dbfs', 'r128_upper_dbtp'}
    seam, = doc['boundaries']
    assert seam['stereo']['passed'] and seam['derivative_error'] == seam['slope_error'] == seam['curvature_error'] == 0
    masters = sorted(a.dest.glob('*.flac'))
    assert len(masters) == 2 and inventory(a.source) == before
    for master, original, record in zip(masters, [row['path'], a.source / '02 - Song 2.flac'], doc['tracks']):
        pcm, rate = decode(master)
        assert rate == sr and np.array_equal(pcm, decode(original)[0])
        assert hashlib.sha256(pcm.astype('<f4')).hexdigest() == record['qc']['pcm_sha256']
        assert FLAC(master)['album'] == ['Test'] and 'MR_SYNTHESIZED_HF' not in FLAC(master)
    np.testing.assert_array_equal(decode(masters[0])[0][-16:], decode(a.source / '01 - Song 1.flac')[0][-16:])
    companions = inventory(a.dest / 'previews')
    assert len(companions) == 3 and set(companions.values()) == set(preview['preview_sha256'].values())
    for path in (a.dest / 'previews').glob('*.flac'):
        assert FLAC(path)['MR_SYNTHESIZED_HF'] == ['1']
    assert 'synthesized_hf_band' in Path(result['report']).read_text()
    assert not (a.dest / 'abx-key.json').exists() and result['abx_key'] == staged['abx_key']
    answers = json.loads(Path(result['abx_key']).read_text())
    ballot = tmp_path / 'ballot.json'
    ballot.write_text(json.dumps({'schema': 'mr-abx/v1', 'job': result['job'], 'trials': [
        {'track': '001', 'match': answers['001']['X'], 'prefer': 'none',
         'sample': inventory(a.dest)['listening/001/X.wav']}]}))
    scored = subprocess.run([str(MR), 'score-abx', str(ballot), '--work-dir', result['abx_work_dir'], '--json'],
                            check=True, capture_output=True, text=True, timeout=30)
    assert json.loads(scored.stdout)['correct'] == 1


def test_cli_commits_exact_gain_controlled_stereo_declip(tmp_path):
    t = np.arange(2 * SR) / SR
    v = .32*np.sin(2*np.pi*126*t) + .13*np.sin(2*np.pi*75*t)
    x = np.column_stack([v, np.roll(v, 1)]) + np.random.default_rng(9).normal(0., .025, (len(v), 2))
    a = Album(tmp_path, 1.84 * x.clip(-.435, .435))
    candidate = a.render('declip', iterations=100)
    assert candidate['output_gain_db'] < 0 and a.listen(candidate)['accepted']
    payload = {'job_id': a.job, 'plan': [_entry(candidate['candidate_id'])]}
    cmd = [str(MR), 'tools', 'commit_album', '--input-json', '-', '--work-dir', str(a.work)]
    result = json.loads(subprocess.run(cmd, input=json.dumps(payload), text=True, capture_output=True,
                                       check=True, timeout=40).stdout)
    assert result['processed'] == 1 and result['album_gain_db'] == 0
    track, = json.loads(Path(result['report_json']).read_text())['tracks']
    stereo = track['proposal']['metrics']['stereo_safety']
    assert stereo['max_reliable_diff_pre_gain'] == stereo['polarity_violations'] == 0
    assert np.array_equal(decode(candidate['path'])[0], decode(next(a.dest.glob('*.flac')))[0])


def test_join_preserves_absolute_samples_even_without_derivative_error(monkeypatch):
    source = _noise()[:512]
    shifted = source + quality.LSB
    monkeypatch.setattr(quality, 'decode', lambda path: (source if path == 'source' else shifted, SR))
    tracks = [{'source': 'source', 'id': key} for key in ['001', '002']]
    with pytest.raises(quality.SafetyError, match='edge_error'):
        quality.verify_boundaries(tracks, ['a', 'b'], {'gain_db': 0., 'exact_qa': True})


def test_changed_tagged_file_cannot_be_resealed_during_assembly(tmp_path, monkeypatch):
    a = Album(tmp_path, _noise())
    assemble = pipeline._assemble

    def changed(tracks, *args):
        tracks[0]['master'].write_bytes(b'not the verified master')
        return assemble(tracks, *args)

    monkeypatch.setattr(pipeline, '_assemble', changed)
    assert 'during assembly' in a.refused('SAFETY_RAIL_FAILED', _entry())


def test_metadata_block_and_tagged_pcm_detect_one_lsb_change(tmp_path, monkeypatch):
    a = Album(tmp_path, _noise(dc=.04), require_metadata=True)
    candidate = a.render()
    a.listen(candidate)
    entry = _entry(candidate['candidate_id'])
    assert 'artwork' in a.refused('METADATA_REQUIRED', entry)
    Image.new('RGB', (1000, 1000), 'teal').save(a.source / 'cover.png')
    assert 'lyrics' in a.refused('METADATA_REQUIRED', entry)
    (a.source / '01 - Song 1.lrc').write_text('[00:00.00]Intro\n')
    tag = metadata.tag

    def change_one_sample(source, target, *args, **kwargs):
        x, sr = decode(target)
        x[100, 0] += quality.LSB
        target.unlink()
        write_flac24(target, x, sr)
        return tag(source, target, *args, **kwargs)

    monkeypatch.setattr(metadata, 'tag', change_one_sample)
    assert 'PCM SHA-256' in a.refused('SAFETY_RAIL_FAILED', entry)


def test_clean_peak_conflict_needs_authorization(tmp_path):
    audio = _noise()
    audio[100, :] = .96
    a = Album(tmp_path, audio)
    assert 'tp_dbtp' in a.refused('SAFETY_RAIL_FAILED', _entry())
    (tmp_path / 'trimmed').mkdir()
    authorized = Album(tmp_path / 'trimmed', audio, allow_clean_trim=True)
    result = authorized.call('commit_album', plan=[_entry()])
    assert result['album_gain_db'] < 0 and result['max_tp_dbtp'] <= -1


def test_mixed_plan_allow_clean_trim_preserves_reviewed_master(tmp_path):
    wave = np.cos(2 * np.pi * (np.arange(2 * SR) + .5) / 96)
    damaged = np.clip(.55 * wave, -.4, .4)[:, None]
    clean = (.45 * wave)[:, None].copy()
    clean[1000, 0] = .96
    root = tmp_path / 'mixed_trim'
    root.mkdir()
    a = Album(root, damaged, clean, allow_clean_trim=True)
    cand = a.render('declip', track='001')
    assert a.listen(cand)['accepted']
    result = a.call('commit_album', plan=[_entry(cand['candidate_id'], '001'), _entry(track='002')])
    report = json.loads((a.dest / 'report.json').read_text())
    assert report['album_gain_db'] == 0.0 and report['identity_gain_db'] < 0
    assert result['max_tp_dbtp'] <= -1.0
    delivered_01 = decode(sorted(a.dest.glob('*.flac'))[0])[0]
    reviewed_01 = decode(Path(cand['path']))[0]
    np.testing.assert_array_equal(delivered_01, reviewed_01)


def test_mixed_plan_identity_trim_does_not_mutate_reviewed_noop(tmp_path):
    hot_clean = _noise()
    hot_clean[1000, :] = .96
    reviewed_clean = _noise(dc=.04)
    root = tmp_path / 'noop_trim'
    root.mkdir()
    a = Album(root, reviewed_clean, hot_clean, allow_clean_trim=True)
    noop = a.render('identity', track='001')
    assert noop['no_op'] and a.listen(noop)['accepted']
    result = a.call('commit_album', plan=[_entry(noop['candidate_id'], '001'), _entry(track='002')])
    report = json.loads((a.dest / 'report.json').read_text())
    assert report['identity_gain_db'] < 0 and result['max_tp_dbtp'] <= -1.0
    delivered_01 = decode(sorted(a.dest.glob('*.flac'))[0])[0]
    source_01 = decode(sorted(a.source.glob('*.flac'))[0])[0]
    np.testing.assert_array_equal(delivered_01, source_01)


def test_limits_checks_new_spike_on_delivered_pcm_when_trimmed():
    rng = np.random.default_rng(7)
    x = (.4 * rng.standard_normal((SR, 2))).clip(-.5, .5)
    # Force a large legitimate source jump (1.10 -> 0.55 after 0.5x trim).
    x[500, 0] = -0.55
    x[501, 0] = 0.55
    # A clean attenuated transient passes when spike_pcm is the delivered PCM,
    # while a genuine click injected into the delivered PCM (even a moderate 1.05 jump
    # on a 0.5x-scaled 1.10 source jump) still fails new_spike.
    y_hot = x.copy()
    y_hot[1000, 0] = 1.6
    y_hot[1001, 0] = -1.6
    prof = {'lufs_i': quality.integrated_lufs(x, SR), 'tp_dbfs': quality.true_peak_dbfs(x, SR),
            'correlation': quality.correlation(x)}
    delivered_ok = y_hot * 0.25
    issues_ok, _ = quality._limits(x, y_hot, SR, prof, preserve_gain=False, spike_pcm=delivered_ok, spike_scale=0.25)
    assert 'new_spike' not in issues_ok
    delivered_mod = x * 0.5
    delivered_mod[500, 0] = -0.525
    delivered_mod[501, 0] = 0.525
    issues_mod, _ = quality._limits(x, y_hot, SR, prof, preserve_gain=False, spike_pcm=delivered_mod, spike_scale=0.5)
    assert 'new_spike' in issues_mod
    delivered_bad = x.copy()
    delivered_bad[2000, 0] = 0.99
    delivered_bad[2001, 0] = -0.99
    issues_bad, _ = quality._limits(x, y_hot, SR, prof, preserve_gain=False, spike_pcm=delivered_bad, spike_scale=1.0)
    assert 'new_spike' in issues_bad
    # Proportional <= 1.20x lift on an already-large transient passes; a 1.35x spike fails.
    x_big = x.copy()
    x_big[600, 0], x_big[601, 0] = -0.85, 0.85
    deliv_exp = x_big * 0.677
    deliv_exp[600, 0], deliv_exp[601, 0] = -0.85 * 0.677 * 1.14, 0.85 * 0.677 * 1.14
    issues_exp, _ = quality._limits(x_big, deliv_exp / 0.677, SR, prof, preserve_gain=False,
                                    spike_pcm=deliv_exp, spike_scale=0.677)
    assert 'new_spike' not in issues_exp
    deliv_jump = x_big * 0.677
    deliv_jump[600, 0], deliv_jump[601, 0] = -0.85 * 0.677 * 1.35, 0.85 * 0.677 * 1.35
    issues_jump, _ = quality._limits(x_big, deliv_jump / 0.677, SR, prof, preserve_gain=False,
                                     spike_pcm=deliv_jump, spike_scale=0.677)
    assert 'new_spike' in issues_jump


def test_mcp_discovery_schema_and_call(tmp_path):
    a = Album(tmp_path, _noise())
    server = Server(a.work)

    def request(method, **params):
        return server.dispatch({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params})['result']

    page = request('tools/list')
    tools = page['tools']
    while 'nextCursor' in page:
        page = request('tools/list', cursor=page['nextCursor'])
        tools += page['tools']
    commit, = [t for t in tools if t['name'] == 'commit_album']
    assert commit['inputSchema']['properties']['publish']['default'] is True
    args = dict(job_id=a.job, plan=[_entry()])
    bad = request('tools/call', name='commit_album', arguments=dict(args, publish=1))
    assert bad['isError'] and bad['structuredContent']['error']['code'] == 'INVALID_ARGUMENT'
    good = request('tools/call', name='commit_album', arguments=args)
    assert not good['isError'] and good['structuredContent']['published'] and a.dest.is_dir()


def test_auto_reference_still_preserves_low_dr_without_clip_or_dc(tmp_path):
    wave = np.cos(2*np.pi*(np.arange(SR) + .5)/96)
    a = Album(tmp_path, (.55 * wave)[:, None])
    assert a.call('analyze_track', track_id='001')['dynamics']['limited_evidence']
    cmd = [str(MR), 'add-album', 'Artist - Test', '--auto', '--offline', '--backend', 'python', '--json',
           '--source', str(a.source), '--out', str(a.dest), '--work-dir', str(a.work)]
    result = json.loads(subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=40).stdout)
    assert not result['processed'] and result['album_gain_db'] == 0
    with ToolState(a.work) as state:
        config = state.config(result['job'])
        assert config['auto'] and config['backend'] == 'python'
    track, = json.loads((a.dest / 'report.json').read_text())['tracks']
    assert track['diagnosis']['evidence'] == 'preserve' and track['qc']['bit_exact_pcm']


def test_backend_rejects_invalid_schedule_and_incomplete_extension(monkeypatch):
    for backend, schedule in [('python', 'v5_tuned'), ('rust', 'future')]:
        with pytest.raises(ValueError, match='schedule'), rust_backend.use_backend(backend, schedule=schedule):
            pytest.fail('invalid schedule entered a job')
    native = rust_backend.get_backend()
    monkeypatch.delattr(native, 'transient_expand')
    with pytest.raises(RuntimeError, match='not built'):
        rust_backend.get_backend()


def test_commit_accounts_for_candidate_headroom_gain_single_and_multitrack(tmp_path):
    t = np.arange(2 * SR) / SR
    sine = .95 * np.sin(2 * np.pi * 100 * t)
    loud_dc_1 = np.column_stack([sine, sine]) + .04
    # Single track: baked output_gain_db (~ -0.61 dB) must NOT trip dynamic_arc.
    (tmp_path / 'single').mkdir()
    single = Album(tmp_path / 'single', loud_dc_1)
    c1 = single.render('de_dc')
    assert c1['output_gain_db'] < -.4 and single.listen(c1)['accepted']
    res1 = single.call('commit_album', plan=[_entry(c1['candidate_id'])])
    assert res1['processed'] == 1 and res1['max_tp_dbtp'] <= -1.
    t1, = json.loads(Path(res1['report_json']).read_text())['tracks']
    assert abs(t1['qc']['loudness_change_lu']) < .25

    # Multi-track stereo: two loud de_dc tracks with the same headroom gain must
    # pass _prepare_joins and verify_boundaries without jumping back to unity.
    loud_dc_2 = np.column_stack([np.roll(sine, 0), np.roll(sine, 0)]) + .04
    (tmp_path / 'pair').mkdir()
    pair = Album(tmp_path / 'pair', loud_dc_1, loud_dc_2)
    p1 = pair.render('de_dc', track='001')
    p2 = pair.render('de_dc', track='002')
    assert p1['output_gain_db'] < -.4 and p2['output_gain_db'] < -.4
    assert pair.listen(p1)['accepted'] and pair.listen(p2)['accepted']
    res2 = pair.call('commit_album', plan=[_entry(p1['candidate_id'], '001'), _entry(p2['candidate_id'], '002')])
    assert res2['processed'] == 2 and res2['max_tp_dbtp'] <= -1.
    rep2 = json.loads(Path(res2['report_json']).read_text())
    assert rep2['boundaries'][0]['edge_error'] <= quality.LSB
    assert rep2['boundaries'][0]['tp_dbtp'] <= -1.


def test_prepare_joins_scales_source_edges_to_candidate_gain(tmp_path):
    t = np.arange(SR) / SR
    src = np.column_stack([.95 * np.sin(2 * np.pi * 100 * t), .95 * np.sin(2 * np.pi * 100 * t)]) + .04
    a = Album(tmp_path, src, src)
    c = a.render('de_dc', track='001')
    assert c['output_gain_db'] < -.4
    y, _ = decode(c['path'])
    scale = 10**(c['output_gain_db'] / 20)
    assert np.max(abs(y[:16])) < .98 * scale + .05
    # Verify edges stay near candidate gain rather than jumping to unity source.
    assert np.max(abs(y[:16])) < np.max(abs(src[:16])) - .02
