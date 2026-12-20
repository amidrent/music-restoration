"""Native wire format, aligned listening windows and job/scope-specific verdicts, offline."""
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from rnext.album import critic
from rnext.album.store import State
from rnext.dsp.album_profiler import integrated_lufs
from rnext.tools.handlers import call_tool
from rnext.tools.manifest import ToolError, ToolState


def _answer(winner='B', verdict='pass', defects=()):
    return {'winner': winner, 'summary': 'Test comparison', 'candidates': [
        {'id': 'C', 'verdict': 'flag', 'defects': ['clicks'], 'evidence': 'click at 1s'},
        {'id': 'B', 'verdict': verdict, 'defects': list(defects), 'evidence': 'attack at 2s'}]}


def _doc(answer):
    return {'status': 'completed', 'model': critic.MODEL, 'usage': {'input_tokens': 900, 'output_tokens': 50},
            'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(answer)}]}]}


@pytest.mark.parametrize('winner,verdict,defects,selected', [
    ('B', 'pass', [], 'B'), ('B', 'pass', ['hiss'], 'A'), ('B', 'flag', [], 'A'),
    ('B', 'unsure', [], 'A'), ('C', 'pass', [], 'A'), ('A', 'pass', [], 'A'),
    ('tie', 'pass', [], 'A'), ('unsure', 'pass', [], 'A')])
def test_only_individually_clean_winner_survives(winner, verdict, defects, selected):
    result = critic._verdict(_doc(_answer(winner, verdict, defects)), 3)
    assert result['winner'] == selected and result['reported_winner'] == winner
    assert result['accepted'] is (selected == 'B')
    assert result['status'] == 'native'


def test_c_can_win_but_malformed_verdict_cannot():
    answer = _answer('C')
    answer['candidates'][0].update(verdict='pass', defects=[])
    assert critic._verdict(_doc(answer), 3)['winner'] == 'C'
    ambiguous = _doc(answer)
    part = ambiguous['output'][0]['content'][0]
    part['text'] = '{"winner":"tie",' + part['text'][1:]
    with pytest.raises(ValueError, match='duplicate'):
        critic._verdict(ambiguous, 3)
    b, c = answer['candidates']
    for bad in [dict(answer, extra=1), dict(answer, winner='D'), dict(answer, summary=''),
                dict(answer, candidates=[b]), dict(answer, candidates=[c, c]),
                dict(answer, candidates=[dict(b, bad=True), c]), dict(answer, candidates=[b, dict(c, id='A')]),
                dict(answer, candidates=[dict(b, verdict='maybe'), c]), dict(answer, candidates=[dict(b, evidence=''), c]),
                dict(answer, candidates=[b, dict(c, defects=[1])]), dict(answer, candidates=[b, c, c])]:
        with pytest.raises(ValueError):
            critic._verdict(_doc(bad), 3)


@pytest.mark.parametrize('n_clips,reservation', [(2, 73_728), (3, 76_128)])
def test_reservations_schema_and_actual_delivered_wavs(tmp_path, monkeypatch, n_clips, reservation):
    assert critic.reserve_usd_micro(n_clips) == reservation
    assert critic.RESERVE_USD_MICRO == 73_728
    sr = 8000
    start, width = 4*sr + 13, 15*sr
    t = np.arange(23*sr) / sr
    a = .11 * np.column_stack([np.sin(700*2*np.pi*t), np.sin(375*2*np.pi*t)])
    b, c = a.copy(), a.copy()
    b[start] += [.24, -.24]
    # A single off-grid interval includes both independent events. Analyzing
    # just the largest of the two differences cannot recover both boundaries.
    last = b if n_clips == 2 else c
    last[start + width - 1] += [.31, -.31]
    pair = critic.worst_delta_comparison(a, [b, c][:n_clips-1], sr)
    assert pair.info['start_seconds'] * sr == pytest.approx(start)
    assert pair.info['seconds'] == 15 and len(pair.clips) == n_clips
    sent = []

    def post(url, **kwargs):
        sent.append(url)
        body = kwargs['json']
        fmt = body['text']['format']
        assert fmt['strict'] and not fmt['schema']['additionalProperties']
        if n_clips == 3:
            assert not fmt['schema']['properties']['candidates']['items']['additionalProperties']
            answer = _answer()
        else:
            assert fmt['schema'] == critic.SCHEMA
            answer = {'verdict': 'pass', 'defects': [], 'evidence': 'clean'}
        levels = []
        for part in body['input'][0]['content'][1:]:
            blob = base64.b64decode(part['audio_url'].split(',')[1])
            with wave.open(io.BytesIO(blob), 'rb') as wav:
                assert wav.getnframes() == 15*wav.getframerate() == width
                pcm = np.frombuffer(wav.readframes(width), dtype='<i2').reshape(-1, 2) / 32768.
                levels.append(integrated_lufs(pcm, sr))
        assert len(levels) == n_clips and max(levels) - min(levels) <= .1
        return SimpleNamespace(status_code=200, json=lambda: _doc(answer))

    monkeypatch.setattr(critic, 'api_key', lambda _: 'offline')
    with State(tmp_path) as state:
        refused = critic.NativeCritic(state, 'low', reservation - 1, post=post).listen('track', pair)
        assert refused['status'] == 'budget_exhausted' and not refused['accepted'] and not sent
        client = critic.NativeCritic(state, 'job', reservation, post=post)
        result = client.listen('track', pair)
        assert result['accepted'] and result['reservation_usd_micro'] == reservation
        assert state.exposure('job', 'USD') == reservation and state.spent('job', 'USD') == 9200
        assert client.listen('track', pair) == result and sent == [critic.RESPONSES]
        if n_clips == 3:
            for bad in (np.zeros((width + 1, 2)), .01*a[:width], a[:width - 1]):
                invalid = critic.Pair(pair.a, pair.b, {}, critic._wav(bad, sr))
                assert client.listen('track', invalid)['status'] == 'configuration_or_audio_error'
            assert len(sent) == 1


def test_v5_window_scores_raw_difference_before_loudness_match():
    sr = 4000
    rng = np.random.default_rng(8)
    a = rng.normal(0., .01, size=(30 * sr, 1))
    a[15 * sr:] *= 6
    b = .5 * a
    b[0] += .2
    pair = critic.worst_delta_comparison(a, [b], sr)
    assert pair.info['start_seconds'] == 15 and max(pair.info['levels_db']) - min(pair.info['levels_db']) <= .1


def _source(tmp_path):
    root = tmp_path / 'source'
    root.mkdir()
    # Whole-file excerpt is byte-identical to the WAV. Only provenance, not
    # a lucky difference in container hashes, can separate these scopes.
    t = np.arange(6 * 8000) / 8000
    x = (.2 * np.sin(200 * 2*np.pi*t) + .025)[:, None]
    (root / 'test.wav').write_bytes(critic._wav(x, 8000))
    return {'album_name': 'Example', 'input_roots': [str(root)], 'dest_local': str(tmp_path / 'out'), 'drive': False}


@pytest.mark.parametrize('offline', [True, False])
def test_verdict_provenance_even_when_full_and_excerpt_have_identical_bytes(tmp_path, monkeypatch, offline):
    sent = []
    real_client = critic.NativeCritic

    def post(url, **kwargs):
        parts = kwargs['json']['input'][0]['content']
        sent.append(len(parts)-1)
        answer = _answer() if len(parts) == 4 else {'verdict': 'pass', 'defects': [], 'evidence': 'clean'}
        return SimpleNamespace(status_code=200, json=lambda: _doc(answer))

    monkeypatch.setattr(critic, 'NativeCritic', lambda *a: real_client(*a, post=post))
    monkeypatch.setattr(critic, 'api_key', lambda _: 'offline')
    work = tmp_path / 'work'
    setup = call_tool('init_job', dict(_source(tmp_path), offline=offline), work)
    job_id = setup['job_id']
    ids = {'job_id': job_id, 'track_id': '001'}
    clip = call_tool('extract_excerpt', dict(ids, start_sample=0, end_sample=48000), work)
    assert setup['tracks'][0]['sha256'] == clip['sha256']
    steps = [{'tool': 'identity', 'params': {}}]
    ec = call_tool('render_candidate', dict(ids, scope='excerpt', excerpt_id=clip['excerpt_id'], steps=steps), work)
    fc = call_tool('render_candidate', dict(ids, scope='full', steps=steps), work)
    second = call_tool('render_candidate', dict(ids, scope='full', steps=[{'tool': 'de_dc', 'params': {}}]), work)
    assert ec['sha256'] == fc['sha256'] == clip['sha256']
    excerpt = dict(ids, source_excerpt_id=clip['excerpt_id'], candidates=[ec['candidate_id']], listen=True)
    full = dict(ids, source_full=True, candidates=[fc['candidate_id']], listen=True)
    for args in [dict(full, candidates=[]), dict(full, candidates=['1', '2', '3']),
                 dict(full, source_full=False), dict(full, source_excerpt_id=clip['excerpt_id']),
                 dict(full, candidates=[ec['candidate_id']]), dict(excerpt, candidates=[fc['candidate_id']])]:
        with pytest.raises(ToolError):
            call_tool('compare_candidates', args, work)
    metrics = call_tool('compare_candidates', dict(full, listen=False), work)
    assert metrics['comparisons'][0]['metrics'] == fc['metrics'] and not metrics['accepted'] and not sent
    first = call_tool('compare_candidates', excerpt, work)
    assert first['accepted'] and first['is_evidence'] is not offline
    assert first['status'] == ('offline_mock' if offline else 'native')
    three = call_tool('compare_candidates', dict(full, candidates=[fc['candidate_id'], second['candidate_id']]), work)
    assert len(three['comparisons']) == 2 and three['winner'] == ('A' if offline else 'B')
    with ToolState(work) as state:
        job = state.load(job_id)
        assert state.full_verdict(job, '001', ec['candidate_id']) is None
        assert state.full_verdict(job, '001', fc['candidate_id']) is None
        assert state.db.execute('SELECT count(*) FROM tool_verdicts').fetchone()[0] == 3
    listened = call_tool('compare_candidates', full, work)
    assert listened['accepted'] and listened['scope'] == 'full'
    assert call_tool('compare_candidates', full, work) == listened
    assert sent == ([] if offline else [2, 3, 2])
    with ToolState(work) as state:
        assert state.full_verdict(job, '001', fc['candidate_id']) == {k: v for k, v in listened.items()
                                                                    if k not in ('comparisons', 'scope', 'source_sha256')}
        rows = state.db.execute('''SELECT scope,source_sha256,candidate_sha256,excerpt_window,model,request_sha256
                                 FROM tool_verdicts WHERE n_clips=2 ORDER BY scope''').fetchall()
        assert [row[0] for row in rows] == ['excerpt', 'full'] and rows[0][1:5] == rows[1][1:5]
        assert all(len(row[-1]) == 64 for row in rows)
        assert state.exposure(job_id, 'USD') == (0 if offline else 2*73_728 + 76_128)
        Path(fc['path']).write_bytes(b'tampered')
        with pytest.raises(ToolError, match='changed'):
            state.full_verdict(job, '001', fc['candidate_id'])
