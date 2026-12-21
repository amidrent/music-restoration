"""Offline v6 Tool API proofs with real PCM24 files, worker writers, gates and SQLite ledgers."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from mutagen.flac import FLAC
import numpy as np
import pytest
import requests

from rnext.album import critic, gpu, metadata, quality, report
from rnext.album.pcm import decode, write_flac24
from rnext.album.store import canonical, inventory, sha256_file
from rnext.cloud import model_manifest, v6_worker
from rnext.dsp import anti_hallucination, stems, stereo_safety
from rnext.tools import commit, handlers, schema
from rnext.tools.manifest import ToolError, ToolState
from rnext.tools.mcp import Server

SR = 44100
GPU = {'colab_tool', 'stem_separate', 'apollo_rescue'}
PAIR_COST = 73_728


def refused(code, fn, *args, **kwargs):
    with pytest.raises(ToolError) as error:
        fn(*args, **kwargs)
    assert error.value.code == code, str(error.value)
    return str(error.value)


class Album:
    def __init__(self, root, *, mp3=False, preserve=False, seconds=1.2, cutoff=None, **options):
        self.source, self.work, self.dest = root / 'source', root / 'work', root / 'dest'
        self.source.mkdir()
        self.file = self.source / ('01.mp3' if mp3 else '01.flac')
        x = np.random.default_rng(101).normal(0, .041, (round(SR * seconds), 2))
        if cutoff is not None:
            spectrum = np.fft.rfft(x, axis=0)
            spectrum[np.fft.rfftfreq(len(x), 1 / SR) >= cutoff] = 0
            x = np.fft.irfft(spectrum, n=len(x), axis=0)
        if not preserve:
            x += .035  # Persistent DC authorizes edits, not declip or expansion.
        if mp3:
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '2',
                            '-i', '-', '-b:a', '128k', str(self.file)], input=x.astype('<f4').tobytes(), check=True)
        else:
            write_flac24(self.file, x, SR)
        self.settings = dict(album_name='Artist - Fixture', input_roots=[str(self.source)],
                             dest_local=str(self.dest), enable_colab=True, cu_cap_micro=8_000_000,
                             offline=False, drive=False, allow_lossy_input=mp3)
        self.settings.update(options)
        self.result = self.init()
        self.job = self.result['job_id']
        self.scratch = self.work / 'jobs' / self.job / 'scratch'

    def init(self, **opts):
        return handlers.call_tool('init_job', {**self.settings, **opts}, self.work)

    def call(self, name, **kwargs):
        args = {'job_id': self.job, 'track_id': '001', **kwargs}
        return handlers.call_tool(name, args, self.work)

    def commit(self, *, publish=True, **kwargs):
        return handlers.call_tool('commit_album', dict(job_id=self.job, publish=publish,
                                  plan=[dict(track_id='001', **kwargs)]), self.work)

    def mix(self, artifact, recipes, **extras):
        return self.call('render_stem_candidate', stems_artifact_id=artifact['stems_artifact_id'],
                         stem_recipes=recipes, **{'scope': 'full', **extras})

    def dc(self):
        return self.call('render_candidate', scope='full', steps=[dict(tool='de_dc', params={})])

    def listen(self, row):
        return self.call('compare_candidates', candidates=[row['candidate_id']], source_full=True, listen=True)

    def update_record(self, row):
        with ToolState(self.work) as state, state.db:
            state.db.execute('UPDATE tool_artifacts SET record=? WHERE job_id=? AND id=?',
                             (canonical(row), self.job, row['candidate_id']))


class Offline:
    """Simulate only model estimates and provider transport, not the publication checks."""
    def __init__(self):
        self.gpu, self.posts = [], []
        self.astra = self.gemini = 'pass'

    @staticmethod
    def estimates(role, x, sr, paths, backend):
        assert sr == SR
        if role == 'apollo':
            return {'apollo': x * .98}, x.shape
        if role == 'bs_roformer':
            return {'vocals': x * .25}, x.shape
        if role == 'htdemucs':
            return {stem: x * .25 for stem in stems.STEM_ORDER}, x.shape
        return {role.removeprefix('htdemucs_ft_'): x / 3}, x.shape

    def run(self, state, scope, key, source, output, *, task, job_cu_cap_micro, max_alloc_cu_micro,
            extra_options, **kwargs):
        job = state.load(scope)
        assert job.colab.enabled and job_cu_cap_micro == job.cu_cap_micro and max_alloc_cu_micro == 4_000_000
        assert job.guard(output, output=True) == output
        self.gpu.append(task)
        names = v6_worker.artifact_names(task, source)
        output.mkdir(parents=True, exist_ok=True)
        x, sr = decode(source)
        x = x.astype(np.float64)
        meta = dict(source_sha256=sha256_file(source), sample_rate=sr, num_frames=len(x), channels=x.shape[1])
        if task == 'v6_stem_separate':
            mode = extra_options['mode']
            roles = v6_worker.MODES[mode]
            meta.update(mode=mode, model_manifest_ids=list(roles))
            v6_worker._separate(x, sr, output, roles, {}, None, meta)
        else:
            assert task == 'v6_apollo_rescue'
            meta.update(model_manifest_ids=['apollo'])
            v6_worker._apollo(x, sr, output, names, {}, None, meta, extra_options['cutoff_hz'])
        return dict(task=task, status='gpu', session_stopped=True, cu_micro=0, colab_metadata=meta,
                    files={name: sha256_file(output / name) for name in names})

    def post(self, url, *, json, headers, timeout, allow_redirects):
        self.posts.append(url)
        assert not allow_redirects and timeout
        astra = url == critic.RESPONSES
        verdict = self.astra if astra else self.gemini
        answer = canonical(dict(verdict=verdict, defects=[], evidence='Clean attack at 0.2 s'))
        if astra:
            doc = dict(status='completed', model=critic.MODEL, usage=dict(input_tokens=100, output_tokens=20),
                       output=[dict(type='message', content=[dict(type='output_text', text=answer)])])
        else:
            assert url == 'https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent'
            assert headers['x-goog-api-key'] == 'fixture'
            prompt, a, b = json['contents'][0]['parts']
            assert prompt['text'] == critic.PROMPT and a['inlineData']['data'] and b['inlineData']['data']
            assert json['generationConfig']['responseJsonSchema'] == critic.SCHEMA
            if verdict == 'timeout':
                raise requests.Timeout('fixture')
            if verdict == 'http_error':
                return SimpleNamespace(status_code=503)
            if verdict == 'extra':
                answer = '{"extra":true,' + answer[1:]
            doc = dict(modelVersion=critic.SECOND_MODEL, usageMetadata=dict(promptTokenCount=100,
                       candidatesTokenCount=20), candidates=[dict(finishReason='STOP',
                       content=dict(parts=[dict(text=answer)]))])
        return SimpleNamespace(status_code=200, json=lambda: doc)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        pytest.fail('unexpected network call')

    fake = Offline()
    monkeypatch.setattr(requests.Session, 'request', no_network)
    monkeypatch.setattr(gpu, 'run_v6_task', fake.run)
    monkeypatch.setattr(v6_worker, '_stage', fake.estimates)
    monkeypatch.setattr(critic, 'api_key', lambda path: 'fixture')
    native = critic.NativeCritic
    monkeypatch.setattr(critic, 'NativeCritic', lambda *args: native(*args, post=fake.post))
    monkeypatch.setattr(critic.requests, 'post', fake.post)
    monkeypatch.setattr(critic, 'SHIELD_PATH', tmp_path / 'shield')
    monkeypatch.setattr(critic, 'QUOTA_PATH', tmp_path / 'quota')
    monkeypatch.setenv('GEMINI_API_KEY', 'fixture')
    catalog = metadata.Catalog
    monkeypatch.setattr(metadata, 'Catalog', lambda _: catalog(True))
    return fake


def _quota(*, age=0, pct=15, active=False, now=None):
    now = now or datetime.now(timezone.utc)
    expiry = now + timedelta(hours=1 if active else -1)
    critic.SHIELD_PATH.write_text(expiry.isoformat())
    critic.QUOTA_PATH.write_text(canonical(dict(remaining_pct=pct, updated_utc=(now - timedelta(seconds=age)).isoformat())))


def test_gpu_discovery_and_invocation_fail_before_cloud_import(tmp_path, monkeypatch, offline):
    a = Album(tmp_path)
    server = Server(a.work)

    def request(method, **params):
        return server.dispatch(dict(jsonrpc='2.0', id=1, method=method, params=params))['result']

    def listed(key):
        first = request('tools/list', job_id=key)
        second = request('tools/list', job_id=key, cursor=first['nextCursor'])
        return {row['name']: row for row in first['tools'] + second['tools']}

    assert not GPU.intersection(listed(None))
    tools = listed(a.job)
    assert GPU | {'render_stem_candidate'} <= tools.keys()
    for name in ('stem_separate', 'apollo_rescue', 'render_stem_candidate'):
        assert tools[name]['outputSchema']['additionalProperties'] is False
        assert tools[name]['inputSchema']['additionalProperties'] is False
    for options in [dict(offline=True), dict(enable_colab=False), dict(cu_cap_micro=3_999_999),
                    dict(cu_cap_micro=10_000_001)]:
        job = a.init(**options)['job_id']
        assert not GPU.intersection(listed(job))
        assert not GPU.intersection(row['name'] for row in handlers.list_tools(a.work, job))
        for name in GPU:
            arguments = {'job_id': job}
            if name != 'colab_tool':
                arguments['track_id'] = '001'
            with monkeypatch.context() as m:
                import builtins
                original = builtins.__import__

                def guarded(module, *args, **kwargs):
                    assert not module.startswith('rnext.cloud')
                    return original(module, *args, **kwargs)

                m.setattr(builtins, '__import__', guarded)
                refused('PLUGIN_DISABLED', handlers.call_tool, name, arguments, a.work)
                error = request('tools/call', name=name, arguments=arguments)
                assert error['isError'] and error['structuredContent']['error']['code'] == 'PLUGIN_DISABLED'
    assert not offline.gpu and not offline.posts


def test_closed_stem_and_apollo_schema_and_scope():
    ids = dict(job_id='job', track_id='001')
    assert schema.validate('stem_separate', ids) == dict(ids, mode='roformer_htdemucs', allow_inspect_stems=False)
    assert schema.validate('apollo_rescue', ids) == dict(ids, allow_lossy_override=False)
    args = dict(ids, stems_artifact_id='index', scope='full', stem_recipes={})
    for extra in [dict(scope='excerpt'), dict(excerpt_id='x'), dict(out='/other')]:
        refused('INVALID_ARGUMENT', schema.validate, 'render_stem_candidate', {**args, **extra})
    for recipe in [dict(bass={'gain_db': 1.501}), dict(drums={'gain_db': -1.501}),
                   dict(bass={'de_mud': {'cut_db': 2.01}}), dict(other={'de_mud': {'cut_db': 1.51}}),
                   dict(other={'transient_expand': {'strength': .51}}), dict(vocals={'de_ess': {'max_reduction_db': 0}}),
                   dict(vocals={'de_ess': {'max_reduction_db': 3.51}}), dict(drums={'declip': {'backend': 'python'}}),
                   dict(other={'gain_db': True}), dict(lead={})]:
        refused('INVALID_ARGUMENT', schema.validate, 'render_stem_candidate', dict(args, stem_recipes=recipe))
    for recipe in [dict(vocals={'declip': {}}), dict(bass={'transient_expand': {'strength': .25}}),
                   dict(other={'de_ess': {}}), dict(drums={'de_mud': {'cut_db': 1.}})]:
        refused('UNSUPPORTED_EDIT', schema.validate, 'render_stem_candidate', dict(args, stem_recipes=recipe))
    recipe = dict(bass={'de_mud': {'cut_db': 2}, 'gain_db': -1.5}, other={'de_mud': {'cut_db': 1.5}},
                  drums={'declip': {}, 'transient_expand': {'strength': .5}},
                  vocals={'de_ess': {'max_reduction_db': 3.5}, 'gain_db': 1.5})
    assert schema.validate('render_stem_candidate', dict(args, stem_recipes=recipe))['stem_recipes'] == recipe
    for profile in [{}, {'v5_preserve': 0}, {'v5_preserve': None}]:
        refused('UNSUPPORTED_EDIT', commit.check_stem_recipe,
                dict(stems_artifact_id='id', mode='htdemucs_only', stem_recipes={'bass': {'gain_db': .1}}), profile)


def test_preserve_inspection_is_read_only_and_identity_is_exact(tmp_path, offline):
    a = Album(tmp_path, preserve=True)
    refused('UNSUPPORTED_EDIT', a.call, 'stem_separate')
    assert not offline.gpu
    index = a.call('stem_separate', allow_inspect_stems=True)
    assert set(index) == set(schema.OUTPUT_SCHEMAS['stem_separate']['required'])
    assert index['model_manifest_ids'] == list(v6_worker.MODES['roformer_htdemucs'])
    assert index == a.call('stem_separate', allow_inspect_stems=True)
    assert offline.gpu == ['v6_stem_separate']
    for recipe in [dict(vocals={'gain_db': 1e-17}), dict(bass={'declip': {}}), dict(vocals={'de_ess': {}}),
                   dict(other={'de_mud': {'cut_db': 1.}}), dict(drums={'transient_expand': {'strength': .1}})]:
        refused('UNSUPPORTED_EDIT', a.mix, index, recipe)
    row = a.mix(index, dict(drums={'gain_db': 0.}))
    assert row['no_op'] and row['output_gain_db'] == 0 and row['anti_hallucination']['skipped_identity']
    assert Path(row['path']).read_bytes() == a.file.read_bytes()


def test_sandbox_verifies_index_and_every_individual_flac(tmp_path, offline):
    a = Album(tmp_path)
    stem_dir = a.scratch / 'stems'
    stem_dir.symlink_to(a.source, target_is_directory=True)
    refused('PATH_FORBIDDEN', a.call, 'stem_separate')
    assert not offline.gpu
    stem_dir.unlink()
    index = a.call('stem_separate', mode='htdemucs_only')
    assert index['model_manifest_ids'] == ['htdemucs'] and set(index['stem_files']) == set(stems.STEM_ORDER)
    paths = [Path(f) for f in index['stem_files'].values()]
    for path in [*paths, paths[0].parent / 'stems.json']:
        original = path.read_bytes()
        path.write_bytes(original + b'changed')
        refused('HASH_MISMATCH', a.mix, index, {})
        path.write_bytes(original)
    for path in [paths[0], paths[0].parent]:
        moved = path.rename(path.with_name(path.name + '.saved'))
        path.symlink_to(moved)
        refused('PATH_FORBIDDEN', a.mix, index, {})
        path.unlink()
        moved.rename(path)
    refused('PATH_FORBIDDEN', a.mix, dict(index, stems_artifact_id='../bad'), {})
    with ToolState(a.work) as state, state.db:
        row = state.artifact(state.load(a.job), 'stems', index['stems_artifact_id'], '001')
        row['model_manifest_ids'] = ['bs_roformer']
        state.db.execute('UPDATE tool_artifacts SET record=? WHERE kind=?', (canonical(row), 'stems'))
    refused('HASH_MISMATCH', a.mix, index, {})


def test_stem_excerpt_uses_matching_native_sample_interval(tmp_path):
    a = Album(tmp_path, seconds=6)
    index = a.call('stem_separate')
    excerpt = a.call('extract_excerpt', start_sample=51, end_sample=51 + 5 * SR)
    row = a.mix(index, {'bass': {'gain_db': .25}}, scope='excerpt', excerpt_id=excerpt['excerpt_id'])
    assert row['source_sha256'] == excerpt['sha256'] and row['anti_hallucination']['passed']
    y, sr = decode(row['path'])
    assert sr == SR and len(y) == 5 * SR
    refused('SCOPE_MISMATCH', a.commit, recipe_candidate_id=row['candidate_id'])


def test_stem_commit_reauthorizes_nested_edits_reopens_and_reports(tmp_path, monkeypatch, offline):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL)
    index = a.call('stem_separate')
    recipe = {'bass': {'gain_db': .3}, 'other': {'de_mud': {'cut_db': .25}}}
    mix = a.mix(index, recipe)
    assert set(mix) == set(schema.OUTPUT_SCHEMAS['render_stem_candidate']['required'])
    assert mix['steps'] == [{'tool': 'stem_mix', 'params': dict(mode=index['mode'], stem_recipes=recipe,
                             stems_artifact_id=index['stems_artifact_id'])}]
    path = Path(mix['path'])
    assert mix['anti_hallucination']['candidate_sha256'] == mix['candidate_sha256'] == sha256_file(path)
    assert FLAC(path).info.bits_per_sample == 24 and not mix['no_op']
    master = dict(recipe_candidate_id=mix['candidate_id'])
    refused('AUDIO_QA_REQUIRED', a.commit, **master)
    _quota()
    assert a.listen(mix)['accepted']
    for invalid in [dict(drums={'declip': {}}), dict(other={'transient_expand': {'strength': .25}}),
                    dict(vocals={'de_mud': {'cut_db': 1}}), dict(other={'gain_db': 1.51})]:
        tampered = json.loads(canonical(mix))
        tampered['steps'][0]['params']['stem_recipes'].update(invalid)
        a.update_record(tampered)
        refused('UNSUPPORTED_EDIT', a.commit, **master)
    a.update_record(dict(mix, steps=[dict(tool='de_dc', params={})]))
    refused('HASH_MISMATCH', a.commit, **master)
    a.update_record(dict(mix, anti_hallucination=dict(mix['anti_hallucination'], passed=False)))
    refused('HALLUCINATION_GATE_FAILED', a.commit, **master)
    a.update_record(mix)
    with monkeypatch.context() as m:
        def reject(x, y, sr, *, mode, **kw):
            assert mode == 'stem' and sr == SR and np.array_equal(y, decode(path)[0])
            return {'passed': False}

        m.setattr(anti_hallucination, 'anti_hallucination', reject)
        refused('HALLUCINATION_GATE_FAILED', a.commit, **master)
        refused('HALLUCINATION_GATE_FAILED', a.mix, index, recipe)
    with monkeypatch.context() as m:
        def reject_tagged(source, delivered, **kw):
            assert kw['mode'] == 'stem' and FLAC(delivered)['album'] == ['Fixture']
            assert np.array_equal(decode(delivered)[0], decode(path)[0])
            return {'passed': False}

        m.setattr(anti_hallucination, 'verify_file_pair', reject_tagged)
        refused('HALLUCINATION_GATE_FAILED', a.commit, **master)
    assert not a.dest.exists()
    recorded = []
    check = stereo_safety.evaluate_stereo_safety

    def inspect(*args, **kwargs):
        recorded.append(kwargs['raw_candidate'])
        return check(*args, **kwargs)

    monkeypatch.setattr(stereo_safety, 'evaluate_stereo_safety', inspect)
    companion = a.call('apollo_rescue', allow_lossy_override=True)
    refused('INVALID_ARGUMENT', a.commit, recipe_candidate_id=companion['candidate_id'])
    refused('UNSUPPORTED_EDIT', a.commit, recipe_candidate_id='identity', preview_candidate_id=companion['candidate_id'])
    result = a.commit(**master, apollo_candidate_id=companion['candidate_id'])
    assert recorded == [None] and result['processed'] == 1
    assert result['exposure_micro'] == {'CU': 0, 'USD': 2 * PAIR_COST}
    assert result['spend_or_reserved_micro']['USD'] == 3200
    assert offline.posts == [critic.RESPONSES, critic.GEMINI_ENDPOINT]
    track, = json.loads(Path(result['report_json']).read_text())['tracks']
    assert track['critic']['verdict'] == 'pass' and 'second_critic' not in track['critic']
    assert track['second_critic']['verdict'] == 'pass' and track['anti_hallucination']['passed']
    assert np.array_equal(decode(next(a.dest.glob('*.flac')))[0], decode(path)[0])
    html = Path(result['report']).read_text()
    for text in ('stem_mix', 'bass', 'gain_db=+0.3 dB', 'anti_hallucination', 'Chroma cosine',
                 'apollo_rescue', 'second_critic', critic.SECOND_MODEL, critic.MODEL):
        assert text in html
    assert 'stems_artifact_id' not in html and str(tmp_path) not in html


def test_apollo_unflagged_lossless_requires_explicit_override_and_closed_input(tmp_path, offline):
    a = Album(tmp_path)
    assert not a.call('analyze_track')['transcode_screen']['flagged']
    refused('UNSUPPORTED_EDIT', a.call, 'apollo_rescue')
    refused('INVALID_ARGUMENT', a.call, 'apollo_rescue', allow_lossy_override=True, output_name='extra.flac')
    assert not offline.gpu and not (a.scratch / 'previews').exists()


def test_mp3_intake_requires_feasible_reservations_and_no_phone(tmp_path, offline, monkeypatch):
    a = Album(tmp_path, mp3=True)

    def unexpected(*args, **kwargs):
        pytest.fail('infeasible job reached a delivery client')

    monkeypatch.setattr(handlers.delivery, 'Drive', unexpected)
    monkeypatch.setattr(handlers.delivery, 'Phone', unexpected)
    for cap in (0, 3_999_999, 10_000_001):
        refused('INVALID_ARGUMENT', a.init, cu_cap_micro=cap, drive=True)
    refused('INVALID_ARGUMENT', a.init, phone=True)
    refused('INVALID_ARGUMENT', a.init, phone_serial='device', drive=True)
    (a.source / '02.mp3').write_bytes(a.file.read_bytes())
    refused('INVALID_ARGUMENT', a.init, cu_cap_micro=7_999_999, drive=True)
    assert len(a.init(cu_cap_micro=8_000_000)['tracks']) == 2
    (a.source / '03.mp3').write_bytes(a.file.read_bytes())
    refused('INVALID_ARGUMENT', a.init, cu_cap_micro=10_000_000, drive=True)
    with ToolState(a.work) as state:
        assert state.db.execute('SELECT count(*) FROM tool_jobs').fetchone() == (2,)
        assert state.db.execute('SELECT count(*) FROM ledger').fetchone() == (0,)
    assert not offline.gpu and not offline.posts and not a.dest.exists()


def test_mp3_only_sealed_reference_and_strict_companion_release(tmp_path, offline):
    a = Album(tmp_path, mp3=True)
    refused('NO_TRACKS', a.init, allow_lossy_input=False)
    refused('INVALID_ARGUMENT', a.init, offline=True)
    refused('INVALID_ARGUMENT', a.init, enable_colab=False)
    assert a.init() == a.result
    track, = a.result['tracks']
    staging = a.scratch / 'staging/001.flac'
    assert track['original_mp3_sha256'] == sha256_file(a.file)
    assert track['sha256'] == sha256_file(staging) and FLAC(staging).info.bits_per_sample == 24
    assert track['staging_pcm_sha256'] == quality.pcm_sha256(decode(staging)[0])
    refused('INVALID_ARGUMENT', a.dc)
    refused('INVALID_ARGUMENT', a.commit, recipe_candidate_id='identity')
    (a.scratch / 'previews').symlink_to(a.source, target_is_directory=True)
    refused('PATH_FORBIDDEN', a.call, 'apollo_rescue')
    assert not offline.gpu
    (a.scratch / 'previews').unlink()
    candidate = a.call('apollo_rescue')
    assert set(candidate) == set(schema.OUTPUT_SCHEMAS['apollo_rescue']['required'])
    key = candidate['candidate_id']
    refused('INVALID_ARGUMENT', a.commit, recipe_candidate_id=key, apollo_candidate_id=key)
    artifacts = candidate['preview_artifacts']
    base = f'001-{key}.apollo_rescue'
    assert Path(artifacts['derivative_flac']) == a.scratch / 'previews' / (base + '.flac')
    assert Path(artifacts['sidecar_json']) == a.scratch / 'previews' / (base + '.sidecar.json')
    for path in [a.file, staging, Path(artifacts['sidecar_json'])]:
        original = path.read_bytes()
        path.write_bytes(original + b'changed')
        refused('HASH_MISMATCH', a.commit, apollo_candidate_id=key)
        path.write_bytes(original)
    staged = a.commit(apollo_candidate_id=key, publish=False)
    assert not a.dest.exists() and not staged['published']
    result = a.commit(apollo_candidate_id=key)
    assert result['published'] and not result['processed'] and result['companion_only']
    assert not {'abx_key', 'abx_work_dir', 'blind_report'}.intersection(result)
    assert not list(a.scratch.rglob('abx-key.json')) and not offline.posts
    assert set(inventory(a.dest)) == {'report.html', 'report.json', 'SHA256SUMS',
                                     'previews/' + base + '.flac', 'previews/' + base + '.sidecar.json'}
    audio = FLAC(a.dest / 'previews' / (base + '.flac'))
    for tag, value in v6_worker.apollo_tags(track['sha256']).items():
        assert audio[tag] == [value]
    assert 'MR_SYNTHESIZED_HF' not in audio
    doc = json.loads((a.dest / 'report.json').read_text())
    row, = doc['tracks']
    assert 'listening' not in row and 'synthesized_hf_band' not in row and str(tmp_path) not in canonical(doc)
    assert row['anti_hallucination']['passed'] and row['model_sha256'] == model_manifest.RUNTIME_MODELS['apollo'].sha256
    html = (a.dest / 'report.html').read_text()
    assert 'Synthesized Codec Rescue · CC BY-SA 4.0 · Not Original Restoration' in html
    assert 'anti_hallucination' in html and 'ABX' not in html and 'ballot' not in html.split('</style>')[1]


def test_recomputed_apollo_digests_do_not_replace_tag_or_sidecar_checks(tmp_path, monkeypatch):
    a = Album(tmp_path, mp3=True)
    key = a.call('apollo_rescue')['candidate_id']
    with ToolState(a.work) as state:
        original = state.artifact(state.load(a.job), 'candidate', key, '001')
    audio = Path(original['path'])
    sidecar = Path(original['preview_artifacts']['sidecar_json'])
    pristine, metadata_bytes = audio.read_bytes(), sidecar.read_bytes()
    for tag, replacement in [('MR_MODEL_LICENSE', None), ('MR_SOURCE_SHA256', '0' * 64),
                             ('MR_SYNTHESIZED_CODEC_RESCUE', ['1', '0']), ('MR_MODEL_ATTRIBUTION', 'incorrect')]:
        audio.write_bytes(pristine)
        tags = FLAC(audio)
        if replacement is None:
            del tags[tag]
        else:
            tags[tag] = replacement
        tags.save()
        row = json.loads(canonical(original))
        digest = sha256_file(audio)
        row['candidate_sha256'] = row['sha256'] = row['preview_sha256']['derivative_flac'] = digest
        row['anti_hallucination']['candidate_sha256'] = digest
        data = json.loads(metadata_bytes)
        data['candidate_sha256'] = data['anti_hallucination']['candidate_sha256'] = digest
        sidecar.write_text(canonical(data))
        row['preview_sha256']['sidecar_json'] = sha256_file(sidecar)
        a.update_record(row)
        assert tag in refused('SAFETY_RAIL_FAILED', a.commit, apollo_candidate_id=key)
    audio.write_bytes(pristine)
    data = json.loads(metadata_bytes)
    data['original_mp3_sha256'] = '0' * 64
    sidecar.write_text(canonical(data))
    row = json.loads(canonical(original))
    row['preview_sha256']['sidecar_json'] = sha256_file(sidecar)
    a.update_record(row)
    refused('HASH_MISMATCH', a.commit, apollo_candidate_id=key)
    sidecar.write_bytes(metadata_bytes)
    a.update_record(original)
    monkeypatch.setattr(anti_hallucination, 'anti_hallucination', lambda *args, **kw: {'passed': False})
    refused('HALLUCINATION_GATE_FAILED', a.commit, apollo_candidate_id=key)
    assert not a.dest.exists()


@pytest.mark.parametrize('mp3,primary,secondary', [(True, 'pass', 'flag'), (False, 'pass', 'unsure'),
                                                  (True, 'flag', 'pass'), (False, 'unsure', 'pass')])
def test_apollo_companion_respects_recorded_veto(tmp_path, offline, mp3, primary, secondary):
    a = Album(tmp_path, mp3=mp3, second_critic=critic.SECOND_MODEL)
    companion = a.call('apollo_rescue', allow_lossy_override=not mp3)
    plan = {'apollo_candidate_id': companion['candidate_id']}
    if not mp3:
        plan['recipe_candidate_id'] = 'identity'
    _quota()
    offline.astra, offline.gemini = primary, secondary
    verdict = a.listen(companion)
    assert not verdict['accepted'] and verdict['second_critic']['verdict'] == secondary
    refused('SAFETY_RAIL_FAILED', a.commit, **plan)
    assert not a.dest.exists() and offline.posts == [critic.RESPONSES, critic.GEMINI_ENDPOINT]


@pytest.mark.parametrize('primary,secondary', [('flag', 'pass'), ('pass', 'unsure')])
def test_hf_preview_respects_recorded_veto(tmp_path, offline, primary, secondary):
    a = Album(tmp_path, cutoff=8000, second_critic=critic.SECOND_MODEL)
    preview = a.call('render_candidate', scope='full', steps=[dict(tool='hf_preview', params={'cutoff_hz': 8000})])
    assert preview['synthesized_hf_band']
    _quota()
    offline.astra, offline.gemini = primary, secondary
    verdict = a.listen(preview)
    assert (verdict['verdict'], verdict['second_critic']['verdict']) == (primary, secondary)
    refused('SAFETY_RAIL_FAILED', a.commit, recipe_candidate_id='identity', preview_candidate_id=preview['candidate_id'])
    assert not a.dest.exists()


@pytest.mark.parametrize('interrupted', [False, True])
def test_later_gemini_veto_blocks_identical_sha_alias(tmp_path, offline, monkeypatch, interrupted):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL)
    first, duplicate = a.dc(), a.dc()
    assert first['candidate_id'] != duplicate['candidate_id'] and first['sha256'] == duplicate['sha256']
    _quota(active=True)
    initial = a.listen(first)
    assert initial['accepted'] and initial['second_critic']['status'] == 'skipped_quota_shield'
    with ToolState(a.work) as state:
        job = state.load(a.job)
        assert state.full_verdict(job, '001', first['candidate_id'])
        assert state.full_verdict(job, '001', duplicate['candidate_id']) is None
    _quota()
    offline.gemini = 'flag'
    if interrupted:
        def interrupt(*args):
            raise InterruptedError('after provider settlement, before verdict storage')

        with monkeypatch.context() as m:
            m.setattr(ToolState, 'save_verdict', interrupt)
            with pytest.raises(InterruptedError):
                a.listen(duplicate)
    else:
        assert a.listen(duplicate)['second_critic']['verdict'] == 'flag'
    assert offline.posts == [critic.RESPONSES, critic.GEMINI_ENDPOINT]
    with ToolState(a.work) as state:
        assert state.full_verdict(job, '001', first['candidate_id']) is None
    refused('AUDIO_QA_REQUIRED', a.commit, recipe_candidate_id=first['candidate_id'])
    assert not a.dest.exists()
    # A negative result cannot leak to a different SHA from the same source.
    _quota(active=True)
    other = a.call('render_candidate', scope='full', steps=[dict(tool='identity', params={})])
    assert other['sha256'] != first['sha256'] and a.listen(other)['accepted']
    with ToolState(a.work) as state:
        assert state.full_verdict(job, '001', other['candidate_id'])


def test_recorded_three_way_veto_follows_only_the_judged_candidate(tmp_path):
    a = Album(tmp_path)
    first = a.dc()
    other = a.call('render_candidate', scope='full', steps=[dict(tool='identity', params={})])
    assert a.listen(first)['accepted'] and a.listen(other)['accepted']
    # Stored judgments may be ordered C/B, independently of the comparison order.
    decision = dict(status='native', model=critic.MODEL, request_sha256='d' * 64, accepted=True, winner='B',
                    candidates=[dict(id='C', verdict='flag', defects=['clicks'], evidence='Click at 1s'),
                                dict(id='B', verdict='pass', defects=[], evidence='Clean at 1s')])
    with ToolState(a.work) as state:
        job = state.load(a.job)
        state.save_verdict(job, [first, other], dict(start_sample=0, end_sample=SR), decision)
        assert state.full_verdict(job, '001', first['candidate_id'])
        assert state.full_verdict(job, '001', other['candidate_id']) is None


def test_iso_z_quota_and_shield_with_python310_parser(monkeypatch):
    now = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    critic.SHIELD_PATH.write_text('2026-12-21T11:59:59Z\n')
    critic.QUOTA_PATH.write_text(canonical(dict(remaining_pct=15, updated_utc='2026-12-21T11:00:00Z')))

    def parse(text):
        if text.endswith('Z'):
            raise ValueError('unsupported UTC suffix on Python 3.10')
        return datetime.fromisoformat(text)

    monkeypatch.setattr(critic, 'datetime', SimpleNamespace(fromisoformat=parse))
    assert critic.gemini_available(now=now)
    critic.SHIELD_PATH.write_text('2026-12-21T12:00:01Z')
    assert not critic.gemini_available(now=now)


def test_second_critic_verdict_only_html(tmp_path):
    a = Album(tmp_path)
    trial = a.dc()
    assert a.listen(trial)['accepted']
    result = a.commit(recipe_candidate_id=trial['candidate_id'], publish=False)
    doc = json.loads(Path(result['report_json']).read_text())
    target = Path(result['report']).with_name('verdict-only.html')
    for second in ({'verdict': 'pass'}, {'model': critic.SECOND_MODEL, 'verdict': 'pass'}):
        doc['tracks'][0]['second_critic'] = second
        report.html_report(doc, target)
        html = target.read_text()
        assert 'data-check="second_critic"' in html and ' · pass</span>' in html


def test_quota_and_shield_skips_are_separate_from_native_evidence(tmp_path, offline, monkeypatch):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL)
    trial = a.dc()
    monkeypatch.delenv('GEMINI_API_KEY')
    now = datetime.now(timezone.utc)
    _quota(age=3600, pct=15, now=now)
    assert critic.gemini_available(now=now, shield_path=critic.SHIELD_PATH, quota_path=critic.QUOTA_PATH)
    for variant in ('active', 'low', 'stale', 'future', 'unreadable', 'malformed', 'no_shield', 'bad_shield'):
        _quota(active=variant == 'active', pct=14.99 if variant == 'low' else 15,
               age={'stale': 3601, 'future': -60}.get(variant, 0))
        if variant == 'unreadable':
            critic.QUOTA_PATH.unlink()
        elif variant == 'malformed':
            critic.QUOTA_PATH.write_text('{bad')
        elif variant == 'no_shield':
            critic.SHIELD_PATH.unlink()
        elif variant == 'bad_shield':
            critic.SHIELD_PATH.write_text('not a date')
        listened = a.listen(trial)
        assert listened['status'] == 'native' and listened['accepted'] and listened['verdict'] == 'pass'
        assert listened['second_critic']['status'] == 'skipped_quota_shield'
        with ToolState(a.work) as state:
            saved = state.full_verdict(state.load(a.job), '001', trial['candidate_id'])
            assert saved['status'] == 'native' and saved['second_critic'] == listened['second_critic']
            assert state.exposure(a.job, 'USD') == PAIR_COST
    assert offline.posts == [critic.RESPONSES]
    result = a.commit(recipe_candidate_id=trial['candidate_id'])
    assert 'skipped_quota_shield' in Path(result['report']).read_text()


@pytest.mark.parametrize('primary,second', [('pass', 'flag'), ('pass', 'unsure'), ('flag', 'pass'), ('unsure', 'pass')])
def test_real_veto_cannot_be_overridden_by_pass_or_later_shield(tmp_path, offline, primary, second):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL)
    _quota()
    offline.astra, offline.gemini = primary, second
    trial = a.dc()
    decision = a.listen(trial)
    assert decision['verdict'] == primary and decision['second_critic']['verdict'] == second
    assert not decision['accepted']
    _quota(active=True)
    assert not a.listen(trial)['accepted'] and offline.posts == [critic.RESPONSES, critic.GEMINI_ENDPOINT]
    refused('AUDIO_QA_REQUIRED', a.commit, recipe_candidate_id=trial['candidate_id'])
    assert not a.dest.exists()


@pytest.mark.parametrize('failure', ['missing', 'timeout', 'http_error', 'extra', 'invalid_verdict', 'budget'])
def test_unshielded_second_critic_fails_closed(tmp_path, offline, monkeypatch, failure):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL,
              usd_cap_micro=PAIR_COST if failure == 'budget' else 2_000_000)
    _quota()
    if failure == 'missing':
        monkeypatch.delenv('GEMINI_API_KEY')
    offline.gemini = failure
    trial = a.dc()
    refused('AUDIO_QA_STOPPED', a.listen, trial)
    refused('AUDIO_QA_STOPPED', a.commit, recipe_candidate_id=trial['candidate_id'])
    assert len(offline.posts) == (1 if failure in ('missing', 'budget') else 2)
    assert not a.dest.exists()


def test_one_shared_two_dollar_cap_across_providers(tmp_path, offline):
    a = Album(tmp_path, second_critic=critic.SECOND_MODEL)
    _quota()
    with ToolState(a.work) as state:
        state.reserve(a.job, 'USD', 'earlier', 2_000_000 - 2 * PAIR_COST, 2_000_000)
        state.settle(a.job, 'USD', 'earlier', 1, {'status': 'native'})
    trial = a.dc()
    assert a.listen(trial)['accepted']
    with ToolState(a.work) as state:
        assert state.exposure(a.job, 'USD') == 2_000_000
        x, sr = decode(a.file)
        pair = critic.worst_delta_comparison(x, [decode(trial['path'])[0]], sr)
        for client in (critic.GeminiCritic, critic.NativeCritic):
            answer = client(state, a.job, 2_000_000).listen('001', pair, binding={'new': True})
            assert answer['status'] == 'budget_exhausted' and not answer['accepted']
        assert state.exposure(a.job, 'USD') == 2_000_000
    assert offline.posts == [critic.RESPONSES, critic.GEMINI_ENDPOINT]
