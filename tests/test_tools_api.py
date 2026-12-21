"""Offline end-to-end tests for pinned jobs, DSP recipes and the JSON CLI."""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import wave

from mutagen.flac import FLAC
import numpy as np
import pytest

from rnext.album.pcm import decode, write_flac24
from rnext.tools import diagnosis, handlers, schema
from rnext.tools.manifest import ToolError, ToolState
from scripts.mr_cli.__main__ import _parser, _request

SR = 8000
ROOT = Path(__file__).resolve().parents[1]


def _setup(tmp_path, *, seconds=6, dc=0., sr=SR, cutoff=None):
    folder = tmp_path / 'original'
    folder.mkdir()
    x = np.random.default_rng(49).normal(0., .045, (seconds * sr, 2))
    if cutoff:
        f = np.fft.rfft(x, axis=0)
        f[np.fft.rfftfreq(len(x), 1/sr) >= cutoff] = 0
        x = np.fft.irfft(f, axis=0)
    write_flac24(folder / '01.flac', x + dc, sr)
    return {'album_name': 'Test', 'input_roots': [str(folder)], 'dest_local': str(tmp_path / 'release'),
            'offline': True}


def _start(tmp_path, args):
    result = handlers.call_tool('init_job', args, tmp_path / 'work')
    return {'job_id': result['job_id'], 'track_id': result['tracks'][0]['track_id']}


def _step(name, **params):
    return {'tool': name, 'params': params}


def _render(tmp_path, ids, *steps, **options):
    return handlers.call_tool('render_candidate', {**ids, 'scope': 'full', 'steps': list(steps), **options},
                              tmp_path / 'work')


def test_sealed_job_inventory_read_only_analysis_and_currency(tmp_path):
    args = _setup(tmp_path, dc=.04)
    work = tmp_path / 'work'
    result = handlers.call_tool('init_job', args, work)
    assert handlers.call_tool('init_job', args, work) == result
    source = tmp_path / 'original/01.flac'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert result['tracks'] == [{'filename': '01.flac', 'track_id': '001', 'sr': SR, 'bits': 24,
                                 'channels': 2, 'duration_s': 6., 'sha256': digest}]
    job_id = result['job_id']
    creds = {'job_id': job_id, 'track_id': '001'}
    row = handlers.call_tool('analyze_track', creds, work)
    assert row['codec'] == 'flac' and row['sha256'] == digest and not row['v5_preserve']
    assert row['clip_diagnosis']['has_persistent_dc'] and len(row['clip_diagnosis']['dc']) == 2
    assert row['recommended_excerpts']['worst_clip_15s'] == {'start': 0, 'end': 6 * SR}
    assert row['transcode_screen']['reason'] == 'insufficient_bandwidth_or_duration'
    assert handlers.call_tool('analyze_album', {'job_id': job_id}, work) == {'tracks': [row]}
    with ToolState(work) as state:
        job = state.load(job_id)
        assert job.offline and not job.drive and job.usd_cap_micro == state.exposure(job_id, 'USD') == 0
        assert Path(job.scratch_root) == work / 'jobs' / job_id / 'scratch'
        assert not list(Path(job.scratch_root).iterdir())
        assert state.db.execute('PRAGMA journal_mode').fetchone() == ('wal',)
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            state.db.execute("UPDATE tool_jobs SET manifest='{}'")
    with pytest.raises(ToolError):
        handlers.call_tool('analyze_track', dict(creds, usd_cap_micro=1), work)
    for amount in (-1, 2_000_001, True, 1.1):
        with pytest.raises(ToolError, match='usd_cap_micro'):
            handlers.call_tool('init_job', dict(args, usd_cap_micro=amount), work)
    Path(args['dest_local']).mkdir()
    with pytest.raises(ToolError) as err:
        handlers.call_tool('init_job', args, work)
    assert err.value.code == 'DESTINATION_OCCUPIED'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_preflight_checks_authorized_live_destinations_without_spend(tmp_path, monkeypatch):
    calls = []

    class Destination:
        def __init__(self, serial=None):
            self.serial = serial

        def account(self):
            calls.append('account')

        def require_vacant(self, name):
            calls.append((self.serial, name))

    monkeypatch.setattr(handlers.delivery, 'Drive', Destination)
    monkeypatch.setattr(handlers.delivery, 'Phone', Destination)
    ids = _start(tmp_path, dict(_setup(tmp_path), offline=False, phone_serial='device', usd_cap_micro=42))
    assert calls == ['account', (None, 'Test'), ('device', 'Test')]
    with ToolState(tmp_path / 'work') as state:
        assert state.load(ids['job_id']).usd_cap_micro == 42
        assert state.exposure(ids['job_id'], 'USD') == 0


def test_path_guards_at_intake_and_after_sealing(tmp_path):
    args = _setup(tmp_path)
    root = tmp_path / 'original'
    with pytest.raises(ToolError) as err:
        handlers.call_tool('init_job', args, root / 'work')
    assert err.value.code == 'PATH_FORBIDDEN' and not (root / 'work').exists()
    link = tmp_path / 'link'
    link.symlink_to(root, target_is_directory=True)
    for bad in [dict(args, input_roots=[str(link)]), dict(args, input_roots=[str(root / '..' / root.name)]),
                dict(args, dest_local=str(link / 'out')), dict(args, dest_local='relative')]:
        with pytest.raises(ToolError) as err:
            _start(tmp_path, bad)
        assert err.value.code == 'PATH_FORBIDDEN'
    (root / 'bad.wav').symlink_to(tmp_path / 'absent')
    with pytest.raises(ToolError) as err:
        _start(tmp_path, args)
    assert err.value.code == 'PATH_FORBIDDEN'
    (root / 'bad.wav').unlink()
    ids = _start(tmp_path, args)
    with ToolState(tmp_path / 'work') as state:
        job = state.load(ids['job_id'])
        scratch = Path(job.scratch_root)
        assert job.guard(scratch / 'input') == scratch / 'input'
        assert job.guard(root / '01.flac') == root / '01.flac'
        for path, output in [(tmp_path / 'other', False), (root / 'write', True),
                             (scratch / '..' / 'scratch' / 'x', False), (tmp_path / 'release', True)]:
            with pytest.raises(ToolError) as err:
                job.guard(path, output=output)
            assert err.value.code == 'PATH_FORBIDDEN'
        (scratch / 'candidates').symlink_to(root, target_is_directory=True)
    with pytest.raises(ToolError) as err:
        _render(tmp_path, ids, _step('identity'))
    assert err.value.code == 'PATH_FORBIDDEN' and len(list(root.iterdir())) == 1
    original = root / '01.flac'
    original.rename(root / 'renamed.flac')
    original.symlink_to(root / 'renamed.flac')
    with pytest.raises(ToolError) as err:
        handlers.call_tool('analyze_track', ids, tmp_path / 'work')
    assert err.value.code == 'PATH_FORBIDDEN'


def test_reject_changed_audio_and_linked_database(tmp_path):
    args = _setup(tmp_path)
    ids = _start(tmp_path, args)
    (tmp_path / 'original/01.flac').write_bytes(b'changed')
    with pytest.raises(ToolError) as err:
        _render(tmp_path, ids, _step('identity'))
    assert err.value.code == 'HASH_MISMATCH'
    (tmp_path / 'work/state.sqlite3-wal').symlink_to(tmp_path / 'absent')
    with pytest.raises(ToolError) as err:
        _start(tmp_path, args)
    assert err.value.code == 'PATH_FORBIDDEN'
    assert not (tmp_path / 'absent').exists()


def test_limited_evidence_exact_boundaries_and_active_denominator():
    limited = diagnosis.limited_evidence
    thresh = diagnosis.LIMITED_CEILING_DENSITY
    hot_thresh = diagnosis.LIMITED_HOT_CEILING_DENSITY
    assert thresh == .005 and hot_thresh == .0015 and diagnosis.LIMITED_HOT_TP_DBFS_MIN == -1.0
    assert limited(6.999999, 10.499999, thresh)
    assert limited(6.999999, 10.499999, hot_thresh, tp_dbfs=-1.0)
    assert limited(6., 9., np.nextafter(thresh, 0.), tp_dbfs=0.0)
    assert not any([limited(None, 9, 1.), limited(float('nan'), 9, 1.),
                    limited(6., float('nan'), 1.), limited(6., 9., float('nan'), tp_dbfs=0.0),
                    limited(6., 9., hot_thresh, tp_dbfs=float('nan')),
                    limited(7., 9., thresh), limited(6., 10.5, thresh),
                    limited(7., 9., hot_thresh, tp_dbfs=-1.0),
                    limited(6., 10.5, hot_thresh, tp_dbfs=-1.0),
                    limited(6., 9., np.nextafter(thresh, 0.)),
                    limited(6., 9., np.nextafter(hot_thresh, 0.), tp_dbfs=0.0),
                    limited(6., 9., hot_thresh, tp_dbfs=np.nextafter(-1.0, -2.0))])
    empty = np.empty((0, 2), dtype=np.float64)
    assert diagnosis.near_ceiling_density(empty, 1000) == 0.
    assert diagnosis.active_crest_db(empty, 1000) == 0.
    # Only one channel reaches the global peak. Quiet trailing frames (100 ms each)
    # contain a lone full-height sample and must neither count nor dilute active density/crest.
    x = np.full((1000, 2), .5)
    x[:5, 0] = 1.
    x[5:9, 0] = 10**(-.5/20)
    x[9, 0] = np.nextafter(10**(-.5/20), 0.)
    x[900:] = 0.
    x[999, 1] = 1.
    assert diagnosis.near_ceiling_density(x, 1000) == 9 / 1800
    padded = np.vstack([x, np.zeros((2000, 2))])
    assert diagnosis.near_ceiling_density(padded, 1000) == 9 / 1800
    assert diagnosis.active_crest_db(padded, 1000) == pytest.approx(diagnosis.active_crest_db(x, 1000))
    assert diagnosis.near_ceiling_density(np.zeros_like(x), 1000) == 0.
    assert diagnosis.active_crest_db(np.zeros_like(x), 1000) == 0.
    silence = diagnosis.diagnose(np.zeros((4 * SR, 2)), SR, 16)
    assert silence['dynamics']['dr14'] is None and not silence['dynamics']['limited_evidence']
    assert silence['dynamics']['active_crest_db'] == 0.
    assert silence['v5_preserve']


def test_pumping_uses_only_adjacent_active_relative_gains():
    x = np.repeat([.1, .4, 0., .2, .05, .25], 800)[:, None]
    gain_db = np.repeat([3., 5., 100., -2., 8., 5.], 800)[:, None]
    y = x * 10**(gain_db/20)
    assert diagnosis.pumping_p95_db(x, y, SR) == pytest.approx(np.percentile([2., 10., 3.], 95))
    assert diagnosis.pumping_p95_db(x[:800], y[:800], SR) == 0.
    assert diagnosis.pumping_p95_db(x, .5*x, SR) == pytest.approx(0.)


def test_native_excerpt_bounds_identity_and_hash_pin(tmp_path):
    ids = _start(tmp_path, _setup(tmp_path, seconds=31))
    work = tmp_path / 'work'
    x, sr = decode(tmp_path / 'original/01.flac')

    def extract(a, b):
        return handlers.call_tool('extract_excerpt', dict(ids, start_sample=a, end_sample=b), work)

    for a, b in [(-1, 5*sr), (7, 6), (0, 5*sr - 1), (0, 30*sr + 1), (2*sr, 31*sr + 1), (False, 5*sr)]:
        with pytest.raises(ToolError):
            extract(a, b)
    for seconds in (5, 30):
        end = 37 + seconds*sr
        clip = extract(37, end)
        y, rate = decode(clip['path'])
        assert rate == sr and np.array_equal(y, x[37:end])
        with wave.open(clip['path']) as wav:
            assert wav.getsampwidth() == 3 and wav.getnchannels() == 2
        assert hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest() == clip['sha256']
    opts = {'scope': 'excerpt', 'excerpt_id': clip['excerpt_id']}
    result = _render(tmp_path, ids, _step('identity'), _step('de_dc', mode='hpf'), **opts)
    assert result['no_op'] and result['sha256'] == clip['sha256'] and result['metrics']['pumping_p95_db'] == 0
    assert result['path'] != clip['path']
    Path(clip['path']).write_bytes(b'changed')
    with pytest.raises(ToolError) as err:
        _render(tmp_path, ids, _step('identity'), **opts)
    assert err.value.code == 'HASH_MISMATCH'


@pytest.mark.parametrize('backend', ['rust', 'python'])
def test_ordered_chain_measured_on_exported_audio(tmp_path, backend):
    ids = _start(tmp_path, dict(_setup(tmp_path, dc=.04), backend=backend))
    x, sr = decode(tmp_path / 'original/01.flac')
    result = _render(tmp_path, ids, _step('identity'), _step('de_dc'),
                     _step('declip', iterations=100, block_seconds=4., schedule='v4_default'))
    actual, rate = decode(result['path'])
    assert not result['no_op'] and rate == sr and np.max(abs(actual.mean(axis=0))) < .001
    assert result['steps'][-1]['params']['backend'] == backend
    assert result['metrics']['pumping_p95_db'] == pytest.approx(diagnosis.pumping_p95_db(x, actual, sr))
    assert set(result['metrics']) == {'dr14_delta', 'crest_delta', 'spectral_drift_db', 'tp_dbfs',
                                      'corr_delta', 'side_delta', 'pumping_p95_db', 'spikes', 'clips'}
    bypass = _render(tmp_path, ids, _step('transient_expand', strength=0.))
    assert bypass['no_op'] and bypass['sha256'] == hashlib.sha256((tmp_path / 'original/01.flac').read_bytes()).hexdigest()


def test_default_declip_repairs_real_plateaus_without_moving_reliable_pcm(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    t = np.arange(SR) / SR
    wave = .32*np.sin(2*np.pi*126*t) + .13*np.sin(2*np.pi*75*t)
    write_flac24(root / 'clip.flac', wave[:, None].clip(-.25, .25), SR)
    ids = _start(tmp_path, {'album_name': 'Test', 'input_roots': [str(root)], 'offline': True,
                            'dest_local': str(tmp_path / 'release')})
    row = handlers.call_tool('analyze_track', ids, tmp_path / 'work')
    assert row['clip_diagnosis']['hard_clip_evidence'] and row['dynamics']['limited_evidence']
    assert not row['v5_preserve']
    trial = _render(tmp_path, ids, _step('declip'))
    assert trial['steps'][0]['params'] == {'backend': 'rust', 'iterations': 400,
                                          'block_seconds': 9., 'schedule': 'v5_tuned'}
    assert not trial['no_op'] and trial['output_gain_db'] == 0.
    x, sr = decode(root / 'clip.flac')
    mask, _ = diagnosis.clip_mask(x, sr, 24)
    y, _ = decode(trial['path'])
    assert trial['repair_level_match_db'] <= 0.
    scale = 10**(trial['repair_level_match_db'] / 20)
    assert np.max(abs(y[~mask] - x[~mask] * scale)) <= 2 * 2**-23
    assert np.max(abs(y[mask])) > .25 * scale


def test_repair_level_match_applies_only_to_declip_step_with_mask(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    t = np.arange(SR) / SR
    # Persistent DC offset, ZERO clipping mask: de_dc + declip must NOT trigger level match.
    wave = .4 * np.sin(2 * np.pi * 100 * t) + .04
    write_flac24(root / 'dc.flac', wave[:, None], SR)
    ids = _start(tmp_path, {'album_name': 'Test', 'input_roots': [str(root)], 'offline': True,
                            'dest_local': str(tmp_path / 'release')})
    trial = _render(tmp_path, ids, _step('de_dc'), _step('declip'))
    assert not trial['no_op'] and trial['repair_level_match_db'] == 0.


def test_backend_never_silently_falls_back(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    monkeypatch.setitem(sys.modules, 'mr_dsp', None)
    with pytest.raises(RuntimeError, match='mr_dsp Rust extension is not built'):
        _start(tmp_path, args)
    ids = _start(tmp_path, dict(args, backend='python'))
    with pytest.raises(RuntimeError, match='mr_dsp Rust extension is not built'):
        _render(tmp_path, ids, _step('declip', backend='rust'))


@pytest.mark.parametrize('steps', [[], [_step('identity')] * 4, [_step('identity', strength=0)],
    [_step('declip', iterations=99)], [_step('declip', iterations=1201)], [_step('declip', iterations=100.)],
    [_step('declip', block_seconds=3.999)], [_step('declip', block_seconds=18.001)], [_step('declip', schedule='bad')],
    [_step('declip', backend='auto')], [_step('de_dc', mode='bad')], [_step('de_dc', hpf_hz=1.99)],
    [_step('de_dc', hpf_hz=10.01)], [_step('transient_expand', strength=True)],
    [_step('transient_expand', strength=1.001)], [_step('transient_expand', strength=-.1)],
    [_step('transient_expand', strength=1, max_boost_db=0)], [_step('transient_expand', strength=1, max_boost_db=9.51)],
    [_step('transient_expand', strength=1, hard_cap_db=0)], [_step('transient_expand', strength=1, hard_cap_db=11.51)],
    [_step('hf_preview', cutoff_hz=float('nan'))], [_step('made_up')]])
def test_recipe_limits(steps):
    with pytest.raises(ToolError):
        schema.validate('render_candidate', {'job_id': 'j', 'track_id': 't', 'scope': 'full', 'steps': steps})


def test_expansion_anchor_and_preview_cannot_mix(tmp_path, monkeypatch):
    ids = _start(tmp_path, _setup(tmp_path))
    trial = _render(tmp_path, ids, _step('transient_expand', strength=1.))
    assert trial['metrics']['spectral_drift_db'] <= .8
    with pytest.raises(ToolError):
        _render(tmp_path, ids, _step('hf_preview'), _step('de_dc'))
    monkeypatch.setattr(diagnosis, 'metrics', lambda *args: {'spectral_drift_db': .80001})
    with pytest.raises(ToolError) as err:
        _render(tmp_path, ids, _step('transient_expand', strength=1.))
    assert err.value.code == 'SAFETY_RAIL_FAILED'
    assert list(Path(trial['path']).parent.iterdir()) == [Path(trial['path'])]


@pytest.mark.parametrize('cutoff', [None, 8000])
def test_isolated_preview_or_no_files(tmp_path, cutoff):
    ids = _start(tmp_path, _setup(tmp_path, sr=48000, seconds=1, cutoff=cutoff))
    original = tmp_path / 'original/01.flac'
    before = original.read_bytes()
    result = _render(tmp_path, ids, _step('hf_preview', cutoff_hz=8000))
    scratch = tmp_path / 'work/jobs' / ids['job_id'] / 'scratch'
    assert original.read_bytes() == before and result['not_original_restoration']
    if cutoff is None:
        assert result['bypassed'] and not result['synthesized_hf_band'] and not result['is_generative_preview']
        assert result['preview_artifacts'] == {} and not list(scratch.rglob('*'))
    else:
        assert result['synthesized_hf_band'] and result['is_generative_preview'] and not result['bypassed']
        files = [Path(f) for f in result['preview_artifacts'].values()]
        assert len(files) == 3 and all(f.is_file() and f.parent == scratch / 'previews' for f in files)
        assert FLAC(result['path'])['MR_SYNTHESIZED_HF'] == ['1']
        assert result['sha256'] != hashlib.sha256(before).hexdigest()
        Path(result['preview_artifacts']['sidecar_json']).write_bytes(b'changed')
        with pytest.raises(ToolError, match='changed'):
            handlers.call_tool('compare_candidates', dict(ids, source_full=True, candidates=[result['candidate_id']]),
                               tmp_path / 'work')


def test_colab_discovery_and_add_album_double_opt_in(tmp_path):
    args = _setup(tmp_path)
    work = tmp_path / 'work'
    gpu_tools = {'colab_tool', 'stem_separate', 'apollo_rescue'}
    for offline, flag, cap, allowed in [
        (True, True, 4_000_000, False),
        (False, False, 4_000_000, False),
        (False, True, 3_999_999, False),
        (False, True, 10_000_001, False),
        (False, True, 4_000_000, True),
        (False, True, 10_000_000, True),
    ]:
        key = _start(tmp_path, dict(args, offline=offline, drive=False, enable_colab=flag, cu_cap_micro=cap))['job_id']
        names = {r['name'] for r in handlers.list_tools(work, key)}
        assert (gpu_tools <= names) is allowed
        if not allowed:
            assert not (gpu_tools & names)
            with pytest.raises(ToolError) as err:
                handlers.call_tool('colab_tool', {'job_id': key}, work)
            assert err.value.code == 'PLUGIN_DISABLED'
    cli = ['add-album', 'Test', '--source', args['input_roots'][0], '--out', args['dest_local']]
    for extra in [['--enable-colab'], ['--colab-cu', '5'], ['--enable-colab', '--colab-cu', '3.999999']]:
        with pytest.raises(ValueError, match='Colab'):
            _request(_parser().parse_args(cli + extra))
    req = _request(_parser().parse_args(cli + ['--enable-colab', '--colab-cu', '10']))
    assert req.enable_colab and req.cu_micro == 10_000_000


def test_cli_json_and_structured_errors(tmp_path):
    config = tmp_path / 'input.json'
    config.write_text(json.dumps(_setup(tmp_path)))

    def run(name, path='-', stdin=''):
        return subprocess.run([str(ROOT / 'mr'), 'tools', name, '--input-json', str(path),
                               '--work-dir', str(tmp_path / 'work')], cwd=tmp_path, input=stdin,
                              capture_output=True, text=True, timeout=60)

    job = run('init_job', config)
    assert job.returncode == 0 and not job.stderr
    args = {'job_id': json.loads(job.stdout)['job_id'], 'track_id': '001'}
    result = run('analyze_track', stdin=json.dumps(args))
    assert result.returncode == 0 and json.loads(result.stdout)['track_id'] == '001'
    assert len(result.stdout.splitlines()) == 1
    for raw in ['not JSON', '{"job_id":"one","job_id":"two"}', json.dumps(dict(args, usd_cap_micro=0))]:
        result = run('analyze_track', stdin=raw)
        assert result.returncode and not result.stdout
        error = json.loads(result.stderr)['error']
        assert error['code'] == 'INVALID_ARGUMENT' and error['message']
