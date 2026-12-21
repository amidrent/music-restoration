"""Offline v6 pin, PCM, packed worker, teardown and cumulative T4 ledger proofs."""
import ast
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from types import SimpleNamespace
import wave
import weakref
from zipfile import ZipFile

from mutagen.flac import FLAC
import numpy as np
import pytest

from rnext.album import gpu, pcm
from rnext.album.store import BudgetExceeded, State
from rnext.cloud import colab_runner as runner, colab_worker as worker, model_manifest as pins, v6_worker as v6
from rnext.cloud.metrics import sha256_file
from rnext.plugins.colab import ColabPlugin, PluginDisabled, TeardownError
from rnext.tools.manifest import ToolError, ToolState

STEM, APOLLO = 'v6_stem_separate', 'v6_apollo_rescue'
CU = 1_000_000


def track(path, sr=44100, channels=2, seconds=0.5):
    t = np.arange(round(sr * seconds) + 1) / sr
    envelope = .15 + .1 * np.sin(2*np.pi*5*t) + .03 * np.sin(2*np.pi*11*t)
    audio = np.column_stack([envelope * np.sin(2*np.pi*f*t) for f in (440, 620)[:channels]])
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((channels, 2, sr, 0, 'NONE', ''))
        stream.writeframes(np.rint(audio * 32768).astype('<i2').tobytes())
    return path


@pytest.fixture
def source(tmp_path):
    return track(tmp_path / '001.wav')


def demucs_metadata():
    return {'klass': 'demucs.htdemucs.HTDemucs', 'args': '[]', 'kwargs': json.dumps({
        'sources': ['drums', 'bass', 'other', 'vocals'], 'channels': 48, 'bottom_channels': 512,
        'segment': {'_type': 'fraction', 'numerator': 39, 'denominator': 5}})}


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Pin tiny inert bytes, not production weights. Exercise both real snapshot gates."""
    directory = tmp_path / 'models'
    directory.mkdir()

    def pin(entry, data):
        if entry.filename.endswith('.safetensors'):
            header = json.dumps({'__metadata__': demucs_metadata()}).encode()
            data = len(header).to_bytes(8, 'little') + header + data
        (directory / entry.filename).write_bytes(data)
        return replace(entry, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def tensors(data):
        offset = 8 + int.from_bytes(data[:8], 'little')
        return data[offset:].decode()

    monkeypatch.setattr(pins, 'RUNTIME_MODELS', {role: pin(entry, role.encode())
                                               for role, entry in pins.RUNTIME_MODELS.items()})
    monkeypatch.setattr(pins, 'RUNTIME_CONFIGS', {role: pin(entry, json.dumps({'role': role, 'model': {}}).encode())
                                                for role, entry in pins.RUNTIME_CONFIGS.items()})
    # JSON is a YAML subset. The optional VM libraries are not host dependencies.
    monkeypatch.setitem(sys.modules, 'yaml', SimpleNamespace(safe_load=json.load))
    monkeypatch.setitem(sys.modules, 'safetensors.torch', SimpleNamespace(load=tensors))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(Tensor=type('Tensor', (), {}),
                                                             serialization=SimpleNamespace(safe_globals=nullcontext),
                                                             torch_version=SimpleNamespace(TorchVersion=str)))
    monkeypatch.setitem(sys.modules, 'omegaconf.base', SimpleNamespace(ContainerMetadata=object, Metadata=object))
    monkeypatch.setitem(sys.modules, 'omegaconf.dictconfig', SimpleNamespace(DictConfig=object))
    monkeypatch.setitem(sys.modules, 'omegaconf.listconfig', SimpleNamespace(ListConfig=object))
    monkeypatch.setitem(sys.modules, 'omegaconf.nodes', SimpleNamespace(AnyNode=object))
    return directory


class Backend:
    gpu_name = 'T4 fixture'
    torch_version = 'offline'

    def __init__(self):
        self.events = []
        self.inputs = []
        self.last = None

    def load_weights(self, snapshot, *, weights_only, map_location):
        assert weights_only is True and map_location == 'cpu'
        return snapshot.read().decode()

    def load_model(self, role, config, weights):
        assert role == weights
        if role.startswith('htdemucs'):
            assert config == demucs_metadata()
        else:
            assert config['role'] == pins.RUNTIME_MODELS[role].config_role
        assert self.last is None or self.last() is None, 'two models resident together'
        self.events.append(role)

        def infer(stereo, **options):
            self.inputs.append((role, stereo.copy()))
            assert stereo.shape[1] == 2
            if role.startswith('htdemucs'):
                assert options == dict(segment=7.8, overlap=0.25, shifts=1)
                if role == 'htdemucs':
                    return {stem: .25 * stereo for stem in v6.STEMS}
                return {role.removeprefix('htdemucs_ft_'): stereo / 3}
            assert not options and stereo.shape == (441000, 2)
            return stereo * (.25 if role == 'bs_roformer' else .85671)

        self.last = weakref.ref(infer)
        return infer

    def empty_cache(self):
        self.events.append('empty_cache')


@pytest.mark.parametrize('task', [STEM, APOLLO])
def test_registered_single_track_pack_imports_without_repository(tmp_path, source, task):
    assert task in worker.VALID_TASKS and task in worker.ALBUM_TASKS
    plan = runner.build_colab_job_plan(runner.ColabJobConfig(source, tmp_path / 'out', task=task, dry_run=True))
    assert plan.output_filename is None  # neither stems nor a companion are masters
    assert len(plan.output_names) == (5 if task == STEM else 2)
    archive = tmp_path / 'pack.zip'
    (tmp_path / 'unrelated.bin').write_bytes(b'not a model')
    runner._pack_album(archive, plan.tracks, task=task)
    with ZipFile(archive) as pack:
        assert set(pack.namelist()) == {
            'audio/001.wav', 'rnext/__init__.py', 'rnext/features.py', 'rnext/album/pcm.py',
            'rnext/cloud/metrics.py', 'rnext/cloud/model_manifest.py', 'rnext/cloud/v6_worker.py',
            'rnext/dsp/anti_hallucination.py', 'rnext/dsp/stereo_safety.py', 'rnext/dsp/stems.py',
            'rnext/dsp/mastering.py', 'rnext/dsp/contour.py', 'rnext/dsp/rust_backend.py',
            'rnext/dsp/clip_detector.py', 'rnext/dsp/declip_methods.py', 'rnext/dsp/declip.py',
            'rnext/dsp/sparse.py'}
        assert pack.read('audio/001.wav') == source.read_bytes()
        pack.extractall(tmp_path / 'vm')
    code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from rnext.cloud import v6_worker
from rnext.dsp import stems
assert Path(v6_worker.__file__).is_relative_to(Path.cwd())
assert Path(stems.__file__).is_relative_to(Path.cwd())
for name in ('resample_audio', 'roundtrip_align', 'to_stereo', 'from_stereo'):
    assert getattr(v6_worker, name) is getattr(stems, name)
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path / 'vm', check=True)


@pytest.mark.parametrize('task,options', [
    (STEM, {'mode': 'demucs'}), (STEM, {'mode': []}), (STEM, {'shifts': 0}),
    (APOLLO, {'mode': 'htdemucs_only'}), (APOLLO, {'model_url': 'unknown'}), (APOLLO, []),
    (APOLLO, {'cutoff_hz': float('inf')}), (APOLLO, {'cutoff_hz': True}),
    (STEM, {'duration_s': 0}), (STEM, {'duration_s': False}), (APOLLO, {'duration_s': float('nan')}),
    (APOLLO, {'duration_s': 1200.001}),
])
def test_closed_options(task, options):
    with pytest.raises(ValueError):
        worker.validate_task_options(task, options)
    assert worker.validate_task_options(STEM, None) == {'mode': 'roformer_htdemucs'}
    assert worker.validate_task_options(APOLLO, {'duration_s': 1200}) == {'duration_s': 1200}


@pytest.mark.parametrize('tracks', [[('x.mp3', 'x.flac')], [('x.ckpt', 'x.flac')],
                                    [('x.wav', 'x.flac'), ('y.wav', 'y.flac')]])
def test_reject_unstaged_or_multiple_inputs(tracks):
    with pytest.raises(ValueError):
        worker.render_worker_script(task=APOLLO, tracks=tracks)


def test_duration_checked_before_vm_model_or_decoder(tmp_path, monkeypatch):
    source = tmp_path / 'long.wav'
    with wave.open(str(source), 'wb') as stream:
        stream.setparams((1, 2, 4000, 0, 'NONE', ''))
        stream.writeframes(bytes((1200 * 4000 + 1) * 2))
    monkeypatch.setattr(pcm, 'decode', pytest.fail)
    out = tmp_path / 'out'
    assert v6.MAX_TRACK_SECONDS == 1200
    with State(tmp_path / 'state') as state:
        for task in (STEM, APOLLO):
            with pytest.raises(ValueError, match='TRACK_TOO_LONG'):
                gpu.run_v6_task(state, 'job', 'long', source, out, task=task, job_cu_cap_micro=8*CU,
                                max_alloc_cu_micro=4*CU, extra_options={'duration_s': 1},
                                runner=pytest.fail, lock_root=tmp_path)
            with pytest.raises(ValueError, match='TRACK_TOO_LONG'):
                runner.run_colab_job(runner.ColabJobConfig(source, out, task=task), runner=pytest.fail)
        assert state.exposure('job', 'CU') == 0
    with pytest.raises(ValueError, match='TRACK_TOO_LONG'):
        v6.run_task(APOLLO, source, out, model_dir=tmp_path, fetch=pytest.fail)
    assert json.loads((out / 'worker_report.json').read_text())['error'] == 'TRACK_TOO_LONG'


def test_revoked_stem_waiver_fails_before_spend(tmp_path, source, monkeypatch):
    monkeypatch.setattr(pins, 'RUNTIME_MODELS', dict(pins.RUNTIME_MODELS))
    with State(tmp_path / 'state') as state:
        for mode in ('roformer_htdemucs', 'htdemucs_only'):
            roles, _ = v6.required_models(STEM, {'mode': mode})
            role = roles[-1]
            pins.RUNTIME_MODELS[role] = replace(pins.RUNTIME_MODELS[role], owner_waiver=False)
            with pytest.raises(pins.LicenseUnapproved, match='LICENSE_UNAPPROVED'):
                gpu.run_v6_task(state, 'job', mode, source, tmp_path / 'out', task=STEM,
                                job_cu_cap_micro=8*CU, max_alloc_cu_micro=4*CU,
                                extra_options={'mode': mode}, runner=pytest.fail, lock_root=tmp_path)
        assert not state.answers('job', 'CU')


@pytest.mark.parametrize('fault,code', [('weight', 'MODEL_HASH_MISMATCH'), ('yaml', 'MODEL_HASH_MISMATCH'),
                                        ('license', 'LICENSE_UNAPPROVED'), ('th', 'UNSAFE_CHECKPOINT_FORMAT')])
def test_last_required_model_blocks_every_parser_and_loader(tmp_path, models, source, monkeypatch, fault, code):
    role = 'htdemucs_ft_other'
    entry = pins.RUNTIME_MODELS[role]
    if fault in ('weight', 'yaml'):
        bad = entry if fault == 'weight' else pins.RUNTIME_CONFIGS[entry.config_role]
        (models / bad.filename).write_bytes(b'?' * bad.size_bytes)
    elif fault == 'license':
        pins.RUNTIME_MODELS[role] = replace(entry, license_status='unresolved')
    else:
        pins.RUNTIME_MODELS[role] = replace(entry, unsafe_global='demucs.htdemucs.HTDemucs')
    monkeypatch.setattr(sys.modules['yaml'], 'safe_load', pytest.fail)
    monkeypatch.setattr(v6, '_CudaBackend', pytest.fail)
    with pytest.raises(ValueError, match=code):
        v6.run_task(STEM, source, tmp_path / 'out', model_dir=models, prepare=pytest.fail)
    assert json.loads((tmp_path / 'out/worker_report.json').read_text()) == dict(task=STEM, status='failed', error=code)


class OfflineProvision:
    """A VM with no packages installed until the mocked pip command requests them."""
    msst_revision = 'aef04b2e52fb3beaf25e333199f5a7236e628e7b'

    def __init__(self, monkeypatch):
        self.commands = []
        self.installed = {}
        version = importlib.metadata.version
        monkeypatch.setattr(importlib.metadata, 'version', lambda name: (
            self.installed[name] if name in self.installed else version(name)))

    def run(self, cmd, *, check):
        assert check
        self.commands.append(cmd)
        if 'pip' in cmd:
            for pin in cmd[cmd.index('install')+1:]:
                if not pin.startswith('-'):
                    name, version = pin.split('==')
                    self.installed[name] = version
        else:
            assert cmd[0] == 'git'

    def check_output(self, cmd, *, text):
        assert text and cmd[-2] == 'rev-parse'
        self.commands.append(cmd)
        if cmd[-1] == 'HEAD':
            return self.msst_revision
        assert cmd[-1] == 'FETCH_HEAD'
        return pins.RUNTIME_CONFIGS['apollo'].url.split('/')[-3]


@pytest.mark.parametrize('roles', [v6.MODES['roformer_htdemucs'], v6.MODES['htdemucs_only'],
                                   ('mel_band_roformer',), ('apollo',)])
def test_clean_vm_provisions_and_imports_only_required_model_classes(tmp_path, monkeypatch, models, roles):
    setup = OfflineProvision(monkeypatch)
    monkeypatch.setattr(worker, 'subprocess', setup)
    monkeypatch.syspath_prepend(str(tmp_path))
    worker._prepare_v6_runtime(tmp_path, roles)
    need_roformer = any(role.endswith('roformer') for role in roles)
    need_demucs = any(role.startswith('htdemucs') for role in roles)
    if need_demucs:
        assert setup.installed['demucs'] == '4.0.1'
        assert setup.installed['safetensors'] == '0.5.3'
    else:
        assert 'demucs' not in setup.installed and 'safetensors' not in setup.installed
    if need_roformer:
        assert setup.installed['beartype'] == '0.14.1'
        assert setup.installed['rotary_embedding_torch'] == '0.3.5'
        assert {'einops', 'librosa', 'ml_collections', 'omegaconf'} <= setup.installed.keys()
        assert setup.commands[0][:2] == ['git', 'clone']
        assert setup.commands[1][-2:] == ['rev-parse', 'HEAD']
        assert sys.path[0] == str(tmp_path / 'msst') == setup.commands[0][-1]
    elif 'apollo' in roles:
        assert setup.installed['omegaconf'] == '2.3.0' and 'beartype' not in setup.installed
    else:
        assert not any(cmd[0] == 'git' for cmd in setup.commands)
        assert 'beartype' not in setup.installed

    # Exercise the actual lazy imports and strict state-dict adapter, not a
    # pretrained loader or an injected separator implementation.
    loads = []

    class Tensor(np.ndarray):
        def to(self, device):
            assert device == 'cuda'
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    class Model:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __call__(self, batch):
            assert batch.shape == (1, 2, 4410)
            return batch

        def load_state_dict(self, weights, *, strict):
            assert strict is True
            loads.append((self.kwargs, weights))

        def eval(self):
            return self

        def to(self, device):
            assert device == 'cuda'

    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda n: 'T4')
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, load=pytest.fail, __version__='fixture',
                                                             from_numpy=lambda x: x.view(Tensor),
                                                             inference_mode=lambda: lambda fn: fn))
    if need_demucs:
        monkeypatch.setitem(sys.modules, 'demucs.htdemucs', SimpleNamespace(HTDemucs=Model))
    if need_roformer:
        cls = 'BSRoformer' if 'bs_roformer' in roles else 'MelBandRoformer'
        monkeypatch.setitem(sys.modules, 'models.bs_roformer', SimpleNamespace(**{cls: Model}))
    if 'apollo' in roles:
        monkeypatch.setitem(sys.modules, 'look2hear.models', SimpleNamespace(Apollo=Model))
    backend = v6._CudaBackend()
    for role in roles:
        state = OrderedDict([(role, object())])
        weights = state
        if role.startswith('htdemucs'):
            config = demucs_metadata()
        elif role == 'apollo':
            config = {'model': dict(_target_='look2hear.models.apollo.Apollo', sr=44100, win=20, feature_dim=256, layer=6)}
            weights = dict(model_name='Apollo', state_dict=state, model_args=object(), infos={})
        else:
            config = {'model': {'stereo': True, 'num_stems': 1}}
            if role == 'mel_band_roformer':
                weights = {'state_dict': state}
        infer = backend.load_model(role, config, weights)
        params, loaded = loads[-1]
        assert loaded is state
        if role.startswith('htdemucs'):
            assert params == dict(sources=['drums', 'bass', 'other', 'vocals'], channels=48,
                                  bottom_channels=512, segment=Fraction(39, 5))
            assert isinstance(params['segment'], Fraction)
        else:
            if role == 'apollo':
                assert params == dict(sr=44100, win=20, feature_dim=256, layer=6)
            else:
                assert params == config['model']
            stereo = np.arange(8820, dtype=np.float32).reshape(4410, 2)
            np.testing.assert_array_equal(infer(stereo), stereo)
    assert len(loads) == len(roles)


def test_bad_msst_revision_or_installed_version_never_enters_import_path(tmp_path, models, monkeypatch):
    setup = OfflineProvision(monkeypatch)
    monkeypatch.setattr(worker, 'subprocess', setup)
    setup.msst_revision = '0' * 40
    with pytest.raises(RuntimeError, match='unexpected BS-RoFormer source revision'):
        worker._prepare_v6_runtime(tmp_path, v6.MODES['roformer_htdemucs'])
    assert not setup.installed and str(tmp_path / 'msst') not in sys.path
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: '0.0')
    with pytest.raises(RuntimeError, match='unexpected installed version of demucs'):
        worker._prepare_v6_runtime(tmp_path, v6.MODES['htdemucs_only'])


def test_vm_refuses_different_apollo_source_before_checkout(tmp_path, monkeypatch):
    transport = OfflineProvision(monkeypatch)
    transport.check_output = lambda cmd, **kw: '0' * 40
    calls = transport.commands
    monkeypatch.setattr(worker, 'subprocess', transport)
    with pytest.raises(RuntimeError, match='unexpected Apollo source revision'):
        worker._prepare_v6_runtime(tmp_path, ('apollo',))
    fetch, = [cmd for cmd in calls if 'fetch' in cmd]
    assert fetch[-1] == pins.RUNTIME_CONFIGS['apollo'].url.split('/')[-3]
    assert not any('checkout' in cmd for cmd in calls)


def test_rejected_weights_only_has_no_retry(tmp_path, models, source):
    backend = Backend()
    calls = []

    def refuse(data, **kwargs):
        calls.append(kwargs)
        raise pickle.UnpicklingError('refused')

    backend.load_weights = refuse
    with pytest.raises(pins.UnsafeCheckpointFormat):
        v6.run_task(APOLLO, source, tmp_path / 'out', model_dir=models, backend=backend)
    assert calls == [dict(map_location='cpu', weights_only=True)]
    assert backend.events == ['empty_cache']


@pytest.mark.parametrize('mode,rate,channels', [('roformer_htdemucs', 44100, 2),
                                                ('htdemucs_only', 48000, 1), ('htdemucs_only', 96000, 2)])
def test_stage_order_subtraction_cleanup_and_native_pcm(tmp_path, models, monkeypatch, mode, rate, channels):
    source = track(tmp_path / 'mix.wav', rate, channels)
    x, _ = pcm.decode(source)
    backend = Backend()
    monkeypatch.setattr(v6, 'gc', SimpleNamespace(collect=lambda: backend.events.append('gc')))
    out = tmp_path / 'stems'
    meta = v6.run_task(STEM, source, out, options={'mode': mode}, model_dir=models, backend=backend)
    roles = (['htdemucs'] if mode == 'htdemucs_only' else
             ['bs_roformer', 'htdemucs_ft_drums', 'htdemucs_ft_bass', 'htdemucs_ft_other'])
    assert meta['model_manifest_ids'] == roles
    assert backend.events == [event for role in roles for event in (role, 'gc', 'empty_cache')]
    assert backend.last() is None
    if mode == 'roformer_htdemucs':
        for _, inst in backend.inputs[1:]:
            np.testing.assert_array_equal(inst, x.astype(np.float64) * .75)
    if channels == 1:
        model_input = backend.inputs[0][1]
        np.testing.assert_array_equal(model_input[:, 0], model_input[:, 1])
    assert meta['source_sha256'] == sha256_file(source)
    assert set(meta['stem_files']) == {'drums', 'other', 'bass', 'vocals'}
    for stem, name in meta['stem_files'].items():
        path = out / name
        assert path.name == stem + '.flac' and FLAC(path).info.bits_per_sample == 24
        assert meta['stem_sha256s'][stem] == sha256_file(path)
        y, sr = pcm.decode(path)
        assert sr == rate and y.shape == x.shape
        np.testing.assert_allclose(y[100:-100], x[100:-100] * .25, atol=2e-4)
    assert json.loads((out / 'stems.json').read_text())['stem_sha256s'] == meta['stem_sha256s']


def test_cosine_overlap_has_no_tail_drift_or_redundant_window():
    calls = []

    def infer(chunk):
        calls.append(chunk.shape)
        return np.full_like(chunk, len(calls) - 1)

    x = np.zeros((18 * 44100 + 1, 2))
    y = v6.overlap_add(x, infer)
    assert y.shape == x.shape and calls == [(441000, 2)] * 3
    for second, offset in [(8, 0), (16, 1)]:
        fade = y[second*44100:(second+2)*44100, 0] - offset
        np.testing.assert_allclose(fade, np.sin(np.linspace(0, np.pi/2, 88200)) ** 2, atol=1e-15)
    assert y[-1, 0] == 2 and y[0, 0] == 0
    calls.clear()
    v6.overlap_add(x[:-1], infer)
    assert len(calls) == 2


@pytest.mark.parametrize('sr,channels,seconds', [(44100, 2, 10.25), (48000, 1, .75), (96000, 2, .75)])
def test_apollo_final_tagged_pcm24_gate_and_sidecar(tmp_path, models, monkeypatch, sr, channels, seconds):
    source = track(tmp_path / '001-candidate.wav', sr, channels, seconds)
    out = tmp_path / 'previews'
    flac = out / '001-candidate.apollo_rescue.flac'
    sidecar = flac.with_suffix('.sidecar.json')
    backend = Backend()
    calls = []
    gate = v6.anti_hallucination

    def inspect_gate(x, y, rate, **kw):
        assert FLAC(flac)['MR_SOURCE_SHA256'] == [sha256_file(source)]
        reopened, delivered_rate = pcm.decode(flac)
        assert delivered_rate == rate == sr and x.shape == y.shape == (round(sr * seconds) + 1, channels)
        np.testing.assert_array_equal(y, reopened)
        np.testing.assert_array_equal(x, pcm.decode(source)[0])
        calls.append(kw)
        return gate(x, y, rate, **kw)

    monkeypatch.setattr(v6, 'anti_hallucination', inspect_gate)
    meta = v6.run_task(APOLLO, source, out, model_dir=models, backend=backend, options={'cutoff_hz': 15000})
    assert calls == [dict(mode='apollo', cutoff_hz=15000)]
    assert len(backend.inputs) == (2 if seconds > 10 else 1)
    if channels == 1:
        chunk = backend.inputs[0][1]
        np.testing.assert_array_equal(chunk[:, 0], chunk[:, 1])
    assert backend.events == ['apollo', 'empty_cache']
    tags = FLAC(flac)
    assert tags.info.bits_per_sample == 24
    model_sha = pins.RUNTIME_MODELS['apollo'].sha256
    for key, value in {'MR_SYNTHESIZED_CODEC_RESCUE': '1', 'IS_GENERATIVE_PREVIEW': '1',
                       'NOT_ORIGINAL_RESTORATION': '1', 'MR_MODEL_SHA256': model_sha,
                       'MR_MODEL_LICENSE': 'CC-BY-SA-4.0', 'MR_SOURCE_SHA256': sha256_file(source),
                       'MR_MODEL_ATTRIBUTION': pins.APOLLO_ATTRIBUTION}.items():
        assert tags[key] == [value]
    record = json.loads(sidecar.read_text())
    assert record['anti_hallucination']['passed'] and not record['anti_hallucination']['skipped_identity']
    assert record['candidate_sha256'] == sha256_file(flac)
    assert record['attribution'] == pins.APOLLO_ATTRIBUTION and record['model_license'] == 'CC-BY-SA-4.0'
    assert record['model_sha256'] == model_sha and record['source_sha256'] == sha256_file(source)
    assert record['preview_kind'] == 'apollo_rescue' and record['resampled_for_apollo'] is (sr != 44100)
    assert record['is_generative_preview'] and record['not_original_restoration'] and record['synthesized_codec_rescue']
    assert meta['preview_sha256'] == {'derivative_flac': sha256_file(flac), 'sidecar_json': sha256_file(sidecar)}


def test_apollo_gate_veto_is_not_a_success(tmp_path, models, source, monkeypatch):
    monkeypatch.setattr(v6, 'anti_hallucination', lambda *a, **kw: {'passed': False})
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='ANTI_HALLUCINATION_FAILED'):
        v6.run_task(APOLLO, source, out, model_dir=models, backend=Backend())
    assert not list(out.glob('*.sidecar.json'))
    assert json.loads((out / 'worker_report.json').read_text())['status'] == 'failed'


class OutOfMemoryError(RuntimeError):
    pass


@pytest.mark.parametrize('where', ['load', 'infer'])
def test_oom_cleanup_and_failure_propagation(tmp_path, source, models, monkeypatch, where):
    backend = Backend()
    monkeypatch.setattr(v6, 'gc', SimpleNamespace(collect=lambda: backend.events.append('gc')))

    def oom(*args, **kwargs):
        raise OutOfMemoryError('private detail')

    backend.load_model = oom if where == 'load' else lambda *a: oom
    out = tmp_path / 'out'
    with pytest.raises(OutOfMemoryError):
        v6.run_task(STEM, source, out, model_dir=models, backend=backend)
    assert backend.events == ['gc', 'empty_cache']
    assert json.loads((out / 'worker_report.json').read_text()) == {
        'status': 'failed', 'task': STEM, 'error': 'OUT_OF_MEMORY'}


@pytest.mark.parametrize('enabled,offline,cap,reservation', [
    (False, False, 8*CU, 4*CU), (True, True, 8*CU, 4*CU), (True, False, 4*CU-1, 4*CU),
    (True, False, 10*CU+1, 4*CU), (True, False, 8*CU, 4*CU-1), (True, False, 8*CU, 9*CU),
    (True, False, 8*CU, True), (True, False, 8*CU, 0), (True, False, 8*CU, 4e6),
])
def test_disabled_before_source_or_transport(tmp_path, enabled, offline, cap, reservation):
    plugin = ColabPlugin(enabled, cap, offline=offline)
    with pytest.raises(PluginDisabled, match='PLUGIN_DISABLED'):
        plugin.run_v6_task(None, 'job', 'one', None, None, task=APOLLO, max_alloc_cu_micro=reservation,
                           runner=pytest.fail, lock_root=tmp_path)


class OfflineCLI:
    """Emulate only the Colab transport. Run the rendered script and real transfer protocol."""

    def __init__(self, root, models, monkeypatch):
        self.root = root
        self.vm = root / 'vm'
        self.models = models
        self.active = self.stuck = False
        self.balance, self.charge = 5., .5
        self.second_balance = None
        self.calls = []
        self.backend = Backend()
        self.provision = OfflineProvision(monkeypatch)
        monkeypatch.setenv('MR_COLAB_AUTH', 'adc')
        monkeypatch.setattr(runner, 'find_colab_bin', lambda *args: 'offline-colab')
        monkeypatch.setattr(runner, 'TRANSFER_BYTES', 8192)
        monkeypatch.setattr(gpu, 'time', SimpleNamespace(monotonic=lambda: 100.))
        monkeypatch.setattr(v6, '_CudaBackend', lambda: self.backend)
        monkeypatch.syspath_prepend(str(self.vm))

    @property
    def pending(self):
        return self.root / 'colab-pending.json'

    def interrupt(self):
        self.active = True
        self.pending.write_text(json.dumps(dict(auth='adc', session='prior', config=str(self.root / 'old.json'))))

    def fetch(self, url, path):
        assert any(entry.url == url for entry in (*pins.RUNTIME_MODELS.values(), *pins.RUNTIME_CONFIGS.values()))
        shutil.copyfile(self.models / path.name, path)

    def execute(self, script):
        tree = ast.parse(script.read_text())
        entry = tree.body.pop()
        namespace = {}
        exec(compile(tree, '<packed worker>', 'exec'), namespace)
        namespace['urlretrieve'] = self.fetch
        namespace['subprocess'] = self.provision
        namespace['TRANSFER_BYTES'] = runner.TRANSFER_BYTES
        namespace['run_worker'].__defaults__ = (self.vm,)
        exec(compile(ast.Module(body=[entry], type_ignores=[]), '<entry>', 'exec'), namespace)

    def __call__(self, cmd, **kwargs):
        verb = cmd[5] if '--config' in cmd else cmd[3]
        self.calls.append(verb)
        if '--config' in cmd and not Path(cmd[2]).parent.is_dir():
            raise FileNotFoundError('CLI requires an existing --config parent')
        assert kwargs['timeout'] > 0
        text = ''
        if verb == 'sessions':
            text = '[active]' if self.active else 'No active sessions'
        elif verb == 'new':
            assert not self.active and cmd[-2:] == ['--gpu', 'T4']
            assert json.loads(self.pending.read_text())['session'] == cmd[7]
            assert self.state.exposure(self.scope, 'CU') == self.calls.count('new') * 4*CU
            if self.vm.exists():
                self.vm = self.root / f"vm-{self.calls.count('new')}"
            self.vm.mkdir()
            self.active = True
        elif verb == 'usage':
            if self.second_balance is not None and self.calls.count('usage') == 2:
                self.balance = self.second_balance
            text = f'Current balance: {self.balance} compute units\nUsage rate: 40/hr\nActive assignments: {int(self.active)}'
        elif verb == 'upload':
            shutil.copyfile(cmd[-2], self.vm / Path(cmd[-1]).name)
        elif verb == 'exec':
            # At 40 CU/hour: 4 CU * 90 s/CU - 120 s teardown. An 8 CU
            # deadline would have admitted the full 300 s exec timeout.
            assert kwargs['timeout'] == 240
            self.execute(Path(cmd[cmd.index('-f') + 1]))
        elif verb == 'download':
            shutil.copyfile(self.vm / Path(cmd[-2]).relative_to('/content'), cmd[-1])
        elif verb == 'stop':
            assert cmd[-2] == '-s'
            if cmd[-1] != 'prior' and self.active:
                self.balance -= self.charge
            self.active = self.stuck
        else:
            pytest.fail(f'unexpected CLI verb {verb}')
        return SimpleNamespace(stdout=text, stderr='', returncode=0)

    def run(self, state, source, *, scope='job', key='one', task=APOLLO, maximum=4*CU, output=None):
        self.state, self.scope = state, scope
        return gpu.run_v6_task(state, scope, key, source, output or self.root / 'out', task=task,
                               job_cu_cap_micro=8*CU, max_alloc_cu_micro=maximum,
                               runner=self, lock_root=self.root)


@pytest.fixture
def cli(tmp_path, models, monkeypatch):
    return OfflineCLI(tmp_path, models, monkeypatch)


@pytest.mark.parametrize('task', [STEM, APOLLO])
def test_packed_e2e_partial_deadline_cumulative_cap_recovery_and_replay(tmp_path, source, cli, task):
    cli.interrupt()
    with State(tmp_path / 'state') as state:
        report = cli.run(state, source, task=task)
        assert cli.calls[:3] == ['sessions', 'stop', 'sessions']
        assert cli.calls[-3:] == ['stop', 'sessions', 'usage']
        assert cli.calls.count('new') == cli.calls.count('exec') == 1
        checkouts = [cmd for cmd in cli.provision.commands if 'checkout' in cmd]
        if task == APOLLO:
            assert len(checkouts) == 1 and checkouts[0][-3:] == [pins.RUNTIME_CONFIGS['apollo'].url.split('/')[-3],
                                                               '--', 'look2hear']
        else:
            assert not checkouts
            assert cli.provision.installed['demucs'] == '4.0.1'
            assert any(cmd[-2:] == ['rev-parse', 'HEAD'] for cmd in cli.provision.commands)
        assert cli.calls.count('upload') > 2 and cli.calls.count('download') > len(report['files']) + 1
        assert not cli.pending.exists() and not cli.active
        assert report['status'] == 'gpu' and report['cu_micro'] == 500000
        assert report['session_stopped'] and report['rate_cu_per_hour'] == 40.
        assert state.spent('job', 'CU') == 500000 and state.exposure('job', 'CU') == 4*CU
        manifest = json.loads((tmp_path / 'out/manifest.json').read_text())
        assert manifest['cu_before'] == 5 and manifest['cu_after'] == 4.5  # balance below job cap
        assert set(report['files']) == set(v6.artifact_names(task, source))
        assert {row['name'] for row in manifest['outputs']} == set(report['files']) | {'worker_report.json'}
        for name, sha in report['files'].items():
            assert sha256_file(tmp_path / 'out' / name) == sha
        calls = cli.calls.copy()
        assert cli.run(state, source, task=task) == report
        with pytest.raises(BudgetExceeded):
            cli.run(state, source, key='two', task=task, maximum=5*CU)
        # Settling a cheap first request must not recycle its unused authorization.
        assert state.exposure('job', 'CU') == 4*CU and cli.calls == calls
        name = 'other.flac' if task == STEM else '001.apollo_rescue.sidecar.json'
        (tmp_path / 'out' / name).write_bytes(b'changed')
        with pytest.raises(ValueError, match='HASH_MISMATCH'):
            cli.run(state, source, task=task)
        assert cli.calls == calls


def test_second_allocation_can_exactly_fill_job_cap(tmp_path, source, cli):
    with State(tmp_path / 'state') as state:
        cli.run(state, source, task=STEM)
        result = cli.run(state, source, key='two', output=tmp_path / 'preview')
        assert result['colab_metadata']['preview_kind'] == 'apollo_rescue'
        assert state.exposure('job', 'CU') == 8*CU and state.spent('job', 'CU') == CU
        assert cli.calls.count('new') == cli.calls.count('stop') == 2
        with pytest.raises(BudgetExceeded):
            cli.run(state, source, key='three')
        assert cli.calls.count('new') == 2


def test_atomic_reservation_rechecks_cap_after_balance_probe(tmp_path, source, cli, monkeypatch):
    with State(tmp_path / 'state') as state:
        def concurrent_reservation(**kwargs):
            state.reserve('job', 'CU', 'interleaved', 5*CU, 8*CU)
            return 5.

        monkeypatch.setattr(runner, 'query_compute_units', concurrent_reservation)
        with pytest.raises(BudgetExceeded, match='exceeds limit'):
            cli.run(state, source)
        assert state.exposure('job', 'CU') == 5*CU and 'new' not in cli.calls
        assert not cli.pending.exists() and 'stop' not in cli.calls


def test_legacy_cli_cannot_bypass_v6_ledger(tmp_path, source, cli):
    config = runner.ColabJobConfig(source, tmp_path / 'out', task=APOLLO, gpu='T4', min_cu=4.)
    with pytest.raises(runner.ColabError, match='reserved run_v6_task'):
        runner.run_colab_job(config, runner=cli)
    assert not cli.calls


def test_low_partial_balance_does_not_reserve(tmp_path, source, cli):
    cli.balance = 3.99
    with State(tmp_path / 'state') as state:
        with pytest.raises(runner.ColabError, match='low_balance'):
            cli.run(state, source)
        assert not state.exposure('job', 'CU') and 'new' not in cli.calls


@pytest.mark.parametrize('fault', ['pack', 'second_balance', 'marker'])
def test_known_preallocation_failure_retains_zero_and_same_request_can_retry(tmp_path, source, cli, monkeypatch, fault):
    with State(tmp_path / 'state') as state:
        with monkeypatch.context() as patch:
            if fault == 'pack':
                def reject(*args, **kwargs):
                    raise OSError('local packing refused')
                patch.setattr(runner, '_pack_album', reject)
            elif fault == 'marker':
                sync = gpu.sync_dir

                def reject_marker(path):
                    if cli.pending.exists():
                        raise OSError('cannot sync pending marker')
                    sync(path)

                patch.setattr(gpu, 'sync_dir', reject_marker)
            else:
                cli.second_balance = 3.99
            with pytest.raises(runner.ColabError, match=r'NOT_ALLOCATED \(0 CU\)'):
                cli.run(state, source)
        assert cli.calls.count('usage') == (1 if fault == 'pack' else 2)
        assert 'new' not in cli.calls and 'stop' not in cli.calls and not cli.pending.exists()
        assert state.spent('job', 'CU') == state.exposure('job', 'CU') == 0
        assert not state.answers('job', 'CU')
        assert not list(tmp_path.glob('mr-colab-state-*'))
        cli.balance = 5.
        assert cli.run(state, source)['status'] == 'gpu'
        assert cli.calls.count('new') == 1 and state.exposure('job', 'CU') == 4*CU


@pytest.mark.parametrize('key', ['derivative_flac', 'sidecar_json'])
def test_host_rejects_tampered_preview_digest_after_confirmed_teardown(tmp_path, source, cli, key):
    execute = cli.execute

    def tamper(script):
        execute(script)
        path = cli.vm / 'mr_out/worker_report.json'
        report = json.loads(path.read_text())
        report['preview_sha256'][key] = '0' * 64
        path.write_text(json.dumps(report))

    cli.execute = tamper
    with State(tmp_path / 'state') as state:
        with pytest.raises(runner.ColabError, match='preview_sha256 mismatch'):
            cli.run(state, source)
        assert cli.calls[-3:] == ['stop', 'sessions', 'usage']
        assert not cli.pending.exists() and not list(tmp_path.glob('mr-colab-state-*'))
        assert state.spent('job', 'CU') == state.exposure('job', 'CU') == 4*CU


@pytest.mark.parametrize('charge,stuck', [(0., False), (4.25, False), (.5, True)])
def test_uncertain_charge_or_shutdown_keeps_full_reservation_and_blocks(tmp_path, source, cli, charge, stuck):
    cli.charge, cli.stuck = charge, stuck
    with State(tmp_path / 'state') as state:
        with pytest.raises(TeardownError if stuck else BudgetExceeded):
            cli.run(state, source)
        assert cli.pending.exists() is stuck
        assert state.spent('job', 'CU') == state.exposure('job', 'CU') == 4*CU
        cli.stuck = False
        with pytest.raises(BudgetExceeded, match='unresolved'):
            cli.run(state, source, key='two')
        assert not cli.pending.exists() and cli.calls.count('new') == 1
        assert state.exposure('job', 'CU') == 4*CU


def test_failed_v6_report_surfaces_worker_code_before_artifact_validation(tmp_path, source, cli):
    execute = cli.execute

    def reject(*args, **kwargs):
        raise pickle.UnpicklingError('Unsupported global')

    def completed_cell(script):
        # A completed CLI transport can still carry a failed notebook report.
        with pytest.raises(pins.UnsafeCheckpointFormat):
            execute(script)

    cli.backend.load_weights = reject
    cli.execute = completed_cell
    with State(tmp_path / 'state') as state:
        with pytest.raises(runner.ColabError, match='^v6 worker failed: UNSAFE_CHECKPOINT_FORMAT$'):
            cli.run(state, source)
        assert cli.calls.count('download') == 1
        assert cli.calls[-2:] == ['stop', 'sessions'] and not cli.pending.exists()
        assert state.answers('job', 'CU')['one']['status'] == 'failed'


def test_worker_oom_propagates_to_teardown_and_failed_ledger(tmp_path, source, cli):
    def oom(*args):
        raise OutOfMemoryError('failure')

    cli.backend.load_model = oom
    with State(tmp_path / 'state') as state:
        with pytest.raises(OutOfMemoryError):
            cli.run(state, source)
        failure = json.loads((cli.vm / 'mr_out/worker_report.json').read_text())
        assert failure['status'] == 'failed' and failure['error'] == 'OUT_OF_MEMORY'
        assert not cli.active and not cli.pending.exists() and 'stop' in cli.calls
        assert cli.calls[-2:] == ['stop', 'sessions'] and not list(tmp_path.glob('mr-colab-state-*'))
        assert state.spent('job', 'CU') == 4*CU and state.answers('job', 'CU')['one']['status'] == 'failed'
        with pytest.raises(BudgetExceeded, match='unresolved'):
            cli.run(state, source, key='retry')
        assert cli.calls.count('new') == 1 and state.exposure('job', 'CU') == 4*CU


def test_recovery_even_when_disabled_and_crash_reservation_is_not_recycled(tmp_path, source, cli):
    cli.interrupt()
    with State(tmp_path / 'state') as state:
        state.reserve('job', 'CU', 'crashed', 4*CU, 8*CU)
        with pytest.raises(PluginDisabled):
            gpu.run_v6_task(state, 'job', 'invalid', source, tmp_path / 'out', task=APOLLO,
                            job_cu_cap_micro=0, max_alloc_cu_micro=4*CU, runner=cli, lock_root=tmp_path)
        assert not cli.pending.exists() and cli.calls == ['sessions', 'stop', 'sessions']
        with pytest.raises(BudgetExceeded, match='unresolved'):
            cli.run(state, source)
        assert 'new' not in cli.calls


def test_duplicate_content_cannot_replay_another_track_id(tmp_path, source, cli):
    other = tmp_path / 'duplicate' / source.name
    other.parent.mkdir()
    shutil.copyfile(source, other)
    tracks = [dict(track_id=ident, path=str(path), sha256=sha256_file(path), codec='pcm_s16le',
                   sr=44100, channels=2, bits=16, duration_s=.5)
              for ident, path in [('first', source), ('second', other)]]
    assert tracks[0]['sha256'] == tracks[1]['sha256']
    with ToolState(tmp_path / 'state') as state:
        row = state.seal(album_name='fixture', input_roots=[str(tmp_path)], dest_local=str(tmp_path / 'dest'),
                         offline=False, drive=False, phone_serial=None, usd_cap_micro=0,
                         allow_clean_trim=False, require_metadata=False, enable_colab=True,
                         cu_cap_micro=8*CU, backend='python', tracks=tracks)
        job = state.load(row['job_id'])
        options = dict(scope=job.job_id, output=job.output('previews'))
        receipt = cli.run(state, source, **options)
        assert cli.run(state, source, **options) == receipt
        with pytest.raises(ValueError, match='CU request binding mismatch'):
            cli.run(state, other, **options)
        assert cli.calls.count('new') == 1


def test_sealed_authority_and_stem_sandbox(tmp_path, source, cli):
    with ToolState(tmp_path / 'state') as state:
        def seal(offline, enable_colab, cap=8*CU):
            row = state.seal(album_name='fixture', input_roots=[str(tmp_path)], dest_local=str(tmp_path / 'dest'),
                             offline=offline, drive=False, phone_serial=None, usd_cap_micro=0,
                             allow_clean_trim=False, require_metadata=False, enable_colab=enable_colab,
                             cu_cap_micro=cap, backend='python', tracks=[dict(track_id='001', path=str(source),
                             sha256=sha256_file(source), codec='pcm_s16le', sr=44100, channels=2, bits=16,
                             duration_s=.5)])
            return state.load(row['job_id'])

        for job in (seal(True, True), seal(False, False), seal(False, True, 4*CU)):
            with pytest.raises(PluginDisabled):
                cli.run(state, source, scope=job.job_id)
        job = seal(False, True)
        folder = job.output('stems')
        folder.symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ToolError) as caught:
            cli.run(state, source, task=STEM, scope=job.job_id, output=folder / '001')
        assert caught.value.code == 'PATH_FORBIDDEN' and not cli.calls
        folder.unlink()
        cli.run(state, source, task=STEM, scope=job.job_id, output=folder / '001')
        (folder / '001/bass.flac').write_bytes(b'changed')
        with pytest.raises(ToolError) as caught:
            cli.run(state, source, task=STEM, scope=job.job_id, output=folder / '001')
        assert caught.value.code == 'HASH_MISMATCH' and cli.calls.count('new') == 1
