"""Single-track v6 GPU worker. Only the verified execution path imports torch.

The transport supplies a private model directory and, on the VM only, fetch
and runtime preparation hooks. Paths, loaders and URLs are not task options.
Backends consume verified CPU state dictionaries, never checkpoint filenames.
"""
from __future__ import annotations

from fractions import Fraction
import gc
import json
import math
from pathlib import Path
import traceback

import numpy as np

from rnext import features
from rnext.cloud import model_manifest as pins
from rnext.cloud.metrics import sha256_file
from rnext.dsp.anti_hallucination import anti_hallucination
from rnext.dsp.stems import (STEM_ORDER as STEMS, finalize_delivery, from_stereo, resample_audio,
                             roundtrip_align, to_stereo)

MAX_TRACK_SECONDS = 1200
MODEL_SR = 44100
CHUNK_SECONDS = 10
OVERLAP_SECONDS = 2
DEMUCS_OPTIONS = dict(segment=7.8, overlap=0.25, shifts=1)
MODES = {
    'roformer_htdemucs': ('bs_roformer', 'htdemucs_ft_drums', 'htdemucs_ft_bass', 'htdemucs_ft_other'),
    'htdemucs_only': ('htdemucs',),
}


def _duration(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('invalid track duration_s')
    if seconds > MAX_TRACK_SECONDS:
        raise ValueError('TRACK_TOO_LONG')


def validate_options(task, options):
    """Normalize the closed set of controls; a duration hint never replaces probing."""
    if options is not None and not isinstance(options, dict):
        raise ValueError('v6 extra_options must be a mapping')
    values = dict(options or {})
    if 'duration_s' in values:
        _duration(values['duration_s'])
    allowed = {'duration_s'}
    if task == 'v6_stem_separate':
        allowed.add('mode')
        mode = values.setdefault('mode', 'roformer_htdemucs')
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError('invalid stem mode')
    elif task == 'v6_apollo_rescue':
        allowed.add('cutoff_hz')
        cutoff = values.get('cutoff_hz')
        if cutoff is not None and (type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff <= 100):
            raise ValueError('invalid cutoff_hz')
    else:
        raise ValueError('unsupported v6 task')
    if values.keys() - allowed:
        raise ValueError('unknown v6 extra_options')
    return values


def validate_track_name(name):
    """Check the flat archive name; lossy inputs require separate PCM staging."""
    if not isinstance(name, str) or Path(name).name != name or '\\' in name or '\x00' in name:
        raise ValueError('invalid v6 track filename')
    if Path(name).suffix.lower() not in ('.wav', '.flac', '.aiff'):
        raise ValueError('unsupported v6 audio extension; stage lossless PCM first')


def validate_source(source: Path):
    """Reject non-staging formats and oversize tracks before reserving a VM."""
    validate_track_name(source.name)
    if '..' in source.parts or any(p.is_symlink() for p in (source, *source.parents)):
        raise ValueError('PATH_FORBIDDEN')
    if not source.is_file():
        raise ValueError('expected one regular input track')
    info = features.ffprobe_audio(str(source))
    _duration(info['dur'])
    if info['ch'] not in (1, 2) or info['sr'] < 4000:
        raise ValueError('invalid native audio format')


def artifact_names(task, source):
    """Return the fixed transfer allowlist, independent of the remote report."""
    if task == 'v6_stem_separate':
        return (*(f'{name}.flac' for name in STEMS), 'stems.json')
    if task == 'v6_apollo_rescue':
        base = Path(source).stem + '.apollo_rescue'
        return base + '.flac', base + '.sidecar.json'
    raise ValueError('unsupported v6 task')


def required_models(task, options):
    """Check the whole pipeline's permissions before any download or allocation."""
    roles = ('apollo',) if task == 'v6_apollo_rescue' else MODES[options['mode']]
    entries = {}
    for role in roles:
        weight = pins.RUNTIME_MODELS[role]
        for entry in (weight, pins.RUNTIME_CONFIGS[weight.config_role]):
            pins.check_license_policy(entry)
            entries[entry.filename] = entry
    return roles, entries


def _verified_paths(roles, entries, directory, fetch):
    paths = {name: directory / name for name in entries}
    if fetch is not None:
        if '..' in directory.parts or any(p.is_symlink() for p in (directory, *directory.parents)):
            raise ValueError('PATH_FORBIDDEN')
        directory.mkdir(exist_ok=True)
        for name, entry in entries.items():
            if not paths[name].exists() and not paths[name].is_symlink():
                fetch(entry.url, paths[name])
    # A corrupt last FT shard must prevent even the first YAML parser call.
    for role in roles:
        pins.verify_all_required(paths, role)
    return paths


def _htdemucs_kwargs(metadata):
    """Decode the author's JSON constructor arguments, never a class name."""
    def decode(obj):
        if obj.get('_type') == 'fraction':
            return Fraction(obj['numerator'], obj['denominator'])
        return obj

    return json.loads(metadata['kwargs'], object_hook=decode)


class _CudaBackend:
    """VM model classes must be provisioned locally; no pretrained/Hub loaders."""

    def __init__(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('v6 requires CUDA')
        self.torch = torch
        self.gpu_name = torch.cuda.get_device_name(0)
        self.torch_version = torch.__version__
        self.load_weights = torch.load

    def empty_cache(self):
        self.torch.cuda.empty_cache()

    def load_model(self, role, config, weights):
        torch = self.torch
        if role == 'apollo':
            from look2hear.models import Apollo
            # The pinned YAML also has a Hydra _target_; never resolve it or
            # use the checkpoint's model_args to select a class or parameters.
            model = Apollo(**{key: config['model'][key] for key in ('sr', 'win', 'feature_dim', 'layer')})
            weights = weights['state_dict']
        elif role in ('bs_roformer', 'mel_band_roformer'):
            from models import bs_roformer
            cls = bs_roformer.BSRoformer if role == 'bs_roformer' else bs_roformer.MelBandRoformer
            model = cls(**config['model'])
            weights = weights.get('state_dict', weights)
        elif role.startswith('htdemucs'):
            from demucs.htdemucs import HTDemucs
            model = HTDemucs(**_htdemucs_kwargs(config))
        else:
            raise ValueError('unsupported model role')
        model.load_state_dict(weights, strict=True)
        model.eval().to('cuda')

        @torch.inference_mode()
        def infer(stereo, **options):
            x = torch.from_numpy(np.ascontiguousarray(stereo.T, dtype=np.float32))
            if role.startswith('htdemucs'):
                from demucs.apply import apply_model
                # Keep the full mix and stitched estimates on CPU. apply_model
                # transfers only one segment to CUDA at a time.
                mono = x.mean(0)
                mean, scale = mono.mean(), mono.std(unbiased=False).clamp_min(1e-8)
                y = apply_model(model, ((x - mean) / scale)[None], device='cuda', split=True, **options)[0]
                return {name: (stem * scale + mean).cpu().numpy().T
                        for name, stem in zip(model.sources, y)
                        if role == 'htdemucs' or role == 'htdemucs_ft_' + name}
            y = model(x[None].to('cuda'))
            # The single-stem RoFormers drop the stem axis, matching Apollo's (B, 2, T).
            if y.shape != (1, *x.shape):
                raise ValueError('unexpected model channels or frame count')
            return y[0].cpu().numpy().T

        return infer


def _native(estimate, model_shape, sr, shape):
    if estimate.shape != model_shape:
        raise ValueError('invalid model estimate')
    y = from_stereo(np.asarray(estimate, dtype=np.float64), shape[1])
    return roundtrip_align(resample_audio(y, MODEL_SR, sr), shape[0])


def overlap_add(stereo, infer):
    """One 10 s stereo window per call (batch size 1); complementary cosine fades."""
    size, overlap = CHUNK_SECONDS * MODEL_SR, OVERLAP_SECONDS * MODEL_SR
    fade = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap)))[:, None]
    out = np.empty_like(stereo, dtype=np.float64)
    for start in range(0, len(stereo), size - overlap):
        end = min(start + size, len(stereo))
        chunk = stereo[start:end]
        if len(chunk) < size:
            chunk = np.pad(chunk, ((0, size - len(chunk)), (0, 0)))
        y = np.asarray(infer(chunk), dtype=np.float64)
        if y.shape != chunk.shape or not np.isfinite(y).all():
            raise ValueError('invalid chunk estimate')
        if start:
            out[start:start+overlap] *= 1 - fade
            out[start:start+overlap] += y[:overlap] * fade
            out[start+overlap:end] = y[overlap:end-start]
        else:
            out[:end] = y[:end]
        if end == len(stereo):
            break
    return out


def _stage(role, x, sr, paths, backend):
    weight = pins.RUNTIME_MODELS[role]
    stereo = to_stereo(resample_audio(x, sr, MODEL_SR))
    model = None
    try:
        if weight.filename.endswith('.safetensors'):
            # The paired YAML is preflighted with the whole pipeline. For the
            # individual HTDemucs shard, constructor kwargs live in its header.
            weights, config = pins.safe_load_safetensors(paths[weight.filename], weight)
        else:
            yaml = pins.RUNTIME_CONFIGS[weight.config_role]
            config = pins.safe_load_yaml(paths[yaml.filename], yaml)
            weights = pins.safe_load_torch(paths[weight.filename], weight, loader=backend.load_weights)
        model = backend.load_model(role, config, weights)
        del weights
        if role.startswith('htdemucs'):
            result = model(stereo, **DEMUCS_OPTIONS)
            names = STEMS if role == 'htdemucs' else (role.removeprefix('htdemucs_ft_'),)
            return {name: result[name] for name in names}, stereo.shape
        name = 'apollo' if role == 'apollo' else 'vocals'
        return {name: overlap_add(stereo, model)}, stereo.shape
    except Exception as exc:
        # An inference traceback otherwise keeps the failing frame's model and
        # CUDA tensors alive through both collection and empty_cache().
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        del model
        gc.collect()
        backend.empty_cache()


def _write_json(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')


def _separate(x, sr, output, roles, paths, backend, metadata):
    from rnext.album.pcm import decode, write_flac24

    residual = x.copy()
    mix = x
    files, hashes, scales = {}, {}, {}
    pcm24_ceiling = 1.0 - 2.0 / 8388608.0
    for role in roles:
        estimates, shape = _stage(role, mix, sr, paths, backend)
        for name in tuple(estimates):
            stem = _native(estimates.pop(name), shape, sr, x.shape)
            if name == 'vocals' and role != 'htdemucs':
                mix = x - stem  # subtract on the native grid, before PCM24 quantization
            peak = float(np.max(np.abs(stem))) if stem.size else 0.0
            scale = min(1.0, pcm24_ceiling / peak) if peak >= pcm24_ceiling else 1.0
            if scale < 1.0:
                stem = stem * scale
            target = output / f'{name}.flac'
            write_flac24(target, stem, sr)
            delivered, rate = decode(target)
            if rate != sr or delivered.shape != x.shape:
                raise ValueError('misaligned delivered stem')
            # Residual accounts for the exact delivered stem on the native grid
            # (undoing any peak-headroom scale so the dry residual stays faithful).
            residual -= delivered / scale if scale < 1.0 else delivered
            files[name] = target.name
            hashes[name] = sha256_file(target)
            scales[name] = scale
            del stem, delivered
    rms = math.sqrt(np.einsum('ij,ij->', residual, residual) / residual.size)
    metadata.update(stem_files=files, stem_sha256s=hashes, stem_scales=scales,
                    residual_rms_db=20 * math.log10(max(rms, 1e-12)))
    _write_json(output / 'stems.json', metadata)


def apollo_tags(source_hash):
    """Return the required single-value Vorbis comments for this source and pin."""
    weight = pins.RUNTIME_MODELS['apollo']
    return dict(MR_SYNTHESIZED_CODEC_RESCUE='1', IS_GENERATIVE_PREVIEW='1', NOT_ORIGINAL_RESTORATION='1',
                MR_MODEL_SHA256=weight.sha256, MR_MODEL_LICENSE=weight.weights_license.upper(),
                MR_SOURCE_SHA256=source_hash, MR_MODEL_ATTRIBUTION=pins.APOLLO_ATTRIBUTION)


def _apollo(x, sr, output, names, paths, backend, metadata, cutoff):
    from mutagen.flac import FLAC
    from rnext.album.pcm import decode, write_flac24

    estimates, shape = _stage('apollo', x, sr, paths, backend)
    target, sidecar = (output / name for name in names)
    raw_apollo = _native(estimates['apollo'], shape, sr, x.shape)
    del estimates
    # Hot brickwalled MP3s (and Apollo transient reconstruction) commonly exceed
    # 0 dBFS. Apply one uniform headroom trim to -1.06 dBTP before PCM24 FLAC.
    trimmed, output_gain_db = finalize_delivery(x, raw_apollo, sr, False)
    del raw_apollo
    write_flac24(target, trimmed, sr)
    del trimmed
    required = apollo_tags(metadata['source_sha256'])
    tags = FLAC(target)
    for key, value in required.items():
        tags[key] = value
    tags.save()
    delivered, rate = decode(target)
    if rate != sr:
        raise ValueError('sample rate mismatch')
    gate = anti_hallucination(x, delivered, sr, mode='apollo', cutoff_hz=cutoff)
    if gate['passed'] is not True:
        raise ValueError('ANTI_HALLUCINATION_FAILED')
    digest = sha256_file(target)
    metadata.update(preview_kind='apollo_rescue', is_generative_preview=True, not_original_restoration=True,
                    synthesized_codec_rescue=True, resampled_for_apollo=sr != MODEL_SR,
                    output_gain_db=float(output_gain_db),
                    model_sha256=required['MR_MODEL_SHA256'], model_license=required['MR_MODEL_LICENSE'],
                    attribution=pins.APOLLO_ATTRIBUTION,
                    anti_hallucination=gate, candidate_sha256=digest,
                    preview_artifacts=dict(derivative_flac=target.name, sidecar_json=sidecar.name))
    _write_json(sidecar, metadata)
    metadata['preview_sha256'] = dict(derivative_flac=digest, sidecar_json=sha256_file(sidecar))


def run_task(task, source, output, *, model_dir, options=None, backend=None, fetch=None, prepare=None):
    """Run one staged track and return metadata plus a hash/size for every output."""
    source, output = Path(source), Path(output)
    if '..' in output.parts or any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError('PATH_FORBIDDEN')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'worker_report.json').exists() or (output / 'worker_report.json').is_symlink():
        raise FileExistsError('refusing to replace v6 worker report')
    try:
        opts = validate_options(task, options)
        validate_source(source)
        names = artifact_names(task, source)
        if any((output / n).exists() or (output / n).is_symlink() for n in names):
            raise FileExistsError('refusing to replace v6 output')
        roles, entries = required_models(task, opts)
        paths = _verified_paths(roles, entries, Path(model_dir), fetch)
        if prepare is not None:
            prepare(roles)
        from rnext.album.pcm import decode
        x, sr = decode(source)
        _duration(len(x) / sr)
        x = x.astype(np.float64, copy=False)
        if backend is None:
            backend = _CudaBackend()
        meta = dict(source_sha256=sha256_file(source), model_manifest_ids=list(roles),
                    model_pins={name: entry.sha256 for name, entry in entries.items()},
                    sample_rate=sr, num_frames=len(x), channels=x.shape[1])
        if task == 'v6_stem_separate':
            meta['mode'] = opts['mode']
            _separate(x, sr, output, roles, paths, backend, meta)
        else:
            _apollo(x, sr, output, names, paths, backend, meta, opts.get('cutoff_hz'))
        artifacts = {n: dict(sha256=sha256_file(output / n), bytes=(output / n).stat().st_size) for n in names}
        return dict(meta, input_sha256=meta['source_sha256'], artifacts=artifacts,
                    gpu_name=backend.gpu_name, torch_version=backend.torch_version)
    except Exception as exc:
        # A caught OOM must still exit the CLI with a non-zero status. Never send
        # arbitrary exception text (paths, URL parameters) back in a receipt.
        code = type(exc).__name__
        if code == 'OutOfMemoryError':
            code = 'OUT_OF_MEMORY'
        elif str(exc) in (
            'TRACK_TOO_LONG', 'MODEL_HASH_MISMATCH', 'LICENSE_UNAPPROVED',
            'UNSAFE_CHECKPOINT_FORMAT', 'ANTI_HALLUCINATION_FAILED',
            'invalid chunk estimate', 'unexpected model channels or frame count',
            'invalid model estimate', 'misaligned delivered stem', 'sample rate mismatch',
            'invalid native audio format', 'unsupported model role',
            'invalid PCM24 delivery levels',
        ):
            code = str(exc)
        _write_json(output / 'worker_report.json', dict(status='failed', task=task, error=code))
        raise
