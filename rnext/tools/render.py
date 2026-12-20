"""Native-rate excerpt and candidate production. All writes precede any listening decision."""
from __future__ import annotations

import os
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory
import time
import wave

import numpy as np

from rnext.album.pcm import decode, write_flac24
from rnext.cloud.metrics import sha256_file
from rnext.dsp import mastering, multiband_expand, rust_backend
from rnext.dsp.album_profiler import integrated_lufs
from rnext.dsp.de_dc import remove_dc
from rnext.dsp.hf_preview import hf_preview
from rnext.tools import diagnosis
from rnext.tools.manifest import Job, ToolError, Track


def _directory(job: Job, name: str) -> Path:
    target = job.output(name)
    target.mkdir(exist_ok=True, mode=0o700)
    return target


def excerpt(job: Job, track: Track, start: int, end: int) -> dict:
    """Write a lossless integer WAV from a half-open sample interval and verify it."""
    if not 5 * track.sr <= end - start <= 30 * track.sr or start < 0:
        raise ToolError('INVALID_ARGUMENT', 'excerpt must be 5 to 30 seconds')
    x, sr = decode(track.path)
    if end > len(x) or sr != track.sr:
        raise ToolError('INVALID_ARGUMENT', 'excerpt exceeds track bounds')
    job.verify(track.path, track.sha256)
    clip = x[start:end]
    excerpt_id = secrets.token_hex(16)
    path = job.output('excerpts', excerpt_id + '.wav')
    width = 2 if track.bits <= 16 else 3
    if width == 2:
        raw = np.rint(clip * 32768.).astype('<i2').tobytes()
    else:
        words = np.rint(clip * 8388608.).astype('<i4')
        raw = words.view('u1').reshape(-1, 4)[:, :3].tobytes()
    with TemporaryDirectory(dir=_directory(job, 'excerpts')) as tmp:
        stage = Path(tmp) / path.name
        with stage.open('xb') as file, wave.open(file, 'wb') as out:
            out.setparams((track.channels, width, sr, len(clip), 'NONE', 'not compressed'))
            out.writeframes(raw)
        actual, rate = decode(stage)
        if rate != sr or not np.array_equal(clip, actual):
            raise ToolError('PCM_MISMATCH', 'excerpt is not lossless')
        os.link(stage, path)
    return {'track_id': track.track_id, 'excerpt_id': excerpt_id, 'path': str(path),
            'sha256': sha256_file(path), 'sr': sr, 'channels': track.channels,
            'start_sample': start, 'end_sample': end, 'duration_s': len(clip) / sr}


def _chain(x, sr, bits, steps, meta: dict | None = None):
    y = x
    level_match_db = 0.
    for step in steps:
        name, params = step['tool'], step['params']
        if name == 'de_dc':
            y, _ = remove_dc(y, sr, **params)
        elif name == 'declip':
            if params['backend'] == 'python' and params['schedule'] != 'v4_default':
                raise ToolError('INVALID_ARGUMENT', 'Python reference declip requires schedule=v4_default')
            before = y
            with rust_backend.use_backend(params['backend'], schedule=params['schedule']):
                mask, _ = diagnosis.clip_mask(y, sr, bits)
                y, _ = mastering.multiscale_declip(y, sr, mask, **params)
            if mask.any():
                # Match v4 quality.tune(): remove only excess energy added by
                # recovered peaks during this declip step, never mask later edits.
                src_level = integrated_lufs(before, sr)
                dst_level = integrated_lufs(y, sr)
                if src_level is not None and dst_level is not None:
                    comp = min(0., src_level - dst_level)
                    if comp < -6.:
                        raise ToolError('SAFETY_RAIL_FAILED', 'excessive_level_change')
                    if comp < -.04:
                        y = y * 10**(comp / 20)
                        level_match_db += float(comp)
        elif name == 'transient_expand':
            native, _ = rust_backend.selected()
            expand = multiband_expand.expand if native is None else native.transient_expand
            if params['strength'] > 0:
                y = expand(x, np.ascontiguousarray(y), sr, **params)
        elif name != 'identity':
            raise ToolError('INVALID_ARGUMENT', 'preview cannot be part of a master chain')
    if meta is not None:
        meta['repair_level_match_db'] = level_match_db
    return y


def _measure(target, x, sr):
    actual, rate = decode(target)
    if rate != sr or actual.shape != x.shape:
        raise ToolError('PCM_MISMATCH', 'candidate dimensions changed')
    return bool(np.array_equal(x, actual)), diagnosis.metrics(x, actual.astype(np.float64), sr)


def render(job: Job, track: Track, source: dict, steps: list[dict]) -> dict:
    """Produce one pinned trial, or an explicit no-file HF bypass."""
    start = time.monotonic()
    candidate_id = secrets.token_hex(16)
    path = Path(source['path'])
    pcm, sr = decode(path)
    x = np.ascontiguousarray(pcm, dtype=np.float64)
    del pcm
    tools = [s['tool'] for s in steps]
    extra = {}
    gain = 0.
    level_match_db = 0.
    if 'hf_preview' in tools:
        if len(steps) != 1:
            raise ToolError('INVALID_ARGUMENT', 'hf_preview must be the only step')
        directory = job.output('previews')
        preview = hf_preview(path, directory, stem=track.track_id + '-' + candidate_id,
                             case_id=candidate_id, **steps[0]['params'])
        if preview['source_sha256'] != source['sha256']:
            raise ToolError('HASH_MISMATCH', 'preview source changed')
        extra = {k: preview[k] for k in ('synthesized_hf_band', 'is_generative_preview',
                                        'not_original_restoration', 'bypassed', 'reason')}
        extra['preview_artifacts'] = {k: str(job.output('previews', name)) for k, name in preview['files'].items()}
        if preview['bypassed']:
            return {**extra, 'candidate_id': None, 'path': None, 'sha256': None, 'no_op': True,
                    'metrics': diagnosis.metrics(x, x, sr), 'wall_s': time.monotonic() - start}
        target = Path(extra['preview_artifacts']['derivative_flac'])
        extra['preview_sha256'] = {k: sha256_file(Path(v)) for k, v in extra['preview_artifacts'].items()}
        no_op, metrics = _measure(target, x, sr)
    else:
        for step in steps:
            if step['tool'] == 'declip':
                step['params'].setdefault('backend', job.backend)
        chain_meta = {}
        try:
            y = _chain(x, sr, track.bits, steps, chain_meta)
        except TypeError:
            y = _chain(x, sr, track.bits, steps)
        level_match_db = float(chain_meta.get('repair_level_match_db', 0.))
        identical = np.array_equal(x, y)
        target = job.output('candidates', candidate_id + (path.suffix if identical else '.flac'))
        # Never leave a rejected proposal at a candidate path, even on encoder failure.
        with TemporaryDirectory(dir=_directory(job, 'candidates')) as tmp:
            stage = Path(tmp) / target.name
            if identical:
                # Copy container bytes and tags too, without a writable alias to the source.
                with path.open('rb') as src, stage.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
            else:
                gain = min(0., mastering.DELIVERY_TARGET - diagnosis.peak_dbfs(y, sr))
                write_flac24(stage, y * 10**(gain / 20), sr)
            del y
            no_op, metrics = _measure(stage, x, sr)
            if 'transient_expand' in tools and metrics['spectral_drift_db'] > multiband_expand.ANCHOR_DB:
                raise ToolError('SAFETY_RAIL_FAILED', 'spectral anchor drift exceeds 0.8 dB')
            job.verify(str(path), source['sha256'], scratch='excerpt_id' in source)
            os.link(stage, target)
    return {'candidate_id': candidate_id, 'track_id': track.track_id, 'steps': steps,
            'scope': 'excerpt' if 'excerpt_id' in source else 'full', 'excerpt_id': source.get('excerpt_id'),
            'source_sha256': source['sha256'], 'path': str(target), 'sha256': sha256_file(target),
            'no_op': no_op, 'output_gain_db': gain, 'repair_level_match_db': level_match_db,
            'metrics': metrics,
            'wall_s': time.monotonic() - start, **extra}
