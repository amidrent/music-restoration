"""Typed, transport-independent mastering API. No tool accepts a caller-chosen output file."""
from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from rnext.album import critic, quality
from rnext.album.pcm import decode, write_flac24
from rnext.album.store import BudgetExceeded, canonical, exclusive, fingerprint, sha256_file, strict_json
from rnext.dsp import mastering, stem_dsp, stems
from rnext.dsp.multiband_expand import ANCHOR_DB
from rnext.dsp.rust_backend import use_backend
from rnext.plugins.colab import MIN_ALLOC_RESERVE, ColabPlugin
from rnext.tools import commit, diagnosis, schema
from rnext.tools.manifest import (Job, ToolError, ToolState, Track, apollo_fields, apollo_sidecar,
                                  safe_path, work_root)

GPU_TOOLS = frozenset(('colab_tool', 'stem_separate', 'apollo_rescue'))


def __getattr__(name):
    # Preserve the delivery client injection point without loading Drive on discovery.
    if name == 'delivery':
        from rnext.album import delivery
        return delivery
    raise AttributeError(name)


def _tracks(roots: list[Path], *, lossy=False) -> list[dict]:
    from rnext.album import sources
    found = []
    for root in roots:
        if not root.is_dir():
            raise ToolError('PATH_FORBIDDEN', 'input root must be an existing directory')
        try:
            groups = sources.editions(root)
        except ValueError as exc:
            raise ToolError('PATH_FORBIDDEN', 'unsafe album entry') from exc
        if lossy:
            if groups:
                raise ToolError('UNSUPPORTED_AUDIO', 'companion-only jobs accept only MP3 sources')
            base = root / 'orig' if (root / 'orig').is_dir() else root
            paths = [p for p in sorted(base.rglob('*'), key=sources.natural)
                     if p.suffix.lower() == '.mp3' and p.is_file()
                     and not any(s.startswith('.') or s == 'masters' for s in p.relative_to(base).parts)]
            groups = [(base, paths)]
        for _, paths in groups:
            for path in paths:
                if not safe_path(path).is_relative_to(root):
                    raise ToolError('PATH_FORBIDDEN', 'track outside input root')
                try:
                    info = sources._probe(path)
                except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
                    raise ToolError('UNSUPPORTED_AUDIO', 'could not probe source audio') from exc
                codec = info['codec']
                lossless = (info['bps'] <= 24 and not codec.startswith('pcm_f') and
                            (codec.startswith('pcm_') or codec in ('flac', 'ape', 'alac', 'wavpack')))
                if (info['ch'] not in (1, 2) or info['sr'] < 4000 or not math.isfinite(info['dur'])
                        or info['dur'] <= 0 or not (codec == 'mp3' if lossy else lossless)):
                    raise ToolError('UNSUPPORTED_AUDIO', 'expected native mono/stereo audio in the authorized format')
                track = Track(f'{len(found) + 1:03d}', str(path), sha256_file(path), info['codec'],
                              info['sr'], info['ch'], info['bps'] or 24, info['dur'])
                found.append({k: v for k, v in asdict(track).items() if v is not None})
    if not found:
        raise ToolError('NO_TRACKS', 'no audio in input roots')
    return found


def init_job(work_dir: Path, *, album_name: str, input_roots: list[str], dest_local: str,
             offline: bool, drive: bool, phone_serial: str | None, usd_cap_micro: int,
             allow_clean_trim: bool, require_metadata: bool, enable_colab: bool,
             cu_cap_micro: int, backend: str, allow_lossy_input=False, second_critic=None) -> dict:
    """Seal the source inventory, destinations and spend limits. MP3 staging is companion-only."""
    if allow_lossy_input:
        if not ColabPlugin(enable_colab, cu_cap_micro, offline=offline).enabled:
            raise ToolError('INVALID_ARGUMENT', 'MP3 staging requires online Colab and a 4–10 CU cap')
        if phone_serial is not None:
            raise ToolError('INVALID_ARGUMENT', 'phone delivery requires root-level masters, not MP3 companions')
    from rnext.album import delivery
    roots = [safe_path(root) for root in input_roots]
    dest, work = safe_path(dest_local), work_root(work_dir)
    # Validate before even creating the WAL, not after writing inside an input root.
    if (work.is_relative_to(dest) or dest.is_relative_to(work / 'jobs')
            or any(dest.is_relative_to(r) or work.is_relative_to(r) or r.is_relative_to(work / 'jobs')
                   for r in roots)):
        raise ToolError('PATH_FORBIDDEN', 'separate sources, work and destination directories')
    if dest.exists():
        raise ToolError('DESTINATION_OCCUPIED', 'local destination already exists')
    if offline:
        drive, phone_serial = False, None
    with ToolState(work) as state:
        if dest.exists():  # A reserved state filename may just have been created.
            raise ToolError('PATH_FORBIDDEN', 'destination conflicts with private state')
        tracks = _tracks(roots, lossy=allow_lossy_input)
        # Every track must have a companion. Settled usage never recycles a reservation.
        if allow_lossy_input and len(tracks) * MIN_ALLOC_RESERVE > cu_cap_micro:
            raise ToolError('INVALID_ARGUMENT', 'CU cap cannot cover an Apollo reservation for every MP3')
        if drive:
            remote = delivery.Drive()
            remote.account()
            remote.require_vacant(album_name)
        if phone_serial is not None:
            phone = delivery.Phone(phone_serial)
            phone.require_vacant(album_name)
            phone_serial = phone.serial
        return state.seal(album_name=album_name, input_roots=list(map(str, roots)), dest_local=str(dest),
                          offline=offline, drive=drive, phone_serial=phone_serial, usd_cap_micro=usd_cap_micro,
                          allow_clean_trim=allow_clean_trim, require_metadata=require_metadata,
                          enable_colab=enable_colab, cu_cap_micro=cu_cap_micro, backend=backend, tracks=tracks,
                          allow_lossy_input=allow_lossy_input, second_critic=second_critic)


def analyze_track(state: ToolState, job: Job, *, track_id: str) -> dict:
    """Measure a pinned source without rendering, uploading or spending."""
    track = job.track(track_id)
    x, sr = decode(track.path)
    return {**track.public(), 'codec': track.codec, **diagnosis.diagnose(x, sr, track.bits)}


def analyze_album(state: ToolState, job: Job) -> dict:
    """Measure every pinned track in album order, one at a time."""
    return {'tracks': [analyze_track(state, job, track_id=t.track_id) for t in job.tracks]}


def extract_excerpt(state: ToolState, job: Job, *, track_id: str, start_sample: int, end_sample: int) -> dict:
    """Extract 5–30 seconds as a native-rate WAV using half-open sample bounds."""
    from rnext.tools import render
    result = render.excerpt(job, job.track(track_id), start_sample, end_sample)
    state.save_artifact(job, 'excerpt', result)
    return result


def _source(state: ToolState, job: Job, track: Track, excerpt_id: str | None) -> dict:
    if excerpt_id is not None:
        return state.artifact(job, 'excerpt', excerpt_id, track.track_id)
    return asdict(track)


def _prepare_joins(job, track, row):
    """Finish the full render *before* registering its hash or allowing a listen."""
    if len(job.tracks) == 1 or row['no_op'] or row.get('is_generative_preview'):
        return
    from rnext.tools import render
    start = time.monotonic()
    target = job.verify(row['path'], row['sha256'], scratch=True)
    x, sr = decode(job.verify(track.path, track.sha256))
    y, rate = decode(target)
    if x.shape != y.shape or rate != sr:
        raise ToolError('PCM_MISMATCH', 'unaligned full candidate')
    left, right = track != job.tracks[0], track != job.tracks[-1]
    edge = sr // 200
    edge_gain_db = float(row.get('output_gain_db', 0.)) + float(row.get('repair_level_match_db', 0.))
    scaled = x * 10**(edge_gain_db / 20)
    if ((not left or np.array_equal(scaled[:edge], y[:edge]))
            and (not right or np.array_equal(scaled[-edge:], y[-edge:]))):
        return
    y = y.astype(np.float64)
    quality._edge_envelope(y, scaled, sr, left, right, strict=True)
    extra_gain = min(0., mastering.DELIVERY_TARGET - diagnosis.peak_dbfs(y, sr))
    if extra_gain < 0.:
        y *= 10**(extra_gain / 20)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = job.guard(Path(tmp) / target.name, output=True)
        write_flac24(stage, y, sr)
        no_op, metrics = render._measure(stage, x, sr)
        if (any(s['tool'] == 'transient_expand' for s in row['steps'])
                and metrics['spectral_drift_db'] > ANCHOR_DB):
            raise ToolError('SAFETY_RAIL_FAILED', f"spectral_drift_db={metrics['spectral_drift_db']}")
        stage.replace(target)
    row.update(no_op=no_op, metrics=metrics, sha256=sha256_file(target),
               output_gain_db=float(row.get('output_gain_db', 0.)) + extra_gain,
               wall_s=row['wall_s'] + time.monotonic() - start)


def render_candidate(state: ToolState, job: Job, *, track_id: str, scope: str,
                     steps: list[dict], excerpt_id: str | None = None) -> dict:
    """Render 1–3 ordered steps or one isolated hf_preview. Supply excerpt_id only for excerpt scope."""
    from rnext.tools import render
    if job.allow_lossy_input:
        raise ToolError('INVALID_ARGUMENT', 'MP3 staging is only a reference for Apollo')
    if (scope == 'excerpt') != (excerpt_id is not None):
        raise ToolError('INVALID_ARGUMENT', 'excerpt_id required only for excerpt scope')
    track = job.track(track_id)
    result = render.render(job, track, _source(state, job, track, excerpt_id), steps)
    if not result.get('bypassed'):
        if scope == 'full':
            _prepare_joins(job, track, result)
        state.save_artifact(job, 'candidate', result)
    return result


def _listen(state: ToolState, job: Job, track: Track, source: dict, rows: list[dict]) -> dict:
    x, sr = decode(source['path'])
    decoded = [decode(row['path']) for row in rows]
    if any(rate != sr or y.shape != x.shape for y, rate in decoded):
        raise ToolError('PCM_MISMATCH', 'comparison requires aligned native PCM')
    binding = {'track_id': track.track_id, 'scope': rows[0]['scope'], 'source_sha256': source['sha256'],
               'source_excerpt_id': source.get('excerpt_id'), 'candidates': [r['sha256'] for r in rows]}
    try:
        pair = critic.worst_delta_comparison(x, [y for y, _ in decoded], sr)
    except ValueError:
        # No imprecise or silent comparison is worth a reservation.
        result = {'accepted': False, 'status': 'offline_mock' if job.offline else 'unmatchable',
                  'reason': 'unmatchable', 'usd_micro': 0}
        window = {}
    else:
        start = source.get('start_sample', 0) + round(pair.info['start_seconds'] * sr)
        window = {'start_sample': start, 'end_sample': start + min(len(x), sr * critic.MAX_SECONDS)}
        if job.offline:
            result = critic.OfflineCritic().listen(track.track_id, pair)
        else:
            if safe_path(job.dest_local).exists():
                raise ToolError('DESTINATION_OCCUPIED', 'local destination already exists')
            job.verify(source['path'], source['sha256'], scratch='excerpt_id' in source)
            for row in rows:
                job.verify(row['path'], row['sha256'], scratch=True)
            native = critic.NativeCritic(state, job.job_id, job.usd_cap_micro)
            result = native.listen(track.track_id, pair, binding=binding)
            if (job.second_critic and pair.c is None and binding['scope'] == 'full'
                    and result.get('status') == 'native'):
                second = critic.GeminiCritic(state, job.job_id, job.usd_cap_micro)
                result['second_critic'] = second.listen(track.track_id, pair, binding=binding)
                result['accepted'] = (result.get('accepted') is True and result.get('verdict') == 'pass'
                                      and critic.second_allows(result['second_critic']))
        result['excerpt'] = pair.info
    result.setdefault('model', 'offline_mock' if job.offline else critic.MODEL)
    result.setdefault('request_sha256', fingerprint([binding, window, result.get('excerpt')]))
    result.update(excerpt_window=window, is_evidence=result['status'] == 'native')
    state.save_verdict(job, rows, window, result)
    if job.second_critic and not job.offline:
        if result['status'] not in ('native', 'unmatchable'):
            raise ToolError('AUDIO_QA_STOPPED', 'primary critic unavailable or budget exhausted')
        if 'second_critic' in result and result['second_critic'].get('status') not in ('native', 'skipped_quota_shield'):
            raise ToolError('AUDIO_QA_STOPPED', 'second critic unavailable or budget exhausted')
    return result


def compare_candidates(state: ToolState, job: Job, *, track_id: str, candidates: list[str], listen: bool,
                       source_excerpt_id: str | None = None, source_full: bool = False) -> dict:
    """Compare A against B or B/C. Set exactly one of source_full=true and source_excerpt_id."""
    if source_full == (source_excerpt_id is not None) or len(set(candidates)) != len(candidates):
        raise ToolError('INVALID_ARGUMENT', 'select exactly one source and distinct candidate IDs')
    track = job.track(track_id)
    source = _source(state, job, track, source_excerpt_id)
    rows = [state.artifact(job, 'candidate', key, track_id) for key in candidates]
    scope = 'full' if source_full else 'excerpt'
    if any(r['scope'] != scope or r['excerpt_id'] != source_excerpt_id or r['source_sha256'] != source['sha256']
           for r in rows):
        raise ToolError('SCOPE_MISMATCH', 'candidate does not belong to this exact source and scope')
    metrics = [{'id': label, 'candidate_id': r['candidate_id'], 'sha256': r['sha256'], 'metrics': r['metrics']}
               for label, r in zip('BC', rows)]
    result = {'status': 'offline_mock' if job.offline else 'metrics_only', 'is_evidence': False,
              'accepted': False, 'usd_micro': 0}
    if listen:
        # A new veto or an unsettled reservation must not race publication.
        with exclusive(job.output('commit.lock')):
            result = _listen(state, job, track, source, rows)
    return {'source_sha256': source['sha256'], 'scope': scope, 'comparisons': metrics, **result}


def _require_gpu(job):
    if not job.colab.enabled:
        raise ToolError('PLUGIN_DISABLED', 'Colab requires online opt-in and a 4–10 CU cap')


def _gpu_track(job, track_id):
    _require_gpu(job)
    from rnext.cloud.v6_worker import MAX_TRACK_SECONDS
    track = job.track(track_id)
    if track.duration_s > MAX_TRACK_SECONDS:
        raise ToolError('TRACK_TOO_LONG', 'v6 GPU tracks cannot exceed 20 minutes')
    return track


def colab_tool(state: ToolState, job: Job) -> dict:
    """Probe the authorized optional plugin only; never allocate a GPU session."""
    _require_gpu(job)
    from rnext.plugins import colab
    return {'status': colab.probe(), 'cu_micro': 0}


def _dispatch(state, job, track, task, output, options):
    """Use the T4 ledger and its fixed download allowlist; never follow worker-supplied paths."""
    from rnext.cloud import model_manifest, v6_worker

    source = job.verify(track.path, track.sha256, scratch=job.allow_lossy_input)
    names = v6_worker.artifact_names(task, source)
    for name in (*names, 'worker_report.json', 'manifest.json'):
        job.guard(output / name, output=True)
    key = fingerprint([task, track.track_id, track.sha256, options])
    try:
        receipt = job.colab.run_v6_task(state, job.job_id, key, source, output, task=task,
                                        max_alloc_cu_micro=MIN_ALLOC_RESERVE, extra_options=options)
    except BudgetExceeded as exc:
        raise ToolError('CU_BUDGET_EXCEEDED', 'GPU budget exhausted or unresolved') from exc
    except (model_manifest.LicenseUnapproved, model_manifest.UnsafeCheckpointFormat,
            model_manifest.ModelHashMismatch) as exc:
        raise ToolError(str(exc), 'model preflight failed') from exc
    except ToolError:
        raise
    except ValueError as exc:
        if str(exc) in ('TRACK_TOO_LONG', 'HASH_MISMATCH', 'PATH_FORBIDDEN', 'ANTI_HALLUCINATION_FAILED'):
            code = 'HALLUCINATION_GATE_FAILED' if str(exc) == 'ANTI_HALLUCINATION_FAILED' else str(exc)
            raise ToolError(code, 'v6 track or artifact rejected') from exc
        raise
    if (receipt.get('status') != 'gpu' or receipt.get('session_stopped') is not True or receipt.get('task') != task
            or set(receipt['files']) != set(names) or receipt['colab_metadata']['source_sha256'] != track.sha256):
        raise ToolError('HASH_MISMATCH', 'unverified GPU receipt')
    files = [job.verify(str(output / n), receipt['files'][n], scratch=True) for n in names]
    try:
        index = strict_json(files[-1].read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError) as exc:
        raise ToolError('HASH_MISMATCH', 'invalid GPU artifact manifest') from exc
    if (not isinstance(index, dict) or index.get('source_sha256') != track.sha256
            or any(receipt['colab_metadata'].get(k) != v for k, v in index.items())):
        raise ToolError('HASH_MISMATCH', 'GPU source or manifest binding changed')
    job.track(track.track_id)
    return receipt, files, index


def _public(name, record):
    return {key: record[key] for key in schema.OUTPUT_SCHEMAS[name]['properties']}


def stem_separate(state: ToolState, job: Job, *, track_id: str, mode='roformer_htdemucs',
                  allow_inspect_stems=False) -> dict:
    """Separate four pinned PCM24 stems. Inspection never makes a preserved track editable."""
    track = _gpu_track(job, track_id)
    if job.allow_lossy_input:
        raise ToolError('INVALID_ARGUMENT', 'MP3 staging is only a reference for Apollo')
    if not allow_inspect_stems and analyze_track(state, job, track_id=track_id).get('v5_preserve') is not False:
        raise ToolError('UNSUPPORTED_EDIT', 'preserved tracks require read-only inspection opt-in')
    from rnext.cloud.v6_worker import MODES
    models = list(MODES[mode])
    key = fingerprint([job.job_id, track_id, track.sha256, mode, models])[:32]
    with exclusive(job.output('commit.lock')):
        try:
            return _public('stem_separate', state.artifact(job, 'stems', key, track_id))
        except ToolError as exc:
            if exc.code != 'UNKNOWN_ARTIFACT':
                raise
        directory = state.stem_directory(job, track, mode)
        receipt, files, index = _dispatch(state, job, track, 'v6_stem_separate', directory, {'mode': mode})
        names = {stem: stem + '.flac' for stem in stems.STEM_ORDER}
        hashes = {stem: receipt['files'][name] for stem, name in names.items()}
        if (index.get('mode') != mode or index.get('model_manifest_ids') != models
                or index.get('stem_files') != names or index.get('stem_sha256s') != hashes
                or not math.isfinite(index['residual_rms_db'])):
            raise ToolError('HASH_MISMATCH', 'stem manifest does not match the requested separation')
        row = dict(stems_artifact_id=key, track_id=track_id, source_sha256=track.sha256, mode=mode,
                   model_manifest_ids=models, path=str(files[-1]), sha256=receipt['files'][files[-1].name],
                   stem_files={p.stem: str(p) for p in files[:-1]}, stem_sha256s=hashes,
                   residual_rms_db=index['residual_rms_db'], cu_micro=receipt['cu_micro'])
        state.save_artifact(job, 'stems', row)
        return _public('stem_separate', row)


def _stem_pcm(job, track, artifact, source, shape):
    result = {}
    for name in stems.STEM_ORDER:
        file = job.verify(artifact['stem_files'][name], artifact['stem_sha256s'][name], scratch=True)
        pcm, rate = decode(file)
        if rate != track.sr or pcm.shape != shape:
            raise ToolError('PCM_MISMATCH', 'misaligned stem audio')
        result[name] = pcm[source.get('start_sample'):source.get('end_sample')].astype(np.float64)
    return result


def render_stem_candidate(state: ToolState, job: Job, *, track_id: str, stems_artifact_id: str,
                          scope: str, stem_recipes: dict, excerpt_id=None) -> dict:
    """Render a CPU delta mix from four verified stem files, then gate the reopened delivery."""
    if job.allow_lossy_input or (scope == 'excerpt') != (excerpt_id is not None):
        raise ToolError('INVALID_ARGUMENT', 'expected a lossless source and matching excerpt scope')
    start = time.monotonic()
    track = job.track(track_id)
    artifact = state.artifact(job, 'stems', stems_artifact_id, track_id)
    source = _source(state, job, track, excerpt_id)
    parent, sr = decode(track.path)
    profile = diagnosis.diagnose(parent, sr, track.bits)
    params = dict(stems_artifact_id=stems_artifact_id, mode=artifact['mode'], stem_recipes=stem_recipes)
    commit.check_stem_recipe(params, profile)
    x = parent[source.get('start_sample'):source.get('end_sample')]
    if excerpt_id is not None:
        clip, rate = decode(source['path'])
        if rate != sr or not np.array_equal(clip, x):
            raise ToolError('PCM_MISMATCH', 'excerpt does not match its parent')
    originals = _stem_pcm(job, track, artifact, source, parent.shape)
    try:
        raw, skipped, _ = stem_dsp.apply_album_stem_recipes(x, originals, sr, track.bits, stem_recipes,
                                                           parent_profile=profile, backend=job.backend)
        with use_backend(job.backend):
            delivered, gain = stems.finalize_delivery(
                x, raw, sr, skipped,
                peak_fn=lambda arr, rate: max(diagnosis.peak_dbfs(arr, rate), stems.true_peak_dbfs(arr, rate)))
    except ValueError as exc:
        code = 'UNSUPPORTED_EDIT' if str(exc).startswith('UNSUPPORTED_EDIT') else 'INVALID_ARGUMENT'
        raise ToolError(code, 'stem DSP rejected the requested edit') from exc
    del raw, originals
    candidate_id = secrets.token_hex(16)
    suffix = Path(source['path']).suffix if skipped else '.flac'
    target = job.output('candidates', candidate_id + suffix)
    target.parent.mkdir(exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = job.guard(Path(tmp) / target.name, output=True)
        if skipped:
            shutil.copyfile(source['path'], stage)
        else:
            write_flac24(stage, delivered, sr)
        del delivered
        row = dict(candidate_id=candidate_id, track_id=track_id, scope=scope, excerpt_id=excerpt_id,
                   source_sha256=source['sha256'], steps=[{'tool': 'stem_mix', 'params': params}],
                   path=str(stage), sha256=sha256_file(stage), no_op=skipped, output_gain_db=gain,
                   wall_s=time.monotonic() - start)
        if scope == 'full':
            _prepare_joins(job, track, row)
        y, rate = decode(job.verify(str(stage), row['sha256'], scratch=True))
        if sr != rate:
            raise ToolError('PCM_MISMATCH', 'stem delivery sample rate changed')
        gate = commit.check_gate(x, y, sr, 'stem', row['sha256'], profile, identity=skipped)
        row.update(candidate_sha256=row['sha256'], anti_hallucination=gate, metrics=diagnosis.metrics(x, y, sr),
                   no_op=bool(np.array_equal(x, y)), path=str(target), wall_s=time.monotonic() - start)
        job.verify(source['path'], source['sha256'], scratch=excerpt_id is not None)
        os.link(stage, target)
    state.save_artifact(job, 'candidate', row)
    return row


def apollo_rescue(state: ToolState, job: Job, *, track_id: str, allow_lossy_override=False) -> dict:
    """Create a tagged synthesized codec-rescue companion, never a master or an HF-band preview."""
    track = _gpu_track(job, track_id)
    x, sr = decode(track.path)
    profile = diagnosis.diagnose(x, sr, track.bits)
    screen = profile['transcode_screen']
    if not (track.original_mp3_sha256 or screen['flagged'] or allow_lossy_override):
        raise ToolError('UNSUPPORTED_EDIT', 'no lossy evidence; explicit Apollo override required')
    key = secrets.token_hex(16)
    paths = job.apollo_paths(track, key)
    target, sidecar = paths['derivative_flac'], paths['sidecar_json']
    output = job.output('gpu', track_id, 'apollo')
    fields = apollo_fields(track)
    with exclusive(job.output('commit.lock')):
        receipt, (audio, _), index = _dispatch(state, job, track, 'v6_apollo_rescue', output,
                                              {'cutoff_hz': screen['cutoff_hz']})
        digest = receipt['files'][audio.name]
        if (canonical({k: index.get(k) for k in fields}) != canonical(fields)
                or index.get('candidate_sha256') != digest or index.get('model_manifest_ids') != ['apollo']):
            raise ToolError('HASH_MISMATCH', 'unverified Apollo sidecar')
        if index.get('anti_hallucination', {}).get('passed') is not True:
            raise ToolError('HALLUCINATION_GATE_FAILED', 'worker rejected the Apollo delivery')
        target.parent.mkdir(mode=0o700, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = job.guard(Path(tmp) / target.name, output=True)
            shutil.copyfile(audio, stage)
            job.verify(str(stage), digest, scratch=True)
            commit.check_apollo_tags(stage, track.sha256)
            y, rate = decode(stage)
            if rate != sr:
                raise ToolError('PCM_MISMATCH', 'Apollo sample rate changed')
            gate = commit.check_gate(x, y, sr, 'apollo', digest, profile)
            row = dict(fields, candidate_id=key, track_id=track_id, scope='full', excerpt_id=None,
                       steps=[{'tool': 'apollo_rescue', 'params': {}}], path=str(target), sha256=digest,
                       candidate_sha256=digest, preview_artifacts={k: str(p) for k, p in paths.items()},
                       anti_hallucination=gate, cu_micro=receipt['cu_micro'], metrics=diagnosis.metrics(x, y, sr))
            staged_json = job.guard(Path(tmp) / sidecar.name, output=True)
            staged_json.write_text(canonical(apollo_sidecar(track, row)) + '\n', encoding='utf-8')
            row['preview_sha256'] = dict(derivative_flac=digest, sidecar_json=sha256_file(staged_json))
            os.link(stage, target)
            os.link(staged_json, sidecar)
        state.save_artifact(job, 'candidate', row)
        return _public('apollo_rescue', row)


_HANDLERS = {fn.__name__: fn for fn in (init_job, analyze_track, analyze_album, extract_excerpt, render_candidate,
                                        compare_candidates, colab_tool, stem_separate, render_stem_candidate,
                                        apollo_rescue, commit.commit_album)}


def list_tools(work_dir: Path, job_id: str | None = None) -> list[dict]:
    """Never infer Colab authority from another job in the same directory."""
    enabled = False
    if job_id is not None:
        with ToolState(work_dir) as state:
            enabled = state.load(job_id).colab.enabled
    return [{'name': name, 'description': fn.__doc__, 'inputSchema': schema.SCHEMAS[name],
             **({'outputSchema': schema.OUTPUT_SCHEMAS[name]} if name in schema.OUTPUT_SCHEMAS else {})}
            for name, fn in _HANDLERS.items() if name not in GPU_TOOLS or enabled]


def call_tool(name: str, arguments: dict, work_dir: Path) -> dict:
    """Validate, resolve the sealed job and select its backend for either transport."""
    args = schema.validate(name, arguments)
    if name == 'init_job':
        with use_backend(args['backend']):
            return init_job(work_dir, **args)
    with ToolState(work_dir) as state:
        job = state.load(args.pop('job_id'))
        if name in GPU_TOOLS:
            _require_gpu(job)
        with use_backend(job.backend):
            return _HANDLERS[name](state, job, **args)


def error_payload(exc: Exception) -> dict:
    """Expose domain errors, not transport exceptions, subprocess arguments or remote replies."""
    if isinstance(exc, ToolError):
        code, message = exc.code, str(exc)
    elif isinstance(exc, FileExistsError):
        code, message = 'DESTINATION_OCCUPIED', 'refusing to overwrite a destination'
    elif isinstance(exc, RuntimeError) and str(exc).startswith('mr_dsp Rust extension'):
        code, message = 'BACKEND_UNAVAILABLE', str(exc)
    elif isinstance(exc, ValueError):
        code, message = 'INVALID_ARGUMENT', 'invalid input or unsupported audio'
    else:
        code, message = 'TOOL_FAILED', type(exc).__name__
    return {'error': {'code': code, 'message': message}}
