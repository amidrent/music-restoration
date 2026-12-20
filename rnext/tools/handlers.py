"""Typed, transport-independent mastering API. No tool accepts a caller-chosen output file."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from rnext.album import critic, delivery, quality, sources
from rnext.album.pcm import decode, write_flac24
from rnext.album.store import exclusive, fingerprint
from rnext.cloud.metrics import sha256_file
from rnext.dsp import mastering
from rnext.dsp.multiband_expand import ANCHOR_DB
from rnext.dsp.rust_backend import use_backend
from rnext.tools import diagnosis, render, schema
from rnext.tools.commit import commit_album
from rnext.tools.manifest import Job, ToolError, ToolState, Track, safe_path, work_root


def _tracks(roots: list[Path]) -> list[dict]:
    found = []
    for root in roots:
        if not root.is_dir():
            raise ToolError('PATH_FORBIDDEN', 'input root must be an existing directory')
        try:
            groups = sources.editions(root)
        except ValueError as exc:
            raise ToolError('PATH_FORBIDDEN', 'unsafe album entry') from exc
        for _, paths in groups:
            for path in paths:
                if not safe_path(path).is_relative_to(root):
                    raise ToolError('PATH_FORBIDDEN', 'track outside input root')
                try:
                    info = sources._probe(path)
                except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
                    raise ToolError('UNSUPPORTED_AUDIO', 'could not probe source audio') from exc
                if (info['ch'] not in (1, 2) or info['sr'] < 4000 or not math.isfinite(info['dur'])
                        or info['dur'] <= 0 or info['bps'] > 24 or info['codec'].startswith('pcm_f')
                        or not (info['codec'].startswith('pcm_') or info['codec'] in ('flac', 'ape', 'alac', 'wavpack'))):
                    raise ToolError('UNSUPPORTED_AUDIO', 'expected native mono/stereo lossless audio up to 24 bits')
                track = Track(f'{len(found) + 1:03d}', str(path), sha256_file(path), info['codec'],
                              info['sr'], info['ch'], info['bps'] or 24, info['dur'])
                found.append(asdict(track))
    if not found:
        raise ToolError('NO_TRACKS', 'no audio in input roots')
    return found


def init_job(work_dir: Path, *, album_name: str, input_roots: list[str], dest_local: str,
             offline: bool, drive: bool, phone_serial: str | None, usd_cap_micro: int,
             allow_clean_trim: bool, require_metadata: bool, enable_colab: bool,
             cu_cap_micro: int, backend: str) -> dict:
    """Seal the source inventory, authorized destinations, backend and spend limits."""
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
        tracks = _tracks(roots)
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
                          enable_colab=enable_colab, cu_cap_micro=cu_cap_micro, backend=backend, tracks=tracks)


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
        stage = Path(tmp) / target.name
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
        result['excerpt'] = pair.info
    result.setdefault('model', 'offline_mock' if job.offline else critic.MODEL)
    result.setdefault('request_sha256', fingerprint([binding, window, result.get('excerpt')]))
    result.update(excerpt_window=window, is_evidence=result['status'] == 'native')
    state.save_verdict(job, rows, window, result)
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


def colab_tool(state: ToolState, job: Job) -> dict:
    """Probe the authorized optional plugin only; never allocate a GPU session."""
    if not job.colab.enabled:
        raise ToolError('PLUGIN_DISABLED', 'Colab requires explicit opt-in and a 4–10 CU cap')
    from rnext.plugins import colab
    return {'status': 'offline_mock' if job.offline else colab.probe(), 'cu_micro': 0}


schema.SCHEMAS['commit_album'] = schema._object({
    **schema._JOB, 'publish': {'type': 'boolean', 'default': True},
    'plan': {'type': 'array', 'minItems': 1, 'items': schema._object({
        'track_id': schema._STRING,
        'recipe_candidate_id': {**schema._STRING, 'description': 'Full reviewed candidate ID or literal identity'},
        'preview_candidate_id': schema._STRING}, 'track_id', 'recipe_candidate_id')},
}, 'job_id', 'plan')

_HANDLERS = {fn.__name__: fn for fn in (init_job, analyze_track, analyze_album, extract_excerpt,
                                        render_candidate, compare_candidates, colab_tool, commit_album)}


def list_tools(work_dir: Path, job_id: str | None = None) -> list[dict]:
    """Never infer Colab authority from another job in the same directory."""
    enabled = False
    if job_id is not None:
        with ToolState(work_dir) as state:
            enabled = state.load(job_id).colab.enabled
    return [{'name': name, 'description': fn.__doc__, 'inputSchema': schema.SCHEMAS[name]}
            for name, fn in _HANDLERS.items() if name != 'colab_tool' or enabled]


def call_tool(name: str, arguments: dict, work_dir: Path) -> dict:
    """Validate, resolve the sealed job and select its backend for either transport."""
    args = schema.validate(name, arguments)
    if name == 'init_job':
        with use_backend(args['backend']):
            return init_job(work_dir, **args)
    with ToolState(work_dir) as state:
        job = state.load(args.pop('job_id'))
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
