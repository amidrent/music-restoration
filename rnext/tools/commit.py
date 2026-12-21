"""Commit a complete, manifest-ordered plan without re-rendering reviewed audio."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from rnext.album import peaks, quality
from rnext.album.store import Artifact, State, canonical, exclusive, fingerprint, strict_json
from rnext.dsp import anti_hallucination, multiband_expand, stem_dsp, stereo_safety
from rnext.dsp.rust_backend import use_backend
from rnext.tools import diagnosis, schema
from rnext.tools.manifest import (Job, ToolError, ToolState, Track, apollo_fields, apollo_sidecar,
                                  safe_path)


def _full(state, job, track, key):
    row = state.artifact(job, 'candidate', key, track.track_id)
    if (row['scope'] != 'full' or row['excerpt_id'] is not None or row['source_sha256'] != track.sha256
            or row['candidate_id'] != key):
        raise ToolError('SCOPE_MISMATCH', f'{track.track_id}: expected a full render of this exact source')
    return row


def _preview(state, job, track, key):
    row = _full(state, job, track, key)
    if state.pair_vetoed(job, track.sha256, row['sha256']):
        raise ToolError('SAFETY_RAIL_FAILED', f'{track.track_id}: HF preview vetoed by Audio-QA')
    files = row.get('preview_artifacts', {})
    if (not row.get('is_generative_preview') or not row.get('synthesized_hf_band')
            or not row.get('not_original_restoration') or row.get('bypassed')
            or [s['tool'] for s in row['steps']] != ['hf_preview']
            or set(files) != {'derivative_flac', 'synthesized_band_only_flac', 'sidecar_json'}
            or files['derivative_flac'] != row['path']
            or any(Path(p).parent != job.output('previews') for p in files.values())):
        raise ToolError('UNSUPPORTED_EDIT', f'{track.track_id}: expected isolated synthesized HF companions')
    return row


def check_gate(x, y, sr, mode, digest, profile, *, identity=False):
    """Bind a fresh measurement of decoded PCM to the exact reviewed container."""
    gate = anti_hallucination.anti_hallucination(
        x, y, sr, mode=mode, cutoff_hz=profile['transcode_screen']['cutoff_hz'], identity=identity)
    if gate.get('passed') is not True:
        raise ToolError('HALLUCINATION_GATE_FAILED', f'{mode} delivery failed the fidelity gate')
    return dict(gate, candidate_sha256=digest)


def _bound_gate(row, mode):
    gate = row.get('anti_hallucination')
    if (not isinstance(gate, dict) or gate.get('passed') is not True or gate.get('mode') != mode
            or gate.get('candidate_sha256') != row['sha256'] or row.get('candidate_sha256') != row['sha256']):
        raise ToolError('HALLUCINATION_GATE_FAILED', 'missing or mismatched candidate fidelity evidence')
    return gate


def check_apollo_tags(path, source_sha256):
    """Map independent FLAC metadata checks to a public tool error."""
    from rnext.album.pipeline import verify_apollo_tags
    try:
        verify_apollo_tags(path, source_sha256)
    except quality.SafetyError as exc:
        raise ToolError('SAFETY_RAIL_FAILED', str(exc)) from exc


def _apollo(state, job, track, key):
    track = job.track(track.track_id)  # Also recheck the sealed original MP3, not just its staging file.
    row = _full(state, job, track, key)
    if state.pair_vetoed(job, track.sha256, row['sha256']):
        raise ToolError('SAFETY_RAIL_FAILED', f'{track.track_id}: Apollo companion vetoed by Audio-QA')
    paths = job.apollo_paths(track, key)
    expected = apollo_fields(track)
    if (row.get('preview_artifacts') != {k: str(v) for k, v in paths.items()}
            or row['path'] != str(paths['derivative_flac']) or row.get('synthesized_hf_band')
            or row.get('steps') != [{'tool': 'apollo_rescue', 'params': {}}]
            or canonical({k: row.get(k) for k in expected}) != canonical(expected)
            or set(row.get('preview_sha256', {})) != set(paths)
            or row['preview_sha256']['derivative_flac'] != row['sha256']):
        raise ToolError('INVALID_ARGUMENT', 'expected an isolated Apollo companion')
    check_apollo_tags(paths['derivative_flac'], track.sha256)
    gate = _bound_gate(row, 'apollo')
    try:
        sidecar = strict_json(paths['sidecar_json'].read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError) as exc:
        raise ToolError('HASH_MISMATCH', 'invalid Apollo sidecar') from exc
    if canonical(sidecar) != canonical(apollo_sidecar(track, row)):
        raise ToolError('HASH_MISMATCH', 'Apollo sidecar disagrees with the pinned companion')
    x, sr = quality.decode(track.path)
    if job.allow_lossy_input and quality.pcm_sha256(x) != track.staging_pcm_sha256:
        raise ToolError('HASH_MISMATCH', 'decoded staging PCM no longer matches the original MP3 binding')
    y, rate = quality.decode(paths['derivative_flac'])
    if sr != track.sr or sr != rate:
        raise ToolError('PCM_MISMATCH', 'Apollo sample rate changed')
    fresh = check_gate(x, y, sr, 'apollo', row['sha256'], diagnosis.diagnose(x, sr, track.bits))
    if canonical(gate) != canonical(fresh):
        raise ToolError('HALLUCINATION_GATE_FAILED', 'Apollo measurements changed')
    if not state.matches_pin(job.job_id, 'candidate:' + key, row):
        raise ToolError('HASH_MISMATCH', 'Apollo candidate provenance changed')
    return row


def _public_apollo(track, row):
    result = apollo_sidecar(track, row)
    result.update(preview_sha256=row['preview_sha256'], cu_micro=row['cu_micro'],
                  preview_artifacts={k: 'previews/' + v for k, v in result['preview_artifacts'].items()})
    return result


def check_stem_recipe(params, profile):
    """Apply the same closed per-stem matrix at render and commit, even for nested no-ops."""
    checked = schema.validate_stem_mix(params)
    for stem, recipe in checked['stem_recipes'].items():
        if not recipe or recipe == {'gain_db': 0.}:
            continue
        if profile.get('v5_preserve') is not False:
            raise ToolError('UNSUPPORTED_EDIT', 'preserved track cannot be remixed')
        try:
            # DSP owns the evidence matrix, including hard clipping and limiting.
            # Sibilance and mud below threshold are exact bypasses in the pinned render.
            stem_dsp._check_recipe(stem, recipe, profile)
        except ValueError as exc:
            raise ToolError('UNSUPPORTED_EDIT', f'{stem}: {exc}') from exc


def _evidence(profile):
    clip = profile['clip_diagnosis']
    return {'declip': clip['hard_clip_evidence'] and clip['supported_masked'] > 0,
            'de_dc': clip['has_persistent_dc'], 'transient_expand': profile['dynamics']['limited_evidence']}


def _authorize(state, job, track, candidate, profile):
    if candidate.get('preview_kind') == 'apollo_rescue' or candidate.get('synthesized_codec_rescue'):
        raise ToolError('INVALID_ARGUMENT', 'Apollo companions cannot occupy master slots')
    supported = _evidence(profile)
    for step in candidate['steps']:
        name = step['tool']
        if name == 'stem_mix':
            if len(candidate['steps']) != 1 or set(step) != {'tool', 'params'}:
                raise ToolError('UNSUPPORTED_EDIT', 'stem_mix must be the only step')
            params = step['params']
            try:
                check_stem_recipe(params, profile)
            except ToolError as exc:
                raise ToolError('UNSUPPORTED_EDIT', 'unauthorized nested stem recipe') from exc
            artifact = state.artifact(job, 'stems', params['stems_artifact_id'], track.track_id)
            if params['mode'] != artifact['mode']:
                raise ToolError('HASH_MISMATCH', 'stem recipe no longer matches the separation')
            _bound_gate(candidate, 'stem')
        elif name != 'identity' and (profile['v5_preserve'] or not supported.get(name)):
            raise ToolError('UNSUPPORTED_EDIT', f'{track.track_id}: no diagnosis supports {name}')
    if (candidate.get('is_generative_preview') or candidate.get('preview_artifacts')
            or candidate.get('synthesized_hf_band') or Path(candidate['path']).parent != job.output('candidates')):
        raise ToolError('UNSUPPORTED_EDIT', 'HF previews cannot be masters')
    verdict = state.full_verdict(job, track.track_id, candidate['candidate_id'])
    if not verdict or verdict.get('defects') or verdict.get('verdict', 'pass' if job.offline else None) != 'pass':
        raise ToolError('AUDIO_QA_REQUIRED', f'{track.track_id}: missing or vetoed full two-way listen; '
                        'keep identity or submit a reviewed candidate')
    return verdict


def _trials(state, job):
    """Read only public trial fields. Failure and unresolved spend stop even identity publication."""
    if (state.exposure(job.job_id, 'CU') > job.cu_cap_micro or any(
            row.get('status') != 'gpu' or row.get('session_stopped') is not True or not row.get('cu_delta')
            for row in state.answers(job.job_id, 'CU').values())):
        raise ToolError('CU_BUDGET_EXCEEDED', 'unresolved or excessive GPU spend')
    if state.exposure(job.job_id, 'USD') > job.usd_cap_micro:
        raise ToolError('AUDIO_QA_STOPPED', 'USD budget exceeded')
    for answer in state.answers(job.job_id, 'USD').values():
        if answer['status'] != 'native':
            raise ToolError('AUDIO_QA_STOPPED', f"unsettled or failed Audio-QA: {answer['status']}")
    verdicts = {}
    for key, raw in state.db.execute('SELECT candidate_id,result FROM tool_verdicts WHERE job_id=? ORDER BY rowid',
                                     (job.job_id,)):
        result = json.loads(raw)
        status = result['status']
        if status not in ('native', 'unmatchable') and not (job.offline and status == 'offline_mock'):
            raise ToolError('AUDIO_QA_STOPPED', f'Audio-QA stopped: {status}')
        if 'second_critic' in result and result['second_critic'].get('status') not in ('native', 'skipped_quota_shield'):
            raise ToolError('AUDIO_QA_STOPPED', 'second critic unavailable or budget exhausted')
        verdicts[key] = result
    trials = defaultdict(list)
    for key, raw in state.db.execute("SELECT id,record FROM tool_artifacts WHERE job_id=? AND kind='candidate' "
                                     'ORDER BY rowid', (job.job_id,)):
        row = json.loads(raw)
        if row.get('is_generative_preview'):
            continue
        decision = verdicts.get(key, {})
        second = decision.get('second_critic', {})
        reason = decision.get('verdict') or decision.get('reason')
        if reason == 'pass' and second.get('accepted') is False:
            reason = 'second_critic: ' + second.get('verdict', 'vetoed')
        if not reason or reason == 'pass':
            reason = 'vetoed' if decision.get('accepted') is False else 'not_selected'
        trials[row['track_id']].append({'candidate_id': key, 'scope': row['scope'], 'steps': row['steps'],
                                       'reason': reason, 'defects': decision.get('defects', []),
                                       **({'second_critic': second} if second else {})})
    return trials


def _safety(job, track, x, y, sr, profile, candidate):
    """Measure decoded PCM, never the proposal's saved metrics or an excerpt proxy."""
    if sr != track.sr or x.shape != y.shape:
        raise quality.SafetyError(f'{track.track_id}: candidate format mismatch')
    tools = {s['tool'] for s in candidate['steps']} - {'identity'}
    if not np.array_equal(x, y) and (not tools or profile['v5_preserve']):
        raise ToolError('UNSUPPORTED_EDIT', f'{track.track_id}: identity PCM changed')
    metrics = diagnosis.metrics(x, y, sr)
    if 'stem_mix' in tools:
        gate = _bound_gate(candidate, 'stem')
        metrics['anti_hallucination'] = check_gate(x, y, sr, 'stem', candidate['sha256'], profile,
                                                    identity=gate.get('skipped_identity') is True)
    limits = {'corr_delta': .02, 'tp_dbfs': quality.CEILING}
    recipes = candidate['steps'][0]['params']['stem_recipes'] if 'stem_mix' in tools else {}
    if 'transient_expand' in tools or any('transient_expand' in r for r in recipes.values()):
        limits.update(spectral_drift_db=multiband_expand.ANCHOR_DB, pumping_p95_db=2.)
    for key, limit in limits.items():
        value = metrics[key]
        if key == 'corr_delta' and value is None and profile['stereo']['lr_corr'] is None:
            continue
        if value is None or not np.isfinite(value) or value > limit or (key == 'corr_delta' and value < -limit):
            raise quality.SafetyError(f'{track.track_id}: {key}={value}, limit={limit}')
    if track.channels == 2 and not np.array_equal(x, y):
        mask = diagnosis.clip_mask(x, sr, track.bits)[0] if 'declip' in tools else None
        # The source is the only available reference. A diagnosed constant offset is
        # not musical mid/side content; do not demand preservation of that offset.
        reference = x - profile['clip_diagnosis']['dc'] if 'de_dc' in tools else x
        # For pure declipping check every reliable sample and masked polarity. Model
        # the render's gain/PCM24 rounding on the reference, never on the listened PCM.
        degraded = x
        # Stem edits have no mix-domain clip mask, including per-stem declip.
        raw = y if tools == {'declip'} else None
        total_gain_db = float(candidate['output_gain_db']) + float(candidate.get('repair_level_match_db', 0.))
        if raw is not None and total_gain_db:
            gain = 10**(total_gain_db / 20)
            degraded = np.rint(x.astype(np.float64) * gain / quality.LSB) * quality.LSB
        stereo = stereo_safety.evaluate_stereo_safety(reference, degraded, y, sr, mask=mask,
                                                      raw_candidate=raw, is_defect=True)
        # Global DC/envelope edits have no "unchanged outside clip mask" region.
        gates = stereo['gates'] if raw is not None else stereo_safety.check_stereo_safety_gates(
            stereo['metrics'], is_defect=True, require_pre_gain=False)
        if not gates['passed']:
            raise quality.SafetyError(f"{track.track_id}: stereo {gates['violations']}")
        metrics['stereo_safety'] = stereo['metrics']
    return metrics


def _track(state: ToolState, job: Job, track: Track, entry: dict, trials: list[dict]) -> dict:
    key = entry['recipe_candidate_id']
    source = job.verify(track.path, track.sha256)
    x, sr = quality.decode(source)
    profile = diagnosis.diagnose(x, sr, track.bits)
    dynamics, clip = profile['dynamics'], profile['clip_diagnosis']
    profile.update(sample_rate=sr, channels=track.channels, frames=len(x), bits=track.bits,
                   tp_dbfs=quality.true_peak_dbfs(x, sr), lufs_i=dynamics['lufs'], dr=dynamics['dr14'],
                   crest_db=dynamics['crest_db'], correlation=profile['stereo']['lr_corr'],
                   dc=clip['dc'], masked_samples=clip['supported_masked'])
    steps = [{'tool': 'identity', 'params': {}}]
    approved = None
    verdict = {'status': 'no_candidate', 'accepted': False}
    rationale = 'No verified defect' if profile['v5_preserve'] else 'Original selected instead of processing'
    proposal = {'status': 'kept_original', 'reason': rationale}
    if key != 'identity':
        candidate = _full(state, job, track, key)
        verdict = _authorize(state, job, track, candidate, profile)
        steps = candidate['steps']
        approved = Path(candidate['path'])
        y, rate = quality.decode(approved)
        metrics = _safety(job, track, x, y, rate, profile, candidate)
        if np.array_equal(x, y):
            rationale = 'Reviewed render is bit-exact to the source'
            verdict = {**verdict, 'accepted': False, 'no_op': True}
            proposal = {'status': 'kept_original', 'reason': rationale}
        else:
            if approved.suffix.lower() != '.flac':
                raise quality.SafetyError(f'{track.track_id}: expected lossless FLAC candidate')
            reasons = {'stem_mix': 'Evidence-gated stem restoration',
                       'declip': f"{clip['supported_masked']} supported clipped samples",
                       'de_dc': 'persistent DC offset', 'transient_expand': 'verified limiting'}
            rationale = '; '.join(reasons[s['tool']] for s in steps if s['tool'] != 'identity')
            verdict = {**verdict, 'pcm_sha256': quality.pcm_sha256(y),
                       'output_gain_db': float(candidate['output_gain_db']),
                       'repair_level_match_db': float(candidate.get('repair_level_match_db', 0.))}
            proposal = {'status': 'processed_candidate', 'candidate_sha256': candidate['sha256'],
                        'output_gain_db': candidate['output_gain_db'], 'metrics': metrics}
    trace = {'recipe_candidate_id': key, 'steps': steps, 'rationale': rationale,
             'rejected_trials': [r for r in trials if r['candidate_id'] != key]}
    record = {'agent_trace': trace, 'synthesized_hf_band': False}
    if steps[0]['tool'] == 'stem_mix':
        record['anti_hallucination'] = metrics['anti_hallucination']
    apollo = None
    if 'apollo_candidate_id' in entry:
        apollo = _apollo(state, job, track, entry['apollo_candidate_id'])
        record['apollo_rescue'] = _public_apollo(track, apollo)
    preview = None
    if 'preview_candidate_id' in entry:
        preview = _preview(state, job, track, entry['preview_candidate_id'])
        record.update(synthesized_hf_band=True, not_original_restoration=True,
                      preview_sha256=preview['preview_sha256'],
                      preview_artifacts={k: 'previews/' + Path(v).name for k, v in preview['preview_artifacts'].items()})
    scratch = job.output()
    return {'id': track.track_id, 'source': source, 'origin': source, 'sha256': track.sha256,
            'cue_title': None, 'cue_artist': None, 'approved': approved, 'preview': preview, 'apollo': apollo,
            'agent_record': record, 'diagnosis': Artifact(scratch, profile, {}),
            'proposal': Artifact(scratch, proposal, {}), 'qa': Artifact(scratch, verdict, {})}


def _headroom(job, tracks):
    protected = [t['id'] for t in tracks if not t['qa'].data['accepted']]
    unreviewed = [t for t in tracks if t['approved'] is None]
    plan = {'gain_db': 0., 'preserve_gain': bool(protected) and not job.allow_clean_trim}
    if job.allow_clean_trim and len(unreviewed) == len(tracks):
        # An authorized uniform trim is possible only if it cannot invalidate a listen.
        with use_backend(job.backend):
            try:
                plan = quality.plan_album(tracks, allow_clean_trim=True)
            except ValueError as exc:
                raise quality.SafetyError('invalid uniform album headroom') from exc
    elif job.allow_clean_trim and unreviewed:
        # Mixed plans never mutate reviewed masters (including reviewed no-ops) after QA;
        # trim only unreviewed identity tracks with one uniform attenuation using the
        # same full true-peak meter set enforced by quality.verify().
        with use_backend(job.backend):
            worst = -240.
            for t in unreviewed:
                x, sr = quality.decode(t['source'])
                meters = peaks.measure(x, sr, quality.true_peak_dbfs(x, sr), backend='rust')
                tp = max(meters.values())
                if not np.isfinite(tp):
                    raise quality.SafetyError(f"{t['id']}: invalid identity peak")
                worst = max(worst, tp)
            gain = quality.album_attenuation(worst)
            if gain:
                plan['identity_gain_db'] = gain
    return {**plan, 'exact_qa': True, 'peak_policy': peaks.RUST_POLICY}


def _commit(state, job, entries, publish):
    from rnext.album import pipeline, sources
    trials = _trials(state, job)
    root = job.guard(job.input_roots[0])
    tracks, choices = [], []
    if job.allow_lossy_input:
        for track, entry in zip(job.tracks, entries, strict=True):
            row = _apollo(state, job, track, entry['apollo_candidate_id'])
            tracks.append({'id': track.track_id, 'apollo': row, 'agent_record': _public_apollo(track, row)})
        selected = {'hashes': {t.original_mp3_path: t.original_mp3_sha256 for t in job.tracks}}
    else:
        tracks = [_track(state, job, track, entry, trials[track.track_id])
                  for track, entry in zip(job.tracks, entries, strict=True)]
        plan = _headroom(job, tracks)
        selected = sources.describe_source(root, [t['source'] for t in tracks])
        choices = [[t['sha256'], t['qa'].digest, t['proposal'].digest, t['diagnosis'].digest] for t in tracks]
    ranking = {'origin': 'manifest', 'selected': 0, 'editions': [{'edition': job.album_name}]}
    request = pipeline.Request(job.album_name, job.dest_local, sources=job.input_roots, offline=job.offline,
                               drive=job.drive, phone=job.phone_serial, usd_micro=job.usd_cap_micro,
                               backend=job.backend, allow_clean_trim=job.allow_clean_trim,
                               require_metadata=job.require_metadata)
    # Preserve the 24-hex private scoring/checkpoint format without mixing tool jobs
    # into `mr resume` or writing any intermediates outside the sealed scratch root.
    config = {'name': job.album_name, 'job_id': job.job_id, 'choices': choices, 'sources': selected['hashes'],
              'trace': fingerprint([t['agent_record'] for t in tracks])}
    private_id = fingerprint(config)[:24]
    for stage in (pipeline.TAG, pipeline.PUBLISH):
        job.output('commit', private_id, stage)
    job.output('commit', private_id + '.lock')
    for suffix in ('', '-wal', '-shm', '-journal'):
        job.output('commit', 'state.sqlite3' + suffix)

    def recheck():
        dest = safe_path(job.dest_local)
        safe_path(dest.parent / f'.{dest.name}.lock')
        for path in selected['hashes']:
            job.guard(path)
        for track, entry in zip(job.tracks, entries, strict=True):
            job.track(track.track_id)
            if 'apollo_candidate_id' in entry:
                _apollo(state, job, track, entry['apollo_candidate_id'])
            if job.allow_lossy_input:
                continue
            key = entry['recipe_candidate_id']
            if key != 'identity' and not state.full_verdict(job, track.track_id, key):
                raise ToolError('AUDIO_QA_REQUIRED', f'{track.track_id}: full listen no longer valid')
            if 'preview_candidate_id' in entry:
                _preview(state, job, track, entry['preview_candidate_id'])

    with State(job.output('commit')) as private, private.run(config) as release:
        if job.allow_lossy_input:
            return pipeline.finalize_companions(private, release, request, tracks, tool_ledger=(state, job.job_id),
                                                before_publish=recheck, publish=publish)
        return pipeline.finalize_album(private, release, request, tracks, choices, plan, root, ranking, selected,
                                       tool_ledger=(state, job.job_id), before_publish=recheck, publish=publish)


def commit_album(state: ToolState, job: Job, *, plan: list[dict], publish: bool = True) -> dict:
    """Verify one entry per track, then publish the reviewed masters or stage privately with publish=false."""
    from rnext.album import pipeline
    for entry in plan:
        if job.allow_lossy_input:
            if set(entry) != {'track_id', 'apollo_candidate_id'}:
                raise ToolError('INVALID_ARGUMENT', 'companion-only plans accept only Apollo candidate IDs')
        elif 'recipe_candidate_id' not in entry:
            raise ToolError('INVALID_ARGUMENT', 'a lossless job requires a master slot for every track')
    by_id = {entry['track_id']: entry for entry in plan}
    if len(by_id) != len(plan) or set(by_id) != {t.track_id for t in job.tracks}:
        raise ToolError('INVALID_ARGUMENT', 'plan must cover every job track exactly once')
    safe_path(job.dest_local)
    with exclusive(job.output('commit.lock')):
        try:
            return _commit(state, job, [by_id[t.track_id] for t in job.tracks], publish)
        except pipeline.FidelityError as exc:
            raise ToolError('HALLUCINATION_GATE_FAILED', str(exc)) from exc
        except quality.SafetyError as exc:
            raise ToolError('SAFETY_RAIL_FAILED', str(exc)) from exc
        except pipeline.MetadataRequired as exc:
            raise ToolError('METADATA_REQUIRED', str(exc)) from exc
