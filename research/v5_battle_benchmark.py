"""Paired offline album battle. No reference channel or case IDs enter the proxy.

PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python research/v5_battle_benchmark.py \
    --manifest data/declipping/benchmark-manifest.json [--jobs 3]

Only committed, reopened FLACs are scored. Offline mock verdicts are NOT
listening evidence; the deterministic proxy is not an LLM mastering pilot.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib import metadata, util
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from research import v4_fidelity
from research.bench_declipping import _digest, reconstruction_metrics
from research.v4_album_benchmark import DOCS, ROOT, _albums
from rnext import features
from rnext.album import quality
from rnext.album.pcm import decode
from rnext.album.store import inventory
from rnext.tools.handlers import call_tool

ARMS = ('v4-factory', 'v5-rust', 'v5-agent-proxy')
SCHEDULES = ('v5_tuned', 'v4_default')
TRIALS = (*SCHEDULES, 'composite')
COMPOSITE_STRENGTH = .05
COMPARATORS = {'baseline': 'baseline', 'A-SPADE': 'aspade', 'SS-PEW': 'SS_PEW'}
SCALES = (512, 2048, 8192)
METRICS = (*v4_fidelity.METRICS, 'lsd_db', 'band_rms_gap_db', 'r128_lufs', 'r128_tp_dbtp')
FLOORS = {'damaged': 19.364, 'holdout': 17.287}


def perceptual_audit():
    """Inspect PATH and the running Python environment; never execute an unknown hit."""
    binaries = [k for k in ('peaq', 'peaqb', 'gstpeaq', 'visqol', 'visqol_cli') if shutil.which(k)]
    modules = [k for k in ('peaq', 'pypeaq', 'visqol', 'pyvisqol') if util.find_spec(k)]
    packages = sorted(d.name for d in metadata.distributions()
                      if any(k in d.name.lower() for k in ('peaq', 'visqol')))
    if binaries or modules or packages:
        raise RuntimeError(f'PEAQ/ViSQOL installation needs verification: {binaries=}, {modules=}, {packages=}')
    return {'available': False, 'reason': 'no verified PEAQ/ViSQOL binary installed', 'fabricated': False}


def write_results(out, name, rows, summary):
    """Publish only bounded tables, not scratch jobs, filenames or audio."""
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    with (out / f'{name}-cases.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / f'{name}-summary.json').write_text(text, encoding='utf8')


def r128(path):
    """Read integrated LUFS and true peak from FFmpeg ebur128's delivery summary."""
    meter = features.lufs(path, timeout=120)
    result = {'r128_lufs': meter['lufs'], 'r128_tp_dbtp': meter['tp_peak_dbfs']}
    if not all(v is not None and np.isfinite(v) for v in result.values()) or result['r128_tp_dbtp'] > -1:
        raise ValueError(f'invalid delivery meter: {result}')
    return result


class OfflineAlbum:
    """One sealed, local-only album. All calls go through the CLI/MCP dispatcher."""

    def __init__(self, source, root):
        self.work = root / 'state'
        self.dest = root / 'release'
        job = call_tool('init_job', dict(album_name='Offline - Benchmark', input_roots=[str(source)],
                                        dest_local=str(self.dest), backend='rust', offline=True,
                                        drive=False, usd_cap_micro=0), self.work)
        self.job = job['job_id']
        self.tracks = self.call('analyze_album')['tracks']

    def call(self, name, **fields):
        return call_tool(name, dict(job_id=self.job, **fields), self.work)

    def render(self, track_id, *steps):
        return self.call('render_candidate', track_id=track_id, scope='full', steps=list(steps))

    def listen(self, candidate):
        result = self.call('compare_candidates', track_id=candidate['track_id'], source_full=True,
                           candidates=[candidate['candidate_id']], listen=True)
        if (result['scope'] != 'full' or result['status'] != 'offline_mock' or result['is_evidence']
                or result['usd_micro'] or result['source_sha256'] != candidate['source_sha256']
                or result['comparisons'][0]['sha256'] != candidate['sha256']):
            raise ValueError('invalid full-track offline comparison')
        return result['accepted']

    def commit(self, plan):
        result = self.call('commit_album', plan=plan)
        if not result['published']:
            raise ValueError('no release')
        return verify_release(self.dest, result, len(self.tracks))


def verify_release(dest, result, count):
    """Require local delivery, the complete checksummed inventory and all album rails."""
    files = inventory(dest)
    checks = {line[66:]: line[:64] for line in (dest / 'SHA256SUMS').read_text().splitlines()}
    if result['delivery']['local']['verified_files'] != len(files):
        raise ValueError('incomplete local verification')
    del files['SHA256SUMS']
    if files != checks or result['exposure_micro'] != {'USD': 0, 'CU': 0}:
        raise ValueError('release hash or spend mismatch')
    report = json.loads((dest / 'report.json').read_text())
    if (len(report['tracks']) != count or len(report['boundaries']) != count - 1
            or report['new_edge_clicks'] or not report['max_tp_dbtp'] <= -1
            or not report['arc_drift_lu'] <= quality.MAX_ARC_LU
            or any(report['spend_or_reserved_micro'].values())
            or any(t['accepted'] and t['critic']['status'] != 'offline_mock' for t in report['tracks'])):
        raise ValueError('offline album safety violation')
    return report


def _auto(source, root, backend):
    dest = root / 'release'
    command = [str(ROOT / 'mr'), 'add-album', 'SQAM - Benchmark', '--auto', '--backend', backend,
               '--offline', '--json', '--source', str(source), '--out', str(dest), '--work-dir', str(root / 'state')]
    proc = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True, timeout=7200)
    report = verify_release(dest, json.loads(proc.stdout), 10)
    schedule = 'v5_tuned' if backend == 'rust' else 'v4_default'
    for t in report['tracks']:
        if t['accepted'] and t['proposal']['repair'].get('schedule', 'v4_default') != schedule:
            raise ValueError(f'unexpected {backend} schedule')
    return report


def _proxy_trial(album, profile, x, schedule, *, composite=False):
    steps = [dict(tool='declip', params={'schedule': schedule})]
    if composite:
        steps.append(dict(tool='transient_expand', params={'strength': COMPOSITE_STRENGTH}))
    trial = album.render(profile['track_id'], *steps)
    approved = album.listen(trial)
    y, sr = decode(trial['path'])
    if sr != profile['sr'] or x.shape != y.shape:
        raise ValueError('candidate alignment changed')
    # Pre-screen on the very same gain basis as quality.verify. The independent
    # commit still has final veto; never score a rejected or uncommitted trial.
    d = profile['dynamics']
    failures, measures = quality._limits(x, y / 10**(trial['output_gain_db'] / 20), sr,
                                         dict(lufs_i=d['lufs'], tp_dbfs=d['tp_dbfs'], correlation=None),
                                         preserve_gain=True)
    if composite and trial['metrics']['pumping_p95_db'] > 2:
        failures.append('pumping')
    if not approved or trial['no_op'] or trial['metrics']['tp_dbfs'] > -1:
        failures.append('listen_or_render')
    # Lower normalized L1 at fixed L2 favours sparse tonal reconstructions
    # over the broadband energy of residual clipping. No reference or split.
    spectrum = v4_fidelity._spectrum(y[:, 0].astype(np.float64), 2048)
    cost = float(spectrum.sum() / np.linalg.norm(spectrum))
    return dict(candidate_id=trial['candidate_id'], schedule=schedule, cost=cost,
                rejection=','.join(failures), change_lu=measures['change_lu'])


def _select(album, profile, x):
    trials = {k: _proxy_trial(album, profile, x, k) for k in SCHEDULES}
    safe = [v for v in trials.values() if not v['rejection']]
    # One last full render, strictly before commit. Only a separately diagnosed
    # limiter permits the RMS-anchored composite; never rewrite a sealed trial.
    if (profile['dynamics']['limited_evidence']
            and all(v['rejection'] == 'dynamic_arc' for v in trials.values())):
        best = min(trials.values(), key=lambda v: v['cost'])
        extra = _proxy_trial(album, profile, x, best['schedule'], composite=True)
        trials['composite'] = extra
        if not extra['rejection']:
            safe.append(extra)
    key = min(safe, key=lambda v: v['cost'])['candidate_id'] if safe else 'identity'
    return key, trials


def _proxy(source, root):
    album = OfflineAlbum(source, root)
    plan, audit = [], []
    for t in album.tracks:
        selected, trials = 'identity', {}
        if t['clip_diagnosis']['hard_clip_evidence']:
            x, _ = decode(source / t['filename'])
            selected, trials = _select(album, t, x)
        plan.append(dict(track_id=t['track_id'], recipe_candidate_id=selected))
        audit.append(trials)
    return album.commit(plan), audit


def _deliver(task):
    arm, level, source, root = task
    print(f'{arm}/{level}: start', flush=True)
    if arm == 'v5-agent-proxy':
        report, audit = _proxy(source, root)
    else:
        report = _auto(source, root, 'python' if arm == 'v4-factory' else 'rust')
        audit = [{} for _ in report['tracks']]
    print(f"{arm}/{level}: {sum(t['accepted'] for t in report['tracks'])}/10 repairs", flush=True)
    return report, audit


def fidelity(ref, actual, sr):
    """v4 errors, log-magnitude distance and third-octave gap, one common gain."""
    scores = reconstruction_metrics(ref, actual)
    y = actual.astype(np.float64) * scores['gain_to_clean']
    x = ref.astype(np.float64)
    distances = []
    for n in SCALES:
        a, b = (np.maximum(v4_fidelity._spectrum(v[:, 0], n), 1e-6) for v in (x, y))
        distances.append(np.sqrt(np.mean((20 * np.log10(a / b))**2, axis=0)).mean())
    gap = np.subtract(features.band_rms_db(x, sr), features.band_rms_db(y, sr))
    return {'sdr_db': scores['scale_aligned_sdr_db'], **v4_fidelity.compare(ref, actual, sr),
            'lsd_db': float(np.mean(distances)), 'band_rms_gap_db': float(np.mean(abs(gap)))}


def _references(case, pin, prior, x, ref, sr):
    before = reconstruction_metrics(ref, x)['scale_aligned_sdr_db']
    if case['split'] == 'clean_control':
        if not np.array_equal(ref, x):
            raise ValueError('mislabelled control')
        return None, dict.fromkeys(COMPARATORS)
    if abs(before - float(prior['input_sdr_db'])) > 1e-7:
        raise ValueError('incorrect benchmark input')
    gains = {'baseline': float(prior['baseline'])}
    for name in ('A-SPADE', 'SS-PEW'):
        key = COMPARATORS[name]
        spec = case['references'][key]
        if spec['sha256'] != pin['references'][key]['sha256']:
            raise ValueError('reference pin mismatch')
        pcm = v4_fidelity._audio(Path(spec['path']), spec['sha256'], sr)
        if pcm.shape != ref.shape:
            raise ValueError('unaligned external comparison')
        gains[name] = reconstruction_metrics(ref, pcm)['scale_aligned_sdr_db'] - before
        if abs(gains[name] - float(prior[key])) > 1e-7:
            raise ValueError(f'unreconciled {key} reference')
    return before, gains


def _score(groups, releases):
    catalog = json.loads((DOCS / 'declipping-corpus.json').read_text())
    pins = {c['id']: c for c in catalog['cases']}
    prior = {r['recording']: r for r in csv.DictReader((DOCS / 'v4-cases.csv').read_text().splitlines())}
    rows = []
    for level, cases in groups.items():
        for index, case in enumerate(cases):
            key = case['id']
            x, sr = decode(case['degraded']['path'])
            ref = v4_fidelity._audio(Path(case['clean']['path']), case['clean']['sha256'], sr)
            if x.shape != ref.shape or x.shape[1] != 1:
                raise ValueError('unaligned public mono input')
            before, gains = _references(case, pins[key], prior[key], x, ref, sr)
            for arm in ARMS:
                report, files, audit = releases[arm, level]
                t = report['tracks'][index]
                path = files[index]
                y, rate = decode(path)
                same = bool(np.array_equal(y, x))
                if (sr != rate or y.shape != x.shape or t['source_sha256'] != case['degraded']['sha256']
                        or same != t['qc']['bit_exact_pcm'] or (before is None and
                        (not same or t['accepted'] or report['album_gain_db'] != 0))):
                    raise ValueError(f'format, order or clean-control violation: {arm}/{key}')
                schedule = 'identity'
                if t['accepted']:
                    schedule = (t['agent_trace']['steps'][0]['params']['schedule'] if arm == 'v5-agent-proxy'
                                else t['proposal']['repair'].get('schedule', 'v4_default'))
                metrics = fidelity(ref, y, sr)
                delta = metrics['sdr_db'] - before if before is not None else None
                row = dict(arm=arm, recording=key, split=case['split'], schedule=schedule,
                           repaired=t['accepted'], bit_exact_pcm=same, album_gain_db=report['album_gain_db'],
                           tp_dbtp=t['qc']['tp_dbtp'], input_sdr_db=before, delta_sdr_db=delta,
                           ss_pew_gap_db=delta - gains['SS-PEW'] if delta is not None else None,
                           **gains, **metrics, **r128(path), pcm_sha256=quality.pcm_sha256(y))
                for name in TRIALS:
                    trial = audit[index].get(name, {})
                    for field in ('change_lu', 'cost', 'rejection'):
                        row[name + '_' + field] = trial.get(field)
                row['composite_schedule'] = audit[index].get('composite', {}).get('schedule')
                rows.append(row)
    return rows


def _subset(rows):
    return {'n': len(rows), 'wins': {k: sum(r['delta_sdr_db'] > r[k] for r in rows) for k in COMPARATORS},
            **{'median_' + k: float(np.median([r[k] for r in rows]))
               for k in ('delta_sdr_db', 'sdr_db', *METRICS)}}


def summarize(rows):
    """Gate on unrounded delta SDR; SS-PEW is an explicit escalation target."""
    arms = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        clean = [r for r in group if r['split'] == 'clean_control']
        damaged = [r for r in group if r['split'] != 'clean_control']
        holdout = [r for r in damaged if r['split'] == 'holdout']
        if (len({r['recording'] for r in group}) != 40 or (len(clean), len(damaged), len(holdout)) != (10, 30, 21)
                or any(r['repaired'] or not r['bit_exact_pcm'] or r['album_gain_db'] != 0 for r in clean)):
            raise ValueError(f'incomplete arm or clean regression: {arm}')
        result = {'run': 'full offline 40/40, decoded published FLAC',
                  'clean': {'bit_exact_pcm': sum(r['bit_exact_pcm'] for r in clean),
                            'repairs': sum(r['repaired'] for r in clean), 'album_gain_db': clean[0]['album_gain_db']},
                  'schedules_damaged': dict(Counter(r['schedule'] for r in damaged)),
                  'damaged': _subset(damaged), 'holdout': _subset(holdout),
                  'ss_pew_nonwins_db': {r['recording']: r['ss_pew_gap_db'] for r in damaged if r['ss_pew_gap_db'] <= 0}}
        if arm == 'v5-agent-proxy':
            result['trial_outcomes'] = {trial: dict(Counter(r[trial + '_rejection'] or 'eligible'
                                                          for r in damaged if r[trial + '_cost'] is not None))
                                        for trial in TRIALS}
        arms[arm] = result
    pinned = json.loads((DOCS / 'v4-albums.json').read_text())
    for key, old in [('damaged', 'damaged'), ('holdout', 'all_holdout_levels')]:
        measured = arms['v4-factory'][key]
        if (abs(measured['median_delta_sdr_db'] - pinned[old]['median_delta_sdr_db']) > 1e-6
                or any(measured['wins'][k] != pinned[old]['wins'][v] for k, v in COMPARATORS.items())):
            raise ValueError('v4 CLI does not reproduce the pinned benchmark')
    exact_floors = {k: arms['v4-factory'][k]['median_delta_sdr_db'] for k in FLOORS}
    for arm in ARMS[1:]:
        result = arms[arm]
        result['exact_v4_floor_passed'] = all(result[k]['median_delta_sdr_db'] >= exact_floors[k] for k in FLOORS)
        result['rounded_floor_passed'] = all(result[k]['median_delta_sdr_db'] >= v for k, v in FLOORS.items())
        # Owner decision (2026-12-20): gate against the exact unrounded v4-factory median
        # while retaining the original rounded_floor_passed flag and 26/30 SS-PEW disclosure.
        result['sdr_gate_passed'] = result['exact_v4_floor_passed']
        result['ss_pew_target_met'] = result['damaged']['wins']['SS-PEW'] >= 28
    return {'arms': arms, 'sdr_floors_db': FLOORS, 'exact_v4_floors_db': exact_floors,
            'rounded_floor_passed': all(arms[a]['rounded_floor_passed'] for a in ARMS[1:]),
            'sdr_gate_passed': all(arms[a]['sdr_gate_passed'] for a in ARMS[1:]),
            'ss_pew_release_decision_needed': [a for a in ARMS[1:] if not arms[a]['ss_pew_target_met']]}


def validate(manifest, out, jobs=3):
    """Render four pinned albums per arm before exposing any clean waveform for scoring."""
    audit = perceptual_audit()
    groups = _albums(manifest)
    with TemporaryDirectory(prefix='mr-battle-') as directory:
        root = Path(directory)
        tasks = []
        for level, cases in groups.items():
            source = root / 'inputs' / level
            source.mkdir(parents=True)
            for i, case in enumerate(cases, 1):
                copied = source / f'{i:03d}.wav'
                shutil.copyfile(case['degraded']['path'], copied)
                if _digest(copied) != case['degraded']['sha256']:
                    raise ValueError('source changed during staging')
            tasks.extend((arm, level, source, root / arm / level) for arm in ARMS)
        releases = {}
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for task, (report, trials) in zip(tasks, pool.map(_deliver, tasks), strict=True):
                arm, level, _, base = task
                files = sorted((base / 'release').glob('*.flac'))
                if len(files) != 10:
                    raise ValueError('incomplete release')
                releases[arm, level] = report, files, trials
        rows = _score(groups, releases)
    summary = {'corpus_sha256': _digest(DOCS / 'declipping-corpus.json'),
               'comparators': 'baseline: pinned v4-cases.csv; A-SPADE and SS-PEW: hash-checked supplied PCM',
               'metric': 'scalar-aligned decoded SDR minus input SDR (dB); no time shift; strict paired wins',
               'fidelity': 'v4 50 ms envelope p95, spectral convergence and first differences; same aligned gain. '
                           'LSD: mean frame RMS log magnitude error (dB), -120 dB floor, Hann 512/2048/8192, '
                           '75% overlap. Mean absolute 30-band RMS gap. FFmpeg ebur128 on unscaled FLAC.',
               'proxy': 'NON-LLM; minimum STFT L1/L2 over safe full declips, tuned on ties. If both fail '
                        'dynamic_arc and limiting is diagnosed, retry the sparser schedule once with '
                        f'transient_expand strength={COMPOSITE_STRENGTH}, otherwise keep identity if none safe.',
               'audio_qa': {'status': 'offline_mock', 'is_evidence': False, 'native_listening': False},
               'PEAQ': audit, **summarize(rows)}
    write_results(out, 'battle', rows, summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/declipping/benchmark-manifest.json')
    parser.add_argument('--out', type=Path, default=DOCS / 'v5')
    parser.add_argument('--jobs', type=int, default=3)
    result = validate(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['sdr_gate_passed']:
        raise SystemExit('decoded SDR gate failed; see battle-cases.csv')
