"""Held-out stereo loudness-war and codec fixtures through offline Tool API delivery.

PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python research/v5_mixed_benchmark.py
The musical patterns are synthesized, not recordings of a real album. The
lossy generations are genuine libmp3lame encodes decoded back to PCM24 FLAC.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from mutagen.flac import FLAC
import numpy as np
from scipy import ndimage, signal

from research.v5_battle_benchmark import DOCS, OfflineAlbum, r128, write_results
from rnext.album import quality
from rnext.album.pcm import decode, write_flac24
from rnext.album.store import inventory
from rnext.cloud.metrics import sha256_file
from rnext.dsp import hf_preview, stereo_safety
from rnext.dsp.multiband_expand import ANCHOR_DB
from rnext.tools import diagnosis
from rnext.tools.manifest import ToolError

SR = 48000
SECONDS = 6  # two complete TT DR blocks, not a single-block estimate


@dataclass(frozen=True)
class Case:
    kind: str
    seed: int
    bpm: int
    phase_double: bool = False


# Separate development phase-double stress test (ITD veto) from the held-out
# album of panned instrument stems. Neither set is used for declipper tuning.
CASES = (Case('dense_clean', 71101, 126), Case('dense_clean', 71102, 160),
         Case('lossy', 71103, 116), Case('lossy', 71104, 148),
         Case('composite', 71105, 112), Case('composite', 71106, 144),
         Case('brickwall', 71107, 120), Case('brickwall', 71108, 152))
STRENGTH = .31


def music(case, seconds=SECONDS):
    """Stereo rhythm bed and drum bus: shifting power chords, kick and backbeat."""
    rng = np.random.default_rng(case.seed)
    t = np.arange(round(seconds * SR))[:, None] / SR
    beat = (t + .11) * case.bpm / 60
    age = (beat % 1) * 60 / case.bpm
    root = np.choose((beat.astype(int) // 2) % 4, [98., 123.47, 110., 82.4])
    p = 2 * np.pi * np.cumsum(root, axis=0) / SR
    noise = .8 * rng.normal(size=t.shape) + .55 * rng.normal(size=(len(t), 2))
    if case.phase_double:
        chord = np.sin(p + [0., .53]) + .53 * np.sin(1.5 * p + [.23, .84])
    else:
        chord = np.sin(p) * [1., .52] + np.sin(1.5 * p + .23) * [.44, .94]
    guitar = .37 * np.tanh(1.6 * chord)
    bed = guitar * (.8 + .2 * np.cos(2 * np.pi * beat)) + .26 * np.sin(.5 * p) + .02 * noise
    kick = (np.sin(2 * np.pi * (58 * age + 1.4 * (1 - np.exp(-age / .012))))
            + .24 * signal.lfilter([.25, .5, .25], [1], noise, axis=0)) * np.exp(-age / .022)
    drums = 1.15 * kick + .3 * noise * np.exp(-age / .016) * (np.floor(beat) % 2)
    if case.bpm >= 140:
        # An off-beat hi-hat and half-time snare pattern on the faster tracks.
        hats = signal.lfilter([1., -1.], [1.], noise, axis=0)
        drums = (kick + .35 * noise * np.exp(-age / .02) * (np.floor(beat) % 4 == 2)
                 + .12 * hats * np.exp(-((beat + .5) % 1) * 40))
    return bed, drums


def fixture(case, seconds=SECONDS):
    """Make a new stereo mix; only composites get sample-wise hard clipping."""
    bed, drums = music(case, seconds)
    if case.kind in ('dense_clean', 'lossy'):
        x = .73 * bed / abs(bed).max()
    elif case.kind in ('brickwall', 'composite'):
        bus = 2.5 * (bed + drums)
        # Stereo-linked feed-forward limiter. Every local maximum in the
        # smoothing window covers the current sample: the envelope never
        # underestimates the peak, yet need not create any flat PCM plateaus.
        span = round(.0015 * SR)
        peak = ndimage.maximum_filter1d(abs(bus).max(axis=1), 2 * span + 1)
        envelope = ndimage.uniform_filter1d(peak, span)
        x = .46 * bus / np.maximum(1., envelope[:, None])
        if case.kind == 'composite':
            x = np.clip(x, -.45, .45)
    else:
        raise ValueError(f'unknown fixture: {case.kind}')
    fade = np.sin(np.linspace(0., np.pi / 2, SR // 1000))[:, None] ** 2
    x[:len(fade)] *= fade
    x[-len(fade):] *= fade[::-1]
    return np.ascontiguousarray(x)


def build_sources(root, cases=CASES, seconds=SECONDS):
    """Write PCM24 inputs only under source/, keeping the MP3 intermediates out."""
    source = root / 'source'
    source.mkdir()
    for i, case in enumerate(cases, 1):
        x = fixture(case, seconds)
        if case.kind == 'lossy':
            encoded = root / f'{i}.mp3'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-f', 'f32le', '-ar', str(SR),
                            '-ac', '2', '-i', '-', '-c:a', 'libmp3lame', '-b:a', '96k', '-cutoff', '14000',
                            str(encoded)], input=x.astype('<f4').tobytes(), check=True, timeout=60)
            decoded, sr = decode(encoded)
            if sr != SR or x.shape != decoded.shape or np.array_equal(x, decoded):
                raise ValueError('invalid MP3 round trip')
            x = decoded
        write_flac24(source / f'{i:03d}.flac', x, SR)
    return source


def check_profile(case, t):
    """Do not count an undiagnosed positive or a damaged negative as a fixture."""
    dynamics, clip = t['dynamics'], t['clip_diagnosis']
    limited = case.kind in ('brickwall', 'composite')
    if (t['channels'] != 2 or t['sr'] != SR or t['bits'] != 24 or clip['has_persistent_dc']
            or clip['hard_clip_evidence'] != (case.kind == 'composite')
            or dynamics['limited_evidence'] != limited or t['v5_preserve'] == limited
            or t['transcode_screen']['flagged'] != (case.kind == 'lossy')):
        raise ValueError(f'fixture diagnosis mismatch: {case}, {clip}, {dynamics}, {t["transcode_screen"]}')
    if case.kind == 'dense_clean' and not (dynamics['dr14'] < 7 and dynamics['crest_db'] < 10.5
                                           and dynamics['lufs'] > -14
                                           and dynamics['near_ceiling_density'] < diagnosis.LIMITED_CEILING_DENSITY):
        raise ValueError(f'insufficiently dense control: {case}, {dynamics}')


def _adversarial(album):
    # Even a reviewed no-op must not authorize these tools on a preserve track.
    clean = next(t for t in album.tracks if t['v5_preserve'])
    refused = []
    for tool, params in [('declip', {'iterations': 100}), ('transient_expand', {'strength': 0.})]:
        row = album.render(clean['track_id'], dict(tool=tool, params=params))
        if not row['no_op'] or not album.listen(row):
            raise ValueError('expected reviewed no-op for preserve challenge')
        plan = [dict(track_id=t['track_id'], recipe_candidate_id=(row['candidate_id'] if t == clean else 'identity'))
                for t in album.tracks]
        try:
            album.call('commit_album', plan=plan)
        except ToolError as exc:
            if exc.code != 'UNSUPPORTED_EDIT' or album.dest.exists():
                raise
            refused.append(tool)
        else:
            raise ValueError(f'published an unsupported edit: {tool}')
    return refused


def _recipe(album, t):
    key = t['track_id']
    entry = dict(track_id=key, recipe_candidate_id='identity')
    if t['dynamics']['limited_evidence']:
        steps = []
        if t['clip_diagnosis']['hard_clip_evidence']:
            steps.append(dict(tool='declip', params={'schedule': 'v5_tuned', 'iterations': 100}))
        steps.append(dict(tool='transient_expand', params={'strength': STRENGTH}))
        candidate = album.render(key, *steps)
        if candidate['no_op'] or not album.listen(candidate):
            raise ValueError(f'{key}: no reviewed full repair')
        entry['recipe_candidate_id'] = candidate['candidate_id']
    else:
        screen = t['transcode_screen']
        # Challenge a known full-band source even with a supplied cutoff. Lossy
        # inputs must get their observed edge from the production screener.
        params = {} if screen['flagged'] else {'cutoff_hz': 14000}
        preview = album.render(key, dict(tool='hf_preview', params=params))
        if screen['flagged']:
            if (preview['bypassed'] or not preview['synthesized_hf_band'] or not preview['is_generative_preview']
                    or not preview['not_original_restoration'] or len(preview['preview_artifacts']) != 3):
                raise ValueError('missing isolated synthesized band')
            entry['preview_candidate_id'] = preview['candidate_id']
        elif (not preview['bypassed'] or preview['synthesized_hf_band'] or preview['is_generative_preview']
              or not preview['not_original_restoration'] or preview['path'] or preview['preview_artifacts']
              or preview['candidate_id'] or preview['reason'] != 'fullband_hf_already_present'):
            raise ValueError('full-band bypass emitted a derivative')
    return entry


def verify_preview(directory, source, paths, cutoff):
    """Check the two published FLACs, provenance and additive PCM down to one LSB."""
    files = {role: directory / name for role, name in paths.items()}
    if (set(files) != {'derivative_flac', 'synthesized_band_only_flac', 'sidecar_json'}
            or any(path.parent != directory / 'previews' for path in files.values())):
        raise ValueError('unisolated HF companions')
    side = json.loads(files['sidecar_json'].read_text())
    digest = sha256_file(source)
    if (side['schema'] != 'e7-bwe-preview-sidecar/v1' or side['source_sha256'] != digest
            or side['observed_cutoff_hz'] != cutoff or not side['synthesized_hf_band']
            or not side['is_generative_preview'] or not side['not_original_restoration']
            or side['files'] != {k: v.name for k, v in files.items()}):
        raise ValueError('incorrect preview provenance')
    expected = {'SYNTHESIZED_HF_BAND': 'true', 'OBSERVED_CUTOFF_HZ': f'{cutoff:.1f}',
                'IS_GENERATIVE_PREVIEW': 'true', 'NOT_ORIGINAL_RESTORATION': 'true',
                'ENHANCE_OPT_IN_DERIVATIVE': 'true', 'MR_SYNTHESIZED_HF': '1', 'SOURCE_SHA256': digest,
                'BWE_ARM': hf_preview.ARM, 'CASE_ID': side['case_id']}
    x, sr = decode(source)
    decoded = []
    for role, tag, checksum in [('derivative_flac', 'bwe_preview_derivative', 'derivative_sha256'),
                                ('synthesized_band_only_flac', 'synthesized_band_only', 'synthesized_band_sha256')]:
        tags = FLAC(files[role])
        payload = dict(expected, BWE_TRACK_ROLE=tag)
        y, rate = decode(files[role])
        if (rate != sr or y.shape != x.shape or sha256_file(files[role]) != side[checksum]
                or any(tags.get(k) != [v] for k, v in payload.items()) or payload != side['tags'][role]):
            raise ValueError(f'invalid preview audio or E7 tags: {role}')
        decoded.append(y.astype(np.float64))
    preview, band = decoded
    if not np.array_equal(preview, x + band) or not np.any(band):
        raise ValueError('preview is not exactly source + non-empty band')
    # Projection of the PCM24 rounding residual cannot exceed half an LSB RMS.
    spectrum = np.fft.rfft(band, axis=0)
    spectrum[np.fft.rfftfreq(len(x), 1 / sr) > cutoff] = 0
    leak = float(np.sqrt(np.mean(np.fft.irfft(spectrum, n=len(x), axis=0)**2)))
    if not leak <= quality.LSB / 2:
        raise ValueError(f'observed band changed: {leak}')
    return leak


def check_rails(row):
    """Every positive must clear both UDN-1 bounds, never an album average."""
    if (not -.02 <= row['corr_delta'] <= .02 or not row['spectral_drift_db'] <= ANCHOR_DB
            or not row['pumping_p95_db'] <= 2 or not row['tp_dbtp'] <= -1 or row['clips'] or row['spikes']):
        raise ValueError(f'stereo safety rail failed: {row}')
    if row['limited_evidence']:
        if not (row['repaired'] and not row['bit_exact_pcm']
                and row['dr14_delta'] >= 1.5 and row['crest_delta'] >= 1.5):
            raise ValueError(f'UDN-1 dynamics failed: {row}')
    elif row['repaired'] or not row['bit_exact_pcm']:
        raise ValueError(f'false positive edit: {row}')


def _measure(case, t, source, master, record):
    x, sr = decode(source)
    y, rate = decode(master)
    qc = record['qc']
    if (sr != rate or y.shape != x.shape or y.shape != (SECONDS * SR, 2) or qc['short_block_estimate']
            or t['sha256'] != record['source_sha256'] or sha256_file(source) != t['sha256']
            or quality.pcm_sha256(y) != qc['pcm_sha256'] or 'MR_SYNTHESIZED_HF' in FLAC(master)):
        raise ValueError('changed source, misaligned master or HF contamination')
    dynamics = t['dynamics']
    limited = dynamics['limited_evidence']
    row = dict(kind=case.kind, seed=case.seed, bpm=case.bpm, limited_evidence=limited,
               near_ceiling_density=dynamics['near_ceiling_density'], dr14=dynamics['dr14'],
               crest_db=dynamics['crest_db'], supported_masked=t['clip_diagnosis']['supported_masked'],
               repaired=record['accepted'], bit_exact_pcm=bool(np.array_equal(x, y)),
               tp_dbtp=qc['tp_dbtp'], **diagnosis.metrics(x, y, sr), **r128(master),
               pcm_sha256=qc['pcm_sha256'], synthesized_hf_band=record['synthesized_hf_band'],
               cutoff_hz=t['transcode_screen']['cutoff_hz'], observed_band_leak_rms=None)
    check_rails(row)
    if limited:
        metrics = record['proposal']['metrics']['stereo_safety']
        gates = stereo_safety.check_stereo_safety_gates(metrics, is_defect=True, require_pre_gain=False)
        if not gates['passed']:
            raise ValueError(f'E4 regression: {gates}')
    if row['synthesized_hf_band'] != (case.kind == 'lossy'):
        raise ValueError('missing or incorrect preview badge in report.json')
    if row['synthesized_hf_band']:
        row['observed_band_leak_rms'] = verify_preview(master.parent, source, record['preview_artifacts'],
                                                       row['cutoff_hz'])
    return row


def validate(out):
    """Exercise mixed album decisions, joins, listening, tagging, publication and reopening."""
    with TemporaryDirectory(prefix='mr-mixed-') as tmp:
        root = Path(tmp)
        source = build_sources(root)
        album = OfflineAlbum(source, root)
        for case, track in zip(CASES, album.tracks, strict=True):
            check_profile(case, track)
        refused = _adversarial(album)
        plan = [_recipe(album, t) for t in album.tracks]
        report = album.commit(plan)
        masters = sorted(album.dest.glob('*.flac'))
        rows = [_measure(case, t, source / t['filename'], master, rec) for case, t, master, rec in
                zip(CASES, album.tracks, masters, report['tracks'], strict=True)]
        previews = sum(r['synthesized_hf_band'] for r in rows)
        html = (album.dest / 'report.html').read_text()
        if (html.count('>synthesized_hf_band</code>') != previews
                or len(inventory(album.dest / 'previews')) != 3 * previews
                or report['album_gain_db'] != 0 or not all(s['stereo']['passed'] for s in report['boundaries'])):
            raise ValueError('invalid preview isolation, album gain or stereo joins')
    positives = [r for r in rows if r['limited_evidence']]
    controls = [r for r in rows if r['kind'] == 'dense_clean']
    summary = {'source': 'held-out synthetic stereo rhythm patterns, linked brickwall limiting, '
                         'composite hard clips, dense controls and libmp3lame 96k transcodes',
               'sample_rate': SR, 'seconds': SECONDS, 'strength': STRENGTH, 'audio_qa': 'offline_mock',
               'counts': dict(Counter(r['kind'] for r in rows)),
               'udn1': {'min_dr14_delta_db': min(r['dr14_delta'] for r in positives),
                        'min_crest_delta_db': min(r['crest_delta'] for r in positives),
                        'dense_clean_bit_exact': sum(r['bit_exact_pcm'] for r in controls),
                        'false_positive_edits': sum(r['repaired'] for r in controls)},
               'unsupported_edit_rejections': refused,
               'max_abs_corr_delta': max(abs(r['corr_delta']) for r in rows),
               'max_anchor_db': max(r['spectral_drift_db'] for r in rows),
               'max_pumping_p95_db': max(r['pumping_p95_db'] for r in rows),
               'boundaries': len(report['boundaries']), 'new_edge_clicks': report['new_edge_clicks'],
               'max_tp_dbtp': report['max_tp_dbtp'], 'album_gain_db': report['album_gain_db'],
               'arc_drift_lu': report['arc_drift_lu'], 'fullband_bypasses': len(controls),
               'additive_tagged_previews': previews, 'max_observed_band_leak_rms': max(
                   r['observed_band_leak_rms'] for r in rows if r['synthesized_hf_band'])}
    write_results(out, 'mixed', rows, summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DOCS / 'v5')
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2, allow_nan=False))
