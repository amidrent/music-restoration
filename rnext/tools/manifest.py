"""Sealed job settings, authorized paths and hash-bound scratch records in the album WAL."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from rnext.album import critic, quality
from rnext.album.store import MAX_USD_MICRO, State, canonical, exclusive, fingerprint, sha256_file
from rnext.dsp.stems import STEM_ORDER


class ToolError(ValueError):
    """A public, transport-independent error. Messages must not contain credentials."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def safe_path(value: str | Path) -> Path:
    """Reject traversal and every link component, including dangling and in-root links."""
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts or '\0' in str(path):
        raise ToolError('PATH_FORBIDDEN', 'expected an absolute path without traversal')
    try:
        if any(part.is_symlink() for part in (*reversed(path.parents), path)) or path.resolve() != path:
            raise ToolError('PATH_FORBIDDEN', 'symbolic links are forbidden')
    except (OSError, RuntimeError) as exc:
        raise ToolError('PATH_FORBIDDEN', 'cannot resolve path safely') from exc
    return path


def work_root(path: Path) -> Path:
    """Resolve a CLI-relative work directory without normalizing away traversal."""
    return safe_path(Path(path).expanduser().absolute())


def _identifier(value: str) -> str:
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', value):
        raise ToolError('PATH_FORBIDDEN', 'expected an opaque identifier, not a path')
    return value


@dataclass(frozen=True)
class Track:
    track_id: str
    path: str
    sha256: str
    codec: str
    sr: int
    channels: int
    bits: int
    duration_s: float
    original_mp3_path: str | None = None
    original_mp3_sha256: str | None = None
    staging_pcm_sha256: str | None = None

    def public(self) -> dict:
        return {'filename': Path(self.original_mp3_path or self.path).name,
                **{k: v for k, v in asdict(self).items() if v is not None
                   and k not in ('path', 'codec', 'original_mp3_path')}}


@dataclass(frozen=True)
class Job:
    job_id: str
    album_name: str
    input_roots: tuple[str, ...]
    dest_local: str
    scratch_root: str
    offline: bool
    drive: bool
    phone_serial: str | None
    usd_cap_micro: int
    allow_clean_trim: bool
    require_metadata: bool
    enable_colab: bool
    cu_cap_micro: int
    backend: str
    tracks: tuple[Track, ...]
    allow_lossy_input: bool = False
    second_critic: str | None = None

    @classmethod
    def from_manifest(cls, data):
        return cls(**{**data, 'tracks': tuple(Track(**t) for t in data['tracks']),
                      'input_roots': tuple(data['input_roots'])})

    @property
    def colab(self):
        from rnext.plugins.colab import ColabPlugin
        return ColabPlugin(self.enable_colab, self.cu_cap_micro, offline=self.offline)

    def guard(self, path: str | Path, *, output: bool = False) -> Path:
        """Inputs may also be in an authorized root. Outputs are scratch-only."""
        path = safe_path(path)
        if path.is_relative_to(self.scratch_root):
            return path
        if not output and any(path.is_relative_to(root) for root in self.input_roots):
            return path
        raise ToolError('PATH_FORBIDDEN', 'path outside the authorized job roots')

    def output(self, *parts: str) -> Path:
        return self.guard(Path(self.scratch_root).joinpath(*parts), output=True)

    def verify(self, path: str, digest: str, *, scratch: bool = False) -> Path:
        file = self.guard(path, output=scratch)
        if not file.is_file() or sha256_file(file) != digest:
            raise ToolError('HASH_MISMATCH', 'pinned audio is missing or changed')
        return file

    def track(self, track_id: str) -> Track:
        _identifier(track_id)
        for track in self.tracks:
            if track.track_id == track_id:
                if self.allow_lossy_input:
                    self.verify(track.original_mp3_path, track.original_mp3_sha256)
                self.verify(track.path, track.sha256, scratch=self.allow_lossy_input)
                return track
        raise ToolError('UNKNOWN_TRACK', 'track not in job')

    def apollo_paths(self, track: Track, candidate_id: str) -> dict[str, Path]:
        base = f'{track.track_id}-{_identifier(candidate_id)}.apollo_rescue'
        return {'derivative_flac': self.output('previews', base + '.flac'),
                'sidecar_json': self.output('previews', base + '.sidecar.json')}

    def stage_mp3(self, track: Track) -> dict:
        """Decode a sealed MP3 once, with no metadata, resampling or implicit channel conversion."""
        source = self.verify(track.path, track.sha256)
        if track.codec != 'mp3' or source.suffix.lower() != '.mp3':
            raise ToolError('UNSUPPORTED_AUDIO', 'companion-only intake requires MP3')
        target = self.output('staging', track.track_id + '.flac')
        target.parent.mkdir(mode=0o700, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = self.guard(Path(tmp) / target.name, output=True)
            try:
                subprocess.run(['ffmpeg', '-nostdin', '-n', '-v', 'error', '-xerror', '-threads', '1',
                                '-fflags', '+bitexact', '-i', str(source), '-map', '0:a:0', '-map_metadata', '-1',
                                '-flags:a', '+bitexact', '-threads', '1', '-c:a', 'flac', '-sample_fmt', 's32',
                                '-bits_per_raw_sample', '24', str(staged)], check=True, capture_output=True,
                               timeout=1800)
                pcm, rate = quality.decode(staged)
            except (subprocess.SubprocessError, ValueError) as exc:
                raise ToolError('UNSUPPORTED_AUDIO', 'cannot decode MP3 to native PCM24') from exc
            if rate != track.sr or pcm.shape[1] != track.channels:
                raise ToolError('PCM_MISMATCH', 'MP3 staging changed the native format')
            self.verify(track.path, track.sha256)
            digest = sha256_file(staged)
            if not target.exists():
                os.link(staged, target)
            self.verify(str(target), digest, scratch=True)
        return {'original_mp3_sha256': track.sha256, 'sha256': digest,
                'staging_pcm_sha256': quality.pcm_sha256(pcm), 'duration_s': len(pcm) / rate}


def apollo_fields(track: Track) -> dict:
    """Derive companion identity only from the sealed source and the pinned model."""
    from rnext.cloud.v6_worker import MODEL_SR, apollo_tags
    tags = apollo_tags(track.sha256)
    return dict(preview_kind='apollo_rescue', is_generative_preview=True, not_original_restoration=True,
                synthesized_codec_rescue=True, source_sha256=track.sha256, resampled_for_apollo=track.sr != MODEL_SR,
                model_sha256=tags['MR_MODEL_SHA256'], model_license=tags['MR_MODEL_LICENSE'],
                attribution=tags['MR_MODEL_ATTRIBUTION'])


def apollo_sidecar(track: Track, row: dict) -> dict:
    """Only allow portable, public fields into the companion sidecar."""
    data = dict(apollo_fields(track), track_id=track.track_id, candidate_id=row['candidate_id'],
                candidate_sha256=row['sha256'], anti_hallucination=row['anti_hallucination'],
                preview_artifacts={k: Path(p).name for k, p in row['preview_artifacts'].items()})
    if track.original_mp3_sha256:
        data.update(original_mp3_sha256=track.original_mp3_sha256, staging_pcm_sha256=track.staging_pcm_sha256)
    return data


class ToolState(State):
    """Keep v5 data separate from v4 jobs and checkpoints, sharing the same spend ledger."""

    def __init__(self, root: Path):
        root = work_root(root)
        for suffix in ('', '-wal', '-shm', '-journal'):
            safe_path(root / ('state.sqlite3' + suffix))
        super().__init__(root)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS tool_jobs (
              job_id TEXT PRIMARY KEY, manifest TEXT NOT NULL, manifest_sha256 TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS seal_tool_jobs BEFORE UPDATE ON tool_jobs
              BEGIN SELECT RAISE(ABORT, 'immutable tool manifest'); END;
            CREATE TABLE IF NOT EXISTS tool_artifacts (
              job_id TEXT, kind TEXT, id TEXT, record TEXT NOT NULL,
              PRIMARY KEY(job_id, kind, id));
            CREATE TABLE IF NOT EXISTS tool_verdicts (
              job_id TEXT, candidate_id TEXT, source_sha256 TEXT, candidate_sha256 TEXT,
              scope TEXT NOT NULL CHECK(scope IN ('excerpt','full')), excerpt_window TEXT NOT NULL,
              model TEXT NOT NULL, request_sha256 TEXT NOT NULL, n_clips INTEGER NOT NULL,
              result TEXT NOT NULL,
              PRIMARY KEY(job_id, candidate_id, source_sha256, candidate_sha256, scope,
                          excerpt_window, model, request_sha256));
        ''')

    def seal(self, **settings) -> dict:
        """Reinitializing identical inputs reuses the same job ID and reservations."""
        cap = settings['usd_cap_micro']
        if type(cap) is not int or not 0 <= cap <= MAX_USD_MICRO:
            raise ToolError('INVALID_ARGUMENT', 'invalid usd_cap_micro')
        if settings['offline']:
            settings['usd_cap_micro'] = 0
        if settings.get('allow_lossy_input') and (settings['offline'] or not settings['enable_colab']):
            raise ToolError('INVALID_ARGUMENT', 'MP3 staging requires an online Colab opt-in')
        if settings.get('second_critic') not in (None, critic.SECOND_MODEL):
            raise ToolError('INVALID_ARGUMENT', 'unsupported second critic')
        # Keep v5 job IDs (and their spend) when all v6 options are at defaults.
        for name in ('allow_lossy_input', 'second_critic'):
            if not settings.get(name):
                settings.pop(name, None)
        job_id = fingerprint(settings)[:32]
        scratch = safe_path(self.root / 'jobs' / job_id / 'scratch')
        scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        manifest = dict(settings, job_id=job_id, scratch_root=str(scratch))
        if settings.get('allow_lossy_input'):
            intake = Job.from_manifest(manifest)
            with exclusive(intake.output('staging.lock')):
                manifest['staging'] = [intake.stage_mp3(t) for t in intake.tracks]
        digest = fingerprint(manifest)
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO tool_jobs VALUES(?,?,?)',
                            (job_id, canonical(manifest), digest))
            if self.db.execute('SELECT manifest_sha256 FROM tool_jobs WHERE job_id=?', (job_id,)).fetchone() != (digest,):
                raise ToolError('MANIFEST_MISMATCH', 'staging changed since this job was sealed')
        job = self.load(job_id)
        return {'job_id': job_id, 'manifest_sha256': digest, 'tracks': [t.public() for t in job.tracks]}

    def load(self, job_id: str) -> Job:
        row = self.db.execute('SELECT manifest,manifest_sha256 FROM tool_jobs WHERE job_id=?',
                              (_identifier(job_id),)).fetchone()
        if row is None:
            raise ToolError('UNKNOWN_JOB', 'no such tool job in this work directory')
        data = json.loads(row[0])
        settings = {k: v for k, v in data.items() if k not in ('job_id', 'scratch_root', 'staging')}
        if (fingerprint(data) != row[1] or data['job_id'] != job_id or fingerprint(settings)[:32] != job_id
                or safe_path(data['scratch_root']) != self.root / 'jobs' / job_id / 'scratch'):
            raise ToolError('MANIFEST_MISMATCH', 'job manifest seal failed')
        staging = data.pop('staging', [])
        job = Job.from_manifest(data)
        if job.allow_lossy_input:
            tracks = []
            for original, staged in zip(job.tracks, staging, strict=True):
                if original.sha256 != staged['original_mp3_sha256']:
                    raise ToolError('MANIFEST_MISMATCH', 'wrong original MP3 binding')
                tracks.append(replace(original, path=str(job.output('staging', original.track_id + '.flac')),
                                      original_mp3_path=original.path, bits=24, codec='flac', **staged))
            job = replace(job, tracks=tuple(tracks))
        return job

    def save_artifact(self, job: Job, kind: str, record: dict) -> None:
        job.verify(record['path'], record['sha256'], scratch=True)
        key = record['stems_artifact_id' if kind == 'stems' else kind + '_id']
        if kind == 'stems' or any(s['tool'] in ('stem_mix', 'apollo_rescue') for s in record.get('steps', [])):
            self.pin(job.job_id, f'{kind}:{key}', record)
        with self.db:
            self.db.execute('INSERT INTO tool_artifacts VALUES(?,?,?,?)',
                            (job.job_id, kind, key, canonical(record)))

    def stem_directory(self, job: Job, track: Track, mode: str) -> Path:
        """Reserve the canonical path for the first mode, including crash replay before registration."""
        rows = self.db.execute("SELECT record FROM tool_artifacts WHERE job_id=? AND kind='stems'", (job.job_id,))
        for raw, in rows:
            saved = json.loads(raw)
            if saved['track_id'] == track.track_id and saved['mode'] != mode:
                return job.output('stems', track.track_id, mode)
        return job.output('stems', track.track_id)

    def artifact(self, job: Job, kind: str, artifact_id: str, track_id: str) -> dict:
        """Resolve opaque IDs against this job, not caller-supplied file names."""
        row = self.db.execute('SELECT record FROM tool_artifacts WHERE job_id=? AND kind=? AND id=?',
                              (job.job_id, kind, _identifier(artifact_id))).fetchone()
        if not row or (record := json.loads(row[0]))['track_id'] != track_id:
            raise ToolError('UNKNOWN_ARTIFACT', f'no such {kind} for this track')
        path = job.verify(record['path'], record['sha256'], scratch=True)
        if kind == 'stems':
            track = job.track(track_id)
            if (record.get('source_sha256') != track.sha256 or record.get('stems_artifact_id') != artifact_id
                    or not self.matches_pin(job.job_id, f'stems:{artifact_id}', record)):
                raise ToolError('HASH_MISMATCH', 'stem source, model or manifest binding changed')
            for stem in STEM_ORDER:
                file = job.verify(record['stem_files'][stem], record['stem_sha256s'][stem], scratch=True)
                if file != path.parent / (stem + '.flac'):
                    raise ToolError('PATH_FORBIDDEN', 'stem outside the pinned separation directory')
        for key, path in record.get('preview_artifacts', {}).items():
            job.verify(path, record['preview_sha256'][key], scratch=True)
        return record

    def save_verdict(self, job: Job, candidates: list[dict], window: dict, result: dict) -> None:
        """Persist one decision per candidate, atomically for a three-way comparison."""
        with self.db:
            for label, candidate in zip('BC', candidates):
                accepted = result['accepted'] and result.get('winner', 'B') == label
                decision = dict(result, accepted=accepted)
                if len(candidates) == 2:
                    decision['candidate_label'] = label
                self.db.execute('INSERT OR REPLACE INTO tool_verdicts VALUES(?,?,?,?,?,?,?,?,?,?)', (
                    job.job_id, candidate['candidate_id'], candidate['source_sha256'], candidate['sha256'],
                    candidate['scope'], canonical(window), result['model'], result['request_sha256'],
                    1 + len(candidates), canonical(decision)))

    def pair_vetoed(self, job: Job, source_sha256: str, candidate_sha256: str) -> bool:
        """Passes are candidate-specific, but every alias of a vetoed full pair is blocked."""
        rows = self.db.execute('''SELECT result FROM tool_verdicts WHERE job_id=? AND scope='full'
            AND source_sha256=? AND candidate_sha256=?''', (job.job_id, source_sha256, candidate_sha256))
        for raw, in rows:
            result = json.loads(raw)
            if critic.listening_veto(result, result.get('candidate_label')):
                return True
        pair = [source_sha256, candidate_sha256]
        return any(pair in answer.get('veto_pairs', ()) for answer in self.answers(job.job_id, 'USD').values())

    def full_verdict(self, job: Job, track_id: str, candidate_id: str) -> dict | None:
        """Only an exact, verified, single-candidate full listen can authorize publication."""
        track = job.track(track_id)
        candidate = self.artifact(job, 'candidate', candidate_id, track_id)
        if (candidate['scope'] != 'full' or candidate['source_sha256'] != track.sha256
                or candidate.get('is_generative_preview')):
            return None
        stem_mix = any(s['tool'] == 'stem_mix' for s in candidate['steps'])
        if not self.matches_pin(job.job_id, 'candidate:' + candidate_id, candidate, required=stem_mix):
            raise ToolError('HASH_MISMATCH', 'candidate provenance changed since rendering')
        if self.pair_vetoed(job, track.sha256, candidate['sha256']):
            return None
        row = self.db.execute('''SELECT result,model,excerpt_window FROM tool_verdicts WHERE job_id=? AND candidate_id=?
            AND source_sha256=? AND candidate_sha256=? AND scope='full' AND n_clips=2
            ORDER BY rowid DESC LIMIT 1''', (job.job_id, candidate_id, track.sha256, candidate['sha256'])).fetchone()
        if row:
            result = json.loads(row[0])
            if result.get('accepted') is not True or result.get('defects'):
                return None
            if job.offline:
                return result if result['status'] == 'offline_mock' else None
            window = json.loads(row[2])
            if (result.get('status') != 'native' or not critic.matches_model(row[1])
                    or result.get('model') != row[1] or result.get('verdict') != 'pass'
                    or result.get('is_evidence') is not True or result.get('excerpt_window') != window
                    or not isinstance(window, dict) or type(window.get('start_sample')) is not int
                    or type(window.get('end_sample')) is not int or window['start_sample'] < 0
                    or not 0 < window['end_sample'] - window['start_sample'] <= critic.MAX_SECONDS * track.sr):
                return None
            if job.second_critic and not critic.second_allows(result.get('second_critic')):
                return None
            return result
        return None
