"""Sealed job settings, authorized paths and hash-bound scratch records in the album WAL."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from rnext.album.critic import MAX_USD_MICRO
from rnext.album.store import State, canonical, fingerprint
from rnext.cloud.metrics import sha256_file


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

    def public(self) -> dict:
        return {'filename': Path(self.path).name,
                **{k: v for k, v in asdict(self).items() if k not in ('path', 'codec')}}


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

    @property
    def colab(self):
        from rnext.plugins.colab import ColabPlugin
        return ColabPlugin(self.enable_colab, self.cu_cap_micro)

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
                self.verify(track.path, track.sha256)
                return track
        raise ToolError('UNKNOWN_TRACK', 'track not in job')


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
        job_id = fingerprint(settings)[:32]
        scratch = safe_path(self.root / 'jobs' / job_id / 'scratch')
        scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        manifest = dict(settings, job_id=job_id, scratch_root=str(scratch))
        digest = fingerprint(manifest)
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO tool_jobs VALUES(?,?,?)',
                            (job_id, canonical(manifest), digest))
        job = self.load(job_id)
        return {'job_id': job_id, 'manifest_sha256': digest, 'tracks': [t.public() for t in job.tracks]}

    def load(self, job_id: str) -> Job:
        row = self.db.execute('SELECT manifest,manifest_sha256 FROM tool_jobs WHERE job_id=?',
                              (_identifier(job_id),)).fetchone()
        if row is None:
            raise ToolError('UNKNOWN_JOB', 'no such tool job in this work directory')
        data = json.loads(row[0])
        settings = {k: v for k, v in data.items() if k not in ('job_id', 'scratch_root')}
        if (fingerprint(data) != row[1] or data['job_id'] != job_id or fingerprint(settings)[:32] != job_id
                or safe_path(data['scratch_root']) != self.root / 'jobs' / job_id / 'scratch'):
            raise ToolError('MANIFEST_MISMATCH', 'job manifest seal failed')
        data['tracks'] = tuple(Track(**t) for t in data['tracks'])
        data['input_roots'] = tuple(data['input_roots'])
        return Job(**data)

    def save_artifact(self, job: Job, kind: str, record: dict) -> None:
        job.verify(record['path'], record['sha256'], scratch=True)
        with self.db:
            self.db.execute('INSERT INTO tool_artifacts VALUES(?,?,?,?)',
                            (job.job_id, kind, record[kind + '_id'], canonical(record)))

    def artifact(self, job: Job, kind: str, artifact_id: str, track_id: str) -> dict:
        """Resolve opaque IDs against this job, not caller-supplied file names."""
        row = self.db.execute('SELECT record FROM tool_artifacts WHERE job_id=? AND kind=? AND id=?',
                              (job.job_id, kind, _identifier(artifact_id))).fetchone()
        if not row or (record := json.loads(row[0]))['track_id'] != track_id:
            raise ToolError('UNKNOWN_ARTIFACT', f'no such {kind} for this track')
        job.verify(record['path'], record['sha256'], scratch=True)
        for key, path in record.get('preview_artifacts', {}).items():
            job.verify(path, record['preview_sha256'][key], scratch=True)
        return record

    def save_verdict(self, job: Job, candidates: list[dict], window: dict, result: dict) -> None:
        """Persist one decision per candidate, atomically for a three-way comparison."""
        with self.db:
            for label, candidate in zip('BC', candidates):
                accepted = result['accepted'] and result.get('winner', 'B') == label
                self.db.execute('INSERT OR REPLACE INTO tool_verdicts VALUES(?,?,?,?,?,?,?,?,?,?)', (
                    job.job_id, candidate['candidate_id'], candidate['source_sha256'], candidate['sha256'],
                    candidate['scope'], canonical(window), result['model'], result['request_sha256'],
                    1 + len(candidates), canonical(dict(result, accepted=accepted))))

    def full_verdict(self, job: Job, track_id: str, candidate_id: str) -> dict | None:
        """Only an exact, verified, single-candidate full listen can authorize publication."""
        track = job.track(track_id)
        candidate = self.artifact(job, 'candidate', candidate_id, track_id)
        if (candidate['scope'] != 'full' or candidate['source_sha256'] != track.sha256
                or candidate.get('is_generative_preview')):
            return None
        row = self.db.execute('''SELECT result FROM tool_verdicts WHERE job_id=? AND candidate_id=?
            AND source_sha256=? AND candidate_sha256=? AND scope='full' AND n_clips=2
            ORDER BY rowid DESC LIMIT 1''', (job.job_id, candidate_id, track.sha256, candidate['sha256'])).fetchone()
        if row:
            result = json.loads(row[0])
            if result['accepted'] is True and result['status'] == ('offline_mock' if job.offline else 'native'):
                return result
        return None
