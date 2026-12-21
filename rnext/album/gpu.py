"""Bounded T4 dispatch: one legacy album session or cumulative v6 reservations."""
from __future__ import annotations

from decimal import Decimal
import math
import os
from pathlib import Path
import re
import subprocess
import time

from rnext.album.store import BudgetExceeded, LeaseBusy, State, canonical, exclusive, fingerprint, sync_dir
from rnext.cloud.metrics import sha256_file
from rnext.plugins.colab import (MAX_CU_MICRO, MIN_ALLOC_RESERVE, MIN_CU_MICRO, ColabPlugin,
                                 PluginDisabled, TeardownError, recover)

REQUEST = "one-t4-neural-album"


class _BoundedRunner:
    """Apply one wall deadline to provisioning, transfer, inference and downloads."""
    def __init__(self, pending, cap, runner, *, reserve=None):
        # In the v4 CLI an explicit --colab-cu budget is the opt-in.
        self.colab = ColabPlugin(enable_colab=cap > 0, cu_cap_micro=cap).runner
        self.pending = pending
        self.cap = cap / 1e6
        self.runner = runner
        self.reserve = reserve
        self.deadline = None
        self.rate = None
        self.attempted = False
        self.shutdown_confirmed = False
        self.history = []

    def _arm_new(self, cmd):
        if self.pending.exists():
            raise TeardownError("previous Colab allocation still pending")
        record = dict(session=cmd[7], config=cmd[2], auth=cmd[4])
        temp = self.pending.with_suffix(".part")
        with temp.open("w") as handle:
            handle.write(canonical(record))
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(self.pending)
        try:
            sync_dir(self.pending.parent)
            # Even a zero-settled row counts as exposure. Reserve only after
            # local preparation, both probes and the durable marker succeeded.
            if self.reserve is not None:
                self.reserve()
        except BaseException:
            # The outbound command hasn't run. Do not recover a fictitious VM.
            self.pending.unlink(missing_ok=True)
            sync_dir(self.pending.parent)
            raise
        self.attempted = True

    def confirm_shutdown(self):
        """Retire the marker only after stop and a clean server-side listing."""
        self.pending.unlink(missing_ok=True)
        sync_dir(self.pending.parent)
        self.shutdown_confirmed = True

    def _usage(self, text):
        match = re.search(r"Usage rate:\s*([0-9]+(?:[.][0-9]+)?)/hr", text)
        count = re.search(r"Active assignments:\s*([0-9]+)\b", text)
        if not match or not count:
            raise self.colab.ColabError("unrecognized CU monitor output")
        return float(match.group(1)), int(count.group(1))

    def __call__(self, cmd, **kwargs):
        colab = self.colab
        # The existing album runner generates a private --config before --auth.
        verb = cmd[5] if "--config" in cmd[:2] else cmd[3]
        self.history.append(verb)
        if verb == "new":
            if self.attempted or cmd[-2:] != ["--gpu", "T4"]:
                raise colab.ColabError("only one T4 allocation is permitted")
            self.started = time.monotonic()
            # Conservative initial envelope until the server reports a rate.
            self.deadline = self.started + min(720., self.cap * 3600 / 40 * .8)
        limit = 120.
        if self.deadline is not None and verb not in ("stop", "sessions", "usage"):
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise colab.ColabError("GPU wall budget exhausted")
            limit = min(600. if verb == "exec" else (300. if verb == "new" else 150.), left)
            if verb == 'new':
                # Leave room for the rate probe (90 s) and stop (120 s) even
                # when provisioning stalls before the rate is known.
                limit = min(limit, self.cap * 3600 / 40 - 90. - 120.)
        if verb == 'new':
            self._arm_new(cmd)
        proc = self.runner(cmd, **kwargs, timeout=limit, stdin=subprocess.DEVNULL)
        if verb == "new" and proc.returncode == 0:
            probe = self.runner([*cmd[:5], "usage"], **kwargs, timeout=90, stdin=subprocess.DEVNULL)
            if probe.returncode:
                raise colab.ColabError("could not check running GPU rate")
            self.rate, count = self._usage(probe.stdout)
            if count != 1 or self.rate <= 0 or not math.isfinite(self.rate):
                raise colab.ColabError("unconfirmed T4 assignment or rate")
            # Keep at least 120 s for teardown and cap total wall time at 720 s.
            # Using the confirmed server burn rate allows 5–10 min T4 runs while
            # strictly enforcing the reservation's CU budget (e.g. 240 s at 40/hr).
            self.deadline = self.started + min(720., self.cap * 3600 / self.rate - 120.)
            if self.deadline <= time.monotonic():
                raise colab.ColabError("reported burn rate exceeds time budget")
        return proc


def recover_interrupted(*, runner=subprocess.run, lock_root=None):
    """Handle a previous interruption even if the source or delivery is now missing."""
    root = lock_root or Path.home() / ".cache/music-restoration"
    pending = root / "colab-pending.json"
    if not pending.exists():
        return
    try:
        with exclusive(root / "colab.lock"):
            recover(pending, runner)
    except LeaseBusy:
        # A live owner is responsible for teardown. A second job can use CPU.
        return


def _verify_v6_files(job, output, report, expected):
    from rnext.tools.manifest import safe_path

    if set(report['files']) != set(expected):
        raise ValueError('HASH_MISMATCH')
    for name in expected:
        path = safe_path(output / name)
        digest = report['files'][name]
        if job is not None:
            job.verify(str(path), digest, scratch=True)
        elif not path.is_file() or sha256_file(path) != digest:
            raise ValueError('HASH_MISMATCH')
    return report


def _v6_receipt(guard, config, source_hash, model_pins, binding, allocation):
    colab = guard.colab
    result = colab.run_colab_job(config, runner=guard)
    if result.sessions_clean_after is not True or not guard.shutdown_confirmed:
        raise TeardownError('missing Colab shutdown confirmation')
    delta = result.manifest['cu_delta']
    if type(delta) not in (float, int) or not math.isfinite(delta):
        raise BudgetExceeded('invalid CU charge')
    used = math.ceil(Decimal(str(delta)) * 1_000_000)
    if not 0 < used <= allocation:
        raise BudgetExceeded('unconfirmed or excessive CU charge')
    meta = result.manifest['colab_metadata']
    if (meta['cuda_available'] is not True or meta['source_sha256'] != source_hash
            or meta['model_pins'] != model_pins or meta.get('mode') != config.extra_options.get('mode')):
        raise colab.ColabError('invalid v6 result binding')
    return dict(status='gpu', task=config.task, binding=binding, cu_delta=delta, cu_micro=used,
                session_stopped=True, rate_cu_per_hour=guard.rate, colab_metadata=meta,
                files={name: item['sha256'] for name, item in meta['artifacts'].items()})


def run_v6_task(state: State, scope, request_key, source, output, *, task, job_cu_cap_micro,
                max_alloc_cu_micro, extra_options=None, runner=subprocess.run, lock_root=None):
    """Reserve one T4 request. Only a verified, metered receipt may be replayed.

    For plain State the explicit job cap is the opt-in. ToolState also requires
    the sealed job's online opt-in, cap, source digest and scratch sandbox.
    """
    plugin = ColabPlugin(enable_colab=True, cu_cap_micro=job_cu_cap_micro)
    if (not plugin.enabled or type(max_alloc_cu_micro) is not int
            or not MIN_ALLOC_RESERVE <= max_alloc_cu_micro <= job_cu_cap_micro):
        recover_interrupted(runner=runner, lock_root=lock_root)
        raise PluginDisabled(PluginDisabled.code)
    root = lock_root or Path.home() / '.cache/music-restoration'
    with exclusive(root / 'colab.lock'):
        pending = root / 'colab-pending.json'
        recover(pending, runner)
        from rnext.tools.manifest import ToolState, safe_path
        job = state.load(scope) if isinstance(state, ToolState) else None
        if job is not None and (job.offline or not job.colab.enabled or job.cu_cap_micro != job_cu_cap_micro):
            raise PluginDisabled(PluginDisabled.code)
        if not isinstance(scope, str) or not scope or not isinstance(request_key, str) or not request_key:
            raise ValueError('expected a non-empty CU scope and request key')
        if request_key == REQUEST:
            raise ValueError('reserved legacy CU request key')
        source = safe_path(Path(source).absolute())
        output = safe_path(Path(output).absolute())
        if job is not None:
            job.guard(output, output=True)
            matches = [t for t in job.tracks if t.path == str(source)]
            if len(matches) != 1:
                raise ValueError('PATH_FORBIDDEN')
            track = matches[0]
            job.verify(track.path, track.sha256)
            track_id = track.track_id
            digest = track.sha256

        from rnext.cloud import v6_worker
        options = v6_worker.validate_options(task, extra_options)
        v6_worker.validate_source(source)
        _, entries = v6_worker.required_models(task, options)
        model_pins = {name: entry.sha256 for name, entry in entries.items()}
        names = v6_worker.artifact_names(task, source)
        for name in names:
            safe_path(output / name)
        if job is None:
            # Plain State has no sealed track table. Distinguish identical
            # files without retaining a machine path in the receipt.
            track_id = fingerprint(str(source))
            digest = sha256_file(source)
        binding = fingerprint([task, track_id, digest, options, model_pins, max_alloc_cu_micro])
        state.pin(scope, 'v6_cu_cap_micro', job_cu_cap_micro)
        answers = state.answers(scope, 'CU')
        # A previous crash, delayed charge or overrun blocks even a different
        # request key with nominal headroom remaining under the job cap.
        if any(row.get('status') != 'gpu' or row.get('session_stopped') is not True
               or not row.get('cu_delta') for row in answers.values()):
            raise BudgetExceeded('unresolved CU reservation')
        if request_key in answers:
            prior = answers[request_key]
            if prior.get('binding') != binding:
                raise ValueError('CU request binding mismatch')
            return _verify_v6_files(job, output, prior, names)
        if state.exposure(scope, 'CU') + max_alloc_cu_micro > job_cu_cap_micro:
            raise BudgetExceeded('CU reservation exceeds limit')
        if any((output / name).exists() for name in (*names, 'worker_report.json', 'manifest.json')):
            raise FileExistsError('v6 requires a fresh request directory')

        def reserve():
            # BEGIN IMMEDIATE rechecks the cumulative cap after preflight.
            prior = state.reserve(scope, 'CU', request_key, max_alloc_cu_micro, job_cu_cap_micro)
            if prior is not None:
                raise BudgetExceeded('CU request already reserved')

        guard = _BoundedRunner(pending, max_alloc_cu_micro, runner, reserve=reserve)
        colab = guard.colab
        try:
            auth = colab.resolve_colab_auth('auto')
            if not colab.check_active_sessions(auth=auth, runner=guard)[0]:
                raise colab.ColabError('colab_busy')
            balance = colab.query_compute_units(auth=auth, runner=guard)
            if not math.isfinite(balance) or balance < guard.cap:
                raise colab.ColabError('low_balance')
            config = colab.ColabJobConfig(
                input_path=source, out_dir=output, task=task, gpu='T4', auth=auth,
                session=f'mr6-{fingerprint([scope, request_key])[:16]}', timeout_s=540,
                min_cu=guard.cap, extra_options=options, session_root=root)
            report = _v6_receipt(guard, config, digest, model_pins, binding, max_alloc_cu_micro)
            _verify_v6_files(job, output, report, names)
        except Exception as exc:
            if not guard.attempted:
                # No reservation exists for this attempt; the same key is retryable.
                error = BudgetExceeded if isinstance(exc, BudgetExceeded) else colab.ColabError
                raise error(f'NOT_ALLOCATED (0 CU): {exc}') from exc
            state.settle(scope, 'CU', request_key, None, dict(status='failed', reason=type(exc).__name__))
            raise
        finally:
            recover(pending, runner)
        state.settle(scope, 'CU', request_key, report['cu_micro'], report)
        return report


def run_neural(state: State, scope: str, source: Path, output: Path, cap: int, *,
               runner=subprocess.run, lock_root=None) -> dict:
    """Return a verified optional candidate or an explicit CPU fallback reason."""
    if type(cap) is not int or not 0 <= cap <= MAX_CU_MICRO:
        raise ValueError("CU limit must be in [0, 10]")
    if cap < MIN_CU_MICRO:
        return {"status": "cpu", "reason": "disabled_or_inadequate_teardown_reserve"}
    lock_root = lock_root or Path.home() / ".cache/music-restoration"
    try:
        with exclusive(lock_root / "colab.lock"):
            return _run_locked(state, scope, source, output, cap, runner, lock_root)
    except LeaseBusy:
        return {"status": "cpu", "reason": "colab_busy"}


def _run_locked(state, scope, source, output, cap, runner, lock_root):
    pending = lock_root / "colab-pending.json"
    recover(pending, runner)
    guard = _BoundedRunner(pending, cap, runner)
    colab = guard.colab
    try:
        auth = colab.resolve_colab_auth("auto")
    except colab.ColabError:
        return {"status": "cpu", "reason": "colab_auth_unavailable"}
    if auth == "oauth2" and not (Path.home() / ".config/colab-cli/token.json").is_file():
        return {"status": "cpu", "reason": "colab_auth_unavailable"}
    try:
        if not colab.check_active_sessions(auth=auth, runner=guard)[0]:
            return {"status": "cpu", "reason": "colab_busy"}
        balance = colab.query_compute_units(auth=auth, runner=guard)
        if balance < cap / 1e6:
            return {"status": "cpu", "reason": "low_balance"}
    except (colab.ColabError, OSError, subprocess.SubprocessError):
        return {"status": "cpu", "reason": "colab_preflight_failed"}
    try:
        prior = state.reserve(scope, "CU", REQUEST, cap, cap)
    except BudgetExceeded:
        return {"status": "cpu", "reason": "cu_exhausted"}
    if prior is not None:
        if prior["status"] == "gpu" and all(
                (output / k).is_file() and sha256_file(output / k) == v
                for k, v in prior["files"].items()):
            return prior
        return {"status": "cpu", "reason": "no_second_allocation"}
    config = colab.ColabJobConfig(
        input_path=source, out_dir=output, task="neural_declip", gpu="T4", auth=auth,
        session=f"mr4-{fingerprint(scope)[:12]}", timeout_s=240, min_cu=cap / 1e6,
        extra_options={"self_supervised": True}, session_root=lock_root)
    used = None
    try:
        result = colab.run_colab_job(config, runner=guard)
        if not result.sessions_clean_after:
            raise colab.ColabError("missing teardown confirmation")
        pending.unlink(missing_ok=True)
        sync_dir(lock_root)
        manifest = result.manifest
        spent = max(0., manifest["cu_delta"])
        # A zero balance delta can be delayed accounting. Leave its entire
        # reservation in force instead of claiming a free GPU allocation.
        used = math.ceil(spent * 1e6) if spent else None
        metadata = manifest["colab_metadata"]
        if not metadata["cuda_available"] or (used is not None and used > cap):
            raise colab.ColabError("invalid GPU result or accounting")
        report = {"status": "gpu", "cu_delta": spent, "session_stopped": True,
                  "rate_cu_per_hour": guard.rate, "gpu_name": metadata["gpu_name"],
                  "tracks": metadata["tracks"], "gain_db": metadata["album_headroom"]["album_gain_db"],
                  "files": {r["output_name"]: r["output_sha256"] for r in metadata["tracks"].values()}}
    except (OSError, colab.ColabError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        report = {"status": "cpu", "reason": type(exc).__name__, "stages": guard.history}
    finally:
        recover(pending, runner)
    state.settle(scope, "CU", REQUEST, used, report)
    return report
