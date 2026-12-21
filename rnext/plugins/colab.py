"""Opt-in Colab access. Probing and recovering a prior session never allocate a VM."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

MIN_CU_MICRO = 4_000_000
MAX_CU_MICRO = 10_000_000
# At the initial 40 CU/hour envelope, 4 CU covers 240 s execution + 120 s stop.
# A partial allocation must independently cover both, not borrow from the job.
MIN_ALLOC_RESERVE = MIN_CU_MICRO


class PluginDisabled(RuntimeError):
    """No job authorization or insufficient budget for safe teardown."""

    code = "PLUGIN_DISABLED"


@dataclass(frozen=True)
class ColabPlugin:
    """Gate both tool discovery and access to the optional implementation per job."""

    enable_colab: bool = False
    cu_cap_micro: int = 0
    offline: bool = False

    @property
    def enabled(self) -> bool:
        return (self.enable_colab is True and self.offline is False and type(self.cu_cap_micro) is int
                and MIN_CU_MICRO <= self.cu_cap_micro <= MAX_CU_MICRO)

    def _require_enabled(self):
        if not self.enabled:
            raise PluginDisabled(PluginDisabled.code)

    @property
    def runner(self):
        """Load the job runner only after authorization."""
        self._require_enabled()
        from rnext.cloud import colab_runner
        return colab_runner

    @property
    def worker(self):
        """Load the portable worker only after authorization."""
        self._require_enabled()
        from rnext.cloud import colab_worker
        return colab_worker

    def run_v6_task(self, state, scope, request_key, source, output, *, task, max_alloc_cu_micro,
                    extra_options=None, runner=subprocess.run, lock_root=None):
        """Dispatch using this job's authority; even disabled jobs must recover old leases."""
        from rnext.album import gpu
        if not self.enabled:
            gpu.recover_interrupted(runner=runner, lock_root=lock_root)
            raise PluginDisabled(PluginDisabled.code)
        return gpu.run_v6_task(state, scope, request_key, source, output, task=task,
                               job_cu_cap_micro=self.cu_cap_micro, max_alloc_cu_micro=max_alloc_cu_micro,
                               extra_options=extra_options, runner=runner, lock_root=lock_root)


def probe():
    """Check CLI authentication and session availability without starting a job."""
    from rnext.cloud import colab_runner as colab
    auth = colab.resolve_colab_auth("auto")
    if auth == "oauth2" and not (Path.home() / ".config/colab-cli/token.json").is_file():
        raise FileNotFoundError("no Colab token")

    def bounded(cmd, **kw):
        return subprocess.run(cmd, timeout=25, stdin=subprocess.DEVNULL, **kw)

    free, _ = colab.check_active_sessions(auth=auth, runner=bounded)
    return "authenticated and idle" if free else "busy or unrecognized sessions, CPU fallback"


class TeardownError(RuntimeError):
    """Do not declare CPU recovery complete when a VM may still be running."""


def recover(pending, runner=subprocess.run):
    """Stop only our own interrupted assignment, even if new allocations are disabled."""
    if not pending.exists():
        return
    from rnext.album.store import sync_dir
    from rnext.cloud import colab_runner as colab

    record = json.loads(pending.read_text())
    config = Path(record["config"])
    binary = colab.find_colab_bin()
    if not binary:
        raise TeardownError(f"colab unavailable, inspect {pending}")
    auth = record["auth"]
    cmd = [binary, "--config", str(config), "--auth", auth]
    try:
        def bounded(args, **kw):
            return runner(args, **kw, timeout=120, stdin=subprocess.DEVNULL)
        def clear():
            return colab.check_active_sessions(auth=auth, colab_bin=binary, session_config=config,
                                               runner=bounded)[0]
        if not clear():
            bounded([*cmd, "stop", "-s", record["session"]], capture_output=True, text=True)
            if not clear():
                raise TeardownError(f"Colab shutdown not confirmed, inspect {pending}")
    except (OSError, subprocess.SubprocessError, colab.ColabError) as exc:
        raise TeardownError(f"cannot verify Colab shutdown, inspect {pending}") from exc
    pending.unlink()
    sync_dir(pending.parent)
