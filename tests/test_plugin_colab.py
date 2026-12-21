"""Offline checks for optional Colab access and the shared album primitives."""
import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rnext.album import pcm, preflight, screening, sources
from rnext.plugins.colab import ColabPlugin, PluginDisabled


def test_cpu_pipeline_and_plugin_discovery_do_not_load_colab(tmp_path):
    # Other test modules import both legacy modules at collection time.
    code = """
import sys
from pathlib import Path
from rnext.album import gpu, pipeline, quality
from rnext.album.pcm import write_flac24
from rnext.plugins.colab import ColabPlugin, PluginDisabled

assert pipeline.write_flac24 is quality.write_flac24 is write_flac24
assert gpu.run_neural(None, 'cpu', None, None, 0)['status'] == 'cpu'
gpu.recover_interrupted(lock_root=Path(sys.argv[1]))
assert ColabPlugin(enable_colab=True, cu_cap_micro=4_000_000).enabled
for name in ('runner', 'worker'):
    try:
        getattr(ColabPlugin(), name)
    except PluginDisabled:
        pass
    else:
        raise AssertionError(name)
offline = ColabPlugin(enable_colab=True, cu_cap_micro=4_000_000, offline=True)
assert not offline.enabled
try:
    offline.run_v6_task(None, 'job', 'task', None, None, task='v6_apollo_rescue',
                        max_alloc_cu_micro=4_000_000, lock_root=Path(sys.argv[1]))
except PluginDisabled as exc:
    assert exc.code == 'PLUGIN_DISABLED'
else:
    raise AssertionError('offline dispatch')
assert 'rnext.cloud.colab_runner' not in sys.modules
assert 'rnext.cloud.colab_worker' not in sys.modules
assert 'rnext.cloud.v6_worker' not in sys.modules
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True,
                   cwd=Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("flag, cap", [(False, 4_000_000), (1, 4_000_000), (True, 0),
                                     (True, 3_999_999), (True, 10_000_001), (True, 4_000_000.)])
def test_disabled_plugin_rejects_access_even_if_modules_are_cached(flag, cap):
    plugin = ColabPlugin(enable_colab=flag, cu_cap_micro=cap)
    assert not plugin.enabled
    for name in ("runner", "worker"):
        with pytest.raises(PluginDisabled, match="PLUGIN_DISABLED"):
            getattr(plugin, name)


@pytest.mark.parametrize("cap", [4_000_000, 10_000_000])
def test_enabled_plugin_shares_legacy_exports(cap):
    plugin = ColabPlugin(enable_colab=True, cu_cap_micro=cap)
    assert plugin.enabled
    from rnext.cloud import ColabError, colab_runner, colab_worker, run_colab_job
    assert plugin.runner is colab_runner and plugin.worker is colab_worker
    assert ColabError is plugin.runner.ColabError
    assert run_colab_job is plugin.runner.run_colab_job
    assert plugin.worker.write_flac24 is pcm.write_flac24


def test_colab_imports_and_v6_planning_do_not_import_torch():
    code = """
import sys
from rnext.album import gpu
from rnext.cloud import colab_runner, colab_worker, v6_worker
from rnext.plugins.colab import ColabPlugin
plugin = ColabPlugin(enable_colab=True, cu_cap_micro=8_000_000)
for task in ('v6_stem_separate', 'v6_apollo_rescue'):
    assert task in plugin.runner.VALID_TASKS
    plugin.worker.validate_task_options(task, None)
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
"""
    subprocess.run([sys.executable, '-c', code], check=True, cwd=Path(__file__).resolve().parents[1])


def test_preflight_colab_requires_opt_in_and_online_mode(monkeypatch):
    calls = []
    for name in ("_key", "_account", "_phone"):
        monkeypatch.setattr(preflight, name, lambda: "offline fixture")
    monkeypatch.setattr(preflight, "_colab", lambda: calls.append("probe"))

    def status(**kwargs):
        rows = preflight.doctor(**kwargs)["checks"]
        return next(row["status"] for row in rows if row["name"] == "colab")

    assert status() == status(offline=True, enable_colab=True) == "skipped"
    assert not calls
    assert status(enable_colab=True) == "ok"
    assert calls == ["probe"]


def test_rendered_worker_encodes_without_an_album_install(tmp_path, monkeypatch):
    worker = ColabPlugin(enable_colab=True, cu_cap_micro=4_000_000).worker
    program = worker.render_worker_script(task="gpu_smoke", input_filename="a.wav", output_filename="a.flac")
    tree = ast.parse(program)
    tree.body.pop()  # Bind the standalone definitions without invoking CUDA.
    namespace = {}
    monkeypatch.setitem(sys.modules, "rnext.album.pcm", None)
    exec(compile(tree, "<standalone worker>", "exec"), namespace)
    x = np.array([[-1., 1. - 2**-23], [2**-23, -2**-23]] * 256)
    target = tmp_path / "a.flac"
    namespace["write_flac24"](target, x, 44100)
    decoded, sr = pcm.decode(target)
    assert sr == 44100
    np.testing.assert_array_equal(decoded, x)


def test_screening_shared_with_intake_preserves_cutoff_and_abstention():
    assert sources.cutoff_evidence is screening.cutoff_evidence
    assert sources._resampling_image is screening._resampling_image
    x = np.random.default_rng(65).normal(0, .12, (44100, 2))
    assert screening.cutoff_evidence(x[:4095], 44100) == {
        "suspect": False, "reason": "insufficient_bandwidth_or_duration"}
    assert screening.cutoff_evidence(x, 44100) == {"suspect": False, "drop_db": 0., "edge_hz": None}
    spectrum = np.fft.rfft(x, axis=0)
    spectrum[16000:] = 0
    wall = np.fft.irfft(spectrum, axis=0)
    result = screening.cutoff_evidence(wall, 44100)
    assert result["suspect"] and result["drop_db"] > 40 and 15500 <= result["edge_hz"] <= 17000
