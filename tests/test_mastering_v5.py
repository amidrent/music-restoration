"""v5 schedule, CLI selection, and opt-in long wall-clock contract."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mr_dsp
import numpy as np
import pytest

from research.corpus_synth import _clean_music_signal
from rnext.album import pipeline
from rnext.album.store import State
from rnext.dsp import mastering, rust_backend
from scripts.mr_cli.__main__ import _parser, _request


@pytest.mark.parametrize('seed', range(10))
def test_tuned_clean_controls_bit_exact(seed):
    sr = (8000, 16000, 22050, 44100, 48000)[seed % 5]
    clean = _clean_music_signal(500+seed, sr, 1.25, percussive=seed % 2 == 0)
    bits = 16 if seed < 5 else 24
    scale = 2**(bits-1)
    x = np.ascontiguousarray(np.rint(clean*.55*scale)/scale, dtype=np.float64)
    with rust_backend.use_backend('rust', schedule='v5_tuned'):
        mask, info = mastering.detect_supported_clip(x, sr, bits)
        assert info['masked_samples'] == 0 and not mask.any()
        actual, meta = mastering.multiscale_declip(x, sr, mask)
        assert meta['solved_blocks'] == 0
        assert actual.tobytes() == x.tobytes()


def test_tuned_schedule_is_opt_in_and_preserves_reliable_pcm():
    t = np.arange(6221) / 8000
    original = np.column_stack((.75*np.sin(2*np.pi*241*t), .6*np.cos(2*np.pi*139*t)))
    x = original.clip(-.68, .68)
    mask = x != original
    native, _ = mr_dsp.multiscale_declip(x, 8000, mask, iterations=25)
    tuned, meta = mr_dsp.multiscale_declip(x, 8000, mask, iterations=25, schedule='v5_tuned')
    assert not np.array_equal(native, tuned) and meta['schedule'] == 'v5_tuned'
    assert np.array_equal(tuned[~mask], x[~mask])
    assert np.all(np.sign(x[mask])*tuned[mask] >= abs(x[mask]))
    with rust_backend.use_backend('rust', schedule='v5_tuned'):
        actual, _ = mastering.multiscale_declip(x, 8000, mask, iterations=25)
        np.testing.assert_array_equal(actual, tuned)
        ref, _ = mastering.multiscale_declip(x, 8000, mask, iterations=25, backend='python')
        np.testing.assert_allclose(native, ref, atol=1e-6, rtol=0.)
    assert rust_backend.selected() == (None, 'v4_default')


def test_cli_and_scoped_album_route(tmp_path, monkeypatch):
    args = ['add-album', 'Artist - Album', '--source', str(tmp_path / 'album'),
            '--out', str(tmp_path / 'out'), '--offline']
    parser = _parser()
    default = _request(parser.parse_args(args))
    assert default.backend == 'rust' and not default.auto
    ref = _request(parser.parse_args([*args, '--backend', 'python', '--auto']))
    assert ref == replace(default, backend='python', auto=True)
    with pytest.raises(SystemExit):
        parser.parse_args([*args, '--backend', 'automatic'])

    seen = []

    def locate(*args):
        seen.append(rust_backend.selected())
        raise FileNotFoundError('no audio')

    monkeypatch.setattr(pipeline, '_locate', locate)
    with State(tmp_path / 'state') as state:
        for request in (default, ref, replace(default, auto=True)):
            with pytest.raises(FileNotFoundError, match='no audio'):
                pipeline.process(state, request)
            assert rust_backend.selected() == (None, 'v4_default')
    assert seen == [(mr_dsp, 'v4_default'), (None, 'v4_default'), (mr_dsp, 'v5_tuned')]


def test_warm_speed_smoke_and_cloud_worker_contract(monkeypatch):
    """Exercise real solves in CI; opt into both 3-run >=5x medians on the worker."""
    sr = 8000
    x = .6*np.sin(np.arange(9*sr)[:, None] * np.array([[.11, .13]]))
    x[4*sr:4*sr + sr//10] *= 2  # one overloaded attack between reliable passages
    mask = abs(x) > .82
    x = x.clip(-.82, .82)

    def measure(backend):
        mastering.multiscale_declip(x, sr, mask, iterations=2, backend=backend)
        times = []
        for _ in range(3):
            start = perf_counter()
            y, meta = mastering.multiscale_declip(x, sr, mask, iterations=18, backend=backend)
            times.append(perf_counter() - start)
            assert meta['solved_blocks'] == 2
        return np.median(times), y

    baseline, ref = measure('python')
    monkeypatch.setattr(mastering, '_solve', lambda *a: pytest.fail('Python solver reached'))
    elapsed, y = measure('rust')
    np.testing.assert_allclose(y, ref, atol=1e-6, rtol=0.)
    assert elapsed < baseline  # short smoke; the 5x gate uses both full fixtures below
    if os.environ.get('MR_DSP_BENCHMARK') == '1':
        root = Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable, 'crates/mr-dsp/bench.py'], cwd=root, check=True,
                       env={**os.environ, 'PYTHONPATH': str(root)})
