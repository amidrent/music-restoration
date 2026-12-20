"""Fail-closed backend selection, scoped to one album (including its QA passes)."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module

# Standalone v4 calls remain the reference. Album processing always enters an
# explicit scope, even when there is no damaged audio or a job is being resumed.
_active = ContextVar('mr_dsp_backend', default=(None, 'v4_default'))


def get_backend(backend='rust'):
    """Return the native module, or None *only* for the explicit Python backend."""
    if backend == 'python':
        return None
    if backend != 'rust':
        raise ValueError(f'unknown DSP backend: {backend}')
    try:
        extension = import_module('mr_dsp')
        exports = ('multiscale_declip', 'supported_peaks', 'true_peak_oversampled', 'block_stats',
                   'transient_expand')
        if not all(callable(getattr(extension, name, None)) for name in exports):
            raise ImportError('incomplete mr_dsp extension')
        return extension
    except (ImportError, OSError) as exc:
        raise RuntimeError('mr_dsp Rust extension is not built; run maturin develop --release') from exc


def selected(backend=None):
    """Resolve an explicit override or inherit the invoking job's module and schedule."""
    if backend is None:
        return _active.get()
    return get_backend(backend), 'v4_default'


@contextmanager
def use_backend(backend, *, schedule='v4_default'):
    """Bind a job without changing process globals or other concurrent requests."""
    if schedule not in ('v4_default', 'v5_tuned') or (backend == 'python' and schedule != 'v4_default'):
        raise ValueError(f'unsupported {backend} DSP schedule: {schedule}')
    token = _active.set((get_backend(backend), schedule))
    try:
        yield
    finally:
        _active.reset(token)
