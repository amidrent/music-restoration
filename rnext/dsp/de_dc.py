"""Remove only stable, channel-local DC diagnosed by the album safety gate."""
import numpy as np
from scipy import signal

from rnext.album.quality import persistent_dc
from rnext.dsp.album_profiler import pcm64


def remove_dc(x: np.ndarray, sr: int, *, mode="constant", hpf_hz=5.0) -> tuple[np.ndarray, dict]:
    """Return corrected [samples, channels] PCM and the original bias estimates."""
    if mode not in ("constant", "hpf"):
        raise ValueError(f"unsupported DC removal mode: {mode!r}")
    if not 2.0 <= hpf_hz <= 10.0:
        raise ValueError("hpf_hz must be in [2.0, 10.0]")

    dc = persistent_dc(pcm64(x, sr), sr)
    has_persistent_dc = any(abs(v) > 0.0 for v in dc)
    meta = {"no_op": not has_persistent_dc, "dc": dc, "mode": mode}
    y = x.copy()
    if not has_persistent_dc:
        return y, meta

    if mode == "hpf":
        sos = signal.butter(2, hpf_hz, btype="highpass", fs=sr, output="sos")
    for c, offset in enumerate(dc):
        if offset != 0.0:
            y[:, c] = x[:, c] - offset if mode == "constant" else signal.sosfiltfilt(sos, x[:, c])
    return y, meta
