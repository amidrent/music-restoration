"""Opt-in E7 bandwidth extension. Only the isolated derivative gets synthetic HF."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from mutagen.flac import FLAC
import numpy as np
from scipy import signal

from rnext.album.pcm import decode, write_flac24
from rnext.album.screening import cutoff_evidence
from rnext.cloud.metrics import sha256_file
from rnext.dsp.album_profiler import pcm64

ARM = "dsp_harmonic_bwe_preview"
PEAK_LIMIT = 0.99
EPS = 1e-20


@dataclass(frozen=True)
class BwePreviewResult:
    """Native-rate PCM and the separate additive band, both shaped like the input."""

    preview: np.ndarray
    synthesized_band: np.ndarray
    observed_cutoff_hz: float | None
    reason: str | None = None
    not_original_restoration: bool = True

    @property
    def bypassed(self) -> bool:
        return self.reason is not None

    @property
    def synthesized_hf_band(self) -> bool:
        return not self.bypassed

    @property
    def is_generative_preview(self) -> bool:
        return not self.bypassed


def _detect_fullband_presence(x, sr, cutoff):
    # Welch avoids mistaking rectangular-window leakage for natural HF. Step
    # past the transition skirt of a polyphase lowpass before probing.
    nyq = sr / 2
    lo = min(16000., .70 * nyq) if cutoff >= .78 * nyq else min(1.25 * cutoff, .82 * nyq)
    hi = min(21000., .94 * nyq)
    if hi <= lo + 400.:
        return True
    nperseg = min(2048, max(256, len(x) // 2))
    f, power = signal.welch(x, fs=sr, window="hann", nperseg=nperseg, axis=0)
    mid = (f >= 1500.) & (f <= min(7500., .9 * cutoff))
    hf = (f >= lo) & (f <= hi)
    if not mid.any() or not hf.any():
        return True
    ratio = (power[hf].mean() + EPS) / (power[mid].mean() + EPS)
    return 10 * np.log10(ratio) > -28.


def _linear_phase_band_filter(x, sr, lo, hi, transition, *, final=False):
    """Zero-phase raised-cosine crossover with strictly zero gain outside (lo, hi)."""
    # Pad intermediate passes to avoid wraparound. After tapering, use the
    # actual clip grid: cropping a padded inverse FFT would leak across cutoff.
    size = len(x) if final else 1 << (len(x) + 4096 - 1).bit_length()
    f = np.fft.rfftfreq(size, 1 / sr)
    u = np.clip((f - lo) / transition, 0., 1.)
    v = np.clip((hi - f) / transition, 0., 1.)
    h = .25 * (1 - np.cos(np.pi * u)) * (1 - np.cos(np.pi * v))
    spectrum = np.fft.rfft(x, n=size, axis=0)
    spectrum *= h[:, None]
    return np.fft.irfft(spectrum, n=size, axis=0)[:len(x)]


def _stft_sbr_replicate(x, sr, cutoff):
    """Replicate the top observed octave with shared complex-bin gains for L/R."""
    frame = min(2048 if sr >= 44100 else 1024, 1 << (len(x).bit_length() - 1))
    f, _, z = signal.stft(x, fs=sr, window="hann", nperseg=frame, noverlap=frame // 2, axis=0)
    df = f[1] - f[0]
    cut = int(np.ceil(cutoff / df))
    lo = max(2, int(.50 * cutoff / df))
    hi = max(lo + 4, min(cut, len(f) - 1))
    top = int(.94 * (sr / 2) / df)
    if cut >= top:
        return np.zeros_like(x)

    # Fit the octave roll-off, then anchor the extension to the top observed bins.
    mask = (f >= .45 * cutoff) & (f <= .95 * cutoff)
    magnitude = np.sqrt(np.mean(np.abs(z) ** 2, axis=(1, 2))) + 1e-12
    slope = -14.
    if np.count_nonzero(mask) >= 4:
        fit, _ = np.polyfit(np.log2(f[mask]), 20 * np.log10(magnitude[mask]), 1)
        slope = np.clip(fit, -24., -9.)
    first = max(lo, int(.82 * cutoff / df))
    anchor = magnitude[first:max(first + 1, cut)].mean() + 1e-12
    out = np.zeros_like(z)
    for dst in range(cut, top + 1):
        src = lo + (dst - cut) % (hi - lo)
        scale = 10 ** (slope * np.log2(f[dst] / cutoff) / 20)
        out[dst] = z[src] * (anchor / (magnitude[src] + 1e-12) * scale)
    _, synth = signal.istft(out, fs=sr, window="hann", nperseg=frame, noverlap=frame // 2,
                            input_onesided=True, time_axis=-1, freq_axis=0)
    return synth.T[:len(x)]


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def _oversampled_harmonic_exciter(x, sr, cutoff):
    band = _linear_phase_band_filter(x, sr, .45 * cutoff, .96 * cutoff, min(300., .05 * cutoff))
    rms = _rms(band) + 1e-12
    up = signal.resample_poly(band / (3 * rms), 2, 1, axis=0, window=("kaiser", 12.))
    # Oversample before generating odd and zero-mean even harmonics.
    odd = np.tanh(1.8 * up) - 1.8 * up
    even = .22 * (up ** 2 - np.mean(up ** 2, axis=0, keepdims=True))
    return signal.resample_poly(odd + even, 1, 2, axis=0, window=("kaiser", 12.)) * rms


def _synthesize(x, sr, cutoff):
    crossover = (sr, cutoff, .96 * sr / 2, min(500., .05 * cutoff))
    sbr = _linear_phase_band_filter(_stft_sbr_replicate(x, sr, cutoff), *crossover)
    exc = _linear_phase_band_filter(_oversampled_harmonic_exciter(x, sr, cutoff), *crossover)
    sbr_rms, exc_rms = _rms(sbr) + EPS, _rms(exc) + EPS
    if min(exc_rms, sbr_rms) > 1e-12:
        exc *= sbr_rms / exc_rms
    raw = .70 * sbr + .30 * exc
    taper = min(len(x) // 8, round(.005 * sr))
    if taper > 4:
        ramp = .5 * (1 - np.cos(np.pi * np.arange(taper) / taper))
        raw[:taper] *= ramp[:, None]
        raw[-taper:] *= ramp[::-1, None]
    synth = _linear_phase_band_filter(raw, *crossover, final=True)
    upper = _linear_phase_band_filter(x, sr, .5 * cutoff, cutoff, min(250., .04 * cutoff))
    synth *= min(1., .45 * (_rms(upper) + EPS) / (_rms(synth) + EPS))
    return synth


def run_dsp_harmonic_bwe_preview(x: np.ndarray, sr: int,
                                 observed_cutoff_hz: float | None = None) -> BwePreviewResult:
    """Return input + isolated HF for mono or sample-major stereo; never normalize input."""
    x = np.asarray(x)
    mono = x.ndim == 1
    work = pcm64(x[:, None] if mono else x, sr)
    cutoff = observed_cutoff_hz
    if cutoff is None:
        evidence = cutoff_evidence(work, sr)
        if evidence["suspect"]:
            cutoff = evidence.get("edge_hz")
    original = work[:, 0] if mono else work

    def bypass(reason):
        return BwePreviewResult(original.copy(), np.zeros_like(original), cutoff, reason)

    if cutoff is None:
        return bypass("no_observed_cutoff")
    cutoff = float(cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff_hz must be finite and positive")
    if len(work) < 256:
        return bypass("insufficient_duration")
    if cutoff >= .92 * sr / 2 or _detect_fullband_presence(work, sr, cutoff):
        return bypass("fullband_hf_already_present")
    headroom = PEAK_LIMIT - np.max(abs(work))
    if headroom <= 0.:
        return bypass("zero_headroom_clamped_synth")

    synth = _synthesize(work, sr, cutoff)
    peak = np.max(abs(synth))
    if not np.isfinite(peak):
        raise ValueError("nonfinite synthesized HF")
    if peak == 0.:
        return bypass("no_synthesized_energy")
    if np.max(abs(work + synth)) > PEAK_LIMIT or peak > PEAK_LIMIT:
        synth *= min(1., headroom / peak)
    if mono:
        synth = synth[:, 0]
    return BwePreviewResult(original + synth, synth, cutoff)


def _tagged_flac(path, pcm, sr, tags):
    write_flac24(path, pcm, sr)
    audio = FLAC(path)
    for key, value in tags.items():
        audio[key] = value
    audio.save()
    return sha256_file(path)


def hf_preview(source_path: Path, preview_dir: Path, *, cutoff_hz: float | None = None,
               stem: str | None = None, case_id: str | None = None) -> dict:
    """Render three isolated companions for a source file, or return a no-file bypass.

    The returned JSON-ready metadata includes paths relative to preview_dir.
    The source is always decoded read-only, never routed to an encoder.
    """
    source, directory = Path(source_path), Path(preview_dir)
    stem = source.stem if stem is None else stem
    if not stem or stem in (".", "..") or Path(stem).name != stem:
        raise ValueError("expected a single preview filename stem")
    case_id = stem if case_id is None else case_id
    digest = sha256_file(source)
    x, sr = decode(source)
    result = run_dsp_harmonic_bwe_preview(x, sr, cutoff_hz)
    metadata = {
        "case_id": case_id, "arm": ARM, "rate": sr, "source_sha256": digest,
        "observed_cutoff_hz": result.observed_cutoff_hz, "bypassed": result.bypassed,
        "reason": result.reason, "synthesized_hf_band": result.synthesized_hf_band,
        "is_generative_preview": result.is_generative_preview,
        "not_original_restoration": result.not_original_restoration, "files": {},
    }
    if result.bypassed:
        return metadata

    files = {"derivative_flac": f"{stem}.hf_preview.flac",
             "synthesized_band_only_flac": f"{stem}.synthesized_band_only.flac",
             "sidecar_json": f"{stem}.hf_preview.sidecar.json"}
    if directory.is_symlink():
        raise ValueError(f"refusing symlink preview directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    for name in files.values():
        path = directory / name
        if path.is_symlink() or path.exists():
            raise ValueError(f"refusing existing preview output or link: {path}")

    common = {
        "SYNTHESIZED_HF_BAND": "true", "OBSERVED_CUTOFF_HZ": f"{result.observed_cutoff_hz:.1f}",
        "IS_GENERATIVE_PREVIEW": "true", "NOT_ORIGINAL_RESTORATION": "true",
        "ENHANCE_OPT_IN_DERIVATIVE": "true", "SOURCE_SHA256": digest,
        "BWE_ARM": ARM, "CASE_ID": case_id, "MR_SYNTHESIZED_HF": "1",
    }
    tags = {"derivative_flac": {**common, "BWE_TRACK_ROLE": "bwe_preview_derivative"},
            "synthesized_band_only_flac": {**common, "BWE_TRACK_ROLE": "synthesized_band_only"}}
    # Stage all three before publication. link() never overwrites an existing
    # inode, including a source alias planted after the preflight above.
    with TemporaryDirectory(dir=directory, prefix=".hf-") as temp:
        stage = Path(temp)
        preview_hash = _tagged_flac(stage / files["derivative_flac"], result.preview, sr,
                                    tags["derivative_flac"])
        band_hash = _tagged_flac(stage / files["synthesized_band_only_flac"],
                                 result.synthesized_band, sr, tags["synthesized_band_only_flac"])
        metadata.update(schema="e7-bwe-preview-sidecar/v1", bits=24, files=files, tags=tags,
                        enhance_opt_in_derivative=True, source_untouched_verified=True,
                        derivative_sha256=preview_hash, synthesized_band_sha256=band_hash)
        (stage / files["sidecar_json"]).write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if sha256_file(source) != digest:
            raise RuntimeError("source changed during HF synthesis")
        for name in files.values():
            os.link(stage / name, directory / name)
    if sha256_file(source) != digest:
        raise RuntimeError("source changed during HF preview export")
    return metadata
