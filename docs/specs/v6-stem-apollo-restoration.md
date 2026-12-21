# Music Restoration v6 — Stem Restoration & Apollo Codec Rescue Spec (Frozen R3)

- **Status:** **FROZEN — Stage 3 Approved (`2/2 Verdict: APPROVE` at Round 3, 2026-12-21; `deepseek-v4.1-flash` + `gpt-6.3-astra`, `0` P0/P1).** Awaiting explicit owner greenlight before Stage 4 and Colab GPU allocation.
- **Base commit:** `master` @ `a7ce6f9` (`v5.1`)
- **Default regression baseline:** Local CPU `v5.1` (`enable_colab: false`, `0 CU`) remains unchanged and default.
- **Frozen invariant:** `rnext/dsp/stereo_safety.py` SHA-256 `017e5b26407480007b443a4bb6e9cc2f2b16079e43db7e1139bb1e9b96f919c8` MUST remain byte-exact.

---

## 1. Goals & Non-Goals

### Goals (Owner-approved in Stage 1 Grilling, 2026-12-21)
1. **Opt-in GPU stem restoration (`drums`, `bass`, `vocals`, `other`)** via `BS-RoFormer` (vocals/instrumental split) + `HTDemucs v4 FT` (drums/bass/other split on `inst = x - vocals`), with an `HTDemucs v4` 4-stem fallback mode (`htdemucs_only`).
2. **Exact delta recombination** (`y = x + Σ(g_s * restored_s - stem_s)`) in canonical `float64` order, guaranteeing bit-exact zero-touch (`np.array_equal(y, x)`, `output_gain_db = 0.0`, `0 FP`) when zero stems are modified and preserving separator residual/bleed untouched inside `x`.
3. **Deterministic reversible per-stem DSP + bounded micro-rebalance** (strictly disabled on `v5_preserve == true` tracks — `UNSUPPORTED_EDIT`):
   - `drums`: `declip` (when parent has `hard_clip_evidence`), `transient_expand` (when parent has `limited_evidence`)
   - `bass`: `declip` (when parent has `hard_clip_evidence`), `de_mud` (`160–350 Hz`, `<= 2.0 dB` cut)
   - `vocals`: `de_ess` (`4.5–9.0 kHz`, `<= 3.5 dB` dynamic band-only cut); **no generative dereverb**
   - `other`: `declip` (when parent has `hard_clip_evidence`), `de_mud` (`220–400 Hz`, `<= 1.5 dB` cut), conservative `transient_expand` (when parent has `limited_evidence`)
   - `gain_db`: scalar micro-rebalance strictly in `[-1.5, +1.5] dB` (only on non-preserved tracks)
4. **Opt-in MP3/low-bitrate codec rescue (`JusperLee/Apollo`, 44.1 kHz Band-Split GAN)** behind `rnext/plugins/colab.py`, strictly emitting a **separate tagged companion artifact** under `previews/` (`preview_kind: "apollo_rescue"`, never silently overwriting master PCM or entering the master ABX slot).
5. **Deterministic anti-hallucination gate** executed on the **final reopened decoded FLAC** bound to `candidate_sha256` (timing lag, onset Pearson `r`, 12-bin chroma cosine, gain-aligned observed-band RMS gap, stereo `|corr_delta|`, exact shape, fail-closed on `NaN`/empty/silent non-identity).
6. **Enforceable budgets & quota shield:**
   - Cumulative Colab GPU ledger cap: **`4–10 CU` (`4_000_000..10_000_000` micro-CU)** *maximum authorized job cap* (not minimum spend!), enforced via atomic SQLite `ledger` reservations + pre-allocation `colab-pending.json` + mandatory `recover()` teardown before any subsequent allocation.
   - Shared Audio-QA USD ledger cap: **`<= $2.00` (`2_000_000` micro-USD)**. Primary **`gpt-6.3-astra`** full-scope 2-way exact-SHA native `pass` (`<= 15 s` excerpt window) is **always mandatory** for live master publication; optional **`gemini-4-neon`** second critic shares the same ledger, is auto-skipped when AGY Gemini 7d shield is active or quota `< 15%` (stored outside `tool_verdicts.status`), and can **never** override an Astra veto.

### Non-Goals
- Replacing or degrading default CPU `v5.1` / `mr add-album --auto`.
- Generative vocal dereverb, stem re-synthesis, or prompt-driven full-track regeneration in v6 acceptance.
- Instantiating or executing **`AMAAI-Lab/SonicMaster`** or **`NVIDIA/A2SB`** in v6 runtime/acceptance (reference-only rows excluded from runtime `model_manifest`).
- Modifying `rnext/dsp/stereo_safety.py`, relaxing `-1.0 dBTP`, relaxing `v5_preserve`, or relaxing `0 FP` on `10/10` clean battle / `2/2` dense-clean mixed controls.
- Committing copyrighted audio, model weights, secrets, or private home-directory paths to git.

---

## 2. Pinned Model Manifest (Verified Upstream URLs, Exact Bytes, SHA-256 & Licenses)

> **Why Demucs SHA-256 prefixes match filename suffixes:** Meta PyTorch Hub intentionally names official Demucs checkpoints `<sig>-<sha256[:8]>.th` (confirmed via `facebookresearch/demucs/main/demucs/remote/files.txt` and HTTP `HEAD` `Content-Length` checks against `dl.fbaipublicfiles.com`, 2026-12-21).

> **Mandatory pre-deserialization verification (`MODEL_HASH_MISMATCH`):** Every checkpoint **and** YAML config MUST be verified against exact byte length AND SHA-256 **before** parsing (`yaml.safe_load` only), importing, deserializing, or invoking any loader (`torch.load(..., weights_only=True)` for `.ckpt`/`.bin`; no unrestricted pickle fallback; no automatic Hub download bypassing manifest verification). **Demucs `.th` loading rule:** `V6-T1` MUST verify whether each pinned `.th` loads cleanly with `torch.load(..., weights_only=True)` (plus safe allowlisted globals only if strictly non-code tensors/dtypes); if a `.th` requires unsafe arbitrary unpickling, `V6-T1` fails closed (`UNSAFE_CHECKPOINT_FORMAT`) or requires a one-time offline safetensors conversion whose output SHA-256 is pinned before `V6-T4` runs.

> **Usage-scope / license gate (`LICENSE_UNAPPROVED`):** `model_manifest.py` encodes `license_evidence_url`, `license_status` (`"approved"` | `"unresolved"`), `approved_scope: "private_noncommercial_personal"`, `redistributable: false`, and full `attribution` metadata per checkpoint. Repository MIT code license does **not** cover third-party weights. **A matching SHA-256 alone does NOT authorize execution:** pre-inference checks fail closed with `LICENSE_UNAPPROVED` whenever `license_status != "approved"` or `license_evidence_url` / required attribution is missing. Ticket `V6-T1` MUST collect authoritative upstream license/permission evidence for each runtime weight before marking `license_status: "approved"` (any checkpoint whose upstream grant cannot be verified stays `"unresolved"` and non-executable). `Apollo` carries mandatory `CC BY-SA 4.0` attribution (`"Apollo by JusperLee / Look2Hear (Tsinghua University & Tencent AI Lab), licensed under CC BY-SA 4.0 — https://github.com/JusperLee/Apollo/blob/main/LICENSE"`) in every `.sidecar.json` and Vorbis tag.

### 2.1 Runtime Checkpoints (`rnext/cloud/model_manifest.py`)

| Role | Filename & Immutable Upstream URL | Exact Bytes | SHA-256 | Code / Weights License |
|---|---|---:|---|---|
| Primary vocal/inst (`BS-RoFormer` ViperX 1297) | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (`https://huggingface.co/KitsuneX07/Music_Source_Sepetration_Models/resolve/b7b7daa869684790fb1704a050f737fefc77e469/vocal_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt`) | `639,331,213` | `5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa` | MIT (`MSST`/`audio-separator`) / Community (evidence required in `V6-T1`) |
| Alt vocal/inst (`Mel-Band RoFormer` ViperX 3005) | `model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt` (`https://huggingface.co/KitsuneX07/Music_Source_Sepetration_Models/resolve/b7b7daa869684790fb1704a050f737fefc77e469/vocal_models/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt`) | `1,007,816,988` | `21b9d0958e35b8ebfbe2afe69bbd5444e5ffe2f5d80ae0d583b833d2f3c0d139` | MIT (`MSST`/`audio-separator`) / Community (evidence required in `V6-T1`) |
| `HTDemucs v4 FT` — `drums` | `f7e0c4bc-ba3fe64a.th` (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/f7e0c4bc-ba3fe64a.th`) | `84,141,271` | `ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066` | MIT / Meta FAIR research-only (non-commercial) |
| `HTDemucs v4 FT` — `bass` | `d12395a8-e57c48e6.th` (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/d12395a8-e57c48e6.th`) | `84,141,271` | `e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6` | MIT / Meta FAIR research-only (non-commercial) |
| `HTDemucs v4 FT` — `other` | `92cfc3b6-ef3bcb9c.th` (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/92cfc3b6-ef3bcb9c.th`) | `84,141,271` | `ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2` | MIT / Meta FAIR research-only (non-commercial) |
| `HTDemucs v4 FT` — `vocals` (fallback) | `04573f0d-f3cf25b2.th` (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th`) | `84,141,271` | `f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49` | MIT / Meta FAIR research-only (non-commercial) |
| `HTDemucs v4` 4-stem (fast T4 fallback) | `955717e8-8726e21a.th` (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`) | `84,141,911` | `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | MIT / Meta FAIR research-only (non-commercial) |
| Codec rescue (`JusperLee/Apollo`, 44.1 kHz) | `pytorch_model.bin` (`https://huggingface.co/JusperLee/Apollo/resolve/c68bd80fdd9c0d93d2f4a833cb154624f660a561/pytorch_model.bin`) | `66,541,845` | `99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76` | CC BY-SA 4.0 / CC BY-SA 4.0 |

### 2.2 Pinned Upstream YAML Configs (verified live 2026-12-21, zero placeholders!)

| Paired Model | Config URL | Exact Bytes | SHA-256 |
|---|---|---:|---|
| `BS-RoFormer` 1297 | `https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml` | `1,881` | `42e5635ceab7287b83d9591c9880966f0b61cff26a0a40a29d236bacb32e5f2c` |
| `Mel-Band RoFormer` 3005 | `https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_mel_band_roformer_ep_3005_sdr_11.4360.yaml` | `1,404` | `4e0a24c9078b007caeea94efaad78ed4f29d4f44a80a6aefc4295bff09490314` |
| `HTDemucs v4 FT` | `https://raw.githubusercontent.com/facebookresearch/demucs/main/demucs/remote/htdemucs_ft.yaml` | `149` | `69470b8c1bbd674437b51bc9fb491327a10ab0396b702c93389b9cf750016346` |
| `HTDemucs v4` 4-stem | `https://raw.githubusercontent.com/facebookresearch/demucs/main/demucs/remote/htdemucs.yaml` | `21` | `239c445d0b14454d541ad8bd9bb271c9e536d267e8a4625208744cbb2e7bb66c` |
| `JusperLee/Apollo` | `https://raw.githubusercontent.com/JusperLee/Apollo/main/configs/apollo.yaml` | `2,078` | `27a428650ede81dc77cefee56f196d4e9f8ab169fb481178eb282192ac98bf91` |

### 2.3 Excluded Reference-Only Models (NOT in runtime manifest)
- `AMAAI-Lab/SonicMaster` (`model.safetensors`, `3,452,039,648` B, `d6af2075...`, Apache-2.0, `16–24 GB` VRAM, higher hallucination risk) — R&D only.
- `NVIDIA/A2SB` (NVIDIA OneWay Non-Commercial, `12–16 GB` VRAM, BWE/inpainting focus) — R&D only.

### 2.4 Sequential VRAM Chunking & OOM Teardown (Colab T4 16 GB target)
Models execute **strictly sequentially**; after each stage: `del model; gc.collect(); torch.cuda.empty_cache()`. Max single-track duration on T4: **`20 min` (`1200 s`)** — longer tracks fail closed (`TRACK_TOO_LONG`) before VM allocation.
- `BS-RoFormer` / `Mel-Band RoFormer`: `chunk_seconds=10`, `overlap_seconds=2`, `batch_size=1` (peak ~8–12 GB).
- `HTDemucs v4 FT` / `htdemucs`: `segment=7.8`, `overlap=0.25`, `shifts=1` (peak `< 6 GB`).
- `Apollo`: `chunk_seconds=10`, `overlap_seconds=2`, `chunk_batch_size=1`, raised-cosine overlap-add (peak `< 6 GB`).
- On `torch.cuda.OutOfMemoryError` or any worker exception: write failure status, exit non-zero, trigger `colab_plugin.recover()` teardown, and retain unresolved CU reservation if shutdown cannot be confirmed.

---

## 3. Architecture & Exact Contracts

### 3.1 Resampling, Channels & Exact Delta Recombination (`rnext/dsp/stems.py`)
1. **Resampling & channel alignment (shared helper):**
   - Ratio: `frac = Fraction(target_sr, src_sr).limit_denominator(1000)`; `up, down = frac.numerator, frac.denominator`.
   - Filter: `scipy.signal.resample_poly(x64, up, down, axis=0, window=('kaiser', 5.0))` in `float64`.
   - Frame-count invariant: round-trip output is symmetrically trimmed (or zero-padded on tail if `len < orig`) to **exact original `len(x)`** (`frame_count` identical, `0` sample bulk drift; tests at `44.1 / 48 / 96 kHz` odd lengths verify envelope lag `<= 0.5 ms`).
   - Mono inputs: duplicate `np.repeat(x, 2, axis=1)` before 2-channel models, downmix `out.mean(axis=1, keepdims=True)` after separation/rescue.
2. **Two-stage separation (default `roformer_htdemucs`):**
   - Stage A: `BS-RoFormer` extracts `vocals` at 44.1 kHz (resampled back to native `sr` if needed). Define `inst = x - vocals`.
   - Stage B: `HTDemucs v4 FT` (`drums`, `bass`, `other` only — skips redundant 4th `vocals` model) separates `inst`.
   - Fallback (`htdemucs_only`): single 4-stem `955717e8-8726e21a.th` pass on `x`.
3. **Canonical artifact precision & Delta Recombination:**
   - Stems are cached under `job.output('stems', track_id, '<stem>.flac')` as **quantized PCM24 FLAC** (`write_flac24`).
   - Both `stem_dsp` and delta recombination load `stem_s = decode(stem_path).astype(np.float64)` — **the exact same quantized FLAC artifact** (eliminating quantization mismatch!).
   - Canonical accumulation order: `STEM_ORDER = ("bass", "drums", "other", "vocals")`.
   - Exact zero-touch canonicalization: `g_s = 1.0 if gain_db_s == 0.0 else 10.0 ** (gain_db_s / 20.0)`. For each stem, if `np.array_equal(restored_s, stem_s)` and `gain_db_s == 0.0`, skip accumulation (`delta_s = 0.0` identically).
   - Formula: `y = x.astype(np.float64) + sum_s (g_s * restored_s - stem_s)`.
   - Zero-delta branch (`all skipped`): copy source bytes verbatim, `output_gain_db = 0.0`, guaranteeing **`np.array_equal(y, x)` (`0 FP`)**.
   - Non-zero delta branch: trim once to `DELIVERY_TARGET = -1.06 dBTP` via `output_gain_db = min(0.0, -1.06 - peak_dbfs(y, sr))`, write PCM24 FLAC, reopen decoded PCM for `anti_hallucination` and `commit._safety`.
4. **Absolute `v5_preserve` invariant:**
   - On `v5_preserve == true` tracks, **ALL** non-identity `render_stem_candidate` requests fail closed with **`UNSUPPORTED_EDIT`** (no exception in v6 MVP). `stem_separate` also rejects `v5_preserve == true` tracks with `UNSUPPORTED_EDIT` before spending CU unless `allow_inspect_stems: true` is passed for read-only analysis (which still cannot authorize edits).

### 3.2 Deterministic Per-Stem DSP & Authorization Matrix (`rnext/dsp/stem_dsp.py`)

| Tool | Allowed Stems | Required Evidence Gate | Exact Algorithm & Bounds |
|---|---|---|---|
| `declip` | `drums`, `bass`, `other` | `parent.clip_diagnosis.hard_clip_evidence == true` (AND `not parent.v5_preserve`) | Mask computed on **stem PCM** via `diagnosis.clip_mask(stem_pcm, sr, track.bits)` (if stem has 0 masked samples → bit-exact no-op); calls `rust_backend` `v5_tuned`. Note: in `commit._safety`, stem masters pass `raw=None` to `stereo_safety` (plus `anti_hallucination` against `(x, y)`), because edits occur per stem rather than outside the mix clip mask. |
| `transient_expand` | `drums`, `other` (`vocals`/`bass` → `UNSUPPORTED_EDIT`) | `parent.dynamics.limited_evidence == true` (AND `not parent.v5_preserve`) | Calls `mr_dsp.transient_expand(stem, stem, sr, strength=s)` with `0.0 <= s <= 0.5` (out-of-range → `INVALID_ARGUMENT`). |
| `de_ess` | `vocals` only | `not parent.v5_preserve` AND active sibilance ratio `>= 0.25` | 4th-order zero-phase Butterworth bandpass `4500–9000 Hz` (`sosfiltfilt`); 10 ms RMS envelope; `ratio_t = E_band / max(E_total, 1e-12)` on active frames (`rms_10ms >= p90 - 15 dB`). Exact gain law: `g_raw = 10 ** (-max_reduction_db * clip((ratio_t - 0.25) / 0.35, 0.0, 1.0) / 20.0)` (active frames, else `1.0`), smoothed with one-pole attack `3 ms` / release `40 ms` and linearly interpolated per sample. Applied strictly to the extracted band: `out = stem - band + g_t * band` (`max_reduction_db` in `(0, 3.5]`, default `3.0`; out-of-range → `INVALID_ARGUMENT`). Below threshold → bit-exact no-op. Out-of-band residual strictly outside `[3500, 11000] Hz` (outside filter transition skirts): **`<= -40 dB`** relative to peak in-band reduction. |
| `de_mud` | `bass`, `other` only | `not parent.v5_preserve` AND low-mid excess `>= +3.0 dB` (`bass`) / `>= +2.5 dB` (`other`) | Static zero-phase peaking biquad (`Q = 1.4`, `sosfiltfilt`): `bass` `160–350 Hz` (cut `<= 2.0 dB`), `other` `220–400 Hz` (cut `<= 1.5 dB`). Excess = band RMS − median RMS over `100–4000 Hz` (30-band power). Below threshold → bit-exact no-op. Out-of-range `cut_db` → `INVALID_ARGUMENT`. |
| `gain_db` | any stem | `not parent.v5_preserve` | Scalar `-1.5 <= gain_db <= +1.5` (out-of-range → `INVALID_ARGUMENT`). `0.0` canonicalizes to skipped identity. |

### 3.3 Exact Anti-Hallucination Gate (`rnext/dsp/anti_hallucination.py`)
Runs deterministically on CPU on the **final reopened decoded FLAC** `(x, y_delivered, sr)` (bound to `candidate_sha256` in tool record and **re-verified at `commit_album`**):
1. **Gain alignment (for level-independent comparisons):** `g_align = median(rms_active(y)) / median(rms_active(x))`; `y_norm = y / g_align` (used ONLY for observed-band RMS gap, never mutating audio!).
2. **Exact sub-frame timing lag & drift:** mono-sum `x_m, y_m`; 1 ms RMS envelope (`hop = max(1, sr // 1000)`); normalized cross-correlation over `±50 ms` + parabolic peak interpolation (~`0.1 ms` resolution). Checked both **globally** and across **3 equal thirds** of the track (start/middle/end) so symmetric `±5 ms` drift cannot cancel to `0 ms`. Limit: **`<= 1.0 ms`** (stem master) / **`<= 2.0 ms`** (Apollo companion). Active-frame masks for steps 1, 3, and 4 are always computed from the **reference signal `x_m`**.
3. **Onset fidelity:** `o(z) = max(0, diff(log1p(100 * rms_10ms(z))))` on active frames (`rms_10ms(x_m) >= p95 - 20 dB`). Zero-lag Pearson `r` between `o(x_m)` and `o(y_m)`. Limit: **`>= 0.90`** (stem) / **`>= 0.82`** (Apollo).
4. **Pitch/harmony (chroma):** Hann `N=4096`, `100 ms` hop, `80 Hz–4 kHz` projected to 12 equal-tempered pitch classes (`A4=440 Hz`), L2-normalized per active frame (`rms >= p95 - 20 dB`); median cosine similarity. Limit: **`>= 0.97`** (stem) / **`>= 0.90`** (Apollo).
5. **Observed-band RMS gap:** Welch power spectrum on `x_m` vs `y_norm_m` across `[100 Hz, min(cutoff_hz or 16000, 0.9 * sr / 2)]`. Limit: **`<= 1.0 dB`** (stem) / **`<= 1.5 dB`** (Apollo). (Handles `sr < 32 kHz` and `cutoff_hz=None` safely.)
6. **Stereo image:** `|corr_delta|` (for mono: defined as `0.0`). Limit: **`<= 0.02`** (stem) / **`<= 0.06`** (Apollo).
7. **Shape & finiteness:** identical `(samples, channels)`; empty, all-zero silence, or any `NaN`/`Inf` metric fails closed (`passed: false`) on non-identity edits (true zero-delta `identity` returns `passed: true, skipped_identity: true`).

### 3.4 Tool API Schemas, Apollo Companion & Lossy Companion-Only Publication (`rnext/tools/`, `rnext/cloud/v6_worker.py`)
- **Explicit Tool API schemas (`rnext/tools/schema.py`, all `additionalProperties: false`):**
  - `stem_separate`: input `{job_id, track_id, mode: "roformer_htdemucs"|"htdemucs_only" (default "roformer_htdemucs"), allow_inspect_stems: bool (default false)}`. Output `{stems_artifact_id, track_id, source_sha256, mode, model_manifest_ids, stem_files: {bass, drums, other, vocals}, stem_sha256s: {...}, residual_rms_db, cu_micro}`.
  - `render_stem_candidate`: input `{job_id, track_id, stems_artifact_id, scope: "excerpt"|"full", excerpt_id? (required iff scope="excerpt"), stem_recipes: {bass?, drums?, other?, vocals?}}` where each stem entry allows `{declip?: {...}, transient_expand?: {strength: [0,0.5]}, de_ess?: {max_reduction_db: (0,3.5]}, de_mud?: {cut_db: [0, 2.0 or 1.5]}, gain_db?: [-1.5, 1.5]}`.
    - **Mapping into existing `candidate['steps']` contract:** stores `steps: [{"tool": "stem_mix", "params": {"stems_artifact_id": ..., "mode": ..., "stem_recipes": {...}}}]`. `commit._authorize` recognizes `"stem_mix"` and recursively validates **every** nested per-stem tool against §3.2's evidence matrix (zero bypass!). `commit._safety` passes `raw=None` to `stereo_safety` for `"stem_mix"`. `report.py` renders the per-stem recipe breakdown cleanly.
  - `apollo_rescue`: input `{job_id, track_id, allow_lossy_override: bool (default false)}`. Output `{candidate_id, preview_kind: "apollo_rescue", is_generative_preview: true, not_original_restoration: true, synthesized_codec_rescue: true, preview_artifacts: {derivative_flac, sidecar_json}, preview_sha256: {...}, model_sha256, model_license, attribution, resampled_for_apollo: bool, anti_hallucination: {...}, cu_micro}`.
- **Lossy ingestion & companion-only publication contract (does NOT relax v5.1 lossless intake!):**
  - Ordinary `init_job` continues rejecting `.mp3`.
  - Dedicated opt-in flag `allow_lossy_input: true` (valid ONLY when `enable_colab: true`, `not offline`) enters **companion-only mode**: records `original_mp3_sha256` + deterministic `ffmpeg` decoded PCM24 staging file (reference material only — **never** an authorized master!).
  - In `allow_lossy_input: true` jobs, `commit_album` accepts `plan: [{"track_id": ..., "apollo_candidate_id": ...}]` (rejects `recipe_candidate_id` master slots with `INVALID_ARGUMENT`), generates **NO** master FLAC and **NO** master ABX slot, independently verifies original MP3 binding + staging PCM + Apollo sidecar + `mutagen` Vorbis tags + final `anti_hallucination.passed == true`, and publishes strictly `previews/*` + `report.html`/`report.json`/`SHA256SUMS`!
- **Distinct `apollo_rescue` preview schema (never loosens `hf_preview` 3-file contract!):**
  - Collision-resistant paths under `job.output('previews', ...)`:
    - `derivative_flac`: `previews/<track_id>-<candidate_id>.apollo_rescue.flac`
    - `sidecar_json`: `previews/<track_id>-<candidate_id>.apollo_rescue.sidecar.json`
  - Required flags on candidate record & sidecar: `preview_kind: "apollo_rescue"`, `is_generative_preview: true`, `not_original_restoration: true`, `synthesized_codec_rescue: true`, `model_sha256`, `model_license: "CC-BY-SA-4.0"`, `source_sha256`, `resampled_for_apollo: bool`, `anti_hallucination: {...}`.
  - Required Vorbis tags written & **independently re-parsed via `mutagen.flac.FLAC` at `commit_album` assembly time** (matching container SHA alone cannot bypass missing/conflicting tags!):
    `MR_SYNTHESIZED_CODEC_RESCUE=1`, `IS_GENERATIVE_PREVIEW=1`, `NOT_ORIGINAL_RESTORATION=1`, `MR_MODEL_SHA256=<exact sha256>`, `MR_MODEL_LICENSE=CC-BY-SA-4.0`, `MR_SOURCE_SHA256=<source sha256>`.
  - Any missing/mismatched tag or `anti_hallucination.passed != true` blocks publication of that companion. Never labeled as `synthesized_hf_band` and never placed in the master ABX slot.

### 3.5 Sandbox, Offline Guard, Cumulative CU Ledger & Dispatch
- **Sandbox (`job.guard` / `job.verify`):**
  - Every write (temp downloads, 4 stem FLACs, stem manifest, Apollo FLAC/sidecar) goes through `job.output(...)` / `job.guard(..., output=True)` (rejects symlinks/traversal with `PATH_FORBIDDEN`).
  - Every read (including **all 4 individual stem FLACs**, not just the index JSON!) calls `job.verify(..., scratch=True)` bound to `(job_id, track_id, source_sha256, model_manifest_id, file_sha256)`.
- **Offline & discovery gate:**
  - `handlers.py` and MCP `tools/list` hide **all 3 GPU tools** (`colab_tool`, `stem_separate`, `apollo_rescue`) whenever `job.offline == true` OR `not ColabPlugin(job.enable_colab, job.cu_cap_micro).enabled`.
  - Direct calls return **`PLUGIN_DISABLED`** before any cloud import, network call, or VM allocation.
- **Cumulative CU ledger & single-VM dispatch (`colab_runner.py` + `gpu.py`):**
  - Register new tasks `v6_stem_separate`, `v6_apollo_rescue` in `colab_worker.VALID_TASKS` and extend `_pack_album` to pack `v6_worker.py`, `model_manifest.py`, `anti_hallucination.py`.
  - Reuse `_BoundedRunner` + pre-allocation `colab-pending.json` + `colab_plugin.recover()` (runs before every new allocation even when `enable_colab == false`).
  - Atomic `state.reserve(job_id, "CU", request_key, max_alloc_cu_micro, job.cu_cap_micro)` BEFORE allocation; cumulative `state.exposure(job_id, "CU") <= job.cu_cap_micro <= 10_000_000` enforced across ALL allocations and retries (single sequential VM session preferred for `stem_separate` + `apollo_rescue`). **Each allocation's `_BoundedRunner` execution deadline, balance check, and teardown allowance MUST be computed from its own `max_alloc_cu_micro` reservation, never the larger `job.cu_cap_micro`!** Reject any allocation whose reservation cannot cover safe execution + teardown. Measured overrun or unconfirmed shutdown retains the full reservation and blocks further allocations and publication.

### 3.6 Cross-Family Audio-QA & `gemini-4-neon` Shield Semantics
- **Mandatory primary critic:** `gpt-6.3-astra` full-scope 2-way exact-SHA native `pass` (`<= 15 s` excerpt window).
- **Optional second critic (`second_critic: "gemini-4-neon"`):**
  - Shares the exact same `ledger` (`USD`, `2_000_000` micro-USD cap, atomic reservations).
  - **Exact shield & quota sources:** `~/.local/state/darkfactory/gemini-shield-until.txt` (ISO-8601 UTC expiry) and `~/.local/state/darkfactory/gemini-quota.json` (`{"remaining_pct": float, "updated_utc": ISO-8601}`, max staleness `<= 3600 s`). Active shield, `remaining_pct < 15.0`, missing, malformed, or stale (`> 3600 s`) → auto-skip (`second_critic.status = "skipped_quota_shield"`, **zero network call**!).
  - **Transport, auth & cost contract (when enabled & unshielded):** `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent` with `GEMINI_API_KEY` (missing key → fail-closed `AUDIO_QA_STOPPED`, never downgraded to skip or mock); response parsed strictly into the same `verdict`/`defects`/`evidence` schema as `critic._verdict`. Conservative reservation: `73_728` micro-USD per 2-way comparison (settled from usage metadata; any provider/timeout error stops publication with `AUDIO_QA_STOPPED`).
  - Skip status `"skipped_quota_shield"` is stored in a **separate `second_critic` field** (never in `tool_verdicts.status`), so `commit._trials()` and `full_verdict()` stay strict!
  - If a real Gemini call executes: `pass` is recorded alongside Astra; a real `flag`/`unsure` verdict **blocks publication** (conservative fail-closed); **no** second critic result or skip can ever override an Astra veto.

---

## 4. Verification & Acceptance Criteria (for Stage 4–6, **after** owner approves Stage 3)

1. **Zero regression on `v5.1`:** `cargo test --release`, full `pytest` (`741+` existing + new v6 tests, `0` skips/weakened assertions), `v5_battle_benchmark` (`10/10` clean bit-exact, `v5-rust` `28/30` vs SS-PEW), `v5_mixed_benchmark` (`0` FP, `2/2` dense-clean bit-exact), `rnext/dsp/stereo_safety.py` SHA-256 unchanged.
2. **Offline CPU contract proofs (`0 CU`):**
   - `model_manifest`: mismatched byte count or SHA-256 fails closed (`MODEL_HASH_MISMATCH`) **before** any `torch.load` / `yaml.safe_load` invocation; `license_status != "approved"` or missing `license_evidence_url`/attribution fails closed (`LICENSE_UNAPPROVED`) even when SHA-256 matches; `SonicMaster`/`A2SB` excluded from runtime manifest.
   - `stems` & `stem_dsp`: zero-delta `np.array_equal(y, x)` (`output_gain_db == 0.0`); `gain_db = 1e-17` & `0.0` determinism; `|gain_db| > 1.5` → `INVALID_ARGUMENT`; `de_ess` `<= -40 dB` out-of-band residual outside `[3500, 11000] Hz` & no-op below threshold; `de_mud` no-op below excess threshold; `v5_preserve` → `UNSUPPORTED_EDIT` on every non-identity stem tool; stem `declip` on clipped stem; `44.1 / 48 / 96 kHz` odd-length + mono/stereo round-trip frame alignment.
   - `anti_hallucination`: catches `5 ms` static shift, symmetric `±5 ms` windowed drift, pitch-shifted note (`chroma < 0.97`), dropped attack (`onset_r < 0.90`), post-trim observed-band violation, `NaN`/empty/silent non-identity; passes gain-trimmed valid candidate.
   - Colab dispatch, CU ledger & sandbox (mocked E2E transport): `PLUGIN_DISABLED` when disabled / offline / out-of-range CU; cumulative exposure blocks 2nd allocation over cap; partial-reservation `_BoundedRunner` deadline test (`job_cap = 8 CU`, `max_alloc_cu_micro = 4 CU` enforces 4 CU deadline, not 8 CU); `colab-pending.json` crash recovery teardown; symlinked stem dir → `PATH_FORBIDDEN`; modified individual stem FLAC → `HASH_MISMATCH`.
   - Apollo, companion-only MP3 & second critic: recomputed digest with missing/wrong Vorbis tag blocked at `commit_album`; Apollo rejected as master candidate; `allow_lossy_input: true` E2E publishes strictly `previews/*` + report (NO master FLAC, NO master ABX slot); shield active / quota `14.99%` / stale `> 3600 s` / unreadable quota skips Gemini without blocking Astra `pass`; missing `GEMINI_API_KEY` when unshielded → `AUDIO_QA_STOPPED`; Gemini `flag` blocks publication; Gemini `pass` never overrides Astra veto; shared `$2.00` cap exhaustion blocks further calls.
3. **Live GPU pilot (requires explicit owner OK after Stage 3, `4–10 CU` cap, `<= $2.00` USD cap):**
   - *Courtesy Call* (or dense loudness-war track) through `BS-RoFormer + HTDemucs v4 FT` delta recombination vs **level-matched `v5.1` stereo-sum comparator** (explicit standalone ABX pack, NOT just source-vs-v6!) → `anti_hallucination` PASS → `stereo_safety` PASS → live `gpt-6.3-astra` PASS.
   - 1 genuine `96–128 kbps` MP3 through `Apollo` (`allow_lossy_input: true`) → isolated `previews/` companion → independent Vorbis check PASS → `anti_hallucination` PASS.
   - Verified VM teardown (`recover()` clean, `0` stray sessions), sanitized receipt `docs/validation/v6/v6-live.json` (allowlist: model/config hashes, aggregate CU/USD spend, gate outcomes, critic status, teardown confirmation — **zero** raw logs, private home-directory paths, credentials, session configs, audio, or weights), `dfc hygiene-check` (`0 hits`).

---

## 5. Atomic Tickets (Stage 4 Plan — execute only after `2/2 APPROVE` + owner OK)

| Ticket | Scope | AllowedPaths | Depends | L1 Gate |
|---|---|---|---|---|
| **V6-T1** | Pinned model & YAML manifest (`rnext/cloud/model_manifest.py`) with exact verified URLs/bytes/SHA-256/licenses/policy checks, pre-deserialization verification helper (`MODEL_HASH_MISMATCH`), and Demucs `.th` `weights_only=True` compatibility check (`UNSAFE_CHECKPOINT_FORMAT`). | `rnext/cloud/model_manifest.py`, `tests/test_v6_model_manifest.py` | — | `pytest tests/test_v6_model_manifest.py` |
| **V6-T2** | Pure CPU stem math, resampling helper & deterministic DSP (`rnext/dsp/stems.py`, `rnext/dsp/stem_dsp.py`): canonical `float64` delta recombination (`y == x`), `resample_poly` Kaiser 5.0 round-trip, `de_ess`, `de_mud`, bounded `gain_db`, stem `declip` / `transient_expand` routing. | `rnext/dsp/stems.py`, `rnext/dsp/stem_dsp.py`, `tests/test_v6_stems.py` | V6-T1 | `pytest tests/test_v6_stems.py` |
| **V6-T3** | Anti-hallucination gate (`rnext/dsp/anti_hallucination.py`): 1 ms + parabolic lag, 10 ms onset Pearson `r`, 12-bin chroma cosine, gain-aligned observed-band RMS, mono/empty/NaN fail-closed guards. | `rnext/dsp/anti_hallucination.py`, `tests/test_v6_anti_hallucination.py` | V6-T2 | `pytest tests/test_v6_anti_hallucination.py` |
| **V6-T4** | Colab GPU worker, runner dispatch & cumulative CU ledger (`rnext/cloud/v6_worker.py`, `rnext/cloud/colab_runner.py`, `rnext/cloud/colab_worker.py`, `rnext/album/gpu.py`, `rnext/plugins/colab.py`): `VALID_TASKS` + `_pack_album` + `_BoundedRunner` + `colab-pending.json` + atomic CU `state.reserve` + sequential VRAM chunking + OOM teardown + chunked `Apollo` 44.1 kHz writer. | `rnext/cloud/v6_worker.py`, `rnext/cloud/colab_runner.py`, `rnext/cloud/colab_worker.py`, `rnext/album/gpu.py`, `rnext/plugins/colab.py`, `tests/test_v6_colab_worker.py`, `tests/test_plugin_colab.py` | V6-T1, V6-T3 | `pytest tests/test_v6_colab_worker.py tests/test_plugin_colab.py` |
| **V6-T5** | Tool API, MCP filtering, `commit_album`, `store.py`, `pipeline.py`, optional shield-aware `gemini-4-neon` second critic, independent `mutagen` Apollo tag verifier, `allow_lossy_input` opt-in & `report.html` badges. | `rnext/tools/schema.py`, `rnext/tools/handlers.py`, `rnext/tools/commit.py`, `rnext/tools/manifest.py`, `rnext/tools/mcp.py`, `rnext/album/critic.py`, `rnext/album/store.py`, `rnext/album/pipeline.py`, `rnext/album/report.py`, `tests/test_v6_tools_api.py` | V6-T2, V6-T3, V6-T4 | `pytest tests/test_v6_tools_api.py tests/test_tools_api.py tests/test_commit_album_v5.py` |
| **V6-T6** | Live Colab GPU pilot (`4–10 CU`, `<= $2.00` USD): *Courtesy Call* v6 stems vs `v5.1` stereo-sum standalone level-matched blind ABX + `96–128 kbps` MP3 `Apollo` companion, verified teardown, sanitized `docs/validation/v6/v6-live.json`, `docs/MR_V6_CUTOVER.md`, `README.md` (requires explicit owner OK). | `docs/validation/v6/**`, `docs/MR_V6_CUTOVER.md`, `README.md` | V6-T5 + owner OK | Live receipt + `dfc hygiene-check` + full L1 |

---

## 6. Stage 3 Review Constraints
- Cross-family blind review: **`opencode-go/deepseek-v4.1-flash`** (Spec-Rev-A) + **`openai/gpt-6.3-astra`** (Spec-Rev-B). **Zero `neon-worker` / AGY Gemini tabs** while AGY Gemini 7d shield is active.
- Hard cap: **3 rounds** (`R1 full -> R2 delta -> R3 sign-off`; `P2` never blocks `APPROVE`; unresolved trade-offs emit `User decision needed`).
- **Stop after `2/2 APPROVE`** and present the approved spec summary to Dmitry before starting Stage 4 or allocating any Colab GPU.
