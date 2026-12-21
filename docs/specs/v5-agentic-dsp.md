# Music Restoration v5 — Agentic DSP & Safety-Rail Architecture Specification

- **Status:** APPROVED & FROZEN (Stage 3 Blind Spec Review passed 2/2 cross-family at Round 3: `DeepSeek v4.1 Flash` APPROVE, `Gemini Helium` APPROVE; 2026-12-20)
- **Base commit:** `8d3b51ec7e3b1b4244fb1a74af1c458d5470ac49` (`master` / `origin/master`)
- **Target repo:** `~/projects/music-restoration` (`cloud-worker`)
- **Toolchain verified:** `rustc 1.100.0`, `cargo 1.100.0`, `python 3.12.3` (`.venv`), `ffmpeg`/`ffprobe`, `rclone`, `adb` (`maturin`, `mcp`, `torch`, `peaq` not yet installed in `.venv`)
- **Frozen E4 invariant:** `rnext/dsp/stereo_safety.py` (1,025 lines, SHA-256 `017e5b26407480007b443a4bb6e9cc2f2b16079e43db7e1139bb1e9b96f919c8`) is pinned by `research/frozen/e4-freeze-manifest.json:28` and **must NOT be modified** in v5.

---

## 1. Agreed Decisions (From Owner Grilling, Rounds 1–3)

| ID | Decision | Source |
|---|---|---|
| G1 | **Agentic core over v4 safety rails:** Shift from a rigid hard-coded factory to a thin, composable Tool API (`mr tools` CLI + stdlib MCP stdio) enabling an iterative mastering agent to analyze heterogeneous audio, render candidates on excerpts, compare via deterministic metrics and native Audio-QA, refine parameters or leave tracks untouched, and commit through v4's unbreakable safety/delivery rails. Retain deterministic `mr add-album --auto` as a fast reproducible regression baseline. | Round 3 Q1 |
| G2 | **DSP core language:** Implement the hot multiresolution declipper and peak/metric kernels in **Rust + PyO3** (`crates/mr-dsp`). Do **not** use `anthropics/rattle`. | Round 2 Q1 |
| G3 | **Priority degradations:** (a) strengthen `hard clipping + DC` (target `>= 28/30` wins vs SS-PEW on public corpus), (b) `soft limiting / loudness war` (incorporating `fix/v3-overexpansion-guard` @ `fe17a47` findings), (c) `lossy-codec quarantine + optional synthesized HF preview`. | Round 1 Q2 |
| G4 | **Starting tool arsenal (4 DSP tools + isolated Colab plugin):** Core agent tools are `declip` (Rust/PyO3), `de_dc`, `transient_expand` (stereo-linked `tanh`-capped expander based on `fe17a47`), and `hf_preview` (always written to a separate, explicitly tagged artifact, never silently overwriting the master; fullband tracks bypass cleanly). Isolate `colab_runner.py` / `colab_worker.py` behind optional plugin `rnext/plugins/colab.py`; `0 CU` spent in v5 acceptance. | Round 3 Q2 |
| G5 | **Interface & delivery:** Single `mr` CLI + improved self-contained `report.html` with blind ABX (desktop & mobile) + verified Google Drive delivery + ADB delivery. No Tauri/desktop studio. | Round 1 Q3 |
| G6 | **Repository hygiene:** Archive the 7 patch-equivalent inactive `v3` branches (`feat/mr-release-target-guard`, `feat/mr-v3`..`feat/mr-v3-6`) under `refs/archive/*`, harvest `multiband_expand.py` from `fix/v3-overexpansion-guard` (`fe17a47`) and archive it after harvest, move November `prd/` and `specs/` files to `docs/archive/` updating all cross-links, keep `app/` (Electron) frozen and out of scope, and preserve `feat/mr-v4-world-class-mastering` / `feat/mr-v3-fleet` / `darkfactory/integration` until verified unused. | Round 1 Q4 + repo audit |
| G7 | **Proof & acceptance (`v5-agent` vs `v4-factory` battle + pilot):** Compare `v4-factory`, `v5-rust`, and `v5-agent` (offline proxy harness in T7; real LLM mastering agent pilot in T8) on a shared benchmark (public mono clipping corpus + stereo loudness-war/mixed/lossy suite + `10/10` clean controls). Required: `>= v4` median SDR on public clipping (target `>= 28/30` wins vs SS-PEW), `DR14 >= +1.5 dB` **AND** `crest >= +1.5 dB` on genuinely brickwall-limited stereo cases with `0` false-positive edits on dense-clean negative controls, `10/10` clean controls bit-exact, spectral/perceptual metrics, blind listening gate, and `>= 1` real-album live E2E pilot containing `>= 1` diagnosed damaged track (`<= $2` USD live Audio-QA cap, live Drive write/verify, live ADB only if a handset is attached else `skipped_no_device`, missing cover/lyrics acceptable without `--require-metadata` and honestly reported). | Round 1 Q4, Round 2 Q4, Round 3 Q3, UDN-1, UDN-2 |

### Explicit Non-Goals (Out of Scope for v5)
- **Vinyl / cassette restoration (`de-click`, `de-hiss`)** — excluded; `research/e6_declick_hiss.py` untouched.
- **Tauri v2 / React 19 ABX desktop studio** — excluded; `app/` untouched and marked legacy.
- **`anthropics/rattle` prototype** — excluded.
- **Neural/Colab GPU training or GPU acceptance spend** — excluded (`0 CU`).
- **Modifying E4-frozen `rnext/dsp/stereo_safety.py`** — forbidden (`18/18` E4 SHA-256 pins preserved).
- **Product code importing `research/`** — forbidden (`CODING_STANDARDS.md`).
- **Silent overwriting of masters with synthesized HF content** — forbidden.

---

## 2. Target Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Agentic Mastering Loop (skills/add-album + mastering agent)         │
│  Analyze -> Extract Excerpt -> Render (15–30s) -> Compare (DSP+QA)   │
│          -> Refine / Switch Tool / Keep Clean -> Commit Full Album   │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ JSON-over-stdio (MCP) or `mr tools` CLI
┌───────────────────────────────▼──────────────────────────────────────┐
│  Layer 2: Tool Surface (`rnext/tools/`, `scripts/mr_cli/__main__.py`)│
│  - init_job / analyze_album / analyze_track (read-only diagnostics)  │
│  - extract_excerpt  (5–30s native-rate WAV pinned by SHA-256)        │
│  - render_candidate (declip | de_dc | transient_expand | hf_preview  │
│                      | identity; bounded job scratch)                │
│  - compare_candidates (DSP deltas + optional 2-way/3-way Audio-QA)   │
│  - commit_album     (enforces ALL Layer 3 rails before publication)  │
│  - [optional plugin] colab_tool (hidden unless --enable-colab)       │
└──────────────┬────────────────────────────────────────┬──────────────┘
               │                                        │
┌──────────────▼──────────────────┐  ┌──────────────────▼──────────────┐
│ Layer 1: Rust/PyO3 DSP Core     │  │ Layer 3: v4 Safety Rails        │
│ `crates/mr-dsp` -> `mr_dsp`     │  │ (Immutable Execution & Delivery)│
│ - multiscale_declip             │  │ - diagnosis-gated edits         │
│ - supported_peaks               │  │ - mandatory bound Audio-QA veto │
│ - true_peak_oversampled         │  │ - source immutability & hashes  │
│ - block_stats                   │  │ - true peak <= -1.0 dBTP        │
│ - transient_expand              │  │   (DELIVERY_TARGET = -1.06)     │
│                                 │  │ - full v4 stereo & seam gates   │
│ Python reference kept for       │  │ - 10/10 clean bit-exact guard   │
│ parity & explicit --backend     │  │ - SQLite WAL + USD ledger <= $2 │
│ python (v4 regression baseline).│  │ - HF preview isolated artifact  │
│                                 │  │ - report.html + blind ABX       │
│                                 │  │ - local / Drive / ADB verify    │
└─────────────────────────────────┘  └─────────────────────────────────┘
```

### 2.1 Layer 1 — Rust/PyO3 DSP Core (`crates/mr-dsp/`)
- Built with `maturin` into extension module `mr_dsp` (wheel/editable install in `.venv`; CI workflow `.github/workflows/ci.yml` updated in T3 to install `rust-toolchain` + `maturin` and build `mr_dsp` before running `pytest` on Python `3.10` and `3.12`).
- **Backend selection & fail-closed rule:**
  - `mr tools` and `v5-agent` default to `backend="rust"`. If `mr_dsp` is missing/unimportable when `backend="rust"` is requested, raise `RuntimeError("mr_dsp Rust extension is not built; run maturin develop --release")` (fail-closed, never silently fall back to Python).
  - `mr add-album` adds explicit `--auto` (retains deterministic v4 pipeline routed through shared Layer 3 `commit_album` rails) and `--backend {rust,python}` (default `rust` for v5 runs; `python` explicitly selects the pure-Python reference for parity tests and `v4-factory` regression reproduction).
  - `Request` dataclass (`rnext/album/pipeline.py:28-55`) gains `backend: str = "rust"`, `auto: bool = False`, and `enable_colab: bool = False`. `Request.saved_config()` (`rnext/album/pipeline.py:56-62`) omits default values of those three fields so existing v4 job IDs/fingerprints remain unchanged.
- **Exact export signatures & parity contracts (conjunctive `AND`, `float64` PCM `[samples, channels]` C-contiguous):**
  1. `multiscale_declip(x, sr, mask, *, iterations=400, block_seconds=9.0, execute=None, weights=None) -> tuple[np.ndarray, dict]`
     - Matches `rnext/dsp/mastering.py:145-175` return contract `(y, meta)` and accepts `execute=` callback for `rnext/album/blocks.py` checkpoint compatibility.
     - **Parity gate (ALL must hold):** `np.array_equal(y[~mask], x[~mask])` (exact preservation of reliable samples), polarity consistency on all repaired samples, `np.max(np.abs(y_rust - y_py)) <= 1e-6` **AND** `abs(sdr_rust - sdr_py) <= 0.05` dB at identical default settings (`iterations=400`, `weights=None`, `float64`).
     - Any experimental schedule/weighting change intended to close the 5/30 SS-PEW-trailing cases is opt-in or validated separately via a versioned schedule ID (e.g. `schedule="v5_tuned"` vs `"v4_default"`) so v4 parity remains verifiable forever.
  2. `supported_peaks(x, sr, bits, mask) -> np.ndarray[bool]`
     - Exact elementwise boolean equality (`np.array_equal`) with `rnext/dsp/mastering.py:28-65` (`12*lsb` sinusoid recurrence veto).
  3. `true_peak_oversampled(x, sr) -> dict`
     - Returns `{"poly4_dbfs": float, "kaiser8_dbfs": float, "seam16_dbfs": float}`. Matches the Python polyphase 4× (`rnext/dsp/contour.py`) and 8×/16× Kaiser meters within `<= 0.01 dB`.
     - **FFmpeg cross-check retained:** `rnext/album/peaks.py:28-54` continues to invoke FFmpeg EBU R128 + `astats` as the independent meter for final delivery ceiling verification (`max(rust_meters, ffmpeg_r128_plus_margin) <= -1.0 dBTP`).
  4. `block_stats(x, sr, hop_seconds=0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]`
     - Returns `(energy, lr_corr, side_fraction)` matching `scripts/agent_tune.py:47-59` within `<= 1e-9` absolute error (mono returns zero arrays for `corr` and `side`).
  5. `transient_expand(source, repaired, sr, *, strength=1.0, max_boost_db=9.5, hard_cap_db=11.5, target=None) -> np.ndarray`
     - Harvests `fix/v3-overexpansion-guard` (`fe17a47`) stereo-linked `tanh`-saturated broadband envelope + C1 smoothstep interpolation while keeping the 4-band vocal-immune coincidence detector and `spectral_anchor` loop (`ANCHOR_DB = 0.8`).
     - Parity with Python `rnext/dsp/multiband_expand.py::expand`: `max_abs_err <= 1e-6` **AND** `np.array_equal(out, source)` when `strength == 0.0`.
- **Performance target:** `>= 5×` median wall-clock speedup on `multiscale_declip` (`iterations=400`, 44.1 kHz stereo 30 s excerpt and 3 min full-track fixture, warm process) vs NumPy/SciPy `backend="python"` on `cloud-worker`.

### 2.2 Layer 2 — Tool Surface (`rnext/tools/` + `mr tools` CLI + stdlib MCP stdio)
Two equivalent entry points share identical typed handlers in `rnext/tools/handlers.py`:
- **CLI:** `mr tools <tool_name> --input-json <path|-> --work-dir DIR` → strict JSON on stdout; non-zero exit + `{"error": {"code": str, "message": str}}` on stderr.
- **MCP stdio:** `mr tools-mcp --work-dir DIR` → stdlib JSON-RPC 2.0 server (`initialize`, `tools/list`, `tools/call`), zero mandatory new dependencies.

#### Job Manifest & Path Authorization (Fail-Closed)
Every tool except `init_job` requires `job_id` referencing a sealed SQLite WAL manifest created by `init_job`:
```json
{
  "job_id": "string (hex/slug)",
  "input_roots": ["/abs/authorized/dir"],
  "dest_local": "/abs/output/dir",
  "scratch_root": "<work-dir>/jobs/<job_id>/scratch",
  "offline": true,
  "drive": false,
  "phone_serial": null,
  "usd_cap_micro": 2000000,
  "allow_clean_trim": false,
  "require_metadata": false,
  "enable_colab": false,
  "cu_cap_micro": 0,
  "backend": "rust"
}
```
- **Path guard:** Resolve `realpath`; reject symlinks, `..` traversal, inputs outside `input_roots` or `scratch_root`, and outputs outside `scratch_root` (except `commit_album`'s pinned `dest_local`). Return typed error `PATH_FORBIDDEN`.
- **Budget guard:** `usd_cap_micro` is immutable after `init_job` (`0 <= usd_cap_micro <= 2_000_000`); `offline=true` forces `usd_cap_micro=0`.

#### Tool Schemas (Input → Output)
1. **`init_job`**
   - In: `{album_name, input_roots[], dest_local, offline=false, drive=true, phone_serial=null, usd_cap_micro=2000000, allow_clean_trim=false, require_metadata=false, enable_colab=false, cu_cap_micro=0, backend="rust"}`.
   - Out: `{job_id, manifest_sha256, tracks: [{track_id, filename, sha256, sr, channels, bits, duration_s}]}` (checks destination vacancy before spend, reusing v4 preflight).
2. **`analyze_album` / `analyze_track`** (read-only, 0 USD)
   - In: `{job_id, track_id?}`.
   - Out: `{track_id, sha256, codec, bits, sr, channels, transcode_screen: {flagged, cutoff_hz, image_detected, reason}, clip_diagnosis: {raw_masked, supported_masked, ambiguous_samples, hard_clip_evidence, dc: float[], has_persistent_dc}, dynamics: {dr14, crest_db, lufs, tp_dbfs, near_ceiling_density, limited_evidence}, stereo: {lr_corr, side_ratio}, recommended_excerpts: {climax_30s: {start, end}, worst_clip_15s: {start, end}}}`.
   - Reuses transcode screening logic factored cleanly out of `rnext/album/sources.py:272-304` into `rnext/album/screening.py` (no duplication).
   - `has_persistent_dc` is `any(abs(v) > 0.0 for v in dc)` where `dc` is the per-channel `list[float]` returned by `rnext/album/quality.py:30-39` (`persistent_dc`, 250 ms windows, `abs(median) >= 0.01` and `p90_spread < 0.25 * abs(median)`).
   - **`limited_evidence` exact normative predicate** (implemented in `rnext/tools/diagnosis.py`, tested directly in T5/T7):
     Let `peak = max(abs(x))` over the full track. Compute `near_ceiling_density` as `count(abs(x[n, c]) >= peak * 10**(-0.5 / 20) in contiguous active 100 ms frames whose frame RMS is within 9.0 dB of the track's 95th-percentile frame RMS) / x.size` (total samples across all channels; silent tracks where `dr14 is None` excluded). Then:
     `limited_evidence = (dr14 is not None) and (dr14 < 7.0) and (crest_db < 10.5) and (near_ceiling_density >= 0.005)`.
     *(Reconciliation with v4 `quality.py:102`:* In **v4 `mr add-album --auto`**, `evidence == "preserve"` stays strictly `not (hard_clip_evidence or has_persistent_dc)` preserving `tests/test_album_pipeline.py:82` and zero-DR auto-abstention. In **v5 agentic `commit_album`**, `v5_preserve` is `not (hard_clip_evidence or has_persistent_dc or limited_evidence)` — allowing `transient_expand` only when `limited_evidence == true` while keeping dense-clean negative controls with `limited_evidence == false` bit-exact.)
3. **`extract_excerpt`**
   - In: `{job_id, track_id, start_sample, end_sample}` (enforces `5.0 <= duration_s <= 30.0`, `0 <= start_sample < end_sample <= n_samples`).
   - Out: `{excerpt_id, path, sha256, sr, channels, start_sample, end_sample, duration_s}`.
4. **`render_candidate`**
   - In: `{job_id, track_id, scope: "excerpt"|"full", excerpt_id?, steps: [{tool, params}]}` where `steps` is an ordered chain of `1..3` non-generative tools, OR a single `hf_preview` step (`hf_preview` cannot be mixed into a master chain).
   - Validated tool parameter bounds:
     - `identity`: `{}` (returns source unmodified, SHA-256 identical).
     - `declip`: `{iterations: int in [100, 1200] (default 400), block_seconds: float in [4.0, 18.0] (default 9.0), schedule: "v4_default"|"v5_tuned" (default "v5_tuned"), backend: "rust"|"python" (default job.backend)}`.
     - `de_dc`: `{mode: "constant"|"hpf" (default "constant"), hpf_hz: float in [2.0, 10.0] (default 5.0)}`. Uses `rnext/album/quality.py:30-39` (`persistent_dc`: 250 ms windows, returning per-channel `list[float]`). `has_persistent_dc` is `any(abs(v) > 0.0 for v in dc)`. In `"constant"` mode, subtracts each channel's `dc[c]` only where nonzero; in `"hpf"` mode, applies zero-phase 2nd-order Butterworth HPF at `hpf_hz`. When `has_persistent_dc` is `false`, returns source **bit-exact** (`no_op: true`).
     - `transient_expand`: `{strength: float in [0.0, 1.0], max_boost_db: float in (0.0, 9.5] (default 9.5), hard_cap_db: float in (0.0, 11.5] (default 11.5)}`. Hard-fails candidate if `spectral_anchor` drift exceeds `ANCHOR_DB = 0.8 dB`.
     - `hf_preview`: `{cutoff_hz?: float}`. DSP logic extracted from `research/e7_bwe_preview.py` directly into `rnext/dsp/hf_preview.py` (**zero imports from `research/`**). Preserves the additive contract (`preview == input + synthesized_band`, observed band untouched). Writes isolated companion artifacts under `previews/`:
       - If full-band / zero-headroom bypass triggers: returns `{synthesized_hf_band: false, is_generative_preview: false, not_original_restoration: true, bypassed: true, reason: ...}` and emits **no** preview FLAC.
       - If synthesized: emits `previews/<track>.hf_preview.flac`, `previews/<track>.synthesized_band_only.flac`, and `previews/<track>.hf_preview.sidecar.json` with **all** E7 Vorbis tags (`SYNTHESIZED_HF_BAND=true`, `OBSERVED_CUTOFF_HZ`, `IS_GENERATIVE_PREVIEW=true`, `NOT_ORIGINAL_RESTORATION=true`, `ENHANCE_OPT_IN_DERIVATIVE=true`, `SOURCE_SHA256`, `BWE_TRACK_ROLE`, `BWE_ARM`, `CASE_ID`) plus `MR_SYNTHESIZED_HF=1`.
   - Out: `{candidate_id, path, sha256, wall_s, no_op, metrics: {dr14_delta, crest_delta, tp_dbfs, spectral_drift_db, corr_delta, side_delta, pumping_p95_db, spikes, clips}, preview_artifacts?}`.
   - **`pumping_p95_db` exact definition** (matching `scripts/agent_tune.py:66-70`): On 100 ms non-overlapping frames with active source energy `src > max(1e-12, src.max() * 1e-6)`, compute relative frame gain `g = 10 * log10(max(dst, 1e-24) / max(src, 1e-24))`, then `pumping_p95_db = percentile(|diff(g)|[active[:-1] & active[1:]], 95)` (`0.0` if empty).
5. **`compare_candidates`**
   - In: `{job_id, track_id, source_excerpt_id | source_full, candidates: [candidate_id] (length 1 or 2), listen: bool = false}`.
   - **Duration cap for Audio-QA:** All audio submitted to the native critic is capped at **`<= 15.0 s`** per clip (matching `rnext/album/critic.py:167-170`). If an input excerpt/full track exceeds `15.0 s`, `critic.py` extracts the single aligned `15.0 s` window maximizing residual energy (for 2-way: `A vs B`; for 3-way: max across `|A-B|^2 + |A-C|^2`), loudness-matched to `<= 0.1 dB` BS.1770 on delivered PCM.
   - **Conservative integer micro-USD reservation formula:**
     `audio_tokens = ceil(n_clips * 15 * 20)` (`20 tokens/s`), `fixed_overhead_tokens = 3496`,
     `reserve_usd_micro = (audio_tokens + 3496) * INPUT_RATE + OUTPUT_LIMIT * OUTPUT_RATE`
     (`INPUT_RATE = 8`, `OUTPUT_RATE = 40`, `OUTPUT_LIMIT = 1024`).
     Check: 2 clips × 15 s → `(600 + 3496) * 8 + 1024 * 40 = 4096 * 8 + 40960 = 73_728` micro-USD (exact v4 parity). 3 clips × 15 s → `(900 + 3496) * 8 + 40960 = 76_128` micro-USD.
   - **Strict JSON response schemas:**
     - **2-way (`A vs B`):** existing `critic.py:34-39` schema (`verdict: pass|flag|unsure`, `defects[]`, `evidence`).
     - **3-way (`A vs B vs C`):** `{winner: "A"|"B"|"C"|"tie"|"unsure", candidates: [{id: "B"|"C", verdict: "pass"|"flag"|"unsure", defects: string[], evidence: string}], summary: string}` (`additionalProperties: false`). Acceptance rule: `winner` is accepted only if that candidate's individual `verdict == "pass"` and `defects == []`; on `tie`, `unsure`, or all flagged, `A` (source) is retained (fail-closed).
   - Every verdict is stored in SQLite WAL keyed by `(source_sha256, candidate_sha256, scope, excerpt_window, model, request_sha256)`. Only calls with `source_full=true` against a `scope == "full"` candidate satisfy `commit_album`'s Audio-QA rail; excerpt-only verdicts guide agent iteration and **never** authorize full-track publication (even if recipe params match).
   - Under `offline=true`, returns `status="offline_mock"` (explicitly marked non-evidence).
6. **`commit_album`**
   - In: `{job_id, plan: [{track_id, recipe_candidate_id | "identity", preview_candidate_id?}], publish: bool = true}`.
   - **Mandatory mechanical rails (cannot be bypassed by agent plan):**
     1. **Diagnosis-gated processing (Clean/Preserve Invariant):** Re-verify each track's diagnosis against its recipe steps:
        - `declip` requires `hard_clip_evidence == true` (nonzero `supported_masked`).
        - `de_dc` requires `has_persistent_dc == true`.
        - `transient_expand` requires `limited_evidence == true` (exact predicate in tool 2).
        - Any unsupported step fails closed with `UNSUPPORTED_EDIT` (never silently modifies a clean track). Tracks with `v5_preserve == true` (all three flags `false`) stay **bit-exact** regardless of submitted plan. (Meanwhile `mr add-album --auto` keeps v4 `evidence == "preserve"` unchanged for `tests/test_album_pipeline.py:82`.)
     2. **Mandatory full-track Audio-QA veto rail:** Every non-identity `recipe_candidate_id` **must** have `scope == "full"` and a recorded `compare_candidates(source_full=true, candidates=[recipe_candidate_id], listen=true)` verdict bound to the exact full-track `(source_sha256, candidate_sha256)` with `accepted == true` (`status="native"`, or `status="offline_mock"` strictly when `job.offline == true`). Excerpt verdicts never match by recipe equality. Missing verdict, `flag`, `unsure`, provider error, budget exhaustion, or unknown crash outcome fails closed and **retains the original** (or halts publication on provider failure/budget exhaustion, matching v4 `rnext/album/pipeline.py:359-376`).
     3. **Full v4 DSP & Stereo Safety Rails (no silent post-QA mutation):** Verify decoded full-track PCM against all v4 `rnext/album/quality.py:124-156` checks and `rnext/dsp/stereo_safety.py` gates (read-only import, unmodified E4 file):
        - `corr` delta enforced in `[-0.02, +0.02]` inside `rnext/tools/commit.py` for v5 `commit_album` (leaving `rnext/album/quality.py:130` at `orig + 0.06` untouched for `mr add-album --auto` v4 parity!),
        - crossing, slope, and curvature errors on joins (`16` samples preserved each side, up to `5 ms` taper, zero new clicks),
        - `true_peak <= -1.0 dBTP` (`DELIVERY_TARGET = -1.06`, checked across Rust 4×/8×/16× + FFmpeg R128 + margin; stops publication on conflict with clean PCM unless `allow_clean_trim=true`),
        - inter-track loudness arc drift `<= 0.5 LU` (gain-compensated DSP residual `arc_drift_lu` after subtracting per-track `output_gain_db` / `identity_gain_db`, ratified for `v5.1` on 2026-12-21; actual delivered inter-track shift `delivered_arc_drift_lu` is always computed and published in `report.json` alongside a ReplayGain/SoundCheck recommendation for level-matched playback),
        - `transient_expand` additional guard: `spectral_anchor <= 0.8 dB`, `pumping_p95_db <= 2.0 dB`.
        - **Step-down belongs strictly BEFORE Audio-QA (never inside `commit_album`):** `commit_album` **never** mutates candidate PCM or lowers `strength` silently (so no unlistened `candidate_sha256` can ever be published). If rail 3 fails for a candidate or multi-step chain, `commit_album` fails closed (returns typed `SAFETY_RAIL_FAILED` with failing metric details so the agent renders a stepped-down candidate — e.g. `strength * 0.5`, dropping optional `transient_expand` from a composite chain, or `identity` — and runs a fresh bound `compare_candidates(source_full=true, listen=true)` before re-submitting). On terminal fallback, `identity` (original source) is retained.
     4. **Metadata (conditional on `require_metadata`, matching v4 `pipeline.py:322-339`):** Match MusicBrainz/Discogs, verify cover `>= 1000×1000` and synced lyrics where available. Missing artwork/lyrics blocks publication **only** when `require_metadata=true`; otherwise coverage gaps are reported in `report.json`.
     5. **Reopen & Verify + Report + Atomic Publish:** Reopen tagged FLACs and verify decoded PCM hashes; generate `report.json`, self-contained `report.html` (recipe trace, rejected trials, spectra, blind ABX audio, explicit `synthesized_hf_band` badges if preview artifacts exist), and private `abx-key.json`; publish atomically with separate verification per destination (local SHA-256, Drive MD5+size+inventory, ADB SHA-256+MediaStore scan when attached).
7. **`colab_tool` (optional plugin, `rnext/plugins/colab.py`)**
   - Hidden from `tools/list` and rejected with `PLUGIN_DISABLED` unless `job.enable_colab == true` and `4_000_000 <= job.cu_cap_micro <= 10_000_000`.
   - `write_flac24` (pure FLAC I/O helper currently imported from `rnext.cloud.colab_worker` by core modules and tests) is moved into `rnext/album/pcm.py` with a backward re-export in `rnext/cloud/colab_worker.py` so core modules have zero dependency on Colab!
   - `rnext/plugins/colab.py` lazily wraps `rnext.cloud.colab_runner` / `colab_worker`; `rnext.plugins` is added to `[tool.setuptools] packages` in `pyproject.toml`. Existing `tests/test_cloud_colab.py` and `tests/test_album_gpu.py` continue to pass unchanged.

### 2.3 Preserving E4 Freeze & Refactoring Scope
- **Do NOT touch `rnext/dsp/stereo_safety.py`** (1,025 lines, E4-pinned).
- Move `write_flac24` to `rnext/album/pcm.py` (with re-export in `colab_worker.py`).
- Extract transcode screening helper from `rnext/album/sources.py:272-304` into `rnext/album/screening.py` (re-exported in `sources.py`) so both intake and `analyze_track` share one implementation.
- Keep `rnext/album/pipeline.py` routing both `mr add-album --auto` and `commit_album` through the exact same Layer 3 rails (`rnext/album/quality.py` + `rnext/album/delivery.py` + `rnext/album/metadata.py` + `rnext/album/report.py`).
- Update `skills/add-album/SKILL.md` to drive the iterative agentic loop (max 3 refinement iterations per track, stop on budget cap, clean-track invariant, `hf_preview` isolation, mandatory `compare_candidates(listen=true)` before `commit_album`).

---

## 3. Repository Hygiene Plan (Ticket T1)

1. Verify patch equivalence (`git cherry master <branch>`), zero unique merges, and no active worktree for the 7 inactive v3 branches: `feat/mr-release-target-guard` (`db20e1a`), `feat/mr-v3` (`ce397d3`), `feat/mr-v3-2` (`42224ec`), `feat/mr-v3-3` (`380fa45`), `feat/mr-v3-4` (`8ffb04d`), `feat/mr-v3-5` (`b398964`), `feat/mr-v3-6` (`a7c3255`). Create `refs/archive/<branch-name>` pointing to each exact tip, then delete `refs/heads/<branch-name>`.
2. Keep `fix/v3-overexpansion-guard` (`fe17a47`) until T4 harvests `multiband_expand.py` + tests; archive it under `refs/archive/fix/v3-overexpansion-guard` at T4 completion.
3. Preserve `feat/mr-v3-fleet` (`6100f40`, active worktree `/home/naglecpopetz_gmail_com/df-fleet-slot-music-restoration`), `feat/mr-v4-world-class-mastering` (`1c01774`), `darkfactory/integration` (`8d3b51e`), and `docs/github-showcase` (`8d3b51e`), updating their exact SHAs in `docs/REPO_HYGIENE_AUDIT.md`.
4. Move the 8 November files from `prd/` and 8 from `specs/` into `docs/archive/prd/` and `docs/archive/specs/` via `git mv`, add `docs/archive/README.md`, and update existing cross-links (`docs/eval-vs-masters-run.md:5` and internal links inside archived specs).
5. Mark `app/README.md` as frozen/legacy superseded by `report.html` blind ABX (do not delete `app/`).

---

## 4. Acceptance Criteria & Evaluation (`v4-factory` vs `v5-rust` vs `v5-agent`)

1. **Clean Controls (Hard Gate):** `10/10` public clean controls + existing stereo clean pytest controls produce **bit-exact decoded PCM**, `0` false repairs, `0` album gain. Plus adversarial test: submitting `transient_expand` or `declip` on a `preserve` track to `commit_album` fails closed (`UNSUPPORTED_EDIT`).
2. **Public Hard-Clipping Reconstruction (`data/declipping`, 10 mono recordings, fetched once via `research/fetch_declipping.py`):**
   - Evaluate separately: (a) `v4-factory` (`mr add-album --auto --backend python`), (b) `v5-rust` (`mr add-album --auto --backend rust`), (c) `v5-agent-proxy` (clearly labeled deterministic offline proxy harness calling `mr-tools` across declip schedules — **not** claimed as LLM judgment; real LLM judgment is evaluated in T8).
   - **Required for BOTH `v5-rust` and `v5-agent-proxy`:** median decoded-FLAC SDR `>= 19.364 dB` (all 30) and `>= 17.287 dB` (21 holdout).
   - **Target:** `>= 28/30` wins vs SS-PEW (up from v4 default `25/30`, extended `27/30`). If `< 28/30` after tuning in T3/T7, do **not** weaken metrics — report exact count, per-track gap, and escalate for release-gate decision.
3. **Stereo Loudness-War / Mixed / Lossy Benchmark (`research/v5_mixed_benchmark.py`):**
   - Separate held-out synthetic + real-pattern stereo tracks (brickwall-limited, clipped+limited composite, dense-clean negative controls, band-limited lossy transcodes). Note: `data/declipping` is mono-only, so stereo safety for `transient_expand` is explicitly covered here.
   - Verify full v4 stereo/seam/peak rails (`corr` delta within `[-0.02, +0.02]`, `ANCHOR_DB <= 0.8 dB`, `pumping_p95_db <= 2.0 dB`, `true_peak <= -1.0 dBTP`, zero new clicks) plus negative controls untouched.
   - **Pass thresholds (confirmed by owner, UDN-1):** On genuinely brickwall-limited stereo fixtures, achieve `DR14 >= +1.5 dB` **AND** `crest >= +1.5 dB` while passing every safety rail above; achieve **`0` false-positive edits** (bit-exact passthrough) on dense-clean negative controls.
4. **Perceptual & Spectral Metrics (No Fake PEAQ):**
   - Report multi-window spectral convergence %, 50 ms envelope error dB, first-difference error %, EBU R128 loudness/true-peak, and band RMS gap.
   - T7 checks whether a real open-source `PEAQ` / `ViSQOL` tool compiles cleanly offline on `cloud-worker`. If unavailable, report Multi-Scale Spectral Convergence + Log-Spectral Distance (LSD) + native Audio-QA and explicitly record `PEAQ: unavailable (not fabricated)`.
5. **HF Preview Isolation Contract:**
   - Verified full-band bypass (`synthesized_hf_band=false`, no preview file emitted), verified band-limited synthesis (`preview == input + synthesized_band`, observed band preserved, all E7 tags + `MR_SYNTHESIZED_HF=1`, `.synthesized_band_only.flac` + `.sidecar.json` emitted, master PCM untouched, explicit badge in `report.html` / `report.json`).
6. **Rust/PyO3 Speed & Conjunctive Parity:**
   - All parity checks in §2.1 pass (`AND`, not `OR`). `>= 5×` median speedup on `multiscale_declip` (`iterations=400`, 30 s and 3 min fixtures) vs Python on `cloud-worker`.
7. **Live E2E Pilot (`<= $2.00` USD, `0 CU`):**
   - Run `>= 1` real authorized album through the **actual LLM agentic mastering loop** (`skills/add-album/SKILL.md` + `mr tools` / `mr tools-mcp`) with live native Audio-QA (`gpt-6.3-astra`, cap `<= $2.00`), publish and verify on private Google Drive (`rclone` MD5 + size + inventory), and verify ADB only if an authorized handset is connected (otherwise `adb_status: "skipped_no_device"`).
   - **Non-trivial pilot album criterion (confirmed by owner, UDN-2):** The pilot album **must** contain at least `1` diagnosed damaged track that exercises the agent iteration loop and live native Audio-QA (`pass` or `flag` recorded in `v5-live.json`). Missing cover art or synced lyrics without `--require-metadata` is allowed and must be reported honestly in `report.json`.
   - Deliver `report.html` + `blind_report` link for owner Human Touch Gate.
8. **Offline Test Suite, CI & Doctor:**
   - `cargo test --release` in `crates/mr-dsp`, `python -m pytest -q` (all 557 existing + new v5 tests, `0` skips/weakened assertions), `mr doctor --offline` (note: add test covering `rnext.album.preflight.doctor`, not only legacy `rnext.doctor`), `0` secrets/PII leaks.

---

## 5. Atomic Tickets (Stage 4 Execution Plan)

All implementation tickets run in isolated git worktrees via `hc-space "Music Restoration" --model openai/gpt-6.3-astra --persist`, reviewed cross-family (Stage 5A/5B: `opencode-go/deepseek-v4.1-flash` + `google-ai-ultra/gemini-helium`; `0%` Opus/Neon workers).

| Ticket | Scope | AllowedPaths | Depends | L1 Gate |
|---|---|---|---|---|
| **T1** | Repo hygiene: archive 7 `v3` branches to `refs/archive/*`, `git mv` Nov `prd/` & `specs/` to `docs/archive/`, fix cross-links (`docs/eval-vs-masters-run.md` + archived docs), refresh `docs/REPO_HYGIENE_AUDIT.md` SHAs, mark `app/README.md` legacy. | `docs/REPO_HYGIENE_AUDIT.md`, `docs/eval-vs-masters-run.md`, `docs/archive/**`, `prd/**`, `specs/**`, `app/README.md` | — | `git status`, `git show-ref`, zero broken `specs/`/`prd/` links via `git grep` |
| **T2** | Decouple `write_flac24` & isolate Colab plugin (leaving E4-pinned `rnext/dsp/stereo_safety.py` **untouched**): move `write_flac24` to `rnext/album/pcm.py` (+ re-export in `colab_worker.py`); wrap `colab_runner`/`colab_worker` behind `rnext/plugins/colab.py`; add `rnext.plugins` to `pyproject.toml`; extract shared transcode screening helper into `rnext/album/screening.py`. | `pyproject.toml`, `rnext/album/pcm.py`, `rnext/album/screening.py`, `rnext/album/sources.py`, `rnext/album/gpu.py`, `rnext/album/pipeline.py`, `rnext/album/quality.py`, `rnext/album/preflight.py`, `rnext/cloud/__init__.py`, `rnext/cloud/colab_worker.py`, `rnext/plugins/__init__.py`, `rnext/plugins/colab.py`, `tests/test_plugin_colab.py`, `tests/test_album_gpu.py`, `tests/test_album_pcm.py`, `tests/test_album_peaks.py`, `tests/test_album_pipeline.py`, `tests/test_album_sources.py`, `tests/test_cloud_colab.py` | T1 | `python -m pytest -q` (557/557 + E4 freeze pin test + new plugin test) |
| **T3** | Rust/PyO3 DSP core (`crates/mr-dsp`), CI build wiring, and CLI `--backend`: port `multiscale_declip` (`(y, meta)` + `execute=`), `supported_peaks`, `true_peak_oversampled`, `block_stats`; add `maturin` build config + `.github/workflows/ci.yml` Rust step; add `--backend {rust,python}` to `mr add-album` + `Request`; tune opt-in `v5_tuned` schedule targeting `>= 28/30` vs SS-PEW. | `crates/mr-dsp/**`, `pyproject.toml`, `.github/workflows/ci.yml`, `README.md`, `install.sh`, `rnext/dsp/mastering.py`, `rnext/dsp/rust_backend.py`, `rnext/album/peaks.py`, `rnext/album/pipeline.py`, `scripts/mr_cli/__main__.py`, `tests/test_mr_dsp_parity.py`, `tests/test_mastering_v5.py` | T2 | `cargo test --release`, `maturin develop --release`, conjunctive parity tests, `>= 5x` speedup check |
| **T4** | Core DSP tools: harvest `fe17a47` `multiband_expand.py` (stereo-linked `tanh` + C1 smoothstep, Rust + Python parity) + archive `fix/v3-overexpansion-guard`; implement `rnext/dsp/de_dc.py` (`constant`/`hpf` using `persistent_dc`); extract BWE DSP into `rnext/dsp/hf_preview.py` (zero `research/` imports, fullband bypass, all E7 tags + `MR_SYNTHESIZED_HF=1`, 3 companion files). | `crates/mr-dsp/src/**`, `rnext/dsp/multiband_expand.py`, `rnext/dsp/de_dc.py`, `rnext/dsp/hf_preview.py`, `tests/test_transient_expand_v5.py`, `tests/test_de_dc_v5.py`, `tests/test_hf_preview_v5.py`, `tests/test_cascade_v3.py` | T3 | `cargo test`, `pytest` on new tool tests + `test_e7_bwe_preview.py` |
| **T5** | Tool API (`rnext/tools/` + `mr tools` + stdlib MCP stdio `mr tools-mcp`), job manifest & path guard, `--enable-colab` flag, and 2-way/3-way comparative native Audio-QA (`15 s` cap, micro-USD reservation formula, strict JSON schema, fail-closed `tie`/`unsure`). | `rnext/tools/**`, `rnext/album/critic.py`, `rnext/album/store.py`, `scripts/mr_cli/__main__.py`, `tests/test_tools_api.py`, `tests/test_tools_mcp.py`, `tests/test_critic_comparative.py`, `tests/test_preflight_doctor.py` | T3, T4 | `pytest` on new Tool/MCP/Critic/Preflight tests |
| **T6** | Wire `commit_album` & `mr add-album --auto` to shared Layer 3 rails (diagnosis-gated edits, mandatory bound full-track Audio-QA veto, full v4 stereo/seam/peak rails, `SAFETY_RAIL_FAILED` on rail 3 breach with step-down strictly pre-QA outside `commit_album`, conditional `--require-metadata`); update `report.html` (recipe trace, rejected trials, `synthesized_hf_band` badges); update `skills/add-album/SKILL.md` for iterative agent loop. | `rnext/album/pipeline.py`, `rnext/album/quality.py`, `rnext/album/report.py`, `rnext/tools/commit.py`, `scripts/mr_cli/__main__.py`, `skills/add-album/SKILL.md`, `tests/test_commit_album_v5.py`, `tests/test_report_v5.py` | T5 | `python -m pytest -q` (full offline suite incl. adversarial preserve & unreviewed-commit tests) |
| **T7** | `v4-factory` vs `v5-rust` vs `v5-agent-proxy` benchmark harness & perceptual metrics audit: fetch `data/declipping`, run full paired clipping benchmark + new stereo loudness-war/mixed/lossy benchmark; audit real `PEAQ`/`ViSQOL` availability (no fake scores); persist CSV/JSON reports. | `research/v5_battle_benchmark.py`, `research/v5_mixed_benchmark.py`, `docs/validation/v5/**`, `tests/test_v5_mixed_benchmark.py` | T6 | Benchmarks exit 0, `10/10` clean bit-exact, `v5 >= v4` SDR, exact SS-PEW win count recorded |
| **T8** | Live E2E pilot & cutover docs: run `>= 1` real authorized album via real LLM `v5-agent` loop (`<= $2.00` USD live Audio-QA, verified Drive publish, ADB if attached else `skipped_no_device`), verify `mr doctor`, produce `docs/MR_V5_CUTOVER.md`, `docs/validation/v5/v5-live.json`, update `README.md`, provide blind ABX link for owner Touch Gate. | `docs/MR_V5_CUTOVER.md`, `docs/validation/v5/v5-live.json`, `README.md` | T7 | Live receipt + SHA/MD5 verified Drive inventory + owner Touch Gate |

---

## 6. Resolved Owner Decisions (Closed From Stage 3 Round 1)
- **`[UDN-1]` Loudness-war / mixed benchmark pass thresholds (T7) — RESOLVED 2026-12-20:** Require `DR14 >= +1.5 dB` **AND** `crest >= +1.5 dB` on genuinely brickwall-limited stereo fixtures, passing all v4 safety rails (`corr` delta `[-0.02, +0.02]`, `ANCHOR_DB <= 0.8 dB`, `pumping_p95_db <= 2.0 dB`, `true_peak <= -1.0 dBTP`), and **`0` false-positive edits** on dense-clean negative controls.
- **`[UDN-2]` Real-album live E2E pilot criterion (T8) — RESOLVED 2026-12-20:** The pilot album must include `>= 1` diagnosed damaged track exercising the agentic loop and live native Audio-QA (`pass` or `flag`, cap `<= $2.00` USD). Missing artwork/synced lyrics without `--require-metadata` is acceptable and reported honestly in `report.json`.
