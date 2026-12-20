# Music Restoration v5 cutover

**v5 shifts from a rigid single-path factory to an agentic DSP toolset over validated v4 safety rails.**
The hot multiresolution declipper, peak meters, block statistics, and stereo-linked transient expander now run in Rust/PyO3 (`crates/mr-dsp`), exposed through `mr tools` (JSON CLI) and `mr tools-mcp` (stdlib JSON-RPC 2.0 stdio), while `mr add-album --auto` remains available as the deterministic baseline.

All offline benchmarks, safety gates, E4 freeze checks, cross-family blind reviews (`T1–T7`), a live Google Drive release verification (`7/7` files), and three live `gpt-6.3-astra` Audio-QA calls (`$0.0307` estimated, `$0.2236` reserved vs `$2.00` cap, `0 CU`) completed on 2026-12-20.

## Shipped commits (`8d3b51e..e307018` on `master`)

| Ticket | Commit | Summary |
|---|---|---|
| Spec | `2b5128f` | Frozen `docs/specs/v5-agentic-dsp.md` (Stage 3 blind review `2/2 APPROVE` at Round 3) |
| T1 | `5db5cb7` | Archived 7 inactive `v3` branches to `refs/archive/*`, moved Nov `prd/`/`specs/` to `docs/archive/`, froze legacy `app/README.md` |
| T2 | `744ef8a`, `dffff50` | Moved `write_flac24` to `rnext/album/pcm.py`, isolated Colab behind `rnext/plugins/colab.py`, shared `rnext/album/screening.py` (`18/18` E4 pins intact) |
| T3 | `66f01af` | Rust/PyO3 `crates/mr-dsp` (`multiscale_declip`, `supported_peaks`, `true_peak_oversampled`, `block_stats`), CI Python `3.10`/`3.12` build, `--backend {rust,python}`, opt-in `v5_tuned` schedule |
| T4 | `6149c54` | Harvested stereo-linked `tanh`-capped `transient_expand` from `fe17a47` (archived at `refs/archive/fix/v3-overexpansion-guard`), added gated `de_dc` and standalone `hf_preview` (zero `research/` imports, full E7 tags + `MR_SYNTHESIZED_HF=1`) |
| T5 | `d45ac27`, `00905ab` | `rnext/tools/` sealed job manifest + `PATH_FORBIDDEN` guard, `mr tools` CLI, bounded `1 MiB` stdlib `mr tools-mcp`, comparative 2-way/3-way Audio-QA (`73_728` / `76_128` micro-USD reservation), `test_preflight_doctor.py` |
| T6 | `b2a62c8`, `2a9b545` | `commit_album` wired to shared Layer 3 rails (diagnosis-gated edits, mandatory full-track SHA-bound Audio-QA veto, pre-QA edge/headroom accounting), `mr add-album --auto`, `report.html` agent trace & HF badges, updated `skills/add-album/SKILL.md` |
| T7 | `cea7b1f`, `aed7b56`, `e307018` | `v5_battle_benchmark.py`, `v5_mixed_benchmark.py`, scoped declip `repair_level_match_db`, honest `PEAQ` audit, exact unrounded `v4` floor gate |

`rnext/dsp/stereo_safety.py` remained byte-exact throughout (`017e5b26407480007b443a4bb6e9cc2f2b16079e43db7e1139bb1e9b96f919c8`).

## Rust/PyO3 speed & parity (T3–T4)

Measured on `cloud-worker` (44.1 kHz stereo, 400 iterations, real music fixture, warm process):

| Fixture | Python median | Rust median | Speedup | Output PCM SHA-256 |
|---|---:|---:|---:|---|
| 30 s stereo music | `249.54 s` | `10.55 s` | **`23.6×`** | identical |
| 180 s stereo music | `1631.27 s` | `81.61 s` | **`20.0×`** | identical |

- `transient_expand` Rust vs Python parity across 5 fixtures (22.05–96 kHz, mono/stereo): `max_abs_err = 1.88e-12` (gate `<= 1e-6`), `5/5` bit-exact dry bypass at `strength = 0`, `max_drift_db = 0.754 dB` (limit `0.8 dB`).
- Offline suite grew from `557` tests in v4 to `713+` tests (`0` skips/failures).

## Offline battle benchmark (T7, `40/40` real decoded FLAC per arm)

Source artifacts: [battle-summary.json](validation/v5/battle-summary.json) · [battle-cases.csv](validation/v5/battle-cases.csv)

| Arm | Clean controls | ΔSDR (all 30) | ΔSDR (21 holdout) | Baseline | A-SPADE | SS-PEW | Gate status |
|---|---|---:|---:|---:|---:|---:|---|
| `v4-factory` (`--auto --backend python`) | `10/10` bit-exact, `0` gain | `19.364 dB` | `17.286821 dB` | `30/30` | `30/30` | `25/30` | baseline |
| `v5-rust` (`--auto --backend rust`, `v5_tuned`) | `10/10` bit-exact, `0` gain | **`19.994 dB`** | **`17.789 dB`** | `30/30` | `30/30` | **`28/30`** | **`PASS`** |
| `v5-agent-proxy` (non-LLM STFT proxy via `rnext/tools`) | `10/10` bit-exact, `0` gain | `19.824 dB` | `17.286999 dB` | `30/30` | `30/30` | `26/30` | `exact_v4: true`, `rounded_17.287: false` |

- **Honest disclosure on `v5-agent-proxy`:** the non-LLM proxy selects by `"minimum STFT L1/L2 over safe full declips"` (`spectrum.sum() / norm(spectrum)` computed from candidate `y` alone, with no reference or comparison against `x`, `research/v5_battle_benchmark.py:160-163`), causing it to pick `v4_default` on 22/30 damaged tracks (`26/30` vs SS-PEW, vs `28/30` when `v5_tuned` is kept). Its holdout median (`17.286999 dB`) beats exact unrounded `v4-factory` (`17.286821 dB`) and misses the rounded `17.287` display constant by `9.0e-7 dB`. Per owner decision (2026-12-20), `sdr_gate_passed` gates on the exact unrounded `v4` median while preserving `rounded_floor_passed: false` and `ss_pew_release_decision_needed: ["v5-agent-proxy"]`.
- **Perceptual metric (`PEAQ`):** No verified open-source PEAQ/ViSQOL binary is installed on `cloud-worker`. `battle-summary.json` records `PEAQ: {"available": false, "fabricated": false}` alongside multi-scale spectral convergence, 50 ms envelope error, first-difference error, Log-Spectral Distance (LSD), 30-band RMS gap, and FFmpeg EBU R128.

## Stereo loudness-war / mixed / lossy benchmark (T7, UDN-1)

Source artifacts: [mixed-summary.json](validation/v5/mixed-summary.json) · [mixed-cases.csv](validation/v5/mixed-cases.csv)

- **Brickwall-limited & composite stereo:** min `DR14` delta **`+2.090 dB`** (gate `>= +1.5 dB`), min `crest` delta **`+2.173 dB`** (gate `>= +1.5 dB`).
- **Dense-clean negative controls:** **`2/2` bit-exact**, **`0` false-positive edits**.
- **Safety rails:** max `|corr_delta| = 0.0033` (limit `0.02`), max spectral anchor `0.174 dB` (limit `0.8 dB`), max `pumping_p95 = 0.461 dB` (limit `2.0 dB`), `7` boundaries / `0` new edge clicks, max `TP = -2.575 dBTP`.
- **HF preview isolation:** `2/2` fullband bypasses (zero files emitted), `2/2` additive tagged previews (`max_observed_band_leak_rms = 2.70e-8`).

## Live E2E pilot (T8, `<= $2.00` USD cap, `0 CU`)

Sanitized receipt: [v5-live.json](validation/v5/v5-live.json)

- **Preflight (`mr doctor`, recorded in `v5-live.json`):** `ready: true`, `gdrive:` 32.99 TB total / 31.47 TB free, `colab: skipped (disabled)`, **`adb: skipped_no_device`** (no handset attached).
- **Live Audio-QA spend (`gpt-6.3-astra`):** `3` requests, **`$0.030744` estimated** (`30_744` micro-USD), **`$0.223584` reserved** (`223_584` micro-USD, well within `$2.00` cap).
- **Pilot A — Real album (`Red Line Chemistry - Tug of War (v5)`, `06 - Eyes to the Sky.flac`):**
  - Source measured `DR14 = 5.45`, `LUFS = -7.47`, `TP = +0.28 dBTP`, `crest = 10.82 dB`, `near_ceiling_density = 0.0017`.
  - Under the frozen v5 `limited_evidence` predicate (`(dr14 is not None) and (dr14 < 7.0) and (crest_db < 10.5) and (near_ceiling_density >= 0.005)` in `rnext/tools/diagnosis.py:37`), it returned `limited_evidence = false` / `v5_preserve = true` (`processed: 0`, zero repairs, zero live Audio-QA calls). With authorized `allow_clean_trim=true`, shared attenuation brought delivery to **`-1.060 dBTP`**, embedded `1200×1200` cover and `1` synced lyric track, and **published + verified `7/7` files on Google Drive** (per-file MD5 + size inventory in `v5-live.json`, all `7/7` matching local `md5sum`) at `gdrive:darkfactory-storage/music-restoration/Albums/Red Line Chemistry - Tug of War (v5)` (digest `3c41aaf346f2771de5bacef0e7b2d2db0bff917a95aae8ed135f6bd30a3f07c3`).
- **Pilot B — Damaged recording (`a18_bassoon_sdr15`, synthetic mono fixture from `data/declipping`) via full v5-agent loop:**
  - Live **3-way** `gpt-6.3-astra` (`v4_default` vs `v5_tuned`): `reported_winner = "tie"`, both `pass` with `0` defects → fail-closed `winner = "A"` (`$0.013256`, reserve `76_128`).
  - Live **2-way** full-track `gpt-6.3-astra` on `v5_tuned`: **`pass`, `accepted = true`** (`$0.007512`).
  - Committed and verified `8/8` **local** release files (not published to Drive; `max_tp_dbtp = -5.926 dBTP`, digest `511150b7f8e1fbf72ff7446dc347adf33ed43904e3f280f29e80b1e809f7c8a7`, `report.html` + blind ABX assets `listening/001/{A,B,X}.wav` and `spectrum.png` generated for the owner Touch Gate).
- **Pilot C — Real rock A/B (`orig DR5.45` vs `v4 DR9.75 restored`, listen-only):** live `gpt-6.3-astra` returned **`pass`, `defects: []`** (`$0.009976`, reserve `73_728`), noting comparable snare/guitar clarity and cymbal definition with no added swishing, metallic sheen, pumping, or clicks.
- **UDN-2 / spec §4.7 disclosure:** Spec §4.7 asks for a single real album containing `>= 1` diagnosed damaged track that runs the agent iteration loop with live Audio-QA and publishes to Drive in one release. In this run, that criterion is **split across Pilots A/B/C rather than satisfied on one album** (`udn2_single_album_status: "unmet_split_across_pilots"` in `v5-live.json`): Pilot A verified real-album Drive delivery (`7/7` MD5) with `processed: 0`, Pilot B verified damaged-track live Audio-QA + local `8/8` release on a synthetic mono fixture, and Pilot C verified live Audio-QA on real rock excerpts. Running a single real damaged album end-to-end remains a follow-up / owner sign-off item (paired with the `v5.1` `limited_evidence` calibration below).

## Real-world follow-up for v5.1

Pilot A revealed a concrete calibration finding on real loudness-war rock: `06 - Eyes to the Sky.flac` (`DR14 = 5.45`, `TP = +0.28 dBTP`) did **not** trip the frozen `limited_evidence` predicate (`(dr14 is not None) and (dr14 < 7.0) and (crest_db < 10.5) and (near_ceiling_density >= 0.005)`) because whole-track `crest_db = 10.82` slightly exceeded `10.5` and `near_ceiling_density = 0.0017` fell below `0.005` (dynamic intro/outro dilute whole-track averages). For `v5.1`, evaluate a windowed/active-passage `limited_evidence` calibration against real rock/metal releases plus dense-clean controls before changing the frozen v5 threshold.

## Reproduce

```bash
source .venv/bin/activate
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Build Rust/PyO3 extension (required for default backend="rust")
(cd crates/mr-dsp && maturin develop --release)
cargo test --manifest-path crates/mr-dsp/Cargo.toml --release --quiet

# Agentic Tool API & MCP stdio
./mr tools analyze_album --input-json job.json --work-dir state
./mr tools-mcp --work-dir state

# Deterministic regression baseline
./mr add-album "Artist - Album" --auto --source ./input --offline --out ./release

# Offline verification
python -m pytest -q
python -m research.v5_mixed_benchmark
python -m research.v5_battle_benchmark --manifest data/declipping/benchmark-manifest.json --out out/v5-battle
```
