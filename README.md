# Music Restoration v6

Music Restoration repairs diagnosed defects in authorized lossless albums without altering clean recordings. It pairs a **Rust/PyO3** DSP core (`20–24×` faster than the Python reference on the `bench.py` synthetic stereo music fixture) with a sealed tool API (`mr tools` JSON CLI and `mr tools-mcp` stdio server), opt-in **GPU stem restoration (`BS-RoFormer` + `HTDemucs v4 FT` delta recombination)** and **MP3/codec rescue (`JusperLee/Apollo`, `CC BY-SA 4.0`)** behind `rnext/plugins/colab.py`, comparative **2-way / 3-way native Audio-QA**, verified lossless output, and blind ABX reports. Local CPU `v5.1` (`mr add-album --auto`) remains the default regression baseline (`0 CU`).

```bash
mr add-album "Artist - Album"          # v5.1 Rust backend (default)
mr add-album "Artist - Album" --auto   # deterministic regression baseline
mr tools-mcp --work-dir ./state        # agentic MCP stdio server (1 MiB bounded frames)
```

Live runs query metadata services, send matched audio excerpts for paid Audio-QA (capped at `$2.00` per job), and publish to private Google Drive under **`gdrive:Music/`** (`Albums/`, `Intake/`, `Phone-Ready/`). Use `--offline` to keep everything local.

![Music Restoration v5.1 three-layer architecture: Rust/PyO3 core, agentic DSP tools and Audio-QA, validated safety rails and delivery](docs/assets/restoration-v5-pipeline.svg)

## Results

![Declipping median delta-SDR across 30 cases from 10 hard-clipped public recordings and verified v5.1 dynamics gates](docs/assets/v5-restoration-results.svg)

All declipping comparisons use scalar-aligned decoded FLACs on 10 public 44.1 kHz mono recordings with artificial hard clipping at 7, 15, and 20 dB input SDR (`n = 30`; 21 holdout cases). Summary JSONs live in [battle-summary.json](docs/validation/v5/battle-summary.json) and [mixed-summary.json](docs/validation/v5/mixed-summary.json); per-case CSV tables live in [battle-cases.csv](docs/validation/v5/battle-cases.csv) and [mixed-cases.csv](docs/validation/v5/mixed-cases.csv).

| Arm | Clean controls | ΔSDR (all 30) | ΔSDR (21 holdout) | Baseline | A-SPADE | SS-PEW | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `v4-factory` (Python) | `10/10` bit-exact | `19.364 dB` | `17.287 dB` | `30/30` | `30/30` | `25/30` | deterministic baseline |
| `v5-agent-proxy` (non-LLM) | `10/10` bit-exact | `19.824 dB` | `17.287 dB` | `30/30` | `30/30` | `26/30` | STFT L1/L2 heuristic; `rounded_floor_passed: false` |
| **`v5-rust` (`v5_tuned`)** | **`10/10` bit-exact** | **`19.994 dB`** | **`17.789 dB`** | **`30/30`** | **`30/30`** | **`28/30`** | default backend with `--auto` |

- **Rust/PyO3 speedup (`bench.py` synthetic 44.1 kHz stereo music, 400 iterations):** `30 s` `249.54 s → 10.55 s` (`23.6×`); `180 s` `1631.27 s → 81.61 s` (`20.0×`), with byte-exact output PCM SHA-256 parity against Python.
- **Mixed loudness-war stereo suite:** minimum `DR14` delta `+2.090 dB` (`2.089684 dB`), minimum `crest` delta `+2.173 dB` (`2.173349 dB`), `2/2` dense-clean controls bit-exact (`0` false-positive edits), max `|corr_delta| = 0.0033`, max spectral anchor drift `0.174 dB`, max `pumping_p95 = 0.461 dB`, `0` new edge clicks, max `TP = -2.575 dBTP`.
- **Live real-album E2E (`v5.1`, closes `UDN-2`):** *Thousand Foot Krutch — The End Is Where We Begin* (15 lossless CD FLACs, genuine `transcode_screen=false` on all 15) — `12/15` tracks restored (`3` preserved as uniform-trimmed `identity` at `-2.91 dB`), `12/12` full-scope 2-way `gpt-6.3-astra` `pass` verdicts (`<= 15 s` excerpt window, `0` defects, `0` vetoes), `max_tp_dbtp = -1.046 dBTP`, gain-compensated residual `arc_drift_lu = 0.031 LU`, **delivered inter-track loudness shift `5.728 LU`** (`014`: `-2.10 LU` vs `011`: `-7.83 LU` due to per-track peak trim to `-1.06 dBTP` — use ReplayGain/SoundCheck for level-matched playback), `0` new edge clicks, `14/15` synced lyrics, **`$0.222` estimated spend** (`$1.551` reserved within `$2.00` cap, `0 CU`, `ADB: skipped_no_device`). On *Courtesy Call* (`009`): `DR14 5.15 → 6.11 (+0.95 dB)`, `crest 9.67 → 10.62 (+0.95 dB)`, `TP +1.34 → -1.06 dBTP`. Receipt: [v51-tfk-live.json](docs/validation/v5/v51-tfk-live.json).
- **Live `v6` GPU pilot (Tesla T4, `0.15 CU` real balance delta, `0` leaked sessions):** on *Thousand Foot Krutch — Courtesy Call*, 4-stem `BS-RoFormer` + `HTDemucs v4 FT` (`drums` `transient_expand=0.22`, `bass` `de_mud=1.5 dB`, `other` `de_mud=1.0 dB`, `vocals` `de_ess=2.5 dB`) achieved **`DR14 5.15 → 6.55` (`+1.40 dB` vs CD, `+0.44 dB` vs `v5.1`)**, **`crest 9.67 → 11.21`**, **`TP +1.34 → -1.12 dBTP`**, `pre_echo = 0.397 <= 0.50`, `anti_hallucination` PASS (`lag = -0.00059 ms`, `onset_r = 0.9964`, `chroma_cos = 0.9998`), and live `gpt-6.3-astra` Audio-QA **`pass`** (`0` defects; `$0.0308` total across 3 calls). A separate **`JusperLee/Apollo`** companion on a genuine `128 kbps` MP3 recovered **`+4.68 dB`** of `16–20 kHz` band energy (`-24.12 → -19.44 dB`, `TP = -1.06 dBTP`, `anti_hallucination` PASS, `7/7` Vorbis tags verified, `CC BY-SA 4.0`). Published and MD5-verified at `gdrive:Music/Albums/Thousand Foot Krutch - Courtesy Call (v6 Pilot)` (`16/16` files) and `gdrive:Music/Phone-Ready` (`2/2` files). Receipt: [v6-live.json](docs/validation/v6/v6-live.json).
- **Perceptual metrics caveat:** no verified open-source PEAQ or ViSQOL binary is installed on the build host. `battle-summary.json` records `PEAQ: {"available": false, "fabricated": false}` alongside multi-scale spectral convergence, 50 ms envelope error, first-difference error, Log-Spectral Distance (LSD), 30-band RMS gap, and FFmpeg EBU R128.
- **Honest proxy note:** `v5-agent-proxy` picks candidates by minimum normalized STFT `L1/L2` sparsity from candidate `y` alone, so it picked `v4_default` on 22/30 tracks (`26/30` vs SS-PEW). Its holdout median (`17.286999 dB`) beats exact unrounded `v4-factory` (`17.286821 dB`) and misses the rounded `17.287` display constant by `9.0e-7 dB`.

## What changes in the audio — and what cannot

Each tool runs only when a measurement supports it. Clean tracks pass through bit-exact (`10/10` battle controls, `2/2` dense-clean controls).

| Tool | Trigger | What it actually repairs on CD / lossless FLAC | Physical limit |
|---|---|---|---|
| `de_dc` | Persistent DC offset | Removes constant bias (or ultra-low subsonic drift) that wastes headroom and causes edit pops. | Does not alter tone or dynamics. |
| `declip` | Supported flat-top plateaus | Reconstructs clipped peaks at three STFT resolutions while holding reliable unclipped samples fixed. Reduces harsh odd-harmonic crackle. | Cannot recover arbitrary detail erased across long saturated walls where surrounding context is also distorted. |
| `transient_expand` | `DR14 < 7.0`, active `crest < 10.5 dB`, and either active ceiling density `>= 0.005` or hot master (`TP >= -1.0 dBTP` with density `>= 0.0015`) | Lifts coincident drum/attack transients with a stereo-linked `tanh`-capped envelope anchored within `0.8 dB` of source tonal balance. Gives brickwall-limited rock more punch and headroom. | Cannot un-mix compressed guitars, undo parallel studio bus distortion, or separate masked vocals from cymbals. |
| `hf_preview` | Suspected steep lossy cutoff | Writes a **separate tagged companion file** (`previews/`, `MR_SYNTHESIZED_HF=1`) adding synthesized high-frequency air while leaving the master untouched. | Synthesized upper harmonics are guesses, not recovered studio information. Never replaces the lossless master. |

**What this tool cannot fix:**
- **128 kbps MP3 / low-bitrate lossy codecs:** pre-echo, smeared stereo imaging, and discarded bands cannot be inverted mathematically. The screener quarantines suspected transcodes rather than pretending to restore them.
- **Muddy or poorly balanced mixes:** declipping and transient expansion preserve the original 30-band tonal balance (`<= 0.8 dB` drift). They do not re-EQ, de-reverb, or stem-remix a finished track.
- **Zero-touch rule:** low dynamic range by itself never triggers processing. In `v5.1`, active-window measurement prevents quiet intros and outros from masking a hot rock master, while clean dynamic recordings stay untouched.

## Start offline

Requirements: Python 3.10+, stable Rust (Cargo), FFmpeg, and ffprobe.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'   # includes maturin
(cd crates/mr-dsp && maturin develop --release)
mr doctor --offline
```

Put an authorized lossless release in `input` and choose a fresh output directory outside the source:

```bash
mr add-album "Artist - Album" --source ./input --offline --out ./release
```

`add-album` defaults to `--backend rust` and fails closed if `mr_dsp` is missing. `--backend python` selects the reference implementation without Rust.

## Agentic loop (`mr tools` / `mr tools-mcp`)

The sealed tool workflow keeps source paths read-only, pins every candidate by SHA-256, and prevents unreviewed audio from shipping:

```text
init_job → analyze_album → extract_excerpt → render_candidate → compare_candidates → commit_album
```

- **Local safety rails before commit:** diagnosis-gated edits (`v5_preserve` tracks remain `identity`), stereo correlation (`±0.02`), ITD/ILD/L-R consistency, `<= 0.8 dB` spectral anchor drift, `pumping_p95 <= 2.0 dB`, gapless seam click checks, and `<= -1.0 dBTP` true-peak ceiling.
- **Fail-closed Audio-QA:** every non-identity track requires a full-scope 2-way `pass` verdict (listening on a selected `<= 15 s` excerpt window, bound to exact full-track source and candidate SHA-256) before tagging. A `flag` or `unsure` retains the original. Provider errors or budget exhaustion stop `commit_album` with `AUDIO_QA_STOPPED` (`mr resume` applies to `--auto` CLI jobs).
- **Mixed-album headroom:** reviewed masters are never mutated after QA. With explicit `allow_clean_trim: true`, unreviewed `identity` tracks exceeding `-1.0 dBTP` receive one uniform attenuation so the entire release clears the ceiling without shifting reviewed tracks.
- **Isolated Colab plugin:** GPU/neural candidates live behind `rnext/plugins/colab.py` and stay disabled (`0 CU`) unless explicitly enabled with `--enable-colab`.

## Live runs and blind ABX

Check local tools, API key readability, and Drive access without spending credit:

```bash
mr doctor
```

Every repaired release writes `report.html` (spectra, recipe trace, rejected trials, and listening comparisons) and `report.json`. Open `blind_report` to score A/B/X identification separately from listener preference, then verify locally against the private job state:

```bash
mr score-abx answers.json --work-dir ./state
```

Keep `abx-key.json` private.

## Validation receipts

- [docs/MR_V6_CUTOVER.md](docs/MR_V6_CUTOVER.md) — v6 cutover notes, live comparison, and commit ledger
- [docs/specs/v6-stem-apollo-restoration.md](docs/specs/v6-stem-apollo-restoration.md) — frozen v6 architecture specification
- [docs/validation/v6/v6-live.json](docs/validation/v6/v6-live.json) — v6 live T4 GPU pilot receipt (`0.15 CU`, `$0.0308` Audio-QA, `16/16` + `2/2` Drive MD5)
- [docs/MR_V5_CUTOVER.md](docs/MR_V5_CUTOVER.md) — v5 cutover notes and commit ledger
- [docs/specs/v5-agentic-dsp.md](docs/specs/v5-agentic-dsp.md) — frozen v5 architecture specification
- [docs/validation/v5/battle-summary.json](docs/validation/v5/battle-summary.json) · [battle-cases.csv](docs/validation/v5/battle-cases.csv)
- [docs/validation/v5/mixed-summary.json](docs/validation/v5/mixed-summary.json) · [mixed-cases.csv](docs/validation/v5/mixed-cases.csv)
- [docs/validation/v5/v5-live.json](docs/validation/v5/v5-live.json) — v5 live E2E receipt (`0 CU`, `ADB: skipped_no_device`)
- [docs/validation/v5/v51-tfk-live.json](docs/validation/v5/v51-tfk-live.json) — v5.1 real 15-track album E2E receipt (`12/15` repaired, `0 CU`, `ADB: skipped_no_device`)

## Reproduce

```bash
cargo test --manifest-path crates/mr-dsp/Cargo.toml --release --quiet
python -m pytest -q
python -m research.v5_mixed_benchmark
python -m research.v5_battle_benchmark --manifest data/declipping/benchmark-manifest.json --out out/v5-battle
```

## License & scope

This repository contains zero copyrighted audio. Only process recordings you are authorized to restore and store privately.
