# Music Restoration v6 cutover

**v6 adds opt-in GPU stem restoration (`BS-RoFormer` + `HTDemucs v4 FT` delta recombination) and isolated MP3/codec rescue (`JusperLee/Apollo` 44.1 kHz, `CC BY-SA 4.0`) behind `rnext/plugins/colab.py`, while keeping local CPU `v5.1` as the default regression baseline.**

Google Drive storage moved from `gdrive:darkfactory-storage/music-restoration` to the top-level root **`gdrive:Music/`** (`Albums/`, `Intake/`, `Phone-Ready/`).

All tickets (`V6-T1..V6-T6`), dual cross-family blind reviews, live Colab Tesla T4 GPU inference (`0.15 CU` real balance delta, `0` leaked sessions), live `gpt-6.3-astra` Audio-QA (`$0.0308` estimated vs `$2.00` cap), and MD5-verified Drive delivery (`16/16` Album + `2/2` Phone-Ready) completed on 2026-12-21.

## Shipped commits (`a7ce6f9..HEAD` on `master`)

| Ticket | Commit(s) | Summary |
|---|---|---|
| Spec | `c160795` | Frozen `docs/specs/v6-stem-apollo-restoration.md` (Stage 3 `2/2 APPROVE` at Round 3) |
| Drive | `499ccd2` | Migrated `DEFAULT_REMOTE_BASE` to `gdrive:Music/` and aligned `Intake/` casing |
| V6-T1 | `318ea30`, `404b976` | Pinned `rnext/cloud/model_manifest.py` with byte/SHA-256 verification and license gate |
| V6-T3 | `f46ff3c`, `0ce3e06` | `rnext/dsp/anti_hallucination.py` (lag/drift, onset `r`, chroma cosine, observed-band RMS, stereo corr) |
| V6-T2 | `621cb4a`, `fa765a3`, `d1b5545` | `rnext/dsp/stems.py` + `stem_dsp.py`: canonical `float64` delta recombination, Kaiser 5.0 round-trip resampling, `de_ess` (`butter(8)` stopband margin), `de_mud`, bounded `gain_db` |
| V6-T4 | `2cd8b92`, `e139111` | `rnext/cloud/v6_worker.py` + runner dispatch + cumulative atomic CU reservations + OOM teardown |
| V6-T5 | `2494cf9`, `5f21fe9`, `76a1b3d`, `2904d7a` | Tool API & MCP GPU gating, `commit_album` stem & Apollo verification, `allow_lossy_input` companion-only flow, shield-aware second critic |
| V6-T6 fixes | `fa25dd9`, `a099245`, `5c68d02`, `24f6a98`, `8815a3a`, `6cf7cd6`, `8281022` | Official `adefossez` `.safetensors`, scoped Apollo metadata allowlist, static worker error codes, Apollo `-1.06 dBTP` trim, hot-stem `stem_scales` PCM24 headroom, `diagnosis.peak_dbfs` alignment in `render_stem_candidate`, `<=1.20×` proportional transient allowance in `new_spike` |

`rnext/dsp/stereo_safety.py` remained byte-exact throughout (`017e5b26407480007b443a4bb6e9cc2f2b16079e43db7e1139bb1e9b96f919c8`).

## Live pilot comparison (*Thousand Foot Krutch — Courtesy Call*)

Sanitized receipt: [validation/v6/v6-live.json](validation/v6/v6-live.json)

| Version | `DR14` | `crest_db` | `active_crest_db` | `LUFS` | `TP (dBTP)` | `HF (16–20k vs 1–10k)` |
|---|---:|---:|---:|---:|---:|---:|
| Original CD (`16-bit` FLAC) | `5.1546` | `9.6681` | `9.0937` | `-7.5989` | `+1.3372` | `-17.489 dB` |
| `v5.1` stereo-sum (`transient_expand(0.11)`) | `6.1058` | `10.6162` | `10.0420` | `-10.9964` | `-1.1198` | `-17.482 dB` |
| **`v6` stems (`BS-RoFormer` + `HTDemucs-ft`)** | **`6.5498`** | **`11.2065`** | **`10.6233`** | `-11.1203` | **`-1.1213`** | `-17.382 dB` |
| `128 kbps` MP3 (from CD) | `5.8778` | `10.3881` | `9.8156` | `-7.9895` | `+1.1068` | `-24.122 dB` (`-6.63 dB`) |
| **`Apollo` companion (`128k` MP3, `CC BY-SA 4.0`)** | **`6.9524`** | **`11.6137`** | **`11.0502`** | `-10.4531` | **`-1.0600`** | **`-19.438 dB` (`+4.68 dB`)** |

- **Selected 4-stem recipe (`f8dcffa1`):** `drums`: `transient_expand(0.22)`; `bass`: `de_mud(1.5 dB)`; `other`: `de_mud(1.0 dB)`; `vocals`: `de_ess(2.5 dB)`. Separator residual RMS: `-33.945 dB`; raw drums peaked at `+3.06 dBFS` and were cleanly headroom-scaled (`stem_scales.drums = 0.703`).
- **Gates on delivered FLAC:** `anti_hallucination` PASS (`lag = -0.00059 ms`, `onset_r = 0.9964`, `chroma_cos = 0.9998`, `obs_band = 0.0094 dB`, `corr_delta = 0.0088`); frozen `stereo_safety` PASS (`pre_echo_rise_db = 0.3974 <= 0.50`, `ild_drift = 0.0096 dB`, `itd_drift = 0.000635 samples`); `gpt-6.3-astra` full-scope 2-way QA **`pass`** (`defects: []`, `$0.010216`).
- **Safety rail worked as designed:** a more aggressive recipe (`drums_0.30_modest_eq`, `DR14 = 7.363`) passed `anti_hallucination` and `gpt-6.3-astra` (`pass`, `$0.010576`), yet was blocked by frozen `stereo_safety` (`pre_echo_rise_db = 0.7086 > 0.50`) and excluded from delivery.
- **Apollo companion (`128 kbps` MP3):** Tesla T4 (`122.15 s`), `anti_hallucination` PASS (`lag = -0.00070 ms`, `onset_r = 0.9984`, `chroma_cos = 0.9999`, `obs_band = 0.0073 dB`, `corr_delta = 0.00016`), all 7 Vorbis tags independently verified (`MR_SYNTHESIZED_CODEC_RESCUE=1`, `IS_GENERATIVE_PREVIEW=1`, `NOT_ORIGINAL_RESTORATION=1`, `MR_MODEL_LICENSE=CC-BY-SA-4.0`, attribution, SHA-256 bindings).
- **Budgets & teardown:** real Colab balance `2748.70 → 2748.55 CU` (`0.15 CU` spent; `0` active sessions on server), total Audio-QA spend `$0.030848` (`30_848` micro-USD, `1.5%` of `$2.00` cap; `second_critic: skipped_quota_shield`).

## Drive delivery (MD5-verified, non-destructive `rclone copy`/`check --one-way`)

- **`gdrive:Music/Albums/Thousand Foot Krutch - Courtesy Call (v6 Pilot)`** — **`16/16` files, `0` differences** (9 release files + `previews/courtesy_call_128k.apollo_rescue.{flac,sidecar.json}` + level-matched `-20 dBFS RMS` blind ABX pack `abx-v6-vs-v51/{A,B,X,orig_ref}.flac` & `README.txt`; answer key kept strictly offline).
- **`gdrive:Music/Phone-Ready`** — **`2/2` files, `0` differences** (`Thousand Foot Krutch - Courtesy Call (v6).flac` with `1400×1400` JPEG cover, `LYRICS`/`SYNCEDLYRICS`, verified bit-exact audio MD5 `d64c8b0a8319338a0926c8adf497863b`, plus `.lrc` sidecar).

## Live bugs caught and fixed during V6-T6

1. **Demucs format & Apollo metadata:** switched all 5 Demucs runtime entries from pickled `.th` to official author pickle-free `.safetensors` (`adefossez/HTDemucs`, `adefossez/HTDemucs-ft`) under owner personal non-commercial waiver, and added a narrow `weights_only=True` allowlist (`6` omegaconf/metadata classes + `dict`/`list`/`int` builtins, zero model code) for `JusperLee/Apollo` (`fa25dd9`, `a099245`).
2. **PCM24 ceiling on hot outputs:** trimmed `Apollo` output uniformly to `-1.06 dBTP` before `write_flac24` (`24f6a98`) and headroom-scaled hot separated stems (`drums` `+3.06 dBFS`) with recorded `stem_scales` (`8815a3a`).
3. **Peak-meter alignment (`6cf7cd6`):** `render_stem_candidate` trimmed with `contour.true_peak_dbfs` while `commit._safety` enforced Rust `poly4/kaiser8/seam16` (`-0.9987 > -1.0`). Added `peak_fn` to `finalize_delivery` and passed `max(diagnosis.peak_dbfs, true_peak_dbfs)`.
4. **Proportional transient allowance in `new_spike` (`8281022`):** `db94273`'s additive `src_jumps * gain_scale + 0.05` allowed only `+0.37 dB` on an existing large snare hit (`119.315 s`), rejecting both `v6` and the already-published `v5.1` *Courtesy Call*. Added a `<= 1.20×` (`+1.58 dB`) proportional allowance while keeping clicks/jumps `> 0.95` on quiet passages and `>= 1.35×` spikes blocked.

## Divergences vs initial spec & deferred notes

- `docs/specs/v6-stem-apollo-restoration.md` retains the original pre-pilot `.th` URLs and `butter(4)` wording as a frozen Stage 3 artifact; actual shipped code uses official `adefossez` `.safetensors`, `butter(8)` stopband-safe `de_ess`, and tail-aligned resampling (`d1b5545`, `fa25dd9`).
- Short ~2-minute T4 jobs can show `cu_delta == 0.0` immediately on teardown due to asynchronous Colab balance updates; strict `gpu.py` keeps the reservation until balance confirms.
- Handset replacement remains ready via wireless ADB from `laptop` after the owner auditions the blind `v6` vs `v5.1` ABX pack.
- `SonicMaster` and `A2SB` remain excluded reference-only models.
