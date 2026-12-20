# Repository hygiene audit

Reviewed on 2026-12-20 against local `master` at `8d3b51ec7e3b1b4244fb1a74af1c458d5470ac49`.
This inventory covers local refs only. The registered worktrees were on `master` and
`feat/mr-v5-agentic-dsp`; no worktree was removed.

## Archived v3 milestones

Before archival, each branch had zero `+` patches in `git cherry master BRANCH`,
zero merges in `git rev-list --merges master..BRANCH`, and no checked-out worktree.
All seven tips were ancestors of `feat/mr-v3-fleet`. The `-` counts overlap.

| Archive ref | Original tip | `-` patches |
|---|---|---:|
| `refs/archive/feat/mr-release-target-guard` | `db20e1ada083bb87a1450b9f5b2be1ec785f33da` | 2 |
| `refs/archive/feat/mr-v3` | `ce397d33cac83bb6668aafc9b3c63fa990a120dc` | 3 |
| `refs/archive/feat/mr-v3-2` | `42224ec5776de89223ae5f81e0200d67ddbffb65` | 4 |
| `refs/archive/feat/mr-v3-3` | `380fa4572fa63ab90838605628505935fa9d2b90` | 7 |
| `refs/archive/feat/mr-v3-4` | `8ffb04d626690aab05b1b449193de2d00b2f5a02` | 11 |
| `refs/archive/feat/mr-v3-5` | `b3989645f6a063c93ffea82e7609599c539613c8` | 15 |
| `refs/archive/feat/mr-v3-6` | `a7c32555fcab6f58be117e512eca4f5290395bdf` | 16 |

One `git update-ref` transaction created the archive refs and removed the matching
`refs/heads/` entries, checking the original tips and `master`. `git show-ref`
confirmed the exact archive tips and absence of those heads. To restore a local
branch without moving its archive ref, e.g. `git branch feat/mr-v3 refs/archive/feat/mr-v3`.

## Retained branches

| Branch | Tip | Reason |
|---|---|---|
| `fix/v3-overexpansion-guard` | `fe17a47643ae595f64d59740602c8b1dd384db7b` | One unmatched patch; keep until T4 harvests the expander and tests. |
| `feat/mr-v3-fleet` | `6100f40dbeb08ffa186de5948863d8df76300fea` | Fleet reference; no registered worktree at audit time. |
| `feat/mr-v4-world-class-mastering` | `1c01774bd20f10eb81edd9310915d9cfd80dcecb` | v4 cutover reference. |
| `darkfactory/integration` | `8d3b51ec7e3b1b4244fb1a74af1c458d5470ac49` | Integration branch, matches master. |
| `docs/github-showcase` | `8d3b51ec7e3b1b4244fb1a74af1c458d5470ac49` | Showcase branch, matches master. |

## Historical material

The [November archive](archive/README.md) contains eight PRDs and eight specs.
The [Electron player](../app/README.md) is frozen. `restore_one.py`, `restore_per_track.py`
and `release_batch.py` remain available for [historical reproduction](validation/e9-legacy-isolation-report.md).
