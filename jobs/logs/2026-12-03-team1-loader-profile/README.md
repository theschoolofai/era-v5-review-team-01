# Team 1 review, item 3 (speed): one CPU profile of the loader

This profiles `v5/data/loader.py` once on a documented CPU workload with synthetic shards, in three stages: sequential loading, a cold seek and a checkpoint resume. It records batch shape, shard count, timings and the measured bottleneck of each stage. The profile itself changes no code; the one fix in this PR (finding 1, below) is two small edits to `loader.py`. The profile runs on main (`fd76b8b`) and, for comparison, on the head of #1 (`f187cf5e`), which already speeds up `get_batch`. #1's `bench_loader.py` covers `get_batch`, `next_batch_id` and `state_dict` on one loader. This profile adds what that bench does not cover:
- the seek and the resume, each in a fresh process;
- `next()` with prefetch;
- how cost grows with the number of groups.

## Workload

| | |
|---|---|
| Hardware | one laptop CPU, 2 cores / 4 threads, 24 GB RAM, no GPU; Python 3.12.7, numpy 2.4.3 |
| Batch | B = 256 rows, T = 4096, extra = 4. `tokens` [256, 4100] int64, `doc_ids` [256, 4100] int32, `mask` [256, 4100] bool, `prev_slot` [256] int32 |
| Shards, 6 groups | 24 shards (4 per group) × 2,000,000 uint32 tokens, 30,020 documents. Groups and weights as in `tests/gates/test_loader.py` (Indic 8% over `indic:hi/ta/bn`) |
| Shards, 38 groups | 38 shards (1 per group): 30 non-Indic groups sharing 92% and 8 Indic groups sharing 8%, on the 1e-4 grid |
| Documents | lengths uniform in [200, 3000) tokens, token ids uniform in [1, 200000), 1% of documents in the skip list |
| Files | `.npy` payloads (memmap) and `.idx.npy` document starts, read through `shards_from_manifest`. About 190 MB in a temporary folder, removed at the end |
| Rank runs | rank 0 of world 8 |

"Cold" here means a fresh Python process. The shard files had just been written, so the OS page cache was warm. **Disk read time is not measured.**

## Commands

```
PYTHONPATH=. python tests/bench/profile_loader.py                                         # main_groups6.log
PYTHONPATH=. python tests/bench/profile_loader.py --groups 38 --per 1 --stages seek,resume  # main_groups38.log
PYTHONPATH=. python tests/bench/probe_epoch_cache.py                                      # main_epoch_cache.log
```

**The production config is not set yet.** Model size and sequence length come at the 5 December briefing, so these numbers must be rerun at that config. The shape is an input everywhere:
- the profile takes `--B --T --extra --groups --per --shard_tokens --world --seek --resume_at`;
- the gate takes `V5_PROFILE_B`, `_T`, `_EXTRA`, `_GROUPS`, `_PER`, `_SHARD_TOKENS` and `_AT` from the environment.

The same commands ran on #1's head (`pr1_*.log`). Each log is the full JSON output. Every batch hash matches between main and #1: all four seek positions and the resume position, at 6 and at 38 groups.

## Results

### 1. Sequential loading (`next()`, 200 batches after the first; 6 groups)

| | main | #1 head |
|---|---|---|
| construction (`shards_from_manifest` + `V5Loader`) | 0.75 s first process, 0.02–0.05 s after | 0.91 s, then 0.03–0.06 s |
| first batch | 0.198 s | 0.152 s |
| world 1, median (p95) | 163.5 ms (349 ms), 6.4M tokens/s | 42.9 ms (66 ms), 24.5M tokens/s |
| rank 0 of 8, median | 32.7 ms | 12.4 ms |
| rank 0 of 8 with prefetch (depth 2), median wait in `next()` | 23.9 ms | 15.0 ms |
| `doc_starts` held in RAM | 240,160 bytes for 30,020 documents = 8 bytes per document | same |

**Bottleneck (cProfile, world 1, 50 batches):**
- **main:** `_build_row` is 85% of `get_batch` (7.9 of 9.3 s). Inside it:
  - the per-position `searchsorted` takes 3.1 s (34%);
  - `np.isin` for the skip list takes 2.7 s (29%). It runs on every row of a shard that has any skipped document, not only on rows that contain one;
  - `np.stack` takes 0.7 s (7%).
- **#1 head:** `_fill_row` is 74% (2.9 of 3.9 s; `cumsum` 0.43 s, `searchsorted` 0.38 s), and the descriptor pass `_describe` is 21% (0.82 s).
- **At world 8:** every rank still runs the descriptor pass over all 256 global slots, while it builds only 32 rows. Solving the two medians (world 1 and rank 0 of 8) for a fixed part and a per-row part gives:

  | | fixed part per batch | per row |
  |---|---|---|
  | main | 14 ms | 0.58 ms |
  | #1 head | 8 ms | 0.14 ms |

  So on #1's head, about 65% of a rank's time at world 8 is the global descriptor pass. This is derived from the two medians, not profiled directly. That part does not shrink as world size grows.
- **Prefetch:** with no training step between `next()` calls (this profile has none), prefetch can only overlap Python with Python on 2 cores. On #1's head it waits slightly longer than the sync path (15.0 vs 12.4 ms), because the worker thread and the consumer contend for the GIL. Prefetch only helps if a real step leaves the CPU free.

### 2. Cold seek: `get_batch(n)` in a fresh process with no checkpoint

| n | main, 6 groups: share walk / row build | main, 38 groups | #1 head, 6 groups | #1 head, 38 groups |
|---:|---|---|---|---|
| 0 | 0 / 0.23 s | 0 / 0.14 s | 0 / 0.06 s | 0 / 0.11 s |
| 1,000 | 0.04 / 0.13 s | 0.22 / 0.20 s | 0.05 / 0.05 s | 0.24 / 0.09 s |
| 10,000 | 0.37–0.63 / 0.20 s | 1.8–4.0 / 0.19 s | 0.42–0.45 / 0.06 s | 2.7–7.1 / 0.09 s |
| 100,000 | 5.4–6.7 / 0.16 s | 32.1–39.8 / 0.31 s | 8.4–9.2 / 0.11 s | 36.9–43.5 / 0.10 s |

Ranges cover 3 walks: the cold one, then two more on new loader objects in the same process.

**Bottleneck:** the share-schedule walk (`_goto`, then `_step` once per batch, in Python). It is linear in n and grows about linearly with the number of groups:
- main: 54–67 µs per batch at 6 groups, and 321–398 µs at 38;
- #1 head: 84–92 µs and 369–435 µs. Its walk was slower at 6 groups in these runs; we have not diagnosed why.

Row I/O never exceeds 0.31 s. **Extrapolation, not measured:** a seek to batch 1,000,000 without a checkpoint would take about 1 to 1.5 minutes at 6 groups and 5 to 7 minutes at 38 groups on this CPU.

### 3. Checkpoint resume at batch 20,000

Process A walks to batch 20,000, calls `state_dict()` and writes it as JSON. Each mode below is a fresh process that loads that JSON and reads the next batch. **Every resumed batch hash equals process A's**, in all 16 runs (4 modes × 2 group counts × 2 code versions).

| | main, 6 groups | main, 38 groups | #1 head, 6 groups | #1 head, 38 groups |
|---|---|---|---|---|
| `state_dict()` at 20,000 (walks the 3,616 batches after snapshot 16,384) | 171 ms | 1,406 ms | 289 ms | 1,130 ms |
| state size | 5,983 bytes | 10,861 bytes | 5,983 bytes | 10,861 bytes |
| resume with the share snapshot: `load_state_dict` + first `next()` | 0.04 ms + 0.133 s | 0.1 ms + 0.219 s | 0.06 ms + 0.079 s | 0.1 ms + 0.058 s |
| resume without the snapshot (an old checkpoint): first `next()` | 0.807 s | 5.081 s | 1.727 s | 5.338 s |
| `check_repeats(40,000)` after `load_state_dict`, then the first `next()` | 0.841 s + **1.340 s** | 4.107 s + **7.298 s** | 5.615 s + **3.242 s** | 7.765 s + **5.418 s** |
| resume with prefetch on: first `next()` | 0.136 s | 0.182 s | 0.093 s | 0.055 s |

**Bottlenecks:**
- **Resume with the snapshot is O(1)**, as designed: under 0.25 s in every case.
- **A checkpoint save is not free.** `state_dict()` re-walks from the last snapshot (SNAP = 4096), so a save costs up to 4,095 walk steps: 1.1–1.4 s at 38 groups in this run. On #1's head the save holds the loader lock, so a running prefetch worker waits too.
- **Calling `check_repeats` after `load_state_dict` makes the O(1) resume O(n)** (bold in the table). `_install_share_state` keeps snapshots only at 0 and n. `check_repeats(total)` then walks forward past n, and the window loses batch n − 1. The next `get_batch(n)` therefore restarts from snapshot 0 and walks all n batches again. That costs more than a resume with no snapshot at all.
  - At 38 groups the first batch took 7.3 s, against 0.22 s with the snapshot. The walk inside `check_repeats(total)` adds its own cost, linear in (total − n).
  - Reading the code, calling `check_repeats` before `load_state_dict` avoids the re-walk, because the load resets the share state; this order was not timed.
  - This holds on main and on #1's head. The batches stay correct; only time is lost.

### 4. Checked, no cost found: the `_epoch_layout` cache

The cache is cleared when it holds more than 64 (group, epoch) keys. With 38 groups, base and extra streams can sit in different epochs, so we checked for repeated clears. `probe_epoch_cache.py` (in-memory shards, 200 per group, T = 128, so epochs wrap within a few hundred batches) found:
- 0.1 shard permutations per batch after the first wrap at 6 groups, and 0.5 at 38;
- no slowdown after the wrap on main or #1's head.

No finding here.

## Fix for finding 1 (in this PR)

`_install_share_state` now keeps the restored position n and batch n − 1's counts (`self._restored`). When `_goto` has to go back past its window, it restarts from that restored snapshot instead of from 0, as long as n ≤ the target and no later snapshot is closer. The share state at n is the checkpoint's own, so every batch from there on is the same as before.

These are the two changes in `v5/data/loader.py` (`_install_share_state`, `_goto`). Nothing else changes: batches, hashes, `state_dict` and the contract stay as they are.

**Gate.** `tests/gates/test_loader_resume_rewalk.py` uses in-memory shards with B = 64 and T = 32, and resumes at N = 6000. It counts share steps (`_step` calls), so the result does not depend on timing.

| | before (main `fd76b8b`) | after |
|---|---|---|
| share steps for the first batch after `load_state_dict` + `check_repeats(2N)` | **6,001** (a walk from 0); `LOADER_RESUME_REWALK_GATES_FAIL` | **1**; `LOADER_RESUME_REWALK_GATES_PASS` |
| batches N, N+1, N+2 and `next_batch_id` equal to the uninterrupted run | yes | yes |
| `check_repeats` after the load equals a walked loader; it still raises over the cap | yes | yes |

**Timing (profile, resume at batch 20,000; `fix_groups*_resume.log`).** These are the first `next()` after `load_state_dict` and `check_repeats(40,000)`:

| | before | after |
|---|---|---|
| 6 groups | 1.340 s | **0.175 s** |
| 38 groups | 7.298 s | **0.222 s** |

The resumed hashes are identical before and after the fix: `3a978af2…` at 6 groups and `b69fce7f…` at 38. Paths the fix does not touch were 2–3.5× slower in the after-run than in the first run: the resume with no snapshot took 2.5 s and 18.0 s, and the `check_repeats` walk 1.6 s and 8.2 s. So the laptop was busier during the after-run, and the "after" column, if anything, overstates the remaining cost.

## Open findings for the loader owner (no change made here; each change touches `loader.py`, which #1 also changes)

1. **Resume order: fixed in this PR**, see above.
2. **Save cost.** `state_dict()` costs up to 4,095 walk steps (1.1–1.4 s at 38 groups). Keeping the carry state of the window's newest batch, or a smaller SNAP, would make a save O(1).
3. **Seek without a checkpoint** is a Python walk at 54–435 µs per batch, depending on groups and version (extrapolated: 1–7 minutes to batch 1M). Only an old or missing checkpoint pays this, but `check_repeats` pays it for every planned batch at start-up.
4. **Per-rank floor.** On #1's head, the global descriptor pass is about 8 ms per batch on every rank, whatever the world size; that is 65% of rank 0's time at world 8. Computing descriptors only for this rank's slots, plus their `prev_slot` sources, would remove most of it. The batch hash would need the same global descriptors, or a cheaper global key.
5. **Index RAM.** `shards_from_manifest` loads each `.idx.npy` fully, at 8 bytes per document in every rank process (measured: 240,160 bytes for 30,020 documents). `np.load(..., mmap_mode="r")` would share these pages across processes. Not measured at corpus scale.

## Not measured

- Disk and network read time: the page cache was warm.
- A GPU training step overlapping with prefetch.
- More than 38 shards on disk.
- Real corpus shards.

The 1M-batch figures above are extrapolated from the measured 100,000-batch walks.

## Tests

```
$ PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/gates/
2 passed in 72.53s
$ PYTHONPATH=. python tests/gates/test_loader.py         -> LOADER_GATES_PASS
$ PYTHONPATH=. python tests/gates/test_loader_l4.py      -> LOADER_L4_GATES_PASS
$ PYTHONPATH=. python tests/gates/test_p05_prefetch.py   -> P05_GATES_PASS
$ PYTHONPATH=. python tests/gates/test_loader_profile.py -> LOADER_PROFILE_GATES_PASS
$ PYTHONPATH=. python tests/gates/test_loader_resume_rewalk.py -> LOADER_RESUME_REWALK_GATES_PASS
```

- **Collection:** pytest collects only the two new gates, because the three existing gates have no `test_` function (#1 adds them).
- **What `test_loader_profile.py` checks:** it runs the profile on a tiny workload (B = 16, T = 64) in fresh processes, and checks that:
  - every resume mode equals the uninterrupted batch;
  - a cold seek to the same position equals it too;
  - the batch shapes are right.
- **Failure check:** a copy of the loader with `load_state_dict` off by one batch makes it print `LOADER_PROFILE_GATES_FAIL`.
- **Versions:** the gates also pass with numpy 1.26.4.
