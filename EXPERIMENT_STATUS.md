# Experiment status

Updated 2026-12-31 21:15 US Eastern (2027-01-01 07:45 India).

## V1 (frozen; nothing here may be changed)

| Run | Model | Blocks | State |
|---|---|---|---|
| mixtral-554eff0839c67293 | Mixtral-8x7B-Instruct-v0.1 | 13/13 | Complete |
| qwen-779f909bdab24e00 | Qwen3-30B-A3B-Instruct-2507 | all blocks; final 38/38 | Complete: gate `reject_invalid` (equivalence check failed) |

| Job | Name | GPUs | Limit | State |
|---|---|---|---|---|
| 8144286 | ef-q-f2-05 | 8 MIG slices | 50 min | Completed 10:45 Eastern (21:15 India), 20 min |
| 8144288 | ef-q-f2-06 | 8 MIG slices | 50 min | Completed 11:06 Eastern (21:36 India), 21 min |
| 8144290 | ef-q-f2-07 | 8 MIG slices | 50 min | Completed 11:27 Eastern (21:57 India), 21 min |
| 8144293 | ef-q-f2-08 | 8 MIG slices | 50 min | Completed 11:49 Eastern (22:19 India), 22 min |

Qwen final blocks: 38 of 38 done at 11:49 Eastern. V1 is complete; no V1 jobs remain.

Start times for pending jobs depend on Blackwell slices being freed; the scheduler gives no estimate.

## V2 (isolated: branch v2, remote root expertflow-v2)

| Wave | Content | State |
|---|---|---|
| V2-A | Layer-wise correctness (CPU fp32/bf16 stock reference; GPU EP fp32/bf16), topology and NCCL probe, dispatch profiling, kernel microbenchmarks | Scripts in development |
| V2-B | V2 policies (adaptive activation, communication-aware selection, vectorized and Triton dispatch, EMA/stale info, budgets) on fresh development data; at least two improvement passes | After V2-A |
| V2-C | Freeze, then held-out evaluation on fresh data; hardware generalization on full GPUs | After V2-B |
| Release validation | API, streaming, server throughput and concurrency, cold and warm start, memory, stability | After the SDK and server land |

## V2 jobs

First submission (11:15 Eastern) failed at 12:07 Eastern on a full home quota (Triton cache); see docs/FAILURES.md.
Resubmitted 20:57 Eastern (07:27 India) with node-local caches, on H100, H200 or Blackwell MIG slices (whichever
starts first; the ECC-fault node excluded). All ran on Blackwell MIG 2g.48gb slices, the V1 hardware.

| Job | Name | Limit | State (Eastern / India) |
|---|---|---|---|
| 8156452 | ef2-diag-p1 | 3 h, 1 slice, 32 CPUs (CPU work) | Completed 21:03 / 07:33; all variants, nothing skipped |
| 8146037 | ef2-diag-p2 | 55 min, 8 slices | Running since 21:03 / 07:33 |
| 8156453, 8156533 | ef2-A0 | 40 min | Completed 21:04 / 07:34 (kernel self-tests pass, GPU tests pass, NCCL probe, 850 microbenchmark rows) |
| 8156454 | ef2-A1 | 60 min | Completed 21:05 / 07:35 (calibration, equivalence, decode profiling) |
| 8156460 | ef2-A2 | 45 min | Queued (cap) |
| 8156455..59 | ef2-Bscr1..5 | 60 min | 1 and 2 running since 21:05 / 07:35; 3 to 5 queued |
| 8156461..64 | ef2-Bbud1..4 | 50 min | Queued |
| 8156465..69 | ef2-Bswp1..5 | 60 min | Queued |

At most about 4 jobs of 8 slices run at once under the per-user cap of 1920 running GPU-minutes. Estimated end of
Wave B: about 01:30 to 02:30 Eastern on January 1 (12:00 to 13:00 India). V2-C (freeze and fresh held-out data,
about 4 jobs) follows; hardware generalization on full H100/H200 GPUs is a separate run.
