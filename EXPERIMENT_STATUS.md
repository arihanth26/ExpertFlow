# Experiment status

Updated 2026-12-31 12:20 US Eastern (22:50 India).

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

## V2 jobs (queued 2026-12-31 11:15 Eastern, 21:45 India)

V1 finished at 11:49 Eastern, so V2 jobs were widened to H100, H200 or Blackwell MIG slices (whichever starts first)
and the node with the ECC fault is excluded. A0 and A1 started at 12:05 Eastern (22:35 India) on Blackwell MIG
2g.48gb slices, the V1 hardware; A2 and Wave B are pinned to the same type. Hardware generalization on full GPUs
(H100/H200) is a separate later run. Correctness Phase 2 runs on Blackwell slices to match V1 exactly.

| Job | Name | Limit | Depends on | Content |
|---|---|---|---|---|
| 8146036 | ef2-diag-p1 | 3 h (CPU, cpu-gnr, 256 GB) | none | Stock HF fp32/bf16 references (correctness Phase 1) |
| 8146037 | ef2-diag-p2 | 55 min (Blackwell slices) | afterok p1 | EP fp32/bf16 vs references, verdict (Phase 2) |
| 8146157 | ef2-A0 | 40 min | running since 12:05 ET | Kernel self-test, GPU tests, topology and NCCL probe, dispatch microbenchmarks |
| 8146158 | ef2-A1 | 60 min | running since 12:05 ET | Calibration, equivalence, decode profiling and cost-model fit |
| 8146164 | ef2-A2 | 45 min | afterany A1 | Prefill profiling, kernel comparison |
| 8146159..63 | ef2-Bscr1..5 | 60 min | afterok A1 | V2 policy screen across workloads |
| 8146165..68 | ef2-Bbud1..4 | 50 min | afterok A1 | Replica budget sweep |
| 8146169..73 | ef2-Bswp1..5 | 60 min | afterok A1 | Batch, length and rate sweeps |

Estimates: A0 and A1 end by about 13:05 Eastern (23:35 India); A2 and Wave B then run at most about 4 at a time
under the per-user cap, so Wave B ends roughly 16:30 to 18:00 Eastern (03:00 to 04:30 India, January 1) if Blackwell
slices stay available.

V2-C (freeze and held-out evaluation on fresh data) is prepared after Wave B screen results; its primary comparison is
pre-registered before any Wave B result is read.
