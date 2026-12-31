# Experiment status

Updated 2026-12-31 10:50 US Eastern (21:20 India).

## V1 (frozen; nothing here may be changed)

| Run | Model | Blocks | State |
|---|---|---|---|
| mixtral-554eff0839c67293 | Mixtral-8x7B-Instruct-v0.1 | 13/13 | Complete |
| qwen-779f909bdab24e00 | Qwen3-30B-A3B-Instruct-2507 | equivalence, calibration, development, freeze done; final 24/38 | Sealed evaluation running |

| Job | Name | GPUs | Limit | State |
|---|---|---|---|---|
| 8144286 | ef-q-f2-05 | 8 MIG slices | 50 min | Running since about 10:24 Eastern (20:54 India) |
| 8144288 | ef-q-f2-06 | 8 MIG slices | 50 min | Pending (Resources) |
| 8144290 | ef-q-f2-07 | 8 MIG slices | 50 min | Pending (Resources) |
| 8144293 | ef-q-f2-08 | 8 MIG slices | 50 min | Pending (Resources) |

Start times for pending jobs depend on Blackwell slices being freed; the scheduler gives no estimate.

## V2 (isolated: branch v2, remote root expertflow-v2)

| Wave | Content | State |
|---|---|---|
| V2-A | Layer-wise correctness (CPU fp32/bf16 stock reference; GPU EP fp32/bf16), topology and NCCL probe, dispatch profiling, kernel microbenchmarks | Scripts in development |
| V2-B | V2 policies (adaptive activation, communication-aware selection, vectorized and Triton dispatch, EMA/stale info, budgets) on fresh development data; at least two improvement passes | After V2-A |
| V2-C | Freeze, then held-out evaluation on fresh data; hardware generalization on full GPUs | After V2-B |
| Release validation | API, streaming, server throughput and concurrency, cold and warm start, memory, stability | After the SDK and server land |
