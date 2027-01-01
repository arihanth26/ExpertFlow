# Experiment status

Updated 2027-01-01 00:05 US Eastern (10:35 India).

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

## V2 (isolated: remote root expertflow-v2, run v2-qwen-hx00; all on Blackwell MIG 2g.48gb x 8)

| Job | Name | State (Eastern / India) |
|---|---|---|
| 8156452 | ef2-diag-p1 | Completed 21:03 / 07:33 |
| 8146037 | ef2-diag-p2 | Completed 21:07 / 07:37; verdict M2 |
| 8156453, 8156533 | ef2-A0 | Completed (Triton selftest 0 failures, GPU tests pass, NCCL probe, microbenchmarks) |
| 8156454 | ef2-A1 | Completed (calibration, equivalence at noise floor, decode profile, cost fit measured) |
| 8156460 | ef2-A2 | Completed 21:30 / 08:00 (prefill profile, kernels) |
| 8156455..57, 59 | ef2-Bscr1,2,3,5 | Completed 21:20 to 21:37 / 07:50 to 08:07 |
| 8156458 | ef2-Bscr4 | Failed in 38 s: fixed rendezvous port in use (EADDRINUSE); no block ran |
| 8158307 | ef2-Bscr4r | Rerun (release v2-dispatch-9eef361-p1: launcher-only change), running since 23:04 / 09:34 |
| 8156461..64 | ef2-Bbud1..4 | Completed 21:40 to 21:56 |
| 8156465..69 | ef2-Bswp1..5 | Completed 22:03 to 22:36 |
| 8158448 | ef2-pipe-expand | Pending on 8158307: writes B-expand plan (pre-registered 3 percent rule, seeds 12 and 13), submits one job per shard, then the freeze job |
| (later) | ef2-pipe-freeze, ef2-C1..n | Freeze (PREREGISTRATION.md rule), fresh pool (data/v2c), finalize, C-1 then the rest afterok C-1 |

Trust checks (JOBS.md): Triton selftest n_fail 0; every V2 arm at or below the v1-primary-batch1 noise floor
(KL 0.0030, 3 non-tie flips) in v2a-equiv, waterfill arms 2 non-tie flips (so ineligible under the freeze rule);
cost_v2.json measured true.

Single-seed screen (8 of 10 scenarios; ratio elapsed / v1-primary): no V2 arm is consistently faster; v1 waterfill
with 8 rounds about 2.0x to 2.2x; V2 arms mostly 1.0x to 1.3x. v2-primary vs v1-primary spans 0.98x to 1.17x, so single
runs are dominated by noise; conclusions wait for B-expand repeats.

## V3 and release jobs

| Job | Name | GPUs | State |
|---|---|---|---|
| 8158523 | ef-sdk-gpu | 4 x H100/H200 (HX00), 2 h | Pending (Priority): pytest gpu (tiny + Qwen), torchrun examples 2 and 4 GPUs, handoff CUDA parity and lookup timing, serving benchmark 1 GPU |
| 8158409 | ef2-cifull | CPU | Completed: V3 CI and check.sh |
