# Experiment status

Updated 2027-01-01 03:15 US Eastern (13:45 India).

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
| 8158448 | ef2-pipe-expand | Completed: B-expand plan (all scenarios picked), 10 shard jobs |
| 8158685..94 | ef2-Bexp1..10 | Completed |
| 8158695 | ef2-pipe-freeze | Failed in fresh_data after writing the freeze draft: prompts contain U+2028, which `str.splitlines` splits (docs/FAILURES.md) |
| 8162198 | ef2-pipe-freeze | Completed 03:00 / 13:30 on release v2-dispatch-655a027-p2 (fresh_data fix only): draft kept, fresh pool, finalize, C jobs submitted |
| 8162227 | ef2-C1 | Running since 03:00 / 13:30 |
| 8162228..36 | ef2-C2..10 | C1 completed; C2 and C3 running since 03:20 / 13:50, the rest pending (priority) |

Freeze (rule in PREREGISTRATION.md, before any V2-C data): `v2-primary-auto`, geometric mean 1.026 against
v1-primary over 24 development blocks, worst scenario 1.163, so the worst-case bound was not met by any arm and the
rule freezes the best one anyway. No V2 policy was faster than V1 primary on development data.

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
| 8158792 | ef3-baseline-smoke | 1 x HX00, 40 min | Pending (Priority): vLLM and ExpertFlow HTTP smoke, rescore and crosscheck |
| 8160650..53 | ef3-fc1..4 | Blackwell MIG 2g.48gb x 8 | Completed 01:26 to 02:24 / 11:56 to 12:54 (release v3-c4efadf) |
| 8162756 | ef3-pipe-v3c | CPU | Completed 03:26 / 13:56 (release v3-f2629a3 = main): freeze selected fc-primary (0.736, worst scenario 0.758, bound met), frozen_v3.json sha256 2b44c67c, pool manifest e02d9dc7 |
| 8162761 | ef3-C1 | Blackwell MIG 2g.48gb x 8 | Pending (priority): v3c-calib, v3c-equiv, first sets |
| 8162762..70 | ef3-C2..10 | Blackwell MIG 2g.48gb x 8 | Pending afterok C1 |

V3 fixed-capacity development comparison (run v3-fc-bw; Qwen3-30B-A3B, 8 ranks of Blackwell MIG 2g.48gb, budget 16,
fixed-work sets natural, rank-hot and skew-moderate with seeds 41 to 43; ratio elapsed / v1-primary,
`python -m expertflow.v2.analyze_b --prefix v3fc-set-`; 95 percent stratified block bootstrap):

| Arm | n | Elapsed ratio | 95% CI | Worst scenario | ITL p99 | E2E p99 | Equivalence |
|---|---|---|---|---|---|---|---|
| fc-primary | 9 | 0.736 | 0.703 to 0.767 | 0.758 | 0.782 | 0.733 | exact (KL 0, 0 flips) |
| fc-whole_uniform | 9 | 0.734 | 0.710 to 0.757 | 0.762 | 0.828 | 0.731 | exact (KL 0, 0 flips) |
| fc-lookup | 9 | 0.728 | 0.700 to 0.755 | 0.752 | 0.812 | 0.726 | 2 non-tie flips (ineligible under the V2 rule) |
| v2-primary-auto | 9 | 1.039 | 1.027 to 1.052 | 1.056 | 0.860 | 1.037 | exact |

Drift check: Spearman(position, log ratio) 0.041 over 36. This is development data on one hardware type, three seeds
per scenario, and not a held-out result; the three burst blocks use an arrival rate and are excluded from the elapsed
ratio. Capacity is at least the local token count, so fixedcap never drops tokens; the gain matches the profile,
where the count exchange and host sync were the largest per-layer costs.
