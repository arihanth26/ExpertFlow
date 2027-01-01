# V2 pre-registration: freeze rule and held-out evaluation (V2-C)

Registered on 2026-12-31, before any V2-B result exists (V2-A/B jobs were queued, none had started).
The rule is implemented in `expertflow/v2/plans_v2c.py` (constants at the top of the file) and is
fixed by the commit that adds this document; later changes require a new, dated registration and
invalidate this one.

## Question

Does the frozen V2 dispatch configuration complete the same fixed work faster than the V1 EP path with
primary dispatch (the fastest V1 dispatcher on V1 development data), on prompts that neither V1 nor V2
development has seen?

## Data separation

| stage | prompts | used for |
|---|---|---|
| V1 calibration / development / sealed test | `data/prepared` (Dolly, GSM8K train, MBPP train+validation), hash split | V1 only (test is V1's sealed evaluation) |
| V2-A, V2-B | `data/prepared` calibration and development splits only | V2 design, tuning, selection |
| V2-C | `data/v2c` built after the freeze from new sources: OpenAssistant oasst2 English root prompts (text), AQuA-RAT test+validation (math), MBPP full test split (code) | held-out evaluation only |

Freshness guarantees (`expertflow/v2/fresh_data.py`):
1. Disjoint sources by construction: none of the three V2-C sources feeds `data/prepared`; the MBPP
   test split was never used by V1 or V2 (V1 used train and validation).
2. Exact duplicates (normalized text hash) and near duplicates (8-gram shingle containment of at least
   0.6 in either direction) against every prompt in `data/prepared` are removed.
3. Dataset revisions are resolved to commit hashes; file sha256 values, counts and drop counts go into
   `data/v2c/manifest.json`, whose sha256 is written into `frozen_v2.json`.
4. The pool is written to a separate directory, split by a new salt (`expertflow-v2c-2027`) into
   `v2c-calib` (15 percent; capacity and routing counts for placement only) and `v2c-eval` (85 percent).
5. Code guard: V2 workloads refuse the `v2c-*` splits unless the block carries the sha256 of
   `<C run>/frozen_v2.json` and the pool manifest matches the hash recorded at freeze
   (`profile_run.verify_freeze`). The pool is prepared only after the freeze draft exists.
6. V2-C runs in its own run directory; no V2-C result can feed back into selection.

## Freeze rule (applied once, to V2-A/B development results)

1. Eligibility (numerical correctness): in `v2a-equiv`, the arm has zero top-1 disagreements outside
   near ties and mean KL at most 2x the V1 batch-composition noise floor plus 1e-4.
2. Metric: per fixed-arrival screening (and expansion) block at budget 16, the ratio
   elapsed(arm) / elapsed(v1-primary) for the same requests.
3. Selection: among eligible V2 arms whose worst ratio is at most 1.02, the lowest geometric-mean ratio;
   geometric means within 0.005 are ties, broken toward the simpler mechanism in this order:
   v2-primary-auto, v2-primary, v2-remap-ema, v2-remap_local, v2-split-ema, v2-waterfill-local,
   v2-waterfill-global, v2-adaptive, v2-adaptive-auto. If no arm meets the worst-case bound, the best
   geometric mean is still frozen and the freeze records `met_worst_bound: false`.
4. Cost-model parameters of the candidate are copied as numbers into `frozen_v2.json` (no refit in C).
5. Placement for every C arm: prefix-fit greedy replication with 16 extra slots from `v2c-calib`
   routing counts measured in the C run; same placement for all arms.

## Evaluation (V2-C)

Hardware: the same GPU type as V2-B (8 x H100 or H200 as pinned for the V2 run), Qwen3-30B-A3B at the
V1 pinned revision, batch at most 16 requests per rank.

Arms in every set, randomized order per set: C-v1-primary (V1 code path, policy primary), C-v1-hash
(V1 code path, vLLM-style hash), C-candidate (frozen).

Primary comparison (single, pre-specified): natural mix, fixed arrival, n = 256 requests per set,
10 independent sets (seeds 5001..5010). Statistic: geometric mean over sets of
elapsed(C-candidate) / elapsed(C-v1-primary), with a 95 percent percentile bootstrap CI over sets
(10000 resamples, seed 20270104).

Decision:
- "faster" if the CI upper bound is below 1.00;
- "slower" if the CI lower bound is above 1.00;
- "not slower (within 2 percent)" if the CI includes 1.00 and its upper bound is below 1.02;
- otherwise "inconclusive".

A numerical gate precedes it: the candidate must pass the same equivalence criterion on V2-C prompts
(`v2c-equiv`); if it fails, the timing result is reported but no speed claim is made.

Secondary (reported, not used for the headline claim; Holm adjustment over the four): candidate vs
v1-hash (natural, fixed work); candidate vs v1-primary on skew-moderate (fixed work, 10 sets);
TPOT p50 and TTFT p50 ratios at 80 percent of measured capacity (natural, 5 sets).

What would not be claimed: production readiness; speedups on other hardware, models or batch sizes
than measured; any effect from V2-B development numbers (those are selection data, biased upward by
selection).

## Amendment A1 (2027-01-01 00:20 US Eastern, before the freeze ran and before any V2-C data existed)

No rule, threshold, arm, scenario or statistic changes. Two factual corrections:

1. Hardware. V2-A and all V2-B blocks ran on 8 RTX PRO 6000 Blackwell MIG 2g.48gb slices (the scheduler started them
   there; the wave was pinned to one GPU type). "The same GPU type as V2-B" therefore means these slices, and V2-C is
   submitted with that constraint. The parenthetical "8 x H100 or H200" was a planning assumption. Full-GPU runs are a
   separate hardware-generalization study and are not part of this evaluation.
2. Equivalence coverage. In `v2a-equiv`, the remap, remap_local, split and adaptive arms ran under prior costs with
   little table use (adaptive's gate stayed closed; remap used tables in 47 of 96 calls), so their agreement of zero
   does not exercise every table-driven path. The eligibility rule is applied as written. The candidate's own
   equivalence block on the V2-C calibration split (`v2c-equiv`, measured costs) remains the deciding correctness
   check, with the consequence stated above if it fails.
