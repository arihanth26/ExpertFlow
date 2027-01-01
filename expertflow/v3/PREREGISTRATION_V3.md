# V3 pre-registration: fixed-capacity execution, freeze rule and held-out evaluation (V3-C)

Written 2027-01-01 03:40 US Eastern. At this time no fixedcap arm has run on a held-out prompt, no V3-C plan
exists, and no V2-C result has been read (V2-C job C1 is running). The rule is implemented in
`expertflow/v3/plans_v3c.py`; this file and that module are committed together, before `freeze` runs.

## Question

Does fixed-capacity execution (`expertflow/fixedcap.py`: no count exchange, no host synchronization, fixed rows
per rank pair) make fixed-work serving of Qwen3-30B-A3B faster than the V1 expert-parallel path, on prompts
that played no part in its design, without changing outputs beyond the batch-composition noise floor?

## Development evidence used for selection (and only for selection)

Run `v3-fc-bw` (jobs 8160650..53, release v3-c4efadf): 8 Blackwell MIG 2g.48gb slices, budget 16, development
split only, fixed-work sets natural, rank-hot and skew-moderate with seeds 41..43. Observed elapsed ratios to
v1-primary (geometric mean over 9 sets): fc-lookup 0.728, fc-whole_uniform 0.734, fc-primary 0.736,
v2-primary-auto 1.039. These are selection data, biased by selection, and are not claimed as results.

## Data separation

| Stage | Prompts | Used for |
|---|---|---|
| V3 development (v3fc) | `data/prepared` calibration and development splits | fixedcap design, tuning, selection |
| V3-C | `data/v2c` (built after the V2 freeze from sources disjoint from `data/prepared`; see expertflow/v2/PREREGISTRATION.md) | held-out evaluation only |

No fixedcap development step has read `data/v2c`. V3-C draws its sets with seeds 6001..6010, disjoint from
V2-C's 5001..5010, and runs in its own run directory. The held-out guard requires every V3-C block to carry
the sha256 of `<C run>/frozen_v3.json` and the pool manifest sha256 recorded in it.

## Freeze rule (applied once, to the development run)

1. Candidates: fc-primary, fc-whole_uniform, fc-lookup, in their default configuration (fixedcap for decode,
   the existing path for prefill). The `-tf` variants are equivalence probes, not candidates.
2. Eligibility: in `v3fc-equiv`, zero top-1 disagreements outside near ties and mean KL at most 2x the
   v1-primary batch-composition noise floor plus 1e-4 (the V2 criterion).
3. Metric: per fixed-work `v3fc-set` block, elapsed(arm) / elapsed(v1-primary) for the same requests.
   Open-loop (rate) blocks are excluded.
4. Selection: among eligible arms whose worst per-scenario geometric mean is at most 1.02, the lowest overall
   geometric mean; geometric means within 0.005 are ties, broken toward the simpler mechanism in the order
   fc-primary, fc-whole_uniform, fc-lookup. If none meets the worst-case bound, the best is still frozen with
   `met_worst_bound: false`.

## Evaluation (V3-C)

Hardware: the development hardware (8 Blackwell MIG 2g.48gb slices), Qwen3-30B-A3B at the V1 pinned revision,
batch at most 16 requests per rank, prefix-fit placement with 16 extra slots from `v3c-calib` routing counts
measured in the C run, identical for all arms.

Arms in every set, randomized order per set: C-v1-primary, C-v2-primary-auto (the frozen V2 arm),
C-candidate (frozen V3 arm).

Numerical gate first: the candidate must pass the eligibility criterion on held-out prompts (`v3c-equiv`). If it
fails, timings are reported and no speed claim is made.

Primary comparison (single, pre-specified): natural mix, fixed work, n = 256 requests per set, 10 sets.
Statistic: geometric mean over sets of elapsed(C-candidate) / elapsed(C-v1-primary), 95 percent percentile
bootstrap over sets (10000 resamples, seed 20270104). Decision, as in V2-C: "faster" if the upper bound is below
1.00; "slower" if the lower bound is above 1.00; "not slower (within 2 percent)" if the interval includes 1.00
and its upper bound is below 1.02; otherwise "inconclusive".

Secondary (reported, not used for the headline; Holm adjustment over the four): candidate vs C-v2-primary-auto
(natural, fixed work); candidate vs v1-primary on skew-moderate (fixed work, 10 sets); TPOT p50 and TTFT p50
ratios at 80 percent of measured capacity (natural, 5 sets).

## What would not be claimed

Speedups on other hardware (full H100/H200 runs are reported separately as descriptive generalization checks,
not as part of this verdict), other models, batch sizes or budgets; production readiness; any effect from the
development numbers above.
