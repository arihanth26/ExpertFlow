# Numerical correctness: why the V1 Qwen stock comparison failed

Status: decision procedure predeclared, experiments not yet run.

Decision procedure written: 2026-12-31 15:45 UTC (10:45 US Eastern, 21:15 India Standard Time),
before any Phase 1 or Phase 2 job was submitted and before any diagnostic result existed. It is
committed to the `v2-diag` branch in the same commit as this note. Any later change to the rules in
section 5 must be a new, dated section that states it was written after results were seen; the
rules below stay as written and are the ones applied.

## 1. The V1 observation

V1 block `w1-equivalence` (`expertflow/runner.py`, `block_equivalence`) compared the expert-parallel
(EP) model on 8 MIG 2g.48gb slices of an RTX PRO 6000 Blackwell (bf16, NCCL) against stock Hugging
Face `Qwen3-30B-A3B-Instruct-2507` (revision 0d7cf23991f4) computed on CPU in bf16 (61 GB does not fit
one 48 GB slice). Inputs: 8 calibration-split prompts truncated to 256 tokens, left padded, 1014 valid
positions. Teacher-forced next-token logits:

| comparison | top-1 agree | non-near-tie flips | KL mean | near ties (on first arg) | max flip margin |
|---|---|---|---|---|---|
| EP primary vs stock CPU bf16 | 97.63 % | 21 | 0.0031 | 20 | 0.25 |
| noise floor: EP batch 1 vs batched | 97.93 % | 9 | 0.0034 | 33 | 0.375 |
| replica policies vs EP primary | 98.0 to 98.8 % | 6 to 10 | 0.0020 to 0.0024 | 33 | 0.25 to 0.625 |

The predeclared bound is the exact Poisson 97.5 % upper limit of the noise-floor count (9), 17.08.
21 > 17.08, so the stock comparison FAILS under the V1 rule. That verdict stands. Nothing in this
investigation changes a V1 threshold or a V1 code path, and no V1 result is re-labelled.

Amendment A1, written 2026-12-31 16:03 UTC (11:03 US Eastern, 21:33 India Standard Time), still before
any Phase 1 or Phase 2 job was submitted and before any result existed. Reason: cluster scratch has
about 7 GB free, so saved references must stay near 1 GB. Changes: (a) per-layer tensors are saved
and teacher forcing is run for a fixed subset, sequences 0 and 1 of the batch (fixed by index before
any data was seen); (b) final logits are rebuilt from the saved last-layer output of every valid
position with the HF head (RMSNorm then lm_head) instead of storing 0.6 GB of logits, guarded by the
new harness rule H5. No threshold or decision rule changed.

## 2. Candidate explanations

Implementation defects (would make EP compute a different function):
router (logits dtype, softmax dtype, top-k, renormalization, cast), expert weight loading
(per-expert checkpoint keys `model.layers.L.mlp.experts.E.{gate,up,down}_proj.weight` into fused
`[S, 2I, H]` gate-then-up and `[S, H, I]` down slots), slot-to-expert mapping, dispatch and return
permutations, combine weights and order, padding mask (`ctx.valid`), rotary embedding rebuild
(`model.build` recreates `rotary_emb` on device), attention mask or position ids, KV cache.

Precision and methodology effects (same function, different rounding):
CPU versus GPU bf16 GEMM kernels and accumulation order, cuBLAS reduced-precision bf16 reductions
(`allow_bf16_reduced_precision_reduction`, on by default), attention backend (sdpa CPU flash kernel
versus CUDA kernels; eager versus sdpa), stock HF `grouped_mm` experts path (rounds each weighted
expert output to bf16 before an fp32 sum) versus EP (fp32 products and fp32 sum, one rounding),
batch shape, and bf16 quantization of the logits themselves.

Observation from reading code before any run (not a conclusion): the V1 near-tie threshold is 0.05
in logit units, but both V1 logit tensors were bf16. bf16 spacing is 0.0625 for logits in [8, 16)
and 0.125 in [16, 32), so in that range "margin < 0.05" only excludes exact bf16 ties, and every
V1 flip had margin at most 0.25 (two bf16 steps at the top of that range). Whether this explains
the failure is decided by the measurements below, not by this remark.

## 3. Design

All diagnostics live in `expertflow/diagnostics/`. Inputs are fixed once in Phase 1 and saved
(`inputs.pt`, with a SHA-256); Phase 2 loads the same file.

* Batch input: exactly the `block_equivalence` construction (workload `natural`, split
  `calibration`, seed 7, n 8, chat template, first 256 tokens, left padding with id 0, position ids
  `cumsum(mask) - 1` clamped at 0).
* Chat prompts: 8 short self-authored prompts (the V1 demo prompts R1 to R8), batch 1, greedy, 48
  new tokens, KV cache.

Names used below.

| name | what | where |
|---|---|---|
| T32 | stock HF, float32, sdpa, library default experts path | Phase 1, CPU |
| T32e | stock HF, float32, eager attention | Phase 1, CPU |
| S16 | stock HF, bfloat16, sdpa (the V1 reference construction) | Phase 1, CPU |
| S16e | stock HF, bfloat16, eager attention | Phase 1, CPU |
| E32p, E32r | EP float32, policy primary or round_robin, TF32 off | Phase 2, GPU |
| E16p, E16r | EP bfloat16, default CUDA precision flags (as V1) | Phase 2, GPU |
| E16sp | EP bfloat16 primary with `allow_bf16_reduced_precision_reduction = False` | Phase 2, GPU |
| E16p1 | EP bfloat16 primary, batch of 1 per sequence (V1 noise-floor shape) | Phase 2, GPU |

EP runs use the V1 placement (`uniform`, 16 extra slots, 8 ranks) and the V1 driver pattern (rank
0 holds all tokens, the other ranks take matched empty MoE steps).

Three measurement modes, each compared with T32. Per-layer metrics (modes 1 to 3) use the subset
S = sequences 0 and 1 (amendment A1); final-logit and generation metrics use every position.

1. Free running (FR): one forward over the padded batch; hooks capture, per layer, the layer input
   hidden state `h_in`, attention output, MoE input and output, router logits, top-k ids and
   weights; plus the last layer output and the final logits.
2. Teacher-forced layer (TFL): decoder layer L of the candidate receives T32's `h_in[L]` (cast to the
   candidate dtype; pads zero) for the subset batch, with the candidate's own causal mask and rotary
   tables for that batch; its output is compared with T32's output of layer L. Errors do not
   compound across layers.
3. Teacher-forced MoE (TFM): the MoE block of layer L receives T32's MoE input for that layer
   (valid rows only). Isolates router, dispatch, expert compute and combine from attention.

Metrics (all at valid positions, computed in float64):

* tensors: max abs error, mean abs error, relative error `||c - r|| / ||r||`, per-row cosine
  (mean, min), worst per-row relative error, signed bias `mean_t <c_t - r_t, r_t> / ||r_t||^2`.
* layer update (TFL): the same metrics on `h_out - h_in`, since the residual dominates `h_out`.
* router: exact top-k set match fraction, mean Jaccard, dense gating-weight max abs difference
  (all rows and set-matched rows), router-logit tensor metrics, and every set mismatch classified
  by the reference logit gap between the k-th and (k+1)-th expert.
* final logits: KL(ref || cand) mean and max, top-1 agreement, near ties (T32 top-2 margin < 0.05),
  non-near-tie flips, flip margins (also in units of the bf16 spacing at the reference top-1 logit),
  plus the V1 `logits_agreement` dict for exact comparability.
* generation: exact sequence match, first divergence index, T32 and candidate top-2 margins there.
* divergence growth: FR relative error of each layer's output, layer 0 to 47.

Phase 1 also runs T32's own TFL and TFM against its FR captures (harness self-check, rule H1).
The S16 logits used for the descriptive V1 replication in Phase 2 are rebuilt in bf16 from S16's
saved last-layer output; their fidelity is recorded, and they enter no rule.

## 4. Constants

| symbol | value | meaning |
|---|---|---|
| `NEAR_TIE` | 0.05 | top-2 logit margin on T32 logits below which a top-1 flip is a near tie (V1 value) |
| `TAU_R32` | 1e-3 | router logit gap (k-th minus (k+1)-th, T32) below which an fp32 set mismatch is a near tie |
| `REL32` | 1e-4 | fp32 relative-error ceiling for one layer or one MoE block |
| `W32` | 1e-5 | fp32 gating-weight max abs difference ceiling (set-matched rows) |
| `BIAS32` | 1e-5 | fp32 absolute signed-bias ceiling per MoE block |
| `KL32` | 1e-5 | fp32 KL floor (see D4) |
| `KL_FACTOR` | 2.0 | allowed KL ratio of an EP bf16 run to the stock bf16 run |
| `LOC_FACTOR` | 2.0 | localization factor (rules L1, L2) |
| `PERSIST` | 3 | consecutive layers required for "meaningful divergence" |
| `RECON` | 1e-4 | logit reconstruction tolerance (H5, amendment A1) |
| `U(n)` | exact Poisson 97.5 % upper confidence limit for an observed count n (`U(9) = 17.08`, `U(0) = 3.69`) |

## 5. Decision procedure (predeclared)

Rules are evaluated mechanically by `expertflow/diagnostics/verdict.py` from `phase1.json` and
`phase2.json`. A rule whose inputs are missing is reported as `pending`, never as pass.

### H. Harness validity (all must pass before anything else is concluded)

* H1. T32 self check: TFL update relative error and TFM output relative error of T32 against its own
  FR captures, on set-matched rows, are at most 1e-6 in every layer, and every router set mismatch
  is at a T32 gap below `TAU_R32` (the TFM batch shape differs from FR, so ulp-level changes are
  possible).
* H2. Phase 2 inputs have the same SHA-256 as Phase 1 inputs.
* H3. The fp32 GPU runs recorded TF32 disabled for matmul and cuDNN.
* H4. CPU unit tests (`tests/test_diagnostics.py`) pass, including EP float32 world 1 and world 2
  against stock HF float32 on the tiny model.
* H5 (amendment A1). Logit reconstruction: in Phase 1, T32 logits rebuilt from the saved last-layer
  output differ from the model's logits by at most `RECON` = 1e-4 (max abs); in Phase 2, the rebuilt
  T32 logits match the saved per-position top-1 value to at most `RECON` and have no argmax change
  at positions whose saved top-2 margin is at least 1e-4.
* Recorded, not gating: number of valid positions (V1 had 1014).

If H fails, the investigation reports a harness problem and draws no conclusion.

### D. Implementation defect test (EP float32 against T32; applied to E32p and E32r separately)

* D1. TFM router: in every layer, no top-k set mismatch at a T32 router gap of at least `TAU_R32`.
* D2. TFM output: in every layer, relative error on set-matched rows at most `REL32`, and gating
  weight max abs difference on set-matched rows at most `W32`.
* D3. TFL: in every layer, attention-output relative error at most `REL32` and layer-update relative
  error (rows whose TFL router sets all match T32) at most `REL32`.
* D4. FR final logits: non-near-tie flips at most `floor(U(f_c))` and KL mean at most
  `max(KL32, 10 * k_c)`, where `f_c` and `k_c` are the flips and KL of T32e against T32 (the measured
  fp32 cross-kernel scale on the same inputs).
* D5. TFM signed bias: absolute value at most `BIAS32` in every layer.

Any D failure means an implementation defect. The report names the earliest failing layer and the
component (router: D1; experts or combine: D2 or D5; attention, rotary, mask or layer wiring: D3
with D1 and D2 passing; compounding only: D4 with D1 to D3 passing). If all D rules pass for both
policies, EP computes the same function as stock HF to float32 precision.

### M. Reference methodology (bf16; only meaningful if H and D pass)

Let `F_s`, `K_s` be the non-near-tie flips and KL mean of S16 against T32, and `F_e`, `K_e` the same
for E16p against T32 (near ties always defined on T32 logits).

* M1 (EP bf16 is as close to the truth as stock bf16): `F_e <= U(F_s)` and `K_e <= KL_FACTOR * K_s`.
* M2 (the V1 reference methodology was inadequate): D passes for both policies, M1 holds, and the
  symmetric check `F_s <= U(F_e)` holds (the two bf16 runs are equally far from the truth). Then the
  V1 failure is attributed to comparing two independently rounded bf16 computations against a
  noise floor measured inside one kernel family (batch-shape variation only); it is not an EP
  defect. The V1 FAIL remains on record with this diagnosis attached.
* M3 (EP bf16 precision deficit, no fp32 defect): D passes and M1 fails. Then: if E16sp satisfies
  M1, the cause is attributed to cuBLAS reduced-precision bf16 reductions; otherwise rules L1 and L2
  localize it. M3 is a real numerical issue to fix in V2 (not a methodology issue).
* M4 (EP better than stock bf16): M1 holds and `F_s > U(F_e)`. Reported as M2 plus this note.
* If D fails, M is not evaluated as a methodology question: the defect explains the failure
  (outcome D-FAIL).

The same M1 test is applied, descriptively, to E16r, E16sp and E16p1.

### L. Localization (descriptive; predeclared definitions)

* L1. Earliest meaningful divergence layer of a candidate: the first layer L such that the FR
  relative error of the layer output exceeds its threshold in layers L, L+1, L+2 (or until the last
  layer). Threshold: `REL32` for float32 candidates; `LOC_FACTOR` times S16's FR relative error at
  the same layer for bfloat16 candidates. Also reported: first layer with a FR router set mismatch
  at a T32 gap of at least `TAU_R32` (fp32) or 0.05 (bf16).
* L2. Component attribution for a bf16 candidate: a component (attention output in TFL, MoE output in
  TFM, router set mismatches in TFM) is flagged when the candidate's error against T32 exceeds
  `LOC_FACTOR` times S16's error in at least 25 % of layers.
* L3. Bias: TFM signed bias of each bf16 candidate is reported per layer next to S16's.
* Attention backend effect: T32e against T32 and S16e against S16 are reported.
* Generation: first divergence index and margins are reported; they are not gates (greedy decoding
  locks in the first near tie).

### V2 reference (independently justified, fixed now)

1. Ground truth is stock HF in float32 on CPU (T32), on the same fixed inputs.
2. Implementation gate: rules D1 to D5 for every EP configuration, in float32.
3. Precision gate for a bf16 EP configuration: rule M1 against T32, where the allowance is the
   deviation of stock HF bf16 (S16) from T32 on the same inputs: flips at most `U(F_s)`, KL at most
   `2 * K_s`, near ties defined on T32 logits.

Why: the gate measures the quantity at issue (how far a correct bf16 execution of this model lands
from the exact function) and the allowance comes from the stock implementation in the same
precision, so it does not depend on which of two bf16 executions is called the reference. It keeps
V1's statistic (non-near-tie flips with an exact Poisson bound, near tie 0.05) but defines near ties
on float32 logits, where the 0.05 margin is resolvable. The allowance is S16 as measured in Phase
1 (one run, no post hoc choice among references).

## 6. Jobs

* Phase 1, CPU: `slurm/v2/diag-phase1-cpu.sbatch` (ice-cpu, feature cpu-gnr, 32 CPUs, 256 GB, 3 h limit;
  saves about 0.4 to 0.9 GB).
* Phase 2, GPU: `slurm/v2/diag-phase2-gpu.sbatch` (8 GPUs or 8 MIG slices, 55 min limit), after Phase 1.
* Verdict: written by Phase 2 to `verdict.json`; also `python -m expertflow.diagnostics.verdict`.

## 7. Results

Recorded 2027-01-01 02:20 UTC, after the rules above. Phase 1 (job 8156452) and Phase 2 (job 8146037) ran on
2026-12-31 on Blackwell MIG 2g.48gb slices (the V1 hardware) and a CPU allocation on the same node type. Full verdict:
`results/v2/correctness/verdict.json`.

**Outcome: M2. The V1 reference methodology was inadequate; there is no EP defect.** All harness checks pass (H1 to
H5, with H4 from the CPU test suite), and every implementation check passes for both float32 variants.

| Against stock float32 (T32) | Non-tie top-1 flips | Mean KL |
|---|---|---|
| EP float32, primary | 0 (allowed 3) | 5.8e-11 |
| EP float32, round robin | 0 | 5.7e-11 |
| EP bfloat16, primary | 17 | 0.0021 |
| EP bfloat16, round robin | 18 | 0.0018 |
| EP bfloat16, batch of 1 | 18 | 0.0022 |
| EP bfloat16, strict reductions | 22 | 0.0025 |
| Stock bfloat16 on CPU (the V1 reference construction) | 27 | 0.0022 |

Controls: stock float32 eager versus sdpa differs by 0 flips (KL 3e-12); stock bfloat16 eager versus sdpa differs by
19 flips (KL 0.0025). Replicating the V1 comparison (EP bf16 against stock CPU bf16) gives 15 flips here (21 in V1).
EP float32 per-layer relative errors stay below about 1e-6 through all 48 layers, router choices match exactly, and
no meaningful divergence starts at any layer.

Interpretation under the predeclared rules: every EP bfloat16 variant is at least as close to float32 truth as the
stock bfloat16 reference (M1), and the stock reference is no closer than EP (M2). The V1 bound came from EP's own
batching noise (9 flips), while the bfloat16 reference itself disagrees with float32 truth by 27 flips, so V1 compared
two noisy bfloat16 paths against a bound that did not include the reference's own error. V1 stays recorded as FAIL
(its rule is not changed after the fact), with this explanation attached; the V2 reference (section 5) is stock
float32.
