# Fixed-capacity MoE execution (`fixedcap`, experimental, opt-in)

`fixedcap` is an alternative execution path for the expert-parallel MoE layer. It is off by default. The
default path (`execution="ep"`) and every existing policy, threshold and result are unchanged.

## Why

The default layer sends one row per (token, expert) assignment. The number of rows each rank sends to each
other rank depends on the routing, so before the dispatch all-to-all every rank exchanges its counts and
reads them on the host to size the collective. On the V2 decode profile (Qwen3-30B-A3B, bf16, 8 Blackwell
MIG slices, rank 0, per MoE layer, GPU timeline means) that count step took 1.34 ms of about 3.7 ms, while
the same count all-to-all in isolation takes 0.035 ms: almost all of it is waiting for slower ranks plus
the host round trip the variable split sizes require. Dispatch and combine took another 1.0 ms, expert
compute 0.75 ms. The V2 results also found that no dispatch-redistribution policy beat plain primary, and a
CPU replay of recorded routing found that water-filling is already within 0.8 % of the exact minimum peak
load. Both point at execution overhead, not load balance, as the thing to remove.

## What it does

1. **Token-level dispatch.** A token is sent at most once to each destination rank. The row carries the
   token's hidden state and, for every top-k choice that went to that destination, the local slot and the
   gate weight. The destination computes every expert the token uses there and returns **one**
   gate-weighted partial sum per (token, destination). The source adds the partial sums.
2. **Fixed capacity, no overflow.** A source with T tokens sends at most T rows to any destination. With a
   capacity C >= T that is identical on every rank, a buffer of C rows per (source, destination) pair is
   exact and cannot overflow. Dispatch and combine become equal-split `all_to_all_single` calls whose
   sizes are known without communication.
3. **Metadata in the same collective.** Each row is a fixed-width int32 record:
   `[hidden state (raw bits of the model dtype) | k gate weights (fp32 bits) | k slot ids stored as slot + 1]`.
   Slot 0 means "no expert", and padding rows are zero, so padding selects nothing. There is no count
   all-to-all, no side channel and no host read: one collective out, one back.
4. **Static expert compute.** `compute="dense"` runs one GEMM of all received rows against the
   concatenated gate/up weights of all local slots, a batched down projection per slot, and an fp32
   gate-weighted reduction in which unselected (row, slot) pairs are removed with `where` (so a
   non-finite output of an expert a token did not choose can never reach it). Every slot is computed for
   every row. This is wasteful in FLOPs but decode is bound by reading expert weights, which the default
   path reads too. `compute="grouped"` sorts (row, choice) pairs by slot and uses `torch._grouped_mm`
   with device-side offsets, so compute is proportional to real assignments; it needs CUDA and bf16 and
   falls back to dense (recorded per call as `fc_compute`) when unavailable. `compute="fold"` is dense with
   the gate weights applied to the activations before the down projection, and the down projections of all
   slots concatenated (a cached copy, one third of the slot memory), so the sum over a row's slots happens
   inside one GEMM with fp32 accumulation and no [slots, rows, hidden] intermediate exists; the weighted
   activation and the per-destination partial are each rounded once to the model dtype.
5. **Count-free replica choice.** Accepted policies: `primary`, `hash`, `round_robin`, `local` (the
   existing device dispatcher), `lookup` (the local-first [phase, expert] table from
   `expertflow/replica_lookup.py`) and `whole_uniform` (one fixed copy per expert from
   `expertflow/whole_expert.py`, uniform prior). None needs exchanged counts; the decision is a table
   gather or a short vectorized computation. Count-based policies (`waterfill`, `greedy`, V2) are
   rejected with an error. Tables are rebuilt whenever the placement changes (`set_placement`, which every
   migration commit calls; a forward pass also rebuilds them if the placement object or its version
   changed). Because the destination learns its work from the metadata, source ranks do not even need
   identical tables for the collectives to match; `whole_uniform` tables are identical anyway.

### Agreeing on the capacity

C must be the same on every rank and at least the largest row count of any rank in this step. Both serving
loops already run one small control all-reduce per step (`expertflow/engine.py` for the research runner,
`expertflow/runtime/scheduler.py` for the public `Engine`). When a layer uses fixedcap they add each rank's
row count for the coming forward pass to that all-reduce and set `EPContext.fc_rows` to the maximum, so the
MoE layers themselves need no agreement. When `fc_rows` is not set (a caller driving the layers directly,
for example the teacher-forced equivalence block), every layer agrees with one all-reduce and one host read;
this is counted in `ctx.sync_count` and in the layer's `_fc_agreed_syncs`.

`round="exact"` uses C = agreed rows; `round="pow2"` rounds up to a power of two (at most 2x padding, fewer
distinct shapes for CUDA graphs and allocator reuse).

### Prefill and large batches

When the agreed rows exceed `max_tokens` (default 64 rows per rank), every rank takes the existing path with
the same replica chooser. The decision depends only on the agreed value, so ranks never disagree. Prefill
batches are usually far above 64 rows and therefore keep the existing path, whose cost is proportional to
real assignments. Decode batches (up to the engine's max batch per rank) use fixedcap. The number of
fallback calls is counted in `EPMoE.fc_fallbacks`.

## Correctness argument

* Every assignment (t, j) of a source is written exactly once, into row (dst(t, j), t) at column j, because
  j is unique per token and dst is a single rank. No two assignments share a cell, so the scatter has no
  write conflicts and no assignment is lost. Rows per (source, destination) pair are at most T <= C.
* The destination computes exactly the (row, slot) pairs named in the metadata and weights each by its
  gate. Replicas hold identical weights, so which copy runs an expert does not change its output.
* The source sums, for each token, one partial per destination; partials from destinations that hold none
  of its experts are exactly zero. The result is the same gate-weighted sum of the same expert outputs as
  in the default path; only the grouping of the fp32 sum differs (per destination first, then over
  destinations in rank order, instead of in top-k order).
* Padding rows (t >= T) and masked tokens (`ctx.valid`) have no slots, their hidden state is zeroed before
  sending, and their outputs are exactly zero, as in the default path.

Numerics: expert outputs are computed in the model dtype and weighted in fp32, as before. The default
`combine_dtype="float32"` returns fp32 partials (twice the return bytes of bf16); `"model"` returns them in
the model dtype, which adds one rounding per partial.

## Tests and tolerances

`tests/test_engine_fixedcap.py` (CPU, gloo, 1, 2 and 4 processes; workers in `expertflow/testing_fc.py`):

* every count-free policy, top-k 2 and 4, two placements (one with an expert on every rank, that is more
  than two replicas), uneven batches including empty ranks, T = 1 everywhere, all ranks empty: against a
  float64 dense reference with rtol = atol = 1e-4 (the tolerance of the existing EP tests), against the
  existing EP path with max abs difference <= 1e-5 (fp32 summation grouping only), and across replica
  policies with the same bound;
* loop-provided capacity (exact and pow2), the caller error when `fc_rows` is too small, fallback above
  `max_tokens` with the same chooser, padding masks with NaN in padded rows (valid rows unaffected, padded
  rows exactly zero), count accumulation ignoring padding;
* decisions: `whole_uniform` tables identical on every rank; each destination's per-slot receive counts
  equal what all senders addressed to it (checked from gathered routes); every assignment goes to a rank
  holding its expert;
* placement changes: stage + commit rebuilds the lookup table for the new placement; a stale chooser is
  rebuilt before use; outputs unchanged;
* policy switching between `ep` and `fixedcap`, rejection of count-based policies;
* the `fold` compute variant with the same tolerances, including after a migration commit (its cached weight
  copy is rebuilt);
* bfloat16: fixedcap (dense and fold) against the default bf16 path within 4 bf16 ulps of the output scale,
  for both combine dtypes;
* the public `Engine` with two processes produces exactly the tokens of the unmodified Hugging Face model
  for `primary`, `lookup` and `whole_uniform` (including a configuration where prefill falls back and
  decode uses fixedcap), and after switching the dispatch policy at run time;
* the packing format round trip, and the V3 plan generator.

GPU: `expertflow/v3/fc_gpu.py` (run by `slurm/v3/fc-gpu-smoke.sbatch`) repeats the equivalence check on NCCL
in fp32 and bf16 next to the bf16 batch-composition noise floor of the default path, captures decode MoE
layers in a CUDA graph and compares replay with eager execution, and microbenchmarks one decode layer.

## How to enable

Public API:

```python
from expertflow import Engine
engine = Engine.from_pretrained("Qwen/Qwen3-30B-A3B-Instruct-2507", dispatch="lookup", extra_slots=16,
                                placement="prefix", expert_load=counts,
                                execution="fixedcap", fixedcap_max_tokens=64, fixedcap_compute="dense")
```

or `MoEConfig(execution="fixedcap", dispatch="primary")` in an `EngineConfig`. Requesting it emits an
`ExperimentalFeatureWarning`.

Runner arms (`expertflow/runner.py`):

```json
{"name": "B16-fc-lookup", "placement": "prefix", "extra": 16, "policy": "lookup",
 "exec": "fixedcap", "fixedcap": {"max_tokens": 64, "compute": "dense"}}
```

Arms without `exec` run the default path. Options (`expertflow.fixedcap.FixedCapConfig`): `max_tokens`,
`round` (`exact`, `pow2`), `compute` (`dense`, `fold`, `grouped`), `combine_dtype` (`float32`, `model`), `stats`
(per-call load statistics, copied to the host without a sync), `phases` (lookup table phases), `graph` (per-layer
CUDA graph replay, below).

Plans for the matched comparison: `python -m expertflow.v3.plans_fc write --out-dir plans/v3fc`.

## CUDA graphs

The layer body has static shapes for a given capacity, no host synchronization and no data-dependent Python
control flow, so it can be captured.

* `graph=True` (public: `fixedcap_graph=True`, which also selects power-of-two capacities): each layer captures
  its call once per capacity C, with the rows, the validity mask and the step counter as static inputs, and
  afterwards replays it (one graph launch instead of about fifty kernel launches per layer). All layers and
  capacities share one graph memory pool. Statistics stay on (copied out after each replay). Graphs are not
  used while profiling, recording routes or accumulating expert counts; these switches are identical on
  every rank, and so is C, so ranks always capture together (capture runs the collectives). A placement or
  policy change leads to a recapture (after a device synchronize, so no replay is still running).
* External capture of several layers (as `expertflow/v3/fc_gpu.py` does for its checks): set `ctx.fc_rows`,
  `stats=False`, and put a device step counter in `ctx.fc_step`, updated in place before each replay. Capturing a whole decode step of the
Hugging Face model is not done: its dynamic KV cache grows every step, which needs a static cache first.

## Limitations

* Communication is padded: every (source, destination) pair carries C rows whether or not the token uses
  that destination. With top-8 over 8 ranks about two thirds of the rows are used on uniform routing.
* `compute="dense"` computes every local slot for every received row: it is meant for decode, where
  weight reads dominate. Its FLOPs grow with R x C x S; prefill-sized batches use the default path.
* fp32 partials double the combine bytes relative to bf16; `combine_dtype="model"` halves them at the cost of
  one extra rounding.
* The per-call statistics (`recv`, `sent_remote`, `slot_counts`) are computed on the device and copied
  without a sync; they cost a few small kernels per layer (`stats=False` removes them). The public engine's
  `dispatch_bytes` and `combine_bytes` estimates still count assignments, not the padded fixed buffers.
* No speedup is claimed here. Whether fixedcap is faster end to end is measured by the plans in
  `expertflow/v3/plans_fc.py`; see the results once they exist.
