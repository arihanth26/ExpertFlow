# Supported models

## Checkpoints used in the research campaign

These checkpoints were loaded and run end to end at the pinned revisions below. "Verified" here means they load,
serve and were measured; read the numerical equivalence status before relying on outputs.

| Model | Revision | Experts | Active per token | Ranks used |
|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | `0d7cf23991f4` | 128 per layer, 48 MoE layers | top 8 | 8 (MIG 2g.48gb) |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | `602298b38fe3` | 8 per layer, 32 MoE layers | top 2 | 4 (MIG 2g.48gb) |

### Numerical equivalence status

The predeclared rule compares each path with the bf16 noise floor (the same model run with batch size 1 versus
batched) using top-1 flips and mean KL divergence of next-token distributions.

| Comparison | Qwen3-30B-A3B | Mixtral-8x7B |
|---|---|---|
| Replica dispatch policies (hash, round robin, local, water-fill, greedy) vs the expert-parallel primary path | Within the noise floor | Within the noise floor |
| Expert-parallel primary path vs stock Hugging Face model (CPU bf16 reference) | **Exceeds the bound**: 21 top-1 flips against a bound of 17.1 over 1014 positions (mean KL 0.0031, within its bound) | Not run (the stock reference was not computed for Mixtral) |

So replica dispatch does not change outputs beyond bf16 noise relative to ExpertFlow's own single-copy path. The
stock comparison failed in V1 because its CPU bf16 reference is itself about 27 flips away from float32 truth; the
layer-by-layer investigation found the expert-parallel model exact in float32 (0 flips, KL 6e-11) and as close to
float32 truth as stock bf16 in bfloat16 (docs/correctness.md, `results/v2/correctness/verdict.json`). Source for the
table: `results/summary/*/equivalence.json`. On CPU with tiny random checkpoints in float32, the
expert-parallel model matches stock Transformers logits within 2e-4 for 1 and 2 ranks (`tests/test_model.py`).

Both checkpoints are published under Apache-2.0 according to their model cards. ExpertFlow never redistributes model
weights; they are downloaded from the Hugging Face Hub by the user (see `expertflow/stage.py`, which verifies every
downloaded file against its SHA-256).

Other revisions of these models, and other checkpoints, are untested. Pin a revision when you run experiments.

## Supported architecture families

`expertflow/model.py` builds an expert-parallel model from a Hugging Face checkpoint for these `model_type` values:

| `model_type` | Checkpoint key layout | Notes |
|---|---|---|
| `qwen3_moe` | `model.layers.N.mlp.experts.E.{gate_proj,up_proj,down_proj}` | Verified (Qwen3-30B-A3B) |
| `mixtral` | `model.layers.N.block_sparse_moe.experts.E.{w1,w3,w2}` | Verified (Mixtral-8x7B) |
| `qwen2_moe` | same as `qwen3_moe` | Key layout is mapped, but Qwen2-MoE shared experts are not handled by the expert-parallel layer. Untested; do not use without adding shared-expert support and an equivalence test |

The checkpoint must be stored as per-expert `safetensors` tensors (the original layout). Expert weights are read
directly from the shards, so a rank never materializes experts it does not hold. Other MoE families (DeepSeek-style
shared experts, gpt-oss with MXFP4 weights, models that need `trust_remote_code`) are not supported.

### Semantics the engine preserves

- Router: softmax over all experts in fp32, top-k, renormalized when `norm_topk_prob` is set (always for Mixtral).
- Expert: `down(silu(gate(x)) * up(x))`.
- Combine: weighted sum over the top-k experts in router order, accumulated in fp32.

Replica dispatch changes only which identical copy of an expert computes a token, never which expert or which weights.
Outputs therefore differ from the single-copy path only by floating-point reordering effects; see the equivalence
records for measured agreement.

## Memory requirements

Every rank holds a full copy of the non-expert weights (embeddings, attention, norms, routers, output head) because
attention is data parallel, plus its share of the expert slots, plus the KV cache for its own requests.

Rough bf16 weight sizes (estimates from the model configurations, not measurements):

| Model | Total weights | Non-expert weights per rank | Expert weights per rank, no replicas |
|---|---|---|---|
| Qwen3-30B-A3B | about 61 GB | about 3 GB | about 58 GB / R (about 7.3 GB at R = 8) |
| Mixtral-8x7B | about 93 GB | about 3.2 GB | about 90 GB / R (about 22.5 GB at R = 4) |

Each extra replica slot per layer adds one expert per layer to the rank that holds it (Qwen: about 9.4 MB per expert
per layer; Mixtral: about 352 MB per expert per layer). Weight migration stages the new weights in separate buffers
before switching, so leave headroom for one layer's migrated slots.

Measured peak memory per rank in the research campaign (MIG 2g.48gb, from `results/summary/*/sets.csv`, column
`peak_mem_gb`):

| Model | Ranks | Peak memory per rank |
|---|---|---|
| Qwen3-30B-A3B | 8 | 11.7 to 14.0 GB |
| Mixtral-8x7B | 4 | 26.6 to 38.8 GB |

These peaks depend on batch size, sequence lengths and the replica budget of each run. Only the rank counts in the
table were tried; smaller rank counts need correspondingly more memory per rank.

## Tiny test checkpoints

`expertflow.model.make_tiny_checkpoint(out_dir, model_type="qwen3_moe" | "mixtral")` writes a small random checkpoint
in the original per-expert layout. The tests and the CPU quick start use it; no download is needed.
