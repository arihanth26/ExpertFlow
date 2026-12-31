# Limitations

ExpertFlow is research software at version 0.1. This page lists what it does not do, what has not been shown, and
where the evidence is thin. It is updated as results arrive; the authoritative numbers are in `results/summary/`.

## Status of the research findings

- **No policy qualified.** In the development stage, no replica dispatch policy, placement policy or placement
  controller met the predeclared qualification rules on the tested hardware. The frozen configuration is therefore the
  static baseline (uniform placement, primary dispatch). The sealed evaluation runs a labeled diagnostic challenger
  (round-robin replica dispatch) against it.
- **Less load imbalance did not mean faster serving.** On the tested hardware, GPU water-fill dispatch reduced MoE load
  imbalance by about 2 to 19 percent in the development stage, but end-to-end serving was about 2 times slower than
  the baseline. Dispatch and the extra all-to-all traffic cost more than the balance saved on this configuration.
- **The sealed evaluation was rejected as invalid.** The predeclared gate rejects any comparison whose correctness
  flag fails, and the full-model equivalence check failed (below), so the sealed Qwen3-30B-A3B comparison has no
  qualifying or non-qualifying verdict, only `reject_invalid`. The timing data is published descriptively: the
  round-robin challenger was about 8 percent slower than the static baseline.
- **Numerical equivalence with the reference is not established for the full model.** Replica dispatch policies agree
  with ExpertFlow's own single-copy path within the bf16 noise floor for both models. But for Qwen3-30B-A3B the
  expert-parallel model versus the stock Hugging Face model (CPU bf16 reference) exceeded the predeclared top-1 flip
  bound (21 flips against a bound of 17.1 over 1014 positions; mean KL within its bound). For Mixtral the stock
  comparison was not run. See [models.md](models.md). This is under investigation.
- **Quality results are partial.** Final-split quality has HellaSwag (non-inferior within the predeclared margin);
  MMLU, GSM8K and WikiText-2 final results are not yet available. HumanEval is not run because executing generated code
  needs an authorized sandbox.

ExpertFlow therefore makes no claim of faster inference. It is a platform for measuring when replica dispatch and
placement help, with the measurement and statistics tooling to answer that honestly.

## Hardware coverage

- One GPU configuration: NVIDIA RTX PRO 6000 Blackwell cards split into MIG 2g.48gb slices, single node. Slices have
  no peer-to-peer path, so all-to-all traffic goes through host memory. Faster interconnects (NVLink, PCIe
  peer-to-peer) change the balance between dispatch overhead and load imbalance, and may change the conclusions.
- No multi-node measurements.
- No measurements on full GPUs, AMD or other accelerators. See [hardware.md](hardware.md).
- Energy per run is not attributable on MIG slices and is reported as unavailable.

## Engine scope

- **Model families:** Qwen3-MoE and Mixtral checkpoints in the original per-expert `safetensors` layout. No shared
  experts (DeepSeek-style), no quantized or fused expert formats, no models that need remote code.
- **Two serving loops.** The research engine (`expertflow/engine.py`), which produced every published measurement,
  uses static batching per rank and greedy decoding with fixed output lengths, so that every compared arm gets
  identical work. The public API runtime (`expertflow/runtime/`, used by `expertflow.Engine`, the CLI and the server)
  admits requests dynamically and supports sampling; it has been tested on CPU but has not been benchmarked on GPUs,
  so the research results do not describe it. See [api.md](api.md).
- **Attention:** data parallel only. Tensor parallelism and pipeline parallelism are not implemented; every rank must
  fit the full non-expert weights.
- **Kernels:** expert compute uses PyTorch operations per slot. There are no fused dispatch or grouped-GEMM kernels yet.
- **Topology:** placement and dispatch are aware of ranks, not of nodes or link bandwidths.
- **Dispatch information:** global water-fill needs one small all-gather of expert counts per layer; the `greedy`
  reference policy adds a host round trip per layer and is not meant for serving.

## Operational

- Not production ready. No authentication beyond an API key, no multi-tenant isolation, no request quotas. See
  [SECURITY.md](../SECURITY.md).
- The research pipeline (`ef`) assumes a source checkout, a Slurm cluster reachable over SSH, and edits to the
  `#SBATCH` account and QOS lines for your site.
- The container recipe has not been built or run by the maintainers yet; see [container.md](container.md).
- The package is not on PyPI, and the name `expertflow` there belongs to another project.
