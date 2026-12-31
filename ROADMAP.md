# Roadmap

This roadmap describes intent, not commitments. Items move only when there is evidence (tests or measurements) that
they work. Dates are targets.

## 0.1.0: first research release (target 2027-01-04)

- [x] Expert-parallel MoE layer with data-parallel attention, replica dispatch and two-phase weight migration
- [x] Qwen3-MoE and Mixtral checkpoint loading with per-rank expert sharding from safetensors
- [x] CPU reference, distributed (gloo) and model-equivalence tests against stock Hugging Face models
- [x] Research pipeline: pinned data, content-addressed plans, sharded Slurm campaigns, paired statistics, predeclared gate
- [x] Development-stage results on one hardware configuration (MIG slices), Mixtral cross-check
- [ ] Sealed evaluation completed and reported, whatever the outcome
- [ ] Public Python API (`expertflow.api`) implementing `EngineProtocol`
- [ ] `expertflow` CLI (`version`, `generate`, `serve`, `bench`)
- [ ] OpenAI-compatible HTTP server with streaming
- [ ] Benchmark tooling with machine-readable output
- [ ] Packaging, CI, container recipe, documentation and website

## 0.2: broader evidence

- Measurements on full GPUs with peer-to-peer interconnects (NVLink, PCIe P2P), where dispatch overhead and load
  imbalance trade off differently than on MIG slices
- Multi-node expert parallelism measurements
- Fused dispatch and combine kernels, so the dispatch decision does not add host synchronization or extra launches
- Continuous batching in the serving engine (the research engine uses static batching for matched comparisons)
- Further MoE families (for example DeepSeek-style shared experts, gpt-oss) after license and implementation review

## Later

- Integration with existing serving frameworks as a dispatch and placement plug-in instead of a separate engine
- Online placement control validated on long-running traces
- Energy measurement on hardware where per-device energy is attributable

## Out of scope for now

- Production deployment guarantees, multi-tenant isolation and authentication beyond an API key
- Training or fine-tuning
- Quantized expert formats

Suggestions are welcome as GitHub issues. Please include the workload and hardware that motivate them.
