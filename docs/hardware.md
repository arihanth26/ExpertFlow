# Hardware support

This page lists what has actually been run. Anything not listed as tested is untested: it may work, but there is no
evidence either way. Performance results apply only to the configuration they were measured on.

## Tested configurations

| Hardware | Configuration | Models | What was run | Status |
|---|---|---|---|---|
| NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) | MIG 2g.48gb slices (half a card, 48 GB each), 8 slices, one rank per slice, single node | Qwen/Qwen3-30B-A3B-Instruct-2507 | Equivalence, calibration, development stage, quality benchmarks, sealed evaluation (in progress) | Tested |
| Same | MIG 2g.48gb slices, 4 slices, single node | mistralai/Mixtral-8x7B-Instruct-v0.1 | Equivalence, calibration, cross-architecture serving comparison | Tested |
| x86-64 CPU (Linux) | gloo backend, 1, 2 and 4 processes | Tiny random Qwen3-MoE and Mixtral checkpoints | Unit tests, distributed layer equivalence, model equivalence, full pipeline smoke test | Tested |
| Apple silicon CPU (macOS) | gloo backend | Tiny checkpoints | Unit tests | Tested for unit tests; see the gloo note in [troubleshooting](troubleshooting.md) |

Software used for the GPU campaign: Python 3.11, PyTorch 2.14, Transformers 5.25.1, NCCL as bundled with PyTorch, Slurm.

### Properties of the tested GPU setup

- MIG slices do not support peer-to-peer transfers. Cross-rank all-to-all traffic goes through host shared memory, so
  communication is slower than on full GPUs connected by NVLink or PCIe peer-to-peer.
- Ranks on two slices of the same physical card need `NCCL_MULTI_RANK_GPU_ENABLE=1` (set automatically by the runner
  when it detects MIG devices).
- Per-process energy cannot be attributed on MIG slices (NVML power is per physical card), so energy is reported as
  unavailable for these runs.
- All measurements are single node. No multi-node expert parallelism has been measured.

## Untested

| Hardware or setup | Status |
|---|---|
| Full (non-MIG) GPUs of any type, including H100, H200, A100, L40S and full RTX PRO 6000 cards | Untested |
| NVLink or PCIe peer-to-peer interconnects | Untested |
| Multi-node runs (InfiniBand, RoCE, Ethernet) | Untested |
| AMD GPUs (ROCm), Intel GPUs, Apple GPUs (MPS) | Untested; the engine uses CUDA or CPU devices only |
| Windows | Untested |
| Consumer GPUs with less than 48 GB per rank | Untested; check the memory estimates in [models.md](models.md) |

The code paths are generic PyTorch distributed code (NCCL on CUDA, gloo on CPU), so other NVIDIA configurations are
expected to run, but their correctness has not been verified on real hardware and their performance is unknown.
Because the tested setup has no peer-to-peer links, conclusions about dispatch overhead versus load balance may not
carry over to faster interconnects.

## Reporting a new configuration

If you run ExpertFlow on other hardware, please open an issue with the output of `ef doctor --local-only`,
`nvidia-smi topo -m`, the test results (`python -m pytest -m "not gpu"` and, if available, `-m gpu`), and any
benchmark summaries. See [CONTRIBUTING.md](../CONTRIBUTING.md).
