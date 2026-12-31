# ExpertFlow project status

Updated 2026-12-31 11:40 US Eastern (22:10 India). Release target: v0.1.0 by 2027-01-04 23:59 India (13:29 Eastern).

## Areas

| Area | Branch | State |
|---|---|---|
| A. V1 sealed campaign | expertflow-v3 | Mixtral complete. Qwen final: 36 of 38 blocks, last job f2-08 running since 11:27 Eastern. |
| B. V2 dispatch, kernels, profiling | v2-dispatch (merged) | Implemented, CPU tested; 17 GPU jobs queued (A0, A1, A2, 14 x B). |
| C. Correctness diagnostics | v2-diag (merged) | Implemented, rules predeclared; Phase 1 (CPU) and Phase 2 (GPU) queued. |
| D. Public API, runtime, CLI, examples | v2-sdk (merged) | Implemented, CPU tested; GPU path not yet run. |
| E. Server (OpenAI API subset) | v2-server (merged) | Implemented, tested with the fake engine and the real Engine on the tiny model. |
| G. Website | site (merged) | Built; 91 browser checks passed; waits for corrected V1 summaries; deployment not authorized. |
| H, I. CI, packaging, docs, OSS files | v2-oss (merged) | Done; wheel and sdist build and install in a fresh environment. |
| J. Benchmarking and metrics | v2-server (merged) | Implemented; GPU serving benchmark script not yet run. |

Integration branch v2 (worktree wt-int): 239 passed, 10 skipped on PACE CPU; packaging 5 passed; ruff clean.

Reporting fix (gate pending/incomplete status, flag sanitization, no silent pair dropping) is committed with 18 regression
tests (abfbbf9); 32 tests pass on PACE CPU. Corrected summaries are regenerated after the V1 final wave ends.

## Hardware actually used (V1)

RTX PRO 6000 Blackwell Server Edition nodes in ice-bw-gpu: each 96 GB card is split into two MIG 2g.48gb slices; a job's
"GPU" is one slice. Ranks on slices of the same card need NCCL_MULTI_RANK_GPU_ENABLE=1. No peer-to-peer between slices.
Energy is not attributable on MIG and is reported as unavailable.

## Cluster capacity right now (10:40 Eastern)

All H100, H200, A100, L40S and A40 GPUs are allocated; 6 of 8 Blackwell nodes are in maintenance. V2 GPU jobs are
submitted as soon as their scripts pass CPU tests, on whichever full-GPU type can start first; V1 keeps priority on
Blackwell slices.

## Known issues

- Qwen EP vs stock HF (CPU bf16 reference): 21 non-tie flips against a bound of 17.08, so V1 equivalence is reported
  as failed until the layer-wise investigation concludes. Thresholds are not relaxed.
- HellaSwag V1 final covers 7685 of 8035 rows (duplicate upstream ids); fixed for V2. See docs/FAILURES.md.
- Frozen-arm label says "D32-round_robin" while the frozen candidate uses 16 extra slots (label only).

## Commands

- Status: `python -m expertflow.cli status` (writes ops/STATUS-JOBS.md)
- Resume unfinished blocks: `python -m expertflow.cli resume`
- Collect and summarize: `python -m expertflow.cli collect && python -m expertflow.cli summarize`
