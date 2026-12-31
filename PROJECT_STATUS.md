# ExpertFlow project status

Updated 2026-12-31 10:50 US Eastern (21:20 India). Release target: v0.1.0 by 2027-01-04 23:59 India (13:29 Eastern).

## Areas

| Area | Owner (branch) | State |
|---|---|---|
| A. V1 sealed campaign | coordinator (expertflow-v3) | Mixtral complete. Qwen final wave: 24 of 38 blocks done, f2-05 running, f2-06..08 waiting for Blackwell slices. |
| B. V2 GPU work (profiling, policies, kernels) | v2-dispatch | Instrumentation, policies, Triton kernels and job specs in progress (no GPU jobs yet). |
| C. Correctness (Qwen stock comparison: 21 flips vs bound 17.08) | v2-diag | Layer-wise diagnostics and predeclared decision rules in progress; CPU fp32 reference job next. |
| D. Public Python API, runtime, public CLI, examples | v2-sdk | In progress. |
| E. OpenAI-compatible server (subset), metrics, benchmark CLI | v2-server | In progress. |
| F. Kernels and runtime | v2-dispatch, v2-sdk | In progress. |
| G. Website | site | In progress (Pages build prepared locally; deployment not authorized). |
| H. CI/CD | v2-oss (site workflows on site) | In progress. |
| I. Docs, licensing, packaging, audit | v2-oss | In progress. |
| J. Observability and benchmarking | v2-server | In progress. |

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
