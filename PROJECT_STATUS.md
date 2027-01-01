# ExpertFlow project status

Updated 2027-01-01 00:05 US Eastern (10:35 India). Integration branch for V3: `v3` (worktree wt-v3).

## Areas

| Area | Branch | State |
|---|---|---|
| V1 sealed campaign | expertflow-v3 | Complete and frozen. Gate `reject_invalid` (original equivalence check failed). Challenger about 8 percent slower descriptively. Sealed quality non-inferior on MMLU, HellaSwag, GSM8K, WikiText-2. |
| Correctness diagnostic | v2 | Complete: outcome M2 (V1 bf16 reference inadequate; EP exact in float32: 0 flips, KL 5.8e-11; bf16 EP 17 flips vs stock bf16 27). `results/v2/correctness/verdict.json`. |
| V2 dispatch study | v2, v3 | Wave A complete (kernels exact, equivalence at noise floor, cost fit measured). Wave B 13/14 done, B-screen-4 rerunning; B-expand, freeze, fresh pool and V2-C chained as Slurm jobs. Dev artifacts in `results/v2/dev`. |
| V3 handoff (CPU research) | v3 | Patches 01 to 05 reviewed and applied one commit each; check.sh reproduced (one float last-digit difference in bounds.csv, integer columns identical); see docs/V3_HANDOFF_INTEGRATION.md. |
| V3 engine: synchronization-free fixed-capacity execution, count-free replica choice | v3-engine | In progress (agent). Motivated by the V2 decode profile: about 65 percent of a MoE layer is communication, count exchange is mostly waiting plus a host sync. |
| External baselines (vLLM 0.35 installed; SGLang feasibility) | v3-baseline | In progress (agent). |
| Website with interactive visualization from recorded traces | v3-site3 | In progress (agent). Sealed V1 shown as completed and rejected; later diagnostic shown separately. |
| Paper draft (LaTeX, verified references) | v3-paper | In progress (agent). |
| Public API, server, CLI, packaging, CI | v3 | Implemented. Python support corrected to 3.11 and 3.12 (transformers>=5.25 requires 3.11). GPU validation job queued. |

## Verification on PACE CPU (v3 at cff6048, handoff applied)

pytest 269 passed, 12 skipped (GPU-only, opt-in packaging, optional native extension); packaging 5 passed; site data
13 passed; ruff clean on the committed tree; handoff unit tests 31 passed; replay screen CSVs byte-identical to the
handoff evidence; native predictor parity 2,848 predictions and 305,408 destinations exact.

## Hardware

V1 and V2 so far: RTX PRO 6000 Blackwell Server Edition, MIG 2g.48gb slices (two per card), 8 slices per job, no
peer-to-peer between slices, NCCL 2.30.7. Full-GPU (H100/H200) runs are planned for V3; they are rarely free as 8-GPU
nodes.

## Release blockers

- PyPI name (`expertflow` is taken), license of lab/gate.py, Pages deployment: user decisions, not yet authorized.
- Public main CI currently fails (Python 3.10 install, one diagnostics test, website check); fixed on v3, not pushed.
