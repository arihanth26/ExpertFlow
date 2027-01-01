# ExpertFlow paper draft

Working title: *ExpertFlow: Communication-Aware Adaptive Expert Scheduling for Distributed
Mixture-of-Experts Inference*. Draft only: not submitted anywhere and not to be posted without the
maintainers' explicit authorization.

## Layout

| Path | Contents |
|---|---|
| `main.tex` | Preamble, macros (`\pending{...}` draws a visible box, `\devnote` marks single-run development numbers), section includes |
| `sections/*.tex` | One file per section, in reading order as listed in `main.tex` |
| `references.bib` | Bibliography; every entry has a `% verified: <url>` line naming the page it was checked against |
| `scripts/paper_numbers.py` | Recomputes every derived number in the draft from committed result files |
| `data/numbers.json` | Output of `paper_numbers.py` at the commit that added it |
| `data/replay/` | `bounds.csv` and `screen.csv` regenerated from `site/data/replay/*.json` with `expertflow.dispatch_audit` and `expertflow.replay_screen` |

## Build

Needs a TeX distribution with `pdflatex`, `bibtex`, and the packages `pgfplots`, `tikz`, `natbib`,
`booktabs`, `multirow`, `enumitem`, `url`, `hyperref`, `xcolor`, `lmodern`.

```bash
cd paper
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
# alternatively: tectonic main.tex
```

Build outputs (including the PDF) are ignored by `paper/.gitignore` and must not be committed.
Last build (commit recorded in the log, 2027-01-01): Tectonic 0.15.0 on a cluster CPU node; 17 pages;
no undefined references or citations and no overfull boxes. BibTeX warns about an empty year for two
software entries (EPLB, MIG user guide), which have no publication year. Tectonic reports a spurious
"rerun seems needed" message caused by its bbl consistency check; the final log has no rerun request.

Recompute the numbers (CPU only, no GPU, from the repository root):

```bash
python paper/scripts/paper_numbers.py --out paper/data/numbers.json
```

## Rules for editing

- Every number must come from a committed file; name the file in the table caption or the
  appendix table.
- Single-run development numbers carry `\devnote` and are never described as a decision.
- CPU replay counts, modeled costs and microbenchmarks are never described as end-to-end speedups.
- A measurement that does not exist yet goes in a `\pending{...}` box that names the artifact it
  needs.
- Style: no em dashes; plain, precise wording; no host names, user names or cluster paths.

## Section status

| Section | Status |
|---|---|
| Abstract, Introduction | Drafted; update the V2 sentence when V2-C is decided |
| Background and related work | Drafted; 46 verified references |
| Problem formulation | Complete (cost model, exact bounds with proof) |
| System architecture, Scheduling algorithms, Implementation | Complete for V1, V2 and V3 count-free choices; V3 fixed-capacity path is design only |
| Experimental methodology | Complete |
| Results: hardware | Complete for MIG; full-GPU generalization pending |
| Results: V1 development, sealed, correctness, Mixtral | Complete from committed summaries; sealed load sweep (stage L) not yet analysed |
| Results: V2 development | Profile, cost fit, microbenchmark, screening and equivalence reported as development data; freeze and V2-C pending |
| Results: CPU replay | Complete (replay counts, not timing) |
| Results: external baselines | Pending |
| Ablations | Design table; results pending |
| Statistical analysis, Negative findings, Limitations, Future work | Drafted |
| Reproducibility appendix | Complete for existing artifacts |

## Pending measurements

| Pending item | Artifact it needs |
|---|---|
| Full-GPU hardware generalization (H100 or H200 with NVLink) | A V2 run directory for that GPU type: A0 probe, calibration, equivalence, screening blocks, committed under `results/v2/` |
| V2 Wave B expansion and remaining screening block | `results/v2/dev/blocks/v2b-expand-*.json` and the shift/drift screening block |
| V2 freeze | `frozen_v2.json` (draft and final) with the pool manifest hash |
| V2-C held-out evaluation | V2-C run blocks, equivalence on the fresh pool, and the `plans_v2c analyze` output |
| V2 cost-model fit quality | Fit statistics (residuals, R2) next to `results/v2/dev/calib/cost_v2.json` |
| Ablation repeats and adaptive gate counts | Expansion-seed blocks per ablation pair; gate open/closed counts under measured costs |
| V3 synchronization-free fixed-capacity path | Implementation, exact-equivalence tests, overflow rate, phase profile on V2 hardware |
| GPU timing of local-first lookup and whole-expert maps | Screening blocks with these arms on the V2 hardware; replay on fresh 48-layer traces |
| Mixtral on V2 | A Mixtral V2 run directory (calibration, fp32 equivalence, screening) |
| External baselines (vLLM, SGLang) | Benchmark JSON/CSV from `expertflow.bench http` against each server on the same hardware and workloads |
| Sealed V1 load sweep (stage L) | Already in `results/summary/qwen-*/sets.csv`; needs analysis only |
