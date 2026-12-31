# ExpertFlow

ExpertFlow is an expert-parallel inference engine for mixture-of-experts (MoE) language models. It studies one question:
when some experts get much busier than others, does sending work to an identical copy (a replica) of a busy expert on a
quieter GPU make serving faster? A second, slower mechanism moves expert copies only when a cost model predicts that the
time saved will pay back the time spent copying weights.

Status: experiments are running. The development stage and the Mixtral cross-check are complete; the sealed final
evaluation is in progress. Results are added under `results/summary/` as they are verified.

## What is in this repository

| Path | Contents |
|---|---|
| `expertflow/placement.py` | Expert placements: uniform, prefix-fit greedy replication, EPLB-style, peak-only; exact min-max load by flow |
| `expertflow/dispatch.py` | Replica dispatch policies: primary, hash, round robin, local, exact greedy, GPU water-fill |
| `expertflow/ep.py` | Distributed MoE layer: router, dispatch, all-to-all, expert compute, combine; two-phase weight migration |
| `expertflow/engine.py` | Lockstep serving engine with open-loop arrivals |
| `expertflow/controller.py` | Cost model and placement controller (move only if predicted saving beats migration cost) |
| `expertflow/runner.py` | Executes plan blocks on a GPU allocation and saves one result file per block |
| `expertflow/select.py` | Paired statistics and the automatic development freeze |
| `expertflow/campaign.py` | Splits a plan into short parallel Slurm jobs that respect scheduler limits |
| `expertflow/report.py` | Summaries, gate input tables and quality merging |
| `lab/gate.py` | Paired stratified bootstrap gate (unchanged from the research kit) |
| `plans/` | Content-addressed experiment plans and job shards |
| `slurm/` | Batch scripts |
| `tests/` | Unit, distributed (gloo) and model-equivalence tests |
| `expertflow/site_data.py` | Builds the website from `results/summary` (charts, replay, downloads; no raw files or host names) |
| `site/` | Website source (pages, styles, scripts, vendored KaTeX) and browser QA in `site/qa/` |

## Models and hardware

- Primary model: `Qwen/Qwen3-30B-A3B-Instruct-2507` (128 experts, top 8), revision `0d7cf23991f4`, bf16.
- Cross-architecture check: `mistralai/Mixtral-8x7B-Instruct-v0.1` (8 experts, top 2), revision `602298b38fe3`, bf16.
- Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, used as MIG 2g.48gb slices (half a card each, 48 GB).
  Qwen runs on 8 slices, Mixtral on 4. Slices do not support peer-to-peer transfers, so cross-GPU traffic goes through
  host shared memory. Results here describe this setup only.

## How it works

1. Each layer's router picks experts for every token (8 of 128 for Qwen).
2. Each expert has a primary copy; a fixed budget of extra slots holds replicas of busy experts.
3. Per token, a dispatch policy picks which copy does the work. The logical expert choice never changes, so outputs
   should change only at the level of bf16 numerical noise.
4. Occasionally, the controller compares predicted savings with the measured cost of copying weights, and moves copies
   only when the move pays for itself within a measured horizon.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
python -m pytest tests/                  # unit, distributed and equivalence tests (CPU)
python -m expertflow.cli prepare         # pinned public datasets, hash splits
python -m expertflow.cli plan            # writes content-addressed plans
python -m expertflow.cli submit          # Slurm: sharded campaigns (needs ops/remote.json for your cluster)
python -m expertflow.cli status
python -m expertflow.cli collect && python -m expertflow.cli summarize
```

Cluster settings live in `ops/remote.json`, which is not committed.

## Website

The project website is built from the committed result summaries and deployed to GitHub Pages by
`.github/workflows/pages.yml` on pushes to `main`. To build and check it locally (no GPU, no model):

```bash
pip install numpy matplotlib pytest
python -m expertflow.site_data            # writes site/data, site/assets/figures and site/dist
python -m pytest -q tests/test_site_data.py
cd site && npm ci && npx playwright install chromium && node qa/qa.mjs   # browser QA at /ExpertFlow/
node qa/serve.mjs                          # preview at http://localhost:4173/ExpertFlow/
```

## Limitations

- One hardware configuration (MIG slices without peer-to-peer). Faster interconnects may change the balance between
  dispatch overhead and load imbalance.
- HumanEval is not run: executing generated code needs an authorized sandbox.
- Per-run energy is not attributable on MIG slices and is reported as unavailable.
