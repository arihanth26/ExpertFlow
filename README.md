# ExpertFlow

**An Open-Source Distributed Inference Engine for Mixture-of-Experts Language Models**

[![CI](https://github.com/arihanth26/ExpertFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/arihanth26/ExpertFlow/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11 to 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)

ExpertFlow is a distributed MoE inference engine supporting topology-aware expert placement, replica-aware token
dispatch, adaptive load balancing and reproducible inference benchmarking.

It runs Mixture-of-Experts models such as Qwen3-30B-A3B and Mixtral-8x7B across several GPUs with data-parallel
attention and expert-parallel MoE layers, and it asks a measurable question: when some experts are much busier than
others, does sending tokens to identical copies (replicas) of busy experts on quieter GPUs make serving faster, and
when is it worth moving expert weights to rebalance? The engine comes with the experiment pipeline, predeclared
statistics and results needed to answer that honestly.

> **Status: research release candidate (0.1.0rc1).** Not production ready. On the one hardware configuration tested so
> far, no load-balancing policy made serving faster (see [Research findings](#research-findings)). The safe defaults
> (`primary` dispatch, `uniform` placement) are what the engine uses unless you opt into an experimental policy.

## Key features

- **Expert-parallel MoE execution.** Each rank holds the full non-expert weights and a set of expert slots; tokens move
  between ranks with all-to-all collectives (NCCL on GPUs, gloo on CPU). Expert weights are read straight from the
  `safetensors` shards, so no rank materializes experts it does not hold.
- **Replica-aware token dispatch.** Six policies choose which copy of an expert processes each token: `primary`,
  `hash`, `round_robin`, `local` (prefer a copy on the token's own rank), `greedy` (exact, host-side reference) and
  `waterfill` (on-device, no host synchronization). The logical expert and its weights never change, only where the
  computation runs.
- **Expert placement.** Uniform, load-fitted greedy replication, EPLB-style and peak-load placements, with exact
  min-max load computation for checking heuristics on small instances. Placement is rank-aware; node and link topology
  are not modeled yet.
- **Adaptive load balancing with a cost model.** A placement controller moves expert weights only when the predicted
  saving over a horizon exceeds the measured cost of moving them. Migration is two-phase (stage with checksums, then
  commit) with rollback on any rank failure.
- **Python API, CLI and OpenAI-compatible server** sharing one set of typed configuration objects
  (`expertflow/api_types.py`).
- **Reproducible benchmarking.** Pinned models and datasets, content-addressed experiment plans, matched workloads
  with open-loop arrivals, per-token latency metrics, paired bootstrap statistics, a sealed evaluation with a
  predeclared gate, and scheduler-aware sharding for Slurm clusters.
- **Correctness tests on CPU.** The distributed layer and full models are checked against dense and stock
  Transformers references with 1, 2 and 4 processes, no GPU needed.

## Quick start

Install from source (the `expertflow` name on PyPI belongs to an unrelated project, so `pip install expertflow` does
**not** install this one):

```bash
git clone https://github.com/arihanth26/ExpertFlow.git && cd ExpertFlow
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build, see docs/installation.md
pip install -e ".[server]"
expertflow version
```

### CPU: the built-in demo model

`expertflow/tiny-random-moe` is a tiny **random, untrained** Qwen3-MoE checkpoint generated locally (no download).
Its output text is meaningless; it exists to exercise the whole expert-parallel path on a laptop.

```python
from expertflow import Engine, GenerationConfig

with Engine.from_pretrained("expertflow/tiny-random-moe") as engine:
    out = engine.generate("Hello", GenerationConfig(max_new_tokens=16))
    print(out.text, out.usage)
```

### GPU: a real MoE model

```bash
expertflow doctor                    # Python, PyTorch, CUDA, GPUs, MIG and NCCL check
# 8 ranks, one per GPU (or MIG slice); weights are downloaded from the Hugging Face Hub
torchrun --nproc_per_node=8 -m expertflow generate --model Qwen/Qwen3-30B-A3B-Instruct-2507 "Explain MoE routing"
```

Multi-GPU launch options, MIG setup and memory requirements are in the [quick start](docs/quickstart.md),
[CLI reference](docs/cli.md), [server guide](docs/server.md), [hardware](docs/hardware.md) and
[models](docs/models.md) pages.

### Run the tests

```bash
pip install -e ".[dev]"
python -m pytest -m "not gpu"      # unit, model-equivalence and distributed (gloo) tests on CPU
```

## Documentation

| Topic | Page |
|---|---|
| Installation and extras | [docs/installation.md](docs/installation.md) |
| Quick start | [docs/quickstart.md](docs/quickstart.md) |
| Python API | [docs/api.md](docs/api.md) |
| Command line | [docs/cli.md](docs/cli.md) |
| OpenAI-compatible server | [docs/server.md](docs/server.md) |
| Benchmarking | [docs/benchmarking.md](docs/benchmarking.md) |
| External baselines (method) | [docs/baselines.md](docs/baselines.md) |
| Configuration and environment variables | [docs/configuration.md](docs/configuration.md) |
| Supported models and memory | [docs/models.md](docs/models.md) |
| Tested hardware | [docs/hardware.md](docs/hardware.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Containers (Docker, Apptainer) | [docs/container.md](docs/container.md) |
| Troubleshooting | [docs/troubleshooting.md](docs/troubleshooting.md) |
| Limitations | [docs/limitations.md](docs/limitations.md) |
| Defects and corrections log | [docs/FAILURES.md](docs/FAILURES.md) |

## Research findings

All measurements come from one configuration: NVIDIA RTX PRO 6000 Blackwell Server Edition cards split into MIG
2g.48gb slices (48 GB each), single node, 8 slices for Qwen3-30B-A3B-Instruct-2507 (128 experts, top 8, revision
`0d7cf23991f4`) and 4 slices for Mixtral-8x7B-Instruct-v0.1 (8 experts, top 2, revision `602298b38fe3`), bf16. MIG
slices generally have no peer-to-peer path (CUDA reported peer access for 1 of 28 slice pairs in the recorded topology), so cross-GPU traffic mostly goes through host memory. Results describe this setup
only.

- **Development stage (complete).** GPU water-fill dispatch reduced MoE load imbalance by about 2 to 19 percent, but
  end-to-end serving was about 2 times slower than the baseline: the dispatch work and extra traffic cost more than
  the better balance saved. No dispatch policy, placement policy or controller qualified under the predeclared rules,
  so the frozen configuration is the static baseline (uniform placement, primary dispatch).
- **Mixtral cross-check (complete).** Run on 4 slices with the same pipeline; summaries are in
  `results/summary/mixtral-*`.
- **Sealed evaluation (complete).** The held-out comparison for Qwen3-30B-A3B ran a labeled diagnostic challenger
  (round-robin replica dispatch) against the frozen baseline on 30 matched sets (fixed, stable and shift arrivals,
  10 each). The predeclared gate returned `reject_invalid`: by its rules, any comparison whose correctness flag fails
  is rejected before timing is considered, and the full-model equivalence check below failed. Descriptively, the
  challenger was slower in every class (geometric-mean time ratio about 1.08 overall), consistent with the development
  stage. Details in `results/summary/qwen-*/gate.json` and `pairs.csv`.
- **Numerical equivalence.** In float32 the expert-parallel model matches the stock Hugging Face model essentially
  exactly (0 top-1 flips, mean KL 6e-11 over 1014 positions, every layer within about 1e-6). In bfloat16 it is as
  close to float32 truth as the stock bfloat16 model is (17 against 27 flips). The V1 check failed (21 flips against
  a bound of 17.1) because it compared against a bfloat16 CPU reference whose own error exceeds that bound; V1 keeps
  its recorded failure with this explanation. Details in [docs/correctness.md](docs/correctness.md).
- **Quality (sealed split).** The challenger was non-inferior to the baseline on MMLU, HellaSwag, GSM8K and
  WikiText-2 within the predeclared margins. HumanEval is not run (it needs a code-execution sandbox).

Faster interconnects may change the trade-off between dispatch overhead and load imbalance; that has not been
measured. Result summaries, the rules used to judge them, and every correction are in `results/summary/`,
`expertflow/select.py`, `lab/gate.py` and [docs/FAILURES.md](docs/FAILURES.md).

## Reproducing the research campaign

The campaign pipeline needs a source checkout and a Slurm cluster:

```bash
pip install -e ".[dev]"
ef prepare        # pinned public datasets into data/prepared (not committed)
ef plan           # content-addressed plans in plans/
ef submit         # sharded Slurm campaigns (needs ops/remote.json for your cluster, not committed)
ef status
ef collect && ef summarize
```

See [docs/configuration.md](docs/configuration.md) for cluster settings and [docs/troubleshooting.md](docs/troubleshooting.md)
for scheduler limits and MIG setup.

## Repository layout

| Path | Contents |
|---|---|
| `expertflow/` | The package: engine core (`ep.py`, `dispatch.py`, `placement.py`, `controller.py`, `model.py`), public API and runtime, CLI, server, benchmark and research pipeline modules |
| `lab/gate.py` | The predeclared paired bootstrap gate, included unchanged from the research kit |
| `plans/` | Content-addressed experiment plans and job shards |
| `results/summary/` | Verified result summaries (raw records stay out of the repository) |
| `data/manifest.json` | Pinned dataset revisions, licenses and hashes (no dataset content) |
| `slurm/` | Batch scripts for the campaign |
| `tests/` | Unit, distributed, model-equivalence, reporting and packaging tests |
| `docs/` | Documentation |
| `expertflow/site_data.py` | Builds the website from `results/summary` (charts, replay, downloads; no raw files or host names) |
| `site/` | Website source (pages, styles, scripts, vendored KaTeX) and browser QA in `site/qa/` |

## Website

The project website is built from the committed result summaries. `.github/workflows/pages.yml` deploys it to
GitHub Pages when run manually from the Actions tab (it is not yet published). To build and check it locally
(no GPU, no model):

```bash
pip install -e ".[dev]" matplotlib
python -m expertflow.site_data            # writes site/data, site/assets/figures and site/dist
python -m pytest -q tests/test_site_data.py
cd site && npm ci && npx playwright install chromium && node qa/qa.mjs   # browser QA at /ExpertFlow/
node qa/serve.mjs                          # preview at http://localhost:4173/ExpertFlow/
```

## Contributing

Contributions are welcome, especially measurements on hardware other than the tested configuration. Read
[CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as
described in [SECURITY.md](SECURITY.md). Planned work is in [ROADMAP.md](ROADMAP.md) and changes are recorded in
[CHANGELOG.md](CHANGELOG.md).

## Citation

If you use ExpertFlow, please cite it using the metadata in [CITATION.cff](CITATION.cff):

```bibtex
@software{expertflow,
  title   = {ExpertFlow: An Open-Source Distributed Inference Engine for Mixture-of-Experts Language Models},
  author  = {{The ExpertFlow Authors}},
  year    = {2027},
  version = {0.1.0rc1},
  url     = {https://github.com/arihanth26/ExpertFlow},
  license = {Apache-2.0}
}
```

## License

ExpertFlow is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights and datasets are not redistributed; they are
downloaded by users under their own licenses.
