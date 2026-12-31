# Third-party notices

ExpertFlow is licensed under the Apache License, Version 2.0 (see `LICENSE` and `NOTICE`). This file lists material
from other sources that the repository includes, depends on or refers to, and states what is and is not redistributed.

## 1. Code included in this repository

| Path | Origin | License | Notes |
|---|---|---|---|
| `lab/gate.py`, `lab/test_gate.py` | ExpertFlow research kit (the predeclared evaluation kit this project was built against) | Apache-2.0, as part of this repository | Included unchanged so that the predeclared decision rule cannot drift. Do not reformat or edit it. The file is shipped in the source distribution, not in the wheel (see `docs/installation.md`). |

No other third-party source code is vendored in the Python package.

## 2. Website assets

The static website under `site/` (maintained separately) may vendor front-end assets. At the time of writing:

| Asset | Version | License | Upstream |
|---|---|---|---|
| KaTeX (math rendering) | 0.16.22 | MIT | https://github.com/KaTeX/KaTeX |

Playwright is used only as a development tool for browser tests of the site and is not shipped. Any asset added to
`site/` must be listed here with its license before release.

## 3. Runtime dependencies (installed by pip, not redistributed)

These packages are declared in `pyproject.toml` and installed from their own distribution channels. ExpertFlow does not
copy their code.

| Package | Used for | License |
|---|---|---|
| PyTorch (`torch`) | tensors, distributed collectives (NCCL, gloo) | BSD-3-Clause |
| Transformers (`transformers`) | model definitions and tokenizers | Apache-2.0 |
| NumPy (`numpy`) | reference implementations, statistics | BSD-3-Clause |
| safetensors | lazy checkpoint reading | Apache-2.0 |
| huggingface_hub | pinned model and dataset downloads | Apache-2.0 |
| FastAPI, Uvicorn, Pydantic (extra `server`) | HTTP server | MIT, BSD-3-Clause, MIT |
| HTTPX (extras `server`, `bench`, `dev`) | HTTP client for benchmarks and tests | BSD-3-Clause |
| prometheus_client (extras `server`, `bench`) | metrics endpoint | Apache-2.0 |
| nvidia-ml-py (extras `bench`, `gpu`) | GPU power and memory telemetry | BSD-3-Clause |
| Triton (extra `gpu`) | GPU kernels | MIT |
| pyarrow, matplotlib (extras `research`, `dev`) | dataset preparation, figures | Apache-2.0, matplotlib license (PSF-based) |
| vLLM (optional, not declared) | if importable, its EPLB policy is used for the `eplb` placement comparison; otherwise an own reimplementation runs | Apache-2.0 |

License names are given for convenience; the license shipped with each package is authoritative.

## 4. Model weights (never redistributed)

ExpertFlow reads checkpoints that the user downloads from the publisher. No weights, tokenizers or derived weight
files are included in this repository, its packages, its container image or its website.

| Model | Revision used in the research campaign | License (per the model card) |
|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | `0d7cf23991f4` | Apache-2.0 |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | `602298b38fe3` | Apache-2.0 |

Users are responsible for accepting and following the license of any model they load.

## 5. Datasets (downloaded by the user, prepared data not redistributed)

`expertflow/prepare_data.py` downloads the pinned files below from the Hugging Face Hub into `data/raw/` and writes
prepared JSON Lines files to `data/prepared/`. Both directories are excluded from Git, from the packages and from the
container image. Only `data/manifest.json` is committed: it holds repository names, revisions, file names, licenses,
SHA-256 hashes and record counts, and contains no dataset text.

| Source key | Hugging Face repository | Revision | License |
|---|---|---|---|
| `dolly` | `databricks/databricks-dolly-15k` | `bdd27f4d94b9` | CC-BY-SA-3.0 |
| `gsm8k_train`, `gsm8k_test` | `openai/gsm8k` | `740312add88f` | MIT |
| `mbpp`, `mbpp_val` | `google-research-datasets/mbpp` | `4bb6404fdc6c` | CC-BY-4.0 |
| `mmlu_test`, `mmlu_dev` | `cais/mmlu` | `c30699e8356d` | MIT |
| `hellaswag_val` | `Rowan/hellaswag` | `218ec52e09a7` | MIT |
| `wikitext2_test` | `Salesforce/wikitext` | `b08601e04326` | CC-BY-SA-3.0 (dataset card also lists GFDL) |
| `humaneval` | `openai/openai_humaneval` | `7dce6050a7d6` | MIT (downloaded for completeness; not executed) |

Full revisions and hashes are in `data/manifest.json`.

### What the repository publishes from these datasets

- Aggregate metrics only: accuracy, perplexity, paired differences, confidence intervals and item counts
  (`results/summary/*/quality*.json`), and serving measurements whose workloads were built from prompts
  (latency, throughput, load imbalance). These are statistics about model behavior, not copies of the datasets.
- Workload hashes and request IDs derived by hashing; no prompt text, completions or per-item answers.
- Raw per-block records, which contain per-item evaluation answers and host names, stay out of the repository.

None of the dataset licenses above restricts publishing aggregate statistics computed from the data. The share-alike
terms of CC-BY-SA-3.0 (Dolly, WikiText) apply to adaptations of the dataset content itself; the summary tables contain
no such content. If prepared data or prompt text is ever published, it must carry the attribution and share-alike
terms of its source.
