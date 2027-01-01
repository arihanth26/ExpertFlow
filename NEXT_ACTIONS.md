# Next actions

Updated 2027-01-01 03:15 US Eastern (13:45 India).

1. V2-C (8162227..36): when done, run the sealed V2-C verdict under the pre-registered rule; export results with
   `python -m expertflow.v2.export`; update site, paper and status files.
2. Done 03:25: full CI passed (315 passed, 12 skipped, ruff clean, site QA 116/116); v3 pushed to main (f2629a3). Rebuild gh-pages.
3. V3-C (8162761..70, rule in expertflow/v3/PREREGISTRATION_V3.md, frozen arm fc-primary): when done, run
   `python -m expertflow.v3.plans_v3c analyze --c-run runs/v3c-qwen-bw`; then a descriptive fixedcap run on full H100/H200.
4. SDK, server, examples and handoff lookup timing on full GPUs: job 8158523 (pending). Its HTTP step uses
   `--max-concurrency 1`, so it checks function, not batching speed.
5. External baselines: smoke 8158792 (pending), then the vLLM / ExpertFlow / HF reference campaign on H200
   (docs/baselines.md). SGLang needs a decision: no release matches the installed torch.
6. Mixtral check; hardware generalization on full GPUs with P2P recorded.
7. User decisions pending: PyPI name (expertflow is taken), license for lab/gate.py, project name collision with
   arXiv 2410.17954 and 2510.26730, SGLang install approach.
