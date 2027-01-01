# Next actions

Updated 2027-01-01 03:15 US Eastern (13:45 India).

1. V2-C (8162227..36): when done, run the sealed V2-C verdict under the pre-registered rule; export results with
   `python -m expertflow.v2.export`; update site, paper and status files.
2. Full CI on v3 HEAD (merge of v3-baseline); if it passes, push v3 to main (authorized) and rebuild gh-pages.
3. V3 fixedcap: write and commit a V3 freeze rule (arm, metric, bound) in PREREGISTRATION.md before any fresh
   held-out fixedcap evaluation; then run it on Blackwell and on full H100/H200.
4. SDK, server, examples and handoff lookup timing on full GPUs: job 8158523 (pending). Its HTTP step uses
   `--max-concurrency 1`, so it checks function, not batching speed.
5. External baselines: smoke 8158792 (pending), then the vLLM / ExpertFlow / HF reference campaign on H200
   (docs/baselines.md). SGLang needs a decision: no release matches the installed torch.
6. Mixtral check; hardware generalization on full GPUs with P2P recorded.
7. User decisions pending: PyPI name (expertflow is taken), license for lab/gate.py, project name collision with
   arXiv 2410.17954 and 2510.26730, SGLang install approach.
