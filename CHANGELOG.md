# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Until 1.0, minor versions may change public interfaces.

## [Unreleased]

### Added

- Open-source release infrastructure: Apache-2.0 `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, contribution guide,
  code of conduct, security policy, roadmap, release checklist, issue and pull request templates, `CITATION.cff`.
- Packaging: `pyproject.toml` with a setuptools build, version from `expertflow/_version.py`, Python 3.11 to 3.12,
  optional dependency groups (`server`, `bench`, `gpu`, `research`, `dev`, `docs`, `all`) and the `expertflow`, `ef`,
  `expertflow-server` and `expertflow-bench` console scripts.
- Continuous integration: lint, type check of the public contract, CPU unit and distributed (gloo) tests on Python
  3.11 and 3.12, wheel and sdist build, fresh-environment install smoke test. GPU tests run only on manual
  dispatch to a self-hosted runner.
- Container recipe (`Dockerfile`) and HPC instructions for Apptainer and Singularity (`docs/container.md`).
- Developer documentation: installation, hardware, models, configuration, architecture, troubleshooting, limitations.
- Public API contract types in `expertflow/api_types.py` shared by the Python API, CLI, server and benchmark tools.
- Experimental, opt-in fixed-capacity MoE execution (`MoEConfig.execution="fixedcap"`, runner arm field `exec`): token-level
  dispatch with in-band metadata and equal-split all-to-all, no count exchange and no per-layer host sync, count-free
  replica choice including the `lookup` and `whole_uniform` tables. Defaults are unchanged. See `docs/engine-fixedcap.md`.

### Changed

- Require Python 3.11 or newer: the required Transformers release does not support Python 3.10.
- `SAFE_DEFAULT_DISPATCH` and `SAFE_DEFAULT_PLACEMENT` are annotated `Final` so type checkers infer their literal types.

### Fixed

- Reporting: gate input flags are explicit 0 or 1 values, timings must be finite and positive, incomplete sealed sets
  are reported as pending instead of being truncated, and absolute paths are stripped from stored tool output. See
  `docs/FAILURES.md`.

## [0.1.0] - planned

First research release (target 2027-01-04). Planned contents: the expert-parallel engine for Qwen3-MoE and Mixtral
checkpoints, replica-aware dispatch policies, placement policies with a payback-gated controller, the Python API, the
`expertflow` CLI, an OpenAI-compatible server, the benchmark tools, and the research campaign results with their
predeclared evaluation. The release notes will state which findings are final and which are pending.

[Unreleased]: https://github.com/arihanth26/ExpertFlow/compare/HEAD...HEAD
[0.1.0]: https://github.com/arihanth26/ExpertFlow/releases/tag/v0.1.0
