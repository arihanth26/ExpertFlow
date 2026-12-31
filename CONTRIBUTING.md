# Contributing to ExpertFlow

Thank you for your interest in ExpertFlow. This is a research codebase that is becoming a developer tool, so two kinds
of contribution are equally welcome: engineering changes (features, fixes, tests, documentation) and research
contributions (new hardware measurements, reproductions, critiques of the methodology).

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ground rules

1. **Correctness first.** Replica dispatch and placement must never change which expert processes a token or with which
   weights. Any change to `expertflow/ep.py`, `dispatch.py`, `placement.py`, `model.py` or `reference.py` needs a test
   against the CPU reference (`tests/test_core.py`) and the distributed equivalence tests (`tests/test_dist.py`,
   `tests/test_model.py`).
2. **No unsupported performance claims.** A pull request that claims a speedup must include the hardware, model,
   revision, workload, number of independent matched sets, and the paired statistics produced by the project's tools.
   "Faster on my machine" is useful in an issue, not in documentation.
3. **Experimental integrity.** The sealed evaluation rules (`expertflow/select.py`, `expertflow/report.py`,
   `lab/gate.py`) are predeclared. Do not change thresholds, margins or the gate after seeing results. `lab/gate.py` is
   included unchanged from the research kit and must not be edited or reformatted.
4. **No private data.** Never commit model weights, prepared datasets, raw result records (they contain per-item
   evaluation answers and host names), cluster configuration (`ops/remote.json`), credentials, or absolute paths from
   your machine.

## Development setup

```bash
git clone https://github.com/arihanth26/ExpertFlow.git
cd ExpertFlow
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build for GPU work
pip install -e ".[dev]"
```

See [docs/installation.md](docs/installation.md) for extras and GPU setup.

## Running checks

```bash
ruff check .                                   # lint
mypy expertflow/api_types.py                   # type check of the public contract
python -m pytest -m "not gpu"                  # unit, model-equivalence and distributed CPU tests
(cd lab && python test_gate.py)                # self-test of the vendored gate
EF_PACKAGING_TESTS=1 python -m pytest -m packaging tests/test_packaging.py   # build and install the wheel
```

Tests marked `gpu` need CUDA devices and are not run in hosted CI. If your change touches a GPU path, run
`python -m pytest -m gpu` on a GPU machine and paste the summary into the pull request.

The distributed tests start several processes that talk over gloo on localhost ports in the 29500 to 29600 range;
close other jobs that use those ports.

## Style

- Python 3.10 or newer. `ruff check .` must pass. New modules must not add entries to the per-file ignore list in
  `pyproject.toml`; the existing entries cover research modules that will be cleaned up over time.
- `ruff format` is not yet enforced for the existing modules. Format new files with it.
- Public types live in `expertflow/api_types.py`, which is a contract shared by the Python API, the CLI, the server and
  the benchmark tools. Changes there need a note in `CHANGELOG.md`.
- Keep comments short and factual. Documentation uses plain sentences; avoid marketing language.

## Pull requests

1. Open an issue first for anything larger than a small fix, so the design can be discussed.
2. Keep pull requests focused. Add or update tests and documentation in the same pull request.
3. Add an entry under `Unreleased` in `CHANGELOG.md`.
4. Fill in the pull request template, including how you tested and on what hardware.
5. CI must pass. A maintainer will review; expect questions about correctness and measurement methodology.

## Reporting results from new hardware

Results from hardware other than the configurations listed in [docs/hardware.md](docs/hardware.md) are very welcome.
Please open an issue with the environment report from `ef doctor --local-only`, the plan hash, the summary files from
`results/summary/`, and a description of any deviation from the documented procedure.

## Security issues

Do not open public issues for vulnerabilities. See [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your contributions are licensed under the Apache License, Version 2.0, the license of
this project. No contributor license agreement is required.
