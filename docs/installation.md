# Installation

ExpertFlow is installed from a source checkout. It is not published on PyPI.

> **`pip install expertflow` does not install this project.** The name `expertflow` on PyPI belongs to an unrelated
> project (a customized Langflow distribution, which also installs an `expertflow` command). Until ExpertFlow publishes
> a package under its own distribution name, install from source as shown below, and do not install both projects in
> the same environment.

## Requirements

| Component | Requirement |
|---|---|
| Python | 3.10, 3.11 or 3.12 (CI tests all three; the research campaign used 3.11) |
| Operating system | Linux for GPU runs. CPU tests also run on macOS (see [troubleshooting](troubleshooting.md)) |
| PyTorch | 2.4 or newer (the research campaign used 2.14) |
| Transformers | 5.25 or newer (the research campaign used 5.25.1) |
| GPUs | NVIDIA GPUs with NCCL for multi-GPU runs; see [hardware](hardware.md) for what was actually tested |

## Install from source

```bash
git clone https://github.com/arihanth26/ExpertFlow.git
cd ExpertFlow
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch first, choosing the build that matches your machine. This keeps pip from picking a default build that
may not match your CUDA driver.

```bash
# CPU only (tests, tiny demo models)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# CUDA 12.8 build (Blackwell, Hopper, Ampere); pick the index that matches your driver
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then install ExpertFlow in editable mode:

```bash
pip install -e .            # core engine
pip install -e ".[server]"  # plus the OpenAI-compatible HTTP server
pip install -e ".[dev]"     # plus test, lint and build tools
```

Check the installation:

```bash
expertflow version
ef --help                  # research campaign CLI
expertflow-server --help   # same as `expertflow serve` (server extra)
expertflow-bench --help    # same as `expertflow benchmark`
python -c "import expertflow.api_types as t; print(t.SAFE_DEFAULT_DISPATCH)"
```

## Optional dependency groups

| Extra | Contents | Use it for |
|---|---|---|
| `server` | fastapi, uvicorn, pydantic, prometheus_client, httpx | `expertflow serve` ([server docs](server.md)) |
| `bench` | httpx, prometheus_client, nvidia-ml-py | benchmarks, including the HTTP load mode and GPU telemetry ([benchmarking](benchmarking.md)) |
| `gpu` | nvidia-ml-py, triton | GPU kernels and NVML power and memory sampling |
| `research` | pyarrow, matplotlib | `ef prepare` (parquet datasets) and figures |
| `dev` | pytest, hypothesis, ruff, mypy, build, httpx, openai, pyarrow, matplotlib | development and CI |
| `docs` | mkdocs, mkdocs-material | building the documentation site locally |
| `all` | everything above | |

## Wheel and source distribution

```bash
pip install build
python -m build                 # writes dist/expertflow-<version>-py3-none-any.whl and .tar.gz
pip install dist/expertflow-*.whl
```

The wheel contains only the `expertflow` package. The research pipeline (`ef prepare`, `ef plan`, `ef submit`,
`ef summarize`) expects a source checkout: it reads `data/manifest.json`, writes plans under `plans/`, keeps cluster
settings in `ops/`, and runs the predeclared gate `lab/gate.py` by path. These files are in the source distribution and
the Git repository, not in the wheel. Use the wheel for the engine, the Python API, the `expertflow` CLI and the server.

## Container

A CUDA runtime image recipe and Apptainer/Singularity instructions for HPC clusters are in
[container.md](container.md).

## Verify the installation with the tests

```bash
pip install -e ".[dev]"
python -m pytest -m "not gpu"     # unit, model-equivalence and distributed (gloo) tests on CPU
```

The CPU test suite needs no GPU, no network access and no model download: model tests build tiny random checkpoints
with the real Qwen3-MoE and Mixtral layouts.

## Next steps

- [Quick start](quickstart.md)
- [Python API](api.md) and [CLI](cli.md)
- [Configuration](configuration.md)
- [Troubleshooting](troubleshooting.md)
