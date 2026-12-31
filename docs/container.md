# Containers: Docker, Apptainer and Singularity

The repository includes a `Dockerfile` for the inference server. It installs ExpertFlow with the `server` extra on a
CUDA runtime base image and runs as an unprivileged user. Model weights are never copied into the image; mount them at
run time.

> **Status:** the recipe has not been built or run by the maintainers yet (the release was prepared without a Docker
> host). Treat it as a starting point and please report problems. The GPU configuration it has been designed for is the
> one in [hardware.md](hardware.md); others are untested.

## What the image contains

| Item | Value |
|---|---|
| Base image | `nvidia/cuda:12.8.1-runtime-ubuntu24.04` (build argument `CUDA_IMAGE`) |
| Python | the distribution's Python 3 in a virtual environment at `/opt/venv` |
| PyTorch | from `https://download.pytorch.org/whl/cu128` (build arguments `TORCH_INDEX_URL`, `TORCH_SPEC`) |
| ExpertFlow | the local source tree, installed with `pip install ".[server]"` |
| User | `expertflow` (UID 10001), no root at run time |
| Port | 8000 (exposed) |
| Default command | `expertflow serve --host 0.0.0.0` |
| Required environment | `EXPERTFLOW_API_KEY`: the entrypoint refuses to start the server without it |
| Model selection | `--model <id or path>` on the command line, or `EXPERTFLOW_MODEL` (appended by the entrypoint when no `--model` is given) |

The host needs an NVIDIA driver recent enough for CUDA 12.8 and the NVIDIA Container Toolkit.

## Docker

Build from the repository root:

```bash
docker build -t expertflow:0.1.0rc1 .
# other CUDA or PyTorch builds:
docker build --build-arg CUDA_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu24.04 \
             --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 -t expertflow:cu126 .
```

Check the image without a GPU:

```bash
docker run --rm expertflow:0.1.0rc1 expertflow version
docker run --rm expertflow:0.1.0rc1 ef --help
```

Serve a model that you downloaded to `/data/models` on the host:

```bash
export EXPERTFLOW_API_KEY="$(openssl rand -hex 24)"
docker run --rm --gpus all --init --shm-size=16g -p 8000:8000 \
  -e EXPERTFLOW_API_KEY \
  -e EXPERTFLOW_MODEL=/models/Qwen3-30B-A3B-Instruct-2507 \
  -v /data/models:/models:ro \
  expertflow:0.1.0rc1
```

The default command is `expertflow serve --host 0.0.0.0`; the entrypoint adds `--model "$EXPERTFLOW_MODEL"`. To pass
other server flags, give the full command instead:

```bash
docker run ... expertflow:0.1.0rc1 expertflow serve --host 0.0.0.0 --port 8000 --model /models/<checkpoint> --max-queue 32
```

A CPU-only check of the HTTP layer with the built-in random demo model (its output is meaningless):

```bash
docker run --rm -p 8000:8000 -e EXPERTFLOW_API_KEY=test -e EXPERTFLOW_MODEL=expertflow/tiny-random-moe expertflow:0.1.0rc1
```

Notes:

- `--shm-size` matters: NCCL uses shared memory between ranks in one container, and MIG slices have no peer-to-peer
  path, so all-to-all traffic goes through it. The Docker default of 64 MB is too small.
- To let the container download weights itself instead, mount a writable cache and omit `:ro`:
  `-v /data/hf-cache:/models/.cache/huggingface` (the image sets `HF_HOME` there). Set `HF_TOKEN` only for gated
  models.
- Server flags (`--model`, `--port`, parallelism and MoE options) are documented in [server.md](server.md) and
  [cli.md](cli.md).
- Put a reverse proxy with TLS in front of the server before exposing it beyond localhost. See
  [SECURITY.md](../SECURITY.md).

## Apptainer or Singularity on HPC clusters

Most clusters do not allow Docker but provide Apptainer (formerly Singularity), which can convert a Docker image.
Building needs a machine with Docker (or a registry), then the image is converted once and copied to the cluster.

### 1. Build and export the Docker image (on a workstation)

```bash
docker build -t expertflow:0.1.0rc1 .
docker save expertflow:0.1.0rc1 -o expertflow-0.1.0rc1.tar
```

Or push it to a registry you control and use a `docker://` URI below.

### 2. Convert to a SIF file

```bash
apptainer build expertflow-0.1.0rc1.sif docker-archive://expertflow-0.1.0rc1.tar
# or, from a registry:
apptainer build expertflow-0.1.0rc1.sif docker://<registry>/expertflow:0.1.0rc1
```

With Singularity, replace `apptainer` with `singularity`. Building may need `--fakeroot` or a build node, depending on
site policy. Put the cache on scratch storage if your home quota is small: `export APPTAINER_CACHEDIR=$SCRATCH/.apptainer`.

### 3. Run inside a Slurm allocation

```bash
srun --gpus-per-node=1 --pty bash      # adjust to your site
apptainer exec --nv \
  --bind /path/to/models:/models:ro \
  --env EXPERTFLOW_API_KEY="$EXPERTFLOW_API_KEY" \
  expertflow-0.1.0rc1.sif \
  expertflow serve --host 127.0.0.1 --port 8000 --model /models/Qwen3-30B-A3B-Instruct-2507
```

- `--nv` exposes the host NVIDIA driver and the GPUs allocated to the job.
- Apptainer runs as your own user and ignores the image's `USER` line; the entrypoint still checks the API key when
  run with `apptainer run`. With `apptainer exec` the entrypoint is skipped, so set the key yourself.
- `HF_HOME` points into `/models` inside the image. When `/models` is mounted read-only, set
  `--env HF_HOME=/tmp/hf` or bind a writable cache directory.
- Multi-rank runs on MIG slices need one MIG UUID per rank and `NCCL_MULTI_RANK_GPU_ENABLE=1`; see
  [troubleshooting.md](troubleshooting.md). Stage weights to node-local disk for large models.

### Research campaign inside a container

The research pipeline (`ef plan`, `ef submit`) needs a source checkout and is not included in the image (the image
holds only the package). To run campaign jobs in a container, bind-mount the checkout and call the runner with the
container's Python, for example by replacing the interpreter path in `slurm/run.sbatch` with
`apptainer exec --nv expertflow-0.1.0rc1.sif python`.
