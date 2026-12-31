"""Hardware and launcher detection: CUDA vs CPU, GPU names, MIG slices, NCCL, peer access, world size.

Everything here is read-only and safe to call on a machine without GPUs.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import typing
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class DistEnv:
    """Process placement as reported by the launcher (torchrun or srun)."""
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    launcher: str = "none"          # "torchrun", "srun" or "none"

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


def dist_env(environ: Optional[dict] = None) -> DistEnv:
    """Read rank, world size and local rank from the environment.

    torchrun variables (RANK, WORLD_SIZE, LOCAL_RANK) take priority. Slurm variables (SLURM_PROCID,
    SLURM_NTASKS, SLURM_LOCALID) are used only inside an srun job step (SLURM_STEP_NUM_TASKS set), so a
    plain ``python`` process inside a multi-task batch allocation is not mistaken for one rank of many.
    """
    env = os.environ if environ is None else environ
    if "WORLD_SIZE" in env:
        return DistEnv(int(env.get("RANK", 0)), int(env["WORLD_SIZE"]), int(env.get("LOCAL_RANK", 0)), "torchrun")
    if "SLURM_STEP_NUM_TASKS" in env and "SLURM_PROCID" in env:
        return DistEnv(int(env["SLURM_PROCID"]), int(env["SLURM_STEP_NUM_TASKS"]), int(env.get("SLURM_LOCALID", 0)), "srun")
    return DistEnv()


@dataclass
class GPUInfo:
    index: int
    name: str
    total_memory_bytes: int
    capability: tuple
    pci_bus_id: Optional[str] = None


@dataclass
class HardwareInfo:
    cuda_available: bool
    device_count: int = 0
    gpus: list = field(default_factory=list)
    mig: bool = False
    mig_devices: list = field(default_factory=list)
    nccl_version: Optional[str] = None
    torch_version: str = ""
    cuda_version: Optional[str] = None
    peer_access: Optional[list] = None   # [i][j] bool, None when not probed
    bf16_supported: Optional[bool] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpus"] = [asdict(g) if not isinstance(g, dict) else g for g in self.gpus]
        return d


def _mig_from_env() -> list:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [v for v in vis.split(",") if v.strip().startswith("MIG-")]


def _mig_from_smi() -> list:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15).stdout
    except Exception:  # nvidia-smi missing or hung
        return []
    return [l.strip() for l in out.splitlines() if l.strip().startswith("MIG")]


def detect_hardware(probe_peer: bool = False) -> HardwareInfo:
    import torch
    info = HardwareInfo(cuda_available=torch.cuda.is_available(), torch_version=torch.__version__,
                        cuda_version=getattr(torch.version, "cuda", None))
    if not info.cuda_available:
        return info
    info.device_count = torch.cuda.device_count()
    for i in range(info.device_count):
        p = torch.cuda.get_device_properties(i)
        bus = None
        try:
            q: typing.Any = p
            bus = f"{q.pci_domain_id:08X}:{q.pci_bus_id:02X}:{q.pci_device_id:02X}.0"
        except Exception:  # older torch without PCI fields
            pass
        info.gpus.append(GPUInfo(i, p.name, int(p.total_memory), (p.major, p.minor), bus))
    info.mig_devices = _mig_from_env() or _mig_from_smi()
    info.mig = bool(info.mig_devices) or any("MIG" in g.name for g in info.gpus)
    try:
        v = torch.cuda.nccl.version()
        info.nccl_version = ".".join(map(str, v)) if isinstance(v, tuple) else str(v)
    except Exception:  # torch built without NCCL
        info.nccl_version = None
    try:
        info.bf16_supported = bool(torch.cuda.is_bf16_supported())
    except Exception:  # noqa
        info.bf16_supported = None
    if probe_peer and info.device_count > 1:
        n = info.device_count
        info.peer_access = [[i == j or bool(torch.cuda.can_device_access_peer(i, j)) for j in range(n)] for i in range(n)]
    return info


def nvidia_smi_topology() -> Optional[str]:
    """Output of ``nvidia-smi topo -m`` or None when unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except Exception:  # noqa
        return None


def recommendations(hw: HardwareInfo, env: Optional[DistEnv] = None) -> list:
    """Plain-language hints for running ExpertFlow on the detected machine."""
    env = env or dist_env()
    out = []
    if not hw.cuda_available:
        out.append("No CUDA device found: only the CPU path is available. Use model='expertflow/tiny-random-moe' "
                   "for demonstrations and tests; real MoE checkpoints need GPUs.")
        return out
    if hw.mig:
        out.append("MIG slices detected: slices of one GPU share a PCI bus id, so set NCCL_MULTI_RANK_GPU_ENABLE=1 "
                   "(ExpertFlow sets it automatically) and expect no peer-to-peer transfers between slices.")
    if hw.peer_access is not None and hw.device_count > 1:
        ok = all(all(r) for r in hw.peer_access)
        out.append("All GPU pairs report peer access." if ok else
                   "Some GPU pairs lack peer access: all-to-all traffic will go through host memory and be slower.")
    if hw.bf16_supported is False:
        out.append("This GPU does not support bfloat16: dtype='auto' will select float16.")
    if hw.device_count > 1 and env.world_size == 1:
        out.append(f"{hw.device_count} GPUs visible but this is a single process. For expert parallelism launch one "
                   f"process per GPU: torchrun --nproc_per_node={hw.device_count} your_script.py")
    return out
