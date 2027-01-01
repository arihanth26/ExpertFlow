"""GPU utilization, memory and energy via NVML, sampled on a background thread.

Nothing is invented: every quantity that cannot be measured is reported as {"state": "unavailable", "reason": ...}.
Device selection: CUDA devices of this process are matched to NVML handles by UUID (NVML indices ignore
CUDA_VISIBLE_DEVICES). MIG slices share board power with other slices, so energy is unavailable for them.
"""
from __future__ import annotations

import os
import platform
import threading
import time
from typing import Optional


def _unavailable(reason: str) -> dict:
    return {"state": "unavailable", "reason": reason}


def _cuda_uuids() -> Optional[list[str]]:
    try:
        import torch  # noqa: PLC0415
        if not torch.cuda.is_available():
            return []
        return [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        return None


class GpuSampler:
    def __init__(self, nvml_indices: Optional[list[int]] = None, hz: float = 10.0):
        """nvml_indices: explicit NVML device indices (HTTP mode on the server host), or "all" for every NVML device
        this process can see (under Slurm cgroups: the job's GPUs); default: this process's CUDA devices matched by
        UUID."""
        self.hz = hz
        self.handles: list = []
        self.names: list[str] = []
        self.mig = False
        self.err: Optional[str] = None
        self.samples: list = []
        self._stop = threading.Event()
        self._t = None
        try:
            import pynvml  # noqa: PLC0415
            pynvml.nvmlInit()
            self.nv = pynvml
        except Exception as e:  # noqa: BLE001
            self.err = f"NVML not available ({type(e).__name__})"
            return
        try:
            if nvml_indices == "all":
                self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            elif nvml_indices is not None:
                self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in nvml_indices]
            else:
                uuids = _cuda_uuids()
                if uuids is None:
                    self.err = "cannot enumerate CUDA devices (torch unavailable); pass --nvml-devices"
                    return
                for u in uuids:
                    h = None
                    for pref in ("GPU-", "MIG-", ""):
                        try:
                            h = pynvml.nvmlDeviceGetHandleByUUID(pref + u if not u.startswith(("GPU-", "MIG-"))
                                                                 else u)
                            self.mig = self.mig or pref == "MIG-" or u.startswith("MIG-")
                            break
                        except Exception:  # noqa: BLE001
                            continue
                    if h is None:
                        self.err = "could not match CUDA device UUIDs to NVML handles"
                        self.handles = []
                        return
                    self.handles.append(h)
            for h in self.handles:
                n = pynvml.nvmlDeviceGetName(h)
                self.names.append(n.decode() if isinstance(n, bytes) else str(n))
                try:
                    if pynvml.nvmlDeviceIsMigDeviceHandle(h):
                        self.mig = True
                except Exception:  # noqa: BLE001
                    pass
            if not self.handles:
                self.err = "no GPU devices"
        except Exception as e:  # noqa: BLE001
            self.err = f"NVML device query failed ({type(e).__name__}: {e})"
            self.handles = []

    @property
    def ok(self) -> bool:
        return bool(self.handles)

    def _energy_mj(self):
        if self.mig:
            return None
        try:
            return [self.nv.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]
        except Exception:  # noqa: BLE001
            return None

    def start(self) -> "GpuSampler":
        if not self.ok:
            return self
        self.e0 = self._energy_mj()
        self.t0 = time.monotonic()
        self._stop.clear()
        self.samples = []
        self._sample()
        self._t = threading.Thread(target=self._run, name="expertflow-nvml", daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(1.0 / self.hz)

    def _sample(self):
        row = []
        for h in self.handles:
            util = mem = None
            try:
                util = float(self.nv.nvmlDeviceGetUtilizationRates(h).gpu)
            except Exception:  # noqa: BLE001
                pass
            try:
                mem = int(self.nv.nvmlDeviceGetMemoryInfo(h).used)
            except Exception:  # noqa: BLE001
                pass
            row.append((util, mem))
        self.samples.append(row)

    def stop(self) -> dict:
        if not self.ok:
            r = _unavailable(self.err or "no GPU")
            return {"devices": [], "utilization": r, "memory": r, "energy": r}
        self._stop.set()
        if self._t:
            self._t.join()
        self._sample()
        e1 = self._energy_mj()
        dt = time.monotonic() - self.t0
        out: dict = {"devices": self.names, "mig": self.mig, "samples": len(self.samples)}
        utils = [[row[i][0] for row in self.samples if row[i][0] is not None] for i in range(len(self.handles))]
        mems = [[row[i][1] for row in self.samples if row[i][1] is not None] for i in range(len(self.handles))]
        if all(utils):
            out["utilization"] = {"state": "measured", "mean_pct": [sum(u) / len(u) for u in utils],
                                  "max_pct": [max(u) for u in utils]}
        else:
            out["utilization"] = _unavailable("NVML utilization not supported on this device"
                                              + (" (MIG slice)" if self.mig else ""))
        if all(mems):
            out["memory"] = {"state": "measured", "peak_used_bytes": [max(m) for m in mems],
                             "note": "device-level memory in use, includes other processes on the device"}
        else:
            out["memory"] = _unavailable("NVML memory query failed")
        if self.mig:
            out["energy"] = _unavailable("MIG slice: board power is shared with other slices, energy is not "
                                         "attributable to this run")
        elif self.e0 is None or e1 is None:
            out["energy"] = _unavailable("NVML total energy counter not supported on this device")
        else:
            joules = [(b - a) / 1e3 for a, b in zip(self.e0, e1)]
            out["energy"] = {"state": "measured", "source": "nvmlDeviceGetTotalEnergyConsumption",
                             "joules_per_device": joules, "joules": sum(joules), "interval_s": dt}
        return out


def host_info() -> dict:
    info = {"machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count()}
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            info["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["cuda_runtime"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return info
