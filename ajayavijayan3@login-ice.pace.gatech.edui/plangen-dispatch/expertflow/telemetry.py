"""GPU power sampling via NVML in a background thread. Energy = trapezoid integral of watts.

Reports sample count, largest gap and whether the energy counter was used. Each rank samples only
its own device, so attribution is per allocated GPU; idle GPUs of other jobs are never included.
"""
from __future__ import annotations

import threading
import time


class PowerSampler:
    def __init__(self, device_index: int, hz: float = 20.0, pci_bus_id: str | None = None, mig: bool = False):
        self.ok = False
        self.samples = []
        self.hz = hz
        if device_index < 0:
            self.err = "no GPU (CPU run)"
            return
        if mig:
            self.err = "MIG slice: board power is shared with other slices and jobs, so energy is not attributable to this run"
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            # NVML indices ignore CUDA_VISIBLE_DEVICES; on a shared node only the PCI bus id identifies our GPU
            self.h = (pynvml.nvmlDeviceGetHandleByPciBusId(pci_bus_id) if pci_bus_id
                      else pynvml.nvmlDeviceGetHandleByIndex(device_index))
            self.ok = True
        except Exception as e:  # noqa
            self.err = str(e)

    def _energy_mj(self):
        try:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        except Exception:
            return None

    def start(self):
        if not self.ok:
            return self
        self.samples = []
        self.e0 = self._energy_mj()
        self.stop_flag = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop_flag:
            try:
                self.samples.append((time.monotonic(), self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3))
            except Exception:
                pass
            time.sleep(1.0 / self.hz)

    def stop(self):
        if not self.ok:
            return dict(available=False, reason=getattr(self, "err", "nvml unavailable"))
        self.stop_flag = True
        self.t.join()
        e1 = self._energy_mj()
        s = self.samples
        if len(s) < 2:
            return dict(available=False, reason="too few samples")
        j = sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(s, s[1:]))
        gaps = [t2 - t1 for (t1, _), (t2, _) in zip(s, s[1:])]
        out = dict(available=True, joules_sampled=j, n=len(s), max_gap_s=max(gaps), mean_w=j / (s[-1][0] - s[0][0]))
        if self.e0 is not None and e1 is not None:
            out["joules_counter"] = (e1 - self.e0) / 1e3
        return out
