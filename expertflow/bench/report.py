"""Run manifest and JSON / CSV export."""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Optional

PACKAGES = ("expertflow", "torch", "transformers", "numpy", "fastapi", "uvicorn", "httpx", "openai",
            "prometheus_client", "pynvml", "nvidia-ml-py")
SECRET_KEYS = {"api_key"}


def _versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


def _git() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                timeout=5).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True, timeout=5).stdout.strip()) if commit else None
        return {"commit": commit, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def manifest(mode: str, args: dict, workload: dict, engine_kind: str, hardware: dict,
             argv: Optional[list] = None) -> dict:
    cfg = {k: v for k, v in args.items() if k not in SECRET_KEYS}
    return {
        "tool": "expertflow.bench", "schema": 1, "mode": mode, "engine": engine_kind,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(argv or []),
        "config": cfg, "workload": workload,
        "software": {"python": sys.version.split()[0], "platform": platform.platform(terse=True),
                     "packages": _versions()},
        "hardware": hardware, "git": _git(),
        "notes": (["FakeEngine: measures the serving and benchmarking stack only, not model inference"]
                  if engine_kind == "fake" else []),
    }


def clean(x):
    """Replace non-finite floats with None so the JSON is strict (NaN is not valid JSON)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


CSV_FIRST = ["label", "dispatch", "repeat", "requests", "completed", "failed", "elapsed_s", "output_tokens",
             "output_tok_s", "output_tok_s_per_gpu", "req_s", "ttft_ms.mean", "ttft_ms.p50", "ttft_ms.p90",
             "ttft_ms.p95", "ttft_ms.p99", "tpot_ms.mean", "tpot_ms.p50", "tpot_ms.p99", "itl_ms.mean", "itl_ms.p50",
             "itl_ms.p99", "e2e_ms.mean", "e2e_ms.p50", "e2e_ms.p99", "slo.attainment", "slo.goodput_req_s"]


def csv_rows(result: dict) -> list[dict]:
    rows = []
    for run in result["runs"]:
        row = {"label": run.get("label"), "dispatch": run.get("dispatch"), "repeat": run.get("repeat")}
        row.update(_flat(run["summary"]))
        for k in ("engine_stats", "gpu", "cost"):
            if run.get(k):
                row.update(_flat(run[k], k + "."))
        rows.append(row)
    return rows


def export(result: dict, out: str) -> tuple[Path, Path]:
    """Write ``<out>.json`` (manifest, summaries and per-request records) and ``<out>.csv`` (one row per run)."""
    base = Path(out)
    if base.suffix in (".json", ".csv"):
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    jp, cp = base.with_suffix(".json"), base.with_suffix(".csv")
    result = clean(result)
    jp.write_text(json.dumps(result, indent=1, default=str, allow_nan=False) + "\n")
    rows = csv_rows(result)
    keys = [k for k in CSV_FIRST if any(k in r for r in rows)]
    keys += sorted({k for r in rows for k in r} - set(keys))
    with open(cp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    return jp, cp
