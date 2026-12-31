"""Stage a pinned checkpoint to node-local disk and verify every LFS file's sha256.

Writes <dest>/PATH with the snapshot directory and a JSON report (bytes, seconds, throughput,
verification). Only safetensors, configs and tokenizer files are fetched.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PATTERNS = ["*.safetensors", "*.json", "tokenizer*", "*.txt", "*.model", "*.tiktoken", "*.jinja"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--pythonpath", default=None)
    a = ap.parse_args()
    from fnmatch import fnmatch
    from huggingface_hub import HfApi, snapshot_download
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    rep = dict(repo=a.repo, t0=time.time())
    free = shutil.disk_usage(dest).free
    info = HfApi().model_info(a.repo, revision=a.revision, files_metadata=True)
    files = {s.rfilename: s for s in info.siblings if any(fnmatch(s.rfilename, p) for p in PATTERNS)}
    need = sum(s.size or 0 for s in files.values())
    rep.update(revision=info.sha, files=len(files), bytes=need, local_free_bytes=free)
    if need > free * 0.95:
        rep["error"] = "insufficient node-local disk"
        Path(a.report).write_text(json.dumps(rep, indent=1))
        sys.exit(2)
    t = time.time()
    path = snapshot_download(a.repo, revision=info.sha, cache_dir=str(dest / "hf"), allow_patterns=PATTERNS, max_workers=16)
    rep["download_s"] = time.time() - t
    rep["GBps"] = need / 1e9 / max(rep["download_s"], 1e-9)
    t = time.time()
    lfs = {n: s.lfs.sha256 for n, s in files.items() if s.lfs}
    with ThreadPoolExecutor(8) as ex:
        got = dict(zip(lfs, ex.map(lambda n: sha256(Path(path) / n), lfs)))
    bad = [n for n in lfs if got[n] != lfs[n]]
    rep.update(verify_s=time.time() - t, verified=len(lfs) - len(bad), bad=bad, path=path)
    Path(a.report).write_text(json.dumps(rep, indent=1))
    if bad:
        sys.exit(4)
    (dest / "PATH").write_text(path)


if __name__ == "__main__":
    main()
