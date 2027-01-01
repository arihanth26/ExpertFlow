"""Fresh held-out prompt pool for V2-C (prepare only after the V2 freeze; see PREREGISTRATION.md).

Freshness is guaranteed by construction and checked:
  1. New sources only, none of which feeds data/prepared (V1 calibration, development and sealed test
     splits, and every V2-A/B workload, are drawn from Dolly, GSM8K train, MBPP train+validation):
       text  OpenAssistant/oasst2   English root prompter messages        (Apache-2.0)
       math  deepmind/aqua_rat      raw test + validation questions        (Apache-2.0)
       code  google-research-datasets/mbpp  full *test* split (never used) (CC-BY-4.0)
  2. Exact-duplicate removal against the whole prepared prompt pool (normalized text hash) and
     near-duplicate removal (8-gram shingle containment >= 0.6 in either direction).
  3. Revisions resolved to commit hashes at download; file sha256 and counts in a manifest whose
     sha256 is recorded in frozen_v2.json before any V2-C block runs.
  4. A salted hash split ('v2c-calib' 15 percent for capacity only, 'v2c-eval' 85 percent) written to a
     separate directory (data/v2c/prompts.jsonl), so V2-A/B code paths cannot read it by accident;
     V2 workloads refuse these splits unless the block carries the frozen hash (profile_run).

    python -m expertflow.v2.fresh_data --prepared data/prepared --out data/v2c --raw data/raw-v2c
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SALT = "expertflow-v2c-2027"
SOURCES = {
    # name: (repo, file glob, license, class)
    "oasst2": ("OpenAssistant/oasst2", "data/train-*.parquet", "Apache-2.0", "text"),
    "aqua_rat_test": ("deepmind/aqua_rat", "raw/test-*.parquet", "Apache-2.0", "math"),
    "aqua_rat_val": ("deepmind/aqua_rat", "raw/validation-*.parquet", "Apache-2.0", "math"),
    "mbpp_test": ("google-research-datasets/mbpp", "full/test-*.parquet", "CC-BY-4.0", "code"),
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def shingles(text: str, n=8) -> set:
    w = norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))} if w else set()


def split_of(rid: str) -> str:
    b = int(hashlib.sha256(f"{SALT}|{rid}".encode()).hexdigest(), 16) % 100
    return "v2c-calib" if b < 15 else "v2c-eval"


def dedupe(cands, pool_texts, thr=0.6, n=8):
    """Drop candidates that exactly or nearly duplicate any pool text (or an earlier candidate).
    Returns (kept, dropped_counts)."""
    exact = {hashlib.sha1(norm(t).encode()).hexdigest() for t in pool_texts}
    index = {}
    pool_sh = []
    for i, t in enumerate(pool_texts):
        s = shingles(t, n)
        pool_sh.append(s)
        for g in s:
            index.setdefault(g, []).append(i)
    kept, drop = [], dict(exact=0, near=0, self=0)
    seen = set()
    for c in cands:
        h = hashlib.sha1(norm(c["prompt"]).encode()).hexdigest()
        if h in exact:
            drop["exact"] += 1
            continue
        if h in seen:
            drop["self"] += 1
            continue
        s = shingles(c["prompt"], n)
        hits = {}
        for g in s:
            for i in index.get(g, ()):
                hits[i] = hits.get(i, 0) + 1
        near = any(k / max(len(s), 1) >= thr or k / max(len(pool_sh[i]), 1) >= thr for i, k in hits.items())
        if near:
            drop["near"] += 1
            continue
        seen.add(h)
        kept.append(c)
    return kept, drop


def extract(name, rows):
    out = []
    if name == "oasst2":
        for r in rows:
            if r.get("role") == "prompter" and r.get("parent_id") is None and r.get("lang") == "en" and r.get("text"):
                out.append(dict(rid=f"oasst2-{r['message_id']}", cls="text", sub="oasst2", prompt=r["text"]))
    elif name.startswith("aqua_rat"):
        for i, r in enumerate(rows):
            out.append(dict(rid=f"{name}-{i}", cls="math", sub="aqua_rat", prompt=r["question"]))
    elif name == "mbpp_test":
        for r in rows:
            out.append(dict(rid=f"mbpp-test-{r['task_id']}", cls="code", sub="mbpp-test",
                            prompt=r["text"] + "\nYour code should pass this test:\n" + r["test_list"][0]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True)
    a = ap.parse_args(argv)
    import fnmatch

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    from ..io import read_jsonl  # newline-only split: prompts contain U+2028 and similar separators
    pool = [r["prompt"] for r in read_jsonl(Path(a.prepared, "prompts.jsonl"))]
    man = dict(salt=SALT, sources={}, prepared_prompts_sha256=hashlib.sha256(Path(a.prepared, "prompts.jsonl").read_bytes()).hexdigest())
    cands = []
    for name, (repo, pat, lic, _) in SOURCES.items():
        info = api.dataset_info(repo)
        rev = info.sha
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if fnmatch.fnmatch(f, pat))
        rows = []
        shas = {}
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, cache_dir=a.raw)
            rows += pq.read_table(p).to_pylist()
            shas[f] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        got = extract(name, rows)
        man["sources"][name] = dict(repo=repo, revision=rev, files=shas, license=lic, rows=len(rows), candidates=len(got))
        cands += got
    kept, drop = dedupe(cands, pool)
    for c in kept:
        c["split"] = split_of(c["rid"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "prompts.jsonl"
    p.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in kept) + "\n")
    from collections import Counter
    man.update(dropped=drop, kept=len(kept), file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
               by_split_class={f"{s}/{c}": n for (s, c), n in sorted(Counter((x["split"], x["cls"]) for x in kept).items())})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("kept", "dropped", "by_split_class", "file_sha256")}, indent=1))


if __name__ == "__main__":
    main()
