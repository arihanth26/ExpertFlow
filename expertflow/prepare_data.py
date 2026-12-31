"""Fetch pinned public prompt and benchmark sources and write JSONL with a hash manifest.

Run where pyarrow and network access exist (the laptop). Outputs go to data/prepared/ which is
kept out of Git; only data/manifest.json (revisions, licenses, hashes, counts) is committed.
Partitions are assigned by a stable hash of the record ID: calibration 20%, development 40%,
test 40% for workload prompts; development 20% and final 80% for quality benchmarks.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SOURCES = {
    # name: (repo, revision, file, license)
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d94b9", "databricks-dolly-15k.jsonl", "CC-BY-SA-3.0"),
    "gsm8k_train": ("openai/gsm8k", "740312add88f", "main/train-00000-of-00001.parquet", "MIT"),
    "gsm8k_test": ("openai/gsm8k", "740312add88f", "main/test-00000-of-00001.parquet", "MIT"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6c", "full/train-00000-of-00001.parquet", "CC-BY-4.0"),
    "mbpp_val": ("google-research-datasets/mbpp", "4bb6404fdc6c", "full/validation-00000-of-00001.parquet", "CC-BY-4.0"),
    "mmlu_test": ("cais/mmlu", "c30699e8356d", "all/test-00000-of-00001.parquet", "MIT"),
    "mmlu_dev": ("cais/mmlu", "c30699e8356d", "all/dev-00000-of-00001.parquet", "MIT"),
    "hellaswag_val": ("Rowan/hellaswag", "218ec52e09a7", "data/validation-00000-of-00001.parquet", "MIT"),
    "wikitext2_test": ("Salesforce/wikitext", "b08601e04326", "wikitext-2-raw-v1/test-00000-of-00001.parquet", "CC-BY-SA-3.0"),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6", "openai_humaneval/test-00000-of-00001.parquet", "MIT"),
}


def bucket(rid: str, n=10) -> int:
    return int(hashlib.sha256(rid.encode()).hexdigest(), 16) % n


def workload_split(rid):
    b = bucket(rid)
    return "calibration" if b < 2 else ("development" if b < 6 else "test")


def quality_split(rid):
    return "development" if bucket("q" + rid) < 2 else "final"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_rows(path):
    if str(path).endswith(".jsonl"):
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def main(root="."):
    from huggingface_hub import hf_hub_download
    root = Path(root)
    raw, out = root / "data/raw", root / "data/prepared"
    out.mkdir(parents=True, exist_ok=True)
    man = {"sources": {}, "files": {}, "counts": {}}
    rows = {}
    for name, (repo, rev, f, lic) in SOURCES.items():
        full = None
        from huggingface_hub import HfApi
        full = HfApi().dataset_info(repo, revision=rev).sha
        p = hf_hub_download(repo, f, repo_type="dataset", revision=full, cache_dir=str(raw))
        rows[name] = read_rows(p)
        man["sources"][name] = dict(repo=repo, revision=full, file=f, license=lic, sha256=sha(p), n=len(rows[name]))
    prompts = []
    for i, r in enumerate(rows["dolly"]):
        text = r["instruction"] + (("\n\n" + r["context"]) if r.get("context") else "")
        prompts.append(dict(rid=f"dolly-{i}", cls="text", sub=r["category"], prompt=text))
    for i, r in enumerate(rows["gsm8k_train"]):
        prompts.append(dict(rid=f"gsm8k-train-{i}", cls="math", sub="gsm8k", prompt=r["question"]))
    for name in ("mbpp", "mbpp_val"):
        for r in rows[name]:
            prompts.append(dict(rid=f"mbpp-{r['task_id']}", cls="code", sub="mbpp",
                                prompt=r["text"] + "\nYour code should pass this test:\n" + r["test_list"][0]))
    for p_ in prompts:
        p_["split"] = workload_split(p_["rid"])
    q = {}
    q["mmlu"] = [dict(rid=f"mmlu-{i}", subject=r["subject"], question=r["question"], choices=r["choices"], answer=int(r["answer"]))
                 for i, r in enumerate(rows["mmlu_test"])]
    q["mmlu_fewshot"] = [dict(subject=r["subject"], question=r["question"], choices=r["choices"], answer=int(r["answer"])) for r in rows["mmlu_dev"]]
    q["gsm8k"] = [dict(rid=f"gsm8k-test-{i}", question=r["question"], answer=r["answer"]) for i, r in enumerate(rows["gsm8k_test"])]
    q["gsm8k_fewshot"] = [dict(question=r["question"], answer=r["answer"]) for r in rows["gsm8k_train"][:8]]
    # The upstream "ind" field is not unique within the validation split (10042 rows, 9609 distinct ind),
    # so the row index is part of the id. V1 data used hs-<ind> and scored 7685 of 8035 final rows; see docs/FAILURES.md.
    q["hellaswag"] = [dict(rid=f"hs-{r['ind']}-{i}", ctx=r["ctx"], endings=r["endings"], label=int(r["label"]), activity=r["activity_label"])
                      for i, r in enumerate(rows["hellaswag_val"])]
    q["wikitext2"] = [dict(text="".join(r["text"] for r in rows["wikitext2_test"]))]
    q["humaneval"] = [dict(rid=r["task_id"], prompt=r["prompt"]) for r in rows["humaneval"]]
    for name, recs in q.items():
        for r in recs:
            if "rid" in r:
                r["split"] = quality_split(r["rid"])
    for fn_, recs_ in {"prompts": prompts, **q}.items():
        ids_ = [r["rid"] for r in recs_ if "rid" in r]
        if len(ids_) != len(set(ids_)):
            raise SystemExit(f"duplicate record ids in {fn_}: {len(ids_) - len(set(ids_))} duplicates")
    files = {"prompts.jsonl": prompts, **{f"quality_{k}.jsonl": v for k, v in q.items()}}
    for fn, recs in files.items():
        p = out / fn
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
        man["files"][fn] = dict(sha256=sha(p), n=len(recs))
    from collections import Counter
    man["counts"]["prompts_by_split_class"] = {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((p_["split"], p_["cls"]) for p_ in prompts).items())}
    for name in ("mmlu", "gsm8k", "hellaswag"):
        man["counts"][f"{name}_by_split"] = dict(Counter(r["split"] for r in q[name]))
    (root / "data").mkdir(exist_ok=True)
    (root / "data/manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
