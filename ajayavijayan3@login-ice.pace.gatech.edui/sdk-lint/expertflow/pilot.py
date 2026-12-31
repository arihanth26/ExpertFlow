"""Wave 1 pilot: environment, checkpoint inspection, single-GPU fit and demo route capture.

Run inside a Slurm allocation. Writes JSON results to --out. Never prints secrets.
Stages model weights to node-local storage given by --stage.
"""
import argparse, json, os, sys, time, hashlib, platform, subprocess, signal
from pathlib import Path

REPO = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEMO = {
    "R1": "Explain why the sky looks blue.",
    "R2": "Write a Python function that removes duplicate names.",
    "R3": "A train travels 120 km in two hours. What is its average speed?",
    "R4": "Translate 'See you tomorrow' into Spanish.",
}


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:  # noqa
        return f"error: {e}"


def sha256_file(p, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-new", type=int, default=96)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"t0": time.time(), "host": platform.node()}
    got_usr1 = {"n": 0}
    signal.signal(signal.SIGUSR1, lambda *_: got_usr1.__setitem__("n", got_usr1["n"] + 1))

    def save():
        tmp = out / "pilot.json.tmp"
        tmp.write_text(json.dumps(res, indent=1, default=str))
        os.replace(tmp, out / "pilot.json")

    res["nvidia_smi"] = sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv")
    res["topo"] = sh("nvidia-smi topo -m")
    res["df_stage"] = sh(f"df -h {a.stage}")
    res["mem"] = sh("free -g")
    import torch, transformers
    res["versions"] = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                           nccl=".".join(map(str, torch.cuda.nccl.version())), transformers=transformers.__version__)
    try:
        import vllm
        res["versions"]["vllm"] = vllm.__version__
    except Exception as e:  # noqa
        res["versions"]["vllm"] = f"unavailable: {e}"
    save()

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    info = api.model_info(REPO, revision=a.revision, files_metadata=True)
    rev = info.sha
    files = {s.rfilename: dict(size=s.size, sha256=(s.lfs.sha256 if s.lfs else None)) for s in info.siblings}
    res["model"] = dict(repo=REPO, revision=rev, license=getattr(info.card_data, "license", None) if info.card_data else None,
                        n_files=len(files), total_bytes=sum(v["size"] or 0 for v in files.values()))
    save()
    t = time.time()
    path = snapshot_download(REPO, revision=rev, cache_dir=a.stage, max_workers=16)
    res["download_s"] = time.time() - t
    res["download_GBps"] = res["model"]["total_bytes"] / 1e9 / res["download_s"]
    save()
    t = time.time()
    bad = []
    for name, meta in files.items():
        if meta["sha256"]:
            if sha256_file(Path(path) / name) != meta["sha256"]:
                bad.append(name)
    res["sha_check"] = dict(ok=not bad, bad=bad, seconds=time.time() - t)
    save()
    cfg = json.loads((Path(path) / "config.json").read_text())
    res["config"] = cfg
    from safetensors import safe_open
    shapes, by_cat = {}, {}
    for f in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                shp = sl.get_shape()
                n = 1
                for d in shp:
                    n *= d
                cat = "expert" if ".experts." in k else ("router" if ".mlp.gate." in k else ("attn" if "self_attn" in k else ("embed" if "embed" in k or "lm_head" in k else "other")))
                by_cat[cat] = by_cat.get(cat, 0) + n
                if "layers.0." in k or "layers" not in k:
                    shapes[k] = [shp, str(sl.get_dtype())]
    res["tensor_sample"] = shapes
    res["params_by_category"] = by_cat
    save()

    # Single GPU fit and demo capture with the stock transformers implementation.
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t = time.time()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    torch.cuda.synchronize()
    res["load_s"] = time.time() - t
    res["mem_after_load_GB"] = torch.cuda.memory_allocated() / 1e9
    res["module_tree_layer0"] = str(model.model.layers[0])
    save()
    rec = []

    def hook(mod, inp, outp):
        logits, scores, idx = outp
        rec.append((idx.detach().cpu(), scores.detach().float().cpu()))

    hs = [l.mlp.gate.register_forward_hook(hook) for l in model.model.layers]
    demo = {}
    for rid, prompt in DEMO.items():
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        rec.clear()
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            g = model.generate(ids, max_new_tokens=a.max_new, do_sample=False)
        torch.cuda.synchronize()
        el = time.time() - t
        L = len(model.model.layers)
        # rec has one entry per layer per forward call; group into steps
        steps = [rec[i:i + L] for i in range(0, len(rec), L)]
        routes = []
        for s in steps:
            routes.append(dict(experts=[x[0].tolist() for x in s], weights=[[[round(w, 5) for w in row] for row in x[1].tolist()] for x in s]))
        newids = g[0, ids.shape[1]:].tolist()
        demo[rid] = dict(prompt=prompt, prompt_ids=ids[0].tolist(), prompt_pieces=tok.convert_ids_to_tokens(ids[0].tolist()),
                         output_ids=newids, output_pieces=tok.convert_ids_to_tokens(newids),
                         output_text=tok.decode(newids, skip_special_tokens=True), seconds=el, routes=routes)
    for h in hs:
        h.remove()
    res["demo_summary"] = {k: dict(n_prompt=len(v["prompt_ids"]), n_out=len(v["output_ids"]), seconds=v["seconds"], text=v["output_text"][:300]) for k, v in demo.items()}
    (out / "demo_routes.json").write_text(json.dumps(demo))
    res["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
    res["usr1_received"] = got_usr1["n"]
    res["t1"] = time.time()
    save()
    print("PILOT DONE", json.dumps(res["demo_summary"], indent=1))


if __name__ == "__main__":
    main()
