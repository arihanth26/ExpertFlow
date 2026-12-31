"""Phase 1: stock Hugging Face references on CPU (no GPU, no accelerate, no device_map).

Variants (docs/correctness.md):
  T32   float32, sdpa: ground truth; full per-layer captures and logits saved under <out>/ref/T32
  T32e  float32, eager attention (attention backend effect at fp32)
  S16   bfloat16, sdpa: the V1 reference construction; logits saved (bf16) under <out>/ref/S16
  S16e  bfloat16, eager attention
For T32: free-running captures, the harness self check (teacher-forced layer and MoE against its own
captures) and greedy generation. For S16: free running, teacher-forced layer and MoE against T32,
greedy generation. Results go to <out>/phase1.json (rewritten after every step).

usage: python -m expertflow.diagnostics.phase1 --model-path M --data-dir D --out OUT [--threads N]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from . import equivalence as eq

ALL = ("T32", "T32e", "S16", "S16e")


def load_stock(path, dtype, attn="sdpa", experts_impl=None):
    from transformers import AutoModelForCausalLM
    kw = dict(dtype=dtype, attn_implementation=attn)
    if experts_impl:
        kw["experts_implementation"] = experts_impl
    m = AutoModelForCausalLM.from_pretrained(path, **kw)
    m.eval()
    return m


def set_attn(model, attn):
    f = getattr(model, "set_attn_implementation", None)
    if f is not None:
        f(attn)
    else:
        model.config._attn_implementation = attn
    return model.config._attn_implementation


def run(model_path, out, ids, mask, prompts, variants=ALL, gen_new=48, experts_impl=None, deadline=None, log=print,
        rids=None, subset=(0, 1)):
    """``subset``: sequence indices whose per-layer tensors are saved and used for teacher forcing
    (storage budget); final logits metrics always use every valid position."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    variants = [v for v in ALL if v in variants]
    assert "T32" in variants, "T32 (float32 truth) is required"
    subset = sorted(int(x) for x in subset if int(x) < ids.shape[0])
    sha = eq.inputs_sha(ids, mask, prompts)
    torch.save(dict(ids=ids, mask=mask, prompts=[list(p) for p in prompts], rids=list(rids or []), sha=sha, subset=subset),
               out / "inputs.pt")
    seq = eq.seq_index(mask)
    rows = eq.subset_rows(mask, subset)
    ids_s, mask_s = ids[subset], mask[subset]
    res = dict(inputs=dict(sha=sha, n_valid=int(mask.sum()), batch=list(ids.shape), n_prompts=len(prompts), gen_new=gen_new,
                           rids=list(rids or []), subset=subset, n_subset=int(rows.sum())),
               env={}, variants={}, timing={}, skipped=[], started=time.time())
    t_all = time.time()
    norm_w, lm_w, eps = eq.head_weights(model_path)

    def save():
        res["elapsed_s"] = time.time() - t_all
        eq.write_json(out / "phase1.json", res)

    def time_left(need_s):
        return deadline is None or time.time() + need_s < deadline

    def step(name, fn, need_s=0, optional=False):
        if optional and not time_left(need_s):
            res["skipped"].append(name)
            log(f"skip {name}: not enough time")
            save()
            return None
        t = time.time()
        log(f"start {name}")
        r = fn()
        res["timing"][name] = time.time() - t
        log(f"done {name} {res['timing'][name]:.1f}s")
        save()
        return r

    def subset_kwargs(model, cap):
        """Run the subset batch once to obtain the model's own causal mask and rotary tables for it."""
        cap.reset()
        eq.run_full(model, ids_s, mask_s, cap=cap)
        return cap.layer_kwargs

    def teacher_forced(model, cap, ref, kwargs):
        cap.reset()
        eq.run_tfl(model, ref["h_in"], mask_s, kwargs, cap=cap)
        tfl = eq.compare_records(ref, cap.records(), "tfl")
        cap.reset()
        eq.run_tfm(model, ref["moe_in"], cap=cap)
        return tfl, eq.compare_records(ref, cap.records(), "tfm")

    # ---------------- float32
    model = step("load_T32", lambda: load_stock(model_path, torch.float32, "sdpa", experts_impl))
    res["env"]["T32"] = eq.env_info(model)
    cap = eq.Capture(model)
    T, Ts = {}, {}
    vt = res["variants"]["T32"] = {}

    def fr_t32():
        T["logits"] = eq.run_full(model, ids, mask, cap=cap)
        rec = cap.records()
        summ = eq.logit_summary(T["logits"])
        vt["saved_bytes"] = eq.save_reference(out / "ref" / "T32", rec, rows, rec["h_out"][-1], summ)
        Ts.update(eq.slice_records(rec, rows))
        rebuilt = eq.head_logits(rec["h_out"][-1], norm_w, lm_w, eps, torch.float32)
        vt["logits_reconstruction_max_abs"] = float((rebuilt - T["logits"]).abs().max())
        vt["logits_reconstruction_check"] = eq.reconstruction_check(rebuilt, summ)
        del rebuilt, rec
    step("fr_T32", fr_t32)
    top = T["logits"].topk(2, -1).values
    vt["near_ties"] = int(((top[:, 0] - top[:, 1]) < eq.NEAR_TIE).sum())
    vt["top1_logit_range"] = [float(top[:, 0].min()), float(top[:, 0].max())]

    def self_tf():
        kw = subset_kwargs(model, cap)
        vt["self_tfl"], vt["self_tfm"] = teacher_forced(model, cap, Ts, kw)
    step("self_check_T32", self_tf)

    gens = {}

    def gen_t32():
        cap.enabled = False
        gens["T32"] = eq.greedy(model, prompts, gen_new)
        cap.enabled = True
        eq.write_json(out / "ref" / "T32" / "gen.json", gens["T32"])
        vt["gen_tokens"] = [g["tokens"] for g in gens["T32"]]
    if gen_new > 0:
        step("gen_T32", gen_t32, need_s=1800, optional=True)

    if "T32e" in variants:
        def fr_t32e():
            res["env"]["T32e_attn"] = set_attn(model, "eager")
            cap.reset()
            lg = eq.run_full(model, ids, mask, cap=cap)
            rec = cap.records()
            res["variants"]["T32e"] = dict(fr=eq.compare_records(Ts, eq.slice_records(rec, rows), "fr"),
                                           logits=eq.logits_metrics(T["logits"], lg, seq))
        step("fr_T32e", fr_t32e, need_s=1500, optional=True)
    cap.close()
    del model, cap
    gc.collect()

    # ---------------- bfloat16
    if "S16" in variants:
        model = step("load_S16", lambda: load_stock(model_path, torch.bfloat16, "sdpa", experts_impl), need_s=1200, optional=True)
        if model is not None:
            res["env"]["S16"] = eq.env_info(model)
            cap = eq.Capture(model)
            S = {}
            vs = res["variants"]["S16"] = {}

            def fr_s16():
                lg = eq.run_full(model, ids, mask, cap=cap)
                rec = cap.records()
                S["logits"] = lg
                vs["fr"] = eq.compare_records(Ts, eq.slice_records(rec, rows), "fr")
                vs["logits"] = eq.logits_metrics(T["logits"], lg, seq)
                d = out / "ref" / "S16"
                d.mkdir(parents=True, exist_ok=True)
                hf = rec["h_out"][-1]
                torch.save(hf, d / "h_final_all.pt")  # bf16 values held exactly in fp32
                summ = eq.logit_summary(lg)
                torch.save(summ, d / "logits_summary.pt")
                rebuilt = eq.head_logits(hf, norm_w, lm_w, eps, torch.bfloat16)
                vs["logits_reconstruction_max_abs"] = float((rebuilt - lg).abs().max())
                vs["logits_reconstruction_check"] = eq.reconstruction_check(rebuilt, summ)
                del rebuilt, rec
            step("fr_S16", fr_s16)

            def tf_s16():
                kw = subset_kwargs(model, cap)
                vs["tfl"], vs["tfm"] = teacher_forced(model, cap, Ts, kw)
            step("tf_S16", tf_s16, need_s=900, optional=True)

            if gen_new > 0 and "T32" in gens:
                def gen_s16():
                    cap.enabled = False
                    g = eq.greedy(model, prompts, gen_new)
                    cap.enabled = True
                    vs["gen"] = eq.gen_compare(gens["T32"], g)
                step("gen_S16", gen_s16, need_s=1500, optional=True)

            if "S16e" in variants:
                def fr_s16e():
                    res["env"]["S16e_attn"] = set_attn(model, "eager")
                    cap.reset()
                    lg = eq.run_full(model, ids, mask, cap=cap)
                    res["variants"]["S16e"] = dict(fr=eq.compare_records(Ts, eq.slice_records(cap.records(), rows), "fr"),
                                                   logits=eq.logits_metrics(T["logits"], lg, seq),
                                                   logits_vs_S16=eq.logits_metrics(S["logits"], lg, seq))
                step("fr_S16e", fr_s16e, need_s=600, optional=True)
            cap.close()
            del model, cap
            gc.collect()
    res["saved_bytes_total"] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    res["finished"] = time.time()
    save()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(ALL))
    ap.add_argument("--gen-new", type=int, default=48)
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--experts-impl", default=None, help="stock experts implementation; default: library default (as V1)")
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds; optional steps are skipped near it")
    ap.add_argument("--subset", default="0,1", help="sequence indices whose per-layer tensors are saved (predeclared: 0,1)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_path)
    ids, mask, rids = eq.equivalence_inputs(tok, a.data_dir, a.n_seqs, a.seq_len)
    prompts = eq.chat_inputs(tok)
    log = lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True)
    log("inputs", tuple(ids.shape), "valid", int(mask.sum()), "prompts", len(prompts), "threads", torch.get_num_threads())
    run(a.model_path, a.out, ids, mask, prompts, variants=a.variants.split(","), gen_new=a.gen_new,
        experts_impl=a.experts_impl, deadline=a.deadline, log=log, rids=rids,
        subset=[int(x) for x in a.subset.split(",")])
    p1 = json.loads((Path(a.out) / "phase1.json").read_text())
    s = p1["variants"].get("S16", {}).get("logits", {})
    log("S16 vs T32:", {k: s.get(k) for k in ("kl_mean", "top1_agree", "flips_nontie", "near_ties")})


if __name__ == "__main__":
    main()
