"""Teacher-forced and generative quality checks run in lockstep across ranks (data parallel).

Each rank scores its own shard; ranks without remaining work take empty MoE steps so collectives
stay matched. Prompts, few-shot format, decoding and scoring are fixed here and hashed into the
plan. HumanEval needs code execution in an authorized sandbox and is reported as unavailable.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .io import read_jsonl
import torch
import torch.distributed as dist
import torch.nn.functional as F

LETTERS = ["A", "B", "C", "D"]
MARGINS = {"mmlu_acc_pp": -1.0, "hellaswag_acc_pp": -1.0, "gsm8k_em_pp": -2.0, "wikitext2_ppl_rel": 0.01}


def _any(ctx, flag):
    t = torch.tensor([float(flag)], device=ctx.device)
    if ctx.world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def lockstep_forward(engine, batches):
    """Yield (batch, logits) for this rank's batches while matching other ranks' MoE calls."""
    ctx = engine.ctx
    i = 0
    while _any(ctx, i < len(batches)):
        if i < len(batches):
            ids, mask = batches[i]
            ids, mask = ids.to(ctx.device), mask.to(ctx.device)
            pos = (mask.cumsum(1) - 1).clamp(min=0)
            ctx.valid = mask.reshape(-1).bool()
            with torch.no_grad():
                out = engine.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            ctx.valid = None
            yield batches[i], out.logits
            i += 1
        else:
            engine._idle_step()


def _pad(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.as_tensor(s)
        mask[i, L - len(s):] = 1
    return ids, mask


def shard(items, ctx):
    return items[ctx.rank::ctx.world]


def batched(seqs, max_tokens=8192, max_bs=32):
    out, cur = [], []
    for s in sorted(range(len(seqs)), key=lambda i: len(seqs[i])):
        if cur and (len(cur) + 1) * max(len(seqs[j]) for j in cur + [s]) > max_tokens or len(cur) >= max_bs:
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def gather_obj(ctx, obj):
    if ctx.world == 1:
        return [obj]
    out = [None] * ctx.world
    dist.all_gather_object(out, obj)
    return out


def mmlu(engine, tok, data_dir, split, limit=None, shots=5):
    items = read_jsonl(Path(data_dir, "quality_mmlu.jsonl"))
    items = [r for r in items if r["split"] == split][:limit]
    fs = {}
    for r in read_jsonl(Path(data_dir, "quality_mmlu_fewshot.jsonl")):
        fs.setdefault(r["subject"], []).append(r)

    def fmt(r, ans=True):
        s = r["question"].strip() + "\n" + "".join(f"{L}. {c}\n" for L, c in zip(LETTERS, r["choices"])) + "Answer:"
        return s + (f" {LETTERS[r['answer']]}\n\n" if ans else "")
    letter_ids = [tok(" " + L, add_special_tokens=False).input_ids[-1] for L in LETTERS]
    mine = shard(items, engine.ctx)
    seqs = []
    for r in mine:
        head = f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
        prompt = head + "".join(fmt(x) for x in fs.get(r["subject"], [])[:shots]) + fmt(r, False)
        seqs.append(tok(prompt, add_special_tokens=False).input_ids[-2048:])
    groups = batched(seqs)
    batches = [_pad([seqs[i] for i in g]) for g in groups]
    res = {}
    for gi, ((ids, mask), logits) in enumerate(lockstep_forward(engine, batches)):  # enumerate drains: idle steps continue for other ranks
        last = logits[:, -1, letter_ids].float()
        pred = last.argmax(-1).tolist()
        for j, i in enumerate(groups[gi]):
            res[mine[i]["rid"]] = int(pred[j] == mine[i]["answer"])
    allr = {}
    for d in gather_obj(engine.ctx, res):
        allr.update(d)
    return allr


def hellaswag(engine, tok, data_dir, split, limit=None):
    items = read_jsonl(Path(data_dir, "quality_hellaswag.jsonl"))
    items = [r for r in items if r["split"] == split][:limit]
    mine = shard(items, engine.ctx)
    seqs, meta = [], []
    for qi, r in enumerate(mine):
        ctx_ids = tok(r["activity"] + ": " + r["ctx"], add_special_tokens=False).input_ids
        for e, end in enumerate(r["endings"]):
            end_ids = tok(" " + end, add_special_tokens=False).input_ids
            seqs.append(ctx_ids + end_ids)
            meta.append((qi, e, len(end_ids), len(end)))
    groups = batched(seqs, max_tokens=16384, max_bs=64)
    batches = [_pad([seqs[i] for i in g]) for g in groups]
    ll = np.zeros((len(mine), 4))
    lln = np.zeros((len(mine), 4))
    for gi, ((ids, mask), logits) in enumerate(lockstep_forward(engine, batches)):  # enumerate drains: idle steps continue for other ranks
        for j, i in enumerate(groups[gi]):
            qi, e, n, nchar = meta[i]
            lp = F.log_softmax(logits[j, -(n + 1):-1].float(), -1)
            s = float(lp.gather(-1, ids[j, -n:].to(logits.device)[:, None]).sum())
            ll[qi, e], lln[qi, e] = s, s / max(nchar, 1)
    res = {r["rid"]: (int(ll[i].argmax() == r["label"]), int(lln[i].argmax() == r["label"])) for i, r in enumerate(mine)}
    allr = {}
    for d in gather_obj(engine.ctx, res):
        allr.update(d)
    return allr


def wikitext_ppl(engine, tok, data_dir, window=1024, limit_windows=None):
    text = read_jsonl(Path(data_dir, "quality_wikitext2.jsonl"))[0]["text"]
    ids = tok(text, add_special_tokens=False).input_ids
    wins = [ids[i:i + window] for i in range(0, len(ids) - 1, window)][:limit_windows]
    mine = shard(list(enumerate(wins)), engine.ctx)
    batches = [_pad([w for _, w in mine[i:i + 8]]) for i in range(0, len(mine), 8)]
    nll, n = 0.0, 0
    per = {}
    for (ids_, mask), logits in lockstep_forward(engine, batches):
        for j in range(ids_.shape[0]):
            m = (mask[j, 1:] & mask[j, :-1]).bool().to(logits.device)
            lp = F.log_softmax(logits[j, :-1].float(), -1).gather(-1, ids_[j, 1:].to(logits.device)[:, None])[:, 0]
            nll += float(-(lp * m).sum())
            n += int(m.sum())
    tot = gather_obj(engine.ctx, (nll, n))
    NLL, N = sum(a for a, _ in tot), sum(b for _, b in tot)
    return dict(ppl=float(np.exp(NLL / N)), tokens=N, nll=NLL)


GSM_RE = re.compile(r"(-?[\d,]*\.?\d+)")


def gsm8k_extract(text):
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = GSM_RE.findall(text.split("Question:")[0])
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gsm8k_prompts(tok, data_dir, split, limit=None, shots=8):
    items = read_jsonl(Path(data_dir, "quality_gsm8k.jsonl"))
    items = [r for r in items if r["split"] == split][:limit]
    fs = read_jsonl(Path(data_dir, "quality_gsm8k_fewshot.jsonl"))[:shots]
    head = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in fs)
    out = []
    for r in items:
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append((r["rid"], tok(head + f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids[-3072:], gold))
    return out


def paired_diff(a: dict, b: dict, n_boot=10000, seed=20261229):
    """Paired difference (candidate b minus baseline a) in percentage points with bootstrap CI."""
    keys = sorted(set(a) & set(b))
    x = np.array([a[k] for k in keys], float)
    y = np.array([b[k] for k in keys], float)
    d = (y - x) * 100
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]) if len(d) else np.array([np.nan])
    return dict(n=len(keys), base=float(x.mean() * 100) if len(x) else None, cand=float(y.mean() * 100) if len(y) else None,
                diff_pp=float(d.mean()) if len(d) else None, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                discordant=int((x != y).sum()))


def logits_agreement(ref, cand, mask=None):
    """Compare two [N, V] logit tensors: cosine, max abs error, KL(ref||cand), top-1 agreement."""
    ref, cand = ref.float(), cand.float()
    lr, lc = F.log_softmax(ref, -1), F.log_softmax(cand, -1)
    kl = (lr.exp() * (lr - lc)).sum(-1)
    cos = F.cosine_similarity(ref, cand, -1)
    top = (ref.argmax(-1) == cand.argmax(-1)).float()
    srt = ref.topk(2, -1).values
    neartie = (srt[:, 0] - srt[:, 1]) < 0.05
    return dict(n=int(ref.shape[0]), kl_mean=float(kl.mean()), kl_max=float(kl.max()), cos_min=float(cos.min()), cos_mean=float(cos.mean()),
                max_abs=float((ref - cand).abs().max()), top1_agree=float(top.mean()),
                top1_disagree_nontie=int(((top == 0) & ~neartie).sum()), near_ties=int(neartie.sum()),
                flip_margin_max=float((srt[:, 0] - srt[:, 1])[top == 0].max()) if bool((top == 0).any()) else 0.0)
