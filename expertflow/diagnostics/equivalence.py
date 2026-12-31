"""Layer-by-layer numerical equivalence of a candidate model against a reference model.

The same hooks, runners and metrics serve the stock Hugging Face model and the expert-parallel (EP)
model, because the EP model is the stock module tree with its MoE blocks replaced by ``EPMoE``.

Per decoder layer the hooks record, at valid (non-pad) positions, as float32 on CPU:
  h_in            layer input (residual stream)
  attn_out        self-attention output (after o_proj)
  moe_in, moe_out MLP / MoE block input (post-attention RMSNorm) and output
  router_logits, topk_ids, topk_w   router outputs (stock: the gate module; EP: EPMoE.route)
  h_out           layer output
Final logits are returned by the runners.

Runners: ``run_full`` (free running), ``run_tfl`` (teacher-forced layer: layer L gets the reference
h_in[L]), ``run_tfm`` (teacher-forced MoE block: gets the reference moe_in[L]) and ``greedy``.
For EP runs a ``Peer`` keeps collectives matched: rank 0 (the driver) computes, every other rank
issues the same sequence of MoE calls with empty input (the V1 ``block_equivalence`` pattern).

See docs/correctness.md for the experiment design and verdict.py for the predeclared rules.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NEAR_TIE = 0.05  # V1 definition: top-2 logit margin (on the reference logits) below which a flip is a near tie
TAUS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1)  # router-gap thresholds reported for set mismatches
FIELDS = ("h_in", "attn_out", "moe_in", "moe_out", "h_out", "router_logits", "topk_ids", "topk_w")
SAVE_FIELDS = ("h_in", "attn_out", "moe_in", "moe_out", "router_logits", "topk_ids", "topk_w")

# V1 demo prompts R1 to R8 (self-authored; R1 to R4 were used by V1 block_equivalence generation)
CHAT_PROMPTS = [
    "Explain why the sky looks blue.", "Write a Python function that removes duplicate names.",
    "A train travels 120 km in two hours. What is its average speed?", "Translate 'See you tomorrow' into Spanish.",
    "Give three tips for keeping houseplants healthy.", "What is 17 times 23?",
    "Write a haiku about morning coffee.", "Explain what a hash table is in two sentences.",
]


# ---------------------------------------------------------------------------------------------- inputs
def equivalence_inputs(tok, data_dir, n=8, seq_len=256, world=8):
    """Exactly the V1 block_equivalence batch: natural/calibration/seed 7, first seq_len tokens, left pad 0."""
    from .. import workloads as W
    from ..quality import _pad
    reqs = W.build("natural", "calibration", 7, n, world, tok, data_dir, out_len=(8, 8))
    seqs = [r.prompt_ids[:seq_len] for r in reqs]
    ids, mask = _pad(seqs)
    return ids, mask, [r.rid for r in reqs]


def chat_inputs(tok, prompts=CHAT_PROMPTS):
    out = []
    for text in prompts:
        t = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        out.append(list(tok(t, add_special_tokens=False).input_ids))
    return out


def inputs_sha(ids, mask, prompts):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ids.numpy(), np.int64).tobytes())
    h.update(np.ascontiguousarray(mask.numpy(), np.int64).tobytes())
    for p in prompts:
        h.update(np.asarray(p, np.int64).tobytes())
        h.update(b"|")
    return h.hexdigest()


def seq_index(mask):
    """Sequence id of every valid position, in the row-major order used by ``logits[mask.bool()]``."""
    B, T = mask.shape
    return torch.arange(B)[:, None].expand(B, T)[mask.bool()]


# ---------------------------------------------------------------------------------------------- capture
def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


class Capture:
    """Forward hooks on every decoder layer; ``valid`` is the flat [B*T] bool mask of real tokens
    (None when inputs are already restricted to valid rows, as in teacher-forced MoE runs)."""

    def __init__(self, model, moe=None):
        from ..ep import EPMoE
        self.layers = list(model.model.layers)
        self.n = len(self.layers)
        self.valid = None
        self.enabled = True
        self.keep_kwargs = True
        self.layer_kwargs = None
        self._handles, self._wrapped = [], []
        self.reset()
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_pre_hook(partial(self._pre, i), with_kwargs=True))
            self._handles.append(layer.register_forward_hook(partial(self._post, i)))
            self._handles.append(layer.self_attn.register_forward_hook(partial(self._attn, i)))
            mlp = layer.mlp
            self._handles.append(mlp.register_forward_hook(partial(self._mlp, i)))
            if isinstance(mlp, EPMoE):
                self._wrap_route(i, mlp)
            elif isinstance(getattr(mlp, "gate", None), torch.nn.Module) and not isinstance(mlp.gate, torch.nn.Linear):
                self._handles.append(mlp.gate.register_forward_hook(partial(self._gate, i)))

    def reset(self):
        self.rec = {f: [None] * self.n for f in FIELDS}
        self.layer_kwargs = None

    def close(self):
        for h in self._handles:
            h.remove()
        for m in self._wrapped:
            m.__dict__.pop("route", None)
        self._handles, self._wrapped = [], []

    # ---- recording
    def _keep(self, t, is_float=True):
        t = t.detach()
        t = t.reshape(-1, t.shape[-1]) if t.dim() > 1 else t.reshape(-1, 1)
        v = self.valid
        if v is not None and t.shape[0] == v.numel():
            t = t[v.to(t.device)]
        elif v is not None and t.shape[0] != int(v.sum()):
            raise RuntimeError(f"capture: {t.shape[0]} rows, mask has {v.numel()} positions and {int(v.sum())} valid")
        t = t.to("cpu")
        return t.float() if is_float else t.long()

    def _put(self, field, i, t, is_float=True):
        if self.enabled:
            self.rec[field][i] = self._keep(t, is_float)

    def _pre(self, i, module, args, kwargs):
        if not self.enabled:
            return None
        h = args[0] if args else kwargs["hidden_states"]
        self._put("h_in", i, h)
        if i == 0 and self.keep_kwargs:
            self.layer_kwargs = dict(kwargs)
        return None

    def _post(self, i, module, args, output):
        self._put("h_out", i, _first(output))

    def _attn(self, i, module, args, output):
        self._put("attn_out", i, _first(output))

    def _mlp(self, i, module, args, output):
        self._put("moe_in", i, args[0])
        self._put("moe_out", i, _first(output))

    def _gate(self, i, module, args, output):
        if isinstance(output, (tuple, list)) and len(output) == 3:
            logits, w, idx = output
            self._router(i, logits, w, idx)

    def _router(self, i, logits, w, idx):
        self._put("router_logits", i, logits)
        self._put("topk_w", i, w)
        self._put("topk_ids", i, idx, is_float=False)

    def _wrap_route(self, i, m):
        orig = m.route
        cap = self

        def route(x):
            w, idx = orig(x)
            if cap.enabled:
                with torch.no_grad():
                    logits = F.linear(x, m.router_w)
                cap._router(i, logits, w, idx)
            return w, idx

        m.route = route
        self._wrapped.append(m)

    def records(self):
        out = {}
        for f, lst in self.rec.items():
            if lst and all(x is not None for x in lst):
                try:
                    out[f] = torch.stack(lst)
                    continue
                except RuntimeError:
                    pass
            out[f] = list(lst)
        return out


# ---------------------------------------------------------------------------------------------- runners
class Peer:
    """Keeps EP collectives matched. ``ctx=None`` means a single-process stock model (always driver)."""

    def __init__(self, ctx=None, moe=None):
        self.ctx, self.moe = ctx, dict(moe or {})
        self.driver = ctx is None or ctx.rank == 0

    def _empty(self, m):
        return torch.empty(0, m.router_w.shape[1], dtype=m.router_w.dtype, device=self.ctx.device)

    def idle_forward(self):
        for l in sorted(self.moe):
            self.moe[l](self._empty(self.moe[l]))
        self.drain()

    def idle_layer(self, i):
        if i in self.moe:
            self.moe[i](self._empty(self.moe[i]))
        self.drain()

    def set_valid(self, v):
        if self.ctx is not None:
            self.ctx.valid = v

    def drain(self):
        for m in self.moe.values():
            m.stats.clear()


def model_device(model):
    return next(model.parameters()).device


def model_dtype(model):
    return model.model.embed_tokens.weight.dtype


def run_full(model, ids, mask, peer=None, cap=None, batch1=False):
    """Teacher-forced next-token logits at valid positions ([N, V] float32 CPU), V1 conventions:
    left padding, position ids cumsum(mask) - 1, use_cache off. batch1 runs one sequence at a time."""
    peer = peer or Peer()
    batches = [(ids[i:i + 1], mask[i:i + 1]) for i in range(ids.shape[0])] if batch1 else [(ids, mask)]
    if not peer.driver:
        for _ in batches:
            peer.idle_forward()
        return None
    dev = model_device(model)
    out = []
    for b_ids, b_mask in batches:
        b_ids, b_mask = b_ids.to(dev), b_mask.to(dev)
        pos = (b_mask.cumsum(1) - 1).clamp(min=0)
        v = b_mask.reshape(-1).bool()
        if cap is not None:
            cap.valid = v
        peer.set_valid(v)
        try:
            with torch.no_grad():
                o = model(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False)
        finally:
            peer.set_valid(None)
        out.append(o.logits[b_mask.bool()].float().cpu())
        del o
        peer.drain()
    return torch.cat(out)


def run_tfl(model, ref_h_in, mask, layer_kwargs, peer=None, cap=None):
    """Teacher-forced layers: layer L receives the reference h_in[L] (valid rows; pads zero), cast to
    the model dtype, with the model's own causal mask and rotary tables (``layer_kwargs``)."""
    peer = peer or Peer()
    layers = model.model.layers
    if not peer.driver:
        for i in range(len(layers)):
            peer.idle_layer(i)
        return
    dev, dt = model_device(model), model_dtype(model)
    B, T = mask.shape
    v = mask.reshape(-1).bool().to(dev)
    if cap is not None:
        cap.valid = v
        cap.keep_kwargs = False
    try:
        for i, layer in enumerate(layers):
            H = ref_h_in[i].shape[-1]
            h = torch.zeros(B * T, H, dtype=dt, device=dev)
            h[v] = ref_h_in[i].to(dev).to(dt)
            peer.set_valid(v)
            try:
                with torch.no_grad():
                    layer(h.view(B, T, H), **layer_kwargs)
            finally:
                peer.set_valid(None)
            peer.drain()
    finally:
        if cap is not None:
            cap.keep_kwargs = True


def run_tfm(model, ref_moe_in, peer=None, cap=None):
    """Teacher-forced MoE blocks: block L receives the reference moe_in[L] ([N, H] valid rows)."""
    peer = peer or Peer()
    layers = model.model.layers
    if not peer.driver:
        for i in range(len(layers)):
            peer.idle_layer(i)
        return
    dev, dt = model_device(model), model_dtype(model)
    if cap is not None:
        cap.valid = None
    peer.set_valid(None)
    for i, layer in enumerate(layers):
        x = ref_moe_in[i].to(dev).to(dt)[None]
        with torch.no_grad():
            layer.mlp(x)
        peer.drain()


def greedy(model, prompts, n_new, peer=None):
    """Greedy decoding, batch 1 per prompt, KV cache, fixed length. Returns [{tokens, margins}]."""
    from transformers import DynamicCache
    peer = peer or Peer()
    if not peer.driver:
        for _ in prompts:
            for _ in range(n_new):
                peer.idle_forward()
        return None
    dev = model_device(model)
    res = []
    for p in prompts:
        cache = DynamicCache(config=model.config)
        ids = torch.tensor([list(p)], device=dev)
        pos = torch.arange(len(p), device=dev)[None]
        toks, margins = [], []
        for _ in range(n_new):
            peer.set_valid(None)
            with torch.no_grad():
                o = model(input_ids=ids, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
            lg = o.logits[0, -1].float()
            top = lg.topk(2).values
            nxt = int(lg.argmax())
            toks.append(nxt)
            margins.append(float(top[0] - top[1]))
            ids = torch.tensor([[nxt]], device=dev)
            pos = pos[:, -1:] + 1
            peer.drain()
        res.append(dict(tokens=toks, margins=margins))
    return res


# ---------------------------------------------------------------------------------------------- metrics
def tensor_metrics(ref, cand, rows=None):
    """Error of cand against ref ([N, D]); float64 arithmetic."""
    r, c = ref.double(), cand.double()
    if rows is not None:
        r, c = r[rows], c[rows]
    if r.numel() == 0:
        return dict(n=0)
    d = c - r
    rn, dn = r.norm(dim=-1), d.norm(dim=-1)
    cos = F.cosine_similarity(r, c, dim=-1, eps=1e-30)
    bias = (d * r).sum(-1) / (rn * rn).clamp_min(1e-300)
    return dict(n=int(r.shape[0]), max_abs=float(d.abs().max()), mean_abs=float(d.abs().mean()),
                rel=float(d.norm() / r.norm().clamp_min(1e-300)), rel_row_max=float((dn / rn.clamp_min(1e-300)).max()),
                cos_mean=float(cos.mean()), cos_min=float(cos.min()), bias=float(bias.mean()),
                ref_rms=float(r.pow(2).mean().sqrt()))


def router_gap(logits, k):
    """Reference logit gap between the k-th and (k+1)-th expert (inf when k equals the expert count)."""
    E = logits.shape[-1]
    if k >= E:
        return torch.full((logits.shape[0],), float("inf"), dtype=torch.float64)
    s = logits.double().topk(k + 1, dim=-1).values
    return s[:, k - 1] - s[:, k]


def router_metrics(r_logits, r_ids, r_w, c_logits, c_ids, c_w):
    """Router agreement; returns (metrics, matched_rows bool[N])."""
    N, k = r_ids.shape
    E = r_logits.shape[-1]
    a = torch.zeros(N, E, dtype=torch.bool).scatter_(1, r_ids.long(), True)
    b = torch.zeros(N, E, dtype=torch.bool).scatter_(1, c_ids.long(), True)
    match = (a == b).all(1)
    inter, union = (a & b).sum(1).double(), (a | b).sum(1).double()
    wa = torch.zeros(N, E, dtype=torch.float64).scatter_(1, r_ids.long(), r_w.double())
    wb = torch.zeros(N, E, dtype=torch.float64).scatter_(1, c_ids.long(), c_w.double())
    dw = (wa - wb).abs().max(1).values
    gap = router_gap(r_logits, k)
    mg = gap[~match]
    m = dict(n=N, k=k, set_match=float(match.double().mean()), jaccard=float((inter / union).mean()),
             mismatches=int((~match).sum()), w_maxdiff=float(dw.max()),
             w_maxdiff_matched=float(dw[match].max()) if bool(match.any()) else 0.0,
             mismatch_gap_max=float(mg.max()) if mg.numel() else 0.0,
             n_mismatch_gap_ge={str(t): int((mg >= t).sum()) for t in TAUS},
             ref_gap_min=float(gap.min()), logits=tensor_metrics(r_logits, c_logits))
    return m, match


def bf16_spacing(x):
    """Spacing of bfloat16 numbers at |x| (8 significant bits)."""
    ax = x.abs().clamp_min(1e-30).double()
    return torch.pow(2.0, torch.floor(torch.log2(ax)) - 7)


def logits_metrics(ref, cand, seq=None, chunk=128):
    """Final-logit agreement of cand against ref ([N, V]). Near ties are defined on ``ref``."""
    from ..quality import logits_agreement
    ref, cand = ref.float(), cand.float()
    N = ref.shape[0]
    kl = torch.empty(N, dtype=torch.float64)
    mx = 0.0
    for s in range(0, N, chunk):
        r, c = ref[s:s + chunk].double(), cand[s:s + chunk].double()
        lr, lc = F.log_softmax(r, -1), F.log_softmax(c, -1)
        kl[s:s + chunk] = (lr.exp() * (lr - lc)).sum(-1)
        mx = max(mx, float((r - c).abs().max()))
    top = ref.topk(2, -1).values
    margin = (top[:, 0] - top[:, 1]).double()
    agree = ref.argmax(-1) == cand.argmax(-1)
    near = margin < NEAR_TIE
    flip = ~agree
    ulps = margin / bf16_spacing(top[:, 0])
    out = dict(n=N, kl_mean=float(kl.mean()), kl_max=float(kl.max()), kl_median=float(kl.median()), max_abs=mx,
               top1_agree=float(agree.double().mean()), near_ties=int(near.sum()), flips_total=int(flip.sum()),
               flips_nontie=int((flip & ~near).sum()),
               flip_positions=torch.nonzero(flip).flatten().tolist(),
               flip_margins=[round(float(x), 6) for x in margin[flip]],
               flip_margins_bf16_ulps=[round(float(x), 3) for x in ulps[flip]],
               kl_per_position=[float(f"{x:.4g}") for x in kl.tolist()],
               v1_bf16=logits_agreement(ref.bfloat16(), cand.bfloat16()))
    if seq is not None:
        seq = torch.as_tensor(seq)
        out["kl_per_seq"] = [float(kl[seq == s].mean()) for s in sorted(set(seq.tolist()))]
        out["flips_nontie_per_seq"] = [int((flip & ~near)[seq == s].sum()) for s in sorted(set(seq.tolist()))]
    return out


def gen_compare(ref, cand):
    """Greedy generation agreement per prompt: first divergence index and both models' margins there."""
    rows = []
    for r, c in zip(ref, cand):
        tr, tc = r["tokens"], c["tokens"]
        n = min(len(tr), len(tc))
        d = next((j for j in range(n) if tr[j] != tc[j]), None)
        rows.append(dict(exact=d is None and len(tr) == len(tc), first_div=d, n=n,
                         ref_margin_at_div=None if d is None else r["margins"][d],
                         cand_margin_at_div=None if d is None else c["margins"][d],
                         prefix_agree=1.0 if d is None else d / max(n, 1)))
    return dict(exact=sum(r["exact"] for r in rows), n=len(rows),
                prefix_agree_mean=float(np.mean([r["prefix_agree"] for r in rows])) if rows else None,
                min_first_div=min((r["first_div"] for r in rows if r["first_div"] is not None), default=None),
                prompts=rows)


def _get(rec, f, i):
    v = rec.get(f)
    if v is None:
        return None
    x = v[i]
    return x


def compare_records(ref, cand, mode):
    """Per-layer comparison. mode: 'fr' (free running), 'tfl' (teacher-forced layer), 'tfm' (teacher-forced MoE)."""
    L = len(ref["h_in"])
    rows = []
    for i in range(L):
        row = dict(layer=i)
        match = None
        rl, cl = _get(ref, "router_logits", i), _get(cand, "router_logits", i)
        if rl is not None and cl is not None:
            row["router"], match = router_metrics(rl, ref["topk_ids"][i], ref["topk_w"][i], cl, cand["topk_ids"][i], cand["topk_w"][i])
        if mode == "fr":
            for f in ("h_in", "attn_out", "moe_in", "moe_out", "h_out"):
                if _get(ref, f, i) is not None and _get(cand, f, i) is not None:
                    row[f] = tensor_metrics(ref[f][i], cand[f][i])
        elif mode == "tfl":
            row["attn_out"] = tensor_metrics(ref["attn_out"][i], cand["attn_out"][i])
            row["h_out"] = tensor_metrics(ref["h_out"][i], cand["h_out"][i])
            du_r = ref["h_out"][i].double() - ref["h_in"][i].double()
            du_c = cand["h_out"][i].double() - cand["h_in"][i].double()
            row["update"] = tensor_metrics(du_r, du_c)
            row["update_matched"] = tensor_metrics(du_r, du_c, rows=match) if match is not None else row["update"]
            row["moe_out"] = tensor_metrics(ref["moe_out"][i], cand["moe_out"][i])
        elif mode == "tfm":
            row["moe_out"] = tensor_metrics(ref["moe_out"][i], cand["moe_out"][i])
            row["moe_out_matched"] = tensor_metrics(ref["moe_out"][i], cand["moe_out"][i], rows=match) if match is not None else row["moe_out"]
        else:
            raise ValueError(mode)
        rows.append(row)
    return rows


def series(rows, field="h_out", key="rel"):
    return [r.get(field, {}).get(key, float("nan")) for r in rows]


def earliest_divergence(values, thresholds, persist=3):
    """First layer L with values[j] > thresholds[j] for j in L..L+persist-1 (clipped at the last layer)."""
    n = len(values)
    for L in range(n):
        win = range(L, min(L + persist, n))
        if all(np.isfinite(values[j]) and values[j] > thresholds[j] for j in win):
            return L
    return None


def first_router_mismatch(rows, tau):
    for r in rows:
        if "router" in r and r["router"]["n_mismatch_gap_ge"].get(str(tau), 0) > 0:
            return r["layer"]
    return None


def poisson_upper(n, conf=0.975):
    """Exact one-sided upper confidence limit for a Poisson mean given an observed count n:
    the lambda with P(X <= n; lambda) = 1 - conf. U(9) = 17.08, U(0) = 3.69."""
    n = int(n)

    def cdf(lam):
        if lam <= 0:
            return 1.0
        terms = [-lam + i * math.log(lam) - math.lgamma(i + 1) for i in range(n + 1)]
        m = max(terms)
        return math.exp(m) * sum(math.exp(t - m) for t in terms)

    lo, hi = 0.0, n + 10.0 + 10.0 * math.sqrt(n + 1)
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------- storage and environment
def subset_rows(mask, seqs):
    """Valid positions belonging to the given sequence indices (row-major valid order)."""
    return torch.isin(seq_index(mask), torch.as_tensor(sorted(seqs)))


def slice_records(rec, rows):
    out = {}
    for f in FIELDS:
        v = rec.get(f)
        if v is None:
            continue
        out[f] = v[:, rows] if torch.is_tensor(v) else [None if x is None else x[rows] for x in v]
    return out


def logit_summary(logits):
    top = logits.float().topk(2, -1)
    return dict(top1=top.values[:, 0].clone(), top2=top.values[:, 1].clone(), argmax=top.indices[:, 0].clone(),
                lse=torch.logsumexp(logits.double(), -1).float())


def head_weights(model_path):
    """Final RMSNorm weight, lm_head weight and eps, read from the checkpoint (as stored)."""
    from transformers import AutoConfig
    from ..model import Checkpoint
    cfg = AutoConfig.from_pretrained(model_path)
    ck = Checkpoint(model_path)
    lm = "lm_head.weight" if ck.has("lm_head.weight") else "model.embed_tokens.weight"
    return ck.get("model.norm.weight"), ck.get(lm), float(cfg.rms_norm_eps)


def head_logits(h, norm_w, lm_w, eps, dtype, chunk=256):
    """Final logits from the last layer output, exactly as the HF Qwen3/Mixtral head computes them:
    RMSNorm in fp32, cast to dtype, times weight, then lm_head in dtype."""
    nw, lw = norm_w.to(dtype), lm_w.to(dtype)
    out = []
    for s in range(0, h.shape[0], chunk):
        xf = h[s:s + chunk].to(dtype).float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out.append(F.linear(nw * xf.to(dtype), lw).float())
    return torch.cat(out)


def save_reference(d, rec, rows, h_final_all, summary):
    """Per-layer fields for the subset rows only (storage budget); the last layer output for every valid
    position (logits are rebuilt from it with ``head_logits``) and a small logit summary for checking."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    sub = slice_records(rec, rows)
    for f in SAVE_FIELDS:
        torch.save(sub[f], d / f"{f}.pt")
    torch.save(h_final_all.float(), d / "h_final_all.pt")
    torch.save(rows, d / "rows.pt")
    torch.save(summary, d / "logits_summary.pt")
    return sum(p.stat().st_size for p in d.glob("*.pt"))


def load_reference(d):
    d = Path(d)
    rec = {f: torch.load(d / f"{f}.pt", weights_only=True) for f in SAVE_FIELDS}
    rows = torch.load(d / "rows.pt", weights_only=True)
    hf = torch.load(d / "h_final_all.pt", weights_only=True)
    h_in = rec["h_in"]
    last = hf[rows]
    rec["h_out"] = torch.cat([h_in[1:], last[None]]) if torch.is_tensor(h_in) else list(h_in[1:]) + [last]
    rec.update(rows=rows, h_final_all=hf, logits_summary=torch.load(d / "logits_summary.pt", weights_only=True))
    return rec


def reconstruction_check(logits, summary):
    """Rebuilt logits against the saved summary of the original logits."""
    top = logits.float().topk(2, -1)
    tie = (summary["top1"] - summary["top2"]) < 1e-4
    am = top.indices[:, 0] == summary["argmax"]
    return dict(top1_max_abs=float((top.values[:, 0] - summary["top1"]).abs().max()),
                lse_max_abs=float((torch.logsumexp(logits.double(), -1).float() - summary["lse"]).abs().max()),
                argmax_mismatch_nontie=int((~am & ~tie).sum()))


def precision_flags():
    f = dict(float32_matmul_precision=torch.get_float32_matmul_precision())
    try:
        f.update(cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                 cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                 cuda_matmul_allow_bf16_reduced_precision_reduction=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
    except Exception as e:  # noqa: newer torch may only expose the fp32_precision API
        f["flag_error"] = repr(e)[:200]
    for name in ("fp32_precision",):
        try:
            f["cuda_matmul_" + name] = str(getattr(torch.backends.cuda.matmul, name))
        except Exception:
            pass
    return f


def set_precision(strict_bf16=False):
    """TF32 off everywhere (fp32 runs must be IEEE fp32). ``strict_bf16`` also disables cuBLAS
    reduced-precision bf16 reductions (default on, as in V1)."""
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not strict_bf16
    return precision_flags()


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env_info(model, device=None):
    import transformers
    cfg = model.config
    dev = torch.device(device) if device is not None else model_device(model)
    rot = getattr(model.model, "rotary_emb", None)
    inv = getattr(rot, "inv_freq", None)
    e = dict(torch=torch.__version__, transformers=transformers.__version__, device=str(dev),
             dtype=str(model_dtype(model)), attn_implementation=getattr(cfg, "_attn_implementation", None),
             experts_implementation=getattr(cfg, "_experts_implementation", None),
             threads=torch.get_num_threads(), cpu=_cpu_model(), precision=precision_flags(),
             rotary_inv_freq_dtype=str(inv.dtype) if inv is not None else None,
             rotary_inv_freq=[float(x) for x in inv.double().cpu()] if inv is not None else None)
    try:
        e["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:
        pass
    if dev.type == "cuda":
        e.update(gpu=torch.cuda.get_device_name(dev), cuda=torch.version.cuda,
                 mig=os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-"))
    return e


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if torch.is_tensor(o):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return repr(o)
