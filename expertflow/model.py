"""Build a data-parallel-attention, expert-parallel model from a Hugging Face checkpoint.

Every rank holds the full non-expert weights (embeddings, attention, norms, router, head) and only
the expert slots given by its placement. Expert weights are read directly from the safetensors
shards, so no rank ever materializes all experts. Supports Qwen3-MoE and Mixtral key layouts.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .ep import EPContext, EPMoE
from .placement import Placement

LAYOUTS = {
    # model_type: (moe module key prefix in checkpoint, gate, up, down)
    "qwen3_moe": ("mlp", "gate_proj", "up_proj", "down_proj"),
    "qwen2_moe": ("mlp", "gate_proj", "up_proj", "down_proj"),
    "mixtral": ("block_sparse_moe", "w1", "w3", "w2"),
}


class Checkpoint:
    """Lazy tensor reader over sharded safetensors."""

    def __init__(self, path):
        from safetensors import safe_open
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map = json.loads(idx.read_text())["weight_map"]
        else:
            self.weight_map = {}
            for f in self.path.glob("*.safetensors"):
                with safe_open(str(f), "pt") as sf:
                    for k in sf.keys():
                        self.weight_map[k] = f.name
        self._open = {}
        self._safe_open = safe_open

    def has(self, key):
        return key in self.weight_map

    def get(self, key, device="cpu", dtype=None):
        f = self.weight_map[key]
        if f not in self._open:
            self._open[f] = self._safe_open(str(self.path / f), "pt", device="cpu")
        t = self._open[f].get_tensor(key)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device)


def moe_layer_ids(config):
    n = config.num_hidden_layers
    if config.model_type in ("qwen3_moe", "qwen2_moe"):
        skip = set(getattr(config, "mlp_only_layers", []) or [])
        step = getattr(config, "decoder_sparse_step", 1)
        return [i for i in range(n) if i not in skip and (i + 1) % step == 0]
    return list(range(n))


def num_experts(config):
    return getattr(config, "num_experts", None) or getattr(config, "num_local_experts")


def expert_tensors(ck: Checkpoint, config, layer: int, e: int, device, dtype):
    pre, g, u, d = LAYOUTS[config.model_type]
    base = f"model.layers.{layer}.{pre}.experts.{e}."
    gate = ck.get(base + f"{g}.weight", device, dtype)
    up = ck.get(base + f"{u}.weight", device, dtype)
    down = ck.get(base + f"{d}.weight", device, dtype)
    return torch.cat([gate, up], 0), down


def router_key(config, layer):
    pre = LAYOUTS[config.model_type][0]
    return f"model.layers.{layer}.{pre}.gate.weight"


def build(path, ctx: EPContext, placements: dict, dtype=torch.bfloat16, policy="primary", info="global",
          rounds=8, attn_impl="sdpa", extra_slots_free=False, exec="ep", fixedcap=None):
    """Return (model, moe_layers dict layer->EPMoE, config).

    placements: {layer: Placement}; all ranks must pass identical placements.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(path)
    config._attn_implementation = attn_impl
    ck = Checkpoint(path)
    dev = ctx.device
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation=attn_impl)
    model.eval()
    moe = {}
    E = num_experts(config)
    k = config.num_experts_per_tok
    norm = getattr(config, "norm_topk_prob", True) if config.model_type != "mixtral" else True
    for li in moe_layer_ids(config):
        p: Placement = placements[li]
        S = p.S
        I = getattr(config, "moe_intermediate_size", None) or config.intermediate_size
        Hd = config.hidden_size
        w13 = torch.zeros(S, 2 * I, Hd, dtype=dtype, device=dev)
        w2 = torch.zeros(S, Hd, I, dtype=dtype, device=dev)
        for j, e in enumerate(p.slots[ctx.rank]):
            if e >= 0:
                a, b = expert_tensors(ck, config, li, int(e), dev, dtype)
                w13[j].copy_(a)
                w2[j].copy_(b)
        rw = ck.get(router_key(config, li), dev, dtype)
        m = EPMoE(li, ctx, rw, p, w13, w2, k, norm, policy=policy, info=info, rounds=rounds, exec=exec, fixedcap=fixedcap)
        model.model.layers[li].mlp = m
        moe[li] = m
    # non-expert parameters
    tied = getattr(config, "tie_word_embeddings", False)
    for name, param in list(model.named_parameters()):
        key = name
        if not ck.has(key):
            alt = key.replace(".mlp.", f".{LAYOUTS[config.model_type][0]}.")
            if ck.has(alt):
                key = alt
            elif tied and name == "lm_head.weight":
                key = "model.embed_tokens.weight"
            else:
                raise KeyError(f"missing checkpoint tensor for {name}")
        t = ck.get(key, dev, dtype)
        mod_name, _, pname = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
    # buffers (rotary inv_freq etc.) are non-persistent: rebuild modules that own them on device
    rot = model.model.rotary_emb
    with torch.device(dev):
        model.model.rotary_emb = type(rot)(config=config)
    for n, b in model.named_buffers():
        if b.is_meta:
            raise RuntimeError(f"buffer left on meta device: {n}")
    return model, moe, config


def resident_bytes(model, moe):
    nonexp = sum(p.numel() * p.element_size() for p in model.parameters())
    exp = sum(m.w13.numel() * m.w13.element_size() + m.w2.numel() * m.w2.element_size() + m.router_w.numel() * m.router_w.element_size()
              for m in moe.values())
    return dict(non_expert_bytes=nonexp, expert_slot_bytes=exp)


def make_tiny_checkpoint(out, model_type="qwen3_moe", E=8, layers=2, hidden=32, inter=16, k=2, seed=0, vocab=97):
    """Write a small random checkpoint in the original per-expert key layout (for tests)."""
    from safetensors.torch import save_file
    from transformers import AutoConfig
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    if model_type == "qwen3_moe":
        from transformers import Qwen3MoeConfig as C
        cfg = C(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter * 2, moe_intermediate_size=inter,
                num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=E,
                num_experts_per_tok=k, norm_topk_prob=True, max_position_embeddings=256, tie_word_embeddings=False)
    else:
        from transformers import MixtralConfig as C
        cfg = C(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                num_attention_heads=4, num_key_value_heads=2, num_local_experts=E, num_experts_per_tok=k,
                max_position_embeddings=256, tie_word_embeddings=False)
    cfg.save_pretrained(out)
    pre, gn, un, dn = LAYOUTS[model_type]
    t = {}
    r = lambda *s: (torch.randn(*s, generator=g) * 0.08).to(torch.float32)
    t["model.embed_tokens.weight"] = r(vocab, hidden)
    t["lm_head.weight"] = r(vocab, hidden)
    t["model.norm.weight"] = torch.ones(hidden) + r(hidden)
    hd = getattr(cfg, "head_dim", hidden // 4) or hidden // 4
    for l in range(layers):
        b = f"model.layers.{l}."
        t[b + "input_layernorm.weight"] = torch.ones(hidden) + r(hidden)
        t[b + "post_attention_layernorm.weight"] = torch.ones(hidden) + r(hidden)
        t[b + "self_attn.q_proj.weight"] = r(4 * hd, hidden)
        t[b + "self_attn.k_proj.weight"] = r(2 * hd, hidden)
        t[b + "self_attn.v_proj.weight"] = r(2 * hd, hidden)
        t[b + "self_attn.o_proj.weight"] = r(hidden, 4 * hd)
        if model_type == "qwen3_moe":
            t[b + "self_attn.q_norm.weight"] = torch.ones(hd) + r(hd)
            t[b + "self_attn.k_norm.weight"] = torch.ones(hd) + r(hd)
        t[b + f"{pre}.gate.weight"] = r(E, hidden) * 10
        for e in range(E):
            t[b + f"{pre}.experts.{e}.{gn}.weight"] = r(inter, hidden)
            t[b + f"{pre}.experts.{e}.{un}.weight"] = r(inter, hidden)
            t[b + f"{pre}.experts.{e}.{dn}.weight"] = r(hidden, inter)
    save_file(t, str(out / "model.safetensors"))
    return out
