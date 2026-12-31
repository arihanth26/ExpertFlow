"""Replica budget handling and memory accounting.

A replica budget B adds B expert slots in total (B / R per rank, equal slots everywhere). Each slot
holds one expert's weights for every MoE layer, so a budget trades KV-cache capacity for placement
freedom. ``report`` gives the per-rank accounting for a list of budgets; ``feasible`` checks the
equal-slot constraint.
"""
from __future__ import annotations

from ..placement import slots_per_rank

BUDGETS = (0, 8, 16, 32, 64)


def feasible(E: int, R: int, budget: int) -> bool:
    return budget >= 0 and (E + budget) % R == 0 and budget <= E * (R - 1)


def expert_bytes(hidden: int, moe_inter: int, dtype_bytes: int = 2) -> int:
    """gate + up + down projections of one expert in one layer."""
    return 3 * hidden * moe_inter * dtype_bytes


def report(E, R, layers, hidden, moe_inter, dtype_bytes, device_bytes, nonexpert_bytes, kv_bytes_per_token,
           budgets=BUDGETS, activation_reserve_bytes=2 * 2**30):
    """Per-rank memory for each budget: expert weights, KV tokens that fit in the rest.

    kv_bytes_per_token: K and V for all layers of one token on one rank (attention is data parallel,
    so every rank holds the KV of its own requests only).
    """
    eb = expert_bytes(hidden, moe_inter, dtype_bytes)
    rows = []
    for b in budgets:
        if not feasible(E, R, b):
            rows.append(dict(budget=b, feasible=False))
            continue
        S = slots_per_rank(E, R, b)
        exp = S * layers * eb
        free = device_bytes - nonexpert_bytes - exp - activation_reserve_bytes
        rows.append(dict(budget=b, feasible=True, slots_per_rank=S, extra_slots_per_rank=b // R,
                         expert_bytes_per_rank=exp, replica_bytes_per_rank=(b // R) * layers * eb,
                         free_bytes_per_rank=free, kv_tokens_per_rank=max(int(free // kv_bytes_per_token), 0),
                         fits=free > 0))
    return dict(E=E, R=R, layers=layers, expert_bytes_per_layer=eb, device_bytes=device_bytes,
                nonexpert_bytes=nonexpert_bytes, kv_bytes_per_token=kv_bytes_per_token, budgets=rows)


def report_from_config(config, R, device_bytes, nonexpert_bytes, budgets=BUDGETS, dtype_bytes=2):
    """Same as ``report`` from a Hugging Face config (Qwen3-MoE / Mixtral)."""
    from ..model import moe_layer_ids, num_experts
    E = num_experts(config)
    L = len(moe_layer_ids(config))
    inter = getattr(config, "moe_intermediate_size", None) or config.intermediate_size
    heads_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    kv = config.num_hidden_layers * 2 * heads_kv * head_dim * dtype_bytes
    return report(E, R, L, config.hidden_size, inter, dtype_bytes, device_bytes, nonexpert_bytes, kv, budgets)
