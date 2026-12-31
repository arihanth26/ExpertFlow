"""Supported model matrix.

ExpertFlow builds Qwen3-MoE and Mixtral checkpoints (model_type ``qwen3_moe`` and ``mixtral``). The entries
below are the checkpoints this project pins and has run; any other checkpoint with one of those model types
should load, but has not been verified. Memory estimates are weights only (no KV cache, no activations).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

SUPPORTED_MODEL_TYPES = ("qwen3_moe", "mixtral")

DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


@dataclass(frozen=True)
class ModelEntry:
    name: str
    repo: str
    revision: Optional[str]
    model_type: str
    experts: int
    top_k: int
    layers: int
    params_b: float           # total parameters, billions
    active_params_b: float    # parameters used per token, billions
    weights_gb_bf16: float    # weights only
    verified: str             # what has actually been run with ExpertFlow
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


REGISTRY = (
    ModelEntry("expertflow/tiny-random-moe", "(generated locally, no download)", None, "qwen3_moe", 8, 2, 2, 0.00005, 0.00003, 0.0001,
               "CPU tests: Engine API, CLI, examples, world 1 and 2 (gloo)",
               "Random, untrained demo model. Output text is meaningless."),
    ModelEntry("Qwen3-30B-A3B-Instruct-2507", "Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f4", "qwen3_moe", 128, 8, 48, 30.5, 3.3, 61.1,
               "Research runner (V1 campaign) on 8 MIG 2g.48gb slices; public Engine API pending GPU verification",
               "Primary research model."),
    ModelEntry("Mixtral-8x7B-Instruct-v0.1", "mistralai/Mixtral-8x7B-Instruct-v0.1", "602298b38fe3", "mixtral", 8, 2, 32, 46.7, 12.9, 93.4,
               "Research runner (V1 cross-architecture check) on 4 MIG 2g.48gb slices; public Engine API pending GPU verification",
               "Cross-architecture check."),
)


def find(name: str) -> Optional[ModelEntry]:
    for e in REGISTRY:
        if name in (e.name, e.repo):
            return e
    return None


def expert_bytes(config, dtype: str = "bfloat16") -> int:
    """Bytes of one expert's weights (gate, up, down) in one layer."""
    inter = getattr(config, "moe_intermediate_size", None) or config.intermediate_size
    return 3 * config.hidden_size * inter * DTYPE_BYTES.get(dtype, 2)


def estimate_memory(config, world: int = 1, extra_slots: int = 0, dtype: str = "bfloat16") -> dict:
    """Per-rank weight bytes under expert parallelism: full non-expert weights plus (E+extra)/world expert slots
    per MoE layer. Returns a dict of byte counts. Estimate only; excludes KV cache and activations."""
    from .model import moe_layer_ids, num_experts
    b = DTYPE_BYTES.get(dtype, 2)
    H, V = config.hidden_size, config.vocab_size
    L = config.num_hidden_layers
    E = num_experts(config)
    n_moe = len(moe_layer_ids(config))
    heads = config.num_attention_heads
    kv = getattr(config, "num_key_value_heads", heads)
    hd = getattr(config, "head_dim", None) or H // heads
    attn = H * hd * (heads * 2 + kv * 2)
    router = E * H
    embed = V * H * (1 if getattr(config, "tie_word_embeddings", False) else 2)
    dense_inter = getattr(config, "intermediate_size", 0)
    dense_layers = L - n_moe
    non_expert = (embed + L * (attn + 2 * H) + n_moe * router + dense_layers * 3 * H * dense_inter) * b
    eb = expert_bytes(config, dtype)
    slots = -(-(E + extra_slots) // max(world, 1))
    return dict(non_expert_bytes=int(non_expert), expert_bytes_per_expert=int(eb),
                expert_bytes_per_rank=int(eb * slots * n_moe), total_expert_bytes=int(eb * E * n_moe),
                per_rank_bytes=int(non_expert + eb * slots * n_moe), experts=E, moe_layers=n_moe,
                slots_per_rank=slots)


def describe(config) -> dict:
    from .model import moe_layer_ids, num_experts
    return dict(model_type=config.model_type, layers=config.num_hidden_layers, moe_layers=len(moe_layer_ids(config)),
                experts=num_experts(config), top_k=config.num_experts_per_tok, hidden_size=config.hidden_size,
                expert_intermediate_size=getattr(config, "moe_intermediate_size", None) or config.intermediate_size,
                vocab_size=config.vocab_size, max_position_embeddings=getattr(config, "max_position_embeddings", None),
                supported=config.model_type in SUPPORTED_MODEL_TYPES)
