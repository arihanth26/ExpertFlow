"""Choosing a replica dispatch policy explicitly.

Prerequisites: ExpertFlow installed. Resources: default model (expertflow/tiny-random-moe, random and untrained,
no download); CPU is enough.

dispatch="auto" always resolves to the verified safe default "primary". Other policies (hash, round_robin, local,
greedy, waterfill) are experimental: they must be requested explicitly and emit an ExperimentalFeatureWarning.
A dispatch policy only chooses which copy of an expert runs a token, never which expert, so greedy outputs must
match the default policy; this script checks that.

Replicas exist only with more than one process and extra_slots > 0:
    torchrun --nproc_per_node=2 examples/custom_dispatch.py          (CPU, gloo)
With a single process there are no replicas and every policy reduces to the primary copy.

Run:  python examples/custom_dispatch.py
"""
import os
import warnings

from expertflow import Engine, ExperimentalFeatureWarning, GenerationConfig

MODEL = os.environ.get("EXPERTFLOW_MODEL", "expertflow/tiny-random-moe")
POLICY = os.environ.get("EXPERTFLOW_DISPATCH", "waterfill")
PROMPTS = ["Expert parallelism", "Replica dispatch", "Load balancing across GPUs"]


def run(**kw):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    extra = world if world > 1 else 0   # one extra replica slot per rank
    engine = Engine.from_pretrained(MODEL, extra_slots=extra, max_batch_size=4, **kw)
    out = None
    if engine.is_main_process:
        out = [r.token_ids for r in engine.generate(PROMPTS, GenerationConfig(max_new_tokens=12))]
        print(f"dispatch={engine.dispatch} world={engine.world_size} imbalance={engine.stats().moe_imbalance_mean}")
    engine.close()
    return out


def main():
    baseline = run()   # dispatch="auto" -> "primary"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ExperimentalFeatureWarning)
        experimental = run(dispatch=POLICY)
    if baseline is not None:
        print(f"experimental warning raised: {any(issubclass(x.category, ExperimentalFeatureWarning) for x in w)}")
        print(f"{POLICY} outputs identical to primary: {baseline == experimental}")


if __name__ == "__main__":
    main()
